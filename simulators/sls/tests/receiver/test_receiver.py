# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Offline tests for per-PRBG receive processing.

Branch / bookkeeping — the genuinely new glue logic (ACK/NACK, OLLA step, HARQ
first-tx / retransmission / release state machine, the ``phy_abs_method`` scope
guard, MU-MIMO and stale-process release). The deterministic kernels it composes
(``mmse_irc``, ``eesm_rx``, ``generate_user_feedback_prbg``,
``update_cir_accel`` + ``cir_to_frequency``) are each already validated
by focused offline tests in ``test_core`` / ``test_phy`` / ``test_feedback`` /
``test_channel``. This module also covers the end-to-end receive path and
HARQ-IR effective-MCS arithmetic.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

from _stub_channel import StubChannelModel
from aerial_sls.channel.native.generation import LinkState as ChannelLinkState
from aerial_sls.harq import harq_model_from_params
from aerial_sls.link_adaptation import OLLA
from aerial_sls.phy import default_phy_params
from aerial_sls.receiver import receive_batch
from aerial_sls.receiver.receive import _cov_batched, _cov_sequential
from aerial_sls.receiver.receive_batch import _make_slot_prefetch, _receive_ue, _SlotPrefetch
from aerial_sls.runtime import RuntimeContext
from aerial_sls.sim_params import SimParams
from aerial_sls.state import (
    HarqState,
    LinkState,
    ScheduleState,
    TrafficState,
)

COMPLEX = torch.complex64
REAL = torch.float32

NUM_RX = 2
NUM_TX = 4
SIZE_FFT = 12
N_ALLOC = 1
SCHED = 1  # RBs/alloc -> 12 subcarriers
N_PROC = 2
N_RETX = 4
MU = 2
MAX_UE_RANK = 1
TB_RANK = 2
BS_RANK = 2
SLOT_DUR = 0.5e-3


def _accel(
    num_cells: int, num_rx: int = NUM_RX, num_tx: int = NUM_TX
) -> list[ChannelLinkState | None]:
    """Tiny deterministic NLOS accel struct per cell (3 clusters, 1 ray, 2 taps)."""
    out: list[ChannelLinkState | None] = []
    for ic in range(num_cells):
        g = torch.Generator().manual_seed(100 + ic)
        kp = torch.complex(
            torch.randn(3, 1, num_rx, num_tx, generator=g, dtype=REAL),
            torch.randn(3, 1, num_rx, num_tx, generator=g, dtype=REAL),
        )
        out.append(
            ChannelLinkState(
                max_doppler_freq=10.0,
                n_cl=3,
                m_r=1,
                n_taps=2,
                expv=torch.tensor([[10.0], [20.0], [30.0]], dtype=REAL),
                pg=torch.tensor([0.6, 0.3, 0.1], dtype=REAL),
                kp=kp,
                subcl_taps=torch.tensor([[0, 0, 0], [1, 1, 1], [1, 1, 1]]),
                cl_taps=torch.tensor([0, 0, 1]),
                tap_assign=torch.tensor([[0], [0], [1]]),
                has_los=False,
            )
        )
    return out


def _beam(num_tx: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    v = torch.complex(
        torch.randn(num_tx, generator=g, dtype=REAL), torch.randn(num_tx, generator=g, dtype=REAL)
    )
    return v / v.abs().pow(2).sum().sqrt()


def _params(noisefloor: float, num_cells: int = 1, num_ues: int = 2) -> SimParams:
    inp = SimpleNamespace(
        phy_abs_method=2,
        scheduler_allocation_size_rbs=SCHED,
        srs_or_csirs_based_dl_bf=2,
        sinr_gap_cqi_db=0.5,
        channel_coherence_slots=1,
    )
    params = SimpleNamespace(
        runtime=RuntimeContext(device="cpu"),
        inp=inp,
        # flat user-input fields (mirror of SimParams flattening).
        **vars(inp),
        num_cells=num_cells,
        num_rx=NUM_RX,
        num_tx=NUM_TX,
        size_fft=SIZE_FFT,
        total_res=SIZE_FFT,
        num_prbgs=N_ALLOC,
        noise_floor_sc=noisefloor,
        subcarrier_inds=torch.arange(SIZE_FFT),
        phy=default_phy_params(),
        csi_rate_slots=10.0,
        slot_duration=SLOT_DUR,
        num_ues=num_ues,
        harq=SimpleNamespace(
            max_harq_retransmission=N_RETX,
            retransmission_delay_slots=4,
            max_harq_processes=N_PROC,
            mode="ir",
        ),
        olla=SimpleNamespace(step_dn=10 ** (-0.1 * 0.25), step_up=10 ** (0.1 * 0.25)),
    )

    return cast(SimParams, params)


def _state(num_cells: int = 1, num_ues: int = 2) -> LinkState:
    u, c = num_ues, num_cells
    harq = HarqState(
        process_occupied=torch.zeros(u, N_PROC, dtype=torch.bool),
        allocation_mask=torch.zeros(u, N_PROC, N_ALLOC, dtype=torch.bool),
        num_attempts=torch.zeros(u, N_PROC, dtype=torch.long),
        retransmission_slots=torch.full((u, N_PROC, N_RETX), -1, dtype=torch.long),
        initial_slot=torch.full((u, N_PROC), -1, dtype=torch.long),
        rank=torch.zeros(u, N_PROC, dtype=torch.long),
        mcs=torch.full((u, N_PROC), -1, dtype=torch.long),
        coded_tbs=torch.zeros(u, N_PROC, dtype=REAL),
        payload_bits=torch.zeros(u, N_PROC, dtype=REAL),
        sinr_buffer=torch.zeros(
            u, N_PROC, N_ALLOC * SCHED * 12, MAX_UE_RANK * (N_RETX + 1), dtype=REAL
        ),
        sinr_cols=torch.zeros(u, N_PROC, dtype=torch.long),
        sinr_rows=torch.zeros(u, N_PROC, dtype=torch.long),
        ack_nack=torch.zeros(u, TB_RANK, N_ALLOC, dtype=torch.bool),
        due_processes=torch.full((u, 2), -1, dtype=torch.long),
        new_process=torch.full((u,), -1, dtype=torch.long),
    )
    return LinkState(
        direction="dl",
        traffic=TrafficState(
            active_mask=torch.zeros(u, dtype=torch.bool),
            file_size_remaining=torch.zeros(u, dtype=REAL),
            arrival_slot=torch.full((u,), -1, dtype=torch.long),
        ),
        harq=harq,
        olla_offsets=torch.ones(u, BS_RANK, dtype=REAL),
        schedule=ScheduleState(
            served_ues=torch.full((c, MU, N_ALLOC), -1, dtype=torch.long),
            served_processes=torch.full((c, MU, N_ALLOC), -1, dtype=torch.long),
            rank=torch.zeros(c, TB_RANK, MU, N_ALLOC, dtype=torch.long),
            mcs=torch.full((c, TB_RANK, MU, N_ALLOC), -1, dtype=torch.long),
            tbs=torch.zeros(c, TB_RANK, MU, N_ALLOC, dtype=REAL),
        ),
        tx_precoder=torch.zeros(c, NUM_TX, BS_RANK, N_ALLOC, dtype=COMPLEX),
        pf_average_tbs=torch.full((u,), 1e-3, dtype=REAL),
    )


def _schedule_single(
    dl: LinkState, *, uu: int = 0, proc: int = 0, mcs: int = 10, tbs: float = 1000.0
) -> None:
    """Schedule UE ``uu`` once on cell 0, allocation 0, rank 1, no MU-MIMO.

    ``uu`` and ``proc`` are 0-based (the new served_ues/served_proc encoding).
    """
    dl.schedule.served_ues[0, 0, 0] = uu
    dl.schedule.served_processes[0, 0, 0] = proc
    dl.schedule.rank[0, 0, 0, 0] = 1
    dl.schedule.mcs[0, 0, 0, 0] = mcs
    dl.schedule.tbs[0, 0, 0, 0] = tbs
    dl.tx_precoder[0, :, 0, 0] = _beam(NUM_TX, 7)


def _call(
    dl: LinkState,
    p: SimParams,
    *,
    uu: int = 0,
    slot: int = 1,
    rand_draws: torch.Tensor | list[float],
    num_cells: int = 1,
    prefetch: _SlotPrefetch | None = None,
) -> tuple[LinkState, float]:
    """Run the batched per-UE receiver + HARQ step + stale release; return (dl, tbs).

    Mirrors the sim slot loop: _receive_ue emits HARQ-step inputs, then
    HarqModel.step (the batched HARQ machine) delivers/stores TBS, then stale
    processes are released.
    """
    harq_model = harq_model_from_params(p.harq)
    # The receiver reads only the prefetched cache; mirror the sim's gen_slot prefetch.
    block = slot // max(1, int(p.channel_coherence_slots))
    h_batch = StubChannelModel(p, NUM_RX, NUM_TX).gen_slot(
        [_accel(num_cells) for _ in range(p.num_ues)], slot + 1
    )
    channel_cache = {u: (block, h_batch[u]) for u in range(p.num_ues)}
    dl, inputs, olla_feedback = _receive_ue(
        slot,
        p,
        dl,
        torch.zeros(p.num_ues, dtype=REAL),
        torch.zeros(num_cells, dtype=REAL),
        uu,
        0,
        0.0,
        torch.zeros(0, dtype=REAL),
        harq_model=harq_model,
        rand_draws=torch.tensor(rand_draws, dtype=REAL),
        channel_cache=channel_cache,
        prefetch=prefetch,
    )
    tbs_list = harq_model.step(
        dl.harq,
        inputs,
        retx_delay=p.harq.retransmission_delay_slots,
        max_retrans=p.harq.max_harq_retransmission,
    )
    occupied_h = dl.harq.process_occupied[uu].cpu()
    allocation_h = dl.harq.allocation_mask[uu].any(dim=-1).cpu()
    for pp in range(p.harq.max_harq_processes):
        if bool(occupied_h[pp]) and not bool(allocation_h[pp]):
            dl.harq.release_process(uu, pp)
    OLLA.apply_feedback_batch(p, dl.olla_offsets, olla_feedback)
    return dl, sum(tbs_list)


def test_slot_prefetch_captures_scheduled_precoders() -> None:
    link = _state()
    _schedule_single(link)

    prefetch = _make_slot_prefetch(link, _params(1e-9), torch.tensor([0, 0]))

    expected = torch.zeros(NUM_TX, 1, MU, dtype=COMPLEX)
    expected[:, :, 0] = link.tx_precoder[0, :, :1, 0]
    assert torch.equal(prefetch.scheduled_precoders[0, 0], expected)


def test_slot_prefetch_can_skip_per_ue_covariance_groups(monkeypatch: pytest.MonkeyPatch) -> None:
    link = _state()
    _schedule_single(link)

    def reject_legacy_groups(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("legacy per-UE covariance groups were built")

    monkeypatch.setattr(receive_batch, "_build_cov_groups", reject_legacy_groups)

    prefetch = _make_slot_prefetch(
        link,
        _params(1e-9),
        torch.tensor([0, 0]),
        [torch.tensor([0]), torch.tensor([0])],
        build_cov_groups=False,
    )

    assert prefetch.cov_groups == {}


def test_cpu_slot_prefetch_does_not_prebuild_cuda_covariance_groups() -> None:
    link = _state()
    _schedule_single(link)

    prefetch = _make_slot_prefetch(
        link,
        _params(1e-9),
        torch.tensor([0, 0]),
        [torch.tensor([0]), torch.tensor([0])],
    )

    assert prefetch.cov_groups == {}


def test_receiver_reuses_prefetched_precoders(monkeypatch: pytest.MonkeyPatch) -> None:
    link = _state()
    params = _params(1e-9)
    _schedule_single(link)
    prefetch = _make_slot_prefetch(link, params, torch.tensor([0, 0]))

    def reject_rebuild(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("scheduled precoders were rebuilt")

    monkeypatch.setattr(receive_batch, "_scheduled_precoders", reject_rebuild)

    _, tbs = _call(link, params, rand_draws=[0.5], prefetch=prefetch)

    assert tbs == pytest.approx(1000.0)


def test_process_batch_uses_one_batched_eesm_path(monkeypatch: pytest.MonkeyPatch) -> None:
    params = _params(1e-9)
    assert params.phy is not None
    harq_model = harq_model_from_params(params.harq)
    metas = [
        receive_batch._ProcMeta(
            ue=ue,
            cp=0,
            slot=1,
            n_matrices=count,
            rnk_ue=1,
            mcs_ue=mcs,
            harq_retr=False,
            n_attempts=0,
            payload_bits=1000.0,
            coded_tbs=1000.0,
            prb_inds=list(range(count)),
            num_mu_list=[],
            mcs_table=params.phy.mcs_table,
            stored_sinr=None,
        )
        for ue, count, mcs in ((0, 2, 8), (1, 1, 12))
    ]
    sinr = torch.tensor([[2.0], [3.0], [4.0]], dtype=REAL)

    def reject_scalar_eesm(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("receiver used scalar EESM")

    monkeypatch.setattr(receive_batch, "eesm_rx", reject_scalar_eesm)

    outcomes = receive_batch._apply_procs(
        metas,
        sinr,
        params,
        harq_model,
        rand_draws=torch.tensor([0.25, 0.75], dtype=REAL),
    )

    assert [outcome.harq.uu for outcome in outcomes] == [0, 1]
    assert [tuple(outcome.harq.sinr_f.shape) for outcome in outcomes] == [(2, 1), (1, 1)]


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("probability", [float("nan"), float("inf"), -0.1, 1.1])
def test_invalid_bler_cannot_become_an_ack(
    monkeypatch: pytest.MonkeyPatch, batched: bool, probability: float
) -> None:
    """Reject invalid downlink BLER before consuming outcome randomness."""
    params = _params(1e-9)
    assert params.phy is not None
    meta = receive_batch._ProcMeta(
        ue=23,
        cp=0,
        slot=102,
        n_matrices=1,
        rnk_ue=1,
        mcs_ue=8,
        harq_retr=False,
        n_attempts=0,
        payload_bits=1000.0,
        coded_tbs=1000.0,
        prb_inds=[0],
        num_mu_list=[],
        mcs_table=params.phy.mcs_table,
        stored_sinr=None,
    )
    function = "eesm_rx_batched" if batched else "eesm_rx"
    value = [0.0, probability] if batched else probability
    monkeypatch.setattr(receive_batch, function, lambda *args, **kwargs: torch.tensor(value))
    generator = torch.Generator().manual_seed(42)
    before = generator.get_state().clone()
    if batched:
        with pytest.raises(FloatingPointError, match="UE 23, process 0, slot 102"):
            receive_batch._apply_procs(
                [replace(meta, ue=0), meta],
                torch.ones(2, 1),
                params,
                harq_model_from_params(params.harq),
                generator=generator,
            )
    else:
        with pytest.raises(FloatingPointError, match="UE 23, process 0, slot 102"):
            receive_batch._apply_proc(
                meta,
                torch.ones(1, 1),
                params,
                harq_model_from_params(params.harq),
                generator=generator,
            )
    assert torch.equal(generator.get_state(), before)


# --------------------------------------------------------------------------- #
# 1. offline branch / bookkeeping
# --------------------------------------------------------------------------- #
def test_phy_abs_method_guard() -> None:
    p = _params(1.0)
    p.phy_abs_method = 1
    with pytest.raises(NotImplementedError):
        _call(_state(), p, rand_draws=[0.5])


def test_first_tx_success_accumulates_tbs() -> None:
    dl, p = _state(), _params(1e-9)  # tiny noise -> bler ~ 0 -> ACK
    _schedule_single(dl, tbs=1000.0)
    dl, tbs = _call(dl, p, rand_draws=[0.5, 0.5])
    assert tbs == pytest.approx(1000.0)
    assert not bool(dl.harq.process_occupied[0, 0])
    assert not bool(dl.harq.allocation_mask[0, 0].any())
    assert float(dl.olla_offsets[0, 0]) > 1.0  # ACK + mcs<max -> step up


def test_first_tx_nack_schedules_retransmission() -> None:
    dl, p = _state(), _params(1e9)  # huge noise -> bler ~ 1 -> NACK
    _schedule_single(dl, tbs=1000.0)
    dl, tbs = _call(dl, p, rand_draws=[0.5, 0.5])
    assert tbs == pytest.approx(0.0)
    assert int(dl.harq.num_attempts[0, 0]) == 1
    assert bool(dl.harq.allocation_mask[0, 0, 0])
    assert float(dl.harq.payload_bits[0, 0]) == pytest.approx(1000.0)
    assert int(dl.harq.rank[0, 0]) == 1
    assert int(dl.harq.sinr_cols[0, 0]) > 0
    assert float(dl.olla_offsets[0, 0]) < 1.0  # NACK -> step down


def test_retransmission_success_releases_process() -> None:
    dl, p = _state(), _params(1e-9)
    _schedule_single(dl, proc=0, mcs=12, tbs=1000.0)
    nsub = SCHED * 12
    dl.harq.process_occupied[0, 0] = True
    dl.harq.allocation_mask[0, 0, 0] = True
    dl.harq.num_attempts[0, 0] = 1
    dl.harq.payload_bits[0, 0] = 2000.0
    dl.harq.sinr_buffer[0, 0, :nsub, :1] = torch.full((nsub, 1), 1e6, dtype=REAL)
    dl.harq.sinr_cols[0, 0] = 1
    dl.harq.sinr_rows[0, 0] = nsub
    dl, tbs = _call(dl, p, rand_draws=[0.5])  # ACK only (no OLLA on retx)
    assert tbs == pytest.approx(2000.0)  # delivers the STORED tbs
    assert not bool(dl.harq.process_occupied[0, 0])
    assert int(dl.harq.num_attempts[0, 0]) == 0
    assert int(dl.harq.sinr_cols[0, 0]) == 0


def test_olla_floor_not_breached_on_repeated_nack() -> None:
    dl, p = _state(), _params(1e9)
    _schedule_single(dl)
    dl.olla_offsets[0, 0] = 10 ** (-0.1 * 6)  # already at the -6 dB floor
    dl, _ = _call(dl, p, rand_draws=[0.5, 0.5])
    assert float(dl.olla_offsets[0, 0]) == pytest.approx(10 ** (-0.1 * 6))


def test_mu_mimo_branch_executes() -> None:
    """Two co-scheduled UEs -> intra-cell interference path runs (totrnk>rnkUe)."""
    dl, p = _state(num_ues=2), _params(1e9)  # high noise -> NACK bookkeeping
    _schedule_single(dl, uu=0, proc=0)
    dl.schedule.served_ues[0, 1, 0] = 1
    dl.schedule.served_processes[0, 1, 0] = 1
    dl.schedule.rank[0, 0, 1, 0] = 1
    dl.tx_precoder[0, :, 1, 0] = _beam(NUM_TX, 9)
    dl, tbs = _call(dl, p, uu=0, rand_draws=[0.5, 0.5])
    assert tbs == pytest.approx(0.0)
    assert int(dl.harq.num_attempts[0, 0]) == 1


def test_batched_covariance_matches_sequential() -> None:
    """Hotspot 2: the grouped-by-rank batched inter-cell covariance (the CUDA path)
    matches the sequential accumulation to float precision.

    Device-agnostic check (runs on CPU in CI): exercises the same `_cov_batched`
    math that the receiver dispatches to on CUDA, against `_cov_sequential`.
    """

    num_cells, num_rx, num_tx = 5, 4, 8
    n_alloc, nsub, max_rank = 6, 12, 4
    total_res = n_alloc * nsub
    strong = [1, 2, 3, 4]
    g = torch.Generator().manual_seed(7)

    def rc(*s: int) -> torch.Tensor:
        return torch.complex(
            torch.randn(*s, generator=g, dtype=REAL), torch.randn(*s, generator=g, dtype=REAL)
        )

    icir = rc(num_cells, total_res, num_rx, num_tx)
    bf = rc(num_cells, num_tx, max_rank, n_alloc)
    rnk_h = torch.zeros(num_cells, 1, max_rank, n_alloc)
    # random per-(cell, alloc) total ranks in 0..max_rank (some zero -> skipped)
    for c in strong:
        for a in range(n_alloc):
            r = int(torch.randint(0, max_rank + 1, (), generator=g))
            if r:
                rnk_h[c, 0, :r, a] = 1  # totrnk = sum over the rank axis = r

    seq = _cov_sequential(strong, n_alloc, nsub, total_res, num_rx, rnk_h, bf, icir)
    bat = _cov_batched(strong, n_alloc, nsub, total_res, num_rx, num_tx, rnk_h, bf, icir)
    # Two code paths summing in different orders: at float32 the reduction-order
    # difference is ~3e-6 relative (abs ~1e-4 on O(100) covariance entries). The
    # f64 reference path matches to 1e-10; this is float32 round-off, not logic.
    assert torch.allclose(seq, bat, rtol=1e-4, atol=1e-3)
