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

"""Offline tests for end-to-end simulation orchestration.

Pins the *orchestration* logic that is genuinely new in ``sim.py`` — the
schedule-every-cell-then-receive-every-UE slot loop, the ``crit_loc`` receiver
gating, the cross-slot PF accumulator + cumulative/per-slot TBS bookkeeping, the
per-allocation layer/UE statistics, the NFB resource-utilisation + queued-payload
+ latency paths, the ``SimResults`` throughput derivation, and the scope guards.
The kernels it composes (the greedy scheduler, the receiver/HARQ state machine,
and CSI feedback) retain focused offline coverage in ``test_scheduler``,
``test_receiver``, and ``test_feedback``.

To exercise the full loop (including the slot-1 CSI feedback regeneration)
without the heavy per-link channel attach, these tests construct a tiny
deterministic trial: ``numTx = 8`` with a matching small Type-I codebook, a
synthetic NLOS accel struct per cell, and hand-set CSI reports. Determinism is
forced via the BLER endpoints — a tiny noise floor pins every ACK (bler == 0),
a huge one pins every NACK (bler == 1), so the schedule/HARQ evolution does not
depend on the (unmatched) torch RNG stream.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import cast

import pytest
import torch

from _stub_channel import StubChannelModel
from aerial_sls import RuntimeContext, Scheduler
from aerial_sls.channel.model import ChannelDrop, ChannelModel
from aerial_sls.channel.native.generation import LinkState
from aerial_sls.feedback.codebook import build_codebooks
from aerial_sls.feedback.process import CsiFeedbackReport
from aerial_sls.feedback.state import FeedbackState
from aerial_sls.phy import default_phy_params
from aerial_sls.results import SimResults
from aerial_sls.sim import DownlinkSlotRuntime, initialize_downlink_slots, run_downlink_slot
from aerial_sls.sim_params import SimParams
from aerial_sls.state import (
    HarqState,
    ScheduleState,
    TrafficState,
)
from aerial_sls.state import (
    LinkState as RuntimeLinkState,
)
from aerial_sls.traffic import assign_arrivals
from aerial_sls.traffic.arrivals import ArrivalSchedule
from aerial_sls.traffic.payload import FilePayloadState


class _ReportedLinkState(RuntimeLinkState):
    _test_report: CsiFeedbackReport


NUM_RX = 2
NUM_TX = 8  # 2*N1*N2 with N1=N2=2 -> matches build_codebooks(2,2,1,1)
SIZE_FFT = 12
SCHED = 1  # RBs/alloc -> 12 subcarriers
N_ALLOC = 1
N_PROC = 4
N_RETX = 4
MU = 8
MAX_UE_RANK = 2
TB_RANK = 2
BS_RANK = 8
SLOT_DUR = 0.5e-3
_CB = build_codebooks(n1=2, n2=2, o1=1, o2=1)  # num_tx == 8


def _accel(num_cells: int) -> list[LinkState]:
    """Tiny deterministic NLOS accel struct per cell (3 clusters, 1 ray, 2 taps)."""
    out: list[LinkState] = []
    for ic in range(num_cells):
        g = torch.Generator().manual_seed(100 + ic)
        kp = torch.complex(
            torch.randn(3, 1, NUM_RX, NUM_TX, generator=g, dtype=torch.float32),
            torch.randn(3, 1, NUM_RX, NUM_TX, generator=g, dtype=torch.float32),
        )
        out.append(
            LinkState(
                max_doppler_freq=10.0,
                n_cl=3,
                m_r=1,
                n_taps=2,
                expv=torch.tensor([[10.0], [20.0], [30.0]], dtype=torch.float32),
                pg=torch.tensor([0.6, 0.3, 0.1], dtype=torch.float32),
                kp=kp,
                subcl_taps=torch.tensor([[0, 0, 0], [1, 1, 1], [1, 1, 1]]),
                cl_taps=torch.tensor([0, 0, 1]),
                tap_assign=torch.tensor([[0], [0], [1]]),
                has_los=False,
            )
        )
    return out


def _params(
    noisefloor: float,
    *,
    num_cells: int,
    num_ues: int,
    num_slots: int,
    traffic_model: int = 0,
    csi_rate: float = 1000.0,
) -> SimParams:
    inp = SimpleNamespace(
        runtime=RuntimeContext(device="cpu"),
        simulation_mode=1,
        scenario="UMa",
        srs_or_csirs_based_dl_bf=2,
        phy_abs_method=2,
        max_ue_rank=MAX_UE_RANK,
        scheduler_allocation_size_rbs=SCHED,
        sinr_gap_cqi_db=0.5,
        traffic_model=traffic_model,
        num_slots=num_slots,
        select_strong_interferers=0,
        num_tiers=1,
        isd_set=200.0,
        fixed_seed=1,
        fixed_seed_value=1000,
        channel_coherence_slots=1,
        scheduler=Scheduler(),
    )
    return cast(
        SimParams,
        SimpleNamespace(
            inp=inp,
            # flat user-input fields (mirror of SimParams flattening) so kernels can
            # read them directly off ``p`` (e.g. ``p.num_slots``, ``p.traffic_model``).
            **vars(inp),
            num_cells=num_cells,
            num_ues=num_ues,
            num_rx=NUM_RX,
            num_tx=NUM_TX,
            size_fft=SIZE_FFT,
            total_res=SIZE_FFT,
            num_prbgs=N_ALLOC,
            max_rbs_scheduled=N_ALLOC * SCHED,
            num_antenna_ports_report=NUM_TX,
            noise_floor_sc=noisefloor,
            subcarrier_inds=torch.arange(SIZE_FFT),
            phy=default_phy_params(runtime=RuntimeContext(device="cpu")),
            codebooks=_CB,
            csi_rate_slots=csi_rate,
            dl_report_source="csirs",
            slot_duration=SLOT_DUR,
            window_sched=25,
            target_bler_pdsch=0.1,
            alpha_sched=1.0,
            isd=200.0,
            num_trials=1,
            max_tb_rank=TB_RANK,
            max_num_ues_mu_mimo=MU,
            harq=SimpleNamespace(
                max_harq_proc_per_slot=2,
                max_harq_processes=N_PROC,
                max_harq_retransmission=N_RETX,
                retransmission_delay_slots=4,
            ),
            olla=SimpleNamespace(step_dn=10 ** (-0.1 * 0.25), step_up=10 ** (0.1 * 0.25)),
            traffic_size_file=0.5 * 2**20 * 8,
            traffic_lambda=50.0,
            tdd_pattern="",
            traffic_size_file_counter=torch.zeros(num_ues, dtype=torch.float32),
        ),
    )


def _state(num_cells: int, num_ues: int, *, traffic_model: int = 0) -> _ReportedLinkState:
    u, c = num_ues, num_cells
    harq = HarqState(
        process_occupied=torch.zeros(u, N_PROC, dtype=torch.bool),
        allocation_mask=torch.zeros(u, N_PROC, N_ALLOC, dtype=torch.bool),
        num_attempts=torch.zeros(u, N_PROC, dtype=torch.long),
        retransmission_slots=torch.full((u, N_PROC, N_RETX), -1, dtype=torch.long),
        initial_slot=torch.full((u, N_PROC), -1, dtype=torch.long),
        rank=torch.zeros(u, N_PROC, dtype=torch.long),
        mcs=torch.full((u, N_PROC), -1, dtype=torch.long),
        coded_tbs=torch.zeros(u, N_PROC, dtype=torch.float32),
        payload_bits=torch.zeros(u, N_PROC, dtype=torch.float32),
        sinr_buffer=torch.zeros(
            u, N_PROC, N_ALLOC * SCHED * 12, MAX_UE_RANK * (N_RETX + 1), dtype=torch.float32
        ),
        sinr_cols=torch.zeros(u, N_PROC, dtype=torch.long),
        sinr_rows=torch.zeros(u, N_PROC, dtype=torch.long),
        ack_nack=torch.zeros(u, TB_RANK, N_ALLOC, dtype=torch.bool),
        due_processes=torch.full((u, 2), -1, dtype=torch.long),
        new_process=torch.full((u,), -1, dtype=torch.long),
    )
    link = _ReportedLinkState(
        direction="dl",
        traffic=TrafficState(
            active_mask=torch.zeros(u, dtype=torch.bool),
            file_size_remaining=torch.zeros(u, dtype=torch.float32),
            arrival_slot=torch.full((u,), -1, dtype=torch.long),
            file_queues=FilePayloadState(u) if traffic_model else None,
        ),
        harq=harq,
        olla_offsets=torch.ones(u, BS_RANK, dtype=torch.float32),
        schedule=ScheduleState(
            served_ues=torch.full((c, MU, N_ALLOC), -1, dtype=torch.long),
            served_processes=torch.full((c, MU, N_ALLOC), -1, dtype=torch.long),
            rank=torch.zeros(c, TB_RANK, MU, N_ALLOC, dtype=torch.long),
            mcs=torch.full((c, TB_RANK, MU, N_ALLOC), -1, dtype=torch.long),
            tbs=torch.zeros(c, TB_RANK, MU, N_ALLOC, dtype=torch.float32),
            payload_bits=torch.zeros(c, TB_RANK, MU, N_ALLOC, dtype=torch.float32)
            if traffic_model
            else None,
        ),
        tx_precoder=torch.zeros(c, NUM_TX, BS_RANK, N_ALLOC, dtype=torch.complex64),
        pf_average_tbs=torch.full((u,), 1e-3, dtype=torch.float32),
    )
    link._test_report = CsiFeedbackReport(
        source="csirs",
        measured_direction="dl",
        updated_slot=-1,
        channel_estimate=None,
        reported_precoder=torch.zeros(
            u, NUM_TX, MAX_UE_RANK, N_ALLOC, MAX_UE_RANK, dtype=torch.complex64
        ),
        reported_rank=torch.ones(u, dtype=torch.long),
        reported_sinr=torch.zeros(u, MAX_UE_RANK, N_ALLOC, MAX_UE_RANK, dtype=torch.float32),
    )
    return link


def _report(
    dl: _ReportedLinkState, uu: int, *, rank: int = 1, sinr: float = 30.0, basis: int = 0
) -> None:
    """Hand-set UE ``uu``'s CSI report to an orthonormal (per-port) beam + SINR."""
    assert dl._test_report.reported_precoder is not None
    assert dl._test_report.reported_sinr is not None
    dl._test_report.reported_rank[uu] = rank
    for layer in range(rank):
        col = (basis + layer) % NUM_TX
        v = torch.zeros(NUM_TX, dtype=torch.complex64)
        v[col] = 1.0
        dl._test_report.reported_precoder[uu, :, layer, 0, rank - 1] = v
        dl._test_report.reported_sinr[uu, layer, 0, rank - 1] = sinr


def _gen() -> torch.Generator:
    return torch.Generator().manual_seed(0)


def _drop(
    num_cells: int, num_ues: int, serving: torch.Tensor, interferers: list[torch.Tensor] | None
) -> ChannelDrop:
    return cast(
        ChannelDrop,
        SimpleNamespace(
            serving_cell=serving,
            range_loss=torch.zeros(num_cells, num_ues, dtype=torch.float32),
            strong_interferers=interferers,
            states=[_accel(num_cells) for _ in range(num_ues)],
            r_cov_weak=torch.zeros(num_ues, dtype=torch.float32),
            r_cov_pow_cell_nfb=None,
        ),
    )


def _sim(
    dl: _ReportedLinkState,
    p: SimParams,
    *,
    num_cells: int,
    num_ues: int,
    arrivals: ArrivalSchedule | None = None,
    serving: torch.Tensor | None = None,
    interferers: list[torch.Tensor] | None = None,
) -> DownlinkSlotRuntime:
    if serving is None:
        serving = torch.zeros(num_ues, dtype=torch.float32)
    if interferers is None:
        interferers = [torch.zeros(0, dtype=torch.float32) for _ in range(num_ues)]
    state = initialize_downlink_slots(
        p, dl, interferers, feedback=FeedbackState(reports={"csirs": dl._test_report})
    )
    channel = StubChannelModel(p, NUM_RX, NUM_TX)
    drop = _drop(num_cells, num_ues, serving, interferers)
    for slot in range(p.num_slots):
        run_downlink_slot(
            p,
            state,
            drop,
            slot=slot,
            arrivals=arrivals,
            channel_model=cast(ChannelModel, channel),
            generator=_gen(),
        )
    return state


def test_downlink_slot_updates_the_requested_wall_clock_slot() -> None:
    dl = _state(1, 1, traffic_model=1)
    p = _params(1e-12, num_cells=1, num_ues=1, num_slots=2, traffic_model=1)
    _report(dl, 0)
    interferers = [torch.zeros(0, dtype=torch.float32)]
    state = initialize_downlink_slots(
        p, dl, interferers, feedback=FeedbackState(reports={"csirs": dl._test_report})
    )
    drop = _drop(1, 1, torch.zeros(1, dtype=torch.float32), interferers)
    run_downlink_slot(
        p,
        state,
        drop,
        slot=1,
        arrivals=assign_arrivals(
            [[0.0]],
            num_slots=2,
            slot_duration=p.slot_duration,
            size_bits=p.traffic_size_file,
        ),
        channel_model=cast(ChannelModel, StubChannelModel(p, NUM_RX, NUM_TX)),
        generator=_gen(),
    )

    assert state.cell_tbs[0, 0] == 0
    assert state.cell_tbs[0, 1] > 0
    assert state.last_slot == 1
    assert state.traffic_history is not None
    assert state.traffic_history.queued_bits.shape == (1, 2)
    assert dl.traffic.payload_state is not None
    assert state.traffic_history.queued_bits[0, 1] == dl.traffic.payload_state.queued_bits(0)

    with pytest.raises(ValueError, match="must follow"):
        run_downlink_slot(
            p,
            state,
            drop,
            slot=1,
            arrivals=None,
            channel_model=cast(ChannelModel, StubChannelModel(p, NUM_RX, NUM_TX)),
        )


# --------------------------------------------------------------------------- #
# 2. full-buffer single UE: ACK delivers TBS every slot, cumulative + per-slot
# --------------------------------------------------------------------------- #
def test_full_buffer_single_ue_delivers_every_slot() -> None:
    num_slots = 3
    dl = _state(1, 1)
    p = _params(1e-12, num_cells=1, num_ues=1, num_slots=num_slots)  # tiny noise -> ACK
    _report(dl, 0, rank=1, sinr=30.0, basis=0)
    stats = _sim(dl, p, num_cells=1, num_ues=1)

    assert float(stats.user_tbs[0]) > 0.0
    # cumulative delivered TBS == sum of per-slot cell deliveries.
    assert float(stats.cell_tbs[0].sum()) == pytest.approx(float(stats.user_tbs[0]))
    # one UE scheduled every slot in cell 0, allocation 0.
    assert torch.all(stats.num_ues[0, 0] == 1)
    assert torch.all(stats.num_layers[0, 0] == 1)
    assert stats.ru_factor is None  # full buffer -> no RU tracking
    assert stats.traffic_history is None


def test_full_buffer_nack_retries_the_original_process_when_due() -> None:
    dl = _state(1, 1)
    p = _params(1e12, num_cells=1, num_ues=1, num_slots=5)
    _report(dl, 0, rank=1, sinr=30.0, basis=0)

    stats = _sim(dl, p, num_cells=1, num_ues=1)

    assert stats.user_tbs.tolist() == [0.0]
    assert not bool(stats.cell_tbs.any())
    assert stats.scheduler_decisions.process_id[0, 0].tolist() == [0, 1, 2, 3, 0]
    assert stats.scheduler_decisions.is_retransmission[0, 0].tolist() == [
        False,
        False,
        False,
        False,
        True,
    ]
    assert int(dl.harq.initial_slot[0, 0]) == 0
    assert int(dl.harq.num_attempts[0, 0]) == 2
    assert int(dl.harq.retransmission_slots[0, 0, 0]) == 4
    assert int(dl.harq.sinr_cols[0, 0]) == 2


def test_downlink_slots_capture_completed_scheduler_decisions() -> None:
    dl = _state(1, 1)
    p = _params(1e-12, num_cells=1, num_ues=1, num_slots=2)
    _report(dl, 0, rank=1, sinr=30.0, basis=0)

    state = _sim(dl, p, num_cells=1, num_ues=1)
    decisions = state.scheduler_decisions

    assert torch.all(decisions.eligible)
    assert torch.all(torch.isfinite(decisions.priority))
    assert torch.equal(decisions.queue_position, torch.zeros((1, 2), dtype=torch.int32))
    assert torch.all(torch.isinf(decisions.buffer_bits))
    assert torch.equal(decisions.spatial_position, torch.zeros((1, 1, 2), dtype=torch.int32))
    assert torch.all(decisions.process_id >= 0)
    assert torch.equal(decisions.rank[:, 0], torch.ones((1, 1, 2), dtype=torch.int16))
    assert torch.equal(decisions.rank[:, 1], torch.zeros((1, 1, 2), dtype=torch.int16))
    assert torch.all(decisions.mcs[:, 0] > 0)
    assert torch.all(decisions.tbs[:, 0] > 0)


# --------------------------------------------------------------------------- #
# 3. full-buffer NACK: retransmission is scheduled & paired across slots
# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
# 4. schedule-then-receive ordering: a 2nd cell's interference covariance is
#    built from this slot's served UEs (all cells scheduled before any receive)
# --------------------------------------------------------------------------- #
def test_two_cell_two_ue_runs_and_collects_stats() -> None:
    num_slots = 2
    dl = _state(2, 2)
    p = _params(1e-12, num_cells=2, num_ues=2, num_slots=num_slots)
    _report(dl, 0, rank=1, sinr=30.0, basis=0)
    _report(dl, 1, rank=1, sinr=30.0, basis=1)
    serving = torch.tensor([0.0, 1.0], dtype=torch.float32)  # UE0->cell0, UE1->cell1
    stats = _sim(
        dl,
        p,
        num_cells=2,
        num_ues=2,
        serving=serving,
        interferers=[torch.tensor([1.0]), torch.tensor([0.0])],
    )
    assert stats.num_ues.shape == (N_ALLOC, 2, num_slots)
    assert int(stats.num_ues[0, 0].sum()) >= 1 and int(stats.num_ues[0, 1].sum()) >= 1
    assert float(stats.cell_tbs.sum()) > 0.0


# --------------------------------------------------------------------------- #
# 5. NFB: arrival-based activity, resource utilization, queued payload and latency
# --------------------------------------------------------------------------- #
def test_nfb_arrival_activates_ru_and_counter() -> None:
    num_slots = 4
    dl = _state(1, 1, traffic_model=1)
    p = _params(
        1e-12, num_cells=1, num_ues=1, num_slots=num_slots, traffic_model=1, csi_rate=1000.0
    )
    _report(dl, 0, rank=1, sinr=30.0, basis=0)
    # arrival at slot 2 only (slot 1 has no active UE -> nothing scheduled/received).
    arrivals = assign_arrivals(
        [[p.slot_duration]],
        num_slots=num_slots,
        slot_duration=p.slot_duration,
        size_bits=p.traffic_size_file,
    )
    stats = _sim(dl, p, num_cells=1, num_ues=1, arrivals=arrivals)

    assert stats.ru_factor is not None
    assert float(stats.ru_factor[0, 0]) == 0.0  # slot 1: nobody active/scheduled
    assert int(stats.num_ues[0, 0, 0]) == 0
    assert float(stats.ru_factor[0, 1]) == 1.0  # slot 2: one allocation used
    assert float(stats.user_tbs[0]) > 0.0  # delivered after arrival
    assert float(dl.traffic.file_size_remaining[0]) < p.traffic_size_file


def test_nfb_overlapping_packets_survive_scheduling_between_arrivals() -> None:
    dl = _state(1, 1, traffic_model=1)
    p = _params(1e-12, num_cells=1, num_ues=1, num_slots=3, traffic_model=1)
    _report(dl, 0, rank=1, sinr=30.0, basis=0)
    arrivals = assign_arrivals(
        [[0.0, p.slot_duration, p.slot_duration]],
        num_slots=p.num_slots,
        slot_duration=p.slot_duration,
        size_bits=p.traffic_size_file,
    )
    stats = _sim(dl, p, num_cells=1, num_ues=1, arrivals=arrivals)
    assert isinstance(dl.traffic.file_queues, FilePayloadState)
    pending = dl.traffic.file_queues.pending_files(0)
    assert [event.file_id for event, _ in pending] == [0, 1, 2]
    assert pending[0][1] < p.traffic_size_file
    assert [remaining for _, remaining in pending[1:]] == [p.traffic_size_file] * 2
    assert dl.traffic.file_queues.queued_bits(0) + int(stats.user_tbs[0]) == 3 * p.traffic_size_file


# --------------------------------------------------------------------------- #
# 6. SimResults throughput derivation (unit-level)
# --------------------------------------------------------------------------- #
def test_sim_results_throughput_math() -> None:
    num_slots, slot_dur = 10, 0.5e-3
    user_tbs = torch.tensor([[1000.0, 2000.0]])  # (1 trial, 2 UEs)
    cell_tbs = torch.zeros(1, 1, num_slots)
    cell_tbs[0, 0, :2] = torch.tensor([1500.0, 1500.0])  # 3000 bits over the trial
    res = SimResults(
        user_tbs=user_tbs,
        cell_tbs=cell_tbs,
        num_layers=torch.zeros(1, N_ALLOC, 1, num_slots),
        num_ues=torch.zeros(1, N_ALLOC, 1, num_slots),
        serving_cell=torch.zeros(1, 2, dtype=torch.long),
        ru_factor=None,
        slot_duration=slot_dur,
        num_slots=num_slots,
    )
    t = num_slots * slot_dur
    assert res.total_time == pytest.approx(t)
    assert res.ue_throughput().tolist() == pytest.approx([1000.0 / t, 2000.0 / t])
    assert res.cell_throughput().tolist() == pytest.approx([3000.0 / t])
    assert res.mean_ru() is None


# --------------------------------------------------------------------------- #
# 7. end-to-end smoke: outputs are finite, non-negative, and within rank bounds
# --------------------------------------------------------------------------- #
def test_simulate_dl_outputs_finite_nonneg_and_layer_bounded() -> None:
    num_slots = 3
    num_ues = 3
    dl = _state(1, num_ues)
    p = _params(1e-12, num_cells=1, num_ues=num_ues, num_slots=num_slots)  # tiny noise -> ACK
    for uu in range(num_ues):
        _report(dl, uu, rank=1, sinr=30.0, basis=uu % NUM_TX)
    stats = _sim(dl, p, num_cells=1, num_ues=num_ues)

    # throughput bookkeeping is finite and non-negative.
    assert bool(torch.isfinite(stats.user_tbs).all()) and float(stats.user_tbs.min()) >= 0.0
    assert bool(torch.isfinite(stats.cell_tbs).all()) and float(stats.cell_tbs.min()) >= 0.0
    # cumulative delivered TBS == sum of per-slot cell deliveries.
    assert float(stats.cell_tbs.sum()) == pytest.approx(float(stats.user_tbs.sum()))

    # scheduler layers/UE counts within structural bounds, and >=1 layer per UE.
    assert float(stats.num_layers.max()) <= NUM_TX + 1e-9
    assert float(stats.num_ues.max()) <= num_ues + 1e-9
    assert bool((stats.num_layers >= stats.num_ues - 1e-9).all())
    assert float(stats.num_ues.min()) >= 0.0

    # SimResults throughput derivation stays finite/non-negative.
    res = SimResults(
        user_tbs=stats.user_tbs.unsqueeze(0),
        cell_tbs=stats.cell_tbs.unsqueeze(0),
        num_layers=stats.num_layers.unsqueeze(0),
        num_ues=stats.num_ues.unsqueeze(0),
        serving_cell=torch.zeros(1, num_ues, dtype=torch.long),
        ru_factor=None,
        slot_duration=p.slot_duration,
        num_slots=num_slots,
    )
    assert bool((res.ue_throughput() >= 0).all()) and bool(
        torch.isfinite(res.ue_throughput()).all()
    )
    assert bool((res.cell_throughput() >= 0).all())


def test_sim_results_mean_ru() -> None:
    res = SimResults(
        user_tbs=torch.zeros(1, 1),
        cell_tbs=torch.zeros(1, 2, 5),
        num_layers=torch.zeros(1, N_ALLOC, 2, 5),
        num_ues=torch.zeros(1, N_ALLOC, 2, 5),
        serving_cell=torch.zeros(1, 1, dtype=torch.long),
        ru_factor=torch.ones(1, 2, 5),
        slot_duration=SLOT_DUR,
        num_slots=5,
    )
    # all (cell, slot) used 1 allocation out of N_ALLOC -> 100/N_ALLOC %.
    assert res.mean_ru() == pytest.approx(100.0 / N_ALLOC)
