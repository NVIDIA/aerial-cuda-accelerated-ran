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

"""Fast unit tests for the uplink slot kernel and results.

These tests bypass the expensive ``attach_ues_accel`` channel-generation path by
calling the slot kernel directly with synthetic zero-valued inputs, so they
complete in well under a second.
"""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

from _sim_params import sim_params
from aerial_sls import Channel, Csi, Phy, Scene, Scheduler, SimConfig, Simulation
from aerial_sls.feedback.process import CsiFeedbackReport, FeedbackProcess
from aerial_sls.feedback.state import FeedbackState
from aerial_sls.results import SimResults
from aerial_sls.runtime import RuntimeContext
from aerial_sls.sim import (
    UplinkSlotRuntime,
    _make_ul_warmup_fn,
    initialize_uplink_slots,
    run_uplink_slot,
)
from aerial_sls.sim_params import SimParams
from aerial_sls.state import LinkState, init_link_state


class ConstantChannel:
    def __init__(self, p: SimParams, value: float = 0) -> None:
        self.p = p
        self.value = value
        self.slots = []
        self.released = False

    def gen_slot(self, states: list[list[object]], islot: int) -> torch.Tensor:
        self.slots.append(islot)
        return torch.full(
            (
                self.p.num_ues,
                self.p.num_cells,
                self.p.size_fft,
                self.p.num_rx,
                self.p.num_tx,
            ),
            self.value,
            dtype=torch.complex128,
        )

    def release_slot_cache(self) -> None:
        self.released = True


def _tiny_p() -> SimParams:
    """1-cell (num_tiers=0), 2 UEs, 3 slots — minimal config for fast tests."""
    p = Simulation(
        Scene(num_tiers=0, num_ues_cell=2, bs_ant=(2, 2), bs_subarray=(1, 1), ue_ant=(1, 1)),
        channel=Channel(backend="native"),
        csi=Csi(type="srs", max_rank=1),
        phy=Phy(bandwidth_mhz=10),
        scheduler=Scheduler(allocation_size_rbs=4),
        sim=SimConfig(direction="ul", num_slots=3),
        runtime=RuntimeContext(device="cpu"),
    ).build_params()
    p.feedback_processes = ()
    return p


def _feedback(p: SimParams) -> CsiFeedbackReport:
    precoder = torch.zeros(
        p.num_ues,
        p.num_rx,
        p.max_ue_rank,
        p.sched_alloc_size,
        p.num_prbgs,
        dtype=torch.complex64,
    )
    effective = torch.zeros(
        p.num_ues,
        p.num_tx,
        p.max_ue_rank,
        p.sched_alloc_size,
        p.num_prbgs,
        dtype=torch.complex64,
    )
    for ue in range(p.num_ues):
        precoder[ue, 0, 0] = 1
        effective[ue, ue % p.num_tx, 0] = 1
    return CsiFeedbackReport(
        source="srs",
        measured_direction="ul",
        updated_slot=-1,
        channel_estimate=None,
        reported_precoder=precoder,
        reported_rank=torch.ones(p.num_ues, p.num_prbgs, dtype=torch.long),
        effective_channel=effective,
    )


def test_uplink_warmup_expands_allocation_granular_channels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = SimpleNamespace(
        runtime=RuntimeContext(device="cpu", dtype=torch.float64),
        num_prbgs=2,
        sched_alloc_size=1,
        subcarrier_inds=torch.arange(24),
        freq_granularity="prbg",
    )
    channel = torch.arange(3 * 2 * 2 * 4).reshape(3, 2, 2, 4).to(torch.complex128)
    monkeypatch.setattr(
        "aerial_sls.sim.generate_user_feedback_ul",
        lambda _p, _loss, h_fd, *_args, **_kwargs: h_fd,
    )
    warmup = _make_ul_warmup_fn(
        cast(SimParams, p),
        range_loss_ul=torch.zeros(3, 1),
        tx_powers=torch.zeros(1),
        r_cov_ul=torch.ones(3),
    )

    h_fd = cast(Callable[..., torch.Tensor], warmup)(p, 0, None, channel, 1)

    assert h_fd.shape == (4, 2, 24)
    assert torch.equal(h_fd[..., :12], h_fd[..., :1].expand(-1, -1, 12))


def _run_uplink(
    p: SimParams,
    ul: LinkState,
    channel: ConstantChannel,
    *,
    generator: torch.Generator | None = None,
) -> UplinkSlotRuntime:
    serving_cell = torch.zeros(p.num_ues, dtype=torch.long)
    state = initialize_uplink_slots(
        p,
        ul,
        serving_cell,
        torch.full((p.num_ues,), 23.0),
        None,
        feedback=FeedbackState(
            reports={"srs": _feedback(p)},
            occasion_slots={process.source: [] for process in p.feedback_processes},
        ),
    )
    h_slot = None
    for slot in range(p.num_slots):
        if slot % p.channel_coherence_slots == 0:
            h_slot = channel.gen_slot([], slot + 1)
        run_uplink_slot(
            p,
            state,
            slot=slot,
            h_slot=h_slot,
            range_loss_ul=torch.full((p.num_cells, p.num_ues), 80.0),
            r_cov_ul_weak=p.noise_floor_sc_ul * torch.ones(p.num_cells, p.num_ues),
            generator=generator,
        )
    channel.release_slot_cache()
    return state


@pytest.mark.parametrize("granularity", ["subcarrier", "prbg"])
@pytest.mark.parametrize("channel_present", [False, True])
def test_uplink_slot_delivery_uses_only_the_reciprocal_serving_channels(
    granularity: str, channel_present: bool
) -> None:
    p = _tiny_p()
    p.freq_granularity = granularity
    bins = p.size_fft if granularity == "subcarrier" else p.num_prbgs
    serving = torch.zeros(p.num_ues, bins, p.num_rx, p.num_tx, dtype=torch.complex64)
    if channel_present:
        for ue in range(p.num_ues):
            serving[ue, :, 0, ue] = 1
    dense = torch.full(
        (p.num_ues, p.num_cells, bins, p.num_rx, p.num_tx), 1000j, dtype=torch.complex64
    )
    dense[:, 0] = serving
    states = []

    for channel_input in ({"h_slot": dense}, {"h_serving": serving}):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            runtime = initialize_uplink_slots(
                p,
                init_link_state(p, "ul"),
                torch.zeros(p.num_ues, dtype=torch.long),
                torch.full((p.num_ues,), 23.0),
                None,
                feedback=FeedbackState(reports={"srs": _feedback(p)}),
            )
            for slot in range(p.num_slots):
                run_uplink_slot(
                    p,
                    runtime,
                    slot=slot,
                    **channel_input,
                    range_loss_ul=torch.full((p.num_cells, p.num_ues), 80.0),
                    r_cov_ul_weak=torch.full((p.num_cells, p.num_ues), p.noise_floor_sc_ul),
                    generator=torch.Generator().manual_seed(42),
                )
        states.append(runtime)

    dense_result, serving_result = states
    assert dense_result.user_tbs.shape == (p.num_ues,)
    assert dense_result.cell_tbs.shape == (p.num_cells, p.num_slots)
    assert dense_result.num_layers.shape == (p.num_prbgs, p.num_cells, p.num_slots)
    assert bool(dense_result.num_ues.any())
    torch.testing.assert_close(dense_result.user_tbs, serving_result.user_tbs, rtol=0, atol=0)
    torch.testing.assert_close(dense_result.cell_tbs, serving_result.cell_tbs, rtol=0, atol=0)
    torch.testing.assert_close(dense_result.num_layers, serving_result.num_layers, rtol=0, atol=0)
    if channel_present:
        assert bool((dense_result.user_tbs > 0).all())
        assert dense_result.cell_tbs.sum().item() == pytest.approx(
            dense_result.user_tbs.sum().item()
        )
    else:
        assert not bool(dense_result.user_tbs.any())
        assert not bool(dense_result.cell_tbs.any())


def test_uplink_slot_records_the_wall_clock_slot(monkeypatch: pytest.MonkeyPatch) -> None:
    p = _tiny_p()
    serving_cell = torch.zeros(p.num_ues, dtype=torch.long)
    state = initialize_uplink_slots(
        p,
        init_link_state(p, "ul"),
        serving_cell,
        torch.full((p.num_ues,), 23.0),
        None,
        feedback=FeedbackState(
            reports={"srs": _feedback(p)},
            occasion_slots={process.source: [] for process in p.feedback_processes},
        ),
    )

    def receive(
        *args: Any,
        user_tbs: torch.Tensor,
        ues_cell: torch.Tensor,
        tx_powers: torch.Tensor,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, None]:
        delivered = user_tbs.clone()
        delivered[ues_cell] += 1
        return delivered, tx_powers, None, None

    monkeypatch.setattr("aerial_sls.sim.receiver_cell_ul", receive)
    h_slot = ConstantChannel(p, value=1).gen_slot([], 2)
    run_uplink_slot(
        p,
        state,
        slot=1,
        h_slot=h_slot,
        range_loss_ul=torch.full((p.num_cells, p.num_ues), 80.0),
        r_cov_ul_weak=p.noise_floor_sc_ul * torch.ones(p.num_cells, p.num_ues),
    )

    assert state.cell_tbs[0].tolist() == [0, p.num_ues, 0]

    with pytest.raises(ValueError, match="must follow"):
        run_uplink_slot(
            p,
            state,
            slot=1,
            h_slot=h_slot,
            range_loss_ul=torch.full((p.num_cells, p.num_ues), 80.0),
            r_cov_ul_weak=p.noise_floor_sc_ul * torch.ones(p.num_cells, p.num_ues),
        )


@pytest.mark.parametrize("rank_mode", ["locked", "free"])
def test_uplink_feedback_receives_post_reception_measurements(
    monkeypatch: pytest.MonkeyPatch, rank_mode: str
) -> None:
    p = _tiny_p()
    p.harq.retx_csi_rank = rank_mode
    p.feedback_processes = (FeedbackProcess("srs", 2, 2, 1, ("U",)),)
    ul = init_link_state(p, "ul")
    locked_rank = torch.ones(p.num_ues, p.num_prbgs, dtype=torch.long)
    events = []
    rank_reads = []

    def read_rank() -> torch.Tensor:
        rank_reads.append(True)
        return locked_rank

    def receive(
        *args: Any, user_tbs: torch.Tensor, tx_powers: torch.Tensor, **kwargs: Any
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, None]:
        events.append("receive")
        covariance = torch.full((p.num_prbgs,), 10.0 + len(events))
        return user_tbs, tx_powers + 1, covariance, None

    def update(_p: SimParams, **kwargs: Any) -> None:
        events.append("feedback")
        assert kwargs["slot"] == 1
        torch.testing.assert_close(kwargs["tx_powers"], torch.full((p.num_ues,), 25.0))
        torch.testing.assert_close(
            kwargs["feedback_covariance"][0],
            torch.full((p.num_prbgs,), 12.0),
        )
        torch.testing.assert_close(
            kwargs["feedback_covariance"][1:],
            torch.full((p.num_cells - 1, p.num_prbgs), p.noise_floor_sc_ul),
        )
        if rank_mode == "locked":
            assert kwargs["locked_rank"] is locked_rank
        else:
            assert kwargs["locked_rank"] is None

    monkeypatch.setattr(ul.harq, "rank_by_allocation", read_rank)
    monkeypatch.setattr("aerial_sls.sim.receiver_cell_ul", receive)
    monkeypatch.setattr("aerial_sls.sim.update_uplink_feedback", update)

    _run_uplink(p, ul, ConstantChannel(p), generator=torch.Generator().manual_seed(42))

    assert events == ["receive", "receive", "feedback", "receive"]
    assert len(rank_reads) == (1 if rank_mode == "locked" else 0)


def test_uplink_nfb_is_rejected_explicitly() -> None:
    p = sim_params(
        num_tiers=0,
        num_ues_cell=1,
        num_slots=1,
        simulation_mode=2,
        traffic_model=1,
    )

    with pytest.raises(NotImplementedError, match="uplink NFB"):
        initialize_uplink_slots(
            p,
            init_link_state(p, "ul"),
            torch.zeros(p.num_ues, dtype=torch.long),
            torch.full((p.num_ues,), 23.0),
            None,
            feedback=FeedbackState(
                reports={"srs": _feedback(p)},
                occasion_slots={process.source: [] for process in p.feedback_processes},
            ),
        )


def test_ul_sim_results_properties() -> None:
    """SimResults convenience methods return correct shapes for UL results."""
    n_trials, nu, nc, ns, na = 2, 4, 3, 5, 2
    results = SimResults(
        user_tbs=torch.zeros(n_trials, nu),
        cell_tbs=torch.zeros(n_trials, nc, ns),
        num_layers=torch.zeros(n_trials, na, nc, ns),
        num_ues=torch.zeros(n_trials, na, nc, ns),
        serving_cell=torch.zeros(n_trials, nu, dtype=torch.long),
        ru_factor=None,
        slot_duration=5e-4,
        num_slots=ns,
        direction="ul",
    )
    tput = results.ue_throughput()
    assert tput.shape == (n_trials * nu,)
    assert (tput >= 0).all()
    cell_tput = results.cell_throughput()
    assert cell_tput.shape == (n_trials * nc,)
    assert results.uplink is not None and results.downlink is None
    assert results.slot_types == ("U",) * ns
