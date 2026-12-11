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

from types import SimpleNamespace
from typing import Literal, cast

import pytest
import torch

from _sim_params import sim_params
from aerial_sls.channel.model import ChannelDrop
from aerial_sls.feedback.process import CsiFeedbackReport
from aerial_sls.sim_params import SimParams
from aerial_sls.state import (
    EMPTY_SLOT,
    FrequencyInstance,
    SimulationState,
    init_link_state,
    init_sim_state,
)


@pytest.mark.parametrize(
    ("start", "length", "shape", "message"),
    [
        (-1, 2, (4, 1), "prb_start"),
        (0, 0, (4, 1), "prb_length"),
        (0, 2, (4,), "2-D or PRB-resolved 3-D"),
        (0, 2, (2, 4, 1, 1), "2-D or PRB-resolved 3-D"),
        (0, 2, (3, 4, 1), "length must equal prb_length"),
    ],
)
def test_frequency_instance_rejects_invalid_extent_or_precoder(
    start: int,
    length: int,
    shape: tuple[int, ...],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        FrequencyInstance(0, start, length, torch.zeros(shape, dtype=torch.complex64))


def _state(direction: str = "both") -> tuple[SimParams, SimulationState, SimpleNamespace]:
    mode = {"dl": 3, "ul": 4, "both": 5}[direction]
    p = sim_params(
        simulation_mode=mode,
        tdd_pattern="DDDSUUDDDD",
        num_tiers=0,
        num_ues_cell=2,
        harq_mode="ir",
    )
    serving_cell = torch.arange(p.num_ues) // p.num_ues_cell
    drop = SimpleNamespace(serving_cell=serving_cell)
    return p, init_sim_state(p, cast(ChannelDrop, drop)), drop


@pytest.mark.parametrize(
    ("direction", "has_dl", "has_ul"),
    [("dl", True, False), ("ul", False, True), ("both", True, True)],
)
def test_state_contains_only_configured_directions(
    direction: Literal["dl", "ul", "both"], has_dl: bool, has_ul: bool
) -> None:
    _, state, drop = _state(direction)

    assert state.serving_cell is drop.serving_cell
    assert (state.downlink is not None) is has_dl
    assert (state.uplink is not None) is has_ul


@pytest.mark.parametrize("direction", ["dl", "ul"])
def test_init_link_state_builds_the_canonical_direction(direction: Literal["dl", "ul"]) -> None:
    mode = {"dl": 1, "ul": 2}[direction]
    p = sim_params(simulation_mode=mode, num_tiers=0, num_ues_cell=2)

    link = init_link_state(p, direction)

    assert link.direction == direction
    assert link.schedule.served_ues.shape == (
        p.num_cells,
        p.max_num_ues_mu_mimo,
        p.num_prbgs,
    )
    assert link.harq.process_occupied.shape == (
        p.num_ues,
        p.harq.max_harq_processes,
    )


def test_links_share_one_harq_process_contract() -> None:
    p, state, _ = _state("dl")
    assert state.downlink is not None
    harq = state.downlink.harq

    assert harq.process_occupied.shape == (p.num_ues, p.harq.max_harq_processes)
    assert harq.allocation_mask.shape == (
        p.num_ues,
        p.harq.max_harq_processes,
        p.num_prbgs,
    )
    assert harq.num_attempts.shape == harq.process_occupied.shape
    assert harq.rank.shape == harq.process_occupied.shape
    assert harq.mcs.shape == harq.process_occupied.shape
    assert harq.coded_tbs.shape == harq.process_occupied.shape
    assert harq.payload_bits.shape == harq.process_occupied.shape


def test_directional_schedules_have_one_layout() -> None:
    p, state, _ = _state("both")
    assert state.downlink is not None and state.uplink is not None

    expected = (
        p.num_cells,
        p.max_tb_rank,
        p.max_num_ues_mu_mimo,
        p.num_prbgs,
    )
    for link in (state.downlink, state.uplink):
        assert link.schedule.rank.shape == expected
        assert link.schedule.mcs.shape == expected
        assert link.schedule.tbs.shape == expected
        assert link.schedule.served_processes.shape == link.schedule.served_ues.shape

    state.downlink.schedule.clear_cell(0)
    assert bool((state.downlink.schedule.served_ues[0] == EMPTY_SLOT).all())
    assert not bool(state.downlink.schedule.rank[0].any())


def test_traffic_and_pf_state_are_owned_by_each_link() -> None:
    p, first, _ = _state("both")
    _, second, _ = _state("both")
    assert first.downlink is not None and first.uplink is not None
    assert second.downlink is not None

    first.downlink.traffic.file_size_remaining[0] = 17

    assert second.downlink.traffic.file_size_remaining[0] == 0
    assert first.downlink.traffic.active_mask.dtype == torch.bool
    assert first.downlink.traffic.arrival_slot.dtype == torch.long
    assert torch.all(first.downlink.pf_average_tbs == 1e-3)


def test_canonical_state_uses_configured_device() -> None:
    _, state, _ = _state("both")
    assert state.downlink is not None and state.uplink is not None

    assert state.downlink.traffic.active_mask.device == torch.device("cpu")
    assert state.uplink.schedule.tbs.device == torch.device("cpu")


def test_uplink_harq_buffer_uses_uplink_combining_extent() -> None:
    p, state, _ = _state("both")
    assert state.downlink is not None and state.uplink is not None

    assert state.uplink.harq.sinr_buffer.shape[-2:] == (
        p.sched_alloc_size * 12,
        p.max_ue_rank * (p.harq.max_harq_retransmission + 1),
    )
    assert state.uplink.harq.sinr_buffer.numel() < state.downlink.harq.sinr_buffer.numel()


def test_feedback_histories_are_initialized_per_process_and_isolated_between_drops():
    p, first, _ = _state("dl")
    _, second, _ = _state("dl")
    expected = {process.source: [] for process in p.feedback_processes}

    assert first.feedback is not second.feedback
    assert first.feedback.occasion_slots == expected
    first.feedback.occasion_slots["csirs"].append(0)
    first.feedback.reports["csirs"] = cast(CsiFeedbackReport, object())

    assert second.feedback.occasion_slots == expected
    assert second.feedback.reports == {}
