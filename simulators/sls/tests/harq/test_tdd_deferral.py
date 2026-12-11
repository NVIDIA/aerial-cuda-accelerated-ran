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


from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Any, Literal, cast

import pytest
import torch

import aerial_sls.sim as sim_module
from _sim_params import sim_params
from aerial_sls import Harq, RuntimeContext, SimConfig, Simulation
from aerial_sls.harq.chase import ChaseHarq
from aerial_sls.harq.ir import HarqIr
from aerial_sls.harq.mac import next_eligible_slot, retry_dates
from aerial_sls.harq.params import HarqParams
from aerial_sls.harq.protocol import HarqModel, HarqStepInput
from aerial_sls.harq.transmission import transmission_identity
from aerial_sls.link_adaptation import LinkAdaptationModel
from aerial_sls.scheduler.metadata import SchedulerDecisionHistory
from aerial_sls.scheduler.model import SchedulerModel
from aerial_sls.sim import _slot_harq_update
from aerial_sls.state import HarqState, LinkState, ScheduleState, init_link_state

from .test_history import _schedule, _state

REAL = torch.float32

PATTERN = tuple("DDDSUUDDDD")


@pytest.mark.parametrize("duplex,expected", [("FDD", [5, 8, 11]), ("TDD", [5, 10, 15])])
def test_public_retry_delay_reaches_fdd_and_tdd_timing(duplex: str, expected: list[int]) -> None:
    params = Simulation(
        runtime=RuntimeContext(device="cpu"),
        harq=Harq(mode="chase", min_delay_slots=3),
        sim=SimConfig(duplex=duplex, tdd_pattern="DDDSU" if duplex == "TDD" else None),
    ).build_params(num_slots=1)

    assert params.harq.retransmission_delay_slots == 3
    pattern = tuple(params.tdd_pattern) if duplex == "TDD" else None
    assert (
        retry_dates(
            2, 3, retx_delay=params.harq.retransmission_delay_slots, pattern=pattern, direction="dl"
        )
        == expected
    )


@pytest.mark.parametrize(
    ("direction", "nominal", "expected"),
    [("dl", 3, 6), ("ul", 2, 4), ("dl", 13, 16), ("ul", 9, 14)],
)
def test_next_eligible_slot(direction: Literal["dl", "ul"], nominal: int, expected: int) -> None:
    assert next_eligible_slot(PATTERN, direction, nominal) == expected


@pytest.mark.parametrize(
    ("transmission_slot", "delay", "pattern", "direction", "expected"),
    [
        (0, 4, None, "dl", [4, 8, 12, 16]),
        (0, 4, None, "ul", [4, 8, 12, 16]),
        (0, 4, PATTERN, "dl", [6, 10, 16, 20]),
        (8, 4, None, "dl", [12, 16, 20, 24]),
        (8, 4, None, "ul", [12, 16, 20, 24]),
        (8, 4, PATTERN, "dl", [12, 16, 20, 26]),
        (8, 4, PATTERN, "ul", [14, 24, 34, 44]),
        (2, 1, PATTERN, "dl", [6, 7, 8, 9]),
    ],
)
def test_retry_dates_start_after_the_transmission_and_chain_eligible_slots(
    transmission_slot: int,
    delay: int,
    pattern: tuple[str, ...] | None,
    direction: Literal["dl", "ul"],
    expected: list[int],
) -> None:
    assert (
        retry_dates(
            transmission_slot,
            len(expected),
            retx_delay=delay,
            pattern=pattern,
            direction=direction,
        )
        == expected
    )


@pytest.mark.parametrize("pattern", [None, PATTERN])
def test_no_future_retry_opportunities_return_no_dates(pattern: tuple[str, ...] | None) -> None:
    assert retry_dates(3, 0, retx_delay=4, pattern=pattern, direction="dl") == []


@pytest.mark.parametrize("model_type", [ChaseHarq, HarqIr])
@pytest.mark.parametrize(
    ("direction", "expected"),
    [("dl", [12, 16, 20, 26]), ("ul", [14, 24, 34, 44])],
)
def test_first_nack_defers_retries_to_eligible_slots(
    model_type: type[ChaseHarq] | type[HarqIr], direction: Literal["dl", "ul"], expected: list[int]
) -> None:
    p = sim_params(num_tiers=0, num_ues_cell=1, num_slots=10, build_codebook=False)
    state = init_link_state(p, direction).harq
    state.process_occupied[0, 0] = True
    entry = HarqStepInput(
        uu=0,
        cp=0,
        is_harq=1,
        n_attempts=0,
        sinr_f=torch.ones(12, 1, dtype=REAL),
        slot=8,
        payload_bits=500.0,
        coded_tbs=500.0,
        prb_inds=[0],
        ri_harq=1,
        mcs_ue=10,
    )

    model_type(cast(HarqParams, SimpleNamespace(**vars(p.harq)))).step(
        state,
        [entry],
        retx_delay=4,
        max_retrans=4,
        pattern=PATTERN,
        direction=direction,
    )

    assert state.retransmission_slots[0, 0].tolist() == expected


@pytest.mark.parametrize("model_type", [ChaseHarq, HarqIr])
@pytest.mark.parametrize("direction", ["dl", "ul"])
@pytest.mark.parametrize(
    ("use_tdd", "expected"), [(False, [4, 8, 12, 16]), (True, [5, 10, 15, 20])]
)
def test_first_transmission_at_slot_zero_retains_its_identity(
    model_type: type[ChaseHarq] | type[HarqIr],
    direction: Literal["dl", "ul"],
    use_tdd: bool,
    expected: list[int],
) -> None:
    p = sim_params(num_tiers=0, num_ues_cell=1, build_codebook=False, build_phy=False)
    state = init_link_state(p, direction).harq
    state.process_occupied[0, 0] = True
    pattern = tuple("DDDSU" if direction == "dl" else "UUDDS") if use_tdd else None
    entry = HarqStepInput(
        uu=0,
        cp=0,
        is_harq=1,
        n_attempts=0,
        sinr_f=torch.ones(12, 1, dtype=REAL),
        slot=0,
        payload_bits=90,
        coded_tbs=100,
        prb_inds=[0],
        ri_harq=1,
        mcs_ue=8,
    )
    model_type(p.harq).step(
        state, [entry], retx_delay=4, max_retrans=4, pattern=pattern, direction=direction
    )

    assert state.retransmission_slots[0, 0].tolist() == expected
    identity = transmission_identity(state, 0, 0)
    assert identity.initial_slot == 0
    assert int(state.num_attempts[0, 0]) == 1

    state.release_process(0, 0)
    state.process_occupied[0, 0] = True
    reused = replace(entry, slot=10)
    model_type(p.harq).step(
        state, [reused], retx_delay=4, max_retrans=4, pattern=pattern, direction=direction
    )
    assert transmission_identity(state, 0, 0).initial_slot == 10
    assert transmission_identity(state, 0, 0) != identity


@pytest.mark.parametrize(
    ("pattern", "delay", "expected"),
    [
        (PATTERN, 1, [6, 7, 8, 9]),
        (None, 4, [6, 10, 14, 18]),
    ],
)
def test_retry_dates_use_the_receiver_slot_directly(
    pattern: tuple[str, ...] | None, delay: int, expected: list[int]
) -> None:
    p = sim_params(num_tiers=0, num_ues_cell=1, num_slots=10, build_codebook=False)
    state = init_link_state(p, "dl").harq
    state.process_occupied[0, 0] = True
    entry = HarqStepInput(
        uu=0,
        cp=0,
        is_harq=1,
        n_attempts=0,
        sinr_f=torch.ones(12, 1, dtype=REAL),
        slot=2,
        payload_bits=500.0,
        coded_tbs=500.0,
        prb_inds=[0],
        ri_harq=1,
        mcs_ue=10,
    )

    ChaseHarq(p.harq).step(
        state,
        [entry],
        retx_delay=delay,
        max_retrans=4,
        pattern=pattern,
        direction="dl",
    )

    assert state.retransmission_slots[0, 0].tolist() == expected


@pytest.mark.parametrize(
    ("simulation_mode", "expected_pattern"),
    [(1, None), (2, None), (3, PATTERN), (4, PATTERN), (5, PATTERN)],
)
@pytest.mark.parametrize("delay", [1, 4])
def test_downlink_scheduling_and_reception_share_harq_timing(
    monkeypatch: pytest.MonkeyPatch,
    simulation_mode: int,
    expected_pattern: tuple[str, ...] | None,
    delay: int,
) -> None:
    p, link = _state()
    p.simulation_mode = simulation_mode
    p.tdd_pattern = "DDDSUUDDDD"
    p.harq = replace(p.harq, retransmission_delay_slots=delay)
    _schedule(link, [(4, [(0, 0)])])
    events = []
    timing = {}
    commit_dynamic = sim_module.commit_dynamic_schedule

    class DecisionHistorySpy:
        def record_slot(self, slot: int, cells: int, link: LinkState) -> None:
            assert slot == 7
            assert link.harq.scheduling_prepared
            assert int(link.harq.initial_slot[0, 0]) == -1
            assert bool((link.harq.new_process >= 0).any())
            events.append("metadata")

    def capture_completion(
        harq: HarqState,
        schedule: ScheduleState,
        *,
        slot: int,
        retx_delay: int,
        pattern: tuple[str, ...] | None,
    ) -> None:
        assert slot == 7
        assert not harq.scheduling_prepared
        assert int(harq.initial_slot[0, 0]) == 7
        assert harq.allocation_history is not None
        assert harq.allocation_history.get(transmission_identity(harq, 0, 0)) is not None
        timing["completion"] = (retx_delay, pattern)
        commit_dynamic(harq, schedule, slot=slot, retx_delay=retx_delay, pattern=pattern)
        assert bool((harq.due_processes == -1).all())
        assert bool((harq.new_process == -1).all())
        events.append("completion")

    class HarqSpy:
        def step(self, dl: HarqState, inputs: list[HarqStepInput], **kwargs: Any) -> list[float]:
            timing["reception"] = (kwargs["retx_delay"], kwargs["pattern"])
            assert kwargs["direction"] == "dl"
            events.append("reception")
            return []

    monkeypatch.setattr(sim_module, "_run_cells", lambda *args: [])
    monkeypatch.setattr(sim_module, "commit_dynamic_schedule", capture_completion)

    sim_module._slot_schedule(
        p,
        link,
        torch.zeros(p.num_ues, dtype=torch.long),
        p.num_cells,
        0,
        7,
        {},
        cast(SchedulerModel, object()),
        cast(LinkAdaptationModel, SimpleNamespace(illa=None)),
        cast(SchedulerDecisionHistory | None, DecisionHistorySpy()),
    )
    _slot_harq_update(cast(HarqModel, HarqSpy()), link, p, [])

    assert timing == {
        "completion": (delay, expected_pattern),
        "reception": (delay, expected_pattern),
    }
    assert events == ["metadata", "completion", "reception"]
