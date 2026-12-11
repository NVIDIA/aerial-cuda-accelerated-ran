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

"""Original HARQ layouts survive relocation and distinguish recycled process IDs."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import cast

import pytest
import torch

from _sim_params import sim_params
from aerial_sls import Scheduler
from aerial_sls.harq.history import HarqAllocationHistory, HarqAllocationRef
from aerial_sls.harq.mac import commit_harq_schedule, step_harq
from aerial_sls.harq.protocol import HarqStepInput
from aerial_sls.harq.transmission import HarqTransmissionId, transmission_identity
from aerial_sls.link_adaptation import LinkAdaptationModel
from aerial_sls.scheduler.baseline.scheduler import BaselinePfScheduler
from aerial_sls.sim import _slot_schedule
from aerial_sls.sim_params import SimParams
from aerial_sls.state import LinkState, init_link_state

REAL = torch.float32


def _state(*, algorithm: str = "baseline", mode: str = "chase") -> tuple[SimParams, LinkState]:
    p = sim_params(
        num_tiers=0,
        num_ues_cell=2,
        bw_dl_mhz=20,
        harq_mode=mode,
        build_codebook=False,
        build_phy=False,
    )
    p.scheduler = Scheduler(algorithm=algorithm)
    return p, init_link_state(p, "dl")


def _history(link: LinkState, ue: int, process: int) -> HarqAllocationHistory:
    assert link.harq.allocation_history is not None
    history = link.harq.allocation_history.get(transmission_identity(link.harq, ue, process))
    assert history is not None
    return history


def _schedule(
    link: LinkState, groups: list[tuple[int, list[tuple[int, int]]]], *, start: int = 0
) -> None:
    schedule = link.schedule
    schedule.clear_cell(0)
    for allocation, (width, members) in enumerate(groups):
        assert schedule.prb_start is not None
        schedule.prb_start[0, allocation] = start
        assert schedule.prb_length is not None
        schedule.prb_length[0, allocation] = width
        for position, (ue, process) in enumerate(members):
            schedule.served_ues[0, position, allocation] = ue
            schedule.served_processes[0, position, allocation] = process
            schedule.rank[0, 0, position, allocation] = 1 + ue % 2
            schedule.mcs[0, 0, position, allocation] = 8 + ue
            schedule.tbs[0, 0, position, allocation] = 100 + ue
            assert schedule.payload_bits is not None
            schedule.payload_bits[0, 0, position, allocation] = 90 + ue
        start += width


def test_history_records_original_widths_and_specific_partner_allocations() -> None:
    _, link = _state()
    groups = [(4, [(0, 0), (1, 2)]), (5, [(0, 0), (1, 2)]), (6, [(0, 0)])]
    _schedule(link, groups)
    commit_harq_schedule(link.harq, link.schedule, slot=7)
    first = _history(link, 0, 0)
    partner = _history(link, 1, 2)

    assert first.identity.initial_slot == 7
    assert tuple(
        float(getattr(link.harq, field)[0, 0])
        for field in ("rank", "mcs", "coded_tbs", "payload_bits")
    ) == (1, 8, 100, 90)
    assert tuple(a.prb_length for a in first.allocations) == (4, 5, 6)
    assert first.allocations[0].partners == (HarqAllocationRef(partner.identity, 0),)
    assert first.allocations[1].partners == (HarqAllocationRef(partner.identity, 1),)
    assert first.allocations[2].partners == ()
    assert partner.allocations[1].partners == (HarqAllocationRef(first.identity, 1),)

    _schedule(link, groups, start=12)
    commit_harq_schedule(link.harq, link.schedule, slot=11)
    assert _history(link, 0, 0) is first


def test_recycled_processes_do_not_become_the_original_partner() -> None:
    _, link = _state()
    _schedule(link, [(4, [(0, 0), (1, 0)])])
    commit_harq_schedule(link.harq, link.schedule, slot=0)
    original = _history(link, 0, 0)
    old_partner = original.allocations[0].partners[0]

    link.harq.release_process(1, 0)
    commit_harq_schedule(link.harq, link.schedule, slot=4)
    replacement = _history(link, 1, 0)

    assert replacement.identity != old_partner.transmission
    assert replacement.identity.initial_slot == 4
    assert _history(link, 0, 0).allocations[0].partners == (old_partner,)
    assert replacement.allocations[0].partners == (HarqAllocationRef(original.identity, 0),)


def test_allocations_of_one_tb_report_a_payload_only_mismatch() -> None:
    _, link = _state()
    _schedule(link, [(4, [(0, 0)]), (4, [(0, 0)])])
    assert link.schedule.payload_bits is not None
    link.schedule.payload_bits[0, 0, 0, 1] = 89

    with pytest.raises(ValueError, match="payload size"):
        commit_harq_schedule(link.harq, link.schedule, slot=0)


@pytest.mark.parametrize("field", ["rank", "mcs", "tbs", "payload_bits", "prb_length"])
def test_retransmission_parameters_cannot_change_and_history_updates_are_atomic(field: str) -> None:
    _, link = _state()
    _schedule(link, [(4, [(0, 0)])])
    commit_harq_schedule(link.harq, link.schedule, slot=0)
    original = _history(link, 0, 0)
    state_before = {
        field: getattr(link.harq, field).clone()
        for field in (
            "process_occupied",
            "initial_slot",
            "rank",
            "mcs",
            "coded_tbs",
            "payload_bits",
        )
    }
    _schedule(link, [(3, [(1, 0)]), (4, [(0, 0)])])
    tensor = getattr(link.schedule, field)
    index = (0, 1) if field == "prb_length" else (0, 0, 0, 1)
    tensor[index] += 1

    with pytest.raises(ValueError, match="HARQ retransmissions must preserve original"):
        commit_harq_schedule(link.harq, link.schedule, slot=4)
    assert _history(link, 0, 0) is original
    assert link.harq.allocation_history is not None
    assert link.harq.allocation_history.get(HarqTransmissionId(1, 0, 4)) is None
    for name, value in state_before.items():
        assert torch.equal(getattr(link.harq, name), value)


@pytest.mark.parametrize(("nack", "attempts"), [(0, 1), (1, 4)])
def test_ack_or_attempt_limit_releases_original_history(nack: int, attempts: int) -> None:
    p, link = _state()
    _schedule(link, [(4, [(0, 0), (1, 0)])])
    commit_harq_schedule(link.harq, link.schedule, slot=0)
    partner = _history(link, 1, 0)
    original = _history(link, 0, 0)
    step_harq(
        link.harq,
        [HarqStepInput(0, 0, nack, attempts, torch.ones(48, 1, dtype=REAL), 5, 90, [0], 1, 8, 100)],
        retx_delay=4,
        max_retrans=p.harq.max_harq_retransmission,
    )
    assert link.harq.allocation_history is not None
    assert link.harq.allocation_history.get(original.identity) is None
    assert _history(link, 1, 0) is partner


@pytest.mark.parametrize(("algorithm", "mode"), [("greedy", "chase"), ("baseline", "off")])
def test_other_paths_do_not_create_original_allocation_history(algorithm: str, mode: str) -> None:
    _, link = _state(algorithm=algorithm, mode=mode)
    commit_harq_schedule(link.harq, link.schedule, slot=0)
    assert link.harq.allocation_history is None


def test_slot_commit_captures_history_before_reception(monkeypatch: pytest.MonkeyPatch) -> None:
    p, link = _state()
    _schedule(link, [(4, [(0, 0), (1, 0)])])
    monkeypatch.setattr("aerial_sls.sim._run_cells", lambda *args: [])

    _slot_schedule(
        p,
        link,
        torch.zeros(p.num_ues, dtype=torch.long),
        p.num_cells,
        0,
        5,
        {},
        BaselinePfScheduler(),
        cast(LinkAdaptationModel, SimpleNamespace(illa=None)),
    )

    assert bool(link.harq.process_occupied[0, 0])
    assert _history(link, 0, 0).identity.initial_slot == 5
    assert int(link.harq.initial_slot[0, 0]) == 5
    assert int(link.harq.rank[0, 0]) == 1
    assert int(link.harq.mcs[0, 0]) == 8
    assert float(link.harq.coded_tbs[0, 0]) == 100
    assert float(link.harq.payload_bits[0, 0]) == 90
    assert int(link.harq.num_attempts[0, 0]) == 0


@pytest.mark.parametrize("field", ["ri_harq", "mcs_ue", "coded_tbs", "payload_bits"])
def test_receive_parameters_cannot_replace_the_committed_transmission(field: str) -> None:
    _, link = _state()
    _schedule(link, [(4, [(0, 0)])])
    commit_harq_schedule(link.harq, link.schedule, slot=2)
    original = _history(link, 0, 0)
    inputs = HarqStepInput(0, 0, 1, 0, torch.ones(48, 1, dtype=REAL), 2, 90, [0], 1, 8, 100)
    inputs = replace(inputs, **{field: getattr(inputs, field) + 1})

    with pytest.raises(ValueError, match="HARQ retransmissions must preserve original"):
        step_harq(link.harq, [inputs], retx_delay=4, max_retrans=4)

    assert int(link.harq.num_attempts[0, 0]) == 0
    assert not bool(link.harq.sinr_buffer.any())
    assert bool((link.harq.retransmission_slots == -1).all())
    assert _history(link, 0, 0) is original


def test_first_nack_retains_the_identity_committed_before_reception() -> None:
    _, link = _state()
    _schedule(link, [(4, [(0, 0)])])
    commit_harq_schedule(link.harq, link.schedule, slot=2)
    step_harq(
        link.harq,
        [HarqStepInput(0, 0, 1, 0, torch.ones(48, 1, dtype=REAL), 2, 90, [0], 1, 8, 100)],
        retx_delay=4,
        max_retrans=4,
    )

    assert int(link.harq.initial_slot[0, 0]) == 2
    assert _history(link, 0, 0).identity.initial_slot == 2
    assert int(link.harq.num_attempts[0, 0]) == 1


def test_release_with_mismatched_history_does_not_clear_process_state() -> None:
    _, link = _state()
    _schedule(link, [(4, [(0, 0)])])
    commit_harq_schedule(link.harq, link.schedule, slot=2)
    original = _history(link, 0, 0)
    link.harq.initial_slot[0, 0] = 6
    before = {
        name: getattr(link.harq, name).clone()
        for name in ("process_occupied", "initial_slot", "rank", "mcs", "coded_tbs", "payload_bits")
    }

    with pytest.raises(ValueError, match="different TB generation"):
        link.harq.release_process(0, 0)

    for name, value in before.items():
        assert torch.equal(getattr(link.harq, name), value)
    assert link.harq.allocation_history is not None
    assert link.harq.allocation_history.get(original.identity) is original


def test_harq_layout_capacity_is_bounded_by_physical_prbs_independently_of_feedback_grid() -> None:
    p, link = _state()

    assert link.schedule.served_ues.shape[-1] == p.max_rbs_scheduled
    assert link.harq.allocation_mask.shape[-1] == p.max_rbs_scheduled
    assert link.harq.ack_nack.shape[-1] == p.max_rbs_scheduled
    assert link.tx_precoder.shape[-1] == p.num_prbgs
