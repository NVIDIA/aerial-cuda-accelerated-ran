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

"""Controlled pending packets exercise restoration and pruning through the real slot loop."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

import pytest

from aerial_sls import engine
from aerial_sls import sim as slot_kernels
from aerial_sls.channel import ChannelDrop
from aerial_sls.harq.history import (
    HarqAllocationHistory,
    HarqAllocationRef,
    OriginalHarqAllocation,
)
from aerial_sls.harq.protocol import HarqModel, HarqStepInput
from aerial_sls.harq.transmission import HarqTransmissionId, record_transmission
from aerial_sls.scheduler.baseline.frequency_evaluation import FrequencyLayoutEvaluation
from aerial_sls.scheduler.baseline.groups import FrequencyLayout
from aerial_sls.scheduler.baseline.pairing import AllocationSearch
from aerial_sls.sim import DownlinkSlotRuntime
from aerial_sls.sim_params import SimParams
from aerial_sls.state import PF_AVERAGE_FLOOR, HarqState, LinkState

from .test_integration import _assert_slot_invariants, _simulation


def _pending_packets(ues: list[int]) -> list[HarqAllocationHistory]:
    a, b, c, _ = ues
    a0, b0 = HarqTransmissionId(a, 0, 2), HarqTransmissionId(b, 0, 2)
    a1, c0 = HarqTransmissionId(a, 1, 0), HarqTransmissionId(c, 0, 0)
    records = []
    for identity, widths, partner in (
        (a0, (8, 8), b0),
        (b0, (8, 8), a0),
        (HarqTransmissionId(b, 1, 1), (16,), None),
        (a1, (48,), c0),
        (c0, (48,), a1),
    ):
        allocations = tuple(
            OriginalHarqAllocation(
                width, () if partner is None else (HarqAllocationRef(partner, index),)
            )
            for index, width in enumerate(widths)
        )
        records.append(HarqAllocationHistory(identity, allocations))
    return records


def _prepare_pending_slot(
    p: SimParams, runtime: DownlinkSlotRuntime, drop: ChannelDrop
) -> tuple[list[int], dict[tuple[int, int], HarqAllocationHistory]]:
    """Seed five old TBs and measured beams before D-slot 7, without replacing scheduling."""
    cell = int(drop.serving_cell.bincount().argmax())
    cell_ues = (drop.serving_cell == cell).nonzero().flatten().tolist()
    a, b, c, d = ues = cell_ues[:4]
    link = runtime.link
    for ue in cell_ues:
        for process in range(link.harq.process_occupied.shape[1]):
            link.harq.release_process(ue, process)
    link.pf_average_tbs[cell_ues] = 1e6
    link.pf_average_tbs[a] = 2e6
    link.pf_average_tbs[d] = PF_AVERAGE_FLOOR
    link.olla_offsets[cell_ues] = 1

    csirs, srs = runtime.feedback.reports["csirs"], runtime.feedback.reports["srs"]
    csirs.reported_rank[cell_ues] = 1
    assert csirs.reported_sinr is not None
    csirs.reported_sinr[cell_ues] = 0
    csirs.reported_sinr[ues, 0, :, 0] = 60
    for axis, ue in enumerate(ues):
        assert srs.singular_values is not None
        srs.singular_values[ue] = 1
        assert srs.singular_channel is not None
        srs.singular_channel[ue] = 0
        srs.singular_channel[ue, axis, 0] = 1
    # Nearly parallel beams make sharing allocation 1 usable but much weaker than allocation 2.
    assert srs.singular_channel is not None
    srs.singular_channel[d, :, 0, :, 1] = 0
    srs.singular_channel[d, 1, 0, :, 1] = math.sqrt(59 / 60)
    srs.singular_channel[d, 3, 0, :, 1] = math.sqrt(1 / 60)

    records = _pending_packets(ues)
    harq = link.harq
    for record in records:
        ue, process = record.identity.ue_id, record.identity.process_id
        width = sum(item.prb_length for item in record.allocations)
        assert p.phy is not None
        tbs = float(p.phy.tbs_by_prb_count[0, 0, width - 1])
        record_transmission(
            harq,
            ue,
            process,
            slot=record.identity.initial_slot,
            rank=1,
            mcs=0,
            coded_tbs=tbs,
            payload_bits=tbs - 8,
        )
        assert harq.allocation_history is not None
        harq.allocation_history.record(record)
        harq.num_attempts[ue, process] = 1
        harq.retransmission_slots[ue, process, 0] = 7
        rows = width * 12
        harq.sinr_rows[ue, process], harq.sinr_cols[ue, process] = rows, 1
        harq.sinr_buffer[ue, process, :rows, :1] = 10
        harq.allocation_mask[ue, process, 0] = True
    return ues, {(r.identity.ue_id, r.identity.process_id): r for r in records}


def _ranges(layout: FrequencyLayout, ue: int) -> list[tuple[int, int]]:
    return [
        (group.prb_start, group.prb_length)
        for group in layout.groups
        if any(member.ue_id == ue for member in group.members)
    ]


def _assert_deferred_packets(
    harq: HarqState,
    records: dict[tuple[int, int], HarqAllocationHistory],
    keys: Iterable[tuple[int, int]],
) -> None:
    for key in keys:
        assert harq.allocation_history is not None
        assert harq.allocation_history.get(records[key].identity) is records[key]
        assert int(harq.num_attempts[key]) == 1
        assert int(harq.retransmission_slots[key][0]) == 7
        assert (int(harq.sinr_rows[key]), int(harq.sinr_cols[key])) == (576, 1)
        assert bool((harq.sinr_buffer[key][:576, :1] == 10).all())


def _received_retries(
    link: LinkState,
    outcomes: list[HarqStepInput],
    records: dict[tuple[int, int], HarqAllocationHistory],
    slot: int,
) -> list[tuple[int, tuple[int, int]]]:
    """Check shared TB parameters and return the seeded retries received this slot."""
    keys = [(event.uu, event.cp) for event in outcomes]
    assert len(keys) == len(set(keys))
    received = []
    for event in outcomes:
        key = event.uu, event.cp
        if key in records and event.n_attempts == 1:
            assert event.payload_bits == float(link.harq.payload_bits[key])
            assert event.coded_tbs == float(link.harq.coded_tbs[key])
            assert event.payload_bits == event.coded_tbs - 8
            assert (int(link.harq.rank[key]), int(link.harq.mcs[key])) == (1, 0)
            received.append((slot, key))
    return received


@pytest.mark.parametrize("mode", ["chase", "ir"])
def test_restored_mu_packets_pruning_and_next_downlink_retry(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    run_slot = engine.run_downlink_slot
    compare = AllocationSearch.prune_allocations
    update_harq = slot_kernels._slot_harq_update
    scenario, comparisons, received = {}, [], []

    def controlled_slot(
        p: SimParams, runtime: DownlinkSlotRuntime, drop: ChannelDrop, *, slot: int, **kwargs: Any
    ) -> None:
        scenario["slot"] = slot
        if slot == 7:
            ues, records = _prepare_pending_slot(p, runtime, drop)
            scenario.update(ues=ues, records=records)
        elif slot == 10:
            a, _, c, _ = scenario["ues"]
            _assert_deferred_packets(runtime.link.harq, scenario["records"], ((a, 1), (c, 0)))
        run_slot(p, runtime, drop, slot=slot, **kwargs)
        if slot not in (7, 10):
            return
        _assert_slot_invariants(p, runtime.link)
        harq = runtime.link.harq
        a, _, c, _ = scenario["ues"]
        if slot == 7:
            _assert_deferred_packets(harq, scenario["records"], ((a, 1), (c, 0)))
            assert not bool(harq.process_occupied[c, 1])
        assert bool((harq.due_processes == -1).all())
        assert bool((harq.new_process == -1).all())

    def inspect_comparison(
        self: AllocationSearch, state: FrequencyLayoutEvaluation, **kwargs: Any
    ) -> FrequencyLayoutEvaluation:
        result = compare(self, state, **kwargs)
        if scenario["slot"] == 7:
            a, b, c, d = scenario["ues"]
            if _ranges(state.layout, d):
                comparisons.append((_ranges(state.layout, d), _ranges(result.layout, d)))
                assert _ranges(result.layout, a) == [(0, 8), (8, 8)]
                assert _ranges(result.layout, b) == [(0, 8), (8, 8), (16, 16)]
                assert not _ranges(result.layout, c)
        return result

    def inspect_receiver(
        model: HarqModel, link: LinkState, p: SimParams, outcomes: list[HarqStepInput]
    ) -> list[float]:
        if scenario["slot"] in (7, 10):
            received.extend(
                _received_retries(link, outcomes, scenario["records"], scenario["slot"])
            )
        delivered = update_harq(model, link, p, outcomes)
        assert delivered == [0 if e.is_harq else e.payload_bits for e in outcomes]
        return delivered

    monkeypatch.setattr(engine, "run_downlink_slot", controlled_slot)
    monkeypatch.setattr(AllocationSearch, "prune_allocations", inspect_comparison)
    monkeypatch.setattr(slot_kernels, "_slot_harq_update", inspect_receiver)

    _simulation(mode, num_ues_cell=4, rank=1).run()

    a, b, c, _ = scenario["ues"]
    assert comparisons == [([(16, 16), (32, 16)], [(32, 16)])]
    assert sorted(received) == sorted(
        [(7, (a, 0)), (7, (b, 0)), (7, (b, 1)), (10, (a, 1)), (10, (c, 0))]
    )
