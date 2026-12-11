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

"""Compact scheduler decision history tests."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from _sim_params import sim_params
from aerial_sls import memory as mem
from aerial_sls.scheduler.metadata import SchedulerDecisionHistory
from aerial_sls.scheduler.model import PriorityResult
from aerial_sls.state import LinkState, ScheduleState, init_link_state

REAL = torch.float32


def _link(
    schedule: ScheduleState, *, due_processes: torch.Tensor, new_process: torch.Tensor
) -> LinkState:
    """Build real CPU state while retaining the test's schedule and HARQ tensors."""
    params = sim_params(num_tiers=0, num_ues_cell=1, build_codebook=False, build_phy=False)
    params.num_ues = new_process.numel()
    params.num_cells, params.max_num_ues_mu_mimo, params.num_prbgs = schedule.served_ues.shape
    params.max_rbs_scheduled = 1
    link = init_link_state(params, "dl")
    link.schedule = schedule
    link.harq.due_processes = due_processes
    link.harq.new_process = new_process
    return link


def test_history_allocation_uses_compact_shapes_and_unused_values() -> None:
    history = SchedulerDecisionHistory.allocate(
        num_ues=3,
        num_transport_blocks=2,
        num_allocations=2,
        num_slots=4,
    )

    assert history.priority.shape == (3, 4)
    assert history.priority.dtype == torch.float32
    assert torch.isnan(history.priority).all()
    assert history.queue_position.shape == (3, 4)
    assert history.queue_position.dtype == torch.int32
    assert (history.queue_position == -1).all()
    assert history.eligible.dtype == torch.bool
    assert history.harq_pending.dtype == torch.bool
    assert history.buffer_bits.dtype == torch.float32
    assert history.spatial_position.shape == (3, 2, 4)
    assert history.spatial_position.dtype == torch.int32
    assert history.process_id.dtype == torch.int32
    assert history.is_retransmission.dtype == torch.bool
    assert history.rank.shape == (3, 2, 2, 4)
    assert history.rank.dtype == torch.int16
    assert history.mcs.shape == (3, 2, 2, 4)
    assert history.mcs.dtype == torch.int16
    assert bool((history.mcs == -1).all())
    assert history.tbs.shape == (3, 2, 2, 4)
    assert history.tbs.dtype == torch.float32
    assert (history.spatial_position == -1).all()
    assert (history.process_id == -1).all()
    assert history.transmission_state is not None
    assert history.transmission_state.shape == (3, 4)
    assert history.transmission_state.dtype == torch.int8
    assert bool((history.transmission_state == -1).all())


def test_history_captures_slot_candidates_before_commit_even_without_allocations() -> None:
    history = SchedulerDecisionHistory.allocate(9, 1, 1, 2)
    due = torch.tensor(
        [
            [1, -1, -1],
            [0, 2, -1],
            [-1, -1, -1],
            [2, -1, -1],
            [-1, -1, -1],
            [0, -1, -1],
            [-1, -1, -1],
            [0, 1, -1],
            [0, 1, 2],
        ]
    )
    new = torch.tensor([3, -1, 4, 6, -1, -1, 5, 3, -1])
    link = _link(
        ScheduleState(
            served_ues=torch.full((1, 1, 1), -1),
            served_processes=torch.full((1, 1, 1), -1),
            rank=torch.zeros((1, 1, 1, 1), dtype=torch.long),
            mcs=torch.full((1, 1, 1, 1), -1),
            tbs=torch.zeros((1, 1, 1, 1)),
        ),
        due_processes=due,
        new_process=new,
    )
    result = PriorityResult(
        ue_ids=torch.arange(9),
        priorities=torch.ones(9),
        is_harq=torch.tensor([True, True, False, True, False, True, False, True, True]),
        rolling_pf=torch.zeros(9),
        policy_state=None,
        buffer_bits=torch.tensor([100.0, 100.0, 100.0, 0.0, 100.0, 100.0, 0.0, 100.0, 100.0]),
    )
    result.queue_order = tuple(range(9))

    history.record_slot(0, [result], link)
    due.fill_(-1)
    new.fill_(-1)

    assert history.transmission_state is not None
    assert history.transmission_state.dtype == torch.int8
    assert history.transmission_state.device.type == "cpu"
    assert history.transmission_state[:, 0].tolist() == [3, 4, 1, 2, 0, 2, 0, 5, 6]
    assert history.transmission_state[:, 1].tolist() == [-1] * 9
    assert history.harq_pending[:, 0].tolist() == [
        True,
        True,
        False,
        True,
        False,
        True,
        False,
        True,
        True,
    ]


@pytest.mark.parametrize("dynamic", [False, True])
def test_history_allocation_stays_on_cpu_under_a_non_cpu_default_device(dynamic: bool) -> None:
    with torch.device("meta"):
        history = SchedulerDecisionHistory.allocate(
            num_ues=1,
            num_transport_blocks=2,
            num_allocations=1,
            num_slots=1,
            record_prb_extents=dynamic,
        )

    assert {
        tensor.device.type for tensor in vars(history).values() if isinstance(tensor, torch.Tensor)
    } == {"cpu"}
    assert bool((history.mcs == -1).all())


def test_record_slot_maps_queue_and_completed_groups_to_ues() -> None:
    history = SchedulerDecisionHistory.allocate(
        num_ues=3,
        num_transport_blocks=2,
        num_allocations=2,
        num_slots=2,
    )
    result = PriorityResult(
        ue_ids=torch.tensor([0, 2]),
        priorities=torch.tensor([1.0, 3.0], dtype=REAL),
        is_harq=torch.tensor([False, True]),
        rolling_pf=torch.zeros(3, dtype=REAL),
        policy_state=None,
    )
    result.queue_order = (2, 0)
    result.buffer_bits = torch.tensor([100.0, 200.0], dtype=REAL)

    served_ues = torch.full((1, 3, 2), -1, dtype=torch.long)
    served_processes = torch.full_like(served_ues, -1)
    rank = torch.zeros(1, 2, 3, 2, dtype=torch.long)
    mcs = torch.full_like(rank, -1)
    tbs = torch.zeros(1, 2, 3, 2, dtype=REAL)
    served_ues[0, 0, 1] = 2
    served_processes[0, 0, 1] = 4
    rank[0, 0, 0, 1] = 1
    mcs[0, 0, 0, 1] = 19
    tbs[0, 0, 0, 1] = 2048
    rank[0, 1, 0, 1] = 1
    mcs[0, 1, 0, 1] = 17
    tbs[0, 1, 0, 1] = 1024
    served_ues[0, 1, 1] = 0
    served_processes[0, 1, 1] = 3
    rank[0, 0, 1, 1] = 1
    mcs[0, 0, 1, 1] = 11
    tbs[0, 0, 1, 1] = 1024
    due_processes = torch.full((3, 2), -1, dtype=torch.long)
    due_processes[2, 0] = 4
    link = _link(
        ScheduleState(
            served_ues=served_ues,
            served_processes=served_processes,
            rank=rank,
            mcs=mcs,
            tbs=tbs,
        ),
        due_processes=due_processes,
        new_process=torch.full((3,), -1),
    )

    with torch.device("meta"):
        history.record_slot(1, [result], link)

    assert history.eligible[:, 1].tolist() == [True, False, True]
    assert history.priority[[0, 2], 1].tolist() == [1.0, 3.0]
    assert torch.isnan(history.priority[1, 1])
    assert history.queue_position[:, 1].tolist() == [1, -1, 0]
    assert history.harq_pending[:, 1].tolist() == [False, False, True]
    assert history.buffer_bits[:, 1].tolist() == [100.0, 0.0, 200.0]
    assert int(history.spatial_position[2, 1, 1]) == 0
    assert int(history.spatial_position[0, 1, 1]) == 2
    assert int(history.process_id[2, 1, 1]) == 4
    assert bool(history.is_retransmission[2, 1, 1])
    assert history.rank[2, :, 1, 1].tolist() == [1, 1]
    assert history.mcs[2, :, 1, 1].tolist() == [19, 17]
    assert history.tbs[2, :, 1, 1].tolist() == [2048.0, 1024.0]


def test_record_slot_repeats_whole_transport_block_size_across_allocations() -> None:
    history = SchedulerDecisionHistory.allocate(
        num_ues=1,
        num_transport_blocks=2,
        num_allocations=2,
        num_slots=1,
    )
    served_ues = torch.zeros((1, 1, 2), dtype=torch.long)
    served_processes = torch.full_like(served_ues, 3)
    rank = torch.zeros((1, 2, 1, 2), dtype=torch.long)
    mcs = torch.full_like(rank, -1)
    tbs = torch.zeros((1, 2, 1, 2), dtype=REAL)
    rank[:, 0] = 1
    mcs[:, 0] = 12
    tbs[:, 0] = 2048
    link = _link(
        ScheduleState(
            served_ues=served_ues,
            served_processes=served_processes,
            rank=rank,
            mcs=mcs,
            tbs=tbs,
        ),
        due_processes=torch.full((1, 2), -1, dtype=torch.long),
        new_process=torch.tensor([-1]),
    )

    history.record_slot(0, [], link)

    assert history.process_id[0, :, 0].tolist() == [3, 3]
    assert history.tbs[0, 0, :, 0].tolist() == [2048.0, 2048.0]
    assert history.tbs[0, 1, :, 0].tolist() == [0.0, 0.0]


def test_history_preserves_physical_extents_of_dynamic_allocations() -> None:
    history = SchedulerDecisionHistory.allocate(2, 1, 2, 1, record_prb_extents=True)
    link = _link(
        ScheduleState(
            served_ues=torch.tensor([[[1, 0]]]),
            served_processes=torch.tensor([[[3, 2]]]),
            rank=torch.ones((1, 1, 1, 2), dtype=torch.long),
            mcs=torch.full((1, 1, 1, 2), 12, dtype=torch.long),
            tbs=torch.tensor([[[[400.0, 80.0]]]], dtype=REAL),
            prb_start=torch.tensor([[8, 28]]),
            prb_length=torch.tensor([[20, 4]]),
        ),
        due_processes=torch.full((2, 2), -1, dtype=torch.long),
        new_process=torch.tensor([-1, -1]),
    )

    history.record_slot(0, [], link)

    assert history.prb_start is not None
    assert history.prb_start[:, :, 0].tolist() == [[-1, 28], [8, -1]]
    assert history.prb_length is not None
    assert history.prb_length[:, :, 0].tolist() == [[0, 4], [20, 0]]
    assert history.tbs[:, 0, :, 0].tolist() == [[0, 80], [400, 0]]


def _dynamic_link(allocation: int, *, ue: int = 0, mcs: int = 12) -> LinkState:
    served = torch.full((1, 1, 48), -1, dtype=torch.long)
    served[0, 0, allocation] = ue
    processes = torch.full_like(served, -1)
    processes[0, 0, allocation] = 3
    rank = torch.zeros((1, 2, 1, 48), dtype=torch.long)
    rank[0, 0, 0, allocation] = 1
    return _link(
        ScheduleState(
            served_ues=served,
            served_processes=processes,
            rank=rank,
            mcs=torch.where(rank > 0, mcs, -1),
            tbs=rank.float() * 100,
            prb_start=torch.arange(48).reshape(1, 48),
            prb_length=torch.ones((1, 48), dtype=torch.long),
        ),
        due_processes=torch.tensor([[3, -1], [-1, -1]]),
        new_process=torch.tensor([-1, -1]),
    )


@pytest.mark.parametrize("mcs", [0, 12])
def test_dynamic_history_grows_for_late_groups_without_remapping_or_losing_previous_slots(
    mcs: int,
) -> None:
    history = SchedulerDecisionHistory.allocate(2, 2, 48, 3, record_prb_extents=True)
    assert history.rank.shape == (2, 2, 1, 3)
    history.record_slot(0, [], _dynamic_link(0, mcs=mcs))
    ue_inputs = history.priority
    scheduled = torch.zeros((2, 48, 3), dtype=torch.bool)
    scheduled[0, 0, 0] = True

    for slot, allocation, expected_capacity in [(1, 3, 4), (2, 47, 48)]:
        link = _dynamic_link(allocation, ue=1, mcs=mcs)
        with torch.device("meta"):
            history.record_slot(slot, [], link)
        scheduled[1, allocation, slot] = True
        assert history.rank.shape == (2, 2, expected_capacity, 3)
        assert history.priority is ue_inputs
        assert history.process_id[0, 0, 0] == 3
        assert history.is_retransmission[0, 0, 0]
        assert history.rank[0, :, 0, 0].tolist() == [1, 0]
        assert history.mcs[0, :, 0, 0].tolist() == [mcs, -1]
        assert history.tbs[0, :, 0, 0].tolist() == [100, 0]
        assert history.prb_start is not None
        assert history.prb_start[1, allocation, slot] == allocation
        assert history.prb_length is not None
        assert history.prb_length[1, allocation, slot] == 1
        assert history.spatial_position[1, allocation, slot] == 0
        assert history.process_id[1, allocation, slot] == 3
        assert not history.is_retransmission[1, allocation, slot]
        unscheduled = ~scheduled[:, :expected_capacity, :]
        for name, unused_value in {
            "spatial_position": -1,
            "process_id": -1,
            "is_retransmission": False,
            "rank": 0,
            "mcs": -1,
            "tbs": 0,
            "prb_start": -1,
            "prb_length": 0,
        }.items():
            values = getattr(history, name)
            mask = unscheduled if values.ndim == 3 else unscheduled[:, None].expand_as(values)
            assert bool((values[mask] == unused_value).all()), name
    assert history.process_id[1, 3, 1] == 3


@pytest.mark.parametrize("max_allocations", [None, 3])
def test_direct_history_construction_controls_growth_with_public_bound(
    max_allocations: int | None,
) -> None:
    template = SchedulerDecisionHistory.allocate(2, 2, 3, 3, record_prb_extents=True)
    values = {name: value for name, value in vars(template).items() if name != "max_allocations"}
    if max_allocations is not None:
        values["max_allocations"] = max_allocations
    history = SchedulerDecisionHistory(**values)
    history.record_slot(0, [], _dynamic_link(0))

    if max_allocations is None:
        with pytest.raises(ValueError, match="history capacity"):
            history.record_slot(1, [], _dynamic_link(2))
        assert history.process_id.shape == (2, 1, 3)
    else:
        history.record_slot(1, [], _dynamic_link(2))
        assert history.process_id.shape == (2, 3, 3)
        assert history.tbs[0, 0, 2, 1] == 100
        with pytest.raises(ValueError, match="history capacity"):
            history.record_slot(2, [], _dynamic_link(3))
    assert history.max_allocations == max_allocations
    assert history.tbs[0, 0, 0, 0] == 100


@pytest.mark.parametrize("dynamic", [False, True])
def test_replacing_history_preserves_capacity_contract_and_recorded_slots(dynamic: bool) -> None:
    history = SchedulerDecisionHistory.allocate(2, 2, 3, 3, record_prb_extents=dynamic)
    history.record_slot(0, [], _dynamic_link(0))

    copied = replace(history)
    copied.record_slot(1, [], _dynamic_link(2))

    assert copied.max_allocations == (3 if dynamic else None)
    assert copied.process_id.shape == (2, 3, 3)
    assert copied.tbs[0, 0, 0, 0] == copied.tbs[0, 0, 2, 1] == 100
    with pytest.raises(ValueError, match="history capacity"):
        copied.record_slot(2, [], _dynamic_link(3))


@pytest.mark.parametrize("bound", [-1, 0, 1.5, True])
def test_history_growth_bound_requires_a_positive_integer(bound: float | bool) -> None:
    history = SchedulerDecisionHistory.allocate(2, 2, 3, 3, record_prb_extents=True)

    with pytest.raises(ValueError, match="max_allocations must be"):
        replace(history, max_allocations=bound)


def test_history_growth_bound_cannot_be_smaller_than_existing_capacity() -> None:
    history = SchedulerDecisionHistory.allocate(2, 2, 3, 3, record_prb_extents=True)
    history.record_slot(0, [], _dynamic_link(2))

    with pytest.raises(
        ValueError, match="max_allocations must cover the existing history capacity"
    ):
        replace(history, max_allocations=2)


@pytest.mark.parametrize("missing", ["prb_start", "prb_length"])
def test_history_growth_requires_both_physical_extent_tensors(missing: str) -> None:
    history = SchedulerDecisionHistory.allocate(2, 2, 3, 3, record_prb_extents=True)

    with pytest.raises(ValueError, match="growable history requires both prb_start and prb_length"):
        replace(history, **{missing: None})


def test_dynamic_history_rejects_groups_outside_its_bound_without_replacing_tensors() -> None:
    history = SchedulerDecisionHistory.allocate(2, 2, 4, 1, record_prb_extents=True)
    previous = history.rank

    with pytest.raises(ValueError, match="history capacity"):
        history.record_slot(0, [], _dynamic_link(4))

    assert history.rank is previous
    assert not bool(history.rank.any())


def _expected_history_bytes(num_allocations: int, *, dynamic: bool) -> int:
    """Count tensor payload bytes for two UEs, two TBs, and three slots."""
    num_ues, num_transport_blocks, num_slots = 2, 2, 3
    bool_bytes = torch.empty(0, dtype=torch.bool).element_size()
    int16_bytes = torch.empty(0, dtype=torch.int16).element_size()
    int32_bytes = torch.empty(0, dtype=torch.int32).element_size()
    float32_bytes = torch.empty(0, dtype=torch.float32).element_size()
    ue_fields = 2 * bool_bytes + int32_bytes + 2 * float32_bytes + torch.int8.itemsize
    allocation_fields = 2 * int32_bytes + bool_bytes
    transport_block_fields = 2 * int16_bytes + float32_bytes
    extent_fields = 2 * int32_bytes if dynamic else 0
    return (
        num_ues
        * num_slots
        * (
            ue_fields
            + num_allocations
            * (allocation_fields + num_transport_blocks * transport_block_fields + extent_fields)
        )
    )


@pytest.mark.parametrize("dynamic", [False, True])
def test_history_tensor_storage_matches_expected_field_sizes(dynamic: bool) -> None:
    history = SchedulerDecisionHistory.allocate(2, 2, 48, 3, record_prb_extents=dynamic)
    if dynamic:
        history.record_slot(2, [], _dynamic_link(47))
    actual_bytes = sum(
        t.numel() * t.element_size() for t in vars(history).values() if isinstance(t, torch.Tensor)
    )

    assert actual_bytes == _expected_history_bytes(48, dynamic=dynamic)


@pytest.mark.parametrize(
    ("bound", "previous_capacity"), [(2, 1), (3, 2), (4, 2), (48, 32), (272, 256)]
)
def test_growth_memory_bound_includes_old_and_replacement_allocation_tensors(
    bound: int, previous_capacity: int
) -> None:
    history = SchedulerDecisionHistory.allocate(2, 2, bound, 3, record_prb_extents=True)
    history._ensure_allocation_capacity(previous_capacity, slot=0)
    previous_arrays = [
        t for t in vars(history).values() if isinstance(t, torch.Tensor) and t.ndim > 2
    ]

    history._ensure_allocation_capacity(bound, slot=1)

    live_bytes = sum(
        t.numel() * t.element_size() for t in vars(history).values() if isinstance(t, torch.Tensor)
    )
    live_bytes += sum(t.numel() * t.element_size() for t in previous_arrays)
    assert live_bytes == _expected_history_bytes(bound + previous_capacity, dynamic=True)


def test_growth_checks_replacements_without_counting_existing_tensors_twice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    history = SchedulerDecisionHistory.allocate(2, 2, 48, 3, record_prb_extents=True)
    history.record_slot(0, [], _dynamic_link(0))
    old = history.rank
    # Two positions require 396 new bytes; the old allocation tensors already occupy RAM.
    monkeypatch.setattr(mem, "_available_host_bytes", lambda: 456)

    history.record_slot(1, [], _dynamic_link(1))

    assert history.rank is not old
    assert history.rank.shape == (2, 2, 2, 3)
    assert history.tbs[0, 0, 0, 0] == history.tbs[0, 0, 1, 1] == 100


@pytest.mark.parametrize(("available", "capacity"), [(2050, 9), (2100, 9), (3643, 9), (3644, 16)])
def test_growth_reserves_spare_capacity_only_when_it_fits(
    monkeypatch: pytest.MonkeyPatch, available: int, capacity: int
) -> None:
    history = SchedulerDecisionHistory.allocate(2, 2, 48, 3, record_prb_extents=True)
    history.record_slot(0, [], _dynamic_link(7))
    old = {
        name: tensor for name, tensor in vars(history).items() if isinstance(tensor, torch.Tensor)
    }
    before = {name: tensor.clone() for name, tensor in old.items()}
    monkeypatch.setattr(mem, "_available_host_bytes", lambda: available)

    history.record_slot(1, [], _dynamic_link(8, ue=1, mcs=0))

    assert history.process_id.shape == (2, capacity, 3)
    assert history.max_allocations == 48
    assert history.mcs[1, :, 8, 1].tolist() == [0, -1]
    assert history.tbs[1, 0, 8, 1] == 100
    assert history.prb_start is not None
    assert history.prb_start[1, 8, 1] == 8
    assert bool((history.mcs[history.rank == 0] == -1).all())
    for name, tensor in old.items():
        retained = getattr(history, name)
        expected = before[name]
        if tensor.ndim > 2:
            assert retained.shape[-2] == capacity
            retained = retained[..., :8, :]
        else:
            assert retained is tensor
            if name == "transmission_state":
                assert retained[:, 1].tolist() == [2, 0]
                retained, tensor, expected = retained[:, :1], tensor[:, :1], expected[:, :1]
        torch.testing.assert_close(retained, expected, rtol=0, atol=0, equal_nan=True)
        torch.testing.assert_close(tensor, expected, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize(
    ("available", "initial_capacity", "allocation", "capacity"),
    [(455, 1, 1, 2), (750, 1, 3, 4), (2049, 8, 8, 9)],
)
def test_growth_rejection_preserves_history_and_reports_slot_and_capacity(
    monkeypatch: pytest.MonkeyPatch,
    available: int,
    initial_capacity: int,
    allocation: int,
    capacity: int,
) -> None:
    history = SchedulerDecisionHistory.allocate(2, 2, 48, 3, record_prb_extents=True)
    history.record_slot(0, [], _dynamic_link(initial_capacity - 1))
    old = {
        name: tensor for name, tensor in vars(history).items() if isinstance(tensor, torch.Tensor)
    }
    before = {name: tensor.clone() for name, tensor in old.items()}
    result = PriorityResult(
        ue_ids=torch.tensor([0]),
        priorities=torch.tensor([1.0]),
        is_harq=torch.tensor([True]),
        rolling_pf=torch.zeros(2),
        policy_state=None,
        buffer_bits=torch.tensor([100.0]),
    )
    result.queue_order = (0,)
    link = _dynamic_link(allocation)
    monkeypatch.setattr(mem, "_available_host_bytes", lambda: available)
    allocations = []
    allocate = torch.full

    def track_allocations(*args, **kwargs) -> torch.Tensor:
        allocations.append(args)
        return allocate(*args, **kwargs)

    monkeypatch.setattr(torch, "full", track_allocations)

    with pytest.raises(
        MemoryError, match=rf"slot 1 .*capacity {initial_capacity} -> {capacity}"
    ) as exc:
        history.record_slot(1, [result], link)

    assert "additional bytes" in str(exc.value)
    assert not allocations
    for name, tensor in old.items():
        assert getattr(history, name) is tensor
        torch.testing.assert_close(tensor, before[name], rtol=0, atol=0, equal_nan=True)


def test_history_growth_proceeds_if_available_ram_cannot_be_determined(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    history = SchedulerDecisionHistory.allocate(2, 2, 48, 3, record_prb_extents=True)
    monkeypatch.setattr(mem, "_available_host_bytes", lambda: None)

    history.record_slot(1, [], _dynamic_link(3))

    assert history.rank.shape == (2, 2, 4, 3)
    assert history.tbs[0, 0, 3, 1] == 100


@pytest.mark.parametrize("dynamic", [False, True])
def test_recording_with_existing_capacity_does_not_query_host_ram(
    monkeypatch: pytest.MonkeyPatch, dynamic: bool
) -> None:
    history = SchedulerDecisionHistory.allocate(2, 2, 48, 3, record_prb_extents=dynamic)

    def unexpected_query() -> None:
        pytest.fail("host RAM should only be queried when history grows")

    monkeypatch.setattr(mem, "_available_host_bytes", unexpected_query)

    history.record_slot(0, [], _dynamic_link(0))

    assert history.tbs[0, 0, 0, 0] == 100
