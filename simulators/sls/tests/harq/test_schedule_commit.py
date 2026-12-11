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

"""HARQ commits retain atomic validation without per-allocation scalar reads."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from _sim_params import sim_params
from aerial_sls.harq.fixed import commit_fixed_schedule
from aerial_sls.harq.mac import commit_harq_schedule
from aerial_sls.state import LinkState, init_link_state


class _ScalarReads(TorchDispatchMode):
    def __init__(self) -> None:
        super().__init__()
        self.count = 0

    def __torch_dispatch__(
        self,
        func: Callable[..., Any],
        types: tuple[type, ...],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        if func == torch.ops.aten._local_scalar_dense.default:
            self.count += 1
        return func(*args, **(kwargs or {}))


def _repeated_tb(allocations: int, mode: str) -> LinkState:
    p = sim_params(
        num_tiers=0,
        num_ues_cell=1,
        bw_dl_mhz=20,
        harq_mode=mode,
        build_codebook=False,
        build_phy=False,
    )
    link = init_link_state(p, "dl")
    schedule = link.schedule
    schedule.served_ues[0, 0, :allocations] = 0
    schedule.served_processes[0, 0, :allocations] = 0
    schedule.rank[0, 0, 0, :allocations] = 1
    schedule.mcs[0, 0, 0, :allocations] = 0
    schedule.tbs[0, 0, 0, :allocations] = 100
    link.harq.scheduling_prepared = True
    return link


@pytest.mark.parametrize("mode", ["off", "chase", "ir"])
@pytest.mark.parametrize("retry", [False, True])
def test_repeated_tb_scalar_reads_do_not_grow_with_allocation_count(mode: str, retry: bool) -> None:
    """Keep host scalar extraction bounded by TB count while retaining its state.

    Args:
        mode: HARQ policy, including disabled retransmissions.
        retry: Whether the TB already has committed parameters and an identity.
    """
    counts = []
    for allocations in (1, 3):
        link = _repeated_tb(allocations, mode)
        if retry:
            commit_harq_schedule(link.harq, link.schedule, slot=3)
            link.harq.num_attempts[0, 0] = 1
            link.harq.allocation_mask[0, 0, :allocations] = True
        with _ScalarReads() as reads:
            commit_harq_schedule(link.harq, link.schedule, slot=7)
        counts.append(reads.count)

        assert int(link.harq.initial_slot[0, 0]) == (3 if retry else 7)
        assert int(link.harq.rank[0, 0]) == 1
        assert int(link.harq.mcs[0, 0]) == 0
        assert float(link.harq.coded_tbs[0, 0]) == 100
        assert float(link.harq.payload_bits[0, 0]) == 100
        assert bool(link.harq.process_occupied[0, 0])
        assert not link.harq.scheduling_prepared

    assert counts[1] <= counts[0]


@pytest.mark.parametrize("mode", ["off", "chase", "ir"])
@pytest.mark.parametrize("retry", [False, True])
@pytest.mark.parametrize("pattern", [None, tuple("DDDSU")])
def test_fixed_commit_scalar_reads_follow_tb_count_and_preserve_deferred_retries(
    mode: str, retry: bool, pattern: tuple[str, ...] | None
) -> None:
    """Bound scalar extraction while updating only the transmitted TB's retry dates.

    Args:
        mode: HARQ policy, including disabled retransmissions.
        retry: Whether the scheduled TB has a due retry.
        pattern: TDD slot types, or ``None`` for fixed-delay FDD timing.
    """
    counts = []
    for allocations in (1, 3):
        link = _repeated_tb(allocations, mode)
        commit_harq_schedule(link.harq, link.schedule, slot=3)
        harq = link.harq
        if retry:
            harq.num_attempts[0, 0] = 1
            harq.retransmission_slots[0, 0] = torch.tensor([3, 7, 11, 15])
        harq.process_occupied[0, 1] = True
        harq.num_attempts[0, 1] = 1
        harq.retransmission_slots[0, 1] = torch.tensor([2, 6, 10, 14])
        harq.due_processes[0] = torch.tensor([0, 1])
        harq.new_process[0] = 2
        with _ScalarReads() as reads:
            commit_fixed_schedule(harq, link.schedule, slot=7, retx_delay=4, pattern=pattern)
        counts.append(reads.count)

        expected = [7, 11, 15, 20 if pattern else 19] if retry else [-1] * 4
        assert harq.retransmission_slots[0, 0].tolist() == expected
        assert harq.retransmission_slots[0, 1].tolist() == [2, 6, 10, 14]
        assert harq.num_attempts[0, :2].tolist() == [int(retry), 1]
        assert bool((harq.due_processes == -1).all())
        assert bool((harq.new_process == -1).all())

    assert counts[1] <= counts[0]


@pytest.mark.parametrize("field", ["rank", "mcs", "tbs"])
def test_inconsistent_repeated_tb_is_rejected_without_committing_any_process(field: str) -> None:
    """Reject inconsistent allocations atomically, including with HARQ disabled.

    Args:
        field: Completed-schedule parameter changed in the final allocation.
    """
    link = _repeated_tb(3, "off")
    getattr(link.schedule, field)[0, 0, 0, 2] += 1
    before = {
        name: value.clone()
        for name, value in vars(link.harq).items()
        if isinstance(value, torch.Tensor)
    }

    with pytest.raises(ValueError, match="all allocations of one HARQ TB must share"):
        commit_harq_schedule(link.harq, link.schedule, slot=7)

    for name, value in before.items():
        assert torch.equal(getattr(link.harq, name), value)
    assert link.harq.scheduling_prepared


def test_first_invalid_tb_keeps_validation_precedence_over_later_duplicate_mismatch() -> None:
    """Report the first invalid TB before checking a later inconsistent duplicate."""
    link = _repeated_tb(3, "off")
    link.schedule.rank[0, 0, 0, 0] = 0
    link.schedule.mcs[0, 0, 0, 2] = 1

    with pytest.raises(ValueError, match="parameters must describe a valid TB"):
        commit_harq_schedule(link.harq, link.schedule, slot=7)

    assert not bool(link.harq.process_occupied.any())
    assert bool((link.harq.initial_slot == -1).all())
    assert link.harq.scheduling_prepared


def test_repeated_tb_cannot_span_cells_even_with_identical_parameters() -> None:
    """Reject one TB assigned to two cells before mutating process state."""
    link = _repeated_tb(1, "off")
    schedule = link.schedule
    for name in ("served_ues", "served_processes"):
        getattr(schedule, name)[1, 0, 0] = 0
    for name in ("rank", "mcs", "tbs"):
        tensor = getattr(schedule, name)
        tensor[1, 0, 0, 0] = tensor[0, 0, 0, 0]

    with pytest.raises(ValueError, match="all allocations of one HARQ TB must share a cell"):
        commit_harq_schedule(link.harq, schedule, slot=7)

    assert not bool(link.harq.process_occupied.any())
    assert bool((link.harq.initial_slot == -1).all())
    assert link.harq.scheduling_prepared


def test_late_invalid_process_does_not_commit_an_earlier_valid_tb() -> None:
    """Reject an invalid process after a valid TB without committing either."""
    link = _repeated_tb(3, "off")
    link.schedule.served_processes[0, 0, 2] = -1

    with pytest.raises(ValueError, match="a scheduled UE requires a valid HARQ process"):
        commit_harq_schedule(link.harq, link.schedule, slot=7)

    assert not bool(link.harq.process_occupied.any())
    assert bool((link.harq.initial_slot == -1).all())
    assert link.harq.scheduling_prepared
