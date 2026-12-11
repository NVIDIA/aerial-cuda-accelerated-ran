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

"""Select retained ranges and transform allocation membership during pruning."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from .tb_eval import TransportBlockEvaluation

if TYPE_CHECKING:
    from .frequency_evaluation import FrequencyLayoutEvaluation
    from .groups import AllocationGroup


def _choose_retained_group(
    state: FrequencyLayoutEvaluation, combined: TransportBlockEvaluation
) -> int | None:
    """Choose the best individual allocation unless the full range has a larger TBS.

    Args:
        state: Current layout and its refreshed allocation estimates.
        combined: Whole-TB estimate for the process being considered.

    Returns:
        The layout group position to try retaining, with equal local TBS values resolved
        by lowest physical PRB, or `None` to retain the full range. A TB already
        using one allocation requires no change.
    """
    if len(combined.group_indices) == 1:
        return None
    individual_tbs = {
        group_index: _individual_tbs(state, group_index, combined.ue_id, combined.process_id)
        for group_index in combined.group_indices
    }
    best = max(
        combined.group_indices,
        key=lambda group_index: (
            individual_tbs[group_index],
            -state.layout.groups[group_index].prb_start,
        ),
    )
    return None if combined.supported_tbs > individual_tbs[best] else best


def _individual_tbs(
    state: FrequencyLayoutEvaluation, group_index: int, ue_id: int, process_id: int
) -> float:
    """Read the local TBS before any membership change for this comparison."""
    evaluation = state.allocations[group_index]
    if evaluation is None:
        return 0.0
    position = next(
        position
        for position, member in enumerate(evaluation.group.members)
        if (member.ue_id, member.process_id) == (ue_id, process_id)
    )
    return float(evaluation.supported_tbs[position])


def _pruned_groups(
    state: FrequencyLayoutEvaluation, group_index: int, ue_id: int, process_id: int
) -> tuple[tuple[AllocationGroup, ...], list[int]]:
    """Build replacement groups after checking the retained process identity."""
    if not 0 <= group_index < len(state.layout.groups):
        raise IndexError("group_index must identify an existing layout group")
    target = state.layout.groups[group_index]
    if not any(
        member.ue_id == ue_id and member.process_id == process_id for member in target.members
    ):
        raise ValueError("retained allocation must contain the new-data process")
    groups = list(state.layout.groups)
    changed = []
    for current_group_index, group in enumerate(groups):
        removed = [m for m in group.members if m.ue_id == ue_id and m.process_id == process_id]
        if any(member.harq is not None for member in removed):
            raise ValueError("pruning must not remove an original HARQ allocation")
        if current_group_index != group_index and removed:
            groups[current_group_index] = replace(
                group, members=tuple(m for m in group.members if m not in removed)
            )
            changed.append(current_group_index)
    return tuple(groups), changed
