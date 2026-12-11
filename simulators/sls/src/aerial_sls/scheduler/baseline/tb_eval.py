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

"""Estimate a transport block's MCS and TBS across its contiguous PRB allocations."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from ...link_adaptation.illa import ILLA
    from ...sim_params import PhyParams
    from .frequency_evaluation import FrequencyLayoutEvaluation


@dataclass(frozen=True)
class TransportBlockEvaluation:
    """Supported transmission parameters for one initial transport block.

    `ue_id`, `process_id`, `queue_index` and `rank` come from the evaluated
    layout: they identify the UE/process, its TDS row and its common layer count.
    `group_indices` contains positions in `state.layout.groups`
    and the aligned `state.allocations` tuple, ordered by physical frequency.
    These are group positions, not PRB numbers, member indices or layer indices.
    A group may span parts of several nominal frequency bins, identified
    separately by `frequency_overlaps[].allocation_index`.

    Link adaptation computes `supported_mcs`, the common standard MCS, and
    `supported_tbs`, the total supported transport-block size in bits across
    these groups; unsupported transmissions have MCS -1 and TBS zero. These
    outputs describe the entire block once; payload and transmission state
    are not committed here.
    """

    ue_id: int
    process_id: int
    queue_index: int
    rank: int
    group_indices: tuple[int, ...]
    supported_mcs: int
    supported_tbs: float


def evaluate_transport_block(
    state: FrequencyLayoutEvaluation,
    *,
    ue_id: int,
    process_id: int,
    illa: ILLA,
    phy: PhyParams,
    target_bler: float,
) -> TransportBlockEvaluation:
    """Pool one process's joint SINRs into a common MCS and total TBS.

    This calculation requires contiguous physical ranges with one rank and
    queue row throughout. This function evaluates the supplied allocations;
    the pruning stage decides which processes to compare and which allocations
    to retain. An unavailable allocation evaluation makes the combined estimate
    unusable. Only initial transmissions are evaluated; HARQ retransmissions
    are rejected because they retain their original MCS and TBS.
    """
    locations = [
        (group_index, group, position, member)
        for group_index, group in enumerate(state.layout.groups)
        for position, member in enumerate(group.members)
        if member.ue_id == ue_id and member.process_id == process_id
    ]
    if not locations:
        raise ValueError("new-data process has no allocation in this layout")
    locations.sort(key=lambda location: location[1].prb_start)
    first = locations[0][3]
    if any(member.harq is not None for _, _, _, member in locations):
        raise ValueError("HARQ retransmissions retain their original MCS and TBS")
    if any(
        (member.rank, member.queue_index) != (first.rank, first.queue_index)
        for _, _, _, member in locations
    ):
        raise ValueError("transport-block evaluation requires a common rank and TDS row")
    if any(
        left[1].prb_start + left[1].prb_length != right[1].prb_start
        for left, right in pairwise(locations)
    ):
        raise ValueError("transport-block evaluation requires contiguous physical PRBs")
    samples = [
        evaluation.member_sinr_by_prb(position)
        for group_index, _, position, _ in locations
        if (evaluation := state.allocations[group_index]) is not None
    ]
    supported_mcs, supported_tbs = -1, 0.0
    if len(samples) == len(locations):
        supported_mcs, supported_tbs = illa.batched_pooled_sinr_to_mcs_to_tbs(
            torch.cat(samples, dim=0),
            first.rank,
            phy,
            target_bler=target_bler,
            num_physical_prbs=sum(group.prb_length for _, group, _, _ in locations),
        )
    return TransportBlockEvaluation(
        ue_id=ue_id,
        process_id=process_id,
        queue_index=first.queue_index,
        rank=first.rank,
        group_indices=tuple(group_index for group_index, _, _, _ in locations),
        supported_mcs=int(supported_mcs),
        supported_tbs=float(supported_tbs),
    )
