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

"""Proportional-fair UE priorities and HARQ status for the baseline scheduler's Phase 1.

PF priority uses rank-one TBS averaged across allocations, divided by windowed
delivered bits per slot. HARQ status describes process availability;
`SchedulerModel.priority_order` determines queue order separately.
"""

from __future__ import annotations

import torch

__all__ = ["HARQ_STATUS_MAX", "harq_status", "pf_priorities"]

# Status saturates because it answers "may a new process be sent", and two due
# retransmissions already answer no.
HARQ_STATUS_MAX = 3


def pf_priorities(tbs: torch.Tensor, delivered_average: torch.Tensor) -> torch.Tensor:
    """Rank UEs by one-layer rate over delivered throughput.

    Args:
        tbs: ``(UE, candidate_rank, allocation)`` transport block sizes from
            `evaluate_ranks`. Only values for one spatial layer are used.
        delivered_average: ``(UE,)`` windowed delivered throughput, already
            floored away from zero by `advance_pf_window`.

    Returns:
        ``(UE,)`` priority, higher being served sooner.
    """
    if tbs.shape[0] != delivered_average.shape[0]:
        raise ValueError(
            f"tbs covers {tbs.shape[0]} UEs but delivered_average covers "
            f"{delivered_average.shape[0]}"
        )
    return tbs[:, 0, :].mean(dim=1) / delivered_average


def harq_status(due_processes: torch.Tensor) -> torch.Tensor:
    """Classify each UE by how many retransmissions it owes this slot.

    Args:
        due_processes: ``(UE, processes due per slot)`` process ids, negative
            where the slot holds none, as `prepare_slot_processes` fills it.

    Returns:
        ``(UE,)`` long status: 1 for no due retransmissions, 2 for one, and
        3 for two or more. Statuses 1 and 2 allow a new HARQ process; 3 does not.
    """
    due = (due_processes >= 0).sum(dim=1)
    return (due + 1).clamp(max=HARQ_STATUS_MAX).to(torch.long)
