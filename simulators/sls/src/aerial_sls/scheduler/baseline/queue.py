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

"""Align the baseline scheduler's time-domain state with the selected UE queue.

`rolling_pf` remains globally UE-indexed and is intentionally not reordered.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .rank_evaluation import RankEstimates

if TYPE_CHECKING:
    import torch

    from .scheduler import TimeDomainSchedOutput

__all__ = ["align_to_queue"]


def align_to_queue(state: TimeDomainSchedOutput, order: torch.Tensor) -> None:
    """Reorder and trim outputs owned by the baseline scheduler to match the candidate list.

    Args:
        state: Time-domain output from the baseline scheduler.
        order: ``(queued,)`` positions in the original eligible-UE list, after
            sorting and applying the limit with `SchedulerModel.priority_order`.
    """
    estimates = state.rank_estimates
    state.rank_estimates = RankEstimates(
        effective_channel=estimates.effective_channel[order],
        sinr=estimates.sinr[order],
        mcs=estimates.mcs[order],
        tbs=estimates.tbs[order],
    )

    state.harq_status = state.harq_status[order]
