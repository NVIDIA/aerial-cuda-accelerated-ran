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

"""Resolve spatial-layer limits without changing PHY or storage capacities."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from ...shared._validation import require_int_at_least
from .config import BaselineParameters

if TYPE_CHECKING:
    from ...sim_params import SimParams
    from .rank_evaluation import RankEstimates


@dataclass(frozen=True)
class LayerLimits:
    """Effective limits for one allocation; each rank entry describes one UE."""

    per_ue: int
    per_allocation: int
    ues_per_allocation: int

    def __post_init__(self) -> None:
        """Require positive capacities and the baseline scheduler's two-layer UE bound."""
        require_int_at_least("per_ue", self.per_ue, 1)
        require_int_at_least("per_allocation", self.per_allocation, 1)
        require_int_at_least("ues_per_allocation", self.ues_per_allocation, 1)
        if self.per_ue > 2:
            raise ValueError("the baseline scheduler supports at most two layers per UE")

    def allows(self, ranks: Sequence[int]) -> bool:
        """Count spatial layers separately from distinct UE members."""
        return (
            all(1 <= rank <= self.per_ue for rank in ranks)
            and sum(ranks) <= self.per_allocation
            and len(ranks) <= self.ues_per_allocation
        )

    def for_estimates(self, estimates: RankEstimates) -> LayerLimits:
        """Restrict ranks and total layers to the stored channel dimensions."""
        channel = estimates.effective_channel
        return replace(
            self,
            per_ue=min(self.per_ue, estimates.mcs.shape[1], channel.shape[-1]),
            per_allocation=min(self.per_allocation, channel.shape[-2]),
        )


def layer_limits_from_params(p: SimParams, estimates: RankEstimates) -> LayerLimits:
    """Combine baseline scheduler, runtime capacities and available channel estimates."""
    assert isinstance(p.scheduler.parameters, BaselineParameters)
    return LayerLimits(
        per_ue=min(2, p.max_ue_rank),
        per_allocation=min(p.scheduler.parameters.max_layers_per_allocation, p.max_bs_rank),
        ues_per_allocation=min(p.max_num_ues_mu_mimo, p.max_bs_rank),
    ).for_estimates(estimates)
