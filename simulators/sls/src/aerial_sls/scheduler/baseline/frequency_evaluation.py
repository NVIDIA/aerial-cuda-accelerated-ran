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

"""Allocation-local and whole-transmission estimates for a frequency layout."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .group_evaluation import AllocationEvaluation
    from .groups import FrequencyLayout
    from .tb_eval import TransportBlockEvaluation


@dataclass(frozen=True)
class FrequencyLayoutEvaluation:
    """Physical layout with allocation-local and optional whole-TB estimates.

    Pairing and pruning require estimates produced by the same allocation
    search. The provenance token identifies that search without retaining it.
    Existing records and their input tensors are treated as read-only values.
    Changing the layout or allocation estimates requires clearing or recomputing
    the whole-TB estimates. Their presence does not establish that finalization
    has removed unsupported transmissions.

    Args:
        layout: Physical PRB ranges, allocation members and deferred retries.
        allocations: One estimate per layout group, in the same order; ``None``
            means the group has no usable estimate and cannot establish PF
            improvement or HARQ feasibility.
        _search_token: Opaque evaluation-session identity, or ``None`` for an
            unowned record that cannot be passed into an allocation search.
        new_tb_evaluations: Whole-TB estimates for new transmissions only, ordered
            by TDS queue position and then process ID. Each estimate provides
            one common MCS and total TBS in bits across its retained groups.
            ``None`` means not calculated; ``()`` means calculated with no new
            TBs. Retransmission parameters remain in shared HARQ state.

    Raises:
        ValueError: Estimate count, group membership or evaluation-session
            identity does not match the layout and its provenance token.
    """

    layout: FrequencyLayout
    allocations: tuple[AllocationEvaluation | None, ...]
    _search_token: object | None = field(default=None, repr=False, compare=False)
    new_tb_evaluations: tuple[TransportBlockEvaluation, ...] | None = None

    def __post_init__(self) -> None:
        """Require estimates to match the layout groups and their evaluation session."""
        if len(self.allocations) != len(self.layout.groups):
            raise ValueError("allocation evaluations must match the number of layout groups")
        for index, (group, evaluation) in enumerate(
            zip(self.layout.groups, self.allocations, strict=True)
        ):
            if evaluation is not None and evaluation.group != group:
                raise ValueError(
                    f"allocation evaluation at index {index} must match its layout group"
                )
            if (
                evaluation is not None
                and self._search_token is not None
                and evaluation._search_token is not self._search_token
            ):
                raise ValueError(
                    f"allocation evaluation at index {index} belongs to another search"
                )
