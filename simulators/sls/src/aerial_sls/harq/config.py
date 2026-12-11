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

"""Public HARQ configuration."""

from dataclasses import dataclass

from ..shared._validation import require_int_at_least

__all__ = ["Harq"]


@dataclass(frozen=True)
class Harq:
    """Configure HARQ combining and retransmission timing.

    Args:
        mode: Combining mode: ``"off"``, ``"chase"``, or ``"ir"``.
        max_retx: Nonnegative integer number of retransmissions allowed after
            the initial transmission; ignored when HARQ is off.
        retx_csi_rank: ``"locked"`` retains the original reported rank;
            ``"free"`` allows feedback rank selection only when HARQ is off.
        min_delay_slots: Positive integer minimum delay between
            attempts, in wall-clock slots. Defaults to four. TDD retries also
            require a slot eligible for the payload direction. Ignored when
            HARQ is off.

    Raises:
        ValueError: A mode, rank policy, count or delay is invalid, including
            boolean or non-integer counts and delays.
    """

    mode: str = "off"
    """Combining mode: ``"off"``, ``"chase"``, or ``"ir"``."""
    max_retx: int = 4
    """Maximum retransmissions after the initial transmission."""
    retx_csi_rank: str = "locked"
    """Rank a UE reports for an allocation it is retransmitting in.

    ``"locked"`` keeps the rank of the original transmission, which
    Chase combining requires: the accumulated SINR is only meaningful across
    rounds that carried the same number of layers. ``"free"`` lets the UE
    re-select its rank at every CSI opportunity.
    """
    min_delay_slots: int = 4
    """Minimum delay between attempts in wall-clock slots; must be positive."""

    def __post_init__(self) -> None:  # noqa: D105
        if self.mode not in {"off", "chase", "ir"}:
            raise ValueError(f"mode must be 'off', 'chase', or 'ir', got {self.mode!r}")
        require_int_at_least("max_retx", self.max_retx, 0)
        require_int_at_least("min_delay_slots", self.min_delay_slots, 1)
        if self.retx_csi_rank not in {"locked", "free"}:
            raise ValueError(
                f"retx_csi_rank must be 'locked' or 'free', got {self.retx_csi_rank!r}"
            )
        if self.mode != "off" and self.retx_csi_rank != "locked":
            raise ValueError("HARQ combining requires retx_csi_rank='locked'")
