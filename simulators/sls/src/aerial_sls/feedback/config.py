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

"""CSI feedback configuration."""

import math
from dataclasses import dataclass

_ALLOWED_SLOT_TYPES = {
    "csirs": {"D"},
    "srs": {"U"},
    "perfect": {"D", "U"},
}
_CQI_GRANULARITIES = {"wideband", "per_allocation"}


@dataclass(frozen=True)
class Csi:
    """Periodic CSI feedback configuration, for one feedback process.

    Cadence is a property of the process, not of the simulation or the scheduler:
    each `Csi` in a run resolves its own period, so CSI-RS and SRS can refresh at
    different rates. There is deliberately no separate CQI period — one process
    regenerates one bundled report atomically, so every quantity in a report
    shares `availability_rate_ms`, and a second field would name it twice.

    `cqi_granularity` applies to CSI-RS alone, because only a codebook report
    carries a CQI the UE chose and sent; SRS is measured by the gNB itself, which
    genuinely holds it per allocation. `None` defers to the consuming algorithm,
    so no default flips when a scheduler needs the other form.
    """

    type: str = "perfect"
    """Measurement source: ``"perfect"``, ``"csirs"``, or ``"srs"``."""
    max_rank: int = 2
    """Maximum number of spatial layers reported per UE."""
    availability_rate_ms: float = 10.0
    """Time between feedback reports in milliseconds."""
    offset_slots: int | None = None
    """First eligible reporting slot, or ``None`` for the process default."""
    slot_types: tuple[str, ...] | None = None
    """Eligible slot types, or ``None`` for those implied by ``type``."""
    cqi_granularity: str | None = None
    """CSI-RS CQI resolution, or ``None`` to let the consuming algorithm choose."""

    def __post_init__(self) -> None:  # noqa: D105
        if self.type not in {"perfect", "csirs", "srs"}:
            raise ValueError(f"type must be 'perfect', 'csirs', or 'srs', got {self.type!r}")
        if (
            isinstance(self.max_rank, bool)
            or not isinstance(self.max_rank, int)
            or self.max_rank < 1
        ):
            raise ValueError("max_rank must be a positive integer")
        if not math.isfinite(self.availability_rate_ms) or self.availability_rate_ms <= 0:
            raise ValueError("availability_rate_ms must be finite and positive")
        if self.offset_slots is not None and (
            isinstance(self.offset_slots, bool)
            or not isinstance(self.offset_slots, int)
            or self.offset_slots < 0
        ):
            raise ValueError("offset_slots must be a non-negative integer")
        if self.cqi_granularity is not None:
            if self.cqi_granularity not in _CQI_GRANULARITIES:
                allowed = sorted(_CQI_GRANULARITIES)
                raise ValueError(
                    f"cqi_granularity must be one of {allowed}, got {self.cqi_granularity!r}"
                )
            if self.type != "csirs":
                raise ValueError(
                    f"cqi_granularity does not apply to {self.type!r}: only a CSI-RS report "
                    "carries a UE-reported CQI"
                )
        if self.slot_types is not None:
            slot_types = tuple(self.slot_types)
            object.__setattr__(self, "slot_types", slot_types)
            invalid = set(slot_types) - _ALLOWED_SLOT_TYPES[self.type]
            if invalid or not slot_types:
                allowed = sorted(_ALLOWED_SLOT_TYPES[self.type])
                raise ValueError(
                    f"invalid slot types for {self.type}: {sorted(invalid)}; allowed: {allowed}"
                )


__all__ = ["Csi"]
