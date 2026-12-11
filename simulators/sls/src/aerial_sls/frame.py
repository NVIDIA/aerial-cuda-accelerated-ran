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

"""TDD frame-pattern validation."""

from typing import Literal, cast

type SlotType = Literal["D", "U", "S"]

SIMULATION_MODES = {
    ("FDD", "dl"): 1,
    ("FDD", "ul"): 2,
    ("TDD", "dl"): 3,
    ("TDD", "ul"): 4,
    ("TDD", "both"): 5,
}


def simulation_mode_for(duplex: str, direction: str) -> int:
    """Return the internal mode for a supported duplex/direction pair."""
    try:
        return SIMULATION_MODES[(duplex, direction)]
    except KeyError as exc:
        raise ValueError(
            f"unsupported (duplex={duplex!r}, direction={direction!r}); "
            f"valid: {sorted(SIMULATION_MODES)}"
        ) from exc


def normalize_tdd_pattern(pattern: str) -> tuple[SlotType, ...]:
    """Validate and expand a five- or ten-slot TDD pattern."""
    if len(pattern) not in {5, 10}:
        raise ValueError("tdd_pattern must contain exactly 5 or 10 D/U/S characters")
    invalid = sorted(set(pattern) - {"D", "U", "S"})
    if invalid:
        raise ValueError(f"tdd_pattern contains invalid characters: {invalid}")
    expanded = pattern * 2 if len(pattern) == 5 else pattern
    return cast(tuple[SlotType, ...], tuple(expanded))


def validate_tdd_pattern(pattern: str, direction: str) -> tuple[SlotType, ...]:
    """Require the slots needed by the selected simulation direction."""
    slots = normalize_tdd_pattern(pattern)
    required = {"dl": {"D"}, "ul": {"U"}, "both": {"D", "U"}}[direction]
    missing = required - set(slots)
    if missing:
        raise ValueError(f"tdd_pattern is missing required slot types: {sorted(missing)}")
    return slots


__all__ = [
    "SIMULATION_MODES",
    "SlotType",
    "normalize_tdd_pattern",
    "simulation_mode_for",
    "validate_tdd_pattern",
]
