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

"""Simulation-level orchestration knobs ([simulation] section)."""

from __future__ import annotations

from dataclasses import dataclass

from ..frame import simulation_mode_for, validate_tdd_pattern
from ..shared._validation import require_int_at_least


@dataclass(frozen=True)
class SimConfig:
    """Orchestration knobs: duplexing, link direction, slots, seed.

    Args:
        duplex: ``"FDD"`` (default) or ``"TDD"``.
        direction: Payload direction: ``"dl"``, ``"ul"``, or ``"both"``.
        num_slots: Positive number of wall-clock slots to simulate.
        tdd_pattern: Five- or ten-slot ``D``/``U``/``S`` sequence; ``None``
            selects ``"DDDSU"`` for TDD or an empty string for FDD.
        seed: Random seed, or ``None`` to leave the generator unseeded.

    Raises:
        ValueError: Duplex, direction, slot count, or TDD pattern is invalid.
    """

    duplex: str = "FDD"
    """Duplexing mode: ``"FDD"`` or ``"TDD"``."""
    direction: str = "dl"
    """Simulated link direction: ``"dl"``, ``"ul"``, or ``"both"``."""
    num_slots: int = 1000
    """Number of wall-clock slots to simulate."""
    tdd_pattern: str | None = None
    """TDD slot sequence, or ``None`` to select ``"DDDSU"`` for TDD."""
    seed: int | None = None
    """Random seed, or ``None`` to leave the generator unseeded."""

    def __post_init__(self) -> None:  # noqa: D105
        simulation_mode_for(self.duplex, self.direction)
        require_int_at_least("num_slots", self.num_slots, 1)
        if self.tdd_pattern is None:
            object.__setattr__(self, "tdd_pattern", "DDDSU" if self.duplex == "TDD" else "")
        if self.duplex == "TDD" and not self.tdd_pattern:
            raise ValueError("duplex='TDD' requires tdd_pattern")
        if self.duplex == "FDD" and self.tdd_pattern:
            raise ValueError("tdd_pattern is only valid when duplex='TDD'")
        if self.tdd_pattern:
            validate_tdd_pattern(self.tdd_pattern, self.direction)

    @property
    def simulation_mode(self) -> int:
        """Return the internal mode for the configured duplex and direction.

        Returns:
            Integer mode identifier used by the simulation engine.
        """
        return simulation_mode_for(self.duplex, self.direction)
