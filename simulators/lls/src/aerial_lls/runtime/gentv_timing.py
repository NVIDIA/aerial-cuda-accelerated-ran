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

"""Opt-in, low-overhead GenTV phase timing.

Activate :func:`gentv_phase_timing` to emit one machine-readable line per
phase. Worker stdout is already replayed in selected-case order by the
regression process pool, so the resulting stream remains deterministic.
"""

from __future__ import annotations

import re
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from time import perf_counter
from typing import Iterator

_TIMING_ENABLED: ContextVar[bool] = ContextVar(
    "lls_gentv_phase_timing_enabled", default=False
)
_PHASE_RECORD = re.compile(
    r"^GENTV_PHASE case=(?P<case>\S+) phase=(?P<phase>\S+) "
    r"seconds=(?P<seconds>[0-9]+(?:\.[0-9]+)?)$"
)


@dataclass(frozen=True, slots=True)
class GentvPhaseSummary:
    """Deterministic reduction of replayed worker phase records."""

    phase: str
    cases: int
    total_seconds: float
    maximum_seconds: float


def gentv_phase_timing_enabled() -> bool:
    """Return whether detailed GenTV phase records were requested."""

    return _TIMING_ENABLED.get()


@contextmanager
def gentv_phase_timing(enabled: bool = True) -> Iterator[None]:
    """Explicitly enable or disable phase timing in the current context."""

    token = _TIMING_ENABLED.set(bool(enabled))
    try:
        yield
    finally:
        _TIMING_ENABLED.reset(token)


@contextmanager
def gentv_timed_phase(case_id: int | None, phase: str) -> Iterator[None]:
    """Measure one phase without adding clocks or output in normal runs."""

    if not gentv_phase_timing_enabled():
        yield
        return
    started = perf_counter()
    try:
        yield
    finally:
        elapsed = perf_counter() - started
        case = "none" if case_id is None else str(int(case_id))
        print(f"GENTV_PHASE case={case} phase={phase} seconds={elapsed:.9f}")


def summarize_gentv_phase_timings(text: str) -> tuple[GentvPhaseSummary, ...]:
    """Aggregate a deterministic parent-replayed worker output stream."""

    values: dict[str, list[float]] = {}
    for line in text.splitlines():
        match = _PHASE_RECORD.match(line.strip())
        if match is None:
            continue
        values.setdefault(match.group("phase"), []).append(
            float(match.group("seconds"))
        )
    return tuple(
        GentvPhaseSummary(
            phase=phase,
            cases=len(seconds),
            total_seconds=sum(seconds),
            maximum_seconds=max(seconds),
        )
        for phase, seconds in sorted(values.items())
    )


__all__ = [
    "GentvPhaseSummary",
    "gentv_phase_timing",
    "gentv_phase_timing_enabled",
    "gentv_timed_phase",
    "summarize_gentv_phase_timings",
]
