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

"""Immutable field-level provenance for configuration resolution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

type ValueOrigin = Literal["authored", "defaulted", "normalized", "derived"]


@dataclass(frozen=True, slots=True)
class ResolutionEvent:
    """Explain how one canonical configuration field obtained its value."""

    path: str
    origin: ValueOrigin
    rule: str
    inputs: tuple[str, ...] = ()
    source: str | None = None

    def __post_init__(self) -> None:
        if not self.path:
            raise ValueError("resolution provenance requires a field path")
        if self.origin not in ("authored", "defaulted", "normalized", "derived"):
            raise ValueError(f"unsupported resolution origin: {self.origin!r}")
        if not self.rule:
            raise ValueError("resolution provenance requires a rule")
        object.__setattr__(self, "inputs", tuple(self.inputs))


@dataclass(frozen=True, slots=True)
class ResolutionTrace:
    """Ordered immutable provenance sidecar for one resolved configuration."""

    events: tuple[ResolutionEvent, ...] = ()
    schema: str = "lls.resolution-trace.v1"

    def __post_init__(self) -> None:
        object.__setattr__(self, "events", tuple(self.events))
        paths = tuple(event.path for event in self.events)
        if len(paths) != len(set(paths)):
            raise ValueError("resolution provenance paths must be unique")

    def event(self, path: str) -> ResolutionEvent:
        """Return the provenance event for one canonical field path."""

        matches = tuple(value for value in self.events if value.path == path)
        if len(matches) != 1:
            raise KeyError(path)
        return matches[0]

    def with_events(self, *events: ResolutionEvent) -> "ResolutionTrace":
        """Return a trace extended without mutating the original trace."""

        replacements = {event.path: event for event in events}
        retained = tuple(
            event for event in self.events if event.path not in replacements
        )
        return ResolutionTrace((*retained, *events), self.schema)


__all__ = ["ResolutionEvent", "ResolutionTrace", "ValueOrigin"]
