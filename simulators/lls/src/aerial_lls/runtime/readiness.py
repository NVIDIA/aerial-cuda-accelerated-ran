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

"""Fail-closed graph-readiness evidence for prepared channel plans."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from .telemetry import RuntimeTelemetry, TelemetrySnapshot


class ReadinessPlan(Protocol):
    @property
    def graph_supported(self) -> bool: ...

    @property
    def graph_blockers(self) -> tuple[str, ...]: ...

    @property
    def telemetry(self) -> RuntimeTelemetry: ...


@dataclass(frozen=True, slots=True)
class GraphReadinessReport:
    plan_type: str
    graph_supported: bool
    blockers: tuple[str, ...]
    workspace_allocated_bytes: int
    workspace_hot_growth_bytes: int
    rng_draw_count: int
    host_boundary_count: int
    schema: str = "lls.graph-readiness.v1"

    @classmethod
    def from_plan(cls, plan: ReadinessPlan) -> "GraphReadinessReport":
        snapshot: TelemetrySnapshot = plan.telemetry.snapshot()
        counters = snapshot.counters
        return cls(
            plan_type=f"{type(plan).__module__}.{type(plan).__qualname__}",
            graph_supported=bool(plan.graph_supported),
            blockers=tuple(plan.graph_blockers),
            workspace_allocated_bytes=int(counters.get("workspace_prepared_bytes", 0)),
            workspace_hot_growth_bytes=int(
                counters.get("arena_hot_path_growth_bytes", 0)
            ),
            rng_draw_count=int(counters.get("rng_draw_count", 0)),
            host_boundary_count=int(counters.get("host_boundary_count", 0)),
        )

    @property
    def ready(self) -> bool:
        return self.graph_supported and not self.blockers


__all__ = ["GraphReadinessReport"]
