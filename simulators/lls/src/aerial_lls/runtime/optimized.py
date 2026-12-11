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

"""Phase-3 prepared eager/graph execution over stable tensor trees."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Generic, Literal, TypeVar

import torch

from .cuda_graph import CudaGraphRunner, TensorTree
from .execution_signature import ExecutionSignature
from .telemetry import RuntimeTelemetry

OutputT = TypeVar("OutputT")
BackendSelection = Literal["eager", "graph"]


class GraphCapabilityError(RuntimeError):
    """Raised when forced graph execution has no accepted graph signature."""


@dataclass(frozen=True, slots=True)
class BackendDecision:
    requested: str
    selected: BackendSelection
    reason: str


class SlotExecutionPlan(Generic[OutputT]):
    """One signature with an authoritative eager and optional graph runner."""

    def __init__(
        self,
        signature: ExecutionSignature,
        eager: Callable[[TensorTree], OutputT],
        *,
        graph_enabled: bool,
        telemetry: RuntimeTelemetry | None = None,
        warmup: int = 3,
        rng_generator: torch.Generator | None = None,
        stream: torch.cuda.Stream | None = None,
        stable_inputs: bool = False,
    ) -> None:
        self.signature = signature
        self._eager = eager
        self.telemetry = telemetry or RuntimeTelemetry()
        self._graph_enabled = bool(graph_enabled)
        self._graph = (
            CudaGraphRunner(
                eager,
                telemetry=self.telemetry,
                warmup=warmup,
                rng_generator=rng_generator,
                allow_fallback=False,
                stream=stream,
                stable_inputs=stable_inputs,
            )
            if graph_enabled
            else None
        )
        self._closed = False
        self.last_decision: BackendDecision | None = None

    @property
    def graph_captured(self) -> bool:
        return bool(self._graph is not None and self._graph.captured)

    @property
    def graph_memory_bytes(self) -> int:
        return 0 if self._graph is None else self._graph.memory_bytes

    def execute(self, inputs: TensorTree, *, backend: str = "auto") -> OutputT:
        if self._closed:
            raise RuntimeError("slot execution plan is closed")
        try:
            requested = "graph" if backend == "cuda_graph" else backend
            if requested not in {"eager", "graph", "auto"}:
                raise ValueError(f"unknown execution backend: {backend!r}")
            if requested == "eager":
                self.last_decision = BackendDecision(
                    requested, "eager", "authoritative"
                )
                self.telemetry.increment("backend_eager_count")
                return self._eager(inputs)
            if self._graph is None:
                if requested == "graph":
                    self.telemetry.increment("graph_capability_failure_count")
                    raise GraphCapabilityError(
                        "forced graph backend is unavailable for execution signature "
                        f"{self.signature.cache_key}"
                    )
                self.last_decision = BackendDecision(
                    requested, "eager", "signature has no accepted graph"
                )
                self.telemetry.increment("backend_auto_eager_count")
                return self._eager(inputs)
            self.last_decision = BackendDecision(
                requested, "graph", "accepted signature"
            )
            self.telemetry.increment("backend_graph_count")
            return self._graph(inputs)
        finally:
            resources = getattr(self, "_runtime_resources", None)
            key = getattr(self, "_runtime_resource_key", None)
            if resources is not None and isinstance(key, str):
                from .resources import resource_bytes

                resources.update(
                    key,
                    byte_count=(
                        resource_bytes(
                            tuple(
                                value
                                for name, value in vars(self).items()
                                if name
                                not in {
                                    "_runtime_resources",
                                    "_runtime_resource_key",
                                    "telemetry",
                                }
                            )
                        )
                        + self.graph_memory_bytes
                    ),
                )

    def execute_candidate[StateT](
        self,
        inputs: TensorTree,
        *,
        backend: str = "auto",
        snapshot: Callable[[], StateT],
        restore: Callable[[StateT], None],
        validate: Callable[[OutputT], None] = lambda _result: None,
        commit: Callable[[OutputT], None] = lambda _result: None,
    ) -> OutputT:
        """Bind optimized execution to the Phase-2 candidate/commit contract."""

        state = snapshot()
        try:
            result = self.execute(inputs, backend=backend)
            validate(result)
            commit(result)
        except BaseException:
            restore(state)
            if self._graph is not None:
                self._graph.reset()
            self.telemetry.increment("optimized_candidate_abort_count")
            raise
        self.telemetry.increment("optimized_candidate_commit_count")
        return result

    def reset(self) -> None:
        if self._graph is not None:
            self._graph.reset()
        self.last_decision = None
        self.telemetry.increment("slot_execution_plan_reset_count")

    def close(self) -> None:
        self.reset()
        self._closed = True
        self.telemetry.increment("slot_execution_plan_close_count")


__all__ = [
    "BackendDecision",
    "BackendSelection",
    "GraphCapabilityError",
    "SlotExecutionPlan",
]
