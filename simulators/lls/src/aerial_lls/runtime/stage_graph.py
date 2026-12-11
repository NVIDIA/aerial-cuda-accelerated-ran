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

"""Fixed tensor-stage composition shared by channel and mixed-slot graphs."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from .cuda_graph import TensorTree
from .execution_signature import ExecutionSignature
from .optimized import SlotExecutionPlan
from .policy import DeviceContext
from .telemetry import RuntimeTelemetry


@dataclass(frozen=True, slots=True)
class NumericalStage:
    name: str
    function: Callable[[TensorTree], TensorTree]


class StageGraphPlan:
    """Compose fixed numerical stages while leaving Python observers outside."""

    def __init__(
        self,
        signature: ExecutionSignature,
        stages: Sequence[NumericalStage],
        context: DeviceContext,
        *,
        graph_enabled: bool,
        telemetry: RuntimeTelemetry | None = None,
        warmup: int = 3,
    ) -> None:
        if not stages or len({stage.name for stage in stages}) != len(stages):
            raise ValueError("stage graph requires unique named stages")
        self.stages = tuple(stages)
        self.context = context
        self.telemetry = telemetry or RuntimeTelemetry()

        def execute(value: TensorTree) -> TensorTree:
            for stage in self.stages:
                value = stage.function(value)
                self.telemetry.increment(f"stage.{stage.name}.count")
            return value

        self.execution = SlotExecutionPlan(
            signature,
            execute,
            graph_enabled=graph_enabled,
            telemetry=self.telemetry,
            warmup=warmup,
            stream=context.stream,
        )

    def run(self, inputs: TensorTree, *, backend: str = "auto") -> TensorTree:
        with self.context.activate():
            return self.execution.execute(inputs, backend=backend)


__all__ = ["NumericalStage", "StageGraphPlan"]
