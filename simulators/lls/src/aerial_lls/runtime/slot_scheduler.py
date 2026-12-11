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

"""Signature-cached complete-slot graph scheduling with transactional state."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Generic, TypeVar

from .cuda_graph import TensorTree
from .execution_signature import ExecutionSignature
from .optimized import SlotExecutionPlan
from .persistent_state import PersistentTensorState
from .policy import DeviceContext
from .telemetry import RuntimeTelemetry

OutputT = TypeVar("OutputT")


@dataclass(frozen=True, slots=True)
class SlotGraphDefinition(Generic[OutputT]):
    signature: ExecutionSignature
    execute: Callable[[TensorTree], OutputT]
    graph_enabled: bool = True


@dataclass(frozen=True, slots=True)
class ScheduledSlot:
    signature_key: str
    inputs: TensorTree


class SlotGraphScheduler(Generic[OutputT]):
    """Host-select cached slot graphs while tensor state crosses slot edges."""

    def __init__(
        self,
        definitions: Sequence[SlotGraphDefinition[OutputT]],
        context: DeviceContext,
        state: PersistentTensorState,
        *,
        telemetry: RuntimeTelemetry | None = None,
        warmup: int = 3,
    ) -> None:
        if not definitions:
            raise ValueError("slot graph scheduler requires definitions")
        keys = tuple(value.signature.cache_key for value in definitions)
        if len(keys) != len(set(keys)):
            raise ValueError("slot graph scheduler signatures must be unique")
        self.context = context
        self.state = state
        self.telemetry = telemetry or RuntimeTelemetry()
        self._plans = {
            definition.signature.cache_key: SlotExecutionPlan(
                definition.signature,
                definition.execute,
                graph_enabled=definition.graph_enabled,
                telemetry=self.telemetry,
                warmup=warmup,
                stream=context.stream,
            )
            for definition in definitions
        }

    @property
    def signatures(self) -> tuple[str, ...]:
        return tuple(self._plans)

    def pre_capture(self, inputs: Mapping[str, TensorTree]) -> None:
        """Capture every graph signature without advancing persistent state."""

        if set(inputs) != set(self._plans):
            raise ValueError("slot pre-capture input signatures do not match scheduler")
        snapshot = self.state.snapshot()
        try:
            with self.context.activate():
                for key, plan in self._plans.items():
                    if plan.graph_captured:
                        continue
                    plan.execute(inputs[key], backend="graph")
                    self.state.restore(snapshot)
        finally:
            self.state.restore(snapshot)
        self.context.synchronize(self.telemetry)
        self.telemetry.increment("slot_scheduler_precapture_count")

    def run(
        self,
        schedule: Sequence[ScheduledSlot],
        *,
        backend: str = "auto",
        validate: Callable[[OutputT], None] = lambda _result: None,
        commit: Callable[[OutputT], None] = lambda _result: None,
    ) -> tuple[OutputT, ...]:
        if not schedule:
            raise ValueError("slot graph schedule must not be empty")
        results: list[OutputT] = []
        with self.context.activate():
            for slot in schedule:
                try:
                    plan = self._plans[slot.signature_key]
                except KeyError as error:
                    raise RuntimeError(
                        f"slot signature is not qualified: {slot.signature_key}"
                    ) from error
                result = plan.execute_candidate(
                    slot.inputs,
                    backend=backend,
                    snapshot=self.state.snapshot,
                    restore=self.state.restore,
                    validate=validate,
                    commit=lambda value: self._commit(value, commit),
                )
                results.append(result)
                self.telemetry.increment("slot_scheduler_replay_count")
        return tuple(results)

    def _commit(self, result: OutputT, callback: Callable[[OutputT], None]) -> None:
        callback(result)
        self.state.commit()

    def close(self) -> None:
        for plan in self._plans.values():
            plan.close()
        self._plans.clear()
        self.telemetry.increment("slot_scheduler_close_count")


__all__ = ["ScheduledSlot", "SlotGraphDefinition", "SlotGraphScheduler"]
