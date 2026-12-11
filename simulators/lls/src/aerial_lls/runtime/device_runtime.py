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

"""Session-scoped device context and prepared-plan cache."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
from typing import Any

import torch

from .cache import BoundedCache
from .capabilities import (
    CapabilityBackendDecision,
    SignatureCapability,
    SignatureCapabilityRegistry,
)
from .completion import CompletionToken
from .cuda_graph import TensorTree
from .execution_signature import ExecutionSignature
from .optimized import SlotExecutionPlan
from .plan import PreparedPlan
from .policy import DeviceContext, ExecutionPolicy
from .resources import RuntimeResourceRegistry
from .signature import PlanSignature
from .streams import (
    CompletionEventPool,
    ExecutionStreamPool,
    MultiStreamExecutor,
    StreamAssignment,
)
from .telemetry import RuntimeTelemetry

_DEFAULT_PLAN_PREPARATION_BYTES = 64 * 1024 * 1024
_DEFAULT_EXECUTION_PREPARATION_BYTES = 32 * 1024 * 1024
_DEFAULT_RESOURCE_MEMORY_FRACTION = 0.8


def _bounded_estimate(resources: RuntimeResourceRegistry, estimate: int) -> int:
    return (
        int(estimate)
        if resources.max_bytes is None
        else min(int(estimate), resources.max_bytes)
    )


def _default_resource_budget(device: torch.device) -> int | None:
    """Return a worker-capacity bound, independent of plan-cache policy."""

    if device.type != "cuda":
        return None
    _free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    # A worker can initialize while sibling contexts temporarily occupy most
    # of the device. Basing its process-local registry on that instantaneous
    # free value can leave it with a few MiB permanently, even after the
    # sibling work completes. Physical-device admission already accounts for
    # current free memory and all sibling contexts; this local bound represents
    # the capacity of one worker and must therefore be stable.
    return max(1, int(total_bytes * _DEFAULT_RESOURCE_MEMORY_FRACTION))


@dataclass(frozen=True, slots=True)
class DeviceMemorySnapshot:
    allocated_bytes: int
    reserved_bytes: int
    peak_allocated_bytes: int
    peak_reserved_bytes: int


class PlanCache:
    """One session-level cache keyed only by canonical plan signatures."""

    def __init__(
        self,
        context: DeviceContext,
        *,
        max_entries: int = 32,
        max_bytes: int | None = None,
        telemetry: RuntimeTelemetry | None = None,
        resources: RuntimeResourceRegistry | None = None,
    ) -> None:
        self.context = context
        self.telemetry = telemetry or RuntimeTelemetry()
        self.resources = resources
        self._max_bytes = None if max_bytes is None else int(max_bytes)
        if self._max_bytes is not None and self._max_bytes < 1:
            raise ValueError("max_bytes must be positive")
        self._baseline_allocated = (
            torch.cuda.memory_allocated(context.device)
            if context.device.type == "cuda"
            else 0
        )
        self._cache: BoundedCache[PlanSignature, PreparedPlan[Any, Any]] = BoundedCache(
            max_entries,
            telemetry=self.telemetry,
            on_evict=self._on_evict,
        )
        self._retained_for_slot: dict[int, PreparedPlan[Any, Any]] | None = None
        self._retired_for_slot: set[int] = set()

    def _on_evict(self, plan: PreparedPlan[Any, Any]) -> None:
        if self._retained_for_slot is not None and id(plan) in self._retained_for_slot:
            self._retired_for_slot.add(id(plan))
            return
        key = getattr(plan, "_runtime_resource_key", None)
        if self.resources is not None and isinstance(key, str):
            if self.resources._retire_when_unpinned(
                key, on_retire=lambda _value: plan.close()
            ):
                return
        plan.close()

    @contextmanager
    def _retain_for_slot(self, cache_keys: tuple[str, ...]) -> Iterator[None]:
        """Keep committed plans usable until a rollback-capable slot finishes."""
        if self._retained_for_slot is not None:
            raise RuntimeError("nested plan-retention transactions are unsupported")
        selected = set(cache_keys)
        original = tuple(
            (signature, plan)
            for signature, plan in zip(
                self._cache.keys, self._cache.values, strict=True
            )
            if signature.cache_key in selected
        )
        with ExitStack() as pins:
            if self.resources is not None:
                for _, plan in original:
                    pins.enter_context(self.resources.pin(plan._runtime_resource_key))
            self._retained_for_slot = {id(plan): plan for _, plan in original}
            try:
                yield
            except BaseException:
                for signature, plan in original:
                    self._cache.get_or_create(signature, lambda plan=plan: plan)
                raise
            finally:
                retained = self._retained_for_slot
                retired = self._retired_for_slot
                self._retained_for_slot = None
                self._retired_for_slot = set()
                pins.close()
                for identity in retired:
                    plan = retained[identity]
                    if not any(value is plan for value in self._cache.values):
                        self._on_evict(plan)

    def __len__(self) -> int:
        return len(self._cache)

    @property
    def signatures(self) -> tuple[PlanSignature, ...]:
        return self._cache.keys

    def _resident_plan(self, cache_key: str) -> PreparedPlan[Any, Any] | None:
        """Look up an owned plan without creating it or changing LRU order."""
        with self.resources._lock if self.resources is not None else nullcontext():
            return next(
                (
                    plan
                    for signature, plan in zip(
                        self._cache.keys, self._cache.values, strict=True
                    )
                    if signature.cache_key == cache_key
                ),
                None,
            )

    def resolve[InputT, OutputT](
        self,
        signature: PlanSignature,
        factory: Callable[
            [DeviceContext, RuntimeTelemetry], PreparedPlan[InputT, OutputT]
        ],
    ) -> PreparedPlan[InputT, OutputT]:
        with self.resources._lock if self.resources is not None else nullcontext():
            return self._resolve(signature, factory)

    def _resolve[InputT, OutputT](
        self,
        signature: PlanSignature,
        factory: Callable[
            [DeviceContext, RuntimeTelemetry], PreparedPlan[InputT, OutputT]
        ],
    ) -> PreparedPlan[InputT, OutputT]:
        if signature not in self.signatures:
            if self.resources is not None and self.resources.sealed:
                raise RuntimeError("sealed plan cache rejected an unprepared signature")
            self._trim_to_budget()

        def create() -> PreparedPlan[InputT, OutputT]:
            plan = factory(self.context, self.telemetry)
            if plan.context is not self.context:
                raise ValueError("cached plans must use the session DeviceContext")
            if tuple(str(value) for value in plan.policy.fingerprint) != (
                signature.policy_fingerprint
            ):
                raise ValueError("plan policy does not match its PlanSignature")
            if self.resources is not None:
                estimate = _bounded_estimate(
                    self.resources,
                    int(
                        getattr(
                            plan,
                            "preparation_peak_estimate_bytes",
                            _DEFAULT_PLAN_PREPARATION_BYTES,
                        )
                    ),
                )
                self.resources.admit(estimate, family=signature.workflow)
                resource_key = f"plan:{signature.cache_key}"
                setattr(plan, "_runtime_resource_key", resource_key)
                self.resources.own(
                    resource_key,
                    plan,
                    kind="prepared-plan",
                    family=signature.workflow,
                    byte_count=0,
                    estimated_peak_bytes=estimate,
                    on_evict=lambda value: (
                        self._cache.discard(signature) or value.close()
                    ),
                )
            return plan

        return self._cache.get_or_create(signature, create)  # type: ignore[return-value]

    def _trim_to_budget(self) -> None:
        if self._max_bytes is None:
            return
        if self.resources is not None:
            records = {
                record.key: record.byte_count for record in self.resources.records
            }
            resident = sum(
                records.get(f"plan:{signature.cache_key}", 0)
                for signature in self.signatures
            )
            while len(self._cache) and resident > self._max_bytes:
                self._cache.pop_oldest()
                self.telemetry.increment("plan_cache_budget_eviction_count")
                records = {
                    record.key: record.byte_count for record in self.resources.records
                }
                resident = sum(
                    records.get(f"plan:{signature.cache_key}", 0)
                    for signature in self.signatures
                )
            return
        if self.context.device.type != "cuda":
            return
        while len(self._cache) and (
            torch.cuda.memory_allocated(self.context.device) - self._baseline_allocated
            > self._max_bytes
        ):
            self._cache.pop_oldest()
            self.telemetry.increment("plan_cache_budget_eviction_count")

    def reset(self) -> None:
        with self.resources._lock if self.resources is not None else nullcontext():
            self._cache.reset()

    def invalidate_cache_keys(self, cache_keys: tuple[str, ...]) -> int:
        """Evict only prepared signatures selected by a typed owner delta."""

        with self.resources._lock if self.resources is not None else nullcontext():
            selected = set(cache_keys)
            removed = 0
            for signature in self.signatures:
                if signature.cache_key in selected:
                    removed += int(self._cache.discard(signature))
            return removed


class ExecutionPlanCache:
    """Bounded Phase-3 execution-strategy cache with owned graph lifecycle."""

    def __init__(
        self,
        *,
        max_entries: int = 16,
        telemetry: RuntimeTelemetry | None = None,
        resources: RuntimeResourceRegistry | None = None,
    ) -> None:
        self.telemetry = telemetry or RuntimeTelemetry()
        self.resources = resources
        self._cache: BoundedCache[str, SlotExecutionPlan[Any]] = BoundedCache(
            max_entries,
            telemetry=self.telemetry,
            on_evict=self._on_evict,
        )

    def _on_evict(self, plan: SlotExecutionPlan[Any]) -> None:
        key = getattr(plan, "_runtime_resource_key", None)
        if self.resources is not None and isinstance(key, str):
            self.resources.remove(key)
        plan.close()

    def __len__(self) -> int:
        return len(self._cache)

    @property
    def signatures(self) -> tuple[ExecutionSignature, ...]:
        return tuple(plan.signature for plan in self._cache_values())

    def _cache_values(self) -> tuple[SlotExecutionPlan[Any], ...]:
        return self._cache.values

    def resolve[OutputT](
        self,
        signature: ExecutionSignature,
        factory: Callable[[], SlotExecutionPlan[OutputT]],
    ) -> SlotExecutionPlan[OutputT]:
        with self.resources._lock if self.resources is not None else nullcontext():
            return self._resolve(signature, factory)

    def _resolve[OutputT](
        self,
        signature: ExecutionSignature,
        factory: Callable[[], SlotExecutionPlan[OutputT]],
    ) -> SlotExecutionPlan[OutputT]:
        def create() -> SlotExecutionPlan[OutputT]:
            estimate = 0
            if self.resources is not None:
                estimate = _bounded_estimate(
                    self.resources, _DEFAULT_EXECUTION_PREPARATION_BYTES
                )
                self.resources.admit(estimate, family=signature.plan.workflow)
            plan = factory()
            if plan.signature != signature:
                raise ValueError("execution plan does not match its signature")
            if self.resources is not None:
                resource_key = f"execution-plan:{signature.cache_key}"
                setattr(plan, "_runtime_resource_key", resource_key)
                setattr(plan, "_runtime_resources", self.resources)
                self.resources.own(
                    resource_key,
                    plan,
                    kind="execution-plan",
                    family=signature.plan.workflow,
                    byte_count=0,
                    estimated_peak_bytes=estimate,
                    on_evict=lambda _value: self._cache.discard(signature.cache_key),
                )
            return plan

        plan = self._cache.get_or_create(signature.cache_key, create)
        resource_key = getattr(plan, "_runtime_resource_key", None)
        if self.resources is not None and isinstance(resource_key, str):
            self.resources.update(resource_key)
        return plan  # type: ignore[return-value]

    def reset(self) -> None:
        with self.resources._lock if self.resources is not None else nullcontext():
            self._cache.reset()


class DeviceRuntime:
    """Minimal Phase-1 owner of context, telemetry, and prepared plans."""

    def __init__(
        self,
        policy: ExecutionPolicy,
        *,
        max_plan_entries: int = 32,
        max_plan_cache_bytes: int | None = None,
        max_execution_entries: int = 16,
        max_resource_bytes: int | None = None,
        device_timing: bool = False,
    ) -> None:
        self.policy = policy
        self.telemetry = RuntimeTelemetry(device_timing=device_timing)
        # Eager channel workflows execute on the default stream. Explicit
        # graph runtimes own the non-default stream required for capture.
        self.context = DeviceContext.create(
            policy, create_stream=policy.mode in ("graph", "cuda_graph")
        )
        resource_budget = (
            _default_resource_budget(self.context.device)
            if max_resource_bytes is None
            else max_resource_bytes
        )
        self.resources = RuntimeResourceRegistry(
            self.context.device,
            self.telemetry,
            max_bytes=resource_budget,
        )
        self.context.resources = self.resources
        self.resources.observe(
            "stream:owner",
            self.context.stream if self.context.stream is not None else self.context,
            kind="execution-stream",
            family="runtime",
            byte_count=0,
        )
        self.plan_cache = PlanCache(
            self.context,
            max_entries=max_plan_entries,
            max_bytes=max_plan_cache_bytes,
            telemetry=self.telemetry,
            resources=self.resources,
        )
        self.execution_plan_cache = ExecutionPlanCache(
            max_entries=max_execution_entries,
            telemetry=self.telemetry,
            resources=self.resources,
        )
        self.capabilities = SignatureCapabilityRegistry()
        self._stream_pools: BoundedCache[tuple[str, ...], ExecutionStreamPool] = (
            BoundedCache(
                8,
                telemetry=self.telemetry,
                on_evict=lambda pool: pool.close(),
            )
        )
        self.completion_events = (
            CompletionEventPool(self.context.device)
            if self.context.device.type == "cuda"
            else None
        )
        if self.completion_events is not None:
            self.resources.observe(
                "events:completion",
                self.completion_events,
                kind="event-pool",
                family="runtime",
                byte_count=0,
            )

    def execution_streams(self, roles: tuple[str, ...]) -> ExecutionStreamPool:
        if self.context.device.type != "cuda":
            raise ValueError("execution streams require a CUDA device runtime")
        pool = self._stream_pools.get_or_create(
            roles, lambda: ExecutionStreamPool(self.context.device, roles)
        )
        self.resources.observe(
            "streams:" + ",".join(roles),
            pool,
            kind="stream-pool",
            family="runtime",
            byte_count=0,
        )
        return pool

    def qualified_execution_plan[OutputT](
        self,
        signature: ExecutionSignature,
        eager: Callable[[TensorTree], OutputT],
        *,
        requested: str,
        capability: SignatureCapability | None = None,
        warmup: int = 3,
        stable_inputs: bool = False,
    ) -> tuple[SlotExecutionPlan[OutputT], CapabilityBackendDecision]:
        """Resolve one worker-owned plan through the fail-closed registry."""

        if capability is not None:
            if capability.signature != signature:
                raise ValueError("capability does not match execution signature")
            self.capabilities.register(capability)
        if requested not in {"original", "prepared", "graph", "auto"}:
            raise ValueError(f"unknown optimization backend: {requested!r}")
        decision = self.capabilities.select(
            signature,
            requested=requested,  # type: ignore[arg-type]
        )
        accepted = decision.capability
        plan = self.execution_plan_cache.resolve(
            signature,
            lambda: SlotExecutionPlan(
                signature,
                eager,
                graph_enabled=bool(accepted is not None and accepted.graph_supported),
                telemetry=self.telemetry,
                warmup=warmup,
                stream=self.context.stream,
                stable_inputs=stable_inputs,
            ),
        )
        return plan, decision

    def multi_stream_executor(
        self, levels: tuple[tuple[StreamAssignment, ...], ...]
    ) -> MultiStreamExecutor:
        """Create a CUDA-stream or deterministic CPU serial executor."""

        return MultiStreamExecutor(
            self.context.device,
            levels,
            owner_stream=self.context.stream,
            event_pool=self.completion_events,
            telemetry=self.telemetry,
        )

    def completion_token(self, *, synchronized: bool = False) -> CompletionToken:
        """Publish completion on the runtime stream or current eager producer stream."""

        if synchronized or self.context.device.type != "cuda":
            return CompletionToken.completed(self.context, self.telemetry)
        if self.completion_events is None:
            raise RuntimeError("CUDA runtime has no completion event pool")
        pool = self.completion_events if self.context.stream is not None else None
        return CompletionToken.record(self.context, pool, self.telemetry)

    def memory_snapshot(self) -> DeviceMemorySnapshot:
        if self.context.device.type != "cuda":
            return DeviceMemorySnapshot(
                allocated_bytes=0,
                reserved_bytes=0,
                peak_allocated_bytes=0,
                peak_reserved_bytes=0,
            )
        device = self.context.device
        return DeviceMemorySnapshot(
            allocated_bytes=torch.cuda.memory_allocated(device),
            reserved_bytes=torch.cuda.memory_reserved(device),
            peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
        )

    def reset_peak_memory_stats(self) -> None:
        if self.context.device.type == "cuda":
            # Selecting the context device also initializes CUDA before the
            # allocator reset. Some PyTorch builds reject an explicit device
            # argument while the runtime is still lazily uninitialized.
            with torch.cuda.device(self.context.device):
                torch.cuda.reset_peak_memory_stats()

    def close(self) -> None:
        if self.context.device.type == "cuda":
            self.context.synchronize(self.telemetry)
        self._stream_pools.reset()
        if self.completion_events is not None:
            self.completion_events.close()
        self.execution_plan_cache.reset()
        self.plan_cache.reset()
        self.resources.close()
        self.context.resources = None
        self.context.reset()
