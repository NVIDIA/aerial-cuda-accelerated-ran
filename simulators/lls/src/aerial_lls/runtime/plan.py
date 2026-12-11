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

"""Prepare-once/run-many plan lifecycle."""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable, Generic, TypeVar

import torch

from .batch import BatchAxes
from .host_boundary import activate_host_numerical_policy
from .numerical_policy import RuntimeConfig
from .observer import require_numerical_execution_scope
from .policy import DeviceContext, ExecutionPolicy
from .telemetry import RuntimeTelemetry
from .workspace import TensorArena

InputT = TypeVar("InputT")
OutputT = TypeVar("OutputT")


@dataclass(frozen=True, slots=True)
class GraphPreparationReport:
    """Observable result of an explicit warm-up/capture lifecycle."""

    warmup_iterations: int
    capture_count: int
    capture_reused: bool
    graph_memory_bytes: int
    workspace_bytes: int


@dataclass(frozen=True, slots=True)
class PlanSealReport:
    """Evidence captured immediately before a repeated critical phase."""

    prepared: bool
    workspace_sealed: bool
    graph_supported: bool
    graph_captured: bool
    workspace_bytes: int
    device_allocated_bytes: int


class PreparedPlan(ABC, Generic[InputT, OutputT]):
    """Channel-neutral lifecycle with explicit preparation and reset."""

    def __init__(
        self,
        policy: ExecutionPolicy,
        *,
        batch_axes: BatchAxes | None = None,
        context: DeviceContext | None = None,
        telemetry: RuntimeTelemetry | None = None,
    ) -> None:
        self.policy = policy
        self.batch_axes = batch_axes or BatchAxes()
        self.telemetry = telemetry or RuntimeTelemetry()
        self._owns_context = context is None
        self.context = context or DeviceContext.create(policy)
        self.workspace = TensorArena(self.context, self.telemetry)
        self.arena = self.workspace
        self._channel_graph_cache: dict[tuple[int, object], object] = {}
        self._prepared = False
        self._sealed = False
        self._graph_captured = False
        self._seal_report: PlanSealReport | None = None
        self._result_generation = 0

    @property
    def prepared(self) -> bool:
        return self._prepared

    @property
    def result_generation(self) -> int:
        """Generation that owns the currently exposed workspace-backed views."""

        return self._result_generation

    @property
    def sealed(self) -> bool:
        return self._sealed

    @property
    def seal_report(self) -> PlanSealReport | None:
        return self._seal_report

    @property
    def graph_supported(self) -> bool:
        """Whether this exact prepared plan has accepted graph coverage."""

        return False

    @property
    def graph_blockers(self) -> tuple[str, ...]:
        if self.graph_supported:
            return ()
        return ("no accepted graph executor for this execution signature",)

    def graph_readiness_report(self):
        from .readiness import GraphReadinessReport

        return GraphReadinessReport.from_plan(self)

    def _update_prepared_resource_bytes(self) -> None:
        """Reconcile prepared tensor storage with the existing runtime resource owner."""
        resources = self.context.resources
        resource_key = getattr(self, "_runtime_resource_key", None)
        if resources is not None and isinstance(resource_key, str):
            update = getattr(resources, "update", None)
            if callable(update):
                from .resources import resource_bytes

                owned_values = tuple(
                    (
                        value
                        for name, value in vars(self).items()
                        if name
                        not in {
                            "policy",
                            "telemetry",
                            "context",
                            "_seal_report",
                            "_runtime_resource_key",
                        }
                    )
                )
                update(resource_key, byte_count=resource_bytes(owned_values))

    def _cleanup_failed_preparation(self) -> None:
        """Release failed preparation state and retain the existing cleanup counters."""
        cleanup_failed = False
        try:
            self._reset()
        except BaseException:
            cleanup_failed = True
        try:
            self.workspace.reset(release=True)
        except BaseException:
            cleanup_failed = True
        self._prepared = False
        self._sealed = False
        self._graph_captured = False
        self._seal_report = None
        if cleanup_failed:
            self.telemetry.increment("preparation_cleanup_failure_count")
        self.telemetry.increment("preparation_failure_count")

    def prepare(self) -> PreparedPlan[InputT, OutputT]:
        require_numerical_execution_scope("prepared-plan.prepare")
        from .numerical_policy import (
            active_optimization_backend,
            active_report_backend_decisions,
            active_require_graph,
        )

        requested_backend = active_optimization_backend()
        if (
            requested_backend == "graph" or active_require_graph()
        ) and not self.graph_supported:
            raise RuntimeError(
                "forced graph backend is unavailable for prepared plan "
                f"{type(self).__module__}.{type(self).__qualname__}"
            )
        if active_report_backend_decisions() and not self._prepared:
            selected = (
                "graph"
                if self.graph_supported and requested_backend in ("graph", "auto")
                else "original"
                if requested_backend == "original"
                else "prepared"
            )
            print(
                "Backend decision: "
                f"plan={type(self).__module__}.{type(self).__qualname__} "
                f"requested={requested_backend} selected={selected} "
                f"graph_supported={int(self.graph_supported)} "
                f"reason={'accepted' if self.graph_supported else ';'.join(self.graph_blockers)}"
            )
        if self._prepared:
            self.telemetry.increment("prepare_reuse_count")
            return self
        try:
            with self._policy_activation():
                with self.telemetry.measure("preparation_seconds"):
                    self._prepare()
            # Preparation includes kernel/data preload. Complete it once before
            # the arena is sealed and the repeated critical phase begins.
            self.context.synchronize(self.telemetry)
            self.workspace.seal()
            self._update_prepared_resource_bytes()
        except BaseException:
            # A plan registered with byte_count=0 is inserted into PlanCache
            # before its potentially expensive preparation.  Any failure,
            # including measured-byte admission, must therefore return that
            # cached object to a genuinely unprepared and allocation-free state.
            self._cleanup_failed_preparation()
            raise
        self.telemetry.increment(
            "workspace_prepared_bytes", self.workspace.allocated_bytes
        )
        # Publish prepared state only after the worker resource owner accepts
        # the measured resident bytes.
        self._prepared = True
        self.telemetry.increment("preparation_count")
        return self

    def run(self, inputs: InputT) -> OutputT:
        require_numerical_execution_scope("prepared-plan.run")
        self.prepare()
        if (
            self._sealed
            and self.policy.mode in ("graph", "cuda_graph")
            and not self._graph_captured
        ):
            raise RuntimeError(
                "sealed graph plan has no explicitly captured executable"
            )
        if self.policy.mode == "auto":
            self.telemetry.increment(
                "backend_auto_graph_count"
                if self.graph_supported
                else "backend_auto_eager_count"
            )
        elif self.policy.mode == "eager":
            self.telemetry.increment("backend_eager_count")
        self.telemetry.increment("run_count")
        # A run attempt may overwrite workspace storage even when numerical
        # execution later raises. Expire the prior view lease before entering
        # the candidate hot path rather than only after a successful return.
        self._result_generation += 1
        with self._policy_activation():
            with self.telemetry.measure("run_submission_seconds"):
                with self.telemetry.sample("run_submission_sample_seconds"):
                    result = self._run(inputs)
        return result

    def run_batch(self, inputs: InputT) -> OutputT:
        require_numerical_execution_scope("prepared-plan.run-batch")
        self.prepare()
        self.telemetry.increment("batch_run_count")
        self._result_generation += 1
        with self._policy_activation():
            with self.telemetry.measure("batch_run_submission_seconds"):
                with self.telemetry.sample("batch_run_submission_sample_seconds"):
                    result = self._run_batch(inputs)
        return result

    def warmup(self, inputs: InputT, *, iterations: int = 3) -> None:
        """Preload one prepared signature without committing persistent state."""

        count = int(iterations)
        if count < 0:
            raise ValueError("warm-up iteration count must be non-negative")
        self.prepare()
        if count == 0:
            return
        state = self.snapshot_runtime_state()
        runtime = RuntimeConfig.create(
            device=self.policy.device,
            fidelity=self.policy.fidelity,
            precision=self.policy.precision,
            torch_threads=self.policy.torch_threads,
            noise_backend=self.policy.noise_backend,
            require_available=False,
            backend="prepared",
        )
        try:
            with runtime.activated(), self._policy_activation():
                for _ in range(count):
                    self._run(inputs)
                    self.telemetry.increment("explicit_warmup_iteration_count")
        finally:
            with runtime.activated(), self._policy_activation():
                self._restore_runtime_state(state)
        self.context.synchronize(self.telemetry)

    def capture(self, inputs: InputT) -> GraphPreparationReport:
        """Capture this signature now rather than on its first critical run.

        CUDA graph executables remain process-, device-, stream-, and
        pointer-local.  This method deliberately creates no persistent disk
        artifact; it primes the plan-owned in-memory graph cache.
        """

        if self._sealed:
            raise RuntimeError("graph capture must complete before plan seal")
        self.prepare()
        if not self.graph_supported:
            raise RuntimeError(
                "explicit capture is unavailable: " + ";".join(self.graph_blockers)
            )
        was_captured = self._graph_captured
        before = self.telemetry.snapshot().counters
        state = self.snapshot_runtime_state()
        runtime = RuntimeConfig.create(
            device=self.policy.device,
            fidelity=self.policy.fidelity,
            precision=self.policy.precision,
            torch_threads=self.policy.torch_threads,
            noise_backend=self.policy.noise_backend,
            require_available=False,
            backend="graph",
            require_graph=True,
        )
        try:
            with runtime.activated(), self._policy_activation():
                self._run(inputs)
        finally:
            with runtime.activated(), self._policy_activation():
                self._restore_runtime_state(state)
        self.context.synchronize(self.telemetry)
        after = self.telemetry.snapshot().counters
        total = int(after.get("graph_capture_count", 0))
        created = total - int(before.get("graph_capture_count", 0))
        if created < 1 and not was_captured:
            raise RuntimeError(
                "graph-supported plan completed explicit capture without "
                "creating a graph executable"
            )
        self.telemetry.increment("explicit_capture_count")
        self._graph_captured = True
        return GraphPreparationReport(
            warmup_iterations=0,
            capture_count=created,
            capture_reused=created == 0,
            graph_memory_bytes=int(after.get("graph_memory_bytes", 0)),
            workspace_bytes=self.workspace.allocated_bytes,
        )

    def pre_capture(
        self, inputs: InputT, *, warmup_iterations: int = 3
    ) -> GraphPreparationReport:
        """Prepare, warm up, and explicitly capture one execution signature."""

        self.warmup(inputs, iterations=warmup_iterations)
        report = self.capture(inputs)
        return GraphPreparationReport(
            warmup_iterations=int(warmup_iterations),
            capture_count=report.capture_count,
            capture_reused=report.capture_reused,
            graph_memory_bytes=report.graph_memory_bytes,
            workspace_bytes=report.workspace_bytes,
        )

    def preflight(self, operation: Callable[[], object]) -> None:
        """Run one reversible adapter-level pass before sealing resources.

        A plan's ``_prepare`` method reserves plan-owned storage, but some
        immutable device constants and nested channel graphs are necessarily
        selected by the fully typed execution request.  The session therefore
        supplies the adapter operation that has that request.  This pass
        materializes those resources, restores mutable run-to-run state, and
        records graph readiness without publishing an accepted result.
        """

        require_numerical_execution_scope("prepared-plan.preflight")
        if self._sealed:
            raise RuntimeError("plan preflight must complete before plan seal")
        self.prepare()
        capture_before = int(
            self.telemetry.snapshot().counters.get("graph_capture_count", 0)
        )
        state = self.snapshot_runtime_state()
        generation = self._result_generation
        try:
            operation()
        finally:
            self._restore_runtime_state(state)
            self._result_generation = generation
            self.synchronize()
        capture_after = int(
            self.telemetry.snapshot().counters.get("graph_capture_count", 0)
        )
        if self.policy.mode in ("graph", "cuda_graph"):
            if capture_after <= capture_before and not self._graph_captured:
                raise RuntimeError("graph plan preflight created no graph executable")
            self._graph_captured = True
        self.telemetry.increment("plan_preflight_count")

    def synchronize(self) -> None:
        """Complete owner-stream work at an explicit lifecycle boundary."""

        self.context.synchronize(self.telemetry)

    def verify(self) -> PlanSealReport:
        """Validate preparation evidence without changing numerical state."""

        if not self._prepared:
            raise RuntimeError("plan verification requires preparation")
        device_allocated = (
            int(torch.cuda.memory_allocated(self.context.device))
            if self.context.device.type == "cuda"
            else 0
        )
        return PlanSealReport(
            prepared=True,
            workspace_sealed=bool(self.workspace.sealed),
            graph_supported=bool(self.graph_supported),
            graph_captured=bool(self._graph_captured),
            workspace_bytes=self.workspace.allocated_bytes,
            device_allocated_bytes=device_allocated,
        )

    def seal(self) -> PlanSealReport:
        """Freeze preparation after warm-up/capture and enter run-many mode."""

        self.prepare()
        if self._sealed:
            assert self._seal_report is not None
            return self._seal_report
        self.synchronize()
        report = self.verify()
        if not report.workspace_sealed:
            raise RuntimeError("prepared workspace is not sealed")
        if self.policy.mode in ("graph", "cuda_graph") and not report.graph_captured:
            raise RuntimeError(
                "graph plan must be explicitly captured before it is sealed"
            )
        self._sealed = True
        self._seal_report = report
        self.telemetry.increment("plan_seal_count")
        return report

    @contextmanager
    def _policy_activation(self):
        """Scope compatibility policy to one plan lifecycle operation."""

        from .numerical_policy import active_runtime_config

        active = active_runtime_config()
        backend = (
            active.backend
            if active is not None
            else "graph"
            if self.policy.mode in ("graph", "cuda_graph")
            else "prepared"
            if self.policy.mode == "eager"
            else "auto"
        )
        runtime = RuntimeConfig.create(
            device=self.policy.device,
            fidelity=self.policy.fidelity,
            precision=self.policy.precision,
            torch_threads=self.policy.torch_threads,
            noise_backend=self.policy.noise_backend,
            require_available=False,
            backend=backend,
        )
        caller_stream = (
            torch.cuda.current_stream(self.context.device)
            if self.context.device.type == "cuda"
            else None
        )
        if (
            caller_stream is not None
            and self.context.stream is not None
            and caller_stream != self.context.stream
        ):
            self.context.stream.wait_stream(caller_stream)
            self.telemetry.increment("stream_input_handoff_count")
        try:
            from .channel_graph_cache import bind_channel_graph_cache
            from .resources import bind_runtime_resources

            with (
                self.context.activate(),
                bind_channel_graph_cache(self._channel_graph_cache, self.telemetry),
                bind_runtime_resources(self.context.resources),
            ):
                with (
                    runtime.activated(),
                    activate_host_numerical_policy(self.policy, self.telemetry),
                ):
                    yield runtime
        finally:
            # Establish an asynchronous handoff to the invoking stream.  This
            # avoids a host synchronization while making returned tensors safe
            # for immediate consumption by ordinary PyTorch callers.
            if (
                caller_stream is not None
                and self.context.stream is not None
                and caller_stream != self.context.stream
            ):
                caller_stream.wait_stream(self.context.stream)
                self.telemetry.increment("stream_handoff_count")

    def lease_result(self, *, retain_next_run: bool = False):
        """Describe the lifetime of views returned by the latest run."""

        if not self._prepared or self._result_generation < 1:
            raise RuntimeError("a result can be leased only after a successful run")
        from .lifetime import DoubleBufferedResultLease, ResultLease

        lease_type = DoubleBufferedResultLease if retain_next_run else ResultLease
        return lease_type(self, self._result_generation)

    def snapshot_runtime_state(self) -> object:
        """Clone mutable run-to-run state for candidate execution rollback."""

        return self._snapshot_runtime_state()

    def restore_runtime_state(self, snapshot: object) -> None:
        """Restore a snapshot after a failed candidate execution."""

        require_numerical_execution_scope("prepared-plan.restore-runtime-state")
        self._restore_runtime_state(snapshot)

    def reset(self) -> None:
        require_numerical_execution_scope("prepared-plan.reset")
        self._reset()
        from .channel_graph_cache import reset_channel_graph_cache

        reset_channel_graph_cache(self._channel_graph_cache)
        self.workspace.reset(release=True)
        self._prepared = False
        self._sealed = False
        self._graph_captured = False
        self._seal_report = None
        self._result_generation += 1
        self.telemetry.increment("plan_reset_count")

    def close(self) -> None:
        require_numerical_execution_scope("prepared-plan.close")
        self.reset()
        if self._owns_context:
            self.context.reset()

    @abstractmethod
    def _prepare(self) -> None:
        """Derive immutable state and reserve every repeated-run buffer."""

    @abstractmethod
    def _run(self, inputs: InputT) -> OutputT:
        """Execute one logical input without changing configuration."""

    def _run_batch(self, inputs: InputT) -> OutputT:
        return self._run(inputs)

    def _reset(self) -> None:
        """Release subclass caches/graphs; the base releases its workspace."""

    def _snapshot_runtime_state(self) -> object:
        """Return subclass run-to-run state; immutable plans return ``None``."""

        return None

    def _restore_runtime_state(self, snapshot: object) -> None:
        """Restore state produced by ``_snapshot_runtime_state``."""

        if snapshot is not None:
            raise TypeError(
                f"{type(self).__name__} does not define mutable runtime state"
            )
