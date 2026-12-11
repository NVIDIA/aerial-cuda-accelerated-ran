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

"""Measured, signature-affine admission for long-lived GPU executors."""

from __future__ import annotations

from dataclasses import dataclass
from threading import RLock


@dataclass(frozen=True, slots=True)
class GpuExecutorSpec:
    worker_id: str
    device: str
    # Repeated for every context on the same device. Admission is enforced
    # against their shared physical-device budget, not a rigid per-context
    # partition.
    budget_bytes: int

    def __post_init__(self) -> None:
        if not self.worker_id or not self.device:
            raise ValueError("GPU executor identity must not be empty")
        if self.budget_bytes < 1:
            raise ValueError("GPU executor budget must be positive")


@dataclass(frozen=True, slots=True)
class WorkloadResourceEstimate:
    work_id: str
    signature: str
    resident_bytes: int
    peak_scratch_bytes: int

    def __post_init__(self) -> None:
        if not self.work_id or not self.signature:
            raise ValueError("workload identity and signature must not be empty")
        if self.resident_bytes < 0 or self.peak_scratch_bytes < 0:
            raise ValueError("workload memory estimates must be non-negative")


@dataclass(frozen=True, slots=True)
class WorkerResourceUsage:
    """Allocator and runtime-registry evidence reported by one worker."""

    allocated_bytes: int
    reserved_bytes: int
    peak_allocated_bytes: int
    peak_reserved_bytes: int
    registered_resource_bytes: int = 0

    def __post_init__(self) -> None:
        if (
            min(
                self.allocated_bytes,
                self.reserved_bytes,
                self.peak_allocated_bytes,
                self.peak_reserved_bytes,
                self.registered_resource_bytes,
            )
            < 0
        ):
            raise ValueError("worker resource measurements must be non-negative")

    @property
    def resident_bytes(self) -> int:
        return max(
            self.allocated_bytes,
            self.reserved_bytes,
            self.registered_resource_bytes,
        )

    @property
    def scratch_bytes(self) -> int:
        return max(
            0,
            self.peak_allocated_bytes - self.allocated_bytes,
            self.peak_reserved_bytes - self.reserved_bytes,
        )


@dataclass(frozen=True, slots=True)
class GpuWorkAssignment:
    work: WorkloadResourceEstimate
    worker: GpuExecutorSpec
    affinity_reused: bool
    evicted_signatures: tuple[str, ...]
    admitted_bytes: int


@dataclass(slots=True)
class _WorkerState:
    spec: GpuExecutorSpec
    last_signature: str | None = None
    observed_resident_bytes: int = 0
    inflight_scratch_bytes: int = 0
    inflight_count: int = 0


class MemoryAwareGpuScheduler:
    """Admit work before allocation and retain compatible signatures.

    By default a physical/logical device may own only one long-lived executor.
    More contexts require an explicit ``contexts_per_device`` opt-in, making
    context multiplication a measured policy rather than an accidental result
    of a process-count setting.
    """

    def __init__(
        self,
        workers: tuple[GpuExecutorSpec, ...],
        *,
        contexts_per_device: int = 1,
    ) -> None:
        if not workers:
            raise ValueError("GPU scheduling requires at least one executor")
        if contexts_per_device < 1:
            raise ValueError("contexts_per_device must be positive")
        counts: dict[str, int] = {}
        for worker in workers:
            counts[worker.device] = counts.get(worker.device, 0) + 1
        excessive = tuple(
            device for device, count in counts.items() if count > contexts_per_device
        )
        if excessive:
            raise ValueError(
                "GPU executor count exceeds the explicit contexts-per-device "
                "policy: " + ", ".join(excessive)
            )
        identities = tuple(worker.worker_id for worker in workers)
        if len(identities) != len(set(identities)):
            raise ValueError("GPU executor IDs must be unique")
        self._workers = tuple(_WorkerState(worker) for worker in workers)
        self._device_budgets = {
            device: min(
                worker.budget_bytes for worker in workers if worker.device == device
            )
            for device in counts
        }
        self._assignments: dict[str, _WorkerState] = {}
        self._work_by_id: dict[str, WorkloadResourceEstimate] = {}
        self._scratch_by_work: dict[str, int] = {}
        self._measured_by_signature: dict[str, tuple[int, int]] = {}
        self._lock = RLock()

    def _calibrated(self, work: WorkloadResourceEstimate) -> WorkloadResourceEstimate:
        measured = self._measured_by_signature.get(work.signature)
        if measured is None:
            return work
        resident, scratch = measured
        return WorkloadResourceEstimate(
            work_id=work.work_id,
            signature=work.signature,
            resident_bytes=resident,
            peak_scratch_bytes=scratch,
        )

    def _candidate(
        self, state: _WorkerState, work: WorkloadResourceEstimate
    ) -> tuple[bool, int, tuple[str, ...]] | None:
        calibrated = self._calibrated(work)
        affinity = state.last_signature == work.signature
        # Allocator-reserved memory is the authoritative worker baseline.  A
        # new plan can reuse that pool, so do not add a synthetic collection
        # of cached signatures or claim evictions the worker never performed.
        required = 0
        for sibling in self._workers:
            if sibling.spec.device != state.spec.device:
                continue
            resident = sibling.observed_resident_bytes
            for work_id, assigned in self._assignments.items():
                if assigned is sibling:
                    active = self._calibrated(self._work_by_id[work_id])
                    resident = max(resident, active.resident_bytes)
            scratch = sibling.inflight_scratch_bytes
            if sibling is state:
                resident = max(resident, calibrated.resident_bytes)
                scratch += calibrated.peak_scratch_bytes
            required += resident + scratch
        if required > self._device_budgets[state.spec.device]:
            return None
        return affinity, required, ()

    def admit(
        self,
        work: WorkloadResourceEstimate,
        *,
        eligible_worker_ids: frozenset[str] | None = None,
    ) -> GpuWorkAssignment:
        with self._lock:
            if work.work_id in self._assignments:
                raise ValueError(f"work {work.work_id!r} is already in flight")
            candidates = []
            for index, state in enumerate(self._workers):
                if (
                    eligible_worker_ids is not None
                    and state.spec.worker_id not in eligible_worker_ids
                ):
                    continue
                planned = self._candidate(state, work)
                if planned is None:
                    continue
                affinity, required, evicted = planned
                candidates.append(
                    (
                        0 if affinity else 1,
                        state.inflight_count,
                        required,
                        index,
                        state,
                        affinity,
                        evicted,
                    )
                )
            if not candidates:
                budgets = ",".join(
                    f"{device}={budget}"
                    for device, budget in sorted(self._device_budgets.items())
                )
                raise MemoryError(
                    f"no GPU executor can admit work {work.work_id!r}; "
                    f"resident={work.resident_bytes} "
                    f"peak={work.peak_scratch_bytes} "
                    f"device_budget={budgets}"
                )
            (
                _affinity_rank,
                _inflight,
                required,
                _index,
                selected,
                affinity,
                evicted,
            ) = min(candidates, key=lambda value: value[:4])
            calibrated = self._calibrated(work)
            selected.inflight_scratch_bytes += calibrated.peak_scratch_bytes
            selected.inflight_count += 1
            self._assignments[work.work_id] = selected
            self._work_by_id[work.work_id] = work
            self._scratch_by_work[work.work_id] = calibrated.peak_scratch_bytes
            return GpuWorkAssignment(
                work=work,
                worker=selected.spec,
                affinity_reused=affinity,
                evicted_signatures=evicted,
                admitted_bytes=required,
            )

    def complete(self, work_id: str, usage: WorkerResourceUsage | None = None) -> None:
        with self._lock:
            try:
                state = self._assignments.pop(work_id)
            except KeyError as error:
                raise KeyError(f"work {work_id!r} is not in flight") from error
            work = self._work_by_id.pop(work_id)
            estimate = self._scratch_by_work.pop(work_id)
            state.inflight_scratch_bytes -= estimate
            state.inflight_count -= 1
            state.last_signature = work.signature
            if usage is None:
                state.observed_resident_bytes = max(
                    state.observed_resident_bytes, work.resident_bytes
                )
                return
            state.observed_resident_bytes = usage.resident_bytes
            prior_resident, prior_scratch = self._measured_by_signature.get(
                work.signature, (0, 0)
            )
            self._measured_by_signature[work.signature] = (
                max(prior_resident, usage.resident_bytes),
                max(prior_scratch, usage.scratch_bytes),
            )

    def reserve(
        self,
        work: WorkloadResourceEstimate,
        *,
        eligible_worker_ids: frozenset[str] | None = None,
    ) -> GpuWorkAssignment:
        """Admit and record an exact scratch reservation."""

        return self.admit(work, eligible_worker_ids=eligible_worker_ids)

    @property
    def executor_specs(self) -> tuple[GpuExecutorSpec, ...]:
        return tuple(value.spec for value in self._workers)


__all__ = [
    "GpuExecutorSpec",
    "GpuWorkAssignment",
    "MemoryAwareGpuScheduler",
    "WorkloadResourceEstimate",
    "WorkerResourceUsage",
]
