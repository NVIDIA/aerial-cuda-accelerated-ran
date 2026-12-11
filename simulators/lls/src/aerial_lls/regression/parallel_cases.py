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

"""Deterministic spawned-process runner for independent aerial_lls cases."""

from __future__ import annotations

import gc
import hashlib
import importlib
import io
import math
import multiprocessing
import os
import subprocess
import time
from concurrent.futures import (
    FIRST_COMPLETED,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    wait,
)
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from typing import Any, Iterable, Iterator

from aerial_lls.runtime.gpu_scheduler import (
    GpuExecutorSpec,
    MemoryAwareGpuScheduler,
    WorkerResourceUsage,
    WorkloadResourceEstimate,
)

CaseCall = tuple[str, str, tuple[Any, ...], dict[str, Any]]

_ACTIVE_EXECUTOR: object | None = None
_ACTIVE_WORKERS = 0
_ACTIVE_EPOCH = 0
_WORKER_EPOCH: int | None = None
_WORKER_RUNTIME = None
_CONFIGURED_GPU_IDS: tuple[int, ...] = ()
_CONFIGURED_CONTEXTS_PER_GPU = 1
_WORKER_DEVICE: str | None = None
_WORKER_CONTEXTS_PER_GPU = 1
_GPU_LOAD_SAMPLE_COUNT = 3
_GPU_LOAD_SAMPLE_INTERVAL_SECONDS = 0.2
_GPU_LOAD_MAX_UTILIZATION_PERCENT = 20.0
_GPU_LOAD_MIN_FREE_MEMORY_MIB = 8192
_MIB = 1024 * 1024
_PATH_ARGUMENT_NAMES = frozenset(
    {
        "artifact_root",
        "log",
        "log_file",
        "log_path",
        "output",
        "output_dir",
        "output_file",
        "output_path",
        "output_root",
        "report",
        "report_file",
        "report_path",
        "workdir",
    }
)
_NATIVE_THREAD_ENV = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def selector_context(case_set: Any, selector_context: str | None = None) -> str:
    """Resolve MATLAB's numeric/full/compact selector branch."""

    resolved = selector_context
    if resolved is None:
        resolved = (
            case_set
            if isinstance(case_set, str) and case_set in {"full", "compact"}
            else "numeric"
        )
    if resolved not in {"numeric", "full", "compact"}:
        raise ValueError("selectorContext must be numeric, full, or compact")
    return resolved


def downlink_ue_rx_enabled(
    *,
    generate_tv: bool,
    case_set: Any,
    selector_context_override: str | None = None,
) -> bool:
    """Mirror LLS's standalone-DL UE-RX enablement contract."""

    return bool(
        generate_tv
        or selector_context(case_set, selector_context_override) in {"full", "compact"}
    )


def validate_workers(workers: int) -> None:
    """Reject invalid pool sizes before creating workers or artifacts."""

    if not isinstance(workers, int) or isinstance(workers, bool) or workers < 1:
        raise ValueError("workers must be a positive integer")


def validate_native_threads(native_threads: int) -> None:
    """Reject invalid per-worker native thread counts."""

    if (
        not isinstance(native_threads, int)
        or isinstance(native_threads, bool)
        or native_threads < 1
    ):
        raise ValueError("native_threads must be a positive integer")


def _visible_cuda_device_count() -> int:
    import torch

    if not torch.cuda.is_available():
        return 0
    return int(torch.cuda.device_count())


def _visible_gpu_mapping(
    rows: tuple[tuple[int, str, float, int], ...],
) -> dict[int, int]:
    """Map physical NVIDIA-SMI indexes to process-local CUDA indexes."""

    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        return {physical_id: physical_id for physical_id, *_rest in rows}
    tokens = tuple(token.strip() for token in visible.split(",") if token.strip())
    if not tokens or tokens == ("-1",):
        return {}
    mapping: dict[int, int] = {}
    for logical_id, token in enumerate(tokens):
        if token.isdecimal():
            mapping[int(token)] = logical_id
            continue
        matches = [
            physical_id
            for physical_id, uuid, *_rest in rows
            if uuid == token or uuid.startswith(token) or token.startswith(uuid)
        ]
        if len(matches) != 1:
            raise ValueError(
                "least-loaded GPU selection cannot resolve "
                f"CUDA_VISIBLE_DEVICES entry {token!r}"
            )
        mapping[matches[0]] = logical_id
    return mapping


def _query_gpu_load_sample() -> tuple[tuple[int, float, int], ...]:
    """Return logical GPU ID, utilization percent, and free MiB."""

    command = (
        "nvidia-smi",
        "--query-gpu=index,uuid,utilization.gpu,memory.free",
        "--format=csv,noheader,nounits",
    )
    try:
        completed = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (
        FileNotFoundError,
        subprocess.CalledProcessError,
        subprocess.TimeoutExpired,
    ) as error:
        raise ValueError(
            "least-loaded GPU selection requires a working nvidia-smi command"
        ) from error

    physical_rows: list[tuple[int, str, float, int]] = []
    try:
        for line in completed.stdout.splitlines():
            if not line.strip():
                continue
            index, uuid, utilization, free_memory = (
                field.strip() for field in line.split(",", maxsplit=3)
            )
            physical_rows.append(
                (int(index), uuid, float(utilization), int(float(free_memory)))
            )
    except (TypeError, ValueError) as error:
        raise ValueError(
            "least-loaded GPU selection received invalid nvidia-smi output"
        ) from error

    rows = tuple(physical_rows)
    mapping = _visible_gpu_mapping(rows)
    return tuple(
        (mapping[physical_id], utilization, free_memory)
        for physical_id, _uuid, utilization, free_memory in rows
        if physical_id in mapping
    )


def _least_loaded_gpu_ids(*, workers: int | None) -> tuple[int, ...]:
    """Select idle, memory-capable visible GPUs from pre-launch samples."""

    if workers is not None:
        validate_workers(workers)
    samples: list[dict[int, tuple[float, int]]] = []
    for sample_index in range(_GPU_LOAD_SAMPLE_COUNT):
        sample = {
            logical_id: (utilization, free_memory)
            for logical_id, utilization, free_memory in _query_gpu_load_sample()
        }
        samples.append(sample)
        if sample_index + 1 < _GPU_LOAD_SAMPLE_COUNT:
            time.sleep(_GPU_LOAD_SAMPLE_INTERVAL_SECONDS)
    common_ids = set(samples[0]) if samples else set()
    for sample in samples[1:]:
        common_ids.intersection_update(sample)
    ranked: list[tuple[float, int, int]] = []
    for logical_id in common_ids:
        average_utilization = sum(sample[logical_id][0] for sample in samples) / len(
            samples
        )
        minimum_free_memory = min(sample[logical_id][1] for sample in samples)
        if (
            average_utilization <= _GPU_LOAD_MAX_UTILIZATION_PERCENT
            and minimum_free_memory >= _GPU_LOAD_MIN_FREE_MEMORY_MIB
        ):
            ranked.append((average_utilization, -minimum_free_memory, logical_id))
    ranked.sort()
    if not ranked:
        raise ValueError(
            "least-loaded GPU selection found no eligible visible GPU "
            f"(requires average utilization <= "
            f"{_GPU_LOAD_MAX_UTILIZATION_PERCENT:g}% and at least "
            f"{_GPU_LOAD_MIN_FREE_MEMORY_MIB} MiB free)"
        )
    selected_count = min(len(ranked), workers or len(ranked))
    return tuple(entry[2] for entry in ranked[:selected_count])


def configured_gpu_ids(
    value: str | None = None,
    *,
    workers: int | None = None,
    contexts_per_gpu: int = 1,
) -> tuple[int, ...]:
    """Return CUDA IDs under an explicit contexts-per-GPU admission policy."""

    if value is None:
        return _CONFIGURED_GPU_IDS
    if contexts_per_gpu < 1:
        raise ValueError("contexts_per_gpu must be positive")
    raw = value
    if not raw.strip():
        return ()
    policy = raw.strip().lower()
    if policy == "auto":
        if workers is not None:
            validate_workers(workers)
        device_count = _visible_cuda_device_count()
        selected_count = min(device_count, workers or device_count)
        gpu_ids = tuple(range(selected_count))
        _validate_gpu_context_density(gpu_ids, workers, contexts_per_gpu)
        return gpu_ids
    if policy == "least-loaded":
        required_gpus = (
            None if workers is None else math.ceil(workers / contexts_per_gpu)
        )
        gpu_ids = _least_loaded_gpu_ids(workers=required_gpus)
        _validate_gpu_context_density(gpu_ids, workers, contexts_per_gpu)
        return gpu_ids
    try:
        gpu_ids = tuple(int(token.strip()) for token in raw.split(","))
    except ValueError as error:
        raise ValueError(
            "gpu_ids must be a comma-separated list of integers, auto, or least-loaded"
        ) from error
    if any(gpu_id < 0 for gpu_id in gpu_ids):
        raise ValueError("gpu_ids must contain non-negative integers")
    if len(set(gpu_ids)) != len(gpu_ids):
        raise ValueError("gpu_ids must not contain duplicates")
    _validate_gpu_context_density(gpu_ids, workers, contexts_per_gpu)
    return gpu_ids


def _validate_gpu_context_density(
    gpu_ids: tuple[int, ...],
    workers: int | None,
    contexts_per_gpu: int,
) -> None:
    if workers is None or not gpu_ids:
        return
    if workers > len(gpu_ids) * contexts_per_gpu:
        raise ValueError("requested workers exceed the admitted GPU contexts")


def configure_gpu_ids(
    value: str | None,
    *,
    workers: int | None = None,
    contexts_per_gpu: int = 1,
) -> tuple[int, ...]:
    """Validate and publish the explicit worker GPU-affinity list."""

    global _CONFIGURED_CONTEXTS_PER_GPU, _CONFIGURED_GPU_IDS
    gpu_ids = configured_gpu_ids(
        value, workers=workers, contexts_per_gpu=contexts_per_gpu
    )
    _CONFIGURED_GPU_IDS = gpu_ids
    _CONFIGURED_CONTEXTS_PER_GPU = int(contexts_per_gpu)
    return gpu_ids


def add_gpu_cli_arguments(parser: Any) -> None:
    """Add the common persistent-worker GPU-affinity CLI options."""

    parser.add_argument(
        "--gpu-ids",
        metavar="LIST|auto|least-loaded",
        help=(
            "comma-separated GPU IDs assigned round-robin to workers, auto "
            "to select visible GPUs, or least-loaded to select idle GPUs"
        ),
    )
    parser.add_argument(
        "--contexts-per-gpu",
        type=int,
        default=1,
        help="maximum admitted long-lived worker contexts per GPU",
    )


def configure_gpu_cli_arguments(args: Any) -> tuple[int, ...]:
    """Publish parsed GPU affinity and resolve the command's fallback device."""

    contexts_per_gpu = int(args.contexts_per_gpu)
    if contexts_per_gpu < 1:
        raise ValueError("contexts-per-gpu must be a positive integer")
    device, gpu_ids = resolve_cli_device(
        getattr(args, "device", None),
        getattr(args, "gpu_ids", None),
        workers=int(args.workers),
        contexts_per_gpu=contexts_per_gpu,
    )
    args.device = device
    return gpu_ids


def resolve_cli_device(
    device: str | None,
    gpu_ids: str | None,
    *,
    workers: int,
    contexts_per_gpu: int = 1,
) -> tuple[str, tuple[int, ...]]:
    """Resolve CLI device selection without probing GPUs in CPU mode."""

    from aerial_lls.runtime import resolve_execution_device

    requested = "auto" if device is None else str(device).strip()
    if requested.lower() != "auto":
        selected = resolve_execution_device(requested, require_available=False)
        if selected.type != "cuda":
            return str(selected), configure_gpu_ids(
                "", workers=workers, contexts_per_gpu=contexts_per_gpu
            )
        selected_ids = configure_gpu_ids(
            str(selected.index or 0),
            workers=workers,
            contexts_per_gpu=contexts_per_gpu,
        )
        return str(selected), selected_ids

    gpu_policy = "" if gpu_ids is None else str(gpu_ids).strip()
    if gpu_policy and gpu_policy.lower() not in {"auto", "least-loaded"}:
        selected_ids = configure_gpu_ids(
            gpu_policy,
            workers=workers,
            contexts_per_gpu=contexts_per_gpu,
        )
        return f"cuda:{selected_ids[0]}", selected_ids

    selected = resolve_execution_device("auto")
    if selected.type != "cuda":
        return "cpu", configure_gpu_ids(
            "", workers=workers, contexts_per_gpu=contexts_per_gpu
        )
    selected_ids = configure_gpu_ids(
        gpu_ids or "auto",
        workers=workers,
        contexts_per_gpu=contexts_per_gpu,
    )
    return f"cuda:{selected_ids[0]}", selected_ids


def configured_contexts_per_gpu() -> int:
    """Return the explicitly admitted long-lived context density."""

    return _CONFIGURED_CONTEXTS_PER_GPU


def worker_device(default: str) -> str:
    """Return this spawned worker's assigned CUDA device."""

    return _WORKER_DEVICE or default


@contextmanager
def _bounded_native_threads(native_threads: int | None):
    """Bound BLAS/OpenMP threads before spawned workers import numerics."""

    if native_threads is None:
        yield
        return
    validate_native_threads(native_threads)
    previous = {name: os.environ.get(name) for name in _NATIVE_THREAD_ENV}
    value = str(native_threads)
    for name in _NATIVE_THREAD_ENV:
        os.environ[name] = value
    try:
        yield
    finally:
        for name, old_value in previous.items():
            if old_value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = old_value


def _initialize_case_worker(
    gpu_ids: tuple[int, ...],
    runtime_spec: tuple[object, ...] | None,
    contexts_per_gpu: int = 1,
) -> None:
    """Assign one stable CUDA device to each spawned worker."""

    global _WORKER_CONTEXTS_PER_GPU, _WORKER_DEVICE, _WORKER_RUNTIME
    from aerial_lls.runtime.resources import enable_persistent_worker_resource_reuse

    enable_persistent_worker_resource_reuse()
    _WORKER_CONTEXTS_PER_GPU = max(1, int(contexts_per_gpu))
    if runtime_spec is None and not gpu_ids:
        # A campaign work item carries its own complete ExecutionPolicy.  Do
        # not replace that explicit device with an invented CPU default merely
        # because the parent did not activate a process-wide runtime.
        _WORKER_DEVICE = None
        _WORKER_RUNTIME = None
        return
    device = runtime_spec[0] if runtime_spec is not None else "cpu"
    if gpu_ids:
        identity = multiprocessing.current_process()._identity
        ordinal = int(identity[0]) - 1 if identity else 0
        device = f"cuda:{gpu_ids[ordinal % len(gpu_ids)]}"
    _WORKER_DEVICE = device
    from aerial_lls.runtime.numerical_policy import RuntimeConfig

    _WORKER_RUNTIME = RuntimeConfig.create(
        device=device,
        fidelity="exact" if runtime_spec is None else runtime_spec[1],
        precision="fp64" if runtime_spec is None else runtime_spec[2],
        noise_backend="threefry" if runtime_spec is None else runtime_spec[3],
        torch_threads=(
            int(os.environ.get("OMP_NUM_THREADS", "1"))
            if runtime_spec is None
            else runtime_spec[4]
        ),
        require_available=False,
        backend="auto" if runtime_spec is None else runtime_spec[5],
        graph_scope="stage" if runtime_spec is None else runtime_spec[6],
        graph_warmup=3 if runtime_spec is None else runtime_spec[7],
        plan_cache_mib=1024 if runtime_spec is None else runtime_spec[8],
        require_graph=False if runtime_spec is None else runtime_spec[9],
        report_backend_decisions=(False if runtime_spec is None else runtime_spec[10]),
    )


class _MemoryAwareCasePool:
    """Route each CUDA case to one admitted, persistent GPU executor."""

    def __init__(
        self,
        workers: int,
        gpu_ids: tuple[int, ...],
        runtime_spec: tuple[object, ...] | None,
        contexts_per_gpu: int,
    ) -> None:
        _validate_gpu_context_density(gpu_ids, workers, contexts_per_gpu)
        selected = tuple(gpu_ids[index % len(gpu_ids)] for index in range(workers))
        self._executors = tuple(
            ProcessPoolExecutor(
                max_workers=1,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_initialize_case_worker,
                initargs=((gpu_id,), runtime_spec, contexts_per_gpu),
            )
            for gpu_id in selected
        )
        cache_bytes = int((1024 if runtime_spec is None else runtime_spec[8]) * _MIB)
        try:
            free_by_device = {
                device: free_mib * _MIB
                for device, _utilization, free_mib in _query_gpu_load_sample()
            }
        except ValueError:
            free_by_device = {}
        context_counts = {gpu_id: selected.count(gpu_id) for gpu_id in set(selected)}
        specs = tuple(
            GpuExecutorSpec(
                f"gpu-worker-{index}",
                f"cuda:{gpu_id}",
                int(free_by_device[gpu_id] * 0.8)
                if gpu_id in free_by_device
                else context_counts[gpu_id] * max(cache_bytes * 2, 6 * 1024 * _MIB),
            )
            for index, gpu_id in enumerate(selected)
        )
        self._scheduler = MemoryAwareGpuScheduler(
            specs, contexts_per_device=contexts_per_gpu
        )
        self._executor_by_worker = {
            spec.worker_id: executor
            for spec, executor in zip(specs, self._executors, strict=True)
        }
        self._cache_bytes = cache_bytes

    @staticmethod
    def _signature(call: CaseCall) -> str:
        module, function, args, kwargs = call
        # Campaign producers own affinity explicitly.  Hash that declaration
        # instead of the heterogeneous work-item envelope (which also carries
        # presentation identity, sweep point, and observation policy).  This
        # keeps compatible points on a prepared worker without allowing an
        # output path or report label to affect numerical affinity.
        if (
            module == "aerial_lls.regression.campaign"
            and function == "_execute_campaign_item"
            and args
            and hasattr(args[0], "affinity_key")
        ):
            item = args[0]
            adapter = getattr(getattr(item, "adapter", None), "name", "")
            source = repr(
                (
                    module,
                    function,
                    adapter,
                    str(getattr(item, "affinity_key")),
                )
            )
            return hashlib.sha256(source.encode("utf-8")).hexdigest()
        # Orchestration destinations and top-level selector IDs are not part of
        # a numerical plan. Configuration objects and their structural fields
        # remain in the digest, so affinity follows reusable work rather than
        # an output directory or campaign case label.
        normalized_args = tuple(
            _structural_signature_value(value, selector=True) for value in args
        )
        normalized_kwargs = tuple(
            (key, _structural_signature_value(value))
            for key, value in sorted(kwargs.items())
            if key.lower() not in _PATH_ARGUMENT_NAMES
        )
        source = repr((module, function, normalized_args, normalized_kwargs))
        return hashlib.sha256(source.encode("utf-8")).hexdigest()

    def _estimate(self, call: CaseCall, *, work_id: str) -> WorkloadResourceEstimate:
        module, function, args, _kwargs = call
        family = f"{module}.{function}".lower()
        if (
            module == "aerial_lls.regression.campaign"
            and function == "_execute_campaign_item"
            and args
            and hasattr(args[0], "resource_class")
        ):
            item = args[0]
            family = (
                f"{getattr(item, 'resource_class', '')}.{getattr(item, 'kind', '')}"
            ).lower()
        if any(token in family for token in ("runsim", "ulmix", "bfw")):
            # Composite RUNSIM, mixed-uplink, and BFW slots retain several
            # channel workspaces at once. Four cold contexts can overcommit a
            # 40-GiB GPU before the first completion supplies measured
            # allocator usage. Under the normal 80-percent device budget,
            # this estimate admits at most two such contexts until measured
            # calibration is available.
            resident_mib, scratch_mib = 1024, 10240
        elif any(token in family for token in ("mmimo", "dlmix")):
            resident_mib, scratch_mib = 1024, 4096
        elif any(token in family for token in ("performance", "perfsim")):
            resident_mib, scratch_mib = 512, 3072
        else:
            resident_mib, scratch_mib = 384, 1536
        return WorkloadResourceEstimate(
            work_id=work_id,
            signature=self._signature(call),
            resident_bytes=min(self._cache_bytes, resident_mib * _MIB),
            peak_scratch_bytes=scratch_mib * _MIB,
        )

    def _collect_completed_map_assignments(
        self,
        completed: Iterable[Any],
        active: dict[Any, tuple[int, str, str]],
        ready: dict[int, tuple[bool, object]],
        available: set[str],
    ) -> None:
        """Record completed ordered-map results and release their worker reservations."""
        for future in completed:
            (index, work_id, worker_id) = active.pop(future)
            usage: WorkerResourceUsage | None = None
            try:
                (result, usage) = future.result()
                ready[index] = (True, result)
            except BaseException as error:
                ready[index] = (False, error)
            finally:
                self._scheduler.complete(work_id, usage)
                available.add(worker_id)

    def _drain_failed_map_assignments(
        self,
        pending: list[tuple[int, tuple[CaseCall, int]]],
        active: dict[Any, tuple[int, str, str]],
        available: set[str],
    ) -> None:
        """Discard queued work and drain active assignments after a map failure."""
        pending.clear()
        for future, (_index, active_work_id, active_worker_id) in tuple(active.items()):
            active_usage: WorkerResourceUsage | None = None
            try:
                (_result, active_usage) = future.result()
            except BaseException:
                pass
            finally:
                self._scheduler.complete(active_work_id, active_usage)
                available.add(active_worker_id)
        active.clear()

    def map(self, function, payloads, *, chunksize: int = 1):
        del chunksize
        queued = list(payloads)
        pending = list(enumerate(queued))
        available = set(self._executor_by_worker)
        active = {}

        def submit_available() -> None:
            while pending and available:
                index, payload = pending.pop(0)
                call, epoch = payload
                work_id = f"epoch-{epoch}-call-{index}"
                work = self._estimate(call, work_id=work_id)
                try:
                    assignment = self._scheduler.reserve(
                        work, eligible_worker_ids=frozenset(available)
                    )
                except MemoryError:
                    pending.insert(0, (index, payload))
                    # An idle context can retain too much allocator memory for
                    # this case while an in-flight context remains admissible.
                    # Wait for that context instead of failing the campaign
                    # merely because it is not available at this instant.
                    if active:
                        return
                    raise
                worker_id = assignment.worker.worker_id
                available.remove(worker_id)
                future = self._executor_by_worker[worker_id].submit(
                    _run_with_resource_usage, function, payload
                )
                active[future] = (index, work_id, worker_id)

        ready: dict[int, tuple[bool, object]] = {}
        next_index = 0
        submit_available()
        while active:
            completed, _not_done = wait(tuple(active), return_when=FIRST_COMPLETED)
            self._collect_completed_map_assignments(
                completed=completed, active=active, ready=ready, available=available
            )
            # Refill freed executors before yielding to CPU-side consumers so
            # report/artifact work cannot leave an admitted GPU idle.
            submit_available()
            while next_index in ready:
                succeeded, value = ready.pop(next_index)
                next_index += 1
                if not succeeded:
                    assert isinstance(value, BaseException)
                    # A persistent pool may be reused by a later stage. Drain
                    # assignments already refilled above before propagating,
                    # so a failed case cannot leave ghost in-flight work in
                    # the scheduler or duplicate use of a worker context.
                    self._drain_failed_map_assignments(pending, active, available)
                    raise value
                yield value

    def map_unordered(self, function, payloads):
        """Yield indexed results at completion while preserving admission."""

        queued = list(payloads)
        pending = list(enumerate(queued))
        available = set(self._executor_by_worker)
        active = {}

        def submit_available() -> None:
            while pending and available:
                index, payload = pending.pop(0)
                call, epoch = payload
                work_id = f"epoch-{epoch}-call-{index}"
                work = self._estimate(call, work_id=work_id)
                try:
                    assignment = self._scheduler.reserve(
                        work, eligible_worker_ids=frozenset(available)
                    )
                except MemoryError:
                    pending.insert(0, (index, payload))
                    # Admission is evaluated only across idle contexts.  A
                    # compatible busy context may become available next, so a
                    # transient miss must not abort unordered execution.
                    if active:
                        return
                    raise
                worker_id = assignment.worker.worker_id
                available.remove(worker_id)
                future = self._executor_by_worker[worker_id].submit(
                    _run_with_resource_usage, function, payload
                )
                active[future] = (index, work_id, worker_id)

        submit_available()
        while active:
            completed, _not_done = wait(tuple(active), return_when=FIRST_COMPLETED)
            for future in completed:
                index, work_id, worker_id = active.pop(future)
                usage: WorkerResourceUsage | None = None
                try:
                    result, usage = future.result()
                except BaseException:
                    self._drain_failed_map_assignments(pending, active, available)
                    raise
                finally:
                    self._scheduler.complete(work_id, usage)
                    available.add(worker_id)
                # Refill before yielding so Block-3 work cannot starve a GPU.
                submit_available()
                yield index, result

    def shutdown(self, wait: bool = True) -> None:
        if not wait or len(self._executors) < 2:
            for executor in self._executors:
                executor.shutdown(wait=wait)
            return
        # Each executor owns a distinct process/GPU context. Their teardown is
        # independent, so wait for those exits concurrently instead of adding
        # every CUDA-context shutdown latency to the campaign tail.
        with ThreadPoolExecutor(max_workers=len(self._executors)) as pool:
            futures = tuple(
                pool.submit(executor.shutdown, wait=True)
                for executor in self._executors
            )
            for future in futures:
                future.result()


@contextmanager
def persistent_case_pool(workers: int, *, native_threads: int | None = 1):
    """Reuse spawned workers across compatible regression stages."""

    global _ACTIVE_EXECUTOR, _ACTIVE_WORKERS
    validate_workers(workers)
    if native_threads is not None:
        validate_native_threads(native_threads)
    if workers == 1:
        yield
        return
    if _ACTIVE_EXECUTOR is not None:
        if workers != _ACTIVE_WORKERS:
            raise RuntimeError(
                f"active pool has {_ACTIVE_WORKERS} workers, requested {workers}"
            )
        yield
        return
    with _bounded_native_threads(native_threads):
        from aerial_lls.runtime.numerical_policy import active_runtime_config

        active = active_runtime_config()
        runtime_spec = (
            None
            if active is None
            else (
                str(active.device),
                active.fidelity,
                active.precision,
                active.noise_backend,
                active.torch_threads,
                active.backend,
                active.graph_scope,
                active.graph_warmup,
                active.plan_cache_mib,
                active.require_graph,
                active.report_backend_decisions,
            )
        )
        gpu_ids = configured_gpu_ids()
        contexts_per_gpu = configured_contexts_per_gpu()
        executor = (
            _MemoryAwareCasePool(
                workers=workers,
                gpu_ids=gpu_ids,
                runtime_spec=runtime_spec,
                contexts_per_gpu=contexts_per_gpu,
            )
            if gpu_ids
            else ProcessPoolExecutor(
                max_workers=workers,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_initialize_case_worker,
                initargs=(gpu_ids, runtime_spec),
            )
        )
        _ACTIVE_EXECUTOR = executor
        _ACTIVE_WORKERS = workers
        try:
            yield
        finally:
            _ACTIVE_EXECUTOR = None
            _ACTIVE_WORKERS = 0
            executor.shutdown(wait=True)


def recycle_active_case_pool() -> bool:
    """Destroy reused workers at a safe campaign boundary.

    CUDA graph private pools are process-lifetime resources in PyTorch.  Graph
    executable reset and ``empty_cache`` release ordinary allocations but do
    not guarantee that those private pools become reusable by a later,
    substantially larger graph signature.  Recycling is therefore reserved
    for an explicit non-critical boundary before such a family.
    """

    global _ACTIVE_EXECUTOR, _ACTIVE_WORKERS
    executor = _ACTIVE_EXECUTOR
    if executor is None:
        return False
    _ACTIVE_EXECUTOR = None
    _ACTIVE_WORKERS = 0
    executor.shutdown(wait=True)
    return True


def _run_case_call(call: CaseCall) -> tuple[Any, str]:
    module_name, function_name, args, kwargs = call
    function = getattr(importlib.import_module(module_name), function_name)
    stdout = io.StringIO()
    stderr = io.StringIO()
    with redirect_stdout(stdout), redirect_stderr(stderr):
        if _WORKER_RUNTIME is None:
            result = function(*args, **kwargs)
        else:
            with _WORKER_RUNTIME.activated():
                result = function(*args, **kwargs)
    _release_inactive_cuda_memory()
    return result, stdout.getvalue() + stderr.getvalue()


def _release_inactive_cuda_memory() -> None:
    """Bound allocator retention between independent CUDA cases.

    Every dispatched case has completed its session/plan teardown before this
    boundary. Unreachable translated result cycles and inactive graph pools can
    nevertheless remain in Python or PyTorch's caching allocator. Reclaim them
    only at a high-water mark so long Level-1 campaigns stay bounded without
    adding allocator churn to each case or to the numerical path.
    """

    if _WORKER_RUNTIME is None:
        return
    import torch

    device = torch.device(_WORKER_DEVICE or _WORKER_RUNTIME.device)
    if device.type != "cuda":
        return
    total = torch.cuda.get_device_properties(device).total_memory
    reserved = torch.cuda.memory_reserved(device)
    # Allocator retention is a device-level budget shared by every persistent
    # context. A one-context threshold allows two individually sub-threshold
    # caches to strand enough memory that admission cannot schedule the next
    # heavy case. Scale the reclaim boundary with context density so an idle
    # worker reports a genuinely reusable baseline to the parent scheduler.
    high_water = max(
        4 * _WORKER_RUNTIME.plan_cache_mib * 1024 * 1024,
        total // (_WORKER_CONTEXTS_PER_GPU + 2),
    )
    if reserved < high_water:
        return
    gc.collect()
    torch.cuda.empty_cache()


def _run_epoch_case_call(
    payload: tuple[CaseCall, int],
) -> tuple[Any, str]:
    """Begin every reused-pool dispatch with fresh-process RNG state."""

    global _WORKER_EPOCH
    call, epoch = payload
    if _WORKER_EPOCH != epoch:
        from aerial_lls.interop.matlab.payload import reset_matlab_global_rng

        reset_matlab_global_rng(0, generator="twister")
        _WORKER_EPOCH = epoch
    return _run_case_call(call)


def _run_with_resource_usage(function, payload):
    """Report actual allocator high-water data with a worker result."""

    import torch

    device = torch.device(_WORKER_DEVICE or "cpu")
    if device.type != "cuda" or not torch.cuda.is_available():
        return function(payload), WorkerResourceUsage(
            allocated_bytes=0,
            reserved_bytes=0,
            peak_allocated_bytes=0,
            peak_reserved_bytes=0,
        )
    # Allocator counters are updated at allocation/free time and do not need a
    # device-wide synchronization. The case's normal result/completion
    # boundary owns numerical completion; memory accounting must not add two
    # global barriers to every dispatched case.
    with torch.cuda.device(device):
        torch.cuda.reset_peak_memory_stats()
        result = function(payload)
        return result, WorkerResourceUsage(
            allocated_bytes=int(torch.cuda.memory_allocated()),
            reserved_bytes=int(torch.cuda.memory_reserved()),
            peak_allocated_bytes=int(torch.cuda.max_memory_allocated()),
            peak_reserved_bytes=int(torch.cuda.max_memory_reserved()),
        )


def _structural_signature_value(value: object, *, selector: bool = False) -> object:
    """Remove campaign identity while preserving configuration structure."""

    if selector and isinstance(value, (int, float, str)):
        return ("selector", type(value).__name__)
    if isinstance(value, dict):
        return tuple(
            (str(key), _structural_signature_value(child))
            for key, child in sorted(value.items(), key=lambda item: str(item[0]))
            if str(key).lower() not in _PATH_ARGUMENT_NAMES
        )
    if isinstance(value, (tuple, list)):
        return tuple(_structural_signature_value(child) for child in value)
    fields = getattr(value, "__dataclass_fields__", None)
    if isinstance(fields, dict):
        return (
            type(value).__qualname__,
            tuple(
                (name, _structural_signature_value(getattr(value, name)))
                for name in fields
                if name.lower() not in _PATH_ARGUMENT_NAMES
            ),
        )
    return value


def run_case_calls(
    calls: Iterable[CaseCall],
    workers: int,
    *,
    native_threads: int = 1,
    chunksize: int = 1,
) -> list[tuple[Any, str]]:
    """Run module-level calls in input order using fresh spawned workers."""

    return list(
        iter_case_calls(
            calls,
            workers,
            native_threads=native_threads,
            chunksize=chunksize,
        )
    )


def iter_case_calls(
    calls: Iterable[CaseCall],
    workers: int,
    *,
    native_threads: int = 1,
    chunksize: int = 1,
) -> Iterator[tuple[Any, str]]:
    """Stream ordered case results while later GPU work remains in flight."""

    global _ACTIVE_EPOCH
    validate_workers(workers)
    validate_native_threads(native_threads)
    if not isinstance(chunksize, int) or isinstance(chunksize, bool) or chunksize < 1:
        raise ValueError("chunksize must be a positive integer")
    payloads = list(calls)
    if not payloads:
        return
    if workers == 1:
        for payload in payloads:
            yield _run_case_call(payload)
        return
    _ACTIVE_EPOCH += 1
    epoch_payloads = [(payload, _ACTIVE_EPOCH) for payload in payloads]
    if _ACTIVE_EXECUTOR is not None:
        if workers != _ACTIVE_WORKERS:
            raise RuntimeError(
                f"active pool has {_ACTIVE_WORKERS} workers, requested {workers}"
            )
        yield from _ACTIVE_EXECUTOR.map(
            _run_epoch_case_call, epoch_payloads, chunksize=chunksize
        )
        return
    with persistent_case_pool(workers, native_threads=native_threads):
        assert _ACTIVE_EXECUTOR is not None
        yield from _ACTIVE_EXECUTOR.map(
            _run_epoch_case_call, epoch_payloads, chunksize=chunksize
        )


def iter_indexed_case_calls(
    calls: Iterable[CaseCall],
    workers: int,
    *,
    native_threads: int = 1,
) -> Iterator[tuple[int, tuple[Any, str]]]:
    """Stream case results in completion order with their input indexes."""

    global _ACTIVE_EPOCH
    validate_workers(workers)
    validate_native_threads(native_threads)
    payloads = list(calls)
    if not payloads:
        return
    if workers == 1:
        for index, payload in enumerate(payloads):
            yield index, _run_case_call(payload)
        return
    _ACTIVE_EPOCH += 1
    epoch_payloads = [(payload, _ACTIVE_EPOCH) for payload in payloads]

    def stream(executor) -> Iterator[tuple[int, tuple[Any, str]]]:
        unordered = getattr(executor, "map_unordered", None)
        if callable(unordered):
            yield from unordered(_run_epoch_case_call, epoch_payloads)
            return
        active = {
            executor.submit(_run_epoch_case_call, payload): index
            for index, payload in enumerate(epoch_payloads)
        }
        while active:
            completed, _not_done = wait(tuple(active), return_when=FIRST_COMPLETED)
            for future in completed:
                index = active.pop(future)
                yield index, future.result()

    if _ACTIVE_EXECUTOR is not None:
        if workers != _ACTIVE_WORKERS:
            raise RuntimeError(
                f"active pool has {_ACTIVE_WORKERS} workers, requested {workers}"
            )
        yield from stream(_ACTIVE_EXECUTOR)
        return
    with persistent_case_pool(workers, native_threads=native_threads):
        assert _ACTIVE_EXECUTOR is not None
        yield from stream(_ACTIVE_EXECUTOR)


def replay_output(output: str) -> None:
    """Replay captured worker output without changing line boundaries."""

    if output:
        print(output, end="" if output.endswith("\n") else "\n")


def adaptive_chunksize(
    n_calls: int,
    workers: int,
    *,
    target_chunks_per_worker: int = 4,
) -> int:
    """Choose a bounded chunk size for large configuration-only waves."""

    validate_workers(workers)
    if n_calls <= 0:
        return 1
    return max(1, math.ceil(n_calls / (workers * target_chunks_per_worker)))


__all__ = [
    "CaseCall",
    "adaptive_chunksize",
    "configure_gpu_ids",
    "add_gpu_cli_arguments",
    "configure_gpu_cli_arguments",
    "configured_gpu_ids",
    "downlink_ue_rx_enabled",
    "iter_indexed_case_calls",
    "iter_case_calls",
    "persistent_case_pool",
    "recycle_active_case_pool",
    "replay_output",
    "resolve_cli_device",
    "run_case_calls",
    "selector_context",
    "validate_native_threads",
    "validate_workers",
    "worker_device",
]
