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

"""Conservative memory pre-flight estimates for simulation runs.

The channel term uses ``size_fft`` for subcarrier mode and ``n_freq`` for coarser
granularities. Backend multipliers are calibrated against measured peak memory.
CUDA checks free VRAM and host RAM for history, statistics and native LSP scratch;
CPU checks available host RAM when it can be determined.
"""

from __future__ import annotations

import ctypes
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn

import torch

from .runtime import RuntimeContext

if TYPE_CHECKING:
    from .sim_params import SimParams

# Calibrated against device VRAM, including backend allocations outside PyTorch.
# Re-run tests/test_memory_calibration.py after changing drop/slot allocations.
_CHANNEL_MULTIPLIER = {
    # gpu3gpp may hold three chunk-sized channel buffers concurrently.
    "gpu3gpp": 3.0,
    # Native FFT generation holds multiple chunk-sized intermediates.
    "native": 5.5,
}
_DEFAULT_MULTIPLIER = 5.5
# Scheduler, HARQ, and CSI state per UE.
_PER_UE_STATE_BYTES = 4_000_000
# CUDA context, framework, and PHY tables.
_BASELINE_BYTES = 750_000_000
# cuBLAS workspaces and backend state per cell.
_PER_CELL_BASELINE_BYTES = 40_000_000
# Batched UL feedback solver scratch measured at 141.5 MB on A100.
_UL_FEEDBACK_TRANSIENT_BYTES = 160 << 20
# Wide complex64 SVDs use 384 MiB of cuSOLVER scratch before tensor temporaries.
_CUDA_SVD_WORKSPACE_BYTES = 400 << 20
# Default cuBLAS workspace on Hopper/Blackwell; older torch lacks a query API.
_CUDA_BLAS_WORKSPACE_BYTES = 32 << 20
# Headroom for allocator fragmentation and contiguous allocations.
MEMORY_SAFETY_FACTOR = 1.15
# UMa retains at most 20 clusters of 20 rays in each link state.
_NATIVE_CLUSTER_RAYS = 20 * 20
# Float64 distance, correlation, identity, roots, and factorization temporaries.
_NATIVE_LSP_WORKSPACE_BYTES_PER_PAIR = 8 * torch.float64.itemsize


def _divisors_desc(n: int) -> list[int]:
    """Return every divisor of ``n``, largest first."""
    divisors = [d for d in range(1, int(n**0.5) + 1) if n % d == 0]
    divisors += [n // d for d in divisors if n // d != d]
    return sorted(set(divisors), reverse=True)


def choose_chunk(num_ues: int, per_ue_bytes: int, budget_bytes: int) -> int:
    """Return the largest UE-count divisor that fits the memory budget."""
    if num_ues < 1:
        raise ValueError(f"num_ues must be >= 1, got {num_ues}")
    if per_ue_bytes < 1:
        raise ValueError(f"per_ue_bytes must be >= 1, got {per_ue_bytes}")

    affordable = budget_bytes // per_ue_bytes
    if affordable < 1:
        return 1
    for divisor in _divisors_desc(num_ues):
        if divisor <= affordable:
            return divisor
    return 1


@dataclass(frozen=True)
class MemoryEstimate:
    """Estimated memory breakdown for a simulation configuration.

    ``ul_attachment_bytes`` covers the additional real-valued ``(cell, UE)``
    interference-power table when UL measurements are needed, on every backend.
    ``scheduler_history_bytes`` counts the initially allocated CPU decision
    tensors. ``scheduler_history_max_bytes`` reports their maximum retained
    size for information only; dynamic growth is checked when requested.
    ``slot_statistics_bytes`` counts the CPU accumulators retained for all
    slots in the configured payload directions, using the simulation precision.
    ``host_bytes`` includes history, statistics and native LSP scratch with headroom on
    CUDA, or the complete estimate on CPU. ``total_bytes`` is the device's budget:
    GPU memory on CUDA, combined host requirements on CPU.
    ``cuda_workspace_bytes`` reserves transient SVD scratch and cuBLAS workspaces
    for CUDA feedback and receiver workers, separately from channel storage.
    ``native_lsp_workspace_bytes`` reserves host spatial-correlation scratch
    before the native drop is generated, even when channel tensors use CUDA.
    """

    per_ue_channel_bytes: int
    all_ue_channel_bytes: int
    channel_copies: float
    baseline_bytes: int
    total_bytes: int
    ul_attachment_bytes: int = 0
    scheduler_history_bytes: int = 0
    host_bytes: int = 0
    scheduler_history_max_bytes: int = 0
    slot_statistics_bytes: int = 0
    cuda_workspace_bytes: int = 0
    native_lsp_workspace_bytes: int = 0

    @property
    def total_gb(self) -> float:
        """Total estimated memory in gigabytes."""
        return self.total_bytes / 1e9


def complex_itemsize(runtime: RuntimeContext | None = None) -> int:
    """Return storage bytes per complex scalar.

    Args:
        runtime: Precision selector; defaults to CPU float32.

    Returns:
        Eight bytes for complex64, or sixteen for complex128.
    """
    runtime = runtime or RuntimeContext(device="cpu")
    return runtime.complex_dtype.itemsize


class _MemoryStatusEx(ctypes.Structure):
    """Windows ``MEMORYSTATUSEX`` — the out-parameter of ``GlobalMemoryStatusEx``."""

    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def _available_host_bytes_linux() -> int | None:
    """Available host RAM via ``MemAvailable`` in ``/proc/meminfo``, or ``None``."""
    try:
        with Path("/proc/meminfo").open() as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024  # kB -> bytes
    except OSError:
        return None
    return None


def _available_host_bytes_windows() -> int | None:  # pragma: no cover - Windows only
    """Available physical RAM via ``GlobalMemoryStatusEx``, or ``None`` on failure."""
    if sys.platform != "win32":
        return None
    try:
        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return None
        return int(status.ullAvailPhys)
    except (OSError, AttributeError):
        return None


def _available_host_bytes() -> int | None:
    """Return available host RAM, or ``None`` when it cannot be determined."""
    if sys.platform == "win32":
        return _available_host_bytes_windows()
    return _available_host_bytes_linux()


def check_host_allocation(additional_bytes: int, *, context: str) -> None:
    """Check additional tensor storage against currently available host RAM.

    Existing tensors already occupy RAM and are excluded from the available
    budget. The request must include all replacements that will coexist with
    them. If host RAM cannot be determined, allocation proceeds unchecked.

    Args:
        additional_bytes: Total bytes of the tensors about to be allocated.
        context: Operation and identifying details for an allocation failure.

    Raises:
        MemoryError: Available RAM cannot hold the request with headroom.
    """
    available = _available_host_bytes()
    required = math.ceil(MEMORY_SAFETY_FACTOR * additional_bytes)
    if available is not None and required > available:
        raise MemoryError(
            f"Cannot allocate {context}: requires {additional_bytes:,} additional bytes "
            f"of host RAM ({required:,} with headroom), but only {available:,} bytes "
            "are available. Existing tensors are already accounted for in available RAM."
        )


def _channel_freq_bins(p: SimParams) -> int:
    """Return the materialized channel axis length.

    Subcarrier backends emit the full FFT grid; coarser modes emit ``n_freq`` bins.
    """
    granularity = getattr(p, "freq_granularity", "subcarrier")
    return int(p.size_fft) if granularity == "subcarrier" else int(p.n_freq)


def per_ue_channel_bytes(p: SimParams) -> int:
    """Bytes for one UE's channel row across every cell and frequency bin."""
    cb = complex_itemsize(p.runtime)
    n_bins = _channel_freq_bins(p)
    return int(p.num_cells) * n_bins * int(p.num_rx) * int(p.num_tx) * cb


def per_ue_chunk_bytes(p: SimParams) -> int:
    """Return estimated channel working bytes per UE for the selected backend.

    Args:
        p: Derived simulation parameters, including backend, dimensions and precision.

    Returns:
        Estimated bytes of channel output and temporary buffers for one UE.
    """
    backend = getattr(p, "channel_backend", "gpu3gpp")
    multiplier = _CHANNEL_MULTIPLIER.get(backend, _DEFAULT_MULTIPLIER)
    return int(multiplier * per_ue_channel_bytes(p))


def _native_state_bytes(p: SimParams) -> int:
    """Reserve original native links, padded state and stack-construction scratch."""
    if getattr(p, "channel_backend", None) == "native":
        return (
            3
            * p.num_ues
            * p.num_cells
            * _NATIVE_CLUSTER_RAYS
            * p.num_rx
            * p.num_tx
            * complex_itemsize(p.runtime)
        )
    return 0


def _native_lsp_workspace_bytes(p: SimParams, *, channel_state_allocated: bool) -> int:
    """Bound the largest native site/category/floor group's dense host scratch.

    Every UE can share one category and floor at a site; groups and sites are
    processed sequentially, so their squared sizes are not summed. Geometry
    and category labels do not exist yet at run preflight. The distance matrix
    and Cholesky workspace use float64 at either simulation precision.
    """
    if getattr(p, "channel_backend", None) != "native" or channel_state_allocated or p.num_ues < 2:
        return 0
    return _NATIVE_LSP_WORKSPACE_BYTES_PER_PAIR * int(p.num_ues) ** 2


def _non_channel_bytes(p: SimParams, *, channel_state_allocated: bool = False) -> tuple[int, int]:
    """Return heuristic state and baseline costs still to be allocated."""
    ul_feedback = _UL_FEEDBACK_TRANSIENT_BYTES if p.needs_ul_measurements else 0
    state = int(p.num_ues) * _PER_UE_STATE_BYTES
    if not channel_state_allocated:
        state += _native_state_bytes(p)
    return (
        state,
        _BASELINE_BYTES + int(p.num_cells) * _PER_CELL_BASELINE_BYTES + ul_feedback,
    )


def _ul_attachment_bytes(p: SimParams) -> int:
    """Reserve the extra per-link power table shared by all UL attachment paths."""
    if p.needs_ul_measurements:
        real_bytes = p.runtime.real_dtype.itemsize
        return int(p.num_cells) * int(p.num_ues) * real_bytes
    return 0


def _cuda_workspace_bytes(p: SimParams) -> int:
    """Reserve CUDA solver scratch and main/receiver-thread BLAS workspaces."""
    if p.runtime.device.type != "cuda":
        return 0
    workspace_query = getattr(torch.backends.cuda, "cublas_workspace_size", None)
    blas = _CUDA_BLAS_WORKSPACE_BYTES
    if workspace_query is not None and torch.cuda.is_available():
        with torch.cuda.device(p.runtime.device):
            blas = int(workspace_query())

    workers = 0
    if p.direction in {"dl", "both"} and p.freq_granularity in {"prb", "prbg"}:
        configured = p.receiver_num_threads or 3
        configured = min(configured, p.num_ues)
        if configured > 1:
            workers = configured
    dl_svd = p.direction in {"dl", "both"} and any(
        process.source in {"perfect", "srs"} and "D" in process.slot_types
        for process in p.feedback_processes
    )
    solver = 0
    if max(p.num_tx, p.num_rx) > 32 and (dl_svd or p.needs_ul_measurements):
        solver = _CUDA_SVD_WORKSPACE_BYTES * complex_itemsize(p.runtime) // 8
    return solver + (1 + workers) * blas


def _scheduler_history_bytes(p: SimParams, *, maximum: bool = False) -> int:
    """Count CPU decision-history tensor storage using its fixed field dtypes.

    Simulator precision does not change history dtypes. The maximum retained
    size excludes the temporary replacement tensors used during growth.

    Args:
        p: Derived simulation parameters, including UE and wall-clock slot counts.
        maximum: Use the slot-local allocation bound instead of the single
            initial position for dynamic history for the baseline scheduler.

    Returns:
        Tensor payload bytes before memory headroom, or zero without DL payload.
    """
    if p.direction not in {"dl", "both"}:
        return 0
    dynamic = p.scheduler.algorithm == "baseline"
    history_allocation_capacity = 1 if dynamic else p.num_prbgs
    if dynamic and maximum:
        history_allocation_capacity = (
            p.scheduler.max_total_ues if p.harq.mode == "off" else p.max_rbs_scheduled
        )
    ue_field_bytes = (
        2 * torch.bool.itemsize
        + torch.int32.itemsize
        + 2 * torch.float32.itemsize
        + torch.int8.itemsize
    )
    transport_block_field_bytes = 2 * torch.int16.itemsize + torch.float32.itemsize
    allocation_field_bytes = (
        2 * torch.int32.itemsize + torch.bool.itemsize + p.max_tb_rank * transport_block_field_bytes
    )
    if dynamic:
        allocation_field_bytes += 2 * torch.int32.itemsize
    return (
        p.num_ues
        * p.num_slots
        * (ue_field_bytes + history_allocation_capacity * allocation_field_bytes)
    )


def _slot_statistics_bytes(p: SimParams) -> int:
    """Count slot accumulators allocated on CPU by the directional runners.

    Each payload direction records cell throughput, layers, and scheduled UEs.
    Downlink also records PF weights, scheduled PRBGs, and optional NFB resource
    use. These tensors use ``p.runtime.real_dtype`` and retain every wall-clock slot.
    Finite-traffic histories retain two CPU int64 ``(UE, slot)`` payload arrays
    and one int64 ``(UE,)`` serving-cell map, transferred without finalization copies.
    """
    per_direction = p.num_cells * (1 + 2 * p.num_prbgs)
    scalars_per_slot = 0
    history_bytes = 0
    if p.direction in {"dl", "both"}:
        scalars_per_slot += per_direction + 2 * p.num_ues
        if p.traffic_model:
            scalars_per_slot += p.num_cells
            history_bytes = (2 * p.num_ues * p.num_slots + p.num_ues) * torch.int64.itemsize
    if p.direction in {"ul", "both"}:
        scalars_per_slot += per_direction
    return p.num_slots * scalars_per_slot * p.runtime.real_dtype.itemsize + history_bytes


def chunk_budget_bytes(
    p: SimParams,
    free_bytes: int,
    *,
    free_is_host_ram: bool,
    channel_state_allocated: bool = False,
) -> int:
    """Reserve fixed costs and headroom in the supplied memory resource.

    Scheduler history and slot statistics occupy host RAM even when gpu3gpp
    runs on a GPU. The caller identifies the resource independently of the
    PyTorch device.

    Args:
        p: Derived simulation parameters.
        free_bytes: Available bytes in the resource being budgeted.
        free_is_host_ram: Whether ``free_bytes`` describes host RAM rather
            than GPU VRAM; only host budgets reserve history, statistics and LSP scratch.
        channel_state_allocated: Whether native link state is already resident
            and therefore already excluded from ``free_bytes``.

    Returns:
        Bytes available for channel chunks after fixed costs and headroom.
    """
    state, baseline = _non_channel_bytes(p, channel_state_allocated=channel_state_allocated)
    fixed = state + baseline + _ul_attachment_bytes(p)
    if free_is_host_ram:
        fixed += (
            _scheduler_history_bytes(p)
            + _slot_statistics_bytes(p)
            + _native_lsp_workspace_bytes(p, channel_state_allocated=channel_state_allocated)
        )
    else:
        fixed += _cuda_workspace_bytes(p)
    return int(max(free_bytes - MEMORY_SAFETY_FACTOR * fixed, 0) / MEMORY_SAFETY_FACTOR)


def channel_chunk_size(
    p: SimParams, *, available_bytes: int | None = None, channel_state_allocated: bool = False
) -> int:
    """Choose a UE chunk from the selected device's available memory.

    Args:
        p: Derived simulation parameters, including backend, dimensions and precision.
        available_bytes: Free host RAM for CPU tensors or free VRAM for GPU tensors,
            in bytes; ``None`` queries the selected device.
        channel_state_allocated: Whether native link state is already resident
            and excluded from the available-memory query.

    Returns:
        Largest UE-count divisor fitting the budget after state, workspace and
        headroom reservations; at least one UE, even if the minimum exceeds memory.
        Unknown host RAM selects one UE. Preflight checks reject an oversized minimum.
    """
    is_host = p.runtime.device.type == "cpu"
    if available_bytes is None:
        available_bytes = (
            _available_host_bytes()
            if is_host
            else int(torch.cuda.mem_get_info(p.runtime.device)[0])
        )
    budget = chunk_budget_bytes(
        p,
        available_bytes or 0,
        free_is_host_ram=is_host,
        channel_state_allocated=channel_state_allocated,
    )
    return choose_chunk(p.num_ues, per_ue_chunk_bytes(p), budget)


def estimate_run_memory(
    p: SimParams,
    *,
    chunk: int | None = None,
    available_bytes: int | None = None,
    channel_state_allocated: bool = False,
) -> MemoryEstimate:
    """Estimate runtime memory including initial history and slot statistics.

    Channel estimates include the active chunk; native also reserves persistent
    link state and its padded cache. UL measurements add a real-valued
    ``(cell, UE)`` power table and feedback workspace on every backend, without
    retaining streamed channels.
    CPU decision history scales with slots and starts at one position for
    baseline. Later history growth is checked against available RAM at runtime.
    The maximum retained-history size is reported but does not constrain the
    preflight budget or consume VRAM on CUDA.
    Passing ``chunk`` makes the estimate independent of available RAM or VRAM.
    CUDA also reserves wide-matrix SVD scratch and BLAS workspaces for the main
    thread and receiver workers, independently of channel chunk storage.

    Args:
        p: Derived simulation parameters, including channel dimensions, payload
            directions, scheduler configuration, and wall-clock slot count.
        chunk: Number of UEs whose channels are resident simultaneously. Native
            selects a chunk from available RAM or VRAM when omitted. GPU3GPP
            selects from free VRAM on CUDA; its CPU-tensor estimate uses one UE.
        available_bytes: Free RAM or VRAM in bytes for native chunk selection;
            ``None`` queries the selected device. Explicit ``chunk`` takes precedence.
        channel_state_allocated: Exclude already-resident native link state from
            additional memory requirements; free-memory queries already account for it.

    Returns:
        A ``MemoryEstimate`` with tensor-storage breakdowns before headroom
        and budget totals after headroom. On CUDA, ``total_bytes`` budgets
        GPU memory and ``host_bytes`` separately budgets CPU history and slot
        statistics and native LSP scratch. On CPU, both totals include the combined requirements.
        ``scheduler_history_max_bytes`` is informational, not a reservation.
    """
    per_ue = per_ue_channel_bytes(p)
    backend = getattr(p, "channel_backend", "native")
    if backend == "native":
        if chunk is None:
            chunk = channel_chunk_size(
                p, available_bytes=available_bytes, channel_state_allocated=channel_state_allocated
            )
        resident = int(chunk) * per_ue
    elif backend == "gpu3gpp":
        if chunk is None:
            free = (
                int(torch.cuda.mem_get_info(p.runtime.device)[0])
                if p.runtime.device.type == "cuda"
                else 0
            )
            budget = chunk_budget_bytes(p, free, free_is_host_ram=p.runtime.device.type != "cuda")
            chunk = choose_chunk(int(p.num_ues), per_ue_chunk_bytes(p), budget)
        resident = int(chunk) * per_ue
    else:
        resident = int(p.num_ues) * per_ue

    copies = _CHANNEL_MULTIPLIER.get(backend, _DEFAULT_MULTIPLIER)
    state, baseline = _non_channel_bytes(p, channel_state_allocated=channel_state_allocated)
    ul_attachment = _ul_attachment_bytes(p)
    cuda_workspace = _cuda_workspace_bytes(p)
    history = _scheduler_history_bytes(p)
    statistics = _slot_statistics_bytes(p)
    lsp_workspace = _native_lsp_workspace_bytes(p, channel_state_allocated=channel_state_allocated)
    host_storage = history + statistics + lsp_workspace
    host_extra = host_storage if p.runtime.device.type != "cuda" else 0
    total = int(
        MEMORY_SAFETY_FACTOR
        * (copies * resident + state + baseline + ul_attachment + cuda_workspace + host_extra)
    )
    host = int(MEMORY_SAFETY_FACTOR * host_storage) if p.runtime.device.type == "cuda" else total
    return MemoryEstimate(
        per_ue_channel_bytes=per_ue,
        all_ue_channel_bytes=resident,
        channel_copies=copies,
        baseline_bytes=baseline,
        total_bytes=total,
        ul_attachment_bytes=ul_attachment,
        scheduler_history_bytes=history,
        host_bytes=host,
        scheduler_history_max_bytes=_scheduler_history_bytes(p, maximum=True),
        slot_statistics_bytes=statistics,
        cuda_workspace_bytes=cuda_workspace,
        native_lsp_workspace_bytes=lsp_workspace,
    )


def _raise_run_memory_shortfall(
    p: SimParams, est: MemoryEstimate, available_bytes: int
) -> NoReturn:
    """Describe the exhausted device budget and its configuration remedies."""
    if p.runtime.device.type == "cuda":
        resource = "GPU memory"
        if getattr(p, "channel_backend", "native") == "gpu3gpp":
            extra = (
                " The gpu3gpp channel already streams in UE-chunks, so this is the "
                "floor for the configuration. Options, largest effect first: "
                "freq_granularity='prbg' (far fewer frequency bins than "
                "subcarrier), lower [phy] bandwidth_mhz, reduce UEs/cells, "
                "or run on a larger-VRAM GPU."
            )
        else:
            extra = (
                " Options: use the gpu3gpp backend with freq_granularity='prbg' "
                "(much smaller channel, and it streams in UE-chunks), lower [phy] "
                "bandwidth_mhz, reduce UEs/cells, or run on a larger-VRAM GPU."
            )
    else:
        resource = f"host RAM (device={p.runtime.device.type!r})"
        extra = (
            " Options: reduce slots or UEs/cells, lower [phy] bandwidth_mhz, "
            "or switch to a GPU with --device cuda (also try freq_granularity='prbg' "
            "with the gpu3gpp backend for much smaller channel tensors)."
        )
    raise MemoryError(
        f"Estimated {resource} ~{est.total_gb:.1f} GB exceeds available "
        f"{available_bytes / 1e9:.1f} GB for this run "
        f"(num_ues={p.num_ues}, num_cells={p.num_cells}, n_freq={p.n_freq}, "
        f"freq_granularity={getattr(p, 'freq_granularity', 'subcarrier')!r}, "
        f"backend={getattr(p, 'channel_backend', 'native')!r})."
        f"{extra}"
        " Use --skip-memory-check in the CLI, or pass skip_memory_check=True "
        "to gen_drop() and run() in Python, to bypass this preflight estimate "
        "(it is a conservative heuristic)."
    )


def _check_cuda_host_memory(
    p: SimParams,
    est: MemoryEstimate,
    available_host_bytes: int | None,
    raise_on_insufficient: bool,
) -> None:
    """Check the CUDA run's separate host history, statistics and LSP budget."""
    host_available = (
        _available_host_bytes() if available_host_bytes is None else available_host_bytes
    )
    if host_available is not None and est.host_bytes > host_available and raise_on_insufficient:
        raise MemoryError(
            f"Estimated host RAM for scheduler decision history, slot statistics "
            f"and native LSP workspace "
            f"~{est.host_bytes / 1e9:.1f} GB exceeds available "
            f"{host_available / 1e9:.1f} GB for this run "
            f"(num_ues={p.num_ues}, num_slots={p.num_slots}). "
            "This estimate covers initial history, slot-statistics tensors and "
            "spatial-correlation scratch "
            "with memory headroom; "
            "dynamic growth is checked separately at runtime. "
            "Options: reduce slots or UEs/cells, or use a host with more RAM. "
            "Use --skip-memory-check in the CLI, or pass skip_memory_check=True "
            "to gen_drop() and run() in Python, to bypass this preflight estimate."
        )


def check_run_memory(
    p: SimParams,
    *,
    chunk: int | None = None,
    channel_state_allocated: bool = False,
    available_bytes: int | None = None,
    available_host_bytes: int | None = None,
    raise_on_insufficient: bool = True,
) -> MemoryEstimate:
    """Compare the memory estimate to available memory and raise if insufficient.

    On CUDA: checks free VRAM via ``torch.cuda.mem_get_info(p.runtime.device)`` and separately
    checks host RAM for initial history, slot statistics and native LSP scratch.
    On CPU: checks available host RAM via :func:`_available_host_bytes`.
    If host RAM cannot be determined, only the host check is skipped; CUDA
    still checks GPU memory.

    Args:
        p: Derived simulation parameters.
        chunk: Explicit resident UE count for dense retention or chunked generation;
            ``None`` uses the backend's automatic selection.
        channel_state_allocated: Whether native link state is already resident
            and excluded from currently available memory.
        available_bytes: Override free VRAM on CUDA or free host RAM on CPU.
        available_host_bytes: Override the separate CUDA host-RAM query.
        raise_on_insufficient: Reject runs exceeding either checked budget.

    Returns:
        The conservative memory estimate for the configured run.

    Raises:
        MemoryError: A checked budget is insufficient and rejection is enabled.
    """
    is_cuda = p.runtime.device.type == "cuda"

    if available_bytes is None:
        if is_cuda:
            free, _total = torch.cuda.mem_get_info(p.runtime.device)
            available_bytes = int(free)
        else:
            available_bytes = _available_host_bytes()
            if available_bytes is None:
                # Cannot determine host RAM — skip the check rather than false-block.
                return estimate_run_memory(
                    p, chunk=chunk, channel_state_allocated=channel_state_allocated
                )

    est = estimate_run_memory(
        p,
        chunk=chunk,
        available_bytes=available_bytes,
        channel_state_allocated=channel_state_allocated,
    )
    if est.total_bytes > available_bytes and raise_on_insufficient:
        _raise_run_memory_shortfall(p, est, available_bytes)
    if is_cuda and est.host_bytes > 0:
        _check_cuda_host_memory(p, est, available_host_bytes, raise_on_insufficient)
    return est
