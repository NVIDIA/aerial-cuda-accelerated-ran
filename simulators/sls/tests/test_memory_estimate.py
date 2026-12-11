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

from collections.abc import Callable
from dataclasses import replace
from typing import Any
from unittest.mock import patch

import pytest
import torch

from aerial_sls import Harq, RuntimeContext, Scheduler
from aerial_sls import memory as mem
from aerial_sls.api.csi import Csi
from aerial_sls.api.scene import Scene
from aerial_sls.api.sim_config import SimConfig
from aerial_sls.api.simulation import Simulation
from aerial_sls.channel import Channel
from aerial_sls.feedback.process import CsiFeedbackReport
from aerial_sls.feedback.state import FeedbackState
from aerial_sls.scheduler.metadata import SchedulerDecisionHistory
from aerial_sls.sim import initialize_downlink_slots, initialize_uplink_slots
from aerial_sls.sim_params import SimParams
from aerial_sls.state import init_link_state


def _estimate_runtime(device: torch.device | str | None, dtype: torch.dtype) -> RuntimeContext:
    """Resolve estimator metadata without requiring a physical CUDA device."""
    with (
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(torch.cuda, "device_count", return_value=1),
        patch.object(torch.cuda, "current_device", return_value=0),
    ):
        return RuntimeContext(device=device, dtype=dtype)


def _p(freq_granularity: str, backend: str, tiers: int, ue_cell: int) -> SimParams:
    sc = Scene(num_tiers=tiers, num_ues_cell=ue_cell)
    sc.drop_ues(seed=42)
    return sc._build_params(
        channel=Channel(backend=backend, freq_granularity=freq_granularity),
        runtime=RuntimeContext(device="cpu"),
    )


@pytest.mark.parametrize("backend", ["native", "gpu3gpp"])
@pytest.mark.parametrize("granularity", ["subcarrier", "prbg"])
@pytest.mark.parametrize(
    ("real", "complex_dtype", "itemsize"),
    [(torch.float32, torch.complex64, 8), (torch.float64, torch.complex128, 16)],
)
def test_channel_memory_counts_resident_tensor_storage(
    backend: str, granularity: str, real: torch.dtype, complex_dtype: torch.dtype, itemsize: int
) -> None:
    params = Simulation(
        Scene(num_tiers=1, num_ues_cell=10),
        channel=Channel(backend=backend, freq_granularity=granularity),
        runtime=RuntimeContext(device="cpu", dtype=real),
    ).build_params(1)
    frequency_bins = 4096 if granularity == "subcarrier" else 17
    per_ue = 21 * frequency_bins * 4 * 64 * itemsize

    for chunk in (1, 7):
        estimate = mem.estimate_run_memory(params, chunk=chunk)
        resident_ues = chunk
        assert estimate.per_ue_channel_bytes == per_ue
        assert estimate.all_ue_channel_bytes == resident_ues * per_ue
        assert estimate.total_bytes > estimate.all_ue_channel_bytes
    if backend == "native" and granularity == "subcarrier":
        estimate = mem.check_run_memory(params, available_bytes=40_000_000_000)
        assert estimate.total_bytes <= 40_000_000_000
        assert estimate.all_ue_channel_bytes < params.num_ues * per_ue
    elif backend == "gpu3gpp" and granularity == "prbg":
        assert mem.check_run_memory(params, available_bytes=10_000_000_000).total_bytes > 0


@pytest.mark.parametrize("source", ["perfect", "csirs"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("complex_dtype", [torch.complex64, torch.complex128])
def test_cuda_feedback_workspace_respects_source_and_precision(
    monkeypatch: pytest.MonkeyPatch, source: str, device: str, complex_dtype: torch.dtype
) -> None:
    params = Simulation(
        Scene(num_tiers=0, num_ues_cell=2),
        channel=Channel(backend="gpu3gpp", freq_granularity="prbg"),
        csi=Csi(type=source),
        runtime=RuntimeContext(device="cpu"),
    ).build_params()
    params = replace(params, runtime=_estimate_runtime(device, params.runtime.real_dtype))
    params = replace(
        params,
        runtime=_estimate_runtime(
            params.runtime.device,
            torch.float32 if complex_dtype == torch.complex64 else torch.float64,
        ),
    )
    estimate = mem.estimate_run_memory(params, chunk=1)

    if device == "cpu":
        assert estimate.cuda_workspace_bytes == 0
    elif source == "perfect":
        measured_scratch = 402_724_352 if complex_dtype == torch.complex64 else 805_447_680
        assert estimate.cuda_workspace_bytes >= measured_scratch
    else:
        assert 0 < estimate.cuda_workspace_bytes < 160 << 20


def test_cuda_workspace_is_reserved_in_preflight_and_gpu_chunk_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    params = _p("prbg", "gpu3gpp", 0, 10)
    params = replace(params, runtime=_estimate_runtime("cuda", params.runtime.real_dtype))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *_args: (10**12, 10**12))
    estimate = mem.estimate_run_memory(params, chunk=params.num_ues)
    with monkeypatch.context() as without_workspace:
        without_workspace.setattr(mem, "_cuda_workspace_bytes", lambda p: 0)
        reference = mem.estimate_run_memory(params, chunk=params.num_ues)
        gpu_reference = mem.chunk_budget_bytes(params, 10**12, free_is_host_ram=False)
        host_reference = mem.chunk_budget_bytes(params, 10**12, free_is_host_ram=True)

    assert estimate.total_bytes - reference.total_bytes == pytest.approx(
        mem.MEMORY_SAFETY_FACTOR * estimate.cuda_workspace_bytes, abs=1
    )
    assert estimate.host_bytes == reference.host_bytes
    assert gpu_reference - mem.chunk_budget_bytes(
        params, 10**12, free_is_host_ram=False
    ) == pytest.approx(estimate.cuda_workspace_bytes, abs=1)
    assert mem.chunk_budget_bytes(params, 10**12, free_is_host_ram=True) == host_reference
    with pytest.raises(MemoryError, match="GPU memory"):
        mem.check_run_memory(params, available_bytes=reference.total_bytes)


@pytest.mark.parametrize("granularity", ["subcarrier", "prbg"])
@pytest.mark.parametrize("threads", [0, 1, 2, 100])
def test_cuda_blas_workspace_covers_main_and_receiver_worker_handles(
    monkeypatch: pytest.MonkeyPatch, granularity: str, threads: int
) -> None:
    params = Simulation(
        Scene(num_tiers=0, num_ues_cell=2),
        channel=Channel(backend="gpu3gpp", freq_granularity=granularity),
        csi=Csi(type="csirs"),
        runtime=RuntimeContext(device="cpu"),
    ).build_params()
    params = replace(params, receiver_num_threads=threads)
    params = replace(params, runtime=_estimate_runtime("cuda", params.runtime.real_dtype))
    monkeypatch.setattr(
        torch.backends.cuda, "cublas_workspace_size", lambda: 32 << 20, raising=False
    )
    estimate = mem.estimate_run_memory(params, chunk=1)
    workers = min(threads or 3, params.num_ues)
    extra = workers if granularity == "prbg" and workers > 1 else 0

    assert estimate.cuda_workspace_bytes == (1 + extra) * (32 << 20)


def test_cpu_check_raises_when_ram_insufficient() -> None:
    # Force the explicit CPU context into the insufficient-memory path.

    runtime = RuntimeContext(device="cpu")
    assert isinstance(runtime.device, torch.device)
    assert runtime.device.type == "cpu", (
        "offline suite must run on CPU for this test to exercise the CPU path"
    )
    p = _p("subcarrier", "native", 1, 10)  # tier1 native, large estimate
    with pytest.raises(MemoryError):
        mem.check_run_memory(p, available_bytes=1_000_000)  # 1 MB -> must raise on CPU now


def test_cpu_check_passes_with_ample_ram() -> None:
    runtime = RuntimeContext(device="cpu")
    assert isinstance(runtime.device, torch.device)
    assert runtime.device.type == "cpu", (
        "offline suite must run on CPU for this test to exercise the CPU path"
    )
    p = _p("subcarrier", "native", 0, 10)  # tier0, small
    mem.check_run_memory(p, available_bytes=10**12)  # 1 TB -> no raise


def _history_params(
    *,
    algorithm: str = "baseline",
    mode: str = "chase",
    slots: int = 1000,
    direction: str = "dl",
    runtime: RuntimeContext | None = None,
) -> SimParams:
    return Simulation(
        Scene(num_tiers=0, num_ues_cell=2),
        channel=Channel(backend="gpu3gpp", freq_granularity="prbg"),
        csi=(Csi(type="csirs"), Csi(type="srs")),
        scheduler=Scheduler(algorithm=algorithm),
        harq=Harq(mode=mode),
        sim=SimConfig(duplex="TDD", direction=direction, tdd_pattern="DDDSU", num_slots=slots),
        runtime=runtime or RuntimeContext(device="cpu"),
    ).build_params()


def _runtime_statistics_bytes(p: SimParams, monkeypatch: pytest.MonkeyPatch) -> int:
    """Measure slot accumulators on meta without allocating their tensor storage."""
    # Device contexts cache factory identities, so initialize dispatch before patching factories.
    with torch.device("meta"):
        torch.empty(0)

    feedback = FeedbackState(
        reports={
            source: CsiFeedbackReport(source, direction, -1, None, torch.ones(1))
            for source, direction in (("csirs", "dl"), ("srs", "ul"))
        }
    )

    def on_meta(factory: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:
        def allocate(*args: Any, **kwargs: Any) -> torch.Tensor:
            kwargs["device"] = "meta"
            return factory(*args, **kwargs)

        return allocate

    total = 0
    for direction in ("dl", "ul") if p.direction == "both" else (p.direction,):
        assert direction in ("dl", "ul")
        link = init_link_state(
            replace(
                p, num_slots=1, runtime=RuntimeContext(device="cpu", dtype=p.runtime.real_dtype)
            ),
            direction,
        )
        with monkeypatch.context() as context:
            context.setattr(SchedulerDecisionHistory, "allocate", lambda *args, **kwargs: None)
            context.setattr(torch, "zeros", on_meta(torch.zeros))
            context.setattr(torch, "full", on_meta(torch.full))
            with torch.device("meta"):
                if direction == "dl":
                    runtime = initialize_downlink_slots(p, link, [], feedback=feedback)
                else:
                    runtime = initialize_uplink_slots(
                        p,
                        link,
                        torch.zeros(p.num_ues, dtype=torch.long),
                        torch.zeros(p.num_ues),
                        None,
                        feedback=feedback,
                    )
        total += sum(
            tensor.numel() * tensor.element_size()
            for tensor in vars(runtime).values()
            if isinstance(tensor, torch.Tensor)
            and tensor.ndim >= 2
            and tensor.shape[-1] == p.num_slots
        )
        recorder = getattr(runtime, "traffic_history", None)
        if recorder is not None:
            total += sum(
                tensor.numel() * tensor.element_size()
                for tensor in vars(recorder).values()
                if isinstance(tensor, torch.Tensor)
            )
            # Finalization also retains an int64 serving-cell map.
            total += p.num_ues * torch.int64.itemsize
    return total


def test_preflight_rejects_long_run_whose_statistics_alone_exceed_ram(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = RuntimeContext(device="cpu", dtype=torch.float64)
    p = Simulation(
        Scene(num_tiers=0, num_ues_cell=2),
        channel=Channel(backend="gpu3gpp", freq_granularity="prbg"),
        csi=(Csi(type="csirs"), Csi(type="srs")),
        scheduler=Scheduler(algorithm="baseline", allocation_size_rbs=1),
        harq=Harq(mode="off"),
        sim=SimConfig(duplex="TDD", tdd_pattern="DDDSU", num_slots=500_000),
        runtime=runtime,
    ).build_params()

    assert _runtime_statistics_bytes(p, monkeypatch) == 6_612_000_000
    with pytest.raises(MemoryError, match="host RAM"):
        mem.check_run_memory(p, available_bytes=4_000_000_000)


@pytest.mark.parametrize("algorithm", ["baseline", "greedy"])
@pytest.mark.parametrize("direction", ["dl", "both", "ul"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize(
    ("real_dtype", "complex_dtype"),
    [(torch.float32, torch.complex64), (torch.float64, torch.complex128)],
)
def test_statistics_budget_matches_initialized_tensors(
    monkeypatch: pytest.MonkeyPatch,
    algorithm: str,
    direction: str,
    device: str,
    real_dtype: torch.dtype,
    complex_dtype: torch.dtype,
) -> None:
    runtime = RuntimeContext(device="cpu", dtype=real_dtype)
    p = _history_params(algorithm=algorithm, direction=direction, slots=7, runtime=runtime)
    statistics = _runtime_statistics_bytes(p, monkeypatch)
    p = replace(p, runtime=_estimate_runtime(device, p.runtime.real_dtype))
    estimate = mem.estimate_run_memory(p, chunk=1)
    with monkeypatch.context() as without_statistics:
        without_statistics.setattr(mem, "_slot_statistics_bytes", lambda p: 0)
        reference = mem.estimate_run_memory(p, chunk=1)

    assert statistics > 0
    assert estimate.slot_statistics_bytes == statistics
    assert estimate.host_bytes - reference.host_bytes == pytest.approx(
        mem.MEMORY_SAFETY_FACTOR * statistics, rel=0, abs=1
    )
    if device == "cpu":
        assert estimate.host_bytes == estimate.total_bytes
    else:
        assert estimate.total_bytes == reference.total_bytes
        assert estimate.host_bytes == int(
            mem.MEMORY_SAFETY_FACTOR * (reference.scheduler_history_bytes + statistics)
        )


@pytest.mark.parametrize("real_dtype", [torch.float32, torch.float64])
def test_statistics_budget_includes_nfb_resource_use_and_buffer_history(
    monkeypatch: pytest.MonkeyPatch, real_dtype: torch.dtype
) -> None:
    runtime = RuntimeContext(device="cpu", dtype=real_dtype)
    full_buffer = _history_params(algorithm="greedy", slots=7, runtime=runtime)
    nfb = replace(full_buffer, traffic_model=1)
    actual = _runtime_statistics_bytes(nfb, monkeypatch)
    estimate = mem.estimate_run_memory(nfb, chunk=1)

    assert estimate.slot_statistics_bytes == actual
    assert actual - _runtime_statistics_bytes(full_buffer, monkeypatch) == (
        nfb.num_cells * nfb.num_slots * real_dtype.itemsize + 720
    )


@pytest.mark.parametrize(
    ("algorithm", "mode"),
    [("greedy", "off"), ("baseline", "off"), ("baseline", "chase"), ("baseline", "ir")],
)
@pytest.mark.parametrize("direction", ["dl", "both", "ul"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_memory_estimate_reserves_initial_history_and_reports_its_maximum(
    monkeypatch: pytest.MonkeyPatch, algorithm: str, mode: str, direction: str, device: str
) -> None:
    p = _history_params(
        algorithm=algorithm, mode=mode, direction=direction, runtime=RuntimeContext(device="cpu")
    )
    p = replace(p, runtime=_estimate_runtime(device, p.runtime.real_dtype))
    estimate = mem.estimate_run_memory(p, chunk=1)
    dynamic = algorithm == "baseline"
    capacity = init_link_state(
        replace(p, runtime=RuntimeContext(device="cpu", dtype=p.runtime.real_dtype)), "dl"
    ).schedule.served_ues.shape[-1]
    allocated = SchedulerDecisionHistory.allocate(
        p.num_ues,
        p.max_tb_rank,
        capacity,
        p.num_slots,
        record_prb_extents=dynamic,
    )
    history = sum(
        tensor.numel() * tensor.element_size()
        for tensor in vars(allocated).values()
        if isinstance(tensor, torch.Tensor)
    )
    prototype = SchedulerDecisionHistory.allocate(
        1, p.max_tb_rank, 1, 1, record_prb_extents=dynamic
    )
    maximum = (
        p.num_ues
        * p.num_slots
        * sum(
            tensor.numel() * tensor.element_size() * (capacity if tensor.ndim > 2 else 1)
            for tensor in vars(prototype).values()
            if isinstance(tensor, torch.Tensor)
        )
    )
    if direction == "ul":
        history = maximum = 0

    with monkeypatch.context() as without_history:
        without_history.setattr(mem, "_scheduler_history_bytes", lambda p, **kwargs: 0)
        estimate_without_history = mem.estimate_run_memory(p, chunk=1)

    assert estimate.scheduler_history_bytes == history
    assert estimate.scheduler_history_max_bytes == maximum
    if device == "cpu":
        assert estimate.host_bytes == estimate.total_bytes
        assert estimate.total_bytes - estimate_without_history.total_bytes == pytest.approx(
            mem.MEMORY_SAFETY_FACTOR * history, rel=0, abs=1
        )
    else:
        assert estimate.total_bytes == estimate_without_history.total_bytes
        assert estimate.host_bytes == int(
            mem.MEMORY_SAFETY_FACTOR * (history + estimate.slot_statistics_bytes)
        )


def test_cpu_estimate_and_preflight_include_slot_dependent_history() -> None:
    short = _history_params(slots=100, runtime=RuntimeContext(device="cpu"))
    long = replace(short, num_slots=10000)
    short_estimate = mem.estimate_run_memory(short, chunk=1)
    long_estimate = mem.estimate_run_memory(long, chunk=1)

    assert long_estimate.scheduler_history_bytes == 100 * short_estimate.scheduler_history_bytes
    assert long_estimate.total_bytes > short_estimate.total_bytes
    with pytest.raises(MemoryError, match="host RAM"):
        mem.check_run_memory(long, available_bytes=short_estimate.total_bytes)


def test_cuda_history_budget_is_host_ram_and_does_not_reduce_channel_vram(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = _history_params(runtime=RuntimeContext(device="cpu"))
    p = replace(p, runtime=_estimate_runtime("cuda", p.runtime.real_dtype))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *_args: (10**12, 10**12))
    estimate = mem.estimate_run_memory(p, chunk=1)
    longer = mem.estimate_run_memory(replace(p, num_slots=10 * p.num_slots), chunk=1)

    assert longer.total_bytes == estimate.total_bytes
    assert longer.scheduler_history_bytes == 10 * estimate.scheduler_history_bytes
    assert longer.host_bytes == pytest.approx(10 * estimate.host_bytes, abs=10)
    assert estimate.host_bytes == int(
        mem.MEMORY_SAFETY_FACTOR
        * (estimate.scheduler_history_bytes + estimate.slot_statistics_bytes)
    )
    assert mem.chunk_budget_bytes(p, 10**12, free_is_host_ram=False) == mem.chunk_budget_bytes(
        replace(p, num_slots=10000), 10**12, free_is_host_ram=False
    )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_chunk_budget_uses_supplied_resource_instead_of_runtime_device(
    monkeypatch: pytest.MonkeyPatch, device: str
) -> None:
    p = _history_params(runtime=RuntimeContext(device="cpu"))
    p = replace(p, runtime=_estimate_runtime(device, p.runtime.real_dtype))
    longer = replace(p, num_slots=10000)
    initial = mem._scheduler_history_bytes(p) + _runtime_statistics_bytes(p, monkeypatch)
    additional = (
        mem._scheduler_history_bytes(longer)
        + _runtime_statistics_bytes(longer, monkeypatch)
        - initial
    )
    gpu_budget = mem.chunk_budget_bytes(p, 10**12, free_is_host_ram=False)
    host_budget = mem.chunk_budget_bytes(p, 10**12, free_is_host_ram=True)

    workspace = mem.estimate_run_memory(p, chunk=1).cuda_workspace_bytes
    assert gpu_budget - host_budget == pytest.approx(initial - workspace, abs=1)
    assert mem.chunk_budget_bytes(longer, 10**12, free_is_host_ram=False) == gpu_budget
    assert host_budget - mem.chunk_budget_bytes(
        longer, 10**12, free_is_host_ram=True
    ) == pytest.approx(additional, abs=1)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_baseline_long_run_fits_32gb_without_reserving_maximum_history(
    monkeypatch: pytest.MonkeyPatch, device: str
) -> None:
    p = Simulation(
        Scene(num_tiers=1, num_ues_cell=10),
        channel=Channel(backend="gpu3gpp", freq_granularity="subcarrier"),
        csi=(Csi(type="csirs"), Csi(type="srs")),
        scheduler=Scheduler(algorithm="baseline"),
        harq=Harq(mode="chase"),
        sim=SimConfig(duplex="TDD", tdd_pattern="DDDSU", num_slots=10000),
        runtime=RuntimeContext(device="cpu"),
    ).build_params()
    p = replace(p, runtime=_estimate_runtime(device, p.runtime.real_dtype))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *_args: (16 * 10**9, 16 * 10**9))

    estimate = mem.check_run_memory(p, available_bytes=32 * 10**9, available_host_bytes=32 * 10**9)

    assert estimate.scheduler_history_bytes == 100_800_000
    assert estimate.scheduler_history_max_bytes == 18_881_100_000
    assert estimate.host_bytes < 32 * 10**9
    if device == "cuda":
        assert estimate.host_bytes == int(
            mem.MEMORY_SAFETY_FACTOR * (100_800_000 + _runtime_statistics_bytes(p, monkeypatch))
        )


def test_cuda_preflight_checks_host_ram_with_sufficient_gpu_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = _history_params(runtime=RuntimeContext(device="cpu"))
    p = replace(p, runtime=_estimate_runtime("cuda", p.runtime.real_dtype))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *_args: (10**12, 10**12))
    monkeypatch.setattr(mem, "_available_host_bytes", lambda: 1)

    with pytest.raises(MemoryError, match="host RAM for scheduler decision history"):
        mem.check_run_memory(p)
    estimate = mem.check_run_memory(p, available_host_bytes=10**12)
    assert estimate.host_bytes > 0
    assert mem.check_run_memory(p, raise_on_insufficient=False) == estimate


def test_cuda_unreadable_host_ram_does_not_skip_the_gpu_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = _history_params(runtime=RuntimeContext(device="cpu"))
    p = replace(p, runtime=_estimate_runtime("cuda", p.runtime.real_dtype))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *_args: (10**12, 10**12))
    monkeypatch.setattr(mem, "_available_host_bytes", lambda: None)

    assert mem.check_run_memory(p).host_bytes > 0
    with pytest.raises(MemoryError, match="GPU memory"):
        mem.check_run_memory(p, available_bytes=1)


def test_cuda_gpu_shortfall_precedes_the_separate_host_memory_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = _history_params(runtime=RuntimeContext(device="cpu"))
    p = replace(p, runtime=_estimate_runtime("cuda", p.runtime.real_dtype))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *_args: (10**12, 10**12))

    def reject_host_query() -> None:
        pytest.fail("host memory was queried before rejecting insufficient GPU memory")

    monkeypatch.setattr(mem, "_available_host_bytes", reject_host_query)

    with pytest.raises(MemoryError, match="GPU memory"):
        mem.check_run_memory(p, available_bytes=1)


def test_gpu3gpp_estimate_scales_with_chunk_not_num_ues() -> None:
    sc = Scene(num_tiers=0, num_ues_cell=10)
    sc.drop_ues(seed=42)
    p = Simulation(
        sc,
        channel=Channel(backend="gpu3gpp", freq_granularity="subcarrier"),
        runtime=RuntimeContext(device="cpu"),
    ).build_params()

    small = mem.estimate_run_memory(p, chunk=1)
    big = mem.estimate_run_memory(p, chunk=p.num_ues)
    assert small.total_bytes < big.total_bytes
    assert small.all_ue_channel_bytes * p.num_ues == big.all_ue_channel_bytes


def test_native_estimate_adapts_to_available_host_ram(monkeypatch: pytest.MonkeyPatch) -> None:
    sc = Scene(num_tiers=0, num_ues_cell=10)
    sc.drop_ues(seed=42)
    p = Simulation(
        sc, channel=Channel(backend="native"), runtime=RuntimeContext(device="cpu")
    ).build_params()
    monkeypatch.setattr(mem, "_available_host_bytes", lambda: 2 << 30)
    est = mem.check_run_memory(p)
    assert est.total_bytes <= 2 << 30
    assert (
        est.per_ue_channel_bytes <= est.all_ue_channel_bytes < p.num_ues * est.per_ue_channel_bytes
    )
    ample = mem.check_run_memory(p, available_bytes=8 << 30)
    assert ample.all_ue_channel_bytes == p.num_ues * ample.per_ue_channel_bytes


def test_native_preflight_does_not_reserve_allocated_channel_state_twice() -> None:
    params = _p("subcarrier", "native", 0, 10)
    initial = mem.estimate_run_memory(params, chunk=1)
    allocated = mem.estimate_run_memory(params, chunk=1, channel_state_allocated=True)
    assert allocated.total_bytes < initial.total_bytes
    assert allocated.all_ue_channel_bytes == initial.all_ue_channel_bytes
    mem.check_run_memory(
        params, available_bytes=allocated.total_bytes, channel_state_allocated=True
    )
    with pytest.raises(MemoryError, match="host RAM"):
        mem.check_run_memory(params, available_bytes=allocated.total_bytes)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_native_preflight_reserves_spatial_correlation_on_host(device: str) -> None:
    """Reject a host budget that cannot hold one dense spatial-correlation group.

    Args:
        device: Channel tensor placement, independent of the CPU LSP workspace.
    """
    params = _p("prbg", "native", 0, 2)
    params = replace(params, num_ues=10_000, runtime=_estimate_runtime(device, torch.float32))
    estimate = mem.estimate_run_memory(params, chunk=1)
    workspace = 64 * params.num_ues**2
    assert estimate.host_bytes >= mem.MEMORY_SAFETY_FACTOR * workspace
    if device == "cuda":
        with pytest.raises(MemoryError, match="host RAM"):
            mem.check_run_memory(
                params, chunk=1, available_bytes=10**15, available_host_bytes=workspace
            )
    else:
        with pytest.raises(MemoryError, match="host RAM"):
            mem.check_run_memory(params, chunk=1, available_bytes=estimate.total_bytes - 1)


def test_native_spatial_workspace_reduces_cpu_chunk_budget_only_before_drop() -> None:
    """Reserve dense group scratch only on the host and before LSP generation."""
    params = _p("prbg", "native", 0, 2)
    free = 10**12
    host = mem.chunk_budget_bytes(params, free, free_is_host_ram=True)
    allocated_host = mem.chunk_budget_bytes(
        params, free, free_is_host_ram=True, channel_state_allocated=True
    )
    gpu = mem.chunk_budget_bytes(params, free, free_is_host_ram=False)
    allocated_gpu = mem.chunk_budget_bytes(
        params, free, free_is_host_ram=False, channel_state_allocated=True
    )
    workspace = 64 * params.num_ues**2
    assert (allocated_host - host) - (allocated_gpu - gpu) == pytest.approx(workspace, abs=2)
    initial = mem.estimate_run_memory(params, chunk=1)
    allocated = mem.estimate_run_memory(params, chunk=1, channel_state_allocated=True)
    assert initial.native_lsp_workspace_bytes == workspace
    assert allocated.native_lsp_workspace_bytes == 0
    other_backend = replace(params, channel_backend="gpu3gpp")
    assert mem.estimate_run_memory(other_backend, chunk=1).native_lsp_workspace_bytes == 0


def test_ul_estimate_includes_feedback_solver_workspace() -> None:
    scene = Scene(num_tiers=0, num_ues_cell=2)
    dl = Simulation(
        scene, sim=SimConfig(direction="dl"), runtime=RuntimeContext(device="cpu")
    ).build_params()
    ul = Simulation(
        scene, sim=SimConfig(direction="ul"), runtime=RuntimeContext(device="cpu")
    ).build_params()
    dl_estimate = mem.estimate_run_memory(dl)
    ul_estimate = mem.estimate_run_memory(ul)
    assert ul_estimate.baseline_bytes - dl_estimate.baseline_bytes == 160 << 20


@pytest.mark.parametrize("backend", ["native", "gpu3gpp"])
@pytest.mark.parametrize("granularity", ["subcarrier", "prb", "prbg"])
@pytest.mark.parametrize(
    ("duplex", "direction", "with_srs", "required"),
    [
        ("FDD", "dl", False, False),
        ("FDD", "dl", True, False),
        ("FDD", "ul", True, True),
        ("TDD", "dl", False, False),
        ("TDD", "dl", True, True),
        ("TDD", "ul", True, True),
        ("TDD", "both", True, True),
    ],
)
def test_memory_reserves_uplink_power_table(
    backend: str, granularity: str, duplex: str, direction: str, with_srs: bool, required: bool
) -> None:
    scene = Scene(num_tiers=0, num_ues_cell=2)
    channel = Channel(backend=backend, freq_granularity=granularity)
    baseline = Simulation(
        scene, channel=channel, runtime=RuntimeContext(device="cpu")
    ).build_params()
    sources = (Csi(type="csirs"), Csi(type="srs")) if with_srs else Csi(type="csirs")
    params = Simulation(
        scene,
        channel=channel,
        csi=sources,
        sim=SimConfig(
            duplex=duplex,
            direction=direction,
            tdd_pattern="DDDSU" if duplex == "TDD" else "",
        ),
        runtime=RuntimeContext(device="cpu"),
    ).build_params()
    before = mem.estimate_run_memory(baseline, chunk=1)
    after = mem.estimate_run_memory(params, chunk=1)
    real_bytes = torch.empty(0, dtype=params.runtime.real_dtype).element_size()
    retained = params.num_cells * params.num_ues * real_bytes if required else 0
    scratch = (160 << 20) if required else 0
    history_delta = after.scheduler_history_bytes - before.scheduler_history_bytes
    statistics_delta = after.slot_statistics_bytes - before.slot_statistics_bytes

    assert after.ul_attachment_bytes == retained
    assert after.baseline_bytes - before.baseline_bytes == scratch
    assert after.total_bytes - before.total_bytes == pytest.approx(
        mem.MEMORY_SAFETY_FACTOR * (retained + scratch + history_delta + statistics_delta), abs=1
    )
    assert mem.chunk_budget_bytes(baseline, 10**12, free_is_host_ram=True) - mem.chunk_budget_bytes(
        params, 10**12, free_is_host_ram=True
    ) == pytest.approx(retained + scratch + history_delta + statistics_delta, abs=1)
    assert mem.chunk_budget_bytes(
        baseline, 10**12, free_is_host_ram=False
    ) - mem.chunk_budget_bytes(params, 10**12, free_is_host_ram=False) == pytest.approx(
        retained + scratch, abs=1
    )
    assert mem.estimate_run_memory(params, chunk=params.num_ues).ul_attachment_bytes == retained


@pytest.mark.parametrize(
    ("real_dtype", "complex_dtype", "real_bytes"),
    [(torch.float32, torch.complex64, 4), (torch.float64, torch.complex128, 8)],
)
def test_uplink_power_table_scales_only_with_links_and_real_precision(
    real_dtype: torch.dtype, complex_dtype: torch.dtype, real_bytes: int
) -> None:
    runtime = RuntimeContext(device="cpu", dtype=real_dtype)
    params = Simulation(
        Scene(num_tiers=0, num_ues_cell=2),
        channel=Channel(backend="gpu3gpp"),
        sim=SimConfig(direction="ul"),
        runtime=runtime,
    ).build_params()
    original = mem.estimate_run_memory(params, chunk=1)
    assert original.ul_attachment_bytes == params.num_cells * params.num_ues * real_bytes

    more_ues = mem.estimate_run_memory(replace(params, num_ues=2 * params.num_ues), chunk=1)
    more_cells = mem.estimate_run_memory(replace(params, num_cells=2 * params.num_cells), chunk=1)
    more_channel_samples = mem.estimate_run_memory(
        replace(
            params,
            size_fft=2 * params.size_fft,
            num_tx=2 * params.num_tx,
            num_rx=2 * params.num_rx,
        ),
        chunk=1,
    )

    assert more_ues.ul_attachment_bytes == 2 * original.ul_attachment_bytes
    assert more_cells.ul_attachment_bytes == 2 * original.ul_attachment_bytes
    assert more_channel_samples.ul_attachment_bytes == original.ul_attachment_bytes
    assert more_channel_samples.all_ue_channel_bytes == 8 * original.all_ue_channel_bytes


def test_fixed_chunk_measurements_add_no_dense_channel_floor_as_ue_count_grows() -> None:
    params = Simulation(
        Scene(num_tiers=0, num_ues_cell=2),
        channel=Channel(backend="gpu3gpp"),
        csi=(Csi(type="csirs"), Csi(type="srs")),
        sim=SimConfig(duplex="TDD", direction="dl", tdd_pattern="DDDSU"),
        runtime=RuntimeContext(device="cpu"),
    ).build_params()
    larger = replace(params, num_ues=10 * params.num_ues)
    small = mem.estimate_run_memory(params, chunk=1)
    large = mem.estimate_run_memory(larger, chunk=1)
    dl_feedback = tuple(process for process in params.feedback_processes if process.source != "srs")
    small_dl = mem.estimate_run_memory(replace(params, feedback_processes=dl_feedback), chunk=1)
    large_dl = mem.estimate_run_memory(replace(larger, feedback_processes=dl_feedback), chunk=1)

    assert large.all_ue_channel_bytes == small.all_ue_channel_bytes
    assert large.baseline_bytes == small.baseline_bytes
    assert (large.total_bytes - small.total_bytes) - (
        large_dl.total_bytes - small_dl.total_bytes
    ) == pytest.approx(
        mem.MEMORY_SAFETY_FACTOR * (large.ul_attachment_bytes - small.ul_attachment_bytes), abs=2
    )


@pytest.mark.parametrize(
    ("real_dtype", "complex_dtype"),
    [(torch.float32, torch.complex64), (torch.float64, torch.complex128)],
)
def test_tier1_srs_streaming_fits_below_dense_channel_floor(
    real_dtype: torch.dtype, complex_dtype: torch.dtype
) -> None:
    runtime = RuntimeContext(device="cpu", dtype=real_dtype)
    params = Simulation(
        channel=Channel(backend="gpu3gpp", freq_granularity="subcarrier"),
        csi=(Csi(type="csirs"), Csi(type="srs")),
        sim=SimConfig(duplex="TDD", direction="dl", tdd_pattern="DDDSU"),
        runtime=runtime,
    ).build_params()
    available = 8 << 30
    dense_channel_bytes = params.num_ues * mem.per_ue_channel_bytes(params)

    assert (params.num_cells, params.num_ues) == (21, 210)
    assert dense_channel_bytes > 4 * available
    assert mem.check_run_memory(params, available_bytes=available).total_bytes < available
    chunk = mem.choose_chunk(
        params.num_ues,
        mem.per_ue_chunk_bytes(params),
        mem.chunk_budget_bytes(params, available, free_is_host_ram=True),
    )

    assert chunk > 1
    assert mem.estimate_run_memory(params, chunk=chunk).total_bytes <= available


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_check_raises_on_cuda_with_small_budget() -> None:
    runtime = RuntimeContext(device="cuda")
    sc = Scene(num_tiers=0, num_ues_cell=10)
    sc.drop_ues(seed=42, runtime=runtime)
    p = sc._build_params(
        channel=Channel(backend="native", freq_granularity="subcarrier"), runtime=runtime
    )
    with pytest.raises(MemoryError):
        mem.check_run_memory(p, available_bytes=1_000_000)
    mem.check_run_memory(p, available_bytes=10**12)
