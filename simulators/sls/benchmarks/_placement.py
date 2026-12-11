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

"""CPU/CUDA placement support for bench_slot_breakdown.py; not a standalone entry point."""

from __future__ import annotations

import argparse
import csv
import functools
import hashlib
import io
import json
import os
import platform
import resource
import subprocess
import sys
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Protocol, TypedDict
from unittest.mock import patch

import torch

import aerial_sls as sls
import aerial_sls.sim as sim_runtime
from aerial_sls import engine
from aerial_sls.link_adaptation.olla import OLLA
from aerial_sls.receiver import receive_batch

if TYPE_CHECKING:
    from bench_slot_breakdown import ProfileResult


class _Profiler(Protocol):
    def __call__(
        self, simulation: sls.Simulation, *, synchronize: Callable[[], None]
    ) -> ProfileResult: ...


class _Sample(TypedDict, total=False):
    status: str
    workload: str
    arm: str
    repeat: int
    gen_drop_seconds: float
    run_seconds: float
    setup_seconds: float
    slots_seconds: float
    scheduler_seconds: float
    receive_seconds: float
    channel_seconds: float
    finalization_seconds: float
    num_slots: int
    detail: dict[str, float]
    scheduler_workers: int
    torch_threads: int
    gil_enabled: bool
    fft: int
    bs_ports: int
    ue_ports: int
    peak_rss_mib: float
    peak_gpu_mib: float
    cuda_initialized: bool
    limit_seconds: float
    returncode: int
    stderr: str
    stdout: str
    channel_backend: str
    device: str
    cells: int
    ues_per_cell: int
    bandwidth_mhz: int
    frequency_granularity: str
    dtype: str
    host_ram_gib: float
    gpu_vram_gib: float
    individual_slots_seconds: list[float]
    observed_chunk_sizes: list[int]
    chunk_cap_ues: int


_PREFIX = "PLACEMENT_JSON "
_ARMS = ("native-cpu", "native-cuda", "gpu3gpp-cpu", "gpu3gpp-cuda")


@dataclass(frozen=True)
class _Case:
    tiers: int
    ues: int
    bandwidth: int

    @property
    def cells(self) -> int:
        return 3 * (1 + 3 * self.tiers * (self.tiers + 1))


_CASES = {
    "small": _Case(0, 3, 10),
    "dense": _Case(0, 10, 20),
    "multicell": _Case(1, 3, 10),
    "large": _Case(1, 10, 20),
}


def _build_simulation(
    case: _Case, backend: str, device: str, *, slots: int, workers: int
) -> sls.Simulation:
    return sls.Simulation(
        scene=sls.Scene(num_tiers=case.tiers, num_ues_cell=case.ues, wrap_around=False),
        channel=sls.Channel(
            backend=backend, model="UMa", release=19, freq_granularity="subcarrier"
        ),
        phy=sls.Phy(bandwidth_mhz=case.bandwidth),
        csi=sls.Csi(type="csirs", availability_rate_ms=10.0),
        scheduler=sls.Scheduler(algorithm="greedy", num_threads=workers),
        harq=sls.Harq(mode="off"),
        traffic=sls.Traffic(model="full_buffer"),
        sim=sls.SimConfig(num_slots=slots, seed=0),
        runtime=sls.RuntimeContext(device=device, dtype=torch.float32),
    )


def _residual(total: float, children: Iterable[float], label: str) -> float:
    residual = total - sum(children)
    if residual < -1e-7:
        raise ValueError(f"{label} child time exceeds parent: {residual}")
    return max(0.0, residual)


def _breakdown(sample: _Sample) -> dict[str, dict[str, float]]:
    d = sample["detail"]
    drop = {
        "Geometry / UE placement": d.get("drop.geometry", 0.0),
        "Parameters / PHY tables": d.get("drop.params", 0.0),
        "Channel setup / initial samples / attachment": d.get("drop.channel", 0.0),
    }
    drop["Other drop setup"] = _residual(sample["gen_drop_seconds"], drop.values(), "drop")
    setup = {
        "Run parameters / validation": d.get("run.params", 0.0),
        "Runtime state allocation": d.get("setup.state", 0.0),
        "Initial channel / CSI feedback": d.get("setup.feedback", 0.0),
        "Slot runtime initialization": d.get("setup.slots", 0.0),
    }
    setup["Other initialization"] = _residual(sample["setup_seconds"], setup.values(), "setup")
    assembly = d.get("slot.assembly", 0.0)
    csi = d.get("slot.csi", 0.0)
    mmse = d.get("slot.mmse", 0.0)
    phy = d.get("slot.phy", 0.0)
    receive = sample["receive_seconds"] - sample["channel_seconds"]
    slot = {
        "Scheduler including offload": sample["scheduler_seconds"],
        "Channel generation / output transfer": sample["channel_seconds"],
        "Receiver assembly / covariance": _residual(assembly, [csi], "assembly"),
        "CSI feedback generation": csi,
        "Batched MMSE solve": mmse,
        "PHY abstraction / HARQ combine": phy,
        "Other receiver work": _residual(receive, [assembly, mmse, phy], "receiver"),
        "Traffic advance": d.get("slot.traffic", 0.0),
        "Receiver prefetch / eligibility": d.get("slot.prefetch", 0.0)
        + d.get("slot.eligibility", 0.0),
        "HARQ state update": d.get("slot.harq", 0.0),
        "OLLA feedback update": d.get("slot.olla", 0.0),
        "Statistics / KPI accumulation": d.get("slot.statistics", 0.0),
    }
    slot["Other slot control"] = _residual(sample["slots_seconds"], slot.values(), "slot")
    return {"drop": drop, "setup": setup, "slot": slot}


def _representative(samples: Sequence[_Sample]) -> _Sample | None:
    good = sorted(
        (s for s in samples if s["status"] == "ok"),
        key=lambda s: s["gen_drop_seconds"] + s["run_seconds"],
    )
    return good[len(good) // 2] if good else None


def _run_child(args: argparse.Namespace | SimpleNamespace, profile_simulation: _Profiler) -> None:
    torch.set_num_threads(args.torch_threads)
    backend, device = args.arm.split("-")
    simulation = _build_simulation(
        _CASES[args.workload], backend, device, slots=args.slots, workers=args.scheduler_threads
    )
    synchronize = (
        torch.cuda.synchronize if backend == "gpu3gpp" or device == "cuda" else lambda: None
    )
    details: defaultdict[str, float] = defaultdict(float)
    in_slot = False

    def timed[**P, R](function: Callable[P, R], key: str | Callable[P, str]) -> Callable[P, R]:
        @functools.wraps(function)
        def wrapped(*pos: P.args, **kwargs: P.kwargs) -> R:
            label = key if isinstance(key, str) else key(*pos, **kwargs)
            if label.startswith("slot.") and not in_slot:
                return function(*pos, **kwargs)
            if label == "slot.csi" and not kwargs.get("feedback_processes"):
                return function(*pos, **kwargs)
            synchronize()
            started = time.perf_counter()
            try:
                return function(*pos, **kwargs)
            finally:
                synchronize()
                details[label] += time.perf_counter() - started

        return wrapped

    original_slot = engine.run_downlink_slot

    def slot(*pos: Any, **kwargs: Any) -> None:
        nonlocal in_slot
        in_slot = True
        try:
            return original_slot(*pos, **kwargs)
        finally:
            in_slot = False

    from aerial_sls.channel.native.uma import NativeUMaModel

    if backend == "gpu3gpp":
        from aerial_sls.channel.gpu3gpp.channel import Gpu3gppChannel

        model_class = Gpu3gppChannel
    else:
        model_class = NativeUMaModel

    def parameter_phase(simulation: sls.Simulation, *_pos: Any, **_kwargs: Any) -> str:
        return "drop.params" if simulation.drop is None else "run.params"

    boundaries = [
        (sls.Scene, "drop_ues", "drop.geometry"),
        (
            sls.Simulation,
            "build_params",
            parameter_phase,
        ),
        (model_class, "gen_drop", "drop.channel"),
        (engine, "init_sim_state", "setup.state"),
        (engine, "_initialize_feedback", "setup.feedback"),
        (engine, "initialize_downlink_slots", "setup.slots"),
        (sim_runtime, "_run_cells", "slot.scheduler_cells"),
        (sim_runtime, "_collect_chunk_pass1", "slot.assembly"),
        (receive_batch, "_generate_due_feedback", "slot.csi"),
        (sim_runtime, "_batch_all_mmse", "slot.mmse"),
        (sim_runtime, "_apply_procs", "slot.phy"),
        (sim_runtime, "_advance_downlink_traffic", "slot.traffic"),
        (sim_runtime, "_make_slot_prefetch", "slot.prefetch"),
        (sim_runtime, "_slot_eligibility", "slot.eligibility"),
        (sim_runtime, "_slot_harq_update", "slot.harq"),
        (sim_runtime, "_slot_accumulate_sched_stats", "slot.statistics"),
        (sim_runtime, "_slot_accumulate_kpis", "slot.statistics"),
    ]
    with ExitStack() as stack:
        stack.enter_context(patch.object(engine, "run_downlink_slot", slot))
        for owner, name, key in boundaries:
            stack.enter_context(patch.object(owner, name, timed(getattr(owner, name), key)))
        stack.enter_context(
            patch.object(
                OLLA,
                "apply_feedback_batch",
                staticmethod(timed(OLLA.apply_feedback_batch, "slot.olla")),
            )
        )
        measured = profile_simulation(simulation, synchronize=synchronize)
    sample: _Sample = {"status": "ok", **measured._asdict(), "detail": dict(details)}
    _breakdown(sample)
    params = simulation.build_params()
    sample.update(
        {
            "scheduler_workers": sim_runtime._scheduler_thread_count(
                args.scheduler_threads,
                params.num_cells,
                getattr(sys, "_is_gil_enabled", lambda: True)(),
            ),
            "torch_threads": torch.get_num_threads(),
            "gil_enabled": getattr(sys, "_is_gil_enabled", lambda: True)(),
            "fft": params.size_fft,
            "bs_ports": params.num_tx,
            "ue_ports": params.num_rx,
            "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            "cuda_initialized": torch.cuda.is_initialized(),
        }
    )
    print(_PREFIX + json.dumps(sample), flush=True)


def _sample(
    args: argparse.Namespace, workload: str, arm: str, query_gpu_memory: Callable[[int], float]
) -> _Sample:
    command = [
        sys.executable,
        str(Path(__file__).with_name("bench_slot_breakdown.py")),
        "_placement-child",
        workload,
        arm,
        "--slots",
        str(args.slots),
        "--scheduler-threads",
        str(args.scheduler_threads),
        "--torch-threads",
        str(args.torch_threads),
    ]
    env = dict(os.environ)
    if arm == "native-cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    started = time.monotonic()
    process = subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env
    )
    peak = 0.0
    while True:
        try:
            stdout, stderr = process.communicate(timeout=0.25)
            break
        except subprocess.TimeoutExpired:
            peak = max(peak, query_gpu_memory(process.pid))
            if time.monotonic() - started > args.timeout_seconds:
                process.kill()
                stdout, stderr = process.communicate()
                return {
                    "status": "timeout",
                    "limit_seconds": args.timeout_seconds,
                    "stderr": stderr[-4000:],
                    "peak_gpu_mib": peak,
                }
    if process.returncode:
        return {
            "status": "error",
            "returncode": process.returncode,
            "stderr": stderr[-6000:],
            "stdout": stdout[-2000:],
            "peak_gpu_mib": peak,
        }
    for line in reversed(stdout.splitlines()):
        if line.startswith(_PREFIX):
            return {**json.loads(line.removeprefix(_PREFIX)), "peak_gpu_mib": peak}
    return {"status": "error", "stderr": "Worker returned no measurement", "stdout": stdout[-2000:]}


def _resume_environment(environment: dict[str, Any]) -> dict[str, Any]:
    identity = {
        key: environment.get(key)
        for key in (
            "commit",
            "harness_sha256",
            "hostname",
            "python",
            "torch",
            "cuda",
            "platform",
            "gpu",
            "cpu_affinity",
            "cuda_visible_devices",
            "cuda_device_order",
        )
    }
    cpu = {
        key.strip(): value.strip()
        for line in environment.get("lscpu", "").splitlines()
        if ":" in line
        for key, value in [line.split(":", 1)]
    }
    identity["cpu"] = {
        key: cpu.get(key)
        for key in (
            "Architecture",
            "CPU(s)",
            "On-line CPU(s) list",
            "Vendor ID",
            "Model name",
            "CPU family",
            "Model",
            "Stepping",
            "Thread(s) per core",
            "Core(s) per socket",
            "Socket(s)",
            "NUMA node(s)",
        )
    }
    identity["gpu_devices"] = [
        {key: row.get(key) for key in ("name", "driver_version", "memory.total [MiB]")}
        for row in csv.DictReader(
            io.StringIO(environment.get("gpu_preflight", "")), skipinitialspace=True
        )
    ]
    return identity


def _harness_sha256() -> str:
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for directory in ("benchmarks", "src"):
        for source in sorted((root / directory).rglob("*.py")):
            digest.update(source.relative_to(root).as_posix().encode() + b"\0")
            digest.update(hashlib.sha256(source.read_bytes()).digest())
    return digest.hexdigest()


def _run(args: argparse.Namespace, query_gpu_memory: Callable[[int], float]) -> None:
    if args.repeats < 1 or args.slots < 1 or args.torch_threads < 1 or args.scheduler_threads < 0:
        raise SystemExit(
            "repeats, slots, and torch threads must be positive; scheduler threads >= 0"
        )
    settings = {
        key: getattr(args, key)
        for key in ("slots", "scheduler_threads", "torch_threads", "timeout_seconds")
    }
    report: dict[str, Any] = {
        "settings": settings,
        "cases": {name: {**vars(case), "cells": case.cells} for name, case in _CASES.items()},
        "environment": {
            "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "python": sys.version,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "platform": platform.platform(),
            "hostname": platform.node(),
            "gpu": torch.cuda.get_device_name(),
            "cpu_affinity": sorted(os.sched_getaffinity(0)),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "cuda_device_order": os.environ.get("CUDA_DEVICE_ORDER"),
            "lscpu": subprocess.check_output(["lscpu"], text=True),
            "gpu_preflight": subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu",
                    "--format=csv",
                ],
                text=True,
            ),
            "measured_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "harness_sha256": _harness_sha256(),
        },
        "samples": [],
    }
    if args.resume and args.output.exists():
        saved = json.loads(args.output.read_text())
        if saved["settings"] != settings:
            raise SystemExit("Resume settings differ from saved measurements")
        current_environment = _resume_environment(report["environment"])
        saved_environment = _resume_environment(saved["environment"])
        changed = [
            key for key in current_environment if current_environment[key] != saved_environment[key]
        ]
        if changed:
            raise SystemExit(
                "Resume environment differs from saved measurements: " + ", ".join(changed)
            )
        report = saved
    for workload in args.workloads:
        for repeat in range(args.repeats):
            for offset in range(len(args.arms)):
                arm = args.arms[(offset + repeat) % len(args.arms)]
                if any(
                    s["workload"] == workload and s["arm"] == arm and s["repeat"] == repeat
                    for s in report["samples"]
                ):
                    continue
                print(
                    f"Measuring {workload}: {arm}, {repeat + 1}/{args.repeats}",
                    file=sys.stderr,
                    flush=True,
                )
                sample = _sample(args, workload, arm, query_gpu_memory)
                sample.update(workload=workload, arm=arm, repeat=repeat)
                report["samples"].append(sample)
                args.output.write_text(json.dumps(report, indent=2) + "\n")
                if sample["status"] == "ok":
                    complete = sample["gen_drop_seconds"] + sample["run_seconds"]
                    print(
                        f"  {complete:.2f} s complete; {sample['slots_seconds'] / args.slots:.3f} s/slot; "
                        f"{sample['peak_rss_mib'] / 1024:.2f} GiB host; "
                        f"{sample['peak_gpu_mib'] / 1024:.2f} GiB GPU",
                        file=sys.stderr,
                        flush=True,
                    )
                else:
                    print(
                        f"  {sample['status']}: {sample.get('stderr', '')[-700:]}",
                        file=sys.stderr,
                        flush=True,
                    )
    print(f"Saved {len(report['samples'])} samples to {args.output}", flush=True)
