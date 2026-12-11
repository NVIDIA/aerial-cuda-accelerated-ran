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

"""Profile the reference simulation, scaling sweeps, and matched CPU/CUDA placement."""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import subprocess
import sys
import time
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path
from typing import NamedTuple
from unittest.mock import patch

import torch

import aerial_sls as sls
import aerial_sls.sim as sim_runtime
from aerial_sls import engine

SCALING_JSON = "SCALING_JSON "


class ProfileRow(NamedTuple):
    """One exclusive row in the nested timing report."""

    label: str
    seconds: float
    parent_seconds: float | None
    depth: int


class ScalingCase(NamedTuple):
    """One value in a one-factor-at-a-time scaling sweep."""

    axis: str
    value: str
    label: str
    derived: str


@dataclass(frozen=True)
class ScalingMeasurement:
    """Median timings and GPU memory for one scaling case."""

    case: ScalingCase
    repeats: int
    complete_seconds: float
    gen_drop_seconds: float
    active_slot_seconds: float
    scheduler_seconds: float
    channel_seconds: float
    receiver_seconds: float
    gpu_memory_mb: float


class ProfileResult(NamedTuple):
    """Measured phases for one complete simulation run."""

    gen_drop_seconds: float
    run_seconds: float
    setup_seconds: float
    slots_seconds: float
    scheduler_seconds: float
    receive_seconds: float
    channel_seconds: float
    finalization_seconds: float
    num_slots: int

    def rows(self) -> list[ProfileRow]:
        """Return exclusive timings with their immediate parent totals."""
        total = self.gen_drop_seconds + self.run_seconds
        receiver = self.receive_seconds - self.channel_seconds
        slot_other = self.slots_seconds - self.scheduler_seconds - self.receive_seconds
        if receiver < 0:
            raise ValueError("channel generation exceeds receiver timing")
        if slot_other < 0:
            raise ValueError("slot components exceed total slot timing")
        return [
            ProfileRow("Complete run", total, None, 0),
            ProfileRow("gen_drop()", self.gen_drop_seconds, total, 1),
            ProfileRow("run()", self.run_seconds, total, 1),
            ProfileRow("Initialization and CSI warm-up", self.setup_seconds, self.run_seconds, 2),
            ProfileRow(f"All {self.num_slots} slots", self.slots_seconds, self.run_seconds, 2),
            ProfileRow("Scheduler", self.scheduler_seconds, self.slots_seconds, 3),
            ProfileRow("Channel generation", self.channel_seconds, self.slots_seconds, 3),
            ProfileRow("Receiver and CSI processing", receiver, self.slots_seconds, 3),
            ProfileRow("Remaining slot orchestration", slot_other, self.slots_seconds, 3),
            ProfileRow("Finalization and results", self.finalization_seconds, self.run_seconds, 2),
        ]


def build_reference_simulation(*, runtime: sls.RuntimeContext | None = None) -> sls.Simulation:
    """Build the fixed 21-cell, 210-UE PRBG reference simulation.

    Args:
        runtime: Tensor device and precision; defaults to CPU float32.

    Returns:
        Simulation configured for the fixed reference scenario.
    """
    return sls.Simulation(
        scene=sls.Scene(num_tiers=1, num_ues_cell=10),
        runtime=runtime or sls.RuntimeContext(device="cpu"),
        channel=sls.Channel(backend="gpu3gpp", model="UMa", freq_granularity="prbg"),
        phy=sls.Phy(bandwidth_mhz=100),
        harq=sls.Harq(mode="off"),
        csi=sls.Csi(type="csirs", availability_rate_ms=10.0),
        scheduler=sls.Scheduler(algorithm="greedy", num_threads=0),
        traffic=sls.Traffic(model="full_buffer"),
        sim=sls.SimConfig(duplex="FDD", direction="dl", num_slots=10, seed=0),
    )


_SCALING_CASES = {
    "frequency": (
        ScalingCase("frequency", "subcarrier", "Subcarrier", "4096 channel bins"),
        ScalingCase("frequency", "prb", "PRB", "272 channel bins"),
        ScalingCase("frequency", "prbg", "PRBG", "17 channel bins"),
    ),
    "bandwidth": (
        ScalingCase("bandwidth", "20", "20 MHz", "48 scheduled RBs / 3 allocations"),
        ScalingCase("bandwidth", "50", "50 MHz", "128 scheduled RBs / 8 allocations"),
        ScalingCase("bandwidth", "100", "100 MHz", "272 scheduled RBs / 17 allocations"),
    ),
    "bs_ports": (
        ScalingCase("bs_ports", "16", "16 BS ports", "12×8 panel / 6×2 subarray"),
        ScalingCase("bs_ports", "32", "32 BS ports", "12×8 panel / 3×2 subarray"),
        ScalingCase("bs_ports", "64", "64 BS ports", "12×8 panel / 3×1 subarray"),
    ),
    "ue_ports": (
        ScalingCase("ue_ports", "2", "2 UE ports", "1×1 dual-polarized UE array"),
        ScalingCase("ue_ports", "4", "4 UE ports", "1×2 dual-polarized UE array"),
        ScalingCase("ue_ports", "8", "8 UE ports", "2×2 dual-polarized UE array"),
    ),
    "ue_density": (
        ScalingCase("ue_density", "5", "5 UEs/cell", "105 total UEs"),
        ScalingCase("ue_density", "10", "10 UEs/cell", "210 total UEs"),
        ScalingCase("ue_density", "20", "20 UEs/cell", "420 total UEs"),
    ),
    "topology": (
        ScalingCase("topology", "3", "3 cells", "30 total UEs"),
        ScalingCase("topology", "21", "21 cells", "210 total UEs"),
        ScalingCase("topology", "57", "57 cells", "570 total UEs"),
    ),
    "run_length": (
        ScalingCase("run_length", "1", "1 slot", "1 active slot"),
        ScalingCase("run_length", "10", "10 slots", "10 active slots"),
        ScalingCase("run_length", "100", "100 slots", "100 active slots"),
    ),
    "receiver_threads": tuple(
        ScalingCase(
            "receiver_threads",
            str(workers),
            "Automatic" if workers == 0 else f"{workers} workers",
            "3 workers without the GIL / 1 with the GIL"
            if workers == 0
            else "Explicit receiver pool",
        )
        for workers in (0, 1, 3, 6, 8)
    ),
}

_REFERENCE_VALUES = {
    "frequency": "prbg",
    "bandwidth": "100",
    "bs_ports": "64",
    "ue_ports": "4",
    "ue_density": "10",
    "topology": "21",
    "run_length": "10",
    "receiver_threads": "0",
}


def scaling_cases(axis: str) -> tuple[ScalingCase, ...]:
    """Return the ordered cases for one documented scaling axis."""
    try:
        return _SCALING_CASES[axis]
    except KeyError as exc:
        raise ValueError(f"unknown scaling axis {axis!r}") from exc


def build_scaling_simulation(
    case: ScalingCase, *, runtime: sls.RuntimeContext | None = None
) -> sls.Simulation:
    """Build the reference simulation with exactly one scaling override.

    Args:
        case: Scaling axis and value to apply to the reference configuration.
        runtime: Tensor device and precision; defaults to CPU float32.

    Returns:
        Simulation configured for the selected scaling case.

    Raises:
        ValueError: If the scaling axis is unsupported.
    """
    simulation = build_reference_simulation(runtime=runtime)
    value = int(case.value) if case.value.isdigit() else case.value
    if case.axis == "frequency":
        simulation.channel = replace(simulation.channel, freq_granularity=value)
    elif case.axis == "bandwidth":
        simulation.phy = replace(simulation.phy, bandwidth_mhz=value)
    elif case.axis == "bs_ports":
        subarray = {16: (6, 2), 32: (3, 2), 64: (3, 1)}[value]
        simulation.scene = replace(simulation.scene, bs_subarray=subarray)
    elif case.axis == "ue_ports":
        ue_ant = {2: (1, 1), 4: (1, 2), 8: (2, 2)}[value]
        simulation.scene = replace(simulation.scene, ue_ant=ue_ant)
    elif case.axis == "ue_density":
        simulation.scene = replace(simulation.scene, num_ues_cell=value)
    elif case.axis == "topology":
        tiers = {3: 0, 21: 1, 57: 2}[value]
        simulation.scene = replace(simulation.scene, num_tiers=tiers)
    elif case.axis == "run_length":
        simulation.sim = replace(simulation.sim, num_slots=value)
    elif case.axis == "receiver_threads":
        simulation.phy = replace(simulation.phy, receiver_num_threads=value)
    else:
        raise ValueError(f"unknown scaling axis {case.axis!r}")
    return simulation


def aggregate_scaling_samples(
    case: ScalingCase, samples: list[tuple[ProfileResult, float]]
) -> ScalingMeasurement:
    """Reduce cold-process samples to one median measurement."""
    if not samples:
        raise ValueError("at least one scaling sample is required")

    def median(values):
        return float(statistics.median(values))

    results = [result for result, _ in samples]
    return ScalingMeasurement(
        case=case,
        repeats=len(samples),
        complete_seconds=median(result.gen_drop_seconds + result.run_seconds for result in results),
        gen_drop_seconds=median(result.gen_drop_seconds for result in results),
        active_slot_seconds=median(result.slots_seconds / result.num_slots for result in results),
        scheduler_seconds=median(result.scheduler_seconds / result.num_slots for result in results),
        channel_seconds=median(result.channel_seconds / result.num_slots for result in results),
        receiver_seconds=median(
            (result.receive_seconds - result.channel_seconds) / result.num_slots
            for result in results
        ),
        gpu_memory_mb=median(memory_mb for _, memory_mb in samples),
    )


def format_scaling_report(axis: str, measurements: list[ScalingMeasurement]) -> str:
    """Render one scaling axis as a Markdown table."""
    reference_value = _REFERENCE_VALUES[axis]
    reference = next(
        measurement for measurement in measurements if measurement.case.value == reference_value
    )
    lines = [
        (
            "| Value | Derived scale | Complete run | `gen_drop()` | Active slot | "
            "Scheduler | Channel | Receiver / CSI | GPU memory | Slot vs reference |"
        ),
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for measurement in measurements:
        relative = measurement.active_slot_seconds / reference.active_slot_seconds
        lines.append(
            f"| {measurement.case.label} | {measurement.case.derived} | "
            f"{measurement.complete_seconds:.2f} s | {measurement.gen_drop_seconds:.2f} s | "
            f"{measurement.active_slot_seconds:.2f} s | {measurement.scheduler_seconds:.2f} s | "
            f"{measurement.channel_seconds:.2f} s | {measurement.receiver_seconds:.2f} s | "
            f"{measurement.gpu_memory_mb / 1024.0:.2f} GiB | {relative:.2f}× |"
        )
    return "\n".join(lines)


def parse_gpu_memory_mb(output: str, *, pid: int) -> float:
    """Sum nvidia-smi compute memory rows belonging to ``pid``."""
    total = 0.0
    for line in output.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 2:
            continue
        try:
            row_pid = int(fields[0])
            memory_mb = float(fields[1])
        except ValueError:
            continue
        if row_pid == pid:
            total += memory_mb
    return total


def encode_profile_result(result: ProfileResult) -> str:
    """Serialize a child profile for its parent process."""
    return json.dumps(result._asdict(), sort_keys=True)


def parse_scaling_child_output(output: str) -> ProfileResult:
    """Extract a profile result from scaling-child stdout."""
    for line in reversed(output.splitlines()):
        if line.startswith(SCALING_JSON):
            return ProfileResult(**json.loads(line.removeprefix(SCALING_JSON)))
    raise ValueError("scaling child did not emit a profile result")


def _query_process_gpu_memory_mb(pid: int) -> float:
    completed = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    return parse_gpu_memory_mb(completed.stdout, pid=pid)


def _sample_scaling_case(case: ScalingCase) -> tuple[ProfileResult, float]:
    process = subprocess.Popen(
        [sys.executable, __file__, "_scaling-child", case.axis, case.value],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    peak_gpu_mb = 0.0
    while process.poll() is None:
        peak_gpu_mb = max(peak_gpu_mb, _query_process_gpu_memory_mb(process.pid))
        time.sleep(0.1)
    stdout, stderr = process.communicate()
    if process.returncode:
        raise RuntimeError(
            f"scaling child failed for {case.axis}={case.value}:\n{stderr or stdout}"
        )
    return parse_scaling_child_output(stdout), peak_gpu_mb


def collect_scaling_axis(
    axis: str,
    *,
    repeats: int,
    sample_case: Callable[[ScalingCase], tuple[ProfileResult, float]] = _sample_scaling_case,
) -> list[ScalingMeasurement]:
    """Run and aggregate every case for one scaling axis."""
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    measurements = []
    for case in scaling_cases(axis):
        samples = []
        for repeat in range(repeats):
            print(
                f"Measuring {axis}={case.value} ({repeat + 1}/{repeats})...",
                file=sys.stderr,
                flush=True,
            )
            samples.append(sample_case(case))
        measurements.append(aggregate_scaling_samples(case, samples))
    return measurements


def parse_args(argv: list[str] | None = None):
    """Parse scaling, placement, and diagnostic commands without changing the default run.

    Args:
        argv: Command-line arguments, or None to read the process arguments.

    Returns:
        argparse.Namespace: Selected command and its measurement settings.

    Raises:
        SystemExit: If argparse rejects the arguments or displays help.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command")
    scaling = commands.add_parser("scaling", help="run one documented scaling axis")
    scaling.add_argument("axis", choices=tuple(_SCALING_CASES))
    scaling.add_argument("--repeats", type=int, default=3)
    child = commands.add_parser("_scaling-child", help="internal scaling worker")
    child.add_argument("axis", choices=tuple(_SCALING_CASES))
    child.add_argument("value")
    placement = commands.add_parser("placement", help="compare UMa backends and CPU/CUDA placement")
    placement.add_argument("--repeats", type=int, default=3)
    placement.add_argument("--output", type=Path, default=Path("placement.json"))
    placement.add_argument(
        "--workloads",
        nargs="+",
        choices=("small", "dense", "multicell", "large"),
        default=["small", "dense", "multicell", "large"],
    )
    placement.add_argument(
        "--arms",
        nargs="+",
        choices=("native-cpu", "native-cuda", "gpu3gpp-cpu", "gpu3gpp-cuda"),
        default=["native-cpu", "native-cuda", "gpu3gpp-cpu", "gpu3gpp-cuda"],
    )
    placement.add_argument("--timeout-seconds", type=float, default=900.0)
    placement.add_argument("--resume", action="store_true")
    receiver = commands.add_parser("receiver-check", help="check matched receiver frequency paths")
    receiver.add_argument("granularity", choices=("subcarrier", "prbg"))
    receiver.add_argument("--output", type=Path, required=True)
    child = commands.add_parser("_placement-child", help="internal placement worker")
    child.add_argument("workload", choices=("small", "dense", "multicell", "large"))
    child.add_argument("arm", choices=("native-cpu", "native-cuda", "gpu3gpp-cpu", "gpu3gpp-cuda"))
    for command in (placement, child):
        command.add_argument("--slots", type=int, default=5)
        command.add_argument("--scheduler-threads", type=int, default=21)
        command.add_argument("--torch-threads", type=int, default=1)
    return parser.parse_args(argv)


def effective_scheduler_threads(simulation, *, gil_enabled: bool | None = None) -> int:
    """Return the scheduler worker count selected for a simulation."""
    if gil_enabled is None:
        gil_enabled = getattr(sys, "_is_gil_enabled", lambda: True)()
    return sim_runtime._scheduler_thread_count(
        simulation.scheduler.num_threads, simulation.scene.num_cells, gil_enabled
    )


@dataclass(slots=True)
class _TimingProbe:
    """Synchronized wrappers around the run-time component boundaries."""

    synchronize: Callable[[], None]
    clock: Callable[[], float]
    original_slot: Callable
    original_schedule: Callable
    original_receive: Callable
    original_chunks: Callable
    first_slot_started: float | None = None
    last_slot_finished: float | None = None
    scheduler_seconds: float = 0.0
    receive_seconds: float = 0.0
    channel_seconds: float = 0.0
    receive_active: bool = False

    def _now(self) -> float:
        self.synchronize()
        return self.clock()

    def _timed_schedule(self, *args, **kwargs):
        started = self._now()
        try:
            return self.original_schedule(*args, **kwargs)
        finally:
            self.scheduler_seconds += self._now() - started

    def _timed_receive(self, *args, **kwargs):
        started = self._now()
        self.receive_active = True
        try:
            return self.original_receive(*args, **kwargs)
        finally:
            self.receive_active = False
            self.receive_seconds += self._now() - started

    def _timed_chunks(self, *args, **kwargs):
        chunks = iter(self.original_chunks(*args, **kwargs))
        while True:
            started = self._now() if self.receive_active else 0.0
            try:
                item = next(chunks)
            except StopIteration:
                if self.receive_active:
                    self.channel_seconds += self._now() - started
                return
            if self.receive_active:
                self.channel_seconds += self._now() - started
            yield item

    def _timed_slot(self, *args, **kwargs):
        started = self._now()
        if self.first_slot_started is None:
            self.first_slot_started = started
        try:
            return self.original_slot(*args, **kwargs)
        finally:
            self.last_slot_finished = self._now()

    def _result(
        self,
        *,
        gen_drop_seconds: float,
        run_started: float,
        run_finished: float,
        num_slots: int,
    ) -> ProfileResult:
        if self.first_slot_started is None or self.last_slot_finished is None:
            raise RuntimeError("the reference run did not execute a downlink slot")
        return ProfileResult(
            gen_drop_seconds=gen_drop_seconds,
            run_seconds=run_finished - run_started,
            setup_seconds=self.first_slot_started - run_started,
            slots_seconds=self.last_slot_finished - self.first_slot_started,
            scheduler_seconds=self.scheduler_seconds,
            receive_seconds=self.receive_seconds,
            channel_seconds=self.channel_seconds,
            finalization_seconds=run_finished - self.last_slot_finished,
            num_slots=num_slots,
        )


def profile_simulation(
    simulation,
    *,
    synchronize: Callable[[], None] = torch.cuda.synchronize,
    clock: Callable[[], float] = time.perf_counter,
) -> ProfileResult:
    """Measure a simulation and its exclusive run-time components."""

    def now() -> float:
        synchronize()
        return clock()

    started = now()
    simulation.gen_drop(seed=simulation.sim.seed, verbose=False)
    gen_drop_seconds = now() - started

    channel_model = simulation._channel_model
    if channel_model is None:
        raise RuntimeError("gen_drop() did not create a channel model")

    probe = _TimingProbe(
        synchronize=synchronize,
        clock=clock,
        original_slot=engine.run_downlink_slot,
        original_schedule=sim_runtime._slot_schedule,
        original_receive=sim_runtime._slot_receive,
        original_chunks=channel_model.gen_slot_chunks,
    )

    with ExitStack() as stack:
        stack.enter_context(patch.object(engine, "run_downlink_slot", probe._timed_slot))
        stack.enter_context(patch.object(sim_runtime, "_slot_schedule", probe._timed_schedule))
        stack.enter_context(patch.object(sim_runtime, "_slot_receive", probe._timed_receive))
        stack.enter_context(patch.object(channel_model, "gen_slot_chunks", probe._timed_chunks))
        run_started = now()
        simulation.run(num_slots=simulation.sim.num_slots, verbose=False)
        run_finished = now()

    return probe._result(
        gen_drop_seconds=gen_drop_seconds,
        run_started=run_started,
        run_finished=run_finished,
        num_slots=simulation.sim.num_slots,
    )


def format_report(result: ProfileResult) -> str:
    """Render a Markdown table whose percentages use the immediate parent."""
    lines = ["| Component | Time | Share of parent |", "|---|---:|---:|"]
    for row in result.rows():
        indent = "&nbsp;&nbsp;" * row.depth
        if row.parent_seconds is None:
            lines.append(f"| **{row.label}** | **{row.seconds:.2f} s** | — |")
            continue
        share = 100.0 * row.seconds / row.parent_seconds
        lines.append(f"| {indent}{row.label} | {row.seconds:.2f} s | {share:.1f}% |")
    seconds_per_slot = result.slots_seconds / result.num_slots
    lines.extend(
        [
            "",
            (
                f"Mean active-slot time: **{seconds_per_slot:.2f} s/slot** "
                f"({result.slots_seconds:.2f} s across {result.num_slots} active slots)."
            ),
        ]
    )
    return "\n".join(lines)


def _run_reference_profile(runtime: sls.RuntimeContext) -> None:
    """Print the fixed documented reference profile."""
    from aerial_sls.phy.parameters import _tbs_tables

    reference = build_reference_simulation(runtime=runtime)
    measured = profile_simulation(reference)
    scheduler_threads = effective_scheduler_threads(reference)
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    report = "\n".join(
        [
            ("Reference profile: 21 cells, 10 UEs/cell, gpu3gpp UMa PRBG, CSI-RS, 10 FDD DL slots"),
            f"Commit: {commit}",
            f"GPU: {torch.cuda.get_device_name()}",
            f"Python: {platform.python_version()}",
            f"PyTorch: {torch.__version__}",
            f"CUDA runtime: {torch.version.cuda}",
            f"Scheduler threads: {scheduler_threads}",
            f"TBS sizing cache: {_tbs_tables.cache_parameters()['maxsize']} entries",
            "",
            format_report(measured),
        ]
    )
    sys.stdout.write(f"{report}\n")


def _run_scaling_child(axis: str, value: str, runtime: sls.RuntimeContext) -> None:
    case = next(case for case in scaling_cases(axis) if case.value == value)
    result = profile_simulation(build_scaling_simulation(case, runtime=runtime))
    sys.stdout.write(f"{SCALING_JSON}{encode_profile_result(result)}\n")


def main(argv: list[str] | None = None) -> None:
    """Run a reference profile, sweep, placement comparison, or receiver diagnostic.

    Args:
        argv: Command-line arguments, or None to read the process arguments.

    Returns:
        None. Prints measurements and, for placement sweeps, saves JSON samples.

    Raises:
        SystemExit: If arguments are invalid or a required CUDA GPU is unavailable.
    """
    args = parse_args(argv)
    if args.command == "_placement-child":
        from _placement import _run_child

        _run_child(args, profile_simulation)
        return
    if not torch.cuda.is_available():
        raise SystemExit("This reference profile requires a CUDA GPU.")

    runtime = sls.RuntimeContext(device="cuda")
    if args.command == "placement":
        from _placement import _run

        _run(args, _query_process_gpu_memory_mb)
    elif args.command == "receiver-check":
        from _receiver_check import _run

        _run(args, profile_simulation)
    elif args.command == "_scaling-child":
        _run_scaling_child(args.axis, args.value, runtime)
    elif args.command == "scaling":
        measurements = collect_scaling_axis(args.axis, repeats=args.repeats)
        sys.stdout.write(
            f"Scaling axis: {args.axis} ({args.repeats} cold runs per value)\n\n"
            f"{format_scaling_report(args.axis, measurements)}\n"
        )
    else:
        _run_reference_profile(runtime)


if __name__ == "__main__":
    main()
