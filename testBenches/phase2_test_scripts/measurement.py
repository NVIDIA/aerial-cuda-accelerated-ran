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

"""Phase 2 measurement driver for the standalone cuphy_ex_pusch_rx_multi_pipe example.

Two modes:
  --mode power  Run the binary while sampling GPU telemetry with nvidia-smi at
                10 ms (same query as testBenches/perf/measure/TDD/execute.py) and
                emit a ``*_power_graphs_avg_*.json`` in the exact schema consumed
                by the unchanged plot scripts testBenches/perf/power.py,
                memory_plot.py, temperature_plot.py.
  --mode nsys   Run the binary under ``nsys profile`` (low-overhead variant from
                testBenches/perf/measure/TDD/configure_debug.py) to produce a
                .nsys-rep for per-kernel latency extraction via
                testBenches/perf/nsys_analysis/nsys_parser.py.

In both modes the GPU state (graphics clock, power limit, persistence mode) is
saved, locked to the requested values, and restored afterwards — mirroring
testBenches/perf/measure.py.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path
from collections.abc import Callable
from typing import Optional, TypeVar

# Make testBenches/perf importable so we reuse the exact CSV parser the main
# bench uses (measure.TDD.parse_power). NOTE: we cannot `from measure import
# _nvsmi` — testBenches/perf contains BOTH measure.py and a measure/ package,
# and the package shadows the module. The two small helpers below are therefore
# ported verbatim from testBenches/perf/measure.py.
PERF_DIR = Path(__file__).resolve().parents[1] / "perf"
sys.path.insert(0, str(PERF_DIR))

from measure.TDD.parse_power import parse_power  # noqa: E402

T = TypeVar("T")

SUDO_PREFIX: list[str] = [] if os.geteuid() == 0 else ["sudo"]

# Same regex as cuPHY/util/pusch_perf_collect.py — scrapes the pipeline average
# latency the example prints on stdout (older output format).
LATENCY_RE = re.compile(r"PuschRx Pipeline\[(\d+)\]: Metric - Average execution time: (.+) usec")

# Newer output format: per-slot totals from CUDA events / wall clock, e.g.
# "PuschRx Pipeline[00]: Total time usec GPU (CUDA event) 295.8188 CPU (wall clock) 31.4459"
TOTAL_RE = re.compile(r"PuschRx Pipeline\[(\d+)\]: Total time usec "
                      r"GPU \(CUDA event\) ([\d.]+) CPU \(wall clock\) ([\d.]+)")

# Same query fields/order as testBenches/perf/measure/TDD/execute.py so the
# resulting rows match the plot scripts' index contract:
# 0 sm_clock, 1 mem_clock, 2 power, 3 mem_used, 4 gpu_util, 5 mem_util, 6 temperature
SAMPLER_QUERY = ("clocks.sm,clocks.mem,power.draw,memory.used,"
                 "utilization.gpu,utilization.memory,temperature.gpu")


def _nvsmi(extra_args: list[str]) -> None:
    """Run an nvidia-smi state-change command, raising on non-zero exit.

    Ported from testBenches/perf/measure.py (importing it is blocked by the
    measure/ package shadowing measure.py).
    """
    subprocess.run([*SUDO_PREFIX, "nvidia-smi", *extra_args], check=True)


def parse_field(val: str, convert: Callable[[str], T]) -> Optional[T]:
    """Parse a single CSV field returned by nvidia-smi --format=csv.

    "N/A" and empty cells map to None; otherwise the first whitespace-delimited
    token is converted (strips trailing units like "MHz" or "W"). Ported from
    testBenches/perf/measure.py.
    """
    if val in {"N/A", ""}:
        return None
    return convert(val.split()[0])


def query_gpu_name(gpu: int) -> str:
    """Return the GPU product name (used for testConfig.gpuName and GH200 detection)."""
    result = subprocess.run(
        ["nvidia-smi", "-i", str(gpu), "--query-gpu=name", "--format=csv,noheader"],
        capture_output=True, encoding="utf-8", check=True,
    )
    return result.stdout.strip()


def save_gpu_state(gpu: int) -> dict:
    """Capture current graphics clock, power limit and persistence mode.

    Mirrors the save block of testBenches/perf/measure.py: unreadable (N/A)
    values become None and are left untouched by apply/restore.
    """
    result = subprocess.run(
        ["nvidia-smi", "-i", str(gpu),
         "--query-gpu=clocks.current.graphics,power.limit,persistence_mode",
         "--format=csv,noheader"],
        capture_output=True, encoding="utf-8", check=False,
    )
    fields = [f.strip().strip("[]") for f in result.stdout.strip().split(",")]
    if result.returncode != 0 or len(fields) < 3:
        raise RuntimeError(f"Failed to query GPU state with nvidia-smi: {result.stderr.strip()}")
    return {
        "clockFreq": parse_field(fields[0], int),
        "powerLimit": parse_field(fields[1], float),
        "persistMode": parse_field(fields[2], str),
    }


def apply_gpu_state(gpu: int, freq: int, power: Optional[float], saved: dict, is_gh200: bool) -> None:
    """Lock clocks / power limit / persistence mode, mirroring measure.py.

    Only changes a setting when its original value is known (not N/A) and
    differs from the requested one, so restore_gpu_state can undo symmetrically.
    Each step is independently guarded so one failure doesn't block the rest.
    """
    if saved["clockFreq"] is not None and saved["clockFreq"] != freq:
        lgc_args = ["-i", str(gpu), "-lgc", str(freq)]
        if is_gh200:
            lgc_args.append("--mode=1")
        with suppress(subprocess.CalledProcessError):
            _nvsmi(lgc_args)

    if power is not None and saved["powerLimit"] is not None and saved["powerLimit"] != power:
        with suppress(subprocess.CalledProcessError):
            _nvsmi(["-i", str(gpu), "-pl", str(power)])

    if saved["persistMode"] == "Disabled":
        with suppress(subprocess.CalledProcessError):
            _nvsmi(["-i", str(gpu), "-pm", "1"])


def restore_gpu_state(gpu: int, freq: int, power: Optional[float], saved: dict, is_gh200: bool) -> None:
    """Restore GPU state; each step independently guarded so one failure doesn't block the rest."""
    if saved["clockFreq"] is not None and saved["clockFreq"] != freq:
        lgc_args = ["-i", str(gpu), "-lgc", str(saved["clockFreq"])]
        if is_gh200:
            lgc_args.append("--mode=1")
        with suppress(subprocess.CalledProcessError):
            _nvsmi(lgc_args)

    if power is not None and saved["powerLimit"] is not None and saved["powerLimit"] != power:
        with suppress(subprocess.CalledProcessError):
            _nvsmi(["-i", str(gpu), "-pl", str(saved["powerLimit"])])

    if saved["persistMode"] == "Disabled":
        with suppress(subprocess.CalledProcessError):
            _nvsmi(["-i", str(gpu), "-pm", "0"])


def start_sampler(gpu: int, out_path: str):
    """Start the background nvidia-smi telemetry sampler (10 ms period, CSV).

    Same command as testBenches/perf/measure/TDD/execute.py; output is later fed
    through measure.TDD.parse_power.parse_power.
    """
    ofile = open(out_path, "w")
    try:
        proc = subprocess.Popen(
            ["nvidia-smi", "-i", str(gpu),
             f"--query-gpu={SAMPLER_QUERY}",
             "-lms", "10", "--format=csv"],
            stdout=ofile,
        )
    except (OSError, subprocess.SubprocessError):
        ofile.close()
        raise
    return proc, ofile


def stop_sampler(proc, ofile) -> None:
    """Stop the sampler, preferring terminate (flushes output) over kill."""
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    ofile.close()


def run_binary(args, iterations: int, log_path: str, prefix: Optional[list[str]] = None) -> dict:
    """Run cuphy_ex_pusch_rx_multi_pipe (optionally under a profiler prefix).

    Streams combined stdout+stderr to both the console and ``log_path``, then
    scrapes the per-pipeline latency metric lines (both output formats: the
    "Average execution time" line and the "Total time usec GPU/CPU" line).
    Returns {pipeline_id: {"avg_exec_usec"|"gpu_total_usec"|"cpu_total_usec": value}}.
    """
    cmd = [*(prefix or []),
           args.binary, "-i", args.tv, "-g", str(args.gpu),
           "-m", str(args.proc_mode), "-r", str(iterations),
           *args.binary_args]
    print("+ " + " ".join(cmd), flush=True)

    latencies = {}
    with open(log_path, "w") as log:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                encoding="utf-8", errors="replace")
        assert proc.stdout is not None
        for line in proc.stdout:
            log.write(line)
            sys.stdout.write(line)
            m = LATENCY_RE.search(line)
            if m:
                latencies.setdefault(int(m.group(1)), {})["avg_exec_usec"] = float(m.group(2))
            m = TOTAL_RE.search(line)
            if m:
                entry = latencies.setdefault(int(m.group(1)), {})
                entry["gpu_total_usec"] = float(m.group(2))
                entry["cpu_total_usec"] = float(m.group(3))
        proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"{os.path.basename(args.binary)} exited with code {proc.returncode}")
    return latencies


def write_power_json(out_path: str, samples: list[list[str]], gpu_name: str, args) -> None:
    """Emit the *_power_graphs_avg_*.json in the schema the perf plot scripts consume.

    Contract (see testBenches/perf/power.py / memory_plot.py / temperature_plot.py):
    top-level "testConfig" with at least gpuName + sweeps, plus one key per cell
    count (zero-padded) mapping to the raw list of 7-string sample rows. Extra
    testConfig keys are ignored by the plot scripts.
    """
    data = {
        "testConfig": {
            "gpuName": gpu_name,
            "sweeps": args.iterations,   # legend label only; iteration count is the Phase 2 analogue
            "phase": 2,
            "freq": args.freq,
            "power": args.power,
            "tv": os.path.basename(args.tv),
            "binary": os.path.basename(args.binary),
        },
        str(args.cells).zfill(2): samples,
    }
    with open(out_path, "w") as ofile:
        json.dump(data, ofile, indent=2)
    print(f"Wrote {len(samples)} telemetry samples to {out_path}")


def run_power_mode(args, gpu_name: str) -> None:
    """Power/GPU measurement: sampler + binary run + JSON conversion."""
    sampler_out = args.sampler_output
    proc, ofile = start_sampler(args.gpu, sampler_out)
    try:
        time.sleep(0.2)  # small pad so the trace starts before the binary
        latencies = run_binary(args, args.iterations, args.binary_log)
    finally:
        stop_sampler(proc, ofile)

    with open(sampler_out) as ifile:
        samples = parse_power(ifile.readlines())
    if not samples:
        raise RuntimeError(f"No telemetry samples parsed from {sampler_out}")
    write_power_json(args.output, samples, gpu_name, args)

    summary = {
        "tv": os.path.basename(args.tv),
        "iterations": args.iterations,
        "gpuName": gpu_name,
        "pipeline_latency_usec": latencies,
    }
    with open(args.summary_output, "w") as ofile:
        json.dump(summary, ofile, indent=2)
    print(f"Pipeline latency metrics [usec]: {latencies or 'not reported'}")


def run_nsys_mode(args) -> None:
    """Per-kernel latency capture: run the binary under low-overhead nsys profiling.

    Command shape follows the nsys_simple variant in
    testBenches/perf/measure/TDD/configure_debug.py, plus --cuda-graph-trace
    node so graph-launched kernels appear as individual CUPTI kernel rows for
    nsys_parser.py.

    Both stream mode (--proc-mode 0) and graph mode (--proc-mode 1) are
    supported: --cuda-graph-trace node causes nsys to expand CUDA graph nodes
    so CUPTI captures individual kernel launches in both modes.
    """
    nsys_path = shutil.which(args.nsys_bin) or args.nsys_bin
    sudo_prefix = [] if os.geteuid() == 0 else ["sudo", "-E"]
    prefix = [*sudo_prefix, nsys_path, "profile", "-o", args.nsys_output,
               "--force-overwrite", "true",
               "-s", "none", "--cpuctxsw=none", "--cuda-event-trace=false",
               "-t", "cuda", "--cuda-graph-trace", "node"]
    run_binary(args, args.iterations, args.binary_log, prefix=prefix)
    rep = args.nsys_output if args.nsys_output.endswith(".nsys-rep") else args.nsys_output + ".nsys-rep"
    if not os.path.exists(rep):
        raise RuntimeError(f"nsys did not produce {rep}")
    print(f"nsys report written to {rep}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["power", "nsys"], required=True,
                        help="power: nvidia-smi telemetry run; nsys: per-kernel profiling run")
    parser.add_argument("--binary", required=True, help="path to cuphy_ex_pusch_rx_multi_pipe")
    parser.add_argument("--tv", required=True, help="input test vector (.h5)")
    parser.add_argument("--gpu", type=int, default=0, help="GPU index (default: 0)")
    parser.add_argument("--freq", type=int, required=True, help="graphics clock to lock [MHz]")
    parser.add_argument("--power", type=float, default=None,
                        help="power limit [W]; omit to leave the limit untouched")
    parser.add_argument("--iterations", type=int, required=True,
                        help="binary -r iteration count for this run")
    parser.add_argument("--proc-mode", type=int, default=1, dest="proc_mode",
                        help="binary -m processing mode (default: 1 = graphs)")
    parser.add_argument("binary_args", nargs="*", default=[],
                        help="extra flags forwarded verbatim to the binary "
                             "(place after a -- separator, e.g. -- -t cuPHY/config/ml_chest_config.yaml -H 4)")
    parser.add_argument("--cells", type=int, default=1,
                        help="cell count key for the power JSON (default: 1)")
    parser.add_argument("--output", default="p2_power_graphs_avg_PUSCH.json",
                        help="[power] output JSON path")
    parser.add_argument("--sampler-output", default="power.txt", dest="sampler_output",
                        help="[power] raw nvidia-smi CSV capture path")
    parser.add_argument("--summary-output", default="p2_summary.json", dest="summary_output",
                        help="[power] pipeline-latency summary JSON path")
    parser.add_argument("--binary-log", default="binary_stdout.log", dest="binary_log",
                        help="binary stdout+stderr capture path")
    parser.add_argument("--nsys-output", default="p2_profile", dest="nsys_output",
                        help="[nsys] nsys -o output basename (.nsys-rep is appended by nsys)")
    parser.add_argument("--nsys-bin", default="nsys", dest="nsys_bin",
                        help="[nsys] nsys executable (default: nsys)")
    args = parser.parse_args()

    for path, what in ((args.binary, "binary"), (args.tv, "test vector")):
        if not os.path.isfile(path):
            parser.error(f"{what} not found: {path}")

    gpu_name = query_gpu_name(args.gpu)
    is_gh200 = "GH200" in gpu_name
    print(f"GPU {args.gpu}: {gpu_name} (GH200 mode: {is_gh200})")

    saved = save_gpu_state(args.gpu)
    print(f"Saved GPU state: {saved}")
    try:
        apply_gpu_state(args.gpu, args.freq, args.power, saved, is_gh200)
        if args.mode == "power":
            run_power_mode(args, gpu_name)
        else:
            run_nsys_mode(args)
    finally:
        restore_gpu_state(args.gpu, args.freq, args.power, saved, is_gh200)
        print("GPU state restored")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
