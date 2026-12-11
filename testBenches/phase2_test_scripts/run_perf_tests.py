#!/usr/bin/env python3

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

"""Phase 2 perf test orchestrator for the standalone cuphy_ex_pusch_rx_multi_pipe example.

Runs two measurements and groups all artifacts under:
  testBenches/phase2_test_scripts/runs/<run-id>/   (git-ignored)

  1. Power/GPU run: nvidia-smi telemetry at 10 ms while the binary runs
     (measurement.py --mode power); emits a *_power_graphs_avg_*.json plotted
     with the unchanged perf scripts (power.py, memory_plot.py,
     temperature_plot.py) plus utilization_plot.py.
  2. nsys run: binary under `nsys profile` (measurement.py --mode nsys) in
     proc-mode 0 (stream) or 1 (graph); per-kernel latency stats extracted with
     nsys_parser.py which captures all GPU kernels unconditionally — suitable
     for comparing NN model implementations (TensorRT, ML-based ChEst, etc.).
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent

MANAGED_BINARY_FLAGS = {
    "-i": "test vector",
    "-g": "GPU index",
    "-m": "processing mode",
    "-r": "iteration count",
}

DEPRECATED_ALIASES = {
    "-i": ("--tv", "deprecated_tv"),
    "-g": ("--gpu", "deprecated_gpu"),
    "-m": ("--proc-mode", "deprecated_proc_mode"),
    "-r": ("--iterations", "deprecated_iterations"),
}


def derive_usecase(tv: Path) -> str:
    """Build the artifact-name usecase tag from the test vector filename.

    ``TVnr_7201_PUSCH_gNB_CUPHY_s0p0.h5`` -> ``PUSCH7201``; falls back to the
    full stem when the channel/id pattern is not recognized.
    """
    channel = re.search(r"(PRACH|PUCCH|PUSCH|PDCCH|PDSCH|CSIRS|SRS|SSB)", tv.stem)
    tv_id = re.search(r"_(\d{3,5})_", tv.stem)
    if channel and tv_id:
        return f"{channel.group(1)}{tv_id.group(1)}"
    return tv.stem



def print_command(cmd) -> str:
    line = "+ " + " ".join(str(c) for c in cmd)
    print(line, flush=True)
    return line


def run_cmd(cmd, **kwargs) -> None:
    print_command(cmd)
    subprocess.run([str(c) for c in cmd], check=True, **kwargs)


def run_logged(log_file: Path, cmd, cwd: Path) -> None:
    """Run a command from ``cwd``, teeing combined stdout+stderr to console and ``log_file``.

    Python port of run_p3_test.sh's run_logged helper; raises on non-zero exit.
    """
    header = "=" * 78
    cmd = [str(c) for c in cmd]
    print()
    with open(log_file, "a") as log:
        for line in (header, "+ " + " ".join(cmd), header):
            print(line, flush=True)
            log.write(line + "\n")
        proc = subprocess.Popen(cmd, cwd=str(cwd),
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                encoding="utf-8", errors="replace")
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            log.write(line)
        proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {proc.returncode}: {' '.join(cmd)}")


def move_if_exists(src: Path, dst: Path) -> None:
    if src.is_file():
        print_command(["mv", src, dst])
        shutil.move(str(src), str(dst))


def parse_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, list[str]]:
    default_sdk = os.environ.get("cuBB_SDK", "/opt/nvidia/cuBB")
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False)
    parser.add_argument("--sdk-root", default=default_sdk, dest="sdk_root",
                        help=f"SDK root (default: {default_sdk})")
    parser.add_argument("--tv", action="append", dest="deprecated_tv", metavar="PATH",
                        help="Deprecated alias for forwarded -i PATH.")
    parser.add_argument("--binary", default=None,
                        help="Example binary (default: <sdk-root>/build.x86_64/cuPHY/examples/"
                             "pusch_rx_multi_pipe/cuphy_ex_pusch_rx_multi_pipe)")
    parser.add_argument("--run-id", default=None, dest="run_id",
                        help="Run directory name (default: manual_<timestamp>)")
    parser.add_argument("--iterations", action="append", dest="deprecated_iterations",
                        metavar="COUNT", help="Deprecated alias for forwarded -r COUNT.")
    parser.add_argument("--freq", type=int, default=1610,
                        help="GPU frequency [MHz]. Default: 1610")
    parser.add_argument("--power", default="165",
                        help='GPU power limit [W]. Default: 165. Pass "none" to leave it untouched.')
    parser.add_argument("--gpu", action="append", dest="deprecated_gpu", metavar="INDEX",
                        help="Deprecated alias for forwarded -g INDEX.")
    parser.add_argument("--proc-mode", action="append", dest="deprecated_proc_mode",
                        metavar="MODE", help="Deprecated alias for forwarded -m MODE.")
    parser.add_argument("--skip-power", action="store_true", dest="skip_power",
                        help="Skip the power/GPU measurement stage.")
    parser.add_argument("--skip-nsys", action="store_true", dest="skip_nsys",
                        help="Skip the nsys per-kernel latency stage.")
    parser.epilog = (
        "Any option not listed above is forwarded verbatim to cuphy_ex_pusch_rx_multi_pipe\n"
        "(see its -h for the full list). The harness reads -i, -g, -m and -r from the\n"
        "forwarded options and applies these defaults when they are omitted:\n"
        "  -i <sdk-root>/testVectors/TVnr_7201_PUSCH_gNB_CUPHY_s0p0.h5\n"
        "  -g 0    -m 1 (graphs)    -r 1000\n"
        "The old --tv/--gpu/--proc-mode/--iterations spellings remain as deprecated aliases.")
    args, binary_extra = parser.parse_known_args(argv)
    # A bare "--" separator (users may type one out of habit) would be forwarded
    # to the binary, which rejects it as an unknown option — drop it.
    binary_extra = [tok for tok in binary_extra if tok != "--"]
    return args, binary_extra


def parse_managed_binary_args(
        binary_args: list[str], args: argparse.Namespace,
        defaults: dict[str, str]) -> tuple[dict[str, str], list[str], list[str]]:
    """Consume managed binary flags and merge their deprecated long aliases."""
    values: dict[str, str] = {}
    remaining: list[str] = []
    index = 0

    while index < len(binary_args):
        token = binary_args[index]
        if token in MANAGED_BINARY_FLAGS:
            if token in values:
                raise ValueError(f"duplicate managed flag {token}")
            if index + 1 >= len(binary_args) or binary_args[index + 1].startswith("-"):
                raise ValueError(f"managed flag {token} requires exactly one value")
            values[token] = binary_args[index + 1]
            index += 2
            continue

        attached_flag = next(
            (flag for flag in MANAGED_BINARY_FLAGS if token.startswith(flag) and token != flag),
            None)
        if attached_flag is not None:
            raise ValueError(
                f"malformed managed flag {token}; use '{attached_flag} <value>'")

        remaining.append(token)
        index += 1

    deprecation_notices: list[str] = []
    for flag, (alias, attr_name) in DEPRECATED_ALIASES.items():
        alias_values = getattr(args, attr_name)
        if alias_values is None:
            continue
        if len(alias_values) != 1 or flag in values:
            raise ValueError(f"duplicate managed flag {flag} (including deprecated alias {alias})")
        values[flag] = alias_values[0]
        deprecation_notices.append(f"{alias} is deprecated; use '{flag} <value>' instead")

    for flag, default in defaults.items():
        values.setdefault(flag, default)

    if not values["-i"]:
        raise ValueError("test vector path for -i must not be empty")

    integer_values: dict[str, int] = {}
    for flag in ("-g", "-m", "-r"):
        try:
            integer_values[flag] = int(values[flag], 10)
        except ValueError as error:
            raise ValueError(
                f"{MANAGED_BINARY_FLAGS[flag]} for {flag} must be a decimal integer") from error

    if integer_values["-g"] < 0:
        raise ValueError("GPU index for -g must be non-negative")
    if integer_values["-m"] < 0:
        raise ValueError("processing mode for -m must be non-negative")
    if integer_values["-r"] <= 0:
        raise ValueError("iteration count for -r must be positive")

    for flag, value in integer_values.items():
        values[flag] = str(value)

    return values, remaining, deprecation_notices


def normalize_chest_yaml_arg(binary_args: list[str]) -> Path | None:
    """Resolve the forwarded ``-t`` YAML path and reject ambiguous spellings."""
    yaml_position: int | None = None
    index = 0
    while index < len(binary_args):
        token = binary_args[index]
        if token == "-t":
            if yaml_position is not None:
                raise ValueError("duplicate chest YAML flag -t")
            if index + 1 >= len(binary_args) or binary_args[index + 1].startswith("-"):
                raise ValueError("chest YAML flag -t requires exactly one path")
            yaml_position = index + 1
            index += 2
            continue
        if token.startswith("-t"):
            raise ValueError(f"malformed chest YAML flag {token}; use '-t <path>'")
        index += 1

    if yaml_position is None:
        return None

    chest_yaml = Path(binary_args[yaml_position]).expanduser().resolve()
    binary_args[yaml_position] = str(chest_yaml)
    return chest_yaml


def validate_input_files(binary: Path, tv: Path, chest_yaml: Path | None) -> str | None:
    """Return a preflight error for required binary inputs, if any."""
    if not (binary.is_file() and os.access(binary, os.X_OK)):
        return f"binary not found or not executable: {binary}"
    if not tv.is_file():
        return f"test vector not found: {tv}"
    if chest_yaml is not None and not chest_yaml.is_file():
        return f"channel-estimator YAML not found: {chest_yaml}"
    return None


def main() -> int:
    start_time = time.monotonic()
    args, binary_extra = parse_args()

    sdk_root = Path(args.sdk_root).expanduser().resolve()
    perf_dir = sdk_root / "testBenches" / "perf"
    try:
        managed, binary_extra, deprecation_notices = parse_managed_binary_args(
            binary_extra,
            args,
            {
                "-i": str(sdk_root / "testVectors" / "TVnr_7201_PUSCH_gNB_CUPHY_s0p0.h5"),
                "-g": "0",
                "-m": "1",
                "-r": "1000",
            })
        chest_yaml = normalize_chest_yaml_arg(binary_extra)
    except ValueError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2

    for notice in deprecation_notices:
        print(f"WARNING: {notice}", file=sys.stderr)

    tv = Path(managed["-i"])
    gpu = managed["-g"]
    proc_mode = managed["-m"]
    iterations = managed["-r"]
    binary = Path(args.binary) if args.binary else (
        sdk_root / "build.x86_64" / "cuPHY" / "examples" / "pusch_rx_multi_pipe"
        / "cuphy_ex_pusch_rx_multi_pipe")
    # measurement.py (and thus the binary) runs from runs/<run-id>/*_run, so
    # managed paths given relative to the invocation cwd must be resolved here.
    tv = tv.expanduser().resolve()
    binary = binary.expanduser().resolve()
    run_id = args.run_id or datetime.now().strftime("manual_%Y%m%d_%H%M%S")
    run_dir = SCRIPT_DIR / "runs" / run_id  # git-ignored (see .gitignore)
    work_power = run_dir / "perf_run"
    work_nsys = run_dir / "nsys_run"
    nsys_parser = SCRIPT_DIR / "nsys_parser.py"

    usecase = derive_usecase(tv)
    power_json = f"p2_power_graphs_avg_{usecase}.json"
    nsys_base = f"p2_{usecase}"

    power_args = [] if args.power == "none" else ["--power", args.power]
    passthrough = ["--", *binary_extra] if binary_extra else []

    # ------------------------------------------------------------------
    # Preflight
    # ------------------------------------------------------------------
    input_error = validate_input_files(binary, tv, chest_yaml)
    if input_error is not None:
        print(f"ERROR: {input_error}", file=sys.stderr)
        return 1
    if shutil.which("nvidia-smi") is None:
        print("ERROR: nvidia-smi not found on PATH", file=sys.stderr)
        return 1
    if not args.skip_nsys and shutil.which("nsys") is None:
        print("ERROR: nsys not found on PATH (use --skip-nsys to skip kernel profiling)",
              file=sys.stderr)
        return 1
    if not nsys_parser.is_file():
        print(f"ERROR: nsys_parser.py not found: {nsys_parser}", file=sys.stderr)
        return 1

    charts_dir = run_dir / "charts"
    for d in (work_power, work_nsys, charts_dir):
        os.makedirs(d, exist_ok=True)

    print(f"SDK root  : {sdk_root}")
    print(f"Binary    : {binary}")
    print(f"TV        : {tv}")
    print(f"Usecase   : {usecase}")
    print(f"GPU       : {gpu}")
    print(f"Freq/pwr  : {args.freq} MHz / {args.power} W")
    print(f"Iterations: {iterations}")
    print(f"Proc mode : {proc_mode}")
    if chest_yaml is not None:
        print(f"Chest YAML: {chest_yaml}")
    if binary_extra:
        print(f"Extra args: {' '.join(binary_extra)}")
    print(f"Run dir   : {run_dir}")

    log_file = run_dir / "run.log"
    try:
        # ------------------------------------------------------------------
        # Stage 1: power/GPU measurement + plots
        # ------------------------------------------------------------------
        if not args.skip_power:
            run_logged(log_file,
                       [sys.executable, SCRIPT_DIR / "measurement.py",
                        "--mode", "power",
                        "--binary", binary, "--tv", tv,
                        "--gpu", gpu, "--freq", args.freq, *power_args,
                        "--iterations", iterations,
                        "--proc-mode", proc_mode,
                        "--output", power_json, *passthrough],
                       cwd=work_power)

            for script in (perf_dir / "power.py", perf_dir / "memory_plot.py",
                           perf_dir / "temperature_plot.py", SCRIPT_DIR / "utilization_plot.py"):
                run_logged(log_file,
                           [sys.executable, script, "--filenames", power_json, "--cells", "1"],
                           cwd=work_power)

            for name in (power_json, "p2_summary.json"):
                move_if_exists(work_power / name, run_dir / name)
            for name in ("power.png", "memory.png", "temperature.png", "utilization.png"):
                move_if_exists(work_power / name, charts_dir / name)

        # ------------------------------------------------------------------
        # Stage 2: nsys per-kernel latency
        # ------------------------------------------------------------------
        if not args.skip_nsys:
            kernel_json = "p2_kernel_latency.json"
            run_logged(log_file,
                       [sys.executable, SCRIPT_DIR / "measurement.py",
                        "--mode", "nsys",
                        "--binary", binary, "--tv", tv,
                        "--gpu", gpu, "--freq", args.freq, *power_args,
                        "--iterations", iterations,
                        "--proc-mode", proc_mode,
                        "--nsys-output", nsys_base, *passthrough],
                       cwd=work_nsys)

            run_logged(log_file,
                       [sys.executable, nsys_parser,
                        f"{nsys_base}.nsys-rep", "-o", kernel_json, "--exclude-infra"],
                       cwd=work_nsys)
            move_if_exists(work_nsys / kernel_json, run_dir / kernel_json)
            move_if_exists(work_nsys / f"{nsys_base}.nsys-rep", run_dir / f"{nsys_base}.nsys-rep")

        print(f"\nArtifacts grouped under: {run_dir}")
        print(f"Charts                 : {charts_dir}")
        print(f"Combined log           : {log_file}")
        return 0
    finally:
        elapsed = int(time.monotonic() - start_time)
        print(f"Total execution time: {elapsed // 3600:02d}:{elapsed % 3600 // 60:02d}:{elapsed % 60:02d}")


if __name__ == "__main__":
    raise SystemExit(main())
