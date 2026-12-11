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

"""MCP eval server for the standalone LDPC-decoder sweep optimization task.

The optimization target is the cuPHY LDPC *decoder* exercised through the
standalone `cuphy_ex_ldpc` benchmark (not the full PUSCH pipeline). The agent
may tune existing kernels or register entirely new LDPC kernel variants. Kernel
selection is config-driven (see `configs/sweep.json`): a config that sets `algo`
forces that algorithm index via `-a` (dispatcher bypassed), so a candidate's
work is scored only if it lands on that kernel; otherwise the benchmark runs
with library auto-select plus the throughput hint (`-t`) and the dispatcher
(`choose_algo_tb` for the transport-block interface) routes to a kernel. Either way: improve the kernel that runs
for the config, or register a new one and route to it. Configs may also select
the modulation (`modulation` -> `-M`).

This harness targets the cuPHY tree it ships in (ACAR 26.3). That tree's
`cuphy_ex_ldpc` decodes through the transport-block interface only (`-b` is
deprecated and has no effect) and has no `--bicm` option. The
`cuphy_ex_ldpc_rm` APP-fidelity checker is not used, so BLER is the only
quality gate; the launch-path gate below is the only other one.

Single-pass-per-config evaluation
----------------------------------
For each configuration in `configs/sweep.json` a single SNR sweep is run:
  * The sweep doubles as the error-correction QUALITY curve (BER/BLER vs SNR).
  * The operating point (SNR whose baseline BLER is closest to the target,
    default 0.1) is the SNR at which decode LATENCY is measured.

A candidate is "equivalent or better" iff, at every swept SNR, its BLER is at
most baseline_BLER * (1 + `quality_tolerance`). BER is recorded but not gated.

Launch-path gate: the sweep and the timing call `decode_tb()` directly with one
transport block holding an even number of codewords, but cuPHY's PUSCH
pipeline can launch the decoder through `get_launch_config()` and a CUDA-graph
kernel node, with many transport blocks of any size. At the operating SNR the
harness therefore decodes LAUNCH_PATH_W codewords per batch directly, through
the graph path (`--graph`), spread over many transport blocks (`-d`), and with
both, and requires exactly the same bit and block error counts on every path.
LAUNCH_PATH_W is odd, and with `-d` gives 31 transport blocks of 11 codewords
and one of 4, so half-filled CTAs and different codeword pairings are
exercised. Each codeword decodes independently from the same RNG stream, so
any difference is a launch-path bug.
The gate is purely relative: find_operating_points.py guarantees every gated
baseline point collects `quality_min_block_errors` within
`quality_max_block_cnt`, so each baseline BLER is well resolved. The
performance score is a normalized speedup:

    speedup = 1 / geomean_over_configs(candidate_latency / baseline_latency)

Higher is better. 1.0 == baseline. Baseline and candidate run with the same
config-driven flags (forced `-a` index or auto-select), so they are compared on
the same kernel(s). The pristine baseline is captured once by
`establish_baseline()` (driven through the same container) and frozen into
`eval/baseline_ref.json`.

Usage as MCP server:  python mcp_server.py
"""

import json
import math
import os
import re
import shlex
import signal
import subprocess
import sys
import time

sys.path.insert(0, "/workspace")
from mcp_utils import compile_db
from mcp_utils.nsys import nsys_profile
from mcp_utils.ncu import ncu_profile, ncu_run, ncu_report_path, remove_ncu_reports
from mcp_utils.ncu_source import (ncu_source_rows,
                                  merge_sampling_with_annotated_sass,
                                  diagnose_empty_profile)
from mcp_utils.cuda_disasm import (cuda_disasm_profile, cuda_disasm_run,
                                   kernel_filter_names, parse_annotated_sass,
                                   detect_cuda_arch)
from mcp_utils.locks import benchmark_lock, build_slot
from mcp_utils.locked_command import run_locked_command
from mcp_utils.helpers import (save_report, make_timing_prefix, timeout_output,
                               private_tmp_dir)

SOURCE_ROOT = "/opt/nvidia/cuBB"
BUILD_SH = "/workspace/eval/build.sh"

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIGS_DIR = os.path.join(EVAL_DIR, "configs")
SWEEP_JSON = os.path.join(CONFIGS_DIR, "sweep.json")

# baseline_ref.json is committed alongside the eval harness. An environment
# override lets establish_baseline write to /workspace before it is frozen;
# setting it is also what registers establish_baseline as an MCP tool (see
# __main__), so campaign workers never see it.
BASELINE_REF = os.environ.get("LDPC_BASELINE_REF", os.path.join(EVAL_DIR, "baseline_ref.json"))
RESULTS_DIR = os.environ.get("LDPC_RESULTS_DIR", "/workspace/sweep_results")

# Every cuphy_ex_ldpc invocation (quality, timing, profile) appends its full
# argv here so the exact flags actually run -- algorithm index (-a),
# modulation (-M), launch path (--graph, -d), etc. -- can be reviewed; the
# benchmark itself does not echo the algo index in its config banner.
LDPC_CMD_LOG = os.environ.get("LDPC_CMD_LOG", "/workspace/ldpc_cmds.log")

# Pin every benchmark/profiler run to a single GPU. The container exposes all
# GPUs (NVIDIA_VISIBLE_DEVICES=all), so this makes the scored device explicit
# and stable. The prefix is applied to the benchmark argv itself (rather than
# os.environ) so it survives the sudo boundary that ncu crosses -- sudo strips
# inherited env, but an explicit `env VAR=...` on the target command does not
# depend on inheritance.
#
# GH200 is a single-GPU node: device 0 is the only H100 present. Keep this in
# sync with the GPU= default in baseline/find_operating_points.sh.
EVAL_GPU = "0"


def _gpu_prefix():
    """argv prefix that pins the wrapped command to EVAL_GPU."""
    return ["env", f"CUDA_VISIBLE_DEVICES={EVAL_GPU}"]

BUILD_TIMEOUT = 1800
RUN_TIMEOUT = 900
NSYS_TIMEOUT = 900
NCU_TIMEOUT = 1800
CUDA_DISASM_TIMEOUT = 300
# A single-TU recompile of one heavy templated LDPC kernel for -lineinfo SASS.
CUDA_LINEINFO_TIMEOUT = 600
NCU_SOURCE_TIMEOUT = 1800
# PC sampling is statistical; profile several launches of the kernel so the hot
# lines accumulate enough warp-state samples (ncu_source_rows aggregates the
# per-launch CSV blocks by address). At the scored w_fill one launch already
# yields ~10k+ samples, so this is generous headroom for a steady signal.
NCU_SOURCE_LAUNCHES = 10
# -c is only a ceiling: the benchmark issues ~2 decode-kernel launches per timed
# run, so run it a few times (-r) to give NCU_SOURCE_LAUNCHES enough launches to
# actually profile (~2 per run -> 5 runs ~= 10 launches).
NCU_SOURCE_RUNS = 5

# run_on_gpu: caps how long a worker may hold the shared GPU lock for an
# ad-hoc shell command. Keep this short -- it is for staging/testing, not for
# full timing runs (use run_evaluation / the profiler tools for those).
GPU_COMMAND_TIMEOUT = 15  # seconds
# run_on_gpu keeps the head of each stream. cuphy_ex_ldpc prints ~1.5 KB of
# nvlog + config banner before its latency and BER/BLER lines, so the shared
# 1000-char default would cut off exactly the lines a by-hand run is for.
GPU_COMMAND_OUTPUT_LIMIT = 4000

MAX_CONCURRENT_BUILDS = 16
DIAGNOSTIC_OUTPUT_LIMIT = 2000

RE_LATENCY = re.compile(
    r"Average \((\d+) runs\) elapsed time in usec = ([-\d.eE+]+), throughput = ([-\d.eE+]+) Gbps"
)
RE_BERBLER = re.compile(
    r"bit error rate \(BER\) = \(\d+ / \d+\) = ([-\d.eE+]+), "
    r"block error rate \(BLER\) = \(\d+ / \d+\) = ([-\d.eE+]+)"
)
RE_SM = re.compile(r"(\d+) SMs @")
RE_ERR_COUNTS = re.compile(
    r"bit error rate \(BER\) = \((\d+) / (\d+)\) = [-\d.eE+]+, "
    r"block error rate \(BLER\) = \((\d+) / (\d+)\)"
)

# Launch paths checked against the direct decode_tb() call at the operating
# SNR (see the module docstring): label -> extra cuphy_ex_ldpc flags.
# LAUNCH_PATH_W codewords per batch: odd, so the single direct transport block
# ends in a half-filled CTA, and with -d (32 transport blocks at most) it
# splits into 31 blocks of 11 codewords and one of 4, so codewords pair
# differently than in the direct run.
LAUNCH_PATH_W = 345
LAUNCH_PATH_VARIANTS = (
    ("CUDA graph via get_launch_config (--graph)", ["--graph"]),
    ("codewords spread over many transport blocks (-d)", ["-d"]),
    ("CUDA graph with many transport blocks (--graph -d)", ["--graph", "-d"]),
)

# BLER floor used when comparing in log-space (avoids log(0)).
_BLER_EPS = 1e-7

# ---------------------------------------------------------------------------
# Sweep config + metric metadata
# ---------------------------------------------------------------------------

def _load_sweep():
    with open(SWEEP_JSON) as f:
        return json.load(f)


def get_metric_info() -> str:
    """Return JSON metadata about the evaluation metric."""
    try:
        sweep = _load_sweep()
        n = len(sweep.get("configs", []))
        target = sweep.get("operating_bler_target", 0.1)
    except (OSError, ValueError):
        # sweep.json missing or unreadable (OSError) or not valid JSON
        # (json.JSONDecodeError is a ValueError): describe the metric anyway.
        n, target = 0, 0.1

    description = (
        f"Normalized LDPC decode speedup vs the frozen pristine baseline, "
        f"computed as 1 / geomean(candidate_latency / baseline_latency) "
        f"across {n} (BG, Z, mb) configurations. Latency is measured at each "
        f"config's operating point (SNR where baseline BLER is closest to "
        f"{target}). 1.0 == baseline; higher is faster. "
        f"A candidate only scores if its BLER is equivalent-or-better than "
        f"baseline at every swept SNR, and if the CUDA-graph and multi-TB "
        f"launch paths decode exactly like the direct call at the operating "
        f"point.")

    info = {
        "higher_is_better": True,
        "metric_name": "ldpc_decode_speedup",
        "description": description,
        "scoring_gates": [
            "BLER equivalent-or-better than baseline at every swept SNR",
            "identical errors through the CUDA-graph (--graph) and multi-TB (-d) "
            "launch paths at the operating SNR"],
    }
    return json.dumps(info)


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------

def _extract_build_errors(output):
    error_lines = []
    for line in output.splitlines():
        stripped = line.strip()
        if stripped.startswith(("ccache ", "/usr/local/cuda", "/usr/bin/g++",
                                "/usr/bin/gcc", "/usr/bin/c++")):
            continue
        lower = stripped.lower()
        if any(kw in lower for kw in ["error:", "error #", "fatal error",
                                       "undefined reference", "cannot find",
                                       "no such file", "failed:"]):
            error_lines.append(line)
        elif error_lines and stripped:
            error_lines.append(line)
            if len(error_lines) > 40:
                break
    if error_lines:
        return "\n".join(error_lines[:40])
    return output[-DIAGNOSTIC_OUTPUT_LIMIT:]


class BuildError(RuntimeError):
    def __init__(self, output, returncode, errors):
        self.output = output
        super().__init__(f"BUILD ERROR (exit code {returncode}):\n{errors}")


def _build():
    if not os.path.isfile(BUILD_SH):
        raise RuntimeError(f"Build script not found: {BUILD_SH}")
    jobs = max(1, (os.cpu_count() or MAX_CONCURRENT_BUILDS) // MAX_CONCURRENT_BUILDS)
    with build_slot(max_slots=MAX_CONCURRENT_BUILDS):
        # A new session makes bash the leader of its own process group, so a
        # timeout kills cmake, ninja and the compilers too, not just bash,
        # before the build slot is released (the pattern
        # mcp_utils.locked_command uses for run_on_gpu).
        proc = subprocess.Popen(
            ["bash", BUILD_SH],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, start_new_session=True,
            env={**os.environ, "NINJA_JOBS": str(jobs)},
        )
        try:
            output, _ = proc.communicate(timeout=BUILD_TIMEOUT)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                output, _ = proc.communicate(timeout=10)
            except subprocess.TimeoutExpired as e:
                # A descendant that left the process group still holds the
                # pipe open; stop reading rather than outlive the timeout, and
                # keep what was read (TimeoutExpired carries it as bytes).
                proc.stdout.close()
                proc.wait()
                partial = e.output or b""
                if isinstance(partial, bytes):
                    partial = partial.decode(errors="replace")
                output = (partial + "\n(output cut short: a process outside the "
                          "build's process group kept its output pipe open)")
            raise BuildError(output or "", -1, f"Build timed out after {BUILD_TIMEOUT}s.")
    if proc.returncode != 0:
        errors = _extract_build_errors(output)
        raise BuildError(output, proc.returncode, errors)
    return output


def _find_build_dir():
    """Return the perf build directory (build.perf.*) under SOURCE_ROOT."""
    for entry in os.listdir(SOURCE_ROOT):
        path = os.path.join(SOURCE_ROOT, entry)
        if entry.startswith("build.perf.") and os.path.isdir(path):
            return path
    raise RuntimeError(f"No build.perf.* directory found under {SOURCE_ROOT}")


def _discover_benchmark():
    build_dir = _find_build_dir()
    exe = os.path.join(build_dir, "cuPHY/examples/error_correction/cuphy_ex_ldpc")
    if os.path.isfile(exe):
        return exe
    raise RuntimeError(f"cuphy_ex_ldpc not found at {exe}")


# ---------------------------------------------------------------------------
# Benchmark invocation + parsing
# ---------------------------------------------------------------------------

def _base_args(exe, cfg, snr):
    """Build the benchmark argv for one config at one SNR.

    Kernel selection is config-driven. When the config sets `algo`, that index
    is forced via `-a` and the library dispatcher is bypassed (candidate work is
    scored only if it lands on that kernel). Otherwise the benchmark runs with
    library auto-select plus the throughput hint (`-t`), and the dispatcher
    chooses the decode kernel. `modulation` sets `-M` (default QPSK). The
    benchmark decodes through the transport-block interface only, so there is
    no interface knob; a config that still sets `tb` is rejected.

    The argv is prefixed with an `env CUDA_VISIBLE_DEVICES=...` wrapper so the
    benchmark always runs on the pinned GPU (see EVAL_GPU), including under the
    sudo'd ncu profiler.
    """
    args = _gpu_prefix() + [
            exe, "-g", str(cfg["bg"]), "-Z", str(cfg["Z"]), "-p", str(cfg["mb"]),
            "-n", str(cfg.get("num_iter", 10)), "-S", f"{snr:g}"]
    algo = cfg.get("algo")
    if algo is not None:
        args += ["-a", str(algo)]   # forced index; dispatcher bypassed
    else:
        args.append("-t")            # auto-select + high-throughput hint
    if cfg.get("tb"):
        # This tree's cuphy_ex_ldpc decodes through the transport-block
        # interface only; '-b' is deprecated there and does nothing.
        raise RuntimeError(
            f"config {cfg.get('id', '?')} sets 'tb', but cuphy_ex_ldpc in this "
            f"tree has only the transport-block interface ('-b' is deprecated). "
            f"Remove 'tb' from the sweep spec.")
    if cfg.get("fp16", True):
        # -f,--fptype takes a value; a bare -f would swallow the next
        # token and fail CLI11's CheckedTransformer.
        args += ["-f", "fp16"]
    if cfg.get("puncture", True):
        args.append("-P")
    mod = cfg.get("modulation")
    if mod:
        args += ["-M", str(mod)]
    if cfg.get("bicm"):
        raise RuntimeError(
            f"config {cfg.get('id', '?')} sets 'bicm', but cuphy_ex_ldpc in this "
            f"tree has no --bicm option. Remove it from the sweep spec.")
    # extra_flags is a config escape hatch, but never let it reintroduce the
    # algorithm-select (`-a`) flag -- when `algo` is set we already force the
    # index above, and a stray `-a` would just collide with it.
    for extra in cfg.get("extra_flags", []):
        s = str(extra)
        if s == "-a" or s.startswith("-a"):
            continue
        args.append(s)
    return args


def _clean_tmp_logs():
    """Remove the cuPHY decoder log from /tmp before a run.

    cuphy_ex_ldpc writes /tmp/ldpc_decoder.log (644). Normal eval/nsys runs
    execute as the agent user, but ncu runs the target as root, so a stale file
    owned by a different uid blocks the next open ("Permission denied" -> ncu
    exit 6). sudo-removing it before each run keeps both uids unblocked.
    """
    subprocess.run("sudo rm -f /tmp/ldpc_decoder.log*", shell=True, check=False)


def _cmd_str(args):
    """Render an argv as a copy-pasteable shell command string."""
    return shlex.join(str(a) for a in args)


def _log_cmd(args, phase=""):
    """Append the full benchmark argv to LDPC_CMD_LOG (best-effort).

    Lets a reviewer confirm exactly which flags ran -- the benchmark's own
    config banner never prints the algorithm index (-a) or the launch path
    (--graph, -d).
    """
    try:
        tag = f"[{phase}] " if phase else ""
        with open(LDPC_CMD_LOG, "a") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {tag}{_cmd_str(args)}\n")
    except Exception:
        pass


def _run_ldpc(args, phase="eval"):
    """Run cuphy_ex_ldpc once. Returns (returncode, stdout)."""
    _clean_tmp_logs()
    _log_cmd(args, phase)
    header = f"# CMD: {_cmd_str(args)}\n"
    try:
        result = subprocess.run(
            args, cwd=SOURCE_ROOT,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, timeout=RUN_TIMEOUT,
        )
        return result.returncode, header + result.stdout
    except subprocess.TimeoutExpired as e:
        return -1, header + timeout_output(e) + f"\n[timed out after {RUN_TIMEOUT}s]"


def _run_quality(exe, cfg, snr, sweep):
    """Accumulate errors at one SNR. Returns (rc, stdout, ber, bler)."""
    args = _base_args(exe, cfg, snr) + [
        "-w", str(cfg.get("quality_w", sweep["quality_w"])),
        "-r", "1",
        "-e", str(sweep["quality_min_block_errors"]),
        "-c", str(sweep["quality_max_block_cnt"]),
    ]
    rc, out = _run_ldpc(args, phase=f"quality {cfg.get('id', '?')} @ {snr:g}dB")
    ber, bler = _parse_berbler(out)
    return rc, out, ber, bler


def _parse_err_counts(out: str) -> tuple[int, int, int, int] | None:
    """(bit_errors, bits, block_errors, blocks) from the benchmark output."""
    m = RE_ERR_COUNTS.search(out)
    return tuple(int(g) for g in m.groups()) if m else None


def _check_launch_paths(exe: str, cfg: dict, snr: float, sweep: dict) -> str | None:
    """Decode at `snr` directly and through every LAUNCH_PATH_VARIANTS path.

    Every run decodes LAUNCH_PATH_W codewords per batch until the quality
    run's error target. Returns None when every path reports exactly the
    direct run's error counts, else a message naming the paths that differ or
    fail.
    """
    cfg_id = cfg.get("id", "?")

    def run(extra: list[str]) -> tuple[int, str]:
        args = _base_args(exe, cfg, snr) + [
            "-w", str(LAUNCH_PATH_W),
            "-r", "1",
            "-e", str(sweep["quality_min_block_errors"]),
            "-c", str(sweep["quality_max_block_cnt"]),
        ] + extra
        tag = " ".join(extra) or "direct"
        return _run_ldpc(args, phase=f"launch path {tag} {cfg_id} @ {snr:g}dB")

    rc, direct_out = run([])
    direct = _parse_err_counts(direct_out)
    if rc != 0 or direct is None:
        return (f"Direct decode for the launch-path check failed for {cfg_id} @ SNR "
                f"{snr} (rc={rc}).\n{direct_out[-DIAGNOSTIC_OUTPUT_LIMIT:]}")
    problems = []
    for label, extra in LAUNCH_PATH_VARIANTS:
        rc, out = run(extra)
        counts = _parse_err_counts(out)
        if rc != 0 or counts is None:
            problems.append(f"{label}: run failed (rc={rc}).\n"
                            f"{out[-DIAGNOSTIC_OUTPUT_LIMIT:]}")
        elif counts != direct:
            problems.append(
                f"{label}: {counts[2]} block / {counts[0]} bit errors in "
                f"{counts[3]} blocks, but the direct decode_tb() call gives "
                f"{direct[2]} / {direct[0]} in {direct[3]}")
    if not problems:
        return None
    return (f"Launch paths disagree with the direct decode for {cfg_id} @ SNR {snr} "
            f"(-w {LAUNCH_PATH_W}). cuPHY's PUSCH pipeline can decode through "
            f"get_launch_config() and a CUDA graph, with many transport blocks of "
            f"any size; every path must decode exactly like decode_tb():\n  - "
            + "\n  - ".join(problems))


def _run_timing(exe, cfg, snr, sweep, w_fill, num_runs):
    """Time decode at the operating SNR. Returns (rc, stdout, lat_us, gbps, bler)."""
    args = _base_args(exe, cfg, snr) + [
        "-w", str(w_fill),
        "-r", str(num_runs),
    ]
    rc, out = _run_ldpc(args, phase=f"timing {cfg.get('id', '?')} @ {snr:g}dB")
    lat, gbps = _parse_latency(out)
    _, bler = _parse_berbler(out)
    return rc, out, lat, gbps, bler


def _parse_latency(out):
    m = RE_LATENCY.search(out)
    if not m:
        return None, None
    return float(m.group(2)), float(m.group(3))


def _parse_berbler(out):
    m = RE_BERBLER.search(out)
    if not m:
        return None, None
    return float(m.group(1)), float(m.group(2))


def _parse_num_sm(out):
    m = RE_SM.search(out)
    return int(m.group(1)) if m else None


def _profile_w_fill(baseline: dict, exe: str) -> int:
    """w_fill for the profilers: the frozen baseline's, else probed under the lock."""
    if baseline.get("w_fill"):
        return baseline["w_fill"]
    with benchmark_lock():
        return _probe_num_sm(exe) or 132


def _probe_num_sm(exe):
    rc, out = _run_ldpc(_gpu_prefix() + [exe, "-g", "1", "-Z", "64", "-p", "4",
                         "-w", "8", "-r", "1", "-n", "1"], phase="probe-sm")
    return _parse_num_sm(out)


# ---------------------------------------------------------------------------
# Operating-point selection + speedup
# ---------------------------------------------------------------------------

def _pick_operating_snr(curve, target):
    """Return the swept SNR whose BLER is closest to target (log-space).

    curve: list of {"snr", "bler"} sorted or unsorted. If every BLER is 0,
    returns the lowest SNR (the most error-prone point).
    """
    valid = [p for p in curve if p.get("bler") is not None]
    if not valid:
        return None
    if all(p["bler"] <= 0 for p in valid):
        return min(valid, key=lambda p: p["snr"])["snr"]
    lt = math.log10(max(target, _BLER_EPS))
    return min(valid, key=lambda p: abs(math.log10(max(p["bler"], _BLER_EPS)) - lt))["snr"]


def _geomean(values):
    vals = [v for v in values if v and v > 0]
    if not vals:
        return None
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


# ---------------------------------------------------------------------------
# CSV output
# ---------------------------------------------------------------------------

def _ensure_results_dir():
    try:
        os.makedirs(RESULTS_DIR, exist_ok=True)
    except OSError:
        pass


def _fmt(x, spec="{:.6g}"):
    return spec.format(x) if isinstance(x, (int, float)) else ""


def _write_config_csv(cfg_id, rows):
    """rows: list of dicts with sweep/operating data for one config."""
    _ensure_results_dir()
    path = os.path.join(RESULTS_DIR, f"{cfg_id}.csv")
    cols = ["snr_db", "is_operating", "candidate_bler", "candidate_ber",
            "baseline_bler", "baseline_ber", "candidate_latency_us",
            "baseline_latency_us", "candidate_throughput_gbps", "quality_ok"]
    try:
        with open(path, "w") as f:
            f.write(",".join(cols) + "\n")
            for r in rows:
                f.write(",".join(_fmt(r.get(c)) if isinstance(r.get(c), (int, float))
                                  else str(r.get(c, "")) for c in cols) + "\n")
    except OSError:
        pass
    return path


def _write_summary_csv(summary_rows, overall, filename="summary.csv"):
    _ensure_results_dir()
    path = os.path.join(RESULTS_DIR, filename)
    cols = ["config_id", "bg", "Z", "mb", "operating_snr_db",
            "baseline_latency_us", "candidate_latency_us", "latency_ratio",
            "quality_ok"]
    try:
        with open(path, "w") as f:
            f.write(",".join(cols) + "\n")
            for r in summary_rows:
                f.write(",".join(_fmt(r.get(c)) if isinstance(r.get(c), (int, float))
                                  else ("" if r.get(c) is None else str(r.get(c)))
                                  for c in cols) + "\n")
            if overall is not None:
                # geomean lands in latency_ratio, speedup in quality_ok.
                f.write(f"__OVERALL__,,,,,"
                        f",,{_fmt(overall.get('geomean_ratio'))},"
                        f"speedup={_fmt(overall.get('speedup'))}\n")
    except OSError:
        pass
    return path


# ---------------------------------------------------------------------------
# Patch application
# ---------------------------------------------------------------------------

def _apply_patch(patch_path: str) -> None:
    """Bring the source tree to baseline + patch_path, or raise RuntimeError.

    Skips if the tree's tracked changes (`git diff HEAD`, what _save_patch
    exports) are already exactly the patch, so every tool can take the same
    patch_path. Refuses if the tree has any other tracked changes, so a run
    never measures a mixed tree. Applies with --index, which stages every
    file the patch touches, so new files it creates show up in `git diff HEAD`
    just as agents' own new files do once they `git add` them.
    """
    # git runs in SOURCE_ROOT, so a relative path would be read from two
    # different directories by the checks below and by `git apply`.
    patch_path = os.path.abspath(patch_path)
    if not os.path.isfile(patch_path):
        raise RuntimeError(f"Patch file not found: {patch_path}")

    def git(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["git", *args], cwd=SOURCE_ROOT,
                              capture_output=True, text=True, timeout=30)

    def normalized(diff_text: str) -> list[str]:
        # `index` lines carry abbreviated blob hashes whose length depends on
        # the repo's object count, so they can differ between containers.
        return [line for line in diff_text.splitlines() if not line.startswith("index ")]

    with open(patch_path) as f:
        expected = normalized(f.read())
    diff = git("diff", "HEAD")
    if diff.returncode != 0:
        raise RuntimeError(f"git diff HEAD failed:\n{diff.stderr[:DIAGNOSTIC_OUTPUT_LIMIT]}")
    current = diff.stdout
    if normalized(current) == expected:
        return
    if current.strip():
        changed = git("diff", "HEAD", "--name-status").stdout.strip()
        raise RuntimeError(
            f"Patch not applied: source tree has tracked modifications that are "
            f"not exactly {patch_path}.\nChanged files:\n{changed[:DIAGNOSTIC_OUTPUT_LIMIT]}"
        )

    result = git("apply", "--index", patch_path)
    if result.returncode != 0:
        raise RuntimeError(f"Git apply failed:\n{result.stderr[:DIAGNOSTIC_OUTPUT_LIMIT]}")


# Untracked files with these suffixes (or named CMakeLists.txt) are left out of
# solution.patch (`git diff HEAD`) and break the clean-tree build the post-hoc
# evaluation does, so run_evaluation refuses to score a tree that has them.
# Logs and other scratch output are not build inputs and are ignored.
_SOURCE_SUFFIXES = (".cu", ".cuh", ".c", ".cc", ".cpp", ".h", ".hpp", ".inl", ".cmake")


def _untracked_sources() -> list[str]:
    """Untracked build-relevant files under SOURCE_ROOT (git's excludes apply)."""
    result = subprocess.run(
        ["git", "--no-optional-locks", "status", "--porcelain=v1", "-z",
         "--untracked-files=all"],
        cwd=SOURCE_ROOT, capture_output=True, text=True, timeout=30,
    )
    if result.returncode != 0:
        raise RuntimeError(f"git status failed:\n{result.stderr[:DIAGNOSTIC_OUTPUT_LIMIT]}")
    paths = [entry[3:] for entry in result.stdout.split("\0") if entry.startswith("?? ")]
    return [p for p in paths
            if p.endswith(_SOURCE_SUFFIXES) or os.path.basename(p) == "CMakeLists.txt"]


def _untracked_sources_failure() -> str | None:
    """The FAILURE result for a tree with untracked source files, else None."""
    files = _untracked_sources()
    if not files:
        return None
    shown = "\n".join(f"  {p}" for p in files[:20])
    more = f"\n  ... and {len(files) - 20} more" if len(files) > 20 else ""
    return ("FAILURE,\nUntracked source files in the source tree:\n"
            f"{shown}{more}\n"
            "solution.patch is `git diff HEAD`, so a new file reaches it only after "
            "`git add <file>`. `git add` the files your change uses and delete the "
            "rest, then run run_evaluation again.")


def _save_patch():
    try:
        result = subprocess.run(
            ["git", "diff", "HEAD"],
            cwd=SOURCE_ROOT, capture_output=True, text=True, timeout=30,
        )
        if result.stdout.strip():
            with open("/workspace/solution.patch", "w") as f:
                f.write(result.stdout)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# establish_baseline()
# ---------------------------------------------------------------------------

def establish_baseline() -> str:
    """Measure the pristine LDPC decoder baseline and write baseline_ref.json.

    Runs the full sweep on the unmodified source tree with each config's own
    flags (forced `-a` index when `algo` is set, else auto-select + `-t`). For
    each configuration it records the BER/BLER curve, picks the operating SNR
    (baseline BLER closest to the target), and times decode at that SNR.
    Results are written to
    LDPC_BASELINE_REF (default /workspace/eval/baseline_ref.json) and per-config
    CSVs to RESULTS_DIR.

    Must be run on the unmodified tree (no patch applied). Intended to be driven
    by baseline/run_baseline.sh so the baseline shares the candidates'
    environment exactly.
    """
    try:
        sweep = _load_sweep()
        build_out = _build()
        save_report(build_out, "/workspace/build_baseline.log")
        exe = _discover_benchmark()

        target = sweep.get("operating_bler_target", 0.1)
        wave_mult = sweep.get("wave_multiplier", 1)
        num_runs = sweep.get("timing_num_runs", 100)

        with benchmark_lock() as lock_start:
            num_sm = _probe_num_sm(exe)
            if not num_sm:
                return "FAILURE,\nCould not parse SM count from device banner."
            w_fill = max(1, int(num_sm * wave_mult))

            ref = {
                "gpu_num_sm": num_sm,
                "w_fill": w_fill,
                "wave_multiplier": wave_mult,
                "operating_bler_target": target,
                "timing_num_runs": num_runs,
                "configs": {},
            }
            summary_rows = []
            for cfg in sweep["configs"]:
                cfg_id = cfg["id"]
                curve = []
                for snr in cfg["snr_grid"]:
                    rc, out, ber, bler = _run_quality(exe, cfg, snr, sweep)
                    if rc != 0 or bler is None:
                        return (f"FAILURE,\nBaseline quality run failed for {cfg_id} "
                                f"@ SNR {snr} (rc={rc}).\n{out[-DIAGNOSTIC_OUTPUT_LIMIT:]}")
                    curve.append({"snr": snr, "ber": ber, "bler": bler})

                op_snr = _pick_operating_snr(curve, target)
                # Candidates must pass this gate, so the pristine tree must too.
                path_err = _check_launch_paths(exe, cfg, op_snr, sweep)
                if path_err:
                    return f"FAILURE,\nBaseline: {path_err}"
                rc, out, lat, gbps, op_bler = _run_timing(
                    exe, cfg, op_snr, sweep, w_fill, num_runs)
                if rc != 0 or lat is None:
                    return (f"FAILURE,\nBaseline timing run failed for {cfg_id} "
                            f"@ SNR {op_snr} (rc={rc}).\n{out[-DIAGNOSTIC_OUTPUT_LIMIT:]}")

                ref_cfg = {
                    "bg": cfg["bg"], "Z": cfg["Z"], "mb": cfg["mb"],
                    "fp16": cfg.get("fp16", True), "puncture": cfg.get("puncture", True),
                    "num_iter": cfg.get("num_iter", 10),
                }
                # Record the kernel/modulation knobs for provenance so the
                # frozen reference is self-describing (the run flags themselves
                # come from sweep.json via _base_args).
                for key in ("algo", "modulation"):
                    if key in cfg:
                        ref_cfg[key] = cfg[key]
                ref_cfg.update({
                    "snr_grid": cfg["snr_grid"],
                    "operating_snr_db": op_snr,
                    "baseline_latency_us": lat,
                    "baseline_throughput_gbps": gbps,
                    "curve": curve,
                })
                ref["configs"][cfg_id] = ref_cfg

                rows = []
                for p in curve:
                    rows.append({
                        "snr_db": p["snr"],
                        "is_operating": (p["snr"] == op_snr),
                        "candidate_bler": p["bler"], "candidate_ber": p["ber"],
                        "baseline_bler": p["bler"], "baseline_ber": p["ber"],
                        "candidate_latency_us": lat if p["snr"] == op_snr else "",
                        "baseline_latency_us": lat if p["snr"] == op_snr else "",
                        "candidate_throughput_gbps": gbps if p["snr"] == op_snr else "",
                        "quality_ok": True,
                    })
                _write_config_csv(cfg_id, rows)
                summary_rows.append({
                    "config_id": cfg_id,
                    "bg": cfg["bg"], "Z": cfg["Z"], "mb": cfg["mb"],
                    "operating_snr_db": op_snr,
                    "baseline_latency_us": lat, "candidate_latency_us": lat,
                    "latency_ratio": 1.0, "quality_ok": True,
                })
            timing_prefix = make_timing_prefix(lock_start, time.time())

        os.makedirs(os.path.dirname(BASELINE_REF), exist_ok=True)
        with open(BASELINE_REF, "w") as f:
            json.dump(ref, f, indent=2)
        _write_summary_csv(summary_rows, {"geomean_ratio": 1.0, "speedup": 1.0})

        lines = [f"SUCCESS, baseline established ({len(ref['configs'])} configs)", ""]
        lines.append(f"GPU SMs: {num_sm}   w_fill: {w_fill}   timing runs: {num_runs}")
        lines.append(f"Baseline reference written to: {BASELINE_REF}")
        lines.append("")
        lines.append(f"{'config':<24s} {'op_SNR':>7s} {'BLER@op':>10s} {'latency_us':>11s}")
        for cfg_id, c in ref["configs"].items():
            op_bler = next((p["bler"] for p in c["curve"]
                            if p["snr"] == c["operating_snr_db"]), None)
            lines.append(f"{cfg_id:<24s} {c['operating_snr_db']:>7g} "
                         f"{(_fmt(op_bler) or 'n/a'):>10s} {c['baseline_latency_us']:>11.1f}")
        lines.append("")
        lines.append(timing_prefix.strip())
        lines.append(f"Per-config CSVs + summary.csv written to: {RESULTS_DIR}")
        return "\n".join(lines)

    except BuildError as e:
        save_report(e.output, "/workspace/build_baseline.log")
        return f"FAILURE,\n{e}\n\nFull build log: /workspace/build_baseline.log"
    except Exception as e:
        import traceback
        return f"FAILURE,\n{e}\n\n{traceback.format_exc()}"


# ---------------------------------------------------------------------------
# run_evaluation()
# ---------------------------------------------------------------------------

def _load_baseline():
    if not os.path.isfile(BASELINE_REF):
        return None
    with open(BASELINE_REF) as f:
        return json.load(f)


class NoBaselineError(RuntimeError):
    """Raised when baseline_ref.json is missing."""


def _setup_candidate(patch_path, build_log):
    """Shared preamble: load baseline + sweep, apply patch, build, find exe.

    Returns (baseline, sweep, exe, w_fill, num_runs). Raises NoBaselineError if
    the baseline reference is missing, RuntimeError if the patch cannot be applied, and
    BuildError if the build fails -- callers handle these in their own except
    blocks.
    """
    baseline = _load_baseline()
    if baseline is None:
        raise NoBaselineError(
            f"No baseline reference at {BASELINE_REF}. "
            f"Run baseline/run_baseline.sh --freeze first.")
    sweep = _load_sweep()
    w_fill = baseline["w_fill"]
    num_runs = baseline.get("timing_num_runs", sweep.get("timing_num_runs", 100))

    if patch_path:
        _apply_patch(patch_path)

    build_out = _build()
    save_report(build_out, build_log)
    exe = _discover_benchmark()
    return baseline, sweep, exe, w_fill, num_runs


def _time_config(exe, cfg, base, sweep, w_fill, num_runs):
    """Time decode for one config at its frozen operating SNR.

    Returns (lat, gbps, ratio, summary_row, err_msg). On a failed timing run,
    lat/gbps/ratio/summary_row are None and err_msg is a FAILURE-body string;
    otherwise err_msg is None.
    """
    cfg_id = cfg["id"]
    op_snr = base["operating_snr_db"]
    rc, out, lat, gbps, op_bler = _run_timing(exe, cfg, op_snr, sweep, w_fill, num_runs)
    if rc != 0 or lat is None:
        return None, None, None, None, (
            f"Timing run failed for {cfg_id} @ SNR {op_snr} "
            f"(rc={rc}).\n{out[-DIAGNOSTIC_OUTPUT_LIMIT:]}")
    base_lat = base["baseline_latency_us"]
    ratio = lat / base_lat if base_lat else None
    summary_row = {
        "config_id": cfg_id,
        "bg": cfg["bg"], "Z": cfg["Z"], "mb": cfg["mb"],
        "operating_snr_db": op_snr,
        "baseline_latency_us": base_lat, "candidate_latency_us": lat,
        "latency_ratio": ratio, "quality_ok": True,
    }
    return lat, gbps, ratio, summary_row, None


def run_evaluation(patch_path: str = "") -> str:
    """Build the candidate, run the LDPC sweep, gate quality, and score speedup.

    The benchmark is run with each config's own flags (forced `-a` index when
    `algo` is set, else auto-select + `-t`), so the candidate is compared
    against the baseline on the same kernel. Candidate work is scored only if it
    lands on that kernel (optimize the kernel that runs for the config in place,
    or register a new one and route to it).

    Args:
        patch_path: Optional .patch to `git apply` before building. If empty,
            the agent's in-tree edits are evaluated, and a passing evaluation
            saves them as /workspace/solution.patch.

    Correctness gates that must pass for a SUCCESS:
      Quality: candidate BLER <= baseline BLER * (1 + `quality_tolerance`) at
      every swept SNR.
      Launch paths: at the operating SNR, with LAUNCH_PATH_W codewords per
      batch, `--graph`, `-d` and both report the same bit and block errors as
      the direct decode. Checked only once BLER passes.
      Untracked source files: the evaluation (with or without patch_path) is
      refused before building while any exist, since solution.patch would
      omit them.

    Returns a string starting with SUCCESS or FAILURE. On success:
        "SUCCESS, <speedup>"  where speedup = 1/geomean(latency ratios), >1
        means faster than baseline. A candidate fails if its BLER regresses
        beyond tolerance at any swept SNR.
    """
    try:
        # After applying a patch too: `git apply --index` stages its new files,
        # so anything still untracked is not part of the patch. The patch is
        # applied here, so _setup_candidate gets none.
        if patch_path:
            _apply_patch(patch_path)
        untracked = _untracked_sources_failure()
        if untracked:
            return untracked
        baseline, sweep, exe, w_fill, num_runs = _setup_candidate(
            "", "/workspace/build_eval.log")
        tol = sweep["quality_tolerance"]

        summary_rows = []
        ratios = []
        any_quality_fail = False
        fail_details = []
        paths_ok = []

        with benchmark_lock() as lock_start:
            for cfg in sweep["configs"]:
                cfg_id = cfg["id"]
                base = baseline["configs"].get(cfg_id)
                if base is None:
                    return (f"FAILURE,\nConfig '{cfg_id}' missing from baseline_ref.json. "
                            f"Re-establish the baseline after editing sweep.json.")
                base_curve = {p["snr"]: p for p in base["curve"]}

                rows = []
                cfg_quality_ok = True
                for snr in cfg["snr_grid"]:
                    rc, out, ber, bler = _run_quality(exe, cfg, snr, sweep)
                    if rc != 0 or bler is None:
                        return (f"FAILURE,\nQuality run failed for {cfg_id} @ SNR {snr} "
                                f"(rc={rc}).\n{out[-DIAGNOSTIC_OUTPUT_LIMIT:]}")
                    bp = base_curve.get(snr, {})
                    b_bler = bp.get("bler")
                    b_ber = bp.get("ber")
                    if not b_bler:
                        # A relative gate needs a measured baseline BLER; a
                        # missing or zero point means sweep.json and
                        # baseline_ref.json are out of sync.
                        return (f"FAILURE,\nBaseline has no nonzero BLER for {cfg_id} "
                                f"@ SNR {snr}. Re-establish the baseline after "
                                f"editing sweep.json.")
                    allowed = b_bler * (1.0 + tol)
                    ok = bler <= allowed
                    if not ok:
                        cfg_quality_ok = False
                        any_quality_fail = True
                        fail_details.append(
                            f"{cfg_id} @ SNR {snr}: BLER {bler:.3e} > allowed "
                            f"{allowed:.3e} (baseline {(_fmt(b_bler) or 'n/a')})")
                    rows.append({
                        "snr_db": snr, "is_operating": (snr == base["operating_snr_db"]),
                        "candidate_bler": bler, "candidate_ber": ber,
                        "baseline_bler": b_bler, "baseline_ber": b_ber,
                        "candidate_latency_us": "", "baseline_latency_us": "",
                        "candidate_throughput_gbps": "", "quality_ok": ok,
                    })

                op_snr = base["operating_snr_db"]
                # The launch-path gate runs only when BLER passed, so a quality
                # regression keeps its own report.
                if cfg_quality_ok:
                    path_err = _check_launch_paths(exe, cfg, op_snr, sweep)
                    if path_err:
                        return f"FAILURE,\n{path_err}"
                    paths_ok.append(cfg_id)
                lat, gbps, ratio, summary_row, err = _time_config(
                    exe, cfg, base, sweep, w_fill, num_runs)
                if err:
                    return f"FAILURE,\n{err}"
                if ratio:
                    ratios.append(ratio)

                for r in rows:
                    if r["snr_db"] == op_snr:
                        r["candidate_latency_us"] = lat
                        r["baseline_latency_us"] = summary_row["baseline_latency_us"]
                        r["candidate_throughput_gbps"] = gbps
                _write_config_csv(cfg_id, rows)
                summary_row["quality_ok"] = cfg_quality_ok

                summary_rows.append(summary_row)
            timing_prefix = make_timing_prefix(lock_start, time.time())

        geo = _geomean(ratios)
        speedup = (1.0 / geo) if geo else None
        _write_summary_csv(summary_rows, {"geomean_ratio": geo, "speedup": speedup})

        report = _format_eval_report(summary_rows, speedup, geo,
                                     any_quality_fail,
                                     fail_details, timing_prefix)
        if any_quality_fail:
            return "FAILURE,\nQuality regression: candidate BLER exceeds tolerance.\n\n" + report
        if speedup is None:
            return "FAILURE,\nCould not compute speedup (no latency ratios).\n\n" + report
        report += (f"\nLaunch paths (--graph, -d, --graph -d at -w {LAUNCH_PATH_W}): "
                   f"same errors as the direct decode for {', '.join(paths_ok)}")
        # Only a passing tree becomes solution.patch, so a later failed attempt
        # does not overwrite the last candidate that passed.
        if not patch_path:
            _save_patch()
        return f"SUCCESS, {speedup:.4f}\n\n" + report

    except BuildError as e:
        save_report(e.output, "/workspace/build_eval.log")
        return f"FAILURE,\n{e}\n\nFull build log: /workspace/build_eval.log"
    except RuntimeError as e:
        return f"FAILURE,\n{e}"
    except Exception as e:
        import traceback
        return f"FAILURE,\n{e}\n\n{traceback.format_exc()}"


def _format_eval_report(summary_rows, speedup, geo, quality_fail,
                        fail_details, timing_prefix, quality_checked=True,
                        results_line=None, build_log="/workspace/build_eval.log"):
    lines = []
    if speedup is not None:
        lines.append(f"normalized speedup: {speedup:.4f}  (geomean latency ratio {geo:.4f})")
    lines.append("")
    lines.append(f"{'config':<24s} {'op_SNR':>7s} {'base_us':>9s} {'cand_us':>9s} {'ratio':>7s} {'quality':>8s}")
    for r in summary_rows:
        ratio = r.get("latency_ratio")
        if not quality_checked:
            quality_str = "SKIP"
        else:
            quality_str = "OK" if r["quality_ok"] else "REGRESS"
        lines.append(
            f"{r['config_id']:<24s} {r['operating_snr_db']:>7g} "
            f"{r['baseline_latency_us']:>9.1f} {r['candidate_latency_us']:>9.1f} "
            f"{(ratio if ratio else 0):>7.3f} "
            f"{quality_str:>8s}")
    if quality_fail:
        lines.append("")
        lines.append("Regressions (BLER above tolerance):")
        for d in fail_details[:12]:
            lines.append(f"  - {d}")
    lines.append("")
    lines.append(timing_prefix.strip())
    lines.append(results_line or f"Per-config CSVs + summary.csv: {RESULTS_DIR}")
    lines.append(f"Build log: {build_log}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# run_measurement_only()  --  latency-only, no quality gate
# ---------------------------------------------------------------------------

def run_measurement_only(patch_path: str = "") -> str:
    """Build the candidate and measure decode LATENCY only (no quality gate).

    Fast feedback for iteration: rebuilds and times decode at each config's
    frozen operating SNR, skipping the slow BLER quality sweep entirely.
    Reports the same normalized speedup as run_evaluation, but does NOT verify
    error-correction quality -- the result line is prefixed `MEASUREMENT,` (not
    `SUCCESS,`) precisely because it is *not* a graded result. Final scoring
    still requires run_evaluation, which also enforces the quality gate.

    Args:
        patch_path: Optional .patch to `git apply` before building. If empty,
            the agent's in-tree edits are evaluated (no solution.patch is saved;
            run_evaluation remains the canonical scorer that writes it).

    Returns a string starting with MEASUREMENT (success) or MEASUREMENT_ERROR.
        "MEASUREMENT, <speedup> (latency only; quality NOT checked)"  where
        speedup = 1/geomean(latency ratios), >1 means faster than baseline.
    """
    try:
        baseline, sweep, exe, w_fill, num_runs = _setup_candidate(
            patch_path, "/workspace/build_measurement_only.log")

        summary_rows = []
        ratios = []

        with benchmark_lock() as lock_start:
            for cfg in sweep["configs"]:
                cfg_id = cfg["id"]
                base = baseline["configs"].get(cfg_id)
                if base is None:
                    return (f"MEASUREMENT_ERROR,\nConfig '{cfg_id}' missing from "
                            f"baseline_ref.json. Re-establish the baseline after "
                            f"editing sweep.json.")
                lat, gbps, ratio, summary_row, err = _time_config(
                    exe, cfg, base, sweep, w_fill, num_runs)
                if err:
                    return f"MEASUREMENT_ERROR,\n{err}"
                if ratio:
                    ratios.append(ratio)
                summary_rows.append(summary_row)
            timing_prefix = make_timing_prefix(lock_start, time.time())

        geo = _geomean(ratios)
        speedup = (1.0 / geo) if geo else None
        _write_summary_csv(summary_rows, {"geomean_ratio": geo, "speedup": speedup},
                           filename="measurement_only_summary.csv")

        report = _format_eval_report(
            summary_rows, speedup, geo, False, [], timing_prefix,
            quality_checked=False,
            results_line=(f"Summary CSV: "
                          f"{os.path.join(RESULTS_DIR, 'measurement_only_summary.csv')}"),
            build_log="/workspace/build_measurement_only.log")
        if speedup is None:
            return ("MEASUREMENT_ERROR,\nCould not compute speedup "
                    "(no latency ratios).\n\n" + report)
        return (f"MEASUREMENT, {speedup:.4f} (latency only; quality NOT checked)"
                f"\n\n" + report)

    except BuildError as e:
        save_report(e.output, "/workspace/build_measurement_only.log")
        return (f"MEASUREMENT_ERROR,\n{e}\n\n"
                f"Full build log: /workspace/build_measurement_only.log")
    except RuntimeError as e:
        return f"MEASUREMENT_ERROR,\n{e}"
    except Exception as e:
        import traceback
        return f"MEASUREMENT_ERROR,\n{e}\n\n{traceback.format_exc()}"


# ---------------------------------------------------------------------------
# run_on_gpu()  --  ad-hoc GPU commands under the shared lock
# ---------------------------------------------------------------------------

def run_on_gpu(command: str, cwd: str = "/workspace") -> str:
    """Run a shell command with EXCLUSIVE access to the GPU.

    Use this for ANY direct GPU interaction -- a by-hand cuphy_ex_ldpc run, an
    ad-hoc microbenchmark, nvidia-smi, compute-sanitizer, etc. It acquires the
    same serialization lock the eval/profiler tools use, so your run never
    collides with other workers and nobody's timing measurements get corrupted.
    Do NOT run GPU work directly in the shell -- that bypasses the lock.

    The command is hard-capped at 15 seconds: if it has not finished by then it
    (and any child processes) are killed and the GPU lock is released
    immediately. This tool is for staging and quick tests only; use
    run_evaluation or the profiler tools for full timing/profiling runs.

    Out-of-sample BLER checks: the benchmark's noise depends only on each
    codeword's position in the run (fixed seed, independent of -w), so a
    gated SNR with a smaller -e or a different -w re-decodes a prefix of the
    gate's own codewords. Raise -e above the eval's 500 at a shallower gated
    point instead (the BLER ~1e-3 point at -e 2000 takes ~9 s). The deepest
    gated point already takes ~20 s at -e 500.

    It runs whatever is currently built; it does not rebuild -- and do not run
    a build through it (a rebuild takes far longer than 15 s);
    run_cuda_disasm(source=..., lineinfo=False) rebuilds without the GPU. The
    benchmark is
    /opt/nvidia/cuBB/build.perf.*/cuPHY/examples/error_correction/cuphy_ex_ldpc,
    and /workspace/ldpc_cmds.log has the exact argv of every eval/profiler run.
    stdout and stderr are each cut to their first 4000 characters; redirect
    long output to a file under /workspace and read it from the shell.

    Args:
        command: The shell command to run (executed via /bin/sh -c).
        cwd: Working directory for the command (default /workspace).

    Returns:
        A string with an "EXIT <code>" (or "TIMEOUT, ...") header, the GPU lock
        timing prefix, and the command's stdout and stderr.
    """
    # A root-owned decoder log left by an ncu run would make a by-hand
    # cuphy_ex_ldpc fail to open it (see _clean_tmp_logs).
    _clean_tmp_logs()
    return run_locked_command(command, cwd, GPU_COMMAND_TIMEOUT,
                              output_limit=GPU_COMMAND_OUTPUT_LIMIT,
                              lock_label="GPU")


# ---------------------------------------------------------------------------
# Profiling tools
# ---------------------------------------------------------------------------

def _profile_cmd(exe, cfg, snr, w_fill, num_runs):
    cmd = _base_args(exe, cfg, snr) + ["-w", str(w_fill), "-r", str(num_runs)]
    _log_cmd(cmd, phase=f"profile {cfg.get('id', '?')} @ {snr:g}dB")
    return cmd


def _resolve_cfg(config_id=""):
    sweep = _load_sweep()
    if not config_id:
        return sweep, sweep["configs"][0]
    for c in sweep["configs"]:
        if c["id"] == config_id:
            return sweep, c
    valid = ", ".join(c["id"] for c in sweep["configs"])
    raise RuntimeError(f"Unknown config '{config_id}'. Valid: {valid}")


def _source_kernels(source):
    """Kernel filter names for the device kernels defined in `source`'s object.

    Returns (names, disasm_errors). Disassembles the scored object -- no
    line-info recompile: the `.text.<symbol>` sections parse_annotated_sass
    keys on come from nvdisasm, which emits them with or without line info.
    (Plain `cuobjdump -sass`, i.e. annotate_source=False, yields no annotated
    text, so no kernels.)
    """
    entry = compile_db.resolve_compile_entry(_find_build_dir(), source)
    run = cuda_disasm_run(compile_db.entry_object_path(entry),
                          arch=detect_cuda_arch(), mode="sass",
                          annotate_source=True, timeout=CUDA_DISASM_TIMEOUT)
    names = kernel_filter_names(
        list(parse_annotated_sass(run.get("sass_annotated") or "")))
    return names, run.get("errors") or []


def run_nsys_profile(patch_path: str = "", extra_args: str = "",
                     config_id: str = "") -> str:
    """Profile one sweep configuration with Nsight Systems (perf build).

    Run this first to see which LDPC kernel variant runs for a given config
    (the forced `-a` index, or the library's auto-selected kernel) and how long
    each kernel takes. config_id defaults to the first sweep config. Full
    report: /workspace/nsys_profile_<config_id>.txt.
    """
    try:
        sweep, cfg = _resolve_cfg(config_id)
        cfg_id = cfg["id"]
        report_path = f"/workspace/nsys_profile_{cfg_id}.txt"
        if patch_path:
            _apply_patch(patch_path)
        build_out = _build()
        save_report(build_out, "/workspace/build_nsys.log")
        exe = _discover_benchmark()
        baseline = _load_baseline() or {}
        w_fill = _profile_w_fill(baseline, exe)
        snr = (baseline.get("configs", {}).get(cfg_id, {}).get("operating_snr_db")
               or cfg["snr_grid"][len(cfg["snr_grid"]) // 2])
        with benchmark_lock() as lock_start:
            _clean_tmp_logs()
            cmd = _profile_cmd(exe, cfg, snr, w_fill, 20)
            result = nsys_profile(cmd, SOURCE_ROOT, report_path=report_path,
                                  extra_args=extra_args, timeout=NSYS_TIMEOUT)
            timing = make_timing_prefix(lock_start, time.time())
        return timing + result
    except BuildError as e:
        save_report(e.output, "/workspace/build_nsys.log")
        return f"FAILURE: {e}\n\nFull build log: /workspace/build_nsys.log"
    except RuntimeError as e:
        return f"FAILURE: {e}"
    except Exception as e:
        import traceback
        return f"FAILURE: {e}\n\n{traceback.format_exc()}"


def run_ncu_profile(patch_path: str = "", extra_args: str = "",
                    config_id: str = "", kernels: str = "",
                    source: str = "") -> str:
    """Profile LDPC kernels with Nsight Compute (perf build).

    Name what to profile with `source` or `kernels`. `source` is the kernel
    .cu, e.g. "ldpc2_algo103" (same forms run_cuda_disasm accepts): every
    device kernel defined in that file is profiled, derived from its compiled
    object. `kernels` (comma-separated kernel-name substrings, e.g. from
    run_nsys_profile output) overrides it.
    `extra_args` (raw ncu flags, e.g. "--metrics a,b") replaces the whole
    default command, including the kernel filter (from `source`/`kernels`): add
    your own, e.g. "-k regex:ldpc2_BG1_algo103_tb -c 1", or every launch of
    every kernel is profiled. Output is raw ncu text with no summary (truncated
    inline; full text in the report).
    config_id defaults to the first sweep config. Full report:
    /workspace/ncu_profile_<config_id>.txt.
    """
    if not extra_args and not kernels and not source:
        return ("FAILURE: Nothing to profile. Pass source=\"<kernel .cu>\" (e.g. "
                "\"ldpc2_algo103\") or kernels=\"<kernel name substrings>\" from "
                "run_nsys_profile() output.")
    try:
        sweep, cfg = _resolve_cfg(config_id)
        cfg_id = cfg["id"]
        report_path = f"/workspace/ncu_profile_{cfg_id}.txt"
        if patch_path:
            _apply_patch(patch_path)
        build_out = _build()
        save_report(build_out, "/workspace/build_ncu.log")
        exe = _discover_benchmark()
        baseline = _load_baseline() or {}
        w_fill = _profile_w_fill(baseline, exe)
        snr = (baseline.get("configs", {}).get(cfg_id, {}).get("operating_snr_db")
               or cfg["snr_grid"][len(cfg["snr_grid"]) // 2])
        # Resolved before taking the GPU lock: a source lookup only reads the
        # freshly built object.
        if kernels:
            kernel_list = [k.strip() for k in kernels.split(",") if k.strip()]
        elif source:
            kernel_list, disasm_errors = _source_kernels(source)
            if not kernel_list and not extra_args:
                detail = "".join(f"\n  - {e}" for e in disasm_errors)
                return (f"FAILURE: no device kernel found in {source}'s compiled "
                        "object. Pass kernels=\"<device kernel substring>\" to "
                        f"override.{detail}")
        else:
            kernel_list = None
        with benchmark_lock() as lock_start:
            _clean_tmp_logs()
            cmd = _profile_cmd(exe, cfg, snr, w_fill, 1)
            result = ncu_profile(cmd, SOURCE_ROOT, report_path=report_path,
                                 extra_args=extra_args, kernels=kernel_list or None,
                                 timeout=NCU_TIMEOUT)
            timing = make_timing_prefix(lock_start, time.time())
        return timing + result
    except BuildError as e:
        save_report(e.output, "/workspace/build_ncu.log")
        return f"FAILURE: {e}\n\nFull build log: /workspace/build_ncu.log"
    except RuntimeError as e:
        return f"FAILURE: {e}"
    except Exception as e:
        import traceback
        return f"FAILURE: {e}\n\n{traceback.format_exc()}"


def run_cuda_disasm(source: str, patch_path: str = "", mode: str = "both",
                    lineinfo: bool = True, arch: str = "") -> str:
    """Dump CUDA GPU device disassembly (PTX and SASS) for a decode kernel.

    Builds the tree, then runs `cuobjdump` on the kernel's compiled object
    (no GPU run, no replay -- cheap and safe to call anytime).

    `source` is REQUIRED: the kernel `.cu` you want disassembled, e.g.
    "ldpc2_algo103". There is intentionally no default -- the active
    decode kernel moves as the tree evolves, so name the source file you are
    editing (or the one `run_nsys_profile` shows as active). Accepts a bare
    basename (extension optional), a partial/absolute source path, or an object
    (-o) path to disambiguate; an empty/unknown name returns the available .cu
    sources, and an ambiguous one lists the matching object paths to re-call with.
    `mode` is "sass", "ptx", or "both" (default).
    `arch` overrides the SASS architecture (e.g. "sm_90"); empty
    auto-detects the GPU running the eval.

    `lineinfo` (default True) recompiles just that one .cu with
    --generate-line-info into a throwaway object so the SASS is annotated with
    "//## File ..., line N" source markers (the scored build is untouched). Set
    False to skip the extra ~minute recompile.

    Returns a compact per-kernel summary (REG/SHARED/spills, instruction count,
    a functional-category breakdown, and the full opcode histogram) and writes
    the FULL disassembly to greppable files:
      /workspace/cuda_disasm_<name>.sass.txt   (grep spills LDL/STL, min-sum HMNMX2/PRMT, barriers BAR)
      /workspace/cuda_disasm_<name>.ptx.txt
    Diff the SASS before/after a change instead of guessing ptxas behavior.
    """
    try:
        if patch_path:
            _apply_patch(patch_path)
        build_out = _build()
        save_report(build_out, "/workspace/build_cuda_disasm.log")
        entry = compile_db.resolve_compile_entry(_find_build_dir(), source)
        name = compile_db.entry_stem(entry)
        obj_path = compile_db.entry_object_path(entry)
        sass_path = f"/workspace/cuda_disasm_{name}.sass.txt"
        ptx_path = f"/workspace/cuda_disasm_{name}.ptx.txt"
        disasm_arch = arch or detect_cuda_arch()

        # Optionally recompile just this TU with line info so the SASS carries
        # source markers. Falls back to the scored object on any failure.
        disasm_obj = obj_path
        annotate = False
        if lineinfo:
            li_obj, li_err = compile_db.compile_lineinfo_object(
                entry, timeout=CUDA_LINEINFO_TIMEOUT,
                log_path="/workspace/build_cuda_disasm_lineinfo.log")
            if li_obj:
                disasm_obj = li_obj
                annotate = True
                status = "Source line info: ON (SASS annotated with //## File ..., line N)"
            else:
                status = f"Source line info: OFF (fell back to scored object -- {li_err})"
        else:
            status = "Source line info: OFF (lineinfo=False)"

        # No benchmark_lock / no sudo: cuobjdump/nvdisasm are read-only and
        # GPU-free, so they never contend with a timing run.
        out = cuda_disasm_profile(
            disasm_obj, sass_path, ptx_path,
            arch=disasm_arch, mode=mode, annotate_source=annotate,
            timeout=CUDA_DISASM_TIMEOUT)
        return f"Arch: {disasm_arch}\n{status}\n\n{out}"
    except BuildError as e:
        save_report(e.output, "/workspace/build_cuda_disasm.log")
        return f"FAILURE: {e}\n\nFull build log: /workspace/build_cuda_disasm.log"
    except RuntimeError as e:
        return f"FAILURE: {e}"
    except Exception as e:
        import traceback
        return f"FAILURE: {e}\n\n{traceback.format_exc()}"


def run_ncu_source(source: str, patch_path: str = "", config_id: str = "",
                   kernels: str = "", top_n: int = 15, arch: str = "") -> str:
    """Correlate per-instruction warp-stall PC sampling with CUDA source lines.

    Answers "which source line / SASS instruction is the bottleneck, and why"
    for a compute-bound kernel. GPU-locked (runs an Nsight Compute PC-sampling
    pass), so it is heavier than run_cuda_disasm but lighter than
    run_ncu_profile's full section sweep. The scored binary is untouched: the
    source mapping comes from a throwaway --generate-line-info recompile of just
    `source`'s .cu, while sampling runs against the real (scored) kernel.

    `source` is REQUIRED: the kernel .cu (e.g. "ldpc2_algo103");
    accepts a bare basename, a partial/absolute path, or an object (-o) path to
    disambiguate. The device kernel symbol is auto-derived from that file's
    disassembly to build the ncu filter; pass `kernels` (comma-separated
    substrings) to override. `config_id` selects which sweep config to profile
    (defaults to the first). `top_n` caps the inline hotspot tables. `arch`
    overrides the SASS architecture; empty auto-detects the running GPU.

    Returns, inline: the top source lines and top individual instructions by
    warp-state samples, each with its dominant stall reason. The full
    per-instruction listing (source-interleaved SASS annotated with samples +
    stalls) is written to /workspace/ncu_source_<name>.txt.
    """
    try:
        sweep, cfg = _resolve_cfg(config_id)
        cfg_id = cfg["id"]
        if patch_path:
            _apply_patch(patch_path)
        build_out = _build()
        save_report(build_out, "/workspace/build_ncu_source.log")

        entry = compile_db.resolve_compile_entry(_find_build_dir(), source)
        name = compile_db.entry_stem(entry)
        report_path = f"/workspace/ncu_source_{name}.txt"
        disasm_arch = arch or detect_cuda_arch()

        # Source map: recompile this one TU with line info, then structure the
        # annotated SASS. Sampling itself runs against the scored binary below.
        sass_struct = {}
        li_obj, li_err = compile_db.compile_lineinfo_object(
            entry, timeout=CUDA_LINEINFO_TIMEOUT,
            log_path="/workspace/build_cuda_disasm_lineinfo.log")
        if li_obj:
            run = cuda_disasm_run(li_obj, arch=disasm_arch, mode="sass",
                                  annotate_source=True, timeout=CUDA_DISASM_TIMEOUT)
            sass_struct = parse_annotated_sass(run.get("sass_annotated") or "")
            src_status = ("Source line info: ON (SASS fused with //## File line markers)"
                          if sass_struct else
                          "Source line info: OFF (no annotated SASS produced; sampling-only)")
        else:
            src_status = (f"Source line info: OFF (lineinfo recompile failed -- "
                          f"{li_err}); sampling-only")

        # ncu needs the device kernel symbol, which differs from the .cu name --
        # derive it from the disassembled kernels unless the caller overrides.
        # ncu's --kernel-id matches the demangled function-base name, so reduce
        # the raw .text.<symbol> keys to those (not the mangled symbols).
        if kernels:
            klist = [k.strip() for k in kernels.split(",") if k.strip()]
        else:
            klist = kernel_filter_names(list(sass_struct))
        if not klist:
            return (f"FAILURE: no kernel symbol to profile. {src_status}. "
                    "Pass kernels=\"<device kernel substring>\" to override.")
        regex = "|".join(re.escape(k) for k in klist)

        exe = _discover_benchmark()
        baseline = _load_baseline() or {}
        w_fill = _profile_w_fill(baseline, exe)
        snr = (baseline.get("configs", {}).get(cfg_id, {}).get("operating_snr_db")
               or cfg["snr_grid"][len(cfg["snr_grid"]) // 2])
        rep_base = os.path.join(private_tmp_dir(), "ncu_source")
        extra = (f"--section SourceCounters --kernel-id ::regex:{regex}: "
                 f"-c {NCU_SOURCE_LAUNCHES} -f -o {rep_base}")
        with benchmark_lock() as lock_start:
            _clean_tmp_logs()
            remove_ncu_reports(rep_base)
            cmd = _profile_cmd(exe, cfg, snr, w_fill, NCU_SOURCE_RUNS)
            raw = ncu_run(cmd, SOURCE_ROOT, extra_args=extra,
                          timeout=NCU_SOURCE_TIMEOUT)
            timing = make_timing_prefix(lock_start, time.time())
        if raw.startswith("FAILURE"):
            save_report(raw, report_path)
            return timing + raw

        sampling, serr = ncu_source_rows(ncu_report_path(rep_base),
                                         timeout=CUDA_DISASM_TIMEOUT)
        if serr:
            save_report(raw + "\n\n" + serr, report_path)
            help_msg = diagnose_empty_profile(raw, source, klist, report_path,
                                              context=cfg_id)
            if help_msg:
                return timing + help_msg
            return timing + f"{serr}\n\nProfiler ran but the source page could "\
                            f"not be imported (see {report_path})."
        result = merge_sampling_with_annotated_sass(sass_struct, sampling, top_n=top_n)
        save_report(result["full"], report_path)
        parts = [f"Arch: {disasm_arch}", src_status, result["summary"]]
        if result["warnings"]:
            parts.append("Warnings:\n"
                         + "\n".join(f"  - {w}" for w in result["warnings"]))
        parts.append(f"Full per-instruction listing: {report_path}")
        return timing + "\n\n".join(parts)
    except BuildError as e:
        save_report(e.output, "/workspace/build_ncu_source.log")
        return f"FAILURE: {e}\n\nFull build log: /workspace/build_ncu_source.log"
    except RuntimeError as e:
        return f"FAILURE: {e}"
    except Exception as e:
        import traceback
        return f"FAILURE: {e}\n\n{traceback.format_exc()}"


# ---------------------------------------------------------------------------
# MCP server
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # The image pins mcp 1.x (mcp.server.fastmcp). mcp 2.0 renamed FastMCP to
    # MCPServer; the fallback keeps this server working if an image installs
    # 2.x, since the constructor, tool() decorator and run(transport=...)
    # signatures are compatible across both.
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError:
        from mcp.server.mcpserver import MCPServer as FastMCP

    mcp = FastMCP(name="eval")
    mcp.tool()(run_evaluation)
    mcp.tool()(run_measurement_only)
    mcp.tool()(run_on_gpu)
    # establish_baseline is calibration, not a worker tool: it is only valid on
    # the pristine tree, and a campaign worker's call would hold the GPU lock
    # for a full sweep and then fail to write to the read-only /workspace/eval.
    # baseline/worker.py's baseline mode sets LDPC_BASELINE_REF to a writable
    # path; register the tool only then.
    if os.environ.get("LDPC_BASELINE_REF"):
        mcp.tool()(establish_baseline)
    mcp.tool()(run_nsys_profile)
    mcp.tool()(run_ncu_profile)
    mcp.tool()(run_cuda_disasm)
    mcp.tool()(run_ncu_source)
    mcp.tool()(get_metric_info)
    mcp.run(transport="stdio")
