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

"""MCP eval server for the in-place PDSCH TX setup optimization task.

Wraps the existing cuphy_ex_pdsch_tx_multi_cell benchmark binary.
The agent modifies source files in the cuPHY tree; this server rebuilds
libcuphy.so, runs the benchmark across the configured perf patterns,
parses CPU-Setup timing + correctness ref-checks, and saves the agent's
changes as a git patch. Set FOCUS_PATTERNS to restrict to a family or subset
(e.g. "103" for all 103_* patterns, "79_a,79_b" for specific variants).

Usage as MCP server:  python mcp_server.py
Usage as module:      from mcp_server import run_evaluation, get_metric_info
"""

import json
import os
import re
import shutil
import signal
import subprocess
import time

import sys
sys.path.insert(0, "/workspace")
from mcp_utils.nsys import nsys_profile
from mcp_utils.ncu import ncu_profile
from mcp_utils.perf import perf_stat_profile, perf_report_profile, perf_annotate_profile
from mcp_utils.locks import benchmark_lock, build_slot
from mcp_utils.helpers import save_report, make_timing_prefix

SOURCE_ROOT = "/opt/nvidia/cuBB"
BUILD_SH = "/workspace/eval/build.sh"
BENCHMARK_ITERATIONS = 500

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIGS_DIR = os.path.join(EVAL_DIR, "configs")

PATTERN_CONFIGS = [
    {"name": "103_a", "desc": "20C 4T4R, 6UE FDM x 4L, sym1-12 + TRS/CQI",   "yaml": os.path.join(CONFIGS_DIR, "103_a.yaml"), "cells": 20},
    {"name": "103_b", "desc": "20C 4T4R, 6UE FDM x 4L, sym1-13 + TRS",       "yaml": os.path.join(CONFIGS_DIR, "103_b.yaml"), "cells": 20},
    {"name": "103_c", "desc": "20C 4T4R, 6UE FDM x 4L, sym1-5 S-slot",       "yaml": os.path.join(CONFIGS_DIR, "103_c.yaml"), "cells": 20},
    {"name": "79_a",  "desc": "6C mMIMO, 16UE x 253PRB 1L, sym1-13 SSB",     "yaml": os.path.join(CONFIGS_DIR, "79_a.yaml"),  "cells": 6},
    {"name": "79_b",  "desc": "6C mMIMO, 16UE x 273PRB 1L, sym2-13",         "yaml": os.path.join(CONFIGS_DIR, "79_b.yaml"),  "cells": 6},
    {"name": "79_c",  "desc": "6C mMIMO, 16UE x 273PRB 1L, sym1-5 short",    "yaml": os.path.join(CONFIGS_DIR, "79_c.yaml"),  "cells": 6},
    {"name": "79_d",  "desc": "6C mMIMO, 16UE x 273PRB 1L, sym1-13 bulk",    "yaml": os.path.join(CONFIGS_DIR, "79_d.yaml"),  "cells": 6},
    {"name": "79_e",  "desc": "6C mMIMO, 16+1UE x 265+8PRB 1L, CCH",         "yaml": os.path.join(CONFIGS_DIR, "79_e.yaml"),  "cells": 6},
]

_ALL_PATTERN_CONFIGS = list(PATTERN_CONFIGS)
_FOCUS = os.getenv("FOCUS_PATTERNS", "").strip()
if _FOCUS:
    _focus_set = {p.strip() for p in _FOCUS.split(",")}
    _matched = [c for c in _ALL_PATTERN_CONFIGS
                if c["name"] in _focus_set
                or any(c["name"].startswith(f + "_") for f in _focus_set)]
    _requested_exact = _focus_set - {c["name"] for c in _ALL_PATTERN_CONFIGS}
    _has_prefix = {f for f in _requested_exact
                   if any(c["name"].startswith(f + "_") for c in _ALL_PATTERN_CONFIGS)}
    _unknown = _requested_exact - _has_prefix
    if _unknown:
        raise RuntimeError(f"FOCUS_PATTERNS: unknown pattern(s): {_unknown}")
    PATTERN_CONFIGS = _matched

BUILD_TIMEOUT = 900
BENCHMARK_TIMEOUT = 600
NSYS_TIMEOUT = 900
NCU_TIMEOUT = 1200
PERF_TIMEOUT = 300
PERF_RECORD_TIMEOUT = 300
PERF_OUTPUT_LIMIT = 6000
PERF_ITERATIONS = 100

MAX_CONCURRENT_BUILDS = 7

DIAGNOSTIC_OUTPUT_LIMIT = 2000


def _metric_description():
    n = len(PATTERN_CONFIGS)
    labels = ", ".join(c["name"] for c in PATTERN_CONFIGS)
    if n == 1:
        c = PATTERN_CONFIGS[0]
        return (
            f"Average CPU-Setup time (microseconds) for cuphySetupPdschTx "
            f"on pattern {c['name']} ({c['desc']}). "
            f"Runs with -s 2 -k -g -r 500. Lower is better."
        )
    return (
        f"Sum of average CPU-Setup times (microseconds) for cuphySetupPdschTx "
        f"across {n} patterns: {labels}. "
        f"Each pattern runs with -s 2 -k -g -r 500. Lower is better."
    )


METRIC_INFO = {
    "higher_is_better": False,
    "metric_name": "total_cpu_setup_us",
    "description": _metric_description(),
}


def _discover_build_dir():
    build_dirs = sorted(
        entry for entry in os.listdir(SOURCE_ROOT)
        if entry.startswith("build.") and os.path.isdir(os.path.join(SOURCE_ROOT, entry))
    )
    if len(build_dirs) != 1:
        raise RuntimeError(
            f"Expected exactly one build.* directory under {SOURCE_ROOT}, "
            f"found {len(build_dirs)}: {build_dirs}"
        )
    return os.path.join(SOURCE_ROOT, build_dirs[0])


def _discover_benchmark():
    build_dir = _discover_build_dir()
    benchmark = os.path.join(
        build_dir,
        "cuPHY/examples/pdsch_tx_multi_cell/cuphy_ex_pdsch_tx_multi_cell",
    )
    if not os.path.isfile(benchmark):
        raise RuntimeError(f"Benchmark binary not found: {benchmark}")
    return benchmark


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
    jobs = max(1, os.cpu_count() // MAX_CONCURRENT_BUILDS)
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


def _clear_benchmark_tmp_files():
    """Remove nvlog output that may be owned by a previous run's user."""
    subprocess.run(
        "sudo rm -f /tmp/pdsch_tx_multicell.log*",
        shell=True,
        check=False,
    )


def _run_benchmark(yaml_path, pattern_name):
    benchmark = _discover_benchmark()
    cmd = [
        benchmark,
        "-i", yaml_path,
        "-s", "2",
        "-k",
        "-g",
        "-m", "1",
        "-r", str(BENCHMARK_ITERATIONS),
    ]
    log_path = f"/workspace/benchmark_{pattern_name}.log"
    _clear_benchmark_tmp_files()
    run_start = time.time()
    try:
        result = subprocess.run(
            cmd, cwd=SOURCE_ROOT,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, timeout=BENCHMARK_TIMEOUT,
        )
    except subprocess.TimeoutExpired as e:
        output = e.stdout or ""
        save_report(output, log_path)
        return None, make_timing_prefix(run_start, time.time()), output
    save_report(result.stdout, log_path)
    return result, make_timing_prefix(run_start, time.time()), result.stdout


def _parse_metric(stdout):
    matches = re.findall(
        r'--> Slot # (\d+):.*?CPU-Setup\s+([\d.]+)\s+us',
        stdout,
    )
    if not matches:
        return None
    return sum(float(setup_us) for _, setup_us in matches)


def _check_correctness(stdout, expected_cells):
    stages = []

    crc_counts = re.findall(r'CRC Error Count:\s*(\d+)', stdout)
    crc_total = sum(int(c) for c in crc_counts)
    if len(crc_counts) < expected_cells:
        return False, (
            f"INCOMPLETE REF-CHECK: Expected {expected_cells} CRC results, "
            f"got {len(crc_counts)} (binary may have crashed)"
        )
    if crc_total > 0:
        stages.append(f"CRC: {crc_total} errors across {sum(1 for c in crc_counts if int(c) > 0)} cell(s)")

    ldpc_counts = re.findall(r'LDPC Error Count:\s*(\d+)', stdout)
    ldpc_total = sum(int(c) for c in ldpc_counts)
    if len(ldpc_counts) < expected_cells:
        return False, (
            f"INCOMPLETE REF-CHECK: Expected {expected_cells} LDPC results, "
            f"got {len(ldpc_counts)} (binary may have crashed)"
        )
    if ldpc_total > 0:
        stages.append(f"LDPC: {ldpc_total} errors across {sum(1 for c in ldpc_counts if int(c) > 0)} cell(s)")

    mod_counts = re.findall(r'Found\s+(\d+)\s+mismatched QAM symbols', stdout)
    mod_skips = len(re.findall(r'No comparison because at least one UE has precoding enabled', stdout))
    mod_total = sum(int(c) for c in mod_counts)
    mod_lines = len(mod_counts) + mod_skips
    if mod_skips == 0 and mod_lines < expected_cells:
        return False, (
            f"INCOMPLETE REF-CHECK: Expected {expected_cells} modulation results, "
            f"got {mod_lines} (binary may have crashed)"
        )
    if mod_total > 0:
        stages.append(f"Modulation: {mod_total} mismatched QAM symbols across {sum(1 for c in mod_counts if int(c) > 0)} cell(s)")

    tx_counts = re.findall(r'PDSCH:\s+Found\s+(\d+)\s+mismatched symbols', stdout)
    tx_total = sum(int(c) for c in tx_counts)
    if len(tx_counts) < expected_cells:
        return False, (
            f"INCOMPLETE REF-CHECK: Expected {expected_cells} Tx Data results, "
            f"got {len(tx_counts)} (binary may have crashed)"
        )
    if tx_total > 0:
        stages.append(f"Tx Data: {tx_total} mismatched symbols across {sum(1 for c in tx_counts if int(c) > 0)} cell(s)")

    error_lines = re.findall(r'Error!.*', stdout)
    if error_lines:
        stages.append(f"Fatal errors detected: {error_lines[0][:200]}")

    if stages:
        return False, "CORRECTNESS FAILURE:\n  " + "\n  ".join(stages)

    return True, f"CORRECTNESS PASS: {len(crc_counts)} cells validated (CRC, LDPC, modulation, Tx data)"


def _save_patch():
    try:
        result = subprocess.run(
            ["git", "diff", "HEAD"],
            cwd=SOURCE_ROOT, capture_output=True, text=True, timeout=30,
        )
        patch = result.stdout
        if patch.strip():
            with open("/workspace/solution.patch", "w") as f:
                f.write(patch)
    except Exception:
        pass


def _log_footer(patterns_run):
    paths = ["/workspace/build_eval.log"]
    for pat in patterns_run:
        paths.append(f"/workspace/benchmark_{pat}.log")
    return "\nLogs: " + ", ".join(paths) + "\n"


def _format_completed_patterns(results):
    if not results:
        return ""
    lines = ["Patterns completed before failure:"]
    for r in results:
        lines.append(f"  {r['name']:<6s} ({r['desc']}):  {r['metric']:>8.2f} us  {r['correctness']}")
    return "\n".join(lines) + "\n"


def _format_all_patterns(results, total):
    lines = ["Per-pattern breakdown:"]
    for r in results:
        lines.append(f"  {r['name']:<6s} ({r['desc']}):  {r['metric']:>8.2f} us  {r['correctness']}")
    lines.append(f"\nTotal (sum of all evaluated patterns): {total:.2f} us")
    return "\n".join(lines)


def _resolve_pattern_yaml(pattern=""):
    if not pattern:
        return PATTERN_CONFIGS[0]["yaml"]
    for config in PATTERN_CONFIGS:
        if config["name"] == pattern:
            return config["yaml"]
    family_matches = [
        config for config in PATTERN_CONFIGS
        if config["name"].startswith(pattern + "_")
    ]
    if family_matches:
        return family_matches[0]["yaml"]
    valid = ", ".join(c["name"] for c in PATTERN_CONFIGS)
    raise RuntimeError(f"Unknown pattern '{pattern}'. Valid patterns: {valid}")


def _evaluate(patch_path: str = "") -> str:
    patterns_run = []
    try:
        if patch_path:
            _apply_patch(patch_path)
        # After applying a patch too: `git apply --index` stages its new files,
        # so anything still untracked is not part of the patch.
        untracked = _untracked_sources_failure()
        if untracked:
            return untracked

        build_output = _build()
        save_report(build_output, "/workspace/build_eval.log")

        with benchmark_lock() as lock_start:
            pattern_results = []
            for config in PATTERN_CONFIGS:
                name = config["name"]
                desc = config["desc"]
                yaml_path = config["yaml"]
                expected_cells = config["cells"]

                if not os.path.isfile(yaml_path):
                    return (
                        f"FAILURE,\nConfig YAML not found: {yaml_path}\n\n"
                        + _format_completed_patterns(pattern_results)
                        + _log_footer(patterns_run)
                    )

                run_result, timing_prefix, output = _run_benchmark(yaml_path, name)
                patterns_run.append(name)

                if run_result is None:
                    return (
                        f"FAILURE,\nPattern {name}: benchmark timed out after {BENCHMARK_TIMEOUT}s.\n\n"
                        f"{timing_prefix}"
                        + _format_completed_patterns(pattern_results)
                        + _log_footer(patterns_run)
                    )

                if run_result.returncode != 0:
                    correctness_passed, correctness_summary = _check_correctness(output, expected_cells)
                    return (
                        f"FAILURE,\nPattern {name}: benchmark exited with code {run_result.returncode}.\n"
                        f"{correctness_summary}\n\n"
                        f"{timing_prefix}"
                        f"output (tail):\n{output[-DIAGNOSTIC_OUTPUT_LIMIT:]}\n\n"
                        + _format_completed_patterns(pattern_results)
                        + _log_footer(patterns_run)
                    )

                correctness_passed, correctness_summary = _check_correctness(output, expected_cells)

                if not correctness_passed:
                    return (
                        f"FAILURE,\nPattern {name} ({desc}): {correctness_summary}\n\n"
                        f"{timing_prefix}"
                        f"output (tail):\n{output[-DIAGNOSTIC_OUTPUT_LIMIT:]}\n\n"
                        + _format_completed_patterns(pattern_results)
                        + _log_footer(patterns_run)
                    )

                metric = _parse_metric(output)
                if metric is None:
                    return (
                        f"FAILURE,\nPattern {name}: could not parse CPU-Setup metric.\n"
                        f"{correctness_summary}\n\n"
                        f"{timing_prefix}{output[:DIAGNOSTIC_OUTPUT_LIMIT]}\n\n"
                        + _format_completed_patterns(pattern_results)
                        + _log_footer(patterns_run)
                    )

                pattern_results.append({
                    "name": name,
                    "desc": desc,
                    "metric": metric,
                    "correctness": "PASS" if correctness_passed else "FAIL",
                })

        if not patch_path:
            _save_patch()

        total_metric = sum(r["metric"] for r in pattern_results)
        return (
            f"SUCCESS, {total_metric:.2f}\n\n"
            + _format_all_patterns(pattern_results, total_metric)
            + _log_footer(patterns_run)
        )

    except BuildError as e:
        save_report(e.output, "/workspace/build_eval.log")
        return f"FAILURE,\n{e}" + _log_footer(patterns_run)
    except RuntimeError as e:
        return f"FAILURE,\n{e}" + _log_footer(patterns_run)
    except Exception as e:
        import traceback
        return f"FAILURE,\nERROR: {e}\n\n{traceback.format_exc()}" + _log_footer(patterns_run)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_evaluation(patch_path: str = "") -> str:
    """Run the evaluation across all configured perf patterns.

    When called with no arguments (by workers): builds libcuphy, runs the
    benchmark for each pattern, checks correctness, saves a git patch.

    When called with patch_path (by post-hoc eval): applies the patch to a
    clean source tree first, then builds and benchmarks.

    Either way, the evaluation is refused before building while the tree has
    untracked source files, since solution.patch would omit them.

    Returns:
        A string starting with SUCCESS or FAILURE.
        SUCCESS format: "SUCCESS, <total_cpu_setup_us>"
        FAILURE format: "FAILURE, <error>"
    """
    return _evaluate(patch_path)


def run_nsys_profile(patch_path: str = "", extra_args: str = "", pattern: str = "") -> str:
    """Profile using Nsight Systems (nsys).

    With default args, returns a CPU-focused summary: CUDA API call breakdown
    (which driver calls consume CPU time), GPU kernel summary (what setup
    launches), and CPU sampling by module (where CPU time is spent).
    Full report is saved to /workspace/nsys_profile_<pattern>.txt.

    Args:
        patch_path: Optional patch to apply before profiling.
        extra_args: Nsys flags. Pass "" for defaults.
        pattern: Pattern to profile. Defaults to first configured pattern.
    """
    pattern_name = pattern or PATTERN_CONFIGS[0]["name"]
    report_path = f"/workspace/nsys_profile_{pattern_name}.txt"

    try:
        if patch_path:
            _apply_patch(patch_path)

        yaml_path = _resolve_pattern_yaml(pattern)
        build_output = _build()
        save_report(build_output, "/workspace/build_nsys.log")

        with benchmark_lock() as lock_start:
            benchmark = _discover_benchmark()
            bench_args = ["-i", yaml_path, "-s", "2", "-k", "-g", "-m", "1", "-r", "10"]
            _clear_benchmark_tmp_files()

            default_nsys_args = [
                "profile", "--sample=process-tree", "--backtrace=dwarf",
                "--trace=cuda,nvtx,osrt", "--stats=true",
                "-o", "/tmp/nsys_report", "--force-overwrite=true",
            ]

            result = nsys_profile(
                [benchmark] + bench_args, cwd=SOURCE_ROOT,
                report_path=report_path,
                extra_args=extra_args,
                timeout=NSYS_TIMEOUT,
                default_nsys_args=default_nsys_args,
            )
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


def run_ncu_profile(patch_path: str = "", extra_args: str = "", pattern: str = "", kernels: str = "") -> str:
    """Profile one or more CUDA kernels using Nsight Compute (ncu).

    Returns structured per-kernel performance summaries. Use kernel names
    from the nsys summary (run_nsys_profile).

    Args:
        patch_path: Optional patch to apply before profiling.
        extra_args: Raw ncu flags (escape hatch). When set, kernels is ignored.
        pattern: Pattern to profile. Defaults to first configured pattern.
        kernels: Comma-separated kernel name substrings to profile.
    """
    pattern_name = pattern or PATTERN_CONFIGS[0]["name"]
    report_path = f"/workspace/ncu_profile_{pattern_name}.txt"

    try:
        if patch_path:
            _apply_patch(patch_path)

        yaml_path = _resolve_pattern_yaml(pattern)
        build_output = _build()
        save_report(build_output, "/workspace/build_ncu.log")

        with benchmark_lock() as lock_start:
            benchmark = _discover_benchmark()
            bench_args = ["-i", yaml_path, "-s", "2", "-k", "-g", "-m", "1", "-r", "10"]
            _clear_benchmark_tmp_files()

            kernel_list = (
                [k.strip() for k in kernels.split(",") if k.strip()]
                if kernels
                else ["convert_bits_to_bits_kernel"]
            )

            result = ncu_profile(
                [benchmark] + bench_args, cwd=SOURCE_ROOT,
                report_path=report_path,
                extra_args=extra_args,
                kernels=kernel_list if not extra_args else None,
                timeout=NCU_TIMEOUT,
                replay_mode="application",
            )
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


def run_perf_profile(pattern: str = "", extra_args: str = "") -> str:
    """Profile with perf stat -d (detailed hardware counters).

    Shows cycles, IPC, L1/LLC cache miss rates, branch misses, and
    top-down analysis (frontend/backend bound). Useful for classifying
    whether a CPU bottleneck is compute-bound, memory-bound, or
    frontend-bound.

    Args:
        pattern: Pattern to profile. Defaults to first configured pattern.
        extra_args: Raw perf flags (escape hatch). Overrides default perf stat -d.
    """
    pattern_name = pattern or PATTERN_CONFIGS[0]["name"]
    report_path = f"/workspace/perf_stat_{pattern_name}.txt"

    try:
        yaml_path = _resolve_pattern_yaml(pattern)
        build_output = _build()
        save_report(build_output, "/workspace/build_perf.log")

        with benchmark_lock() as lock_start:
            benchmark = _discover_benchmark()
            bench_args = ["-i", yaml_path, "-s", "2", "-k", "-g", "-m", "1",
                          "-r", str(PERF_ITERATIONS)]
            _clear_benchmark_tmp_files()

            result = perf_stat_profile(
                [benchmark] + bench_args, SOURCE_ROOT, report_path,
                extra_args=extra_args, timeout=PERF_TIMEOUT,
                limit=PERF_OUTPUT_LIMIT)
            timing = make_timing_prefix(lock_start, time.time())

        return timing + result

    except BuildError as e:
        save_report(e.output, "/workspace/build_perf.log")
        return f"FAILURE: {e}\n\nFull build log: /workspace/build_perf.log"
    except RuntimeError as e:
        return f"FAILURE: {e}"
    except Exception as e:
        import traceback
        return f"FAILURE: {e}\n\n{traceback.format_exc()}"


def run_perf_hotspots(pattern: str = "") -> str:
    """Profile function-level CPU hotspots using perf record + perf report.

    Shows which functions consume the most CPU cycles during setup.
    Runs 100 benchmark iterations to collect enough samples.

    Args:
        pattern: Pattern to profile. Defaults to first configured pattern.
    """
    pattern_name = pattern or PATTERN_CONFIGS[0]["name"]
    report_path = f"/workspace/perf_cycles_u_{pattern_name}.txt"

    try:
        yaml_path = _resolve_pattern_yaml(pattern)
        build_output = _build()
        save_report(build_output, "/workspace/build_perf.log")

        with benchmark_lock() as lock_start:
            benchmark = _discover_benchmark()
            bench_args = ["-i", yaml_path, "-s", "2", "-k", "-g", "-m", "1",
                          "-r", str(PERF_ITERATIONS)]
            _clear_benchmark_tmp_files()

            result = perf_report_profile(
                [benchmark] + bench_args, SOURCE_ROOT, "/workspace/.perf",
                report_path, event="cycles:u", timeout=PERF_RECORD_TIMEOUT,
                limit=PERF_OUTPUT_LIMIT,
                output_path=f"/tmp/perf_{pattern_name}.data")
            timing = make_timing_prefix(lock_start, time.time())

        return timing + result

    except BuildError as e:
        save_report(e.output, "/workspace/build_perf.log")
        return f"FAILURE: {e}\n\nFull build log: /workspace/build_perf.log"
    except RuntimeError as e:
        return f"FAILURE: {e}"
    except Exception as e:
        import traceback
        return f"FAILURE: {e}\n\n{traceback.format_exc()}"


def run_perf_cache_misses(pattern: str = "") -> str:
    """Profile per-function cache miss attribution using perf record + perf report.

    Shows which functions cause the most cache misses. Compare with
    run_perf_hotspots to identify whether a function is memory-bound
    or compute-bound.

    Args:
        pattern: Pattern to profile. Defaults to first configured pattern.
    """
    pattern_name = pattern or PATTERN_CONFIGS[0]["name"]
    report_path = f"/workspace/perf_cache_misses_u_{pattern_name}.txt"

    try:
        yaml_path = _resolve_pattern_yaml(pattern)
        build_output = _build()
        save_report(build_output, "/workspace/build_perf.log")

        with benchmark_lock() as lock_start:
            benchmark = _discover_benchmark()
            bench_args = ["-i", yaml_path, "-s", "2", "-k", "-g", "-m", "1",
                          "-r", str(PERF_ITERATIONS)]
            _clear_benchmark_tmp_files()

            result = perf_report_profile(
                [benchmark] + bench_args, SOURCE_ROOT, "/workspace/.perf",
                report_path, event="cache-misses:u", timeout=PERF_RECORD_TIMEOUT,
                limit=PERF_OUTPUT_LIMIT,
                output_path=f"/tmp/perf_{pattern_name}.data")
            timing = make_timing_prefix(lock_start, time.time())

        return timing + result

    except BuildError as e:
        save_report(e.output, "/workspace/build_perf.log")
        return f"FAILURE: {e}\n\nFull build log: /workspace/build_perf.log"
    except RuntimeError as e:
        return f"FAILURE: {e}"
    except Exception as e:
        import traceback
        return f"FAILURE: {e}\n\n{traceback.format_exc()}"


def run_perf_annotate(pattern: str = "", symbol: str = "") -> str:
    """Annotate a specific function with per-instruction cycle attribution.

    Shows where within a function CPU time is spent. Use run_perf_hotspots
    first to identify the hot function, then pass its name here.

    Args:
        pattern: Pattern to profile. Defaults to first configured pattern.
        symbol: Function name to annotate (required). Run run_perf_hotspots
                first to find the top function, then pass its name here.
    """
    if not symbol:
        return "FAILURE: symbol is required. Run run_perf_hotspots first to identify the hot function."

    pattern_name = pattern or PATTERN_CONFIGS[0]["name"]
    report_path = f"/workspace/perf_annotate_{pattern_name}.txt"

    try:
        yaml_path = _resolve_pattern_yaml(pattern)
        build_output = _build()
        save_report(build_output, "/workspace/build_perf.log")

        with benchmark_lock() as lock_start:
            benchmark = _discover_benchmark()
            bench_args = ["-i", yaml_path, "-s", "2", "-k", "-g", "-m", "1",
                          "-r", str(PERF_ITERATIONS)]
            _clear_benchmark_tmp_files()

            result = perf_annotate_profile(
                [benchmark] + bench_args, SOURCE_ROOT, "/workspace/.perf",
                report_path, symbol, event="cycles:u",
                timeout=PERF_RECORD_TIMEOUT, limit=PERF_OUTPUT_LIMIT,
                output_path=f"/tmp/perf_{pattern_name}.data")
            timing = make_timing_prefix(lock_start, time.time())

        return timing + result

    except BuildError as e:
        save_report(e.output, "/workspace/build_perf.log")
        return f"FAILURE: {e}\n\nFull build log: /workspace/build_perf.log"
    except RuntimeError as e:
        return f"FAILURE: {e}"
    except Exception as e:
        import traceback
        return f"FAILURE: {e}\n\n{traceback.format_exc()}"


_EVAL_GPUS_CACHE = None


def _eval_gpus():
    """GPUs visible to this eval container, queried once per server process."""
    global _EVAL_GPUS_CACHE
    if _EVAL_GPUS_CACHE is not None:
        return _EVAL_GPUS_CACHE
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,compute_cap", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=30,
        )
        if r.returncode != 0 or not r.stdout.strip():
            return f"unavailable: nvidia-smi exit {r.returncode}: {r.stderr.strip()[:200]}"
        gpus = []
        for line in r.stdout.strip().splitlines():
            name, _, cap = (s.strip() for s in line.rpartition(","))
            major, _, minor = cap.partition(".")
            gpus.append({"name": name, "compute_capability": cap,
                         "sm": f"sm_{int(major)}{int(minor or 0)}"})
        _EVAL_GPUS_CACHE = gpus
        return gpus
    except Exception as e:
        return f"unavailable: {e}"


def _build_cuda_archs():
    """SM architectures the build compiles device code for, from CMakeCache."""
    try:
        cache = os.path.join(_discover_build_dir(), "CMakeCache.txt")
        with open(cache) as f:
            for line in f:
                if line.startswith("CMAKE_CUDA_ARCHITECTURES:"):
                    archs = line.split("=", 1)[1].strip().split(";")
                    return [f"sm_{a}" if a.isdigit() else a for a in archs if a]
        return "unavailable: CMAKE_CUDA_ARCHITECTURES not set in " + cache
    except Exception as e:
        return f"unavailable: {e}"


def get_metric_info() -> str:
    """Return JSON metadata about the evaluation metric and platform.

    Includes the evaluated patterns, the GPU(s) the evaluation runs on, and
    the SM architectures the build compiles for. Every change must compile
    for all build architectures, not only the eval GPU's.
    """
    return json.dumps({
        **METRIC_INFO,
        "patterns": [c["name"] for c in PATTERN_CONFIGS],
        "eval_gpus": _eval_gpus(),
        "build_cuda_archs": _build_cuda_archs(),
    })


# ---------------------------------------------------------------------------
# MCP server
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from mcp.server.fastmcp import FastMCP

    mcp = FastMCP(name="eval")
    mcp.tool()(run_evaluation)
    mcp.tool()(run_nsys_profile)
    mcp.tool()(run_ncu_profile)
    mcp.tool()(run_perf_profile)
    mcp.tool()(run_perf_hotspots)
    mcp.tool()(run_perf_cache_misses)
    mcp.tool()(run_perf_annotate)
    mcp.tool()(get_metric_info)
    mcp.run(transport="stdio")
