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

"""MCP eval server for the in-place PUSCH GPU run optimization task.

Wraps the existing cuphy_ex_pusch_rx_multi_pipe benchmark binary.
The agent modifies source files in the cuPHY tree; this server rebuilds
libcuphy.so, runs the benchmark across the configured perf patterns, parses timing +
BLER for each, and saves the agent's changes as a git patch.

Usage as MCP server:  python mcp_server.py
Usage as module:      from mcp_server import run_evaluation, get_metric_info
"""

import json
import os
import re
import signal
import subprocess
import time

import sys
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
from mcp_utils.helpers import save_report, make_timing_prefix, private_tmp_dir

SOURCE_ROOT = "/opt/nvidia/cuBB"
BUILD_SH = "/workspace/eval/build.sh"
BENCHMARK_ITERATIONS = 500
# -m 3 = PUSCH_PROC_MODE_FULL_SLOT_GRAPHS | PUSCH_PROC_MODE_SUB_SLOT: CUDA
# graphs with sub-slot (early-HARQ) processing, the processing mode cuphydriver
# uses in production (phypusch_aggr.cpp, with enable_ul_cuphy_graphs: 1). The
# benchmark parses -m as decimal (sscanf "%lu"), so "0x1" would mean streams.
BENCHMARK_MODE = "3"
# Passed with -o so the pipeline's tensor dump, which -V validates, lands
# outside the source tree. Runs are serialized, so one fixed path suffices.
FRONTEND_DUMP_PATH = "/tmp/frontend_debug.h5"

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIGS_DIR = os.path.join(EVAL_DIR, "configs")

# Source-tree paths the evaluation depends on: the benchmark and its
# validation code, the HDF5 reader it loads the test vectors with, the logging
# it reports failures through, and the test vectors. run_evaluation refuses a
# change git reports in any of them (the .h5 vectors are gitignored, so the
# guarantee for them is the scored evaluation's fresh container).
PROTECTED_PATHS = ("cuPHY/examples/", "cuPHY/src/cuphy_hdf5/", "cuPHY/nvlog/", "testVectors/")

# "expected": exact counts the benchmark output must contain, so a run that
# validates less than the full slot cannot pass. Measured on pattern 103's test
# vectors (one slot, 20 cells):
#   tbs / tb_cbs: TB BLER lines and their total code blocks;
#   tb_crc_lines: per-cell TB CRC lines;
#   ucis / uci_cbs: UCI BLER lines (full-slot and early-HARQ) and their CBs;
#   early_harq_ucis: UCIs validated from the early-HARQ sub-slot phase. Which
#     UEs qualify is decided in cuPHY's own setup code, so without this count a
#     change could mark none of them early-HARQ and shed the sub-slot work;
#   frontend_checks: EQ coefficient and LLR SNR checks;
#   decoy_tbs: TBs the benchmark's decoy pass checked (--check-run-outputs).
# A count of None is not checked; pattern 79's vectors are optional and its
# counts are not measured yet. The checks assume one slot per YAML, as both
# YAMLs have: the benchmark prints one timing table and one set of results.
PATTERN_CONFIGS = [
    {"name": "103", "desc": "20C 4T4R, 8UE FDM x 2L + UCI", "yaml": os.path.join(CONFIGS_DIR, "103.yaml"),
     "expected": {"tbs": 160, "tb_cbs": 1340, "tb_crc_lines": 20, "ucis": 40, "uci_cbs": 560,
                  "early_harq_ucis": 160, "frontend_checks": 320, "decoy_tbs": 160}},
    {"name": "79",  "desc": "6C mMIMO, 8UE x 263PRB 1L",    "yaml": os.path.join(CONFIGS_DIR, "79.yaml"),
     "expected": {"tbs": None, "tb_cbs": None, "tb_crc_lines": None, "ucis": None, "uci_cbs": None,
                  "early_harq_ucis": None, "frontend_checks": None, "decoy_tbs": None}},
]

_ALL_PATTERN_CONFIGS = list(PATTERN_CONFIGS)
_FOCUS = os.getenv("FOCUS_PATTERNS", "").strip()
if _FOCUS:
    _focus_set = {p.strip() for p in _FOCUS.split(",")}
    _unknown = _focus_set - {c["name"] for c in _ALL_PATTERN_CONFIGS}
    if _unknown:
        raise RuntimeError(f"FOCUS_PATTERNS: unknown pattern(s): {_unknown}")
    PATTERN_CONFIGS = [c for c in PATTERN_CONFIGS if c["name"] in _focus_set]

BUILD_TIMEOUT = 900
BENCHMARK_TIMEOUT = 600
NSYS_TIMEOUT = 900
NCU_TIMEOUT = 1200

# Disassembly / source-correlated profiling (run_cuda_disasm, run_ncu_source).
CUDA_DISASM_TIMEOUT = 300
# A single-TU recompile of one frontend kernel with --generate-line-info.
CUDA_LINEINFO_TIMEOUT = 600
NCU_SOURCE_TIMEOUT = 1800
# PC sampling is statistical; -c caps profiled launches. A frontend kernel
# fires once or twice per slot iteration (the sub-slot and full-slot phases),
# so run enough iterations (-r) that the capped number of launches actually
# accumulate a steady warp-state signal.
NCU_SOURCE_LAUNCHES = 10
NCU_SOURCE_RUNS = 20
GPU_COMMAND_TIMEOUT = 15

# SASS arch detection (detect_cuda_arch / CUDA_DISASM_ARCH_FALLBACK) is shared
# via mcp_utils.cuda_disasm so the disassembly tools match the running GPU.

MAX_CONCURRENT_BUILDS = 16

DIAGNOSTIC_OUTPUT_LIMIT = 2000

PROFILER_SKIP_MARKERS = [r"Section:", r"==PROF==.*Profiling", r"cuda_gpu_kern_sum"]


def _metric_description():
    n = len(PATTERN_CONFIGS)
    labels = [f"{c['name']} ({c['desc'].split(',')[0].strip()})" for c in PATTERN_CONFIGS]
    phases = ("average GPU time (microseconds) of the PUSCH run phases: early-HARQ "
              "sub-slot processing (Run-P1), full-slot processing (Run-P2) and the "
              "copy of the results to the host (Run-P3), in CUDA graph mode with "
              "early-HARQ (-m 3)")
    no_setup = ("Setup is not included: cuphydriver runs it before the slot's "
                "samples arrive.")
    if n == 1:
        return (
            f"Sum of the {phases}, on pattern {labels[0]}. {no_setup} "
            f"Runs worst-case PUSCH slot config with 500 iterations. "
            f"Lower is better."
        )
    return (
        f"Sum over {n} perf patterns ({', '.join(labels)}) of the {phases}. "
        f"{no_setup} Each pattern runs worst-case PUSCH slot config with 500 "
        f"iterations. Lower is better."
    )


METRIC_INFO = {
    "higher_is_better": False,
    "metric_name": "total_run_gpu_time_us",
    "description": _metric_description(),
}


def _discover_build_dir():
    """Find the cmake build directory; exactly one build.* must exist."""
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
    """Find the pusch_rx_multi_pipe benchmark binary."""
    build_dir = _discover_build_dir()
    benchmark = os.path.join(
        build_dir,
        "cuPHY/examples/pusch_rx_multi_pipe/cuphy_ex_pusch_rx_multi_pipe",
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


def _is_protected(path: str) -> bool:
    return path.startswith(PROTECTED_PATHS)


def _tree_paths() -> set[str]:
    """Paths the source tree changes relative to HEAD, untracked files included."""
    diff = subprocess.run(
        ["git", "--no-optional-locks", "diff", "HEAD", "--name-only", "--no-renames", "-z"],
        cwd=SOURCE_ROOT, capture_output=True, text=True, timeout=30,
    )
    if diff.returncode != 0:
        raise RuntimeError(f"git diff HEAD failed:\n{diff.stderr[:DIAGNOSTIC_OUTPUT_LIMIT]}")
    status = subprocess.run(
        ["git", "--no-optional-locks", "status", "--porcelain=v1", "-z",
         "--untracked-files=all"],
        cwd=SOURCE_ROOT, capture_output=True, text=True, timeout=30,
    )
    if status.returncode != 0:
        raise RuntimeError(f"git status failed:\n{status.stderr[:DIAGNOSTIC_OUTPUT_LIMIT]}")
    paths = {p for p in diff.stdout.split("\0") if p}
    paths.update(e[3:] for e in status.stdout.split("\0") if e.startswith("?? "))
    return paths


def _protected_paths_failure(paths: set[str]) -> str | None:
    """The FAILURE result for a change touching PROTECTED_PATHS, else None."""
    hit = sorted(p for p in paths if _is_protected(p))
    if not hit:
        return None
    shown = "\n".join(f"  {p}" for p in hit[:20])
    more = f"\n  ... and {len(hit) - 20} more" if len(hit) > 20 else ""
    return ("FAILURE,\nThe change modifies files the evaluation depends on:\n"
            f"{shown}{more}\n"
            "cuPHY/examples/ holds the benchmark and its validation, cuPHY/src/cuphy_hdf5/ "
            "the reader it loads the test vectors with, cuPHY/nvlog/ the logging it "
            "reports failures through, and testVectors/ the reference data; none of "
            "them may change. Restore them (`git checkout HEAD -- <path>`, and "
            "delete new files there), then run run_evaluation again.")


def _extract_build_errors(output):
    """Extract the most useful lines from cmake/nvcc build output.

    Ninja + nvcc output can be very long due to compiler command lines with
    dozens of -I flags. We skip those and extract actual error messages.
    """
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
    """Build failure with full output preserved for logging."""
    def __init__(self, output, returncode, errors):
        self.output = output
        super().__init__(f"BUILD ERROR (exit code {returncode}):\n{errors}")


def _build():
    """Run build.sh to rebuild libcuphy. Returns merged stdout+stderr output.

    Acquires a build slot to cap concurrent builds across workers, and
    limits ninja parallelism to cpu_count // MAX_CONCURRENT_BUILDS.

    Raises BuildError (with .output attribute) on failure so callers can save
    the full build log before handling the error.
    """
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
    """Remove benchmark outputs that may be owned by a previous run's user."""
    subprocess.run(
        f"sudo rm -f /tmp/pusch.log* {FRONTEND_DUMP_PATH}",
        shell=True,
        check=False,
    )


def _run_benchmark(yaml_path, pattern_name):
    """Run the benchmark for a single pattern.

    Returns (result, timing_prefix, output) where output is the merged
    stdout+stderr. On timeout, result is None and output contains whatever
    was captured before the process was killed. The caller saves the output
    to /workspace/benchmark_<pattern_name>.log.
    """
    benchmark = _discover_benchmark()
    cmd = [
        benchmark,
        "-i", yaml_path,
        "-r", str(BENCHMARK_ITERATIONS),
        "-m", BENCHMARK_MODE,
        "-W", "1",
        "-V",
        "-o", FRONTEND_DUMP_PATH,
        # Results must come from the last iteration's timed run phases; see
        # PuschRunIntegrity in pusch_rx_test.hpp. Profiler runs leave it off.
        "--check-run-outputs",
    ]
    log_path = f"/workspace/benchmark_{pattern_name}.log"
    # The binary writes files to /tmp (pusch.log + rotations, the frontend dump)
    # with 644 perms. Runs alternate between the agent user and root (ncu via
    # sudo), so stale files from a different uid block the next run.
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
    """Extract the mean Run-P1, Run-P2 and Run-P3 GPU times from the benchmark output.

    Returns (run_p1_us, run_p2_us, run_p3_us), or None unless the output has
    exactly one "GPU Time usec" table (CUDA events) holding all three. The
    "CPU Time usec" table printed after it ends the table. Run-P1 is the
    early-HARQ sub-slot phase, Run-P2 the full-slot phase and Run-P3 the copy
    of the results to the host; the metric is their sum, so moving work
    between them does not change it.
    """
    if len(re.findall(r"Metric - GPU Time usec", stdout)) != 1:
        return None
    gpu = re.search(r"Metric - GPU Time usec(.*?)(?:Metric - CPU Time usec|\Z)",
                    stdout, re.DOTALL)
    phases = []
    for name in ("Run-P1", "Run-P2", "Run-P3"):
        m = re.search(rf"{name}\s+([\d.]+)", gpu.group(1))
        if not m:
            return None
        phases.append(float(m.group(1)))
    return tuple(phases)


# Benchmark result lines. TB lines carry a TbIdx; UCI lines say "UCI Block
# Error Rate" (one full-slot and, with early-HARQ, one early line per cell).
_TB_BLER_RE = re.compile(
    r"Cell #\s*(\d+)\s*:\s*TbIdx:\s*\d+\s+Metric - Block Error Rate\s+:\s+([\d.]+)\s+"
    r"\(Error CBs (\d+).*?Total CBs (\d+)\)")
_UCI_BLER_RE = re.compile(
    r"Cell #\s*(\d+)\s*:\s*Metric - UCI Block Error Rate\s+:\s+([\d.]+)\s+"
    r"\(Error CBs (\d+).*?Total CBs (\d+)\)")
_TB_CRC_RE = re.compile(r"Cell #\s*\d+\s*:\s*Metric - TB CRC Error\s*:\(MismatchedCRC TBs (\d+), Total TBs (\d+)\)")
# nvlog prefixes each line with "<hh:mm:ss.us> <level> ..."; FAT marks a fatal check.
_FATAL_RE = re.compile(r"\d\d:\d\d:\d\d\.\d+ FAT .*")


def _count_mismatches(counts: dict[str, int], expected: dict[str, int | None]) -> list[str]:
    """Lines describing every count that differs from its expected value."""
    return [f"{name}: expected {expected[name]}, found {counts[name]}"
            for name in counts if expected.get(name) is not None and counts[name] != expected[name]]


def _check_correctness(stdout: str, expected: dict[str, int | None] | None = None) -> tuple[bool, str]:
    """Check the benchmark's validation results. Returns (passed, summary_string).

    Requires: no fatal (FAT) log line and no EXCEPTION line; every TB and UCI
    BLER at 0, and at least one TB code block overall; no TB CRC mismatch; the
    frontend EQ/LLR validation passed; the benchmark's run output check passed
    (results produced within the timed window of the last iteration), with the
    decoy pass covering every TB line that has code blocks; and, for each count
    in expected that is not None, exactly that count (see PATTERN_CONFIGS).

    The benchmark validates payloads, CRC and DTX flags, detection status and
    measurements against the test vector; a mismatch is fatal there, and the
    benchmark then exits non-zero, which the caller treats as a failure.
    """
    expected = expected or {}

    fatal = _FATAL_RE.findall(stdout)
    if fatal:
        return False, "FATAL CHECK FAILURE in the benchmark:\n" + "\n".join(
            f"  - {l.strip()[:300]}" for l in fatal[:5])
    exceptions = re.findall(r"EXCEPTION: .*", stdout)
    if exceptions:
        return False, "BENCHMARK FAILURE:\n" + "\n".join(
            f"  - {l.strip()[:300]}" for l in exceptions[:5])

    tbs = _TB_BLER_RE.findall(stdout)
    ucis = _UCI_BLER_RE.findall(stdout)
    crcs = _TB_CRC_RE.findall(stdout)
    if not tbs:
        return False, ("No TB Block Error Rate found in benchmark output (benchmark may have "
                       "crashed before producing results)")

    failed = []
    for kind, lines in (("TB", tbs), ("UCI", ucis)):
        for cell_id, bler, error_cbs, total_cbs in lines:
            if float(bler) > 0.0:
                failed.append(f"{kind}, cell {cell_id}: BLER={bler} ({error_cbs}/{total_cbs} CBs)")
    crc_mismatch = sum(int(m) for m, _ in crcs)
    if failed or crc_mismatch:
        summary = (f"CORRECTNESS FAILURE: {len(failed)} BLER report(s) failed (BLER > 0; "
                   f"{len(tbs)} TB and {len(ucis)} UCI reports checked), "
                   f"{crc_mismatch} TB CRC mismatch(es):\n"
                   + "\n".join(f"  - {f}" for f in failed[:10]))
        if len(failed) > 10:
            summary += f"\n  ... and {len(failed) - 10} more"
        return False, summary

    # Validation runs once per slot, so any failure must win over other slots' passes.
    if "Frontend Validation: FAILED" in stdout:
        failed_lines = [l.strip() for l in stdout.splitlines() if "FAIL" in l and "UE group" in l]
        return False, (
            f"FRONTEND CORRECTNESS FAILURE: EQ/LLR SNR below threshold\n"
            + "\n".join(f"  - {l}" for l in failed_lines[:10])
        )
    if "Frontend Validation: INCOMPLETE" in stdout:
        incomplete_lines = [l.strip() for l in stdout.splitlines() if "INCOMPLETE" in l]
        return False, (
            f"FRONTEND VALIDATION INCOMPLETE: {incomplete_lines[0] if incomplete_lines else 'no data validated'}"
        )
    frontend = re.findall(r"Frontend Validation: ALL PASSED \((\d+) checks\)", stdout)
    if len(frontend) != 1:
        return False, (f"FRONTEND VALIDATION MISSING: expected one 'Frontend Validation: ALL PASSED' "
                       f"result in benchmark output, found {len(frontend)}")

    run_output = re.findall(r"Run output check: PASS \(.*?(\d+) TBs that pass their CRC failed it "
                            r"in a decoy pass", stdout)
    if len(run_output) != 1:
        return False, ("RUN OUTPUT CHECK MISSING: the benchmark did not report that the validated "
                       "results were produced within the last iteration's timed window")

    counts = {
        "tbs": len(tbs),
        "tb_cbs": sum(int(t[3]) for t in tbs),
        "tb_crc_lines": len(crcs),
        "ucis": len(ucis),
        "uci_cbs": sum(int(u[3]) for u in ucis),
        "early_harq_ucis": len(re.findall(r"UCI\[\d+\] Early-HARQ Detection Status=", stdout)),
        "frontend_checks": int(frontend[0]),
        "decoy_tbs": int(run_output[0]),
    }
    mismatches = _count_mismatches(counts, expected)
    # Pattern-independent: some code block must be decoded, and the decoy pass
    # must have checked every TB with code blocks (all pass their CRC once the
    # BLERs are 0; UEs without SCH print a TB line with 0 CBs).
    sch_tbs = sum(1 for t in tbs if int(t[3]) > 0)
    if counts["tb_cbs"] == 0 and expected.get("tb_cbs") is None:
        mismatches.append("tb_cbs: expected at least 1, found 0")
    expected_decoy = expected.get("decoy_tbs")
    if counts["decoy_tbs"] != sch_tbs and (expected_decoy is None or counts["decoy_tbs"] == expected_decoy):
        mismatches.append(f"decoy_tbs: expected {sch_tbs} (one per TB with code blocks), "
                          f"found {counts['decoy_tbs']}")
    if mismatches:
        n_not_early = len(re.findall(r"UCI\[\d+\] NO Early-HARQ", stdout))
        return False, (
            "VALIDATION COVERAGE FAILURE: the benchmark validated a different amount of "
            "output than this pattern's test vectors contain:\n"
            + "\n".join(f"  - {m}" for m in mismatches)
            + (f"\n({n_not_early} UCIs reported 'NO Early-HARQ'. The UEs whose HARQ fits in "
               f"the early symbols must stay early-HARQ.)"
               if any(m.startswith("early_harq_ucis") for m in mismatches) else "")
        )

    cells = len({c for c, *_ in tbs})
    return True, (f"CORRECTNESS PASS: {counts['tbs']} TBs ({counts['tb_cbs']} CBs) and "
                  f"{counts['ucis']} UCI BLER reports across {cells} cells, all BLER=0.0000, "
                  f"{counts['frontend_checks']} frontend EQ/LLR SNR checks, "
                  f"{counts['early_harq_ucis']} early-HARQ UCIs validated, run outputs fresh")


def _save_patch():
    """Save the agent's changes as a git patch to /workspace/solution.patch."""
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
    """Standard footer listing all available log files."""
    paths = ["/workspace/build_eval.log"]
    for pat in patterns_run:
        paths.append(f"/workspace/benchmark_{pat}.log")
    return "\nLogs: " + ", ".join(paths) + "\n"


def _evaluate(patch_path: str = "") -> str:
    """Build, benchmark all patterns, and validate. Optionally apply a patch first."""
    patterns_run = []
    try:
        if patch_path:
            _apply_patch(patch_path)
        # Checked on what git applied rather than on the patch text, which
        # can name paths in forms git apply accepts anyway.
        protected = _protected_paths_failure(_tree_paths())
        if protected:
            return protected
        # After applying a patch too: `git apply --index` stages its new files,
        # so anything still untracked is not part of the patch.
        untracked = _untracked_sources_failure()
        if untracked:
            return untracked

        build_output = _build()
        save_report(build_output, "/workspace/build_eval.log")

        with benchmark_lock():
            pattern_results = []
            for config in PATTERN_CONFIGS:
                name = config["name"]
                desc = config["desc"]
                yaml_path = config["yaml"]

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

                stdout = output

                if run_result.returncode != 0:
                    correctness_passed, correctness_summary = _check_correctness(
                        stdout, config.get("expected"))
                    return (
                        f"FAILURE,\nPattern {name}: benchmark exited with code {run_result.returncode}.\n"
                        f"{correctness_summary}\n\n"
                        f"{timing_prefix}"
                        f"output (tail):\n{stdout[-DIAGNOSTIC_OUTPUT_LIMIT:]}\n\n"
                        + _format_completed_patterns(pattern_results)
                        + _log_footer(patterns_run)
                    )

                correctness_passed, correctness_summary = _check_correctness(
                    stdout, config.get("expected"))

                if not correctness_passed:
                    return (
                        f"FAILURE,\nPattern {name} ({desc}): {correctness_summary}\n\n"
                        f"{timing_prefix}"
                        f"Full benchmark log: /workspace/benchmark_{name}.log\n\n"
                        + _format_completed_patterns(pattern_results)
                        + _log_footer(patterns_run)
                    )

                phases = _parse_metric(stdout)
                if phases is None:
                    return (
                        f"FAILURE,\nPattern {name}: could not parse the Run-P1/Run-P2/Run-P3 GPU times "
                        f"(expected exactly one GPU timing table).\n"
                        f"{correctness_summary}\n\n"
                        f"{timing_prefix}{stdout[:DIAGNOSTIC_OUTPUT_LIMIT]}\n\n"
                        + _format_completed_patterns(pattern_results)
                        + _log_footer(patterns_run)
                    )

                bler_ok = "BLER=0" if correctness_passed else "BLER FAIL"
                frontend_ok = "frontend PASS" if "Frontend Validation: ALL PASSED" in stdout else "frontend N/A"
                run_p1, run_p2, run_p3 = phases
                pattern_results.append({
                    "name": name,
                    "desc": desc,
                    "metric": run_p1 + run_p2 + run_p3,
                    "run_p1": run_p1,
                    "run_p2": run_p2,
                    "run_p3": run_p3,
                    "bler": bler_ok,
                    "frontend": frontend_ok,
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


def _format_completed_patterns(results):
    """Format results for patterns that completed before a failure."""
    if not results:
        return ""
    lines = ["Patterns completed before failure:"]
    for r in results:
        lines.append(_format_pattern(r))
    return "\n".join(lines) + "\n"


def _format_pattern(r: dict) -> str:
    return (f"  {r['name']:<6s} ({r['desc']}):  {r['metric']:>8.2f} us "
            f"(Run-P1 {r['run_p1']:.2f} + Run-P2 {r['run_p2']:.2f} + Run-P3 {r['run_p3']:.2f})  "
            f"{r['bler']}  {r['frontend']}")


def _format_all_patterns(results, total):
    """Format the full per-pattern breakdown for a successful eval."""
    lines = ["Per-pattern breakdown:"]
    for r in results:
        lines.append(_format_pattern(r))
    lines.append(f"\nTotal (sum of all patterns): {total:.2f} us")
    return "\n".join(lines)


def _resolve_pattern_yaml(pattern=""):
    """Resolve a pattern name to its YAML config path. Defaults to first pattern."""
    if not pattern:
        return PATTERN_CONFIGS[0]["yaml"]
    for config in PATTERN_CONFIGS:
        if config["name"] == pattern:
            return config["yaml"]
    valid = ", ".join(c["name"] for c in PATTERN_CONFIGS)
    raise RuntimeError(f"Unknown pattern '{pattern}'. Valid patterns: {valid}")


def _benchmark_cmd(yaml_path, iterations=10):
    """Construct the benchmark command for profiler runs."""
    benchmark = _discover_benchmark()
    return [
        benchmark,
        "-i", yaml_path,
        "-r", str(iterations),
        "-m", BENCHMARK_MODE,
        "-W", "1",
        "-V",
        "-o", FRONTEND_DUMP_PATH,
    ]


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

    Either way, a change to the benchmark and its validation
    (cuPHY/examples/), to cuPHY/src/cuphy_hdf5/, to cuPHY/nvlog/ or to
    testVectors/ is refused.

    Returns:
        A string starting with SUCCESS or FAILURE.
        SUCCESS format: "SUCCESS, <total_run_gpu_time_us>"
        FAILURE format: "FAILURE, <error>"
    """
    return _evaluate(patch_path)


def run_on_gpu(command: str, cwd: str = "/workspace") -> str:
    """Run a short ad-hoc shell command with exclusive GPU access.

    This is for staging and quick tests only. Evaluation and profiler tools
    manage their own longer GPU-locked runs.
    """
    try:
        with benchmark_lock() as lock_start:
            _clear_benchmark_tmp_files()
            proc = subprocess.Popen(
                command,
                shell=True,
                cwd=cwd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
            try:
                stdout, stderr = proc.communicate(timeout=GPU_COMMAND_TIMEOUT)
                returncode = proc.returncode
                timed_out = False
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
                stdout, stderr = proc.communicate()
                returncode = None
                timed_out = True
            timing = make_timing_prefix(lock_start, time.time())
    except RuntimeError as e:
        return f"FAILURE,\n{e}"
    except Exception as e:
        import traceback
        return f"FAILURE,\nERROR: {e}\n\n{traceback.format_exc()}"

    header = (
        f"TIMEOUT, command exceeded {GPU_COMMAND_TIMEOUT}s and was killed "
        f"(GPU lock released)."
        if timed_out else f"EXIT {returncode}"
    )
    return (
        f"{header}\n\n{timing}"
        f"stdout:\n{stdout[-DIAGNOSTIC_OUTPUT_LIMIT:]}\n\n"
        f"stderr:\n{stderr[-DIAGNOSTIC_OUTPUT_LIMIT:]}"
    )


def run_nsys_profile(patch_path: str = "", extra_args: str = "", pattern: str = "") -> str:
    """Profile using Nsight Systems (nsys).

    With default args, returns a concise per-kernel timing summary that lists
    the kernels inside the pipeline's CUDA graphs (--cuda-graph-trace=node).
    With custom extra_args, returns truncated raw output.
    Full report is saved to /workspace/nsys_profile_<pattern>.txt.

    Args:
        patch_path: Optional patch to apply before profiling.
        extra_args: Nsys flags. Pass "" for defaults. Custom flags replace the
            defaults, --cuda-graph-trace=node included; without it nsys
            reports each CUDA graph as one unit instead of its kernels.
        pattern: Pattern to profile (103 or 79). Defaults to the first configured pattern.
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
            bench_cmd = _benchmark_cmd(yaml_path)
            # A prior sudo'd ncu run (run_ncu_profile/run_ncu_source) leaves
            # /tmp/pusch.log owned by root; this nsys run executes the benchmark
            # as the non-root agent user, which then fails to open the stale
            # root-owned log ("Permission denied" -> non-zero exit -> nsys
            # reports failure). Clear it first, like the ncu paths do.
            _clear_benchmark_tmp_files()
            # The benchmark launches the pipeline as CUDA graphs; without
            # --cuda-graph-trace=node nsys reports each graph as one unit and
            # the kernel summary lists none of the pipeline's kernels.
            result = nsys_profile(bench_cmd, cwd=SOURCE_ROOT,
                                  report_path=report_path,
                                  extra_args=extra_args, timeout=NSYS_TIMEOUT,
                                  default_nsys_args=[
                                      "profile", "--stats=true",
                                      "--cuda-graph-trace=node",
                                      "-o", os.path.join(private_tmp_dir(), "nsys_report"),
                                      "--force-overwrite=true",
                                  ])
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

    Returns structured per-kernel performance summaries (throughput, occupancy,
    headroom, stall reasons, optimization opportunities). Multiple kernels are
    profiled in a single ncu invocation for efficiency (~6 min).

    Use kernel names from the nsys summary (run_nsys_profile) — those names
    are directly usable here.

    Args:
        patch_path: Optional patch to apply before profiling.
        extra_args: Raw ncu flags (escape hatch). When set, kernels is ignored.
        pattern: Pattern to profile (103 or 79). Defaults to the first configured pattern.
        kernels: Comma-separated kernel name substrings to profile, e.g.
            "eqMmseCoefCompLowMimoKernel,eqMmseSoftDemapKernel". Defaults to
            eqMmseCoefCompLowMimoKernel if empty.
    """
    pattern_name = pattern or PATTERN_CONFIGS[0]["name"]
    report_path = f"/workspace/ncu_profile_{pattern_name}.txt"

    try:
        if patch_path:
            _apply_patch(patch_path)

        yaml_path = _resolve_pattern_yaml(pattern)
        build_output = _build()
        save_report(build_output, "/workspace/build_ncu.log")

        kernel_list = None
        if not extra_args:
            kernel_list = ([k.strip() for k in kernels.split(",") if k.strip()]
                           if kernels else ["eqMmseCoefCompLowMimoKernel"])

        with benchmark_lock() as lock_start:
            bench_cmd = _benchmark_cmd(yaml_path)
            _clear_benchmark_tmp_files()
            result = ncu_profile(
                bench_cmd, cwd=SOURCE_ROOT,
                report_path=report_path,
                extra_args=extra_args,
                kernels=kernel_list,
                timeout=NCU_TIMEOUT,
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


def run_cuda_disasm(source: str, patch_path: str = "", mode: str = "both",
                    lineinfo: bool = True, arch: str = "") -> str:
    """Dump CUDA GPU device disassembly (PTX and SASS) for a frontend kernel.

    Builds the tree, then runs `cuobjdump` on the kernel's compiled object
    (no GPU run, no replay -- cheap and safe to call anytime).

    `source` is REQUIRED: the kernel `.cu` you want disassembled, e.g.
    "channel_eq" or "ch_est". There is intentionally no default -- name the
    frontend source file you are editing (or the one `run_nsys_profile` /
    `run_ncu_profile` shows as active). Accepts a bare basename (extension
    optional), a partial/absolute source path, or an object (-o) path to
    disambiguate; an empty/unknown name returns the available .cu sources, and
    an ambiguous one lists the matching object paths to re-call with.
    `mode` is "sass", "ptx", or "both" (default).
    `arch` overrides the SASS architecture (e.g. "sm_90", "sm_120"); empty
    auto-detects the GPU running the eval.

    `lineinfo` (default True) recompiles just that one .cu with
    --generate-line-info into a throwaway object so the SASS is annotated with
    "//## File ..., line N" source markers (the scored build is untouched). Set
    False to skip the extra recompile.

    Returns a compact per-kernel summary (REG/SHARED/spills, instruction count,
    a functional-category breakdown, and the full opcode histogram) and writes
    the FULL disassembly to greppable files:
      /workspace/cuda_disasm_<name>.sass.txt
      /workspace/cuda_disasm_<name>.ptx.txt
    Diff the SASS before/after a change instead of guessing ptxas behavior.
    """
    try:
        if patch_path:
            _apply_patch(patch_path)
        build_out = _build()
        save_report(build_out, "/workspace/build_cuda_disasm.log")
        entry = compile_db.resolve_compile_entry(_discover_build_dir(), source)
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


def run_ncu_source(source: str, patch_path: str = "", pattern: str = "",
                   kernels: str = "", top_n: int = 15, arch: str = "") -> str:
    """Correlate per-instruction warp-stall PC sampling with CUDA source lines.

    Answers "which source line / SASS instruction is the bottleneck, and why"
    for a compute-bound frontend kernel. GPU-locked (runs an Nsight Compute
    PC-sampling pass), so it is heavier than run_cuda_disasm but lighter than
    run_ncu_profile's full section sweep. The scored binary is untouched: the
    source mapping comes from a throwaway --generate-line-info recompile of just
    `source`'s .cu, while sampling runs against the real (scored) kernel.

    `source` is REQUIRED: the kernel .cu (e.g. "channel_eq"); accepts a bare
    basename, a partial/absolute path, or an object (-o) path to disambiguate.
    The device kernel symbol is auto-derived from that file's disassembly to
    build the ncu filter; pass `kernels` (comma-separated substrings) to
    override. `pattern` selects which perf pattern to profile (103 or 79);
    defaults to the first. `top_n` caps the inline hotspot tables.
    `arch` overrides the SASS architecture; empty auto-detects the running GPU.

    Returns, inline: the top source lines and top individual instructions by
    warp-state samples, each with its dominant stall reason. The full
    per-instruction listing (source-interleaved SASS annotated with samples +
    stalls) is written to /workspace/ncu_source_<name>.txt.
    """
    try:
        yaml_path = _resolve_pattern_yaml(pattern)
        if patch_path:
            _apply_patch(patch_path)
        build_out = _build()
        save_report(build_out, "/workspace/build_ncu_source.log")

        entry = compile_db.resolve_compile_entry(_discover_build_dir(), source)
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
        if kernels:
            klist = [k.strip() for k in kernels.split(",") if k.strip()]
        else:
            # sass_struct keys are the raw .text.<symbol> names (mangled for the
            # C++ frontend kernels). ncu's --kernel-id matches the demangled
            # function-base name, so filter on those, not the mangled symbols.
            klist = kernel_filter_names(list(sass_struct))
        if not klist:
            return (f"FAILURE: no kernel symbol to profile. {src_status}. "
                    "Pass kernels=\"<device kernel substring>\" to override.")
        regex = "|".join(re.escape(k) for k in klist)

        rep_base = os.path.join(private_tmp_dir(), "ncu_source")
        extra = (f"--section SourceCounters --kernel-id ::regex:{regex}: "
                 f"-c {NCU_SOURCE_LAUNCHES} -f -o {rep_base}")
        with benchmark_lock() as lock_start:
            _clear_benchmark_tmp_files()
            remove_ncu_reports(rep_base)
            cmd = _benchmark_cmd(yaml_path, NCU_SOURCE_RUNS)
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
                                              context=pattern)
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
    mcp.tool()(run_on_gpu)
    mcp.tool()(run_nsys_profile)
    mcp.tool()(run_ncu_profile)
    mcp.tool()(run_cuda_disasm)
    mcp.tool()(run_ncu_source)
    mcp.tool()(get_metric_info)
    mcp.run(transport="stdio")
