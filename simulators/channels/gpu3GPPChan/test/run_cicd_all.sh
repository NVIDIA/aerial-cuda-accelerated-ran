#!/bin/bash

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

# Entry point for the gpu3gppchan regression tests.
#
# Runs all legs and aggregates the result into a single exit code:
#   1. Calibration leg: run_cicd_calibration.sh (UMa + ISAC, KS gate)
#   2. Sweep leg:       run_param_sweep.sh (compute-sanitizer smoke test)
#   3. Python leg:      run_python_tests.sh
#   4. TDL/CDL leg:     run_tdl_cdl.sh (four quick configurations, TTI0 only)
#   5. Native leg:      CPU/GPU wraparound, Clause 7.5, and ABI CTests
#   6. Scaling leg:     run_scaling.py (GPU runtime and whole-device memory)
#   7. Report:          saved results, scaling figures, PDF and HTML
#
# Builds standalone native examples by default before running the test legs.

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COMPONENT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
source "$COMPONENT_ROOT/tooling/detect_environment.sh"
RESULTS_ROOT=""
EXTRA_CAL_ARGS=()
EXTRA_SWEEP_ARGS=()
BUILD_DIR=""
SKIP_BUILD=false
LIST_CASES=false
LIST_LEGS=false
CAL_SELECTED=false     # true once --leg is passed
SWEEP_SELECTED=false   # true once --case is passed

usage() {
    cat <<EOF
gpu3gppchan test: calibration (KS gate) + parameter sweep + Python + TDL/CDL + native CTests + GPU scaling

Usage: $0 [options]
  --output-dir DIR   New/empty results root (default: ./gpu3gppchan_cicd_results/run-XXXXXXXX)
  --build-dir DIR    Use an existing gpu3GPPChan build (contains examples/),
                     instead of building standalone native examples. Full runs require
                     registered and built native CTests in this directory.
  --skip-build       Skip the initial native build and calibration rebuilds
  --case NAME        Run only this sweep variant (repeatable); runs the sweep leg only
  --leg NAME         Run only this calibration leg (repeatable); runs the calibration leg only
  --list-cases       List sweep variant names and exit
  --list-legs        List calibration leg names and exit
  --help             This message

Without --build-dir, native examples are built in build.ci.<architecture>/
under the component folder, using the worker GPU and up to eight build jobs
(override with CMAKE_BUILD_PARALLEL_LEVEL). --skip-build reuses this build.
Full runs validate the native tests before starting any regression leg.

With neither --case nor --leg, all six legs run in full. The TDL/CDL leg is
intentionally limited to four quick configurations and canonical TTI0 outputs.
Selecting only --case runs just the sweep leg; only --leg runs just the
calibration leg; passing both runs both, each filtered to its selection.

Runs save ordinary logs, case/stage wall times and Python/native JUnit results.
GPU scaling runs as the last test leg and requires an idle GPU throughout
the benchmark. The final step generates PDF/HTML reports, including the
benchmark table and runtime/memory figures, under DIR/report/.
EOF
}

require_option_value() {
    if [[ $# -lt 2 ]] || [[ $2 == -* ]]; then
        echo "ERROR: $1 requires a value" >&2
        usage >&2
        exit 1
    fi
}

while [[ $# -gt 0 ]]; do
    case $1 in
        --output-dir)
            require_option_value "$@"
            if ! mkdir -p "$2"; then
                echo "ERROR: unable to create output directory: $2" >&2
                exit 1
            fi
            if ! RESULTS_ROOT="$(cd "$2" && pwd)"; then
                echo "ERROR: unable to resolve output directory: $2" >&2
                exit 1
            fi
            shift 2
            ;;
        --build-dir)  require_option_value "$@"; BUILD_DIR="$2"; shift 2 ;;
        --skip-build) SKIP_BUILD=true; EXTRA_CAL_ARGS+=(--skip-build); shift ;;
        --case)       require_option_value "$@"; EXTRA_SWEEP_ARGS+=(--case "$2"); SWEEP_SELECTED=true; shift 2 ;;
        --leg)        require_option_value "$@"; EXTRA_CAL_ARGS+=(--leg "$2"); CAL_SELECTED=true; shift 2 ;;
        --list-cases) LIST_CASES=true; shift ;;
        --list-legs)  LIST_LEGS=true; shift ;;
        --help|-h)    usage; exit 0 ;;
        *) echo "Unknown option: $1"; usage; exit 1 ;;
    esac
done

# Use the toolchain PATH supplied by the Aerial devel container, as in pyAerial CI.
if [[ -d /usr/local/gnu/bin ]]; then
    export PATH="/usr/local/gnu/bin:$PATH"
fi
export CCACHE_DISABLE=1
export CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-8}"

# ---------------------------------------------------------------------------
# Setup env: use the selected host/container Python and verify its analysis
# dependencies. An explicit PYTHON_BIN still takes precedence.
# ---------------------------------------------------------------------------
gpu3gppchan_detect_runtime
gpu3gppchan_prepare_cuda_environment
gpu3gppchan_detect_python "${PYTHON_BIN:-}"
PYTHON_BIN="$GPU3GPPCHAN_PYTHON_BIN"
export PYTHON_BIN

check_python_dependencies() {
    if [ -x "$PYTHON_BIN" ] && \
       "$PYTHON_BIN" -c 'import matplotlib,scipy,h5py,numpy,yaml' 2>/dev/null; then
        return 0
    fi
    echo "ERROR: Python interpreter is missing required modules: $PYTHON_BIN" >&2
    echo "Use an Aerial container with the system Python requirements installed," >&2
    echo "or set PYTHON_BIN to an equivalent interpreter." >&2
    return 1
}

# Explicit build directories apply to queries as well as runs.
if [[ -n "$BUILD_DIR" ]]; then
    EXTRA_CAL_ARGS+=(--build-dir "$BUILD_DIR")
    EXTRA_SWEEP_ARGS+=(--build-dir "$BUILD_DIR")
fi

# Listing is a query, not a run: forward to the relevant leg(s) and exit.
if $LIST_LEGS || $LIST_CASES; then
    check_python_dependencies || exit 1
    $LIST_LEGS  && "$SCRIPT_DIR/run_cicd_calibration.sh" \
        ${EXTRA_CAL_ARGS[@]+"${EXTRA_CAL_ARGS[@]}"} --list-legs
    $LIST_CASES && "$SCRIPT_DIR/run_param_sweep.sh" \
        ${EXTRA_SWEEP_ARGS[@]+"${EXTRA_SWEEP_ARGS[@]}"} --list-cases
    exit 0
fi

# Keep only ordinary logs and a few timing lines; no per-line timestamps or snapshots.
if [[ -z "$RESULTS_ROOT" ]]; then
    mkdir -p "$PWD/gpu3gppchan_cicd_results" || exit 1
    RESULTS_ROOT=$(mktemp -d "$PWD/gpu3gppchan_cicd_results/run-XXXXXXXX") || exit 1
fi
mkdir -p "$RESULTS_ROOT" || exit 1
if [[ -n "$(find "$RESULTS_ROOT" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
    echo "ERROR: --output-dir must be new or empty; use a fresh directory for each run" >&2
    exit 1
fi
RUN_LOG="$RESULTS_ROOT/run_cicd_all.log"
SUITE_START=$SECONDS
printf 'SUITE_START\n' > "$RUN_LOG" || exit 1
ACTIVE_STAGE_PID=""
REPORT_READY=false
stop_active_stage() {
    [[ -n "$ACTIVE_STAGE_PID" ]] || return 0
    local attempt
    kill -TERM -- "-$ACTIVE_STAGE_PID" 2>/dev/null || true
    for ((attempt=0; attempt<50; attempt++)); do
        kill -0 -- "-$ACTIVE_STAGE_PID" 2>/dev/null || break
        sleep 0.1
    done
    kill -KILL -- "-$ACTIVE_STAGE_PID" 2>/dev/null || true
    wait "$ACTIVE_STAGE_PID" 2>/dev/null || true
    ACTIVE_STAGE_PID=""
}
generate_suite_report() {
    "$PYTHON_BIN" "$COMPONENT_ROOT/util/generate_report.py" \
        --results "$RESULTS_ROOT" \
        2>&1 | tee "$RESULTS_ROOT/report-generation.log"
}
finish_suite() {
    local result=$?
    trap - EXIT
    trap '' INT TERM
    stop_active_stage
    # Drain both loggers before the final record and before returning to callers.
    exec 1>&3 2>&4
    wait "$STDOUT_LOGGER_PID" "$STDERR_LOGGER_PID" 2>/dev/null || true
    printf 'SUITE_RESULT\t%s\t%s\n' "$result" "$((SECONDS - SUITE_START))" | tee -a "$RUN_LOG"
    # Render only after completion records and loggers are flushed so the report
    # sees the final test outcome. Preserve test failures if rendering also fails.
    if $REPORT_READY && [[ $result -ne 130 && $result -ne 143 ]]; then
        # Reporting owns a process group just like a test stage. Cancellation
        # must still stop its renderer, logger and any descendants.
        trap 'stop_active_stage; exit 130' INT
        trap 'stop_active_stage; exit 143' TERM
        echo "=== Generate regression report ==="
        local report_rc=0
        run_timed_stage report generate_suite_report || report_rc=$?
        if [[ $report_rc -ne 0 ]]; then
            echo "ERROR: report generation failed (exit $report_rc)" >&2
            [[ $result -ne 0 ]] || result=1
        fi
    fi
    exit "$result"
}
trap finish_suite EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# Record setup and preflight diagnostics as well as the timed stages. Duplicate
# the original console descriptors so the logger does not feed back into itself.
exec 3>&1 4>&2
exec > >(tee -a "$RUN_LOG" >&3)
STDOUT_LOGGER_PID=$!
exec 2> >(tee -a "$RUN_LOG" >&4)
STDERR_LOGGER_PID=$!
echo "Results root: $RESULTS_ROOT"
if ! check_python_dependencies; then
    echo "ERROR: Python dependency check failed; aborting" >&2
    exit 1
fi

run_timed_stage() {
    local name="$1"
    local result=0
    local TIMEFORMAT
    shift
    printf -v TIMEFORMAT 'STAGE_SECONDS\t%s\t%%3R' "$name"
    printf 'STAGE_START\t%s\n' "$name" || return $?
    # Give the stage its own process group. Waiting on a background
    # job lets signal traps run immediately while a build or GPU test is active.
    set -m
    (
        set +m
        { time "$@"; } 2>&1
    ) &
    ACTIVE_STAGE_PID=$!
    set +m
    wait "$ACTIVE_STAGE_PID" || result=$?
    stop_active_stage
    printf 'STAGE_RESULT\t%s\t%s\n' "$name" "$result" || return $?
    return "$result"
}

# Selecting cases in one leg implies you only want that leg; with no selection
# both legs run (unchanged default).
RUN_CAL=true
RUN_SWEEP=true
RUN_PYTHON=true
RUN_TDL_CDL=true
RUN_NATIVE=true
RUN_SCALING=true
if $SWEEP_SELECTED && ! $CAL_SELECTED; then RUN_CAL=false; fi
if $CAL_SELECTED && ! $SWEEP_SELECTED; then RUN_SWEEP=false; fi
if $SWEEP_SELECTED || $CAL_SELECTED; then RUN_PYTHON=false; RUN_TDL_CDL=false; RUN_NATIVE=false; RUN_SCALING=false; fi

# A fresh checkout can run the complete workflow without a separate build step.
# Explicit --build-dir callers retain control of their existing build layout.
if [[ -z "$BUILD_DIR" ]]; then
    BUILD_DIR="${GPU3GPPCHAN_STANDALONE_BUILD_DIR:-$COMPONENT_ROOT/build.ci.$(uname -m)}"
    export GPU3GPPCHAN_STANDALONE_BUILD_DIR="$BUILD_DIR"
    if ! $SKIP_BUILD; then
        echo "=== Build gpu3gppchan native examples ==="
        NATIVE_BUILD_ARGS=()
        $RUN_NATIVE && NATIVE_BUILD_ARGS+=(--tests)
        run_timed_stage build bash "$COMPONENT_ROOT/tooling/build.sh" \
            --cuda-archs native --jobs "$CMAKE_BUILD_PARALLEL_LEVEL" \
            "${NATIVE_BUILD_ARGS[@]}" || exit $?
    fi
    EXTRA_CAL_ARGS+=(--build-dir "$BUILD_DIR")
    EXTRA_SWEEP_ARGS+=(--build-dir "$BUILD_DIR")
fi

# Required Linux native lane, shared by preflight and JUnit validation.
NATIVE_REQUIRED_TESTS=(
    gpu3gppchan_wraparound_mobility gpu3gppchan_wraparound_mobility_gpu
    gpu3gppchan_clause75 gpu3gppchan_clause75_gpu gpu3gppchan_sls_abi
    gpu3gppchan_ofdm_cp gpu3gppchan_error_handling gpu3gppchan_isac_selection
    gpu3gppchan_batch_timing gpu3gppchan_cicd_entrypoint
)

# Validate reused builds before spending time on the other regression legs.
# CTest's inventory checks registration and the executable without running tests.
if $RUN_NATIVE; then
    if ! ctest --test-dir "$BUILD_DIR" -L '^gpu3gppchan$' --show-only=json-v1 | \
        "$PYTHON_BIN" -c '
import json
import os
import sys

expected = set(sys.argv[1:])
tests = {test["name"]: test for test in json.load(sys.stdin)["tests"]}
missing = expected - tests.keys()
unavailable = set()
for name in expected & tests.keys():
    test = tests[name]
    command = test.get("command", [])
    disabled = any(prop["name"] == "DISABLED" and prop["value"]
                   for prop in test.get("properties", []))
    if disabled or not command or not os.access(command[0], os.X_OK):
        unavailable.add(name)
if missing or unavailable:
    print(f"ERROR: native tests missing={sorted(missing)}, unavailable={sorted(unavailable)}",
          file=sys.stderr)
    sys.exit(1)
' "${NATIVE_REQUIRED_TESTS[@]}"; then
        echo "ERROR: full regression requires a test-enabled build: $BUILD_DIR" >&2
        echo "Reconfigure it with -DACAR_GPU3GPPCHAN_BUILD_TESTS=ON and build gpu3gppchan_native_tests." >&2
        exit 1
    fi
fi

REPORT_READY=true
CAL_RC=0
if $RUN_CAL; then
    run_timed_stage calibration "$SCRIPT_DIR/run_cicd_calibration.sh" \
        --output-dir "$RESULTS_ROOT/calibration" \
        ${EXTRA_CAL_ARGS[@]+"${EXTRA_CAL_ARGS[@]}"} || CAL_RC=$?
fi

SWEEP_RC=0
if $RUN_SWEEP; then
    run_timed_stage sweep "$SCRIPT_DIR/run_param_sweep.sh" \
        --output-dir "$RESULTS_ROOT/sweep" \
        ${EXTRA_SWEEP_ARGS[@]+"${EXTRA_SWEEP_ARGS[@]}"} || SWEEP_RC=$?
fi

PYTHON_RC=0
if $RUN_PYTHON; then
    # The package test owns its local venv. Clear the system-Python selection
    # used by the analysis legs so it can configure, build, and install the
    # wheel with the appropriate GPU3GPP preset.
    run_timed_stage python env -u PYTHON_BIN \
        GPU3GPPCHAN_JUNIT_XML="$RESULTS_ROOT/python/pytest.xml" \
        "$SCRIPT_DIR/run_python_tests.sh" || PYTHON_RC=$?
fi

TDL_CDL_RC=0
if $RUN_TDL_CDL; then
    run_timed_stage tdl/cdl "$SCRIPT_DIR/run_tdl_cdl.sh" \
        --output-dir "$RESULTS_ROOT/tdl_cdl" \
        ${EXTRA_CAL_ARGS[@]+"${EXTRA_CAL_ARGS[@]}"} || TDL_CDL_RC=$?
fi

# CTest uses this component build only; SDK subsystem tests are not selected.
run_native_tests() {
    local report_dir="$RESULTS_ROOT/native"
    mkdir -p "$report_dir" || return $?
    # Avoid accepting an old report when CTest fails to write a new one.
    rm -f "$report_dir/ctest.xml" || return $?
    ctest --test-dir "$BUILD_DIR" -L '^gpu3gppchan$' \
        --output-on-failure --no-tests=error \
        --output-junit "$report_dir/ctest.xml" \
        2>&1 | tee "$report_dir/ctest.log" || return $?
    # CTest treats GPU-unavailable skips as success. This complete regression
    # requires both native CPU/GPU pairs and the ABI check to actually execute.
    "$PYTHON_BIN" - "$report_dir/ctest.xml" "${NATIVE_REQUIRED_TESTS[@]}" <<'PYTHON'
import sys
import xml.etree.ElementTree as ET

expected = set(sys.argv[2:])
root = ET.parse(sys.argv[1]).getroot()
cases = {case.attrib["name"]: case for case in root.iter("testcase")}
missing = expected - cases.keys()
skipped = {name for name in expected & cases.keys()
           if cases[name].find("skipped") is not None
           or cases[name].get("status") in {"notrun", "disabled"}}
if missing or skipped:
    print(f"ERROR: native tests missing={sorted(missing)}, skipped={sorted(skipped)}",
          file=sys.stderr)
    sys.exit(1)
PYTHON
}

NATIVE_RC=0
if $RUN_NATIVE; then
    run_timed_stage native run_native_tests || NATIVE_RC=$?
fi

# Keep benchmark occupancy and measurement failures separate from package tests.
run_scaling_stage() {
    "$PYTHON_BIN" "$SCRIPT_DIR/run_scaling.py" \
        --binary "$BUILD_DIR/examples/sls_chan/sls_chan_ex" \
        --output-dir "$RESULTS_ROOT/scaling" --gpu "${GPU3GPPCHAN_SCALING_GPU:-0}" \
        2>&1 | tee "$RESULTS_ROOT/scaling.log"
}
SCALING_RC=0
if $RUN_SCALING; then
    run_timed_stage scaling run_scaling_stage || SCALING_RC=$?
fi

{
    echo ""
    echo "============================================================"
    echo "gpu3gppchan CICD SUMMARY"
    echo "============================================================"
    if $RUN_CAL; then
        [ $CAL_RC -eq 0 ] && echo "  calibration : PASS" || echo "  calibration : FAIL (exit $CAL_RC)"
    else
        echo "  calibration : SKIP (per-case selection)"
    fi
    if $RUN_SWEEP; then
        [ $SWEEP_RC -eq 0 ] && echo "  sweep       : PASS" || echo "  sweep       : FAIL (exit $SWEEP_RC)"
    else
        echo "  sweep       : SKIP (per-leg selection)"
    fi
    if $RUN_PYTHON; then
        [ $PYTHON_RC -eq 0 ] && echo "  python      : PASS" || echo "  python      : FAIL (exit $PYTHON_RC)"
    else
        echo "  python      : SKIP (per-case selection)"
    fi
    if $RUN_TDL_CDL; then
        [ $TDL_CDL_RC -eq 0 ] && echo "  tdl/cdl     : PASS" || echo "  tdl/cdl     : FAIL (exit $TDL_CDL_RC)"
    else
        echo "  tdl/cdl     : SKIP (per-case selection)"
    fi
    if $RUN_NATIVE; then
        [ $NATIVE_RC -eq 0 ] && echo "  native      : PASS" || echo "  native      : FAIL (exit $NATIVE_RC)"
    else
        echo "  native      : SKIP (per-case selection)"
    fi
    if $RUN_SCALING; then
        [ $SCALING_RC -eq 0 ] && echo "  scaling     : PASS" || echo "  scaling     : FAIL (exit $SCALING_RC)"
    else
        echo "  scaling     : SKIP (per-case/leg selection)"
    fi
    echo "  results     : $RESULTS_ROOT"
    echo "============================================================"

}

if [ $CAL_RC -ne 0 ] || [ $SWEEP_RC -ne 0 ] || [ $PYTHON_RC -ne 0 ] || [ $TDL_CDL_RC -ne 0 ] || [ $NATIVE_RC -ne 0 ] || [ $SCALING_RC -ne 0 ]; then
    exit 1
fi
echo "gpu3gppchan CICD: PASS"
