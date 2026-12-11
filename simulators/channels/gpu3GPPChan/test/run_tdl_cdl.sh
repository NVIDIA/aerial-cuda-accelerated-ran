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

# TDL/CDL regression leg for gpu3gppchan CICD.
#
# Builds the link-level examples, generates fresh TDL and CDL H5 output for
# CIR-only and CFR modes, then compares the TTI0 output with the independent
# NumPy reference implementations under util/tdl_cdl_verification. The runner
# also generates a customized CDL-C profile and strictly verifies its requested
# per-link AOD means, ASD spreads, scale factors, ray angles, and pathloss gains.
# Equal-seed reruns must produce bitwise-identical random state and CIR output.
# Focused pytest checks cover antenna matrices, statistical K, and CLI boundaries.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SDK_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
ENV_DETECTOR="$SCRIPT_DIR/../tooling/detect_environment.sh"
source "$ENV_DETECTOR"
DEFAULT_VERIFY_RUNNER="$SDK_ROOT/simulators/channels/gpu3GPPChan/util/tdl_cdl_verification/run_tdl_cdl_verify.sh"
VERIFY_RUNNER="${GPU3GPPCHAN_TDL_CDL_VERIFY_RUNNER:-$DEFAULT_VERIFY_RUNNER}"
BUILD_ROOT="${GPU3GPPCHAN_BUILD_DIR:-}"
OUTPUT_DIR="$PWD/gpu3gppchan_cicd_results/tdl_cdl"
PYTHON_REQUEST="${PYTHON_BIN:-}"
SKIP_BUILD=false
KEEP_H5=false

usage() {
    cat <<EOF
gpu3gppchan TDL/CDL H5 verification

Usage: $0 [options]
  --output-dir DIR    Results directory (default: ./gpu3gppchan_cicd_results/tdl_cdl)
  --build-dir DIR     CMake build root (default: auto-detected host/container build)
  --skip-build        Use existing tdl_chan_ex and cdl_chan_ex binaries
  --keep-h5           Keep generated H5 files after a successful verification
  --python PATH       Python interpreter (default: \$PYTHON_BIN or auto-detected)
  --help              This message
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
            mkdir -p "$2"
            OUTPUT_DIR="$(cd "$2" && pwd)"
            shift 2
            ;;
        --build-dir)
            require_option_value "$@"
            BUILD_ROOT="$2"
            shift 2
            ;;
        --skip-build) SKIP_BUILD=true; shift ;;
        --keep-h5) KEEP_H5=true; shift ;;
        --python)
            require_option_value "$@"
            PYTHON_REQUEST="$2"
            shift 2
            ;;
        --help|-h) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 1 ;;
    esac
done

gpu3gppchan_detect_environment "$PYTHON_REQUEST" "$BUILD_ROOT" || exit 1
PYTHON_BIN="$GPU3GPPCHAN_PYTHON_BIN"
BUILD_ROOT="$GPU3GPPCHAN_BUILD_ROOT"
EXAMPLES_DIR="$GPU3GPPCHAN_EXAMPLES_DIR"

[[ -x "$PYTHON_BIN" ]] || {
    echo "ERROR: Python interpreter not executable: $PYTHON_BIN" >&2
    exit 1
}
[[ -x "$VERIFY_RUNNER" ]] || {
    echo "ERROR: verification runner not executable: $VERIFY_RUNNER" >&2
    exit 1
}

if ! $SKIP_BUILD; then
    CMAKE_BUILD_ROOT="$(gpu3gppchan_cmake_build_root "$BUILD_ROOT")"
    [[ -f "$CMAKE_BUILD_ROOT/CMakeCache.txt" ]] || {
        echo "ERROR: CMake build is not configured: $CMAKE_BUILD_ROOT" >&2
        exit 1
    }
    echo ">>> Building TDL/CDL examples"
    cmake --build "$CMAKE_BUILD_ROOT" --target tdl_chan_ex cdl_chan_ex
fi

mkdir -p "$OUTPUT_DIR"
WORK_DIR="$(mktemp -d "$OUTPUT_DIR/h5.XXXXXX")"
LOG_FILE="$OUTPUT_DIR/run.log"
SUMMARY_FILE="$OUTPUT_DIR/summary.txt"

write_summary() {
    local status=$1
    local exit_code=$2
    local h5_result=$3
    {
        printf 'TDL/CDL verification: %s\n' "$status"
        printf 'exit_code: %s\n' "$exit_code"
        printf 'log: %s\n' "$LOG_FILE"
        printf 'H5: %s\n' "$h5_result"
    } > "$SUMMARY_FILE"
}

echo "============================================================"
echo "gpu3gppchan TDL/CDL H5 verification"
echo "  runtime:  $GPU3GPPCHAN_RUNTIME_KIND"
echo "  examples: $EXAMPLES_DIR"
echo "  H5:       $WORK_DIR"
echo "  Python:   $PYTHON_BIN"
echo "============================================================"

set +e
"$VERIFY_RUNNER" \
    --build-dir "$EXAMPLES_DIR" \
    --out-dir "$WORK_DIR" \
    --python "$PYTHON_BIN" \
    --junit-xml "$OUTPUT_DIR/pytest.xml" \
    --quick \
    --tti0-only 2>&1 | tee "$LOG_FILE"
PIPELINE_RC=("${PIPESTATUS[@]}")
RC=${PIPELINE_RC[0]}
if [[ $RC -eq 0 && ${PIPELINE_RC[1]} -ne 0 ]]; then
    RC=${PIPELINE_RC[1]}
fi
set -e

if [[ $RC -ne 0 ]]; then
    write_summary "FAIL" "$RC" "retained for debugging at $WORK_DIR"
    echo "TDL/CDL verification: FAIL (exit $RC)" >&2
    echo "Retained H5 output for debugging: $WORK_DIR" >&2
    echo "Summary: $SUMMARY_FILE" >&2
    exit "$RC"
fi

if $KEEP_H5; then
    write_summary "PASS" 0 "retained by --keep-h5 at $WORK_DIR"
    echo "Retained H5 output: $WORK_DIR"
else
    if [[ "$WORK_DIR" != "$OUTPUT_DIR"/h5.* ]]; then
        write_summary "FAIL" 1 "retained because cleanup safety check failed at $WORK_DIR"
        echo "ERROR: refusing to remove unexpected work directory: $WORK_DIR" >&2
        exit 1
    fi
    if ! rm -rf -- "$WORK_DIR"; then
        write_summary "FAIL" 1 "retained because cleanup failed at $WORK_DIR"
        echo "ERROR: unable to remove successful H5 output: $WORK_DIR" >&2
        exit 1
    fi
    write_summary "PASS" 0 "removed after successful verification"
    echo "Removed successful H5 output: $WORK_DIR"
fi
echo "TDL/CDL verification: PASS"
echo "Summary: $SUMMARY_FILE"
