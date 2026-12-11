#!/bin/bash

# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

# usage: ./perf_func_ml_bfw.sh <test_vectors_folder> <cuphy_build_folder> [gpu_ID=0] [Python_version=python3]
# Generate and provision all eight MLBF TVs before running this suite.
# The complete suite requires MLBF and full-rank support enabled in the build.

set -eo pipefail

if [[ $# -lt 2 || $# -gt 4 ]]; then
    echo "Usage: $0 <test_vectors_folder> <cuphy_build_folder> [gpu_ID=0] [python=python3]" >&2
    exit 1
fi

SCRIPT_PATH=$(realpath "$0")
SCRIPT_FOLDER=$(dirname "$SCRIPT_PATH")
SRC_TEST_FOLDER=$(dirname "$SCRIPT_FOLDER")
VECTORS_FOLDER=$1
BUILD_FOLDER=$2
GPU_ID=${3:-0}
PYTHON3=${4:-python3}
echo "SRC test/ folder is: $SRC_TEST_FOLDER"
echo "GPU_ID=$GPU_ID"
echo "RUN_COMPUTE_SANITIZER=0 (MLBF skips compute-sanitizer)"
"$PYTHON3" --version

# pipefail propagates benchmark and log-write failures to the caller.
function runTest {
    local test_name=$1
    shift
    echo "Running $test_name"
    printf 'Command:'
    printf ' %q' "$@"
    printf '\n'
    "$@" | tee run.log
}

# measure.py is a performance runner: retain the benchmark's exit status and
# turn its saved reference diagnostics into functional CI failures.
function runMlBfwPerf() (
    local case_yaml=$1
    shift
    local run_dir
    run_dir=$(mktemp -d) || return 1
    trap 'rm -rf -- "$run_dir"' EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
    mkdir -p "$run_dir/cubb_gpu_test_bench"
    export CUDA_VISIBLE_DEVICES="$GPU_ID"
    export ML_BFW_BENCHMARK="$BUILD_FOLDER/cubb_gpu_test_bench/cubb_gpu_test_bench"
    export ML_BFW_STATUS_FILE="$run_dir/benchmark.status"
    cat > "$run_dir/cubb_gpu_test_bench/cubb_gpu_test_bench" <<'BENCHMARK'
#!/bin/bash
"$ML_BFW_BENCHMARK" "$@"
benchmark_status=$?
printf '%s\n' "$benchmark_status" >> "$ML_BFW_STATUS_FILE"
exit "$benchmark_status"
BENCHMARK
    chmod +x "$run_dir/cubb_gpu_test_bench/cubb_gpu_test_bench"
    cd "$run_dir"
    local measure_status=0 benchmark_status
    "$PYTHON3" "$SRC_TEST_FOLDER/measure.py" --yaml "$case_yaml" \
        --bfw_ml_config "$ML_BFW_CONFIG" "$@" \
        --cuphy "$run_dir" --save_buffers || measure_status=$?
    shopt -s nullglob
    local buffer_files=(buffer-*.txt)
    shopt -u nullglob
    if [[ ${#buffer_files[@]} == 1 ]]; then
        cat "${buffer_files[0]}"
    fi
    if [[ "$measure_status" != 0 ]]; then
        return "$measure_status"
    fi
    if [[ ! -f "$ML_BFW_STATUS_FILE" || ${#buffer_files[@]} != 1 ]]; then
        echo "MLBF expected one benchmark exit status and one cell-count point's reference output" >&2
        return 1
    fi
    # One cell-count point and one processing mode must launch exactly once.
    benchmark_status=$(cat "$ML_BFW_STATUS_FILE")
    if [[ ! "$benchmark_status" =~ ^[0-9]+$ ]]; then
        echo "MLBF expected exactly one benchmark exit status" >&2
        return 1
    fi
    if [[ "$benchmark_status" != 0 ]] &&
       ! { [[ "${ENABLE_ML_BFW_MI:-0}" == 1 && "$benchmark_status" == 1 ]] && grep -Fq "DLBFW MI reference check: FAILED!" "${buffer_files[0]}"; }; then
        echo "MLBF benchmark exited with status $benchmark_status" >&2
        return "$benchmark_status"
    fi
    if [[ "${ENABLE_ML_BFW_MI:-0}" == 1 ]] && grep -Eq 'MLBF_MI |DLBFW MI reference check:' "${buffer_files[0]}"; then
        grep -E 'MLBF_MI |DLBFW MI reference check:' "${buffer_files[0]}" | tee -a "$ML_BFW_MI_LOG"
    fi
    local reference_status=0
    "$PYTHON3" - "$SRC_TEST_FOLDER" "${buffer_files[0]}" "${ENABLE_ML_BFW_MI:-0}" <<'REFERENCE_CHECK' || reference_status=$?
import sys
sys.path.insert(0, sys.argv[1])
from measure.check_ref_mismatch import check_ref_mismatch
with open(sys.argv[2]) as stream:
    passed, results = check_ref_mismatch(stream.readlines())
channels = results["ref_check_channels"]
if sys.argv[3] != "1":
    sys.exit(0 if passed and "PDSCH" in channels else 1)
pdsch_checks = channels.get("PDSCH", {}).get("checks", {})
# Explicit MI runs require a native MI verdict alongside the PDSCH reference.
if not pdsch_checks.get("reference", {}).get("pass") or "mlbf_mi" not in pdsch_checks:
    sys.exit(1)
if any(not check["pass"] for name, check in channels.items() if name != "PDSCH"):
    sys.exit(1)
sys.exit(0 if passed else 2)
REFERENCE_CHECK
    if [[ "$reference_status" == 2 ]]; then
        touch "$ML_BFW_MI_FAILURE_FILE"
    elif [[ "$reference_status" != 0 ]]; then
        return "$reference_status"
    elif [[ "$benchmark_status" != 0 ]]; then
        return "$benchmark_status"
    fi
)

# Require expected fallback diagnostics and reject unexpected routes.
# Successful ML-only and mixed invocations do not emit routing logs.
# When enabled, MI checks select references using the native route.
function checkMlBfwFallback {
    local expected_route=${1:-'^$'}
    if ! grep -Fq 'DL BFW module: MLBF' run.log; then
        echo "MLBF module selection was not reported" >&2
        return 1
    fi
    if [[ "$expected_route" != '^$' ]] && ! grep -Eq "$expected_route" run.log; then
        echo "MLBF did not report the expected route" >&2
        return 1
    fi
    if grep -F 'BFW routing:' run.log | grep -Ev "$expected_route"; then
        echo "MLBF reported an unexpected route" >&2
        return 1
    fi
}

# measure.py owns MPS for the MLBF runs. Run the complete suite only on qualified builds.
ML_BFW_BUILD_CACHE="$BUILD_FOLDER/CMakeCache.txt"
if [[ ! -f "$ML_BFW_BUILD_CACHE" ]]; then
    ML_BFW_BUILD_CACHE="$BUILD_FOLDER/../CMakeCache.txt"
fi
if [[ ! -f "$ML_BFW_BUILD_CACHE" ]]; then
    echo "Cannot determine MLBF build options: CMakeCache.txt was not found" >&2
    exit 1
fi
if ! grep -Eiq '^ACAR_ENABLE_ML_BFW:BOOL=(ON|TRUE|YES|Y|1)$' "$ML_BFW_BUILD_CACHE" ||
   ! grep -Eiq '^ACAR_ML_BFW_FULL_RANK:BOOL=(ON|TRUE|YES|Y|1)$' "$ML_BFW_BUILD_CACHE"; then
    echo "Skipping MLBF Phase 3 tests: ACAR_ENABLE_ML_BFW=ON and ACAR_ML_BFW_FULL_RANK=ON are required."
    exit 0
fi
BUILD_FOLDER=$(realpath "$BUILD_FOLDER")
VECTORS_FOLDER=$(realpath "$VECTORS_FOLDER")
ML_BFW_YAML_FOLDER="$SCRIPT_FOLDER"
ML_BFW_CONFIG="$SRC_TEST_FOLDER/../../cuPHY/config/ml_bfw_config.yaml"
if [[ ! -f "$ML_BFW_CONFIG" ]]; then
    echo "MLBF deployment configuration is missing: $ML_BFW_CONFIG" >&2
    exit 1
fi
ML_BFW_CONFIG=$(realpath "$ML_BFW_CONFIG")
if [[ ! -x "$BUILD_FOLDER/cubb_gpu_test_bench/cubb_gpu_test_bench" ]]; then
    echo "MLBF benchmark executable is missing from $BUILD_FOLDER" >&2
    exit 1
fi
ML_BFW_GPU_FREQ=$(nvidia-smi -i "$GPU_ID" --query-gpu=clocks.current.graphics --format=csv,noheader,nounits)
# Supply the existing numeric --target option with all SMs on the selected GPU.
ML_BFW_GPU_SMS=$(CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON3" - <<'GPU_SMS'
from cuda.bindings import runtime
status, sms = runtime.cudaDeviceGetAttribute(
    runtime.cudaDeviceAttr.cudaDevAttrMultiProcessorCount, 0)
if status != runtime.cudaError_t.cudaSuccess:
    raise RuntimeError(f"Cannot query MLBF GPU SM count: {status}")
print(sms)
GPU_SMS
)
if [[ ! "$ML_BFW_GPU_FREQ" =~ ^[1-9][0-9]*$ || ! "$ML_BFW_GPU_SMS" =~ ^[1-9][0-9]*$ ]]; then
    echo "Cannot determine GPU clock and SM count for MLBF" >&2
    exit 1
fi
ML_BFW_ROUTE_COUNT=', reason_count=[1-9][0-9]*( |$)'
ML_BFW_RZF_FALLBACK_PATTERN="BFW routing: module=rZF, reason=MLBF_TARGET_SNR_NOT_PROVIDED, groups=1, mu_groups=1, su_groups=0, group=0, active_entries=0$ML_BFW_ROUTE_COUNT"
ML_BFW_MULTI_MU_PATTERN="BFW routing: module=rZF, reason=MLBF_MULTIPLE_MU_GROUPS, groups=3, mu_groups=2, su_groups=1, group=0, active_entries=0$ML_BFW_ROUTE_COUNT"
ML_BFW_SU_ONLY_PATTERN="BFW routing: module=rZF, reason=MLBF_NO_MU_GROUP, groups=2, mu_groups=0, su_groups=2, group=0, active_entries=0$ML_BFW_ROUTE_COUNT"
ML_BFW_SUITE_STATE=$(mktemp -d)
trap 'rm -rf -- "$ML_BFW_SUITE_STATE"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
ML_BFW_MI_FAILURE_FILE="$ML_BFW_SUITE_STATE/mi-failed"
ML_BFW_MI_LOG="$PWD/mlbf_mi.log"
for process_mode in 0 1; do
    ML_BFW_MODE_ARGS=()
    if [[ "$process_mode" == 1 ]]; then
        ML_BFW_MODE_ARGS=(--graph)
    fi
    runTest "MLBF BFW-1 TVnr 9890 cuPHY MPS (mode $process_mode)" \
        runMlBfwPerf "$ML_BFW_YAML_FOLDER/ml_bfw_9890.yaml" \
        --vectors "$VECTORS_FOLDER" --gpu "$GPU_ID" \
        --freq "$ML_BFW_GPU_FREQ" --target "$ML_BFW_GPU_SMS" "${ML_BFW_MODE_ARGS[@]}"
    checkMlBfwFallback

    runTest "MLBF BFW-2 TVnr 9892 cuPHY MPS (mode $process_mode)" \
        runMlBfwPerf "$ML_BFW_YAML_FOLDER/ml_bfw_9892.yaml" \
        --vectors "$VECTORS_FOLDER" --gpu "$GPU_ID" \
        --freq "$ML_BFW_GPU_FREQ" --target "$ML_BFW_GPU_SMS" "${ML_BFW_MODE_ARGS[@]}"
    checkMlBfwFallback

    runTest "MLBF BFW-3 TVnr 9894 cuPHY MPS (mode $process_mode)" \
        runMlBfwPerf "$ML_BFW_YAML_FOLDER/ml_bfw_9894.yaml" \
        --vectors "$VECTORS_FOLDER" --gpu "$GPU_ID" \
        --freq "$ML_BFW_GPU_FREQ" --target "$ML_BFW_GPU_SMS" "${ML_BFW_MODE_ARGS[@]}"
    checkMlBfwFallback

    runTest "MLBF BFW-4 TVnr 9896 cuPHY MPS (mode $process_mode)" \
        runMlBfwPerf "$ML_BFW_YAML_FOLDER/ml_bfw_9896.yaml" \
        --vectors "$VECTORS_FOLDER" --gpu "$GPU_ID" \
        --freq "$ML_BFW_GPU_FREQ" --target "$ML_BFW_GPU_SMS" "${ML_BFW_MODE_ARGS[@]}"
    checkMlBfwFallback

    runTest "MLBF BFW-5 TVnr 9898 expected rZF fallback cuPHY MPS (mode $process_mode)" \
        runMlBfwPerf "$ML_BFW_YAML_FOLDER/ml_bfw_9898.yaml" \
        --vectors "$VECTORS_FOLDER" --gpu "$GPU_ID" \
        --freq "$ML_BFW_GPU_FREQ" --target "$ML_BFW_GPU_SMS" "${ML_BFW_MODE_ARGS[@]}"
    checkMlBfwFallback "$ML_BFW_RZF_FALLBACK_PATTERN"

    runTest "MLBF BFW-6 TVnr 9900 mixed MLBF/rZF cuPHY MPS (mode $process_mode)" \
        runMlBfwPerf "$ML_BFW_YAML_FOLDER/ml_bfw_9900.yaml" \
        --vectors "$VECTORS_FOLDER" --gpu "$GPU_ID" \
        --freq "$ML_BFW_GPU_FREQ" --target "$ML_BFW_GPU_SMS" "${ML_BFW_MODE_ARGS[@]}"
    checkMlBfwFallback

    runTest "MLBF BFW-7 TVnr 9902 expected multi-MU rZF fallback cuPHY MPS (mode $process_mode)" \
        runMlBfwPerf "$ML_BFW_YAML_FOLDER/ml_bfw_9902.yaml" \
        --vectors "$VECTORS_FOLDER" --gpu "$GPU_ID" \
        --freq "$ML_BFW_GPU_FREQ" --target "$ML_BFW_GPU_SMS" "${ML_BFW_MODE_ARGS[@]}"
    checkMlBfwFallback "$ML_BFW_MULTI_MU_PATTERN"

    runTest "MLBF BFW-8 TVnr 9904 expected SU-only rZF fallback cuPHY MPS (mode $process_mode)" \
        runMlBfwPerf "$ML_BFW_YAML_FOLDER/ml_bfw_9904.yaml" \
        --vectors "$VECTORS_FOLDER" --gpu "$GPU_ID" \
        --freq "$ML_BFW_GPU_FREQ" --target "$ML_BFW_GPU_SMS" "${ML_BFW_MODE_ARGS[@]}"
    checkMlBfwFallback "$ML_BFW_SU_ONLY_PATTERN"
done
if [[ -f "$ML_BFW_MI_FAILURE_FILE" ]]; then
    exit 1
fi
