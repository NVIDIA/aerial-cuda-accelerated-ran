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

# usage: ./perf_func_ml_chest.sh <test_vectors_folder> <cuphy_build_folder> [gpu_ID=0] [Python_version=python3]
# Generate and provision all six ML ChEst TVs before running this suite.
# Build with ACAR_ENABLE_ML_CHEST=ON and include the ml_chest_runtime target.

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
echo "RUN_COMPUTE_SANITIZER=0 (ML ChEst skips compute-sanitizer)"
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

# Reject fallback messages except the explicitly expected ChEst-6 MMSE group.
function checkMlChestFallback {
    local allowed_fallback=${1:-'^$'}
    if ! grep -Fq 'ML-based ChEst initialized:' run.log; then
        echo "ML ChEst runtime initialization was not reported" >&2
        return 1
    fi
    if grep -F 'ML-based ChEst fallback:' run.log | grep -Ev "$allowed_fallback"; then
        echo "ML ChEst reported an unexpected MMSE fallback" >&2
        return 1
    fi
    if [[ "$allowed_fallback" != '^$' ]]; then
        # Each pipeline admits seven groups: layers x DMRS occasions yield
        # 17 ML samples and three samples in the single MMSE fallback group.
        local expected_route='ML-based ChEst routing summary: scope=full_slot_admission setup=1 ml_admitted_groups=7 ml_admitted_samples=17 mmse_routed_groups=1 mmse_routed_samples=3 capacity=32 active_plans=0xf( |$)'
        local expected_counter='ML-based ChEst fallback counter: scope=full_slot_admission reason=dmrs_occasions slot_groups=1 total_groups=1 emitted=1 suppressed=0( |$)'
        if [[ $(grep -Fc 'ML-based ChEst routing summary:' run.log) != 2 ||
              $(grep -Ec "$expected_route" run.log) != 2 ||
              $(grep -Fc 'ML-based ChEst fallback counter:' run.log) != 2 ||
              $(grep -Ec "$expected_counter" run.log) != 2 ]]; then
            echo "ChEst-6 requires 7 ML groups/17 samples, 1 MMSE group/3 samples, capacity 32 and one unsuppressed fallback per pipeline" >&2
            return 1
        fi
    fi
}

# measure.py saves benchmark stdout and treats reference errors as diagnostics.
# Keep its exit status and buffer checks here for the functional CI runs.
function runMlChestPerf() (
    local case_yaml=$1
    shift
    local run_dir
    run_dir=$(mktemp -d) || return 1
    trap 'rm -rf -- "$run_dir"' EXIT
    mkdir -p "$run_dir/cubb_gpu_test_bench"
    export CUDA_VISIBLE_DEVICES="$GPU_ID"
    export ML_CHEST_BENCHMARK="$BUILD_FOLDER/cubb_gpu_test_bench/cubb_gpu_test_bench"
    export ML_CHEST_STATUS_FILE="$run_dir/benchmark.status"
    # Capture INFO routing diagnostics without changing the SDK's nvlog config.
    mkdir -p "$run_dir/cuPHY/nvlog/config"
    awk '
        /^ *- 908:/ { pusch=1; found=1; print; print "      shm_level: 5"; next }
        /^ *- [0-9]+:/ { pusch=0 }
        pusch && /^ *shm_level:/ { next }
        { print }
        END { if (!found) exit 1 }
    ' "$SRC_TEST_FOLDER/../../cuPHY/nvlog/config/nvlog_config.yaml" > "$run_dir/cuPHY/nvlog/config/nvlog_config.yaml" || return 1
    export CUBB_HOME="$run_dir" AERIAL_LOG_PATH="$run_dir"
    cat > "$run_dir/cubb_gpu_test_bench/cubb_gpu_test_bench" <<'BENCHMARK'
#!/bin/bash
"$ML_CHEST_BENCHMARK" "$@"
benchmark_status=$?
printf '%s\n' "$benchmark_status" >> "$ML_CHEST_STATUS_FILE"
exit "$benchmark_status"
BENCHMARK
    chmod +x "$run_dir/cubb_gpu_test_bench/cubb_gpu_test_bench"
    cd "$run_dir"
    local measure_status=0 benchmark_status
    "$PYTHON3" "$SRC_TEST_FOLDER/measure.py" --yaml "$case_yaml" \
        --trt_chest_config "$ML_CHEST_CONFIG" "$@" --cuphy "$run_dir" --save_buffers || measure_status=$?
    if [[ -f buffer-01.txt ]]; then
        cat buffer-01.txt
    fi
    if [[ "$measure_status" != 0 ]]; then
        return "$measure_status"
    fi
    if [[ ! -f "$ML_CHEST_STATUS_FILE" || ! -f buffer-01.txt ]]; then
        echo "ML ChEst benchmark did not produce an exit status and reference output" >&2
        return 1
    fi
    # One cell-count point and one processing mode must launch exactly once.
    benchmark_status=$(cat "$ML_CHEST_STATUS_FILE")
    if [[ ! "$benchmark_status" =~ ^[0-9]+$ ]]; then
        echo "ML ChEst expected exactly one benchmark exit status" >&2
        return 1
    fi
    if [[ "$benchmark_status" != 0 ]]; then
        echo "ML ChEst benchmark exited with status $benchmark_status" >&2
        return "$benchmark_status"
    fi
    if [[ ! -f cubb_gpu_test_bench.log ]]; then
        echo "ML ChEst benchmark did not produce its routing log" >&2
        return 1
    fi
    grep -E 'ML-based ChEst (routing summary|fallback counter):' cubb_gpu_test_bench.log || true
    "$PYTHON3" - "$SRC_TEST_FOLDER" buffer-01.txt <<'REFERENCE_CHECK'
import sys
sys.path.insert(0, sys.argv[1])
from measure.check_ref_mismatch import check_ref_mismatch
with open(sys.argv[2]) as stream:
    passed, results = check_ref_mismatch(stream.readlines(), cell_count=1)
sys.exit(0 if passed and "PUSCH" in results["ref_check_channels"] else 1)
REFERENCE_CHECK
)

# measure.py owns MPS for these PUSCH-only stream and graph runs.
# Standalone testBenches builds keep the cache here; SDK builds keep it one level up.
ML_CHEST_BUILD_CACHE="$BUILD_FOLDER/CMakeCache.txt"
if [[ ! -f "$ML_CHEST_BUILD_CACHE" ]]; then
    ML_CHEST_BUILD_CACHE="$BUILD_FOLDER/../CMakeCache.txt"
fi
if [[ ! -f "$ML_CHEST_BUILD_CACHE" ]]; then
    echo "Cannot determine ML ChEst build options: CMakeCache.txt was not found" >&2
    exit 1
fi
if ! grep -Eiq '^ACAR_ENABLE_ML_CHEST:BOOL=(ON|TRUE|YES|Y|1)$' "$ML_CHEST_BUILD_CACHE"; then
    echo "Skipping ML ChEst Phase 3 tests: ACAR_ENABLE_ML_CHEST=ON is required."
    exit 0
fi
BUILD_FOLDER=$(realpath "$BUILD_FOLDER")
VECTORS_FOLDER=$(realpath "$VECTORS_FOLDER")
ML_CHEST_YAML_FOLDER="$SCRIPT_FOLDER"
ML_CHEST_CONFIG="$SRC_TEST_FOLDER/../../cuPHY/config/ml_chest_config.yaml"
if [[ ! -f "$ML_CHEST_CONFIG" ]]; then
    echo "ML ChEst factory configuration is missing: $ML_CHEST_CONFIG" >&2
    exit 1
fi
ML_CHEST_CONFIG=$(realpath "$ML_CHEST_CONFIG")
if [[ ! -x "$BUILD_FOLDER/cubb_gpu_test_bench/cubb_gpu_test_bench" ]]; then
    echo "ML ChEst benchmark executable is missing from $BUILD_FOLDER" >&2
    exit 1
fi
ML_CHEST_GPU_FREQ=$(nvidia-smi -i "$GPU_ID" --query-gpu=clocks.current.graphics --format=csv,noheader,nounits)
ML_CHEST_GPU_SMS=$(CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON3" - <<'GPU_SMS'
from cuda.bindings import runtime
error, sms = runtime.cudaDeviceGetAttribute(runtime.cudaDeviceAttr.cudaDevAttrMultiProcessorCount, 0)
if error != runtime.cudaError_t.cudaSuccess:
    raise RuntimeError(f"Failed to query GPU SM count: {error}")
print(sms)
GPU_SMS
)
if [[ ! "$ML_CHEST_GPU_FREQ" =~ ^[1-9][0-9]*$ || ! "$ML_CHEST_GPU_SMS" =~ ^[1-9][0-9]*$ ]]; then
    echo "Cannot determine GPU clock and SM count for ML ChEst" >&2
    exit 1
fi
ML_CHEST_MMSE_FALLBACK_PATTERN='ML-based ChEst fallback:.*group=0 route=MMSE reason=dmrs_occasions .*layers=1 .*start_prb=18 prbs=8 .*dmrs_occasions=3 .*dmrs_bitmap=0x884 '
for process_mode in 0 1; do
    ML_CHEST_MODE_ARGS=()
    if [[ "$process_mode" == 1 ]]; then
        ML_CHEST_MODE_ARGS=(--graph)
    fi
    runTest "ML ChEst-1 TVnr 7994 cuPHY MPS (mode $process_mode)" \
        runMlChestPerf "$ML_CHEST_YAML_FOLDER/ml_chest_7994.yaml" \
        --vectors "$VECTORS_FOLDER" --gpu "$GPU_ID" \
        --freq "$ML_CHEST_GPU_FREQ" --target "$ML_CHEST_GPU_SMS" "${ML_CHEST_MODE_ARGS[@]}"
    checkMlChestFallback

    runTest "ML ChEst-2 TVnr 7995 cuPHY MPS (mode $process_mode)" \
        runMlChestPerf "$ML_CHEST_YAML_FOLDER/ml_chest_7995.yaml" \
        --vectors "$VECTORS_FOLDER" --gpu "$GPU_ID" \
        --freq "$ML_CHEST_GPU_FREQ" --target "$ML_CHEST_GPU_SMS" "${ML_CHEST_MODE_ARGS[@]}"
    checkMlChestFallback

    runTest "ML ChEst-3 TVnr 7996 cuPHY MPS (mode $process_mode)" \
        runMlChestPerf "$ML_CHEST_YAML_FOLDER/ml_chest_7996.yaml" \
        --vectors "$VECTORS_FOLDER" --gpu "$GPU_ID" \
        --freq "$ML_CHEST_GPU_FREQ" --target "$ML_CHEST_GPU_SMS" "${ML_CHEST_MODE_ARGS[@]}"
    checkMlChestFallback

    runTest "ML ChEst-4 TVnr 7997 cuPHY MPS (mode $process_mode)" \
        runMlChestPerf "$ML_CHEST_YAML_FOLDER/ml_chest_7997.yaml" \
        --vectors "$VECTORS_FOLDER" --gpu "$GPU_ID" \
        --freq "$ML_CHEST_GPU_FREQ" --target "$ML_CHEST_GPU_SMS" "${ML_CHEST_MODE_ARGS[@]}"
    checkMlChestFallback

    runTest "ML ChEst-5 TVnr 7998 cuPHY MPS (mode $process_mode)" \
        runMlChestPerf "$ML_CHEST_YAML_FOLDER/ml_chest_7998.yaml" \
        --vectors "$VECTORS_FOLDER" --gpu "$GPU_ID" \
        --freq "$ML_CHEST_GPU_FREQ" --target "$ML_CHEST_GPU_SMS" "${ML_CHEST_MODE_ARGS[@]}"
    checkMlChestFallback

    runTest "ML ChEst-6 TVnr 7999 mixed ML/MMSE cuPHY MPS (mode $process_mode)" \
        runMlChestPerf "$ML_CHEST_YAML_FOLDER/ml_chest_7999.yaml" \
        --vectors "$VECTORS_FOLDER" --gpu "$GPU_ID" \
        --freq "$ML_CHEST_GPU_FREQ" --target "$ML_CHEST_GPU_SMS" "${ML_CHEST_MODE_ARGS[@]}"
    checkMlChestFallback "$ML_CHEST_MMSE_FALLBACK_PATTERN"
    if ! grep -Eq "$ML_CHEST_MMSE_FALLBACK_PATTERN" run.log; then
        echo "ChEst-6 did not report the expected MMSE fallback for UE group 0 with three DMRS occasions" >&2
        exit 1
    fi
done
