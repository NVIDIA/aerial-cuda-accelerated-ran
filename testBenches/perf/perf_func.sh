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

# usage: ./perf_func.sh <test_vectors_folder> <cuphy_build_folder> <gpu_ID=0> <run compute-sanitizer=0> <Python_version=python3>

set -e # Exit immediately on non-zero return status.

SCRIPT_PATH=$(realpath "$0")
SRC_TEST_FOLDER=$(dirname "$SCRIPT_PATH") # Used to determine location of perf_yaml directory and update_yaml.py
echo "SRC test/ folder is: $SRC_TEST_FOLDER"

VECTORS_FOLDER=$1
BUILD_FOLDER=$2

GPU_ID=${3:-0} #Default is 0
echo "GPU_ID=${GPU_ID}"

RUN_COMPUTE_SANITIZER=${4:-0} # flag to enable or disable compute-sanitizer. Disabled by default until we fix existing mem. leaks. FIXME
echo "RUN_COMPUTE_SANITIZER=${RUN_COMPUTE_SANITIZER}"

if [[ "$RUN_COMPUTE_SANITIZER" == 1 ]]; then
   COMPUTE_SANITIZER_EXEC="compute-sanitizer" #Modify this if you want to try a different compute-sanitizer version
   # Print version used
   echo -n "compute-sanitizer: "
   $COMPUTE_SANITIZER_EXEC -v  | grep "Version"
   compute_sanitizer_cmd_prefix=("$COMPUTE_SANITIZER_EXEC" --error-exitcode 1 --tool memcheck --leak-check full --report-api-errors=explicit)
else
   compute_sanitizer_cmd_prefix=()
fi

# Python3 with pyyaml installed required
PYTHON3=${5:-'python3'}
"$PYTHON3" --version

YAML_FOLDER="$SRC_TEST_FOLDER/perf_yaml"
REF_CHECKS=(-k --k -b --c PUSCH,PDSCH,PDCCH,PUCCH,SSB,DLBFW,ULBFW,CSIRS,PRACH,SRS) # -k enables reference checks for PDSCH, --k for PDCCH and -b prints BLER for PUSCH and all other channels with -c. Set to an empty array to disable them.
#REF_CHECKS=()

# update the directory that have TVs
# TODO: currenlty cuMAC TVs are in aerial_sdk/cuMAC/testVectors; will update once CICD can generate cuMAC TVs, see TODO in update_yaml.py
"$PYTHON3" "$SRC_TEST_FOLDER/update_yaml.py" --yaml "$YAML_FOLDER" --folder "$VECTORS_FOLDER"

# Stop the MPS daemon if it is running; cleanup must not mask a test failure.
function closeMPS {
    echo quit | CUDA_VISIBLE_DEVICES=${GPU_ID} CUDA_MPS_PIPE_DIRECTORY=. CUDA_LOG_DIRECTORY=. nvidia-cuda-mps-control || true
}

# Check the benchmark exit status, sanitizer summary, and reference-check output.
function checkmem {
    # Check exit code of process that was the input to tee
    pid_errval=${PIPESTATUS[0]}
    if [ $pid_errval -ne 0 ]; then
       echo "Process exited with non-zero exit code $pid_errval"
       closeMPS
       return 1
    fi

    # Check for memory errors reported by compute-sanitizer
    if [[ "$RUN_COMPUTE_SANITIZER" == 1 ]]; then
       errval=$(grep 'ERROR SUMMARY' "$1" | sed -e 's/========= ERROR SUMMARY: \(.*\)error\(.*\)/\1/')
       if [ -z "$errval" ]; then
           echo "Exit on error found"
           closeMPS
           return 1
       fi
       if [ "$errval" -ne "0" ]; then
           echo "memcheck error count="$errval
           closeMPS
           return $errval
       else
           echo ""
       fi
    fi

    # Check for functional correctness for PUSCH, if ref. checks is enabled.
    # Currently PDSCH reference checks failure will cause cubb_gpu_test_bench to exit with a non zero code.
    # But for PUSCH the BLER values are printed, so they need to be post-processed
    if [[ " ${REF_CHECKS[*]} " == *" -b "* ]]; then
        # Check for non-zero BLER for all TBs in all cells and for UCI too
        errCBs_string=$(grep -Po 'Error CBs\s*\K\d+' $1)
        #errCBs_string=$(grep -Po '^.*TbIdx.*Error CBs\s*\K\d+' $1) # Use if you don't want to check UCI BLER too.
        readarray -t errCBs_array <<< "$errCBs_string"
        for errCBs in "${errCBs_array[@]}"; do
            if [ "$errCBs" -ne "0" ]; then
                echo "Non-zero BLER detected for at least one TB in a cell or UCI - Error Code Blocks = "$errCBs
                #closeMPS
                #return $errCBs
            fi
        done
        # Check for mismatched CBs based on cbErr for PUSCH
        mismatchedCBs_string=$(grep -Po 'Mismatched CBs\s*\K\d+' $1)
        readarray -t mismatchedCBs_array <<< "$mismatchedCBs_string"
        for mismatchedCBs in "${mismatchedCBs_array[@]}"; do
            if [ "$mismatchedCBs" -ne "0" ]; then
                echo "Mismatch detected for at least one TB in a cell or UCI - Mismatched Code Blocks = "$mismatchedCBs
                closeMPS
                return $mismatchedCBs
            fi
        done
        # Check for MismatchedCRC CBs against cbErr for PUSCH
        mismatchedCrcCBs_string=$(grep -Po 'MismatchedCRC CBs\s*\K\d+' $1)
        readarray -t mismatchedCrcCBs_array <<< "$mismatchedCrcCBs_string"
        for mismatchedCrcCBs in "${mismatchedCrcCBs_array[@]}"; do
            if [ "$mismatchedCrcCBs" -ne "0" ]; then
                echo "MismatchedCRC detected for at least one CB in a cell or UCI - MismatchedCRC Code Blocks = "$mismatchedCrcCBs
                closeMPS
                return $mismatchedCrcCBs
            fi
        done
        # Check for MismatchedCRC TBs against tbErr for PUSCH
        mismatchedCrcTBs_string=$(grep -Po 'MismatchedCRC TBs\s*\K\d+' $1)
        readarray -t mismatchedCrcTBs_array <<< "$mismatchedCrcTBs_string"
        for mismatchedCrcTBs in "${mismatchedCrcTBs_array[@]}"; do
            if [ "$mismatchedCrcTBs" -ne "0" ]; then
                echo "MismatchedCRC detected for at least one TB in a cell or UCI - MismatchedCRC Transport Blocks = "$mismatchedCrcTBs
                closeMPS
                return $mismatchedCrcTBs
            fi
        done
        echo ""
    fi
}

# Run a benchmark command without reparsing its arguments and preserve its exit status.
function runTest {
    local test_name=$1
    shift
    echo "Running $test_name"
    printf 'Command:'
    printf ' %q' "$@"
    printf '\n'
    "$@" | tee run.log
    checkmem run.log
}

# Green contexts (-n) do not require MPS. Keep this as a short functional run
# without compute-sanitizer so the MPS-only sanitizer path stays separate.
OLD_RUN_COMPUTE_SANITIZER=$RUN_COMPUTE_SANITIZER
RUN_COMPUTE_SANITIZER=0
runTest "perf59c cuPHY+cuMAC green-context" \
    env CUDA_VISIBLE_DEVICES="$GPU_ID" CUDA_MPS_PIPE_DIRECTORY=. CUDA_LOG_DIRECTORY=. CUDA_DEVICE_MAX_CONNECTIONS=8 \
    "$BUILD_FOLDER/cubb_gpu_test_bench/cubb_gpu_test_bench" \
    -i "$YAML_FOLDER/vectors_perf59c_cumac.yaml" -r 1 -w 30000 -u 5 -d 0 -m 1 \
    -B -K 1 --P --Q --X --G --b --g --M 8,24,16,104,68,16,102 \
    -L -a --T --U --D --B "${REF_CHECKS[@]}" -n
RUN_COMPUTE_SANITIZER=$OLD_RUN_COMPUTE_SANITIZER

# Raise MPS for the remaining MPS functional tests. Clients use its remapped
# device 0, while the daemon selects the requested physical GPU.
CUDA_VISIBLE_DEVICES=$GPU_ID CUDA_MPS_PIPE_DIRECTORY=. CUDA_LOG_DIRECTORY=. nvidia-cuda-mps-control -d

# Exercise the u4 PSCH path with the latest perf103 PDSCH/PUSCH TVs.
runTest "perf103 TVnr u4 MPS" \
    env CUDA_VISIBLE_DEVICES=0 CUDA_MPS_PIPE_DIRECTORY=. CUDA_LOG_DIRECTORY=. CUDA_DEVICE_MAX_CONNECTIONS=16 \
    "${compute_sanitizer_cmd_prefix[@]}" "$BUILD_FOLDER/cubb_gpu_test_bench/cubb_gpu_test_bench" \
    -i "$YAML_FOLDER/vectors_perf103_u4_cuphy.yaml" -r 1 -w 30000 -u 4 -d 0 -m 1 \
    -C 2 -S 1 -I 1 --U --D --B "${REF_CHECKS[@]}"

# These configurations contain PRACH, which has a known library leak under
# compute-sanitizer. Run the complete configurations functionally without
# memcheck; the PRACH-free perf103 u4 run above retains sanitizer coverage.
OLD_RUN_COMPUTE_SANITIZER=$RUN_COMPUTE_SANITIZER
RUN_COMPUTE_SANITIZER=0

# Exercise u3 with 64TR TVs selected from the perf79 DLMIX/ULMIX/BFW ranges.
runTest "perf79 64TR TVnr u3 MPS" \
    env CUDA_VISIBLE_DEVICES=0 CUDA_MPS_PIPE_DIRECTORY=. CUDA_LOG_DIRECTORY=. CUDA_DEVICE_MAX_CONNECTIONS=8 \
    "$BUILD_FOLDER/cubb_gpu_test_bench/cubb_gpu_test_bench" \
    -i "$YAML_FOLDER/vectors_perf79_u3_cuphy.yaml" -r 1 -w 30000 -u 3 -d 0 -m 0 \
    --P --Q --X --M 2,12,20,102,82,16,16 -L -a --Z --G --b --g --U --D --B "${REF_CHECKS[@]}"

# Exercise the u3 four-slot path with the latest perf59c channel mix.
runTest "perf59c TVnr u3 MPS" \
    env CUDA_VISIBLE_DEVICES=0 CUDA_MPS_PIPE_DIRECTORY=. CUDA_LOG_DIRECTORY=. CUDA_DEVICE_MAX_CONNECTIONS=8 \
    "$BUILD_FOLDER/cubb_gpu_test_bench/cubb_gpu_test_bench" \
    -i "$YAML_FOLDER/vectors_perf59c_u3_cuphy.yaml" -r 1 -w 30000 -u 3 -d 0 -m 0 \
    -B --P --Q --X --M 2,36,4,96,82,14 -L -a --G --b --g --U --D --B "${REF_CHECKS[@]}"

runTest "perf59c cuPHY MPS" \
    env CUDA_VISIBLE_DEVICES=0 CUDA_MPS_PIPE_DIRECTORY=. CUDA_LOG_DIRECTORY=. CUDA_DEVICE_MAX_CONNECTIONS=8 \
    "$BUILD_FOLDER/cubb_gpu_test_bench/cubb_gpu_test_bench" \
    -i "$YAML_FOLDER/vectors_perf59c_cuphy.yaml" -r 1 -w 30000 -u 5 -d 0 -m 0 \
    -B --P --Q --X --M 2,36,4,96,82,14 -L -a --G --b --g --U --D --B "${REF_CHECKS[@]}"

runTest "mixed perf59c/perf103 cuPHY MPS" \
    env CUDA_VISIBLE_DEVICES=0 CUDA_MPS_PIPE_DIRECTORY=. CUDA_LOG_DIRECTORY=. CUDA_DEVICE_MAX_CONNECTIONS=8 \
    "$BUILD_FOLDER/cubb_gpu_test_bench/cubb_gpu_test_bench" \
    -i "$YAML_FOLDER/vectors_mixed_59c_103_4c.yaml" -r 1 -w 30000 -u 5 -d 0 -m 0 \
    -B --P --Q --X --M 2,36,4,96,82,14 -L -a --G --b --g --U --D --B "${REF_CHECKS[@]}"

runTest "perf103 cuPHY+cuMAC MPS" \
    env CUDA_VISIBLE_DEVICES=0 CUDA_MPS_PIPE_DIRECTORY=. CUDA_LOG_DIRECTORY=. CUDA_DEVICE_MAX_CONNECTIONS=8 \
    "$BUILD_FOLDER/cubb_gpu_test_bench/cubb_gpu_test_bench" \
    -i "$YAML_FOLDER/vectors_perf103_cumac.yaml" -r 1 -w 30000 -u 5 -d 0 -m 1 \
    -B -K 1 --P --Q --X --G --b --g --M 8,16,16,92,108,16,108 \
    -L -a --T --U --D --B "${REF_CHECKS[@]}"

runTest "perf103 cuPHY+cuMAC MPS with MAC timer" \
    env CUDA_VISIBLE_DEVICES=0 CUDA_MPS_PIPE_DIRECTORY=. CUDA_LOG_DIRECTORY=. CUDA_DEVICE_MAX_CONNECTIONS=8 \
    "$BUILD_FOLDER/cubb_gpu_test_bench/cubb_gpu_test_bench" \
    -i "$YAML_FOLDER/vectors_perf103_cumac.yaml" -r 1 -w 30000 -u 5 -d 0 -m 1 \
    -B -K 1 --P --Q --X --G --b --g --M 8,16,16,92,108,16,108 \
    -L -a --T --U --D --R --B "${REF_CHECKS[@]}"

runTest "perf103 cuPHY MPS" \
    env CUDA_VISIBLE_DEVICES=0 CUDA_MPS_PIPE_DIRECTORY=. CUDA_LOG_DIRECTORY=. CUDA_DEVICE_MAX_CONNECTIONS=8 \
    "$BUILD_FOLDER/cubb_gpu_test_bench/cubb_gpu_test_bench" \
    -i "$YAML_FOLDER/vectors_perf103_cuphy.yaml" -r 1 -w 30000 -u 5 -d 0 -m 0 \
    -B --P --Q --X --M 2,36,4,96,82,14 -L -a --G --b --g --U --D --B "${REF_CHECKS[@]}"

runTest "perf79 64TR TVnr cuPHY MPS" \
    env CUDA_VISIBLE_DEVICES=0 CUDA_MPS_PIPE_DIRECTORY=. CUDA_LOG_DIRECTORY=. CUDA_DEVICE_MAX_CONNECTIONS=8 \
    "$BUILD_FOLDER/cubb_gpu_test_bench/cubb_gpu_test_bench" \
    -i "$YAML_FOLDER/vectors_perf79_64tr_cuphy.yaml" -r 1 -w 30000 -u 5 -d 0 -m 1 \
    -B -K 1 --P --Q --X --G --b --g --M 2,12,20,102,82,16 \
    -L -a --Z --U --D "${REF_CHECKS[@]}"

RUN_COMPUTE_SANITIZER=$OLD_RUN_COMPUTE_SANITIZER
closeMPS
