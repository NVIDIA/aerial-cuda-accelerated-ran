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

sanitizer_tool_options=("N/A" "memcheck" "racecheck" "synccheck" "initcheck")

# Update the function usage for UNIT_TEST_BLOCK_TO_RUN_FIRST when adding a block to unit_test_blocks
unit_test_blocks=("runPUSCH" "runPDSCH" "runPDCCH" "runPUCCH" "runSSB" "runCSIRS" "runPRACH" "runCHEST" "runCHEQ" "runBWC" "runSRS" "runSRSTX" "runSimplex" "runDeRateMatch" "runComponentTests" "runCSIRSRX" "runMlBfwPDSCH" "runMlChestPUSCH")

LOCKFILE="/var/lock/cuphy_unit_test.lock"

LOGFILE="run.log"
if [ -z "$ENABLE_STREAMS" ]; then
    ENABLE_STREAMS=1
fi

EXITCODE=0

function usage {
    cat <<'EOF'
Usage:
  ./cuphy_unit_test.sh <Base_TV_path> <GPU> <PUSCH_CB_ERROR_CHECK> <RUN_COMPONENT_TESTS> <RUN_COMPUTE_SANITIZER> <PYTHON_BIN> <UNIT_TEST_BLOCK_TO_RUN_FIRST> [-b <BUILD_DIR>] [--dlbf-ml-config <YAML>] [--component-filter <NAME>] [--srs_bfw]

Or with optional flags (recommended):
  ./cuphy_unit_test.sh \
    [-t <Base_TV_path>] \
    [-g <GPU>] \
    [-c <PUSCH_CB_ERROR_CHECK>] \
    [-m <RUN_COMPONENT_TESTS>] \
    [-s <RUN_COMPUTE_SANITIZER>] \
    [-p <PYTHON_BIN>] \
    [-f <UNIT_TEST_BLOCK_TO_RUN_FIRST>] \
    [-b <BUILD_DIR>] \
    [-o <ONLY_BLOCK>] \
    [--pusch-chest-config <YAML>] \
    [--dlbf-ml-config <YAML>] \
    [--component-filter <NAME>] \
    [--srs_bfw]

Parameters                    Default Value   Description
  Base_TV_path                    ./          Path to test vectors
    -t, --tv-path                             Alternative flag for Base_TV_path

  GPU                             0           CUDA device to execute on (sets CUDA_VISIBLE_DEVICES)
    -g, --gpu                                 Alternative flag for GPU

  PUSCH_CB_ERROR_CHECK            1           Enable (1) / disable (0) PUSCH CB error checks
    -c, --cb-error-check                      Alternative flag for PUSCH_CB_ERROR_CHECK

  RUN_COMPONENT_TESTS             0           Enable (1) / disable (0) component-level tests
    -m, --component-tests                     Alternative flag for RUN_COMPONENT_TESTS

  RUN_COMPUTE_SANITIZER           1           Bitmask of compute-sanitizer tools (0–15)
                                               memcheck   = 1
                                               racecheck  = 2
                                               synccheck  = 4
                                               initcheck  = 8
                                              Examples: 0=off, 1=memcheck, 3=memcheck+racecheck, 5=memcheck+synccheck, 15=all
    -s, --sanitizer                           Alternative flag for RUN_COMPUTE_SANITIZER

  PYTHON_BIN                    python3       Python to run helper scripts with
    -p, --python                              Alternative flag for PYTHON_BIN
                                              (Note: mypy/interrogate/pytest may be required by some checks)

  UNIT_TEST_BLOCK_TO_RUN_FIRST    0           Block index to run first (reorders; does NOT limit others)
    -f, --first-block                         Alternative flag for UNIT_TEST_BLOCK_TO_RUN_FIRST

  -b, --build-dir <BUILD_DIR>                 Custom build directory (default: $CUPHY_ROOT/../build/cuPHY)
  -o, --only-block                            Run only the specified block (see indices below)
  --pusch-chest-config <YAML>                 Select a PUSCH channel-estimator factory, such as ML-based ChEst
                                              Forwarded to every 7.2a run in the existing PUSCH mode sweep
  --dlbf-ml-config <YAML>                     Override the DL BFW ML configuration
                                              Default: rZF for --srs_bfw; cuPHY/config/ml_bfw_config.yaml for standalone MLBF
  --component-filter <NAME>                   Run only selected component test group(s); repeat or comma-separate values
                                              Valid values: pdsch, ldpc, polar, gtests, hdf5
                                              If specified, component tests are enabled automatically
  --srs_bfw                                   Run only SRS+BFW tests

Environment:
  ENABLE_STREAMS                  1           1 = run stream mode where available; 0 = prefer graph-only where coded
  PUCCH_PIPELINE_MODE_TCS     6501 6514       PUCCH TC IDs with extra mode-specific CI checks
                                6527 6540
                                6254

Test block indices:
EOF

    # Dynamically print the block map from the array to avoid drift.
    local idx=0
    for name in "${unit_test_blocks[@]}"; do
        printf "  %2d  %s\n" "$idx" "$name"
        idx=$((idx + 1))
    done

    cat <<'EOF'

Examples:
  Run only PUSCH (-o 0) on GPU 0, with memcheck:
    ./cuphy_unit_test.sh -o 0 -g 0 -s 1 -t /path/to/TVs -b /abs/path/build/cuPHY

  Run only ML ChEst PUSCH (-o 17), using a build with ACAR_ENABLE_ML_CHEST=ON:
    ./cuphy_unit_test.sh -o 17 -g 0 -t /path/to/TVs -b /abs/path/build/cuPHY
    This block skips compute-sanitizer regardless of -s/--sanitizer.

  Run only MLBF (-o 16), using a build with ACAR_ENABLE_ML_BFW=ON and ACAR_ML_BFW_FULL_RANK=ON:
    ./cuphy_unit_test.sh -o 16 -g 0 -t /path/to/TVs -b /abs/path/build/cuPHY
    This block skips compute-sanitizer regardless of -s/--sanitizer.
    Set ENABLE_ML_BFW_MI=1 and supply matching PyTorch-reference TVs to check MI.

  Run LDPC and Polar component test groups enabled and all other test blocks enabled (default):
    ./cuphy_unit_test.sh --component-filter ldpc --component-filter polar -t /path/to/TVs

  Run only component tests (LDPC and Polar groups):
    ./cuphy_unit_test.sh -o 14 --component-filter ldpc --component-filter polar -t /path/to/TVs

  Run PDSCH first but keep others:
    ./cuphy_unit_test.sh -f 1 -t ./TVs

Notes:
  - Values for -s/--sanitizer outside 0–15 are invalid.
  - Positional arguments are supported for backward compatibility; flags are preferred.
  - MLBF-enabled builds also run selected BFW TVs 9890, 9892, 9894, 9896, 9898, 9900, 9902 and 9904
    in standalone stream/graph modes. This block always skips compute-sanitizer,
    regardless of -s/--sanitizer. TVs 9898, 9902 and 9904 check rZF fallback; TV9900 checks mixed routing.
    With ENABLE_ML_BFW_MI=1, MI comparison uses PYTHON_BIN with NumPy/h5py and fails
    on CUDA mean MI loss above 1%.
    Temporary captures and MI reports are removed on success or failure; verdicts remain in the test log.
    With MI enabled, the BWC (-o 9) and --srs_bfw paths leave these TVs to runMlBfwPDSCH.
  - Builds with ACAR_ENABLE_ML_CHEST=ON also run selected TVs 7994–7999 through
    ML ChEst in full-slot stream/graph modes, without compute-sanitizer. Each TV's
    LS reference is then injected into cuPHY's ML ChEst, and every UE group's
    ChEst SNR must reach the threshold of the TV's ml_chest_backend: 100 dB for
    mxkn and 40 dB for qat_spec; mmse TVs and TVs without the field are skipped.
    The PUSCH (-o 0) and CHEST (-o 7) blocks skip TVs 7994–7999.
EOF
    exit "${1:-0}"
}

function add_component_test_filter {
    local candidate="$1"
    local existing=""
    for existing in "${COMPONENT_TEST_FILTERS[@]}"; do
        if [ "$existing" = "$candidate" ]; then
            return
        fi
    done
    COMPONENT_TEST_FILTERS+=("$candidate")
}

function should_run_component_test_group {
    local group="$1"
    local selected=""
    if [ ${#COMPONENT_TEST_FILTERS[@]} -eq 0 ]; then
        return 0
    fi
    for selected in "${COMPONENT_TEST_FILTERS[@]}"; do
        if [ "$selected" = "$group" ]; then
            return 0
        fi
    done
    return 1
}

function ensure_component_test_block_is_selected {
    local block_name=""
    for block_name in "${unit_test_blocks[@]}"; do
        if [ "$block_name" = "runComponentTests" ]; then
            return
        fi
    done
    unit_test_blocks+=("runComponentTests")
}

# MI runs may use model-generated TVs with learned coefficient references.
ML_BFW_TV_EXCLUDE=()
if [[ "${ENABLE_ML_BFW_MI:-0}" == 1 ]]; then
    ML_BFW_TV_EXCLUDE=(
        ! -name 'TVnr_989[02468]_BFW_gNB_CUPHY*.h5'
        ! -name 'TVnr_990[024]_BFW_gNB_CUPHY*.h5'
    )
fi

# Fill an array with TV paths from find. Uses NUL delimiters so spaces in
# paths are preserved; the following for-loop stays in the current shell
# (same set -e / exit / continue behavior as the original for tv in $(find)).
#   collect_tvs tvs -name 'pattern'
#   for tv in "${tvs[@]}"; do ...; done
function collect_tvs {
    local -n __tvs=$1
    shift
    local __tv
    __tvs=()
    while IFS= read -r -d '' __tv; do
        case "$(basename "$__tv")" in
            disabled_*) continue ;;
        esac
        __tvs+=("$__tv")
    done < <(find "$BASE_TV_PATH" "$@" -print0)
}

# find filter for the ML ChEst TVs, whose ChEst and measurement references come
# from the ML model; runMlChestPUSCH runs them with the ML ChEst factory YAML.
ML_CHEST_TV_EXCLUDE=(! -name 'TVnr_799[4-9]_*')

# Build a command string for runtest. Paths are escaped with printf %q so
# eval "$full_cmd" keeps spaces in TV filenames intact.
#   test_cmd=$(shell_cmd "$bin_file" -i "$tv" -m 1)
function shell_cmd {
    printf '%q' "$1"
    shift
    if (($#)); then
        printf ' %q' "$@"
    fi
}

# Return 1 only when a readable TV lacks the inputs required by the ULPIA split.
function pusch_tv_has_ulpia_inputs {
    local tv="$1"
    if ! command -v h5dump >/dev/null 2>&1; then
        echo "ERROR: h5dump is required to check ULPIA TV inputs" >&2
        return 2
    fi
    if ! h5dump --header "$tv" >/dev/null 2>&1; then
        echo "ERROR: cannot inspect HDF5 TV: $tv" >&2
        return 2
    fi
    if ! h5dump --header --dataset /X_ULPIA_input_fp16 --dataset /Ree_inv_ULPIA_input "$tv" >/dev/null 2>&1; then
        echo "SKIP ULPIA: $tv requires X_ULPIA_input_fp16 and Ree_inv_ULPIA_input"
        return 1
    fi
    return 0
}

# Sleep loop while lockfile is present
function checkwaitfile {
    while [ -f "$LOCKFILE" ]; do
        sleep 1
    done
}

function checkBinFile {
    local bin="$1"
    # Pick label either from user arg or caller function name
    local label="${2:-${FUNCNAME[1]:-unknown}}"
    if [[ ! -x "$bin" ]]; then
        echo "SKIP $label: binary not found: $bin"
    fi
}

function checkmem {
    # Check exit code of process that was the input to tee
    pid_errval=${PIPESTATUS[0]}
    if [ $pid_errval -ne 0 ]; then
        echo "Process exited with non-zero exit code $pid_errval"
        return 1
    fi

    # globals on purpose; later code reads them
    errval=0
    warnval=0

    # When sanitizer is run with  --error-exitcode 1  so it returns 1 on an error, this part of the code may not be reached.
    # FIXME some of the regex and other code is unreachable and needs to be checked
    if [ $sanitizer_idx -ne 0 ]; then
        if [ $sanitizer_idx -eq 2 ]; then # racecheck has differnet log format
            #========= RACECHECK SUMMARY: 2 hazards displayed (0 errors, 2 warnings)
            errval=$(grep 'RACECHECK SUMMARY' "$1" | sed -e 's/.*(\([0-9]*\) errors.*/\1/')
            warnval=$(grep 'RACECHECK SUMMARY' "$1" | grep -oP '\d+(?= warnings)')
        else
            errval=$(grep 'ERROR SUMMARY' "$1" | sed -e 's/========= ERROR SUMMARY: \(.*\)error\(.*\)/\1/')
        fi
        if [ -z "$errval" ]; then
            echo "Exit on error found"
            return 1
        fi
        if [ $errval -ne 0 ]; then
            echo "${sanitizer_tool_options[$sanitizer_idx]} error count="$errval
            return $errval
        else
            echo ""
        fi
    fi
}

function checkPuschResults {
    # Check exit code of process that was the input to tee
    pid_errval=${PIPESTATUS[0]}
    if [ $pid_errval -ne 0 ]; then
        echo "Process exited with non-zero exit code $pid_errval"
        return 1
    fi

    # Check for CHEST failure by searching for "ChEst" and "FAILED" in the same line
    if [[ $(grep -Eo 'ChEst.*FAILED' "$1") ]]; then
        chestFailure_string=$(grep -Eo 'ChEst.*FAILED' "$1")
        readarray -t chestFailure_array <<<"$chestFailure_string"
        echo "PUSCH CHEST failure detected, count ${#chestFailure_array[@]}"
        return ${#chestFailure_array[@]}
    elif [[ $(grep -Eo 'ChEst.*PASSED' "$1") ]]; then
        return 0
    fi

    # Check for CHEQCOEFF failure by searching for "ChEqCoef" and "FAILED" in the same line
    if [[ $(grep -Eo 'ChEqCoef.*FAILED' "$1") ]]; then
        chEqCoefFailure_string=$(grep -Eo 'ChEqCoef.*FAILED' "$1")
        readarray -t chEqCoefFailure_array <<<"$chEqCoefFailure_string"
        echo "PUSCH ChEqCoef failure detected, count ${#chEqCoefFailure_array[@]}"
        return ${#chEqCoefFailure_array[@]}
    elif [[ $(grep -Eo 'ChEqCoef.*PASSED' "$1") ]]; then
        return 0
    fi

    # Check for SOFTDEMAPPER failure by searching for "SoftDemapper" and "FAILED" in the same line
    if [[ $(grep -Eo 'SoftDemapper.*FAILED' "$1") ]]; then
        softDemapperFailure_string=$(grep -Eo 'SoftDemapper.*FAILED' "$1")
        readarray -t softDemapperFailure_array <<<"$softDemapperFailure_string"
        echo "PUSCH SoftDemapper failure detected, count ${#softDemapperFailure_array[@]}"
        return ${#softDemapperFailure_array[@]}
    elif [[ $(grep -Eo 'SoftDemapper.*PASSED' "$1") ]]; then
        return 0
    fi

    # Check for non-zero BLER for all TBs in all cells and for UCI too
    errCBs_string=$(grep -Po 'Error CBs\s*\K\d+' "$1")
    #errCBs_string=$(grep -Po '^.*TbIdx.*Error CBs\s*\K\d+' "$1") # Use if you don't want to check UCI BLER too.
    readarray -t errCBs_array <<<"$errCBs_string"
    for errCBs in "${errCBs_array[@]}"; do
        if [ "$errCBs" -ne "0" ]; then
            echo "Non-zero BLER detected for at least one TB in a cell or UCI - Error Code Blocks = "$errCBs
            #return $errCBs
        fi
    done
    # Check for mismatched CBs based on cbErr
    mismatchedCBs_string=$(grep -Po 'Mismatched CBs\s*\K\d+' "$1")
    readarray -t mismatchedCBs_array <<<"$mismatchedCBs_string"
    for mismatchedCBs in "${mismatchedCBs_array[@]}"; do
        if [ "$mismatchedCBs" -ne "0" ]; then
            echo "Mismatch detected for at least one TB in a cell or UCI - Mismatched Code Blocks = "$mismatchedCBs
            return $mismatchedCBs
        fi
    done
    # Check for MismatchedCRC CBs against cbErr
    mismatchedCrcCBs_string=$(grep -Po 'MismatchedCRC CBs\s*\K\d+' "$1")
    readarray -t mismatchedCrcCBs_array <<<"$mismatchedCrcCBs_string"
    for mismatchedCrcCBs in "${mismatchedCrcCBs_array[@]}"; do
        if [ "$mismatchedCrcCBs" -ne "0" ]; then
            echo "MismatchedCRC detected for at least one CB in a cell or UCI - MismatchedCRC Code Blocks = "$mismatchedCrcCBs
            return $mismatchedCrcCBs
        fi
    done
    # Check for MismatchedCRC TBs against tbErr
    mismatchedCrcTBs_string=$(grep -Po 'MismatchedCRC TBs\s*\K\d+' "$1")
    readarray -t mismatchedCrcTBs_array <<<"$mismatchedCrcTBs_string"
    for mismatchedCrcTBs in "${mismatchedCrcTBs_array[@]}"; do
        if [ "$mismatchedCrcTBs" -ne "0" ]; then
            echo "MismatchedCRC detected for at least one TB in a cell or UCI - MismatchedCRC Transport Blocks = "$mismatchedCrcTBs
            return $mismatchedCrcTBs
        fi
    done

    # Check for metric mismatches by searching for "ERROR:" and "mismatch" in the same line
    if [[ $(grep -Eo 'ERROR:.*mismatch' "$1") ]]; then
        metricMismatch_string=$(grep -Eo 'ERROR:.*mismatch' "$1")
        readarray -t metricMismatch_array <<<"$metricMismatch_string"
        echo "PUSCH metric mismatches detected, count ${#metricMismatch_array[@]}"
        return ${#metricMismatch_array[@]}
    fi

    # Check for metric mismatches by searching for "ERR" and "mismatch" in the same line
    if [[ $(grep -Eo 'ERR.*mismatch' "$1") ]]; then
        metricMismatch_string=$(grep -Eo 'ERR.*mismatch' "$1")
        readarray -t metricMismatch_array <<<"$metricMismatch_string"
        echo "PUSCH metric mismatches detected, count ${#metricMismatch_array[@]}"
        return ${#metricMismatch_array[@]}
    fi
}

function checkPuschOffloadingResults {
    # Check exit code of process that was the input to tee
    pid_errval=${PIPESTATUS[0]}
    if [ $pid_errval -ne 0 ]; then
        echo "Process exited with non-zero exit code $pid_errval"
        return 1
    fi

    # Check for metric mismatches by searching for "ERROR:" and "mismatch" in the same line
    if [[ $(grep -Eo 'ERROR:.*mismatch' "$1") ]]; then
        metricMismatch_string=$(grep -Eo 'ERROR:.*mismatch' "$1")
        readarray -t metricMismatch_array <<<"$metricMismatch_string"
        echo "PUSCH metric mismatches detected, count ${#metricMismatch_array[@]}"
        return ${#metricMismatch_array[@]}
    fi

    # Check for metric mismatches by searching for "ERR" and "mismatch" in the same line
    if [[ $(grep -Eo 'ERR.*mismatch' "$1") ]]; then
        metricMismatch_string=$(grep -Eo 'ERR.*mismatch' "$1")
        readarray -t metricMismatch_array <<<"$metricMismatch_string"
        echo "PUSCH metric mismatches detected, count ${#metricMismatch_array[@]}"
        return ${#metricMismatch_array[@]}
    fi
}

function checkPucchMismatch {
    # Check for mismatches
    mismatches_string=$(grep -Po 'found\s*\K\d+' "$1")
    readarray -t mismatches_array <<<"$mismatches_string"
    for mismatches in "${mismatches_array[@]}"; do
        if [ "$mismatches" -ne 0 ]; then
            echo "Mismatch detected for PUCCH = "$mismatches
            return $mismatches
        fi
    done
    echo ""
}

function checkSimplexMismatch {
    # Check for mismatches
    mismatches_string=$(grep -Po 'found\s*\K\d+' "$1")
    readarray -t mismatches_array <<<"$mismatches_string"
    for mismatches in "${mismatches_array[@]}"; do
        if [ "$mismatches" -ne 0 ]; then
            echo "Mismatch detected for Simplex code = "$mismatches
            return $mismatches
        fi
    done
    echo ""
}

function checkDeRateMatchMismatch {
    # Check for mismatches
    mismatches_string=$(grep -Po 'detected\s*\K\d+\s+mismatches\s*out\s*of\s*\d+\s+rateMatchedLLRs' "$1")

    readarray -t mismatches_array <<<"$mismatches_string"

    for mismatches in "${mismatches_array[@]}"; do # There can be multiple such lines, one per user
        readarray -d ' ' -t user_mismatches <<<"$mismatches"
        if [ "${user_mismatches[0]}" -ne 0 ]; then
            echo "Mismatch detected for PUSCH deRateMatch = "${user_mismatches[0]}
            return ${user_mismatches[0]}
        fi
    done
    echo ""
}

function checktest {
    # Check exit code of process that was the input to tee
    pid_errval=${PIPESTATUS[0]}
    if [ $pid_errval -ne 0 ]; then
        echo "Process exited with non-zero exit code $pid_errval"
        return 1
    fi
}

# argument 1: test command to run
# argument 2: mask of allowed sanitizers
# argument 3: prefix for test command (e.g. setting environment variables before test)
function runtest {
    test_cmd=$1
    if [ -n "${PUSCH_CHEST_CONFIG:-}" ] \
        && [[ "$test_cmd" == *"/pusch_rx_multi_pipe/cuphy_ex_pusch_rx_multi_pipe"* ]] \
        && [[ "$test_cmd" != *" -R 1"* ]] \
        && [[ "$test_cmd" != *" -t "* ]]; then
        printf -v pusch_chest_config_arg '%q' "$PUSCH_CHEST_CONFIG"
        test_cmd="$test_cmd -t $pusch_chest_config_arg"
    fi
    test_prefix=''
    sanitizer_idx=0
    sanitizer_arg=$(($2 & $RUN_COMPUTE_SANITIZER))
    if [ $# -ge 3 ]; then
        test_prefix=$3
    fi
    while [ $sanitizer_arg -gt 0 ]; do
        sanitizer_idx=$((sanitizer_idx + 1))
        if (($sanitizer_arg & 1)); then
            case $sanitizer_idx in
            1)
                compute_sanitizer_cmd_prefix="compute-sanitizer --error-exitcode $EXITCODE --tool memcheck --leak-check full"
                ;;
            2)
                compute_sanitizer_cmd_prefix="compute-sanitizer --error-exitcode $EXITCODE --tool racecheck --racecheck-report all"
                ;;
            3)
                compute_sanitizer_cmd_prefix="compute-sanitizer --error-exitcode $EXITCODE --tool synccheck"
                ;;
            4)
                compute_sanitizer_cmd_prefix="compute-sanitizer --error-exitcode $EXITCODE --tool initcheck"
                ;;
            esac
            checkwaitfile
            full_cmd="$test_prefix $compute_sanitizer_cmd_prefix $test_cmd"
            echo "$full_cmd"
            eval "$full_cmd" | tee "$LOGFILE"
            checkmem $LOGFILE
            if [ -n "$tv" ]; then
                $PYTHON3 $TESTDIR/test_summary.py -t ${sanitizer_tool_options[$sanitizer_idx]} -v "$tv" -r $errval
                if [ -n "$warnval" ]; then
                    $PYTHON3 $TESTDIR/test_summary.py -t "${sanitizer_tool_options[$sanitizer_idx]} warnings" -v "$tv" -r $warnval
                fi
            fi
        fi
        sanitizer_arg=$(($sanitizer_arg >> 1))
    done
    # No compute-sanitizer selected
    if [ $sanitizer_idx -eq 0 ]; then
        checkwaitfile
        full_cmd="$test_prefix $test_cmd"
        echo "$full_cmd"
        eval "$full_cmd" | tee "$LOGFILE"
        checktest "$LOGFILE"
    fi
}

#function runPyAerial {
#  echo Skipping PyAerial tests ...
#
#  echo Running PyAerial static tests ...
#  $cuBB_SDK/pyaerial/scripts/run_static_tests.sh
#
#  echo Running PyAerial unit tests ...
#  $cuBB_SDK/pyaerial/scripts/run_unit_tests.sh
#}

function runSSB {
    bin_file=$CUPHY_EXAMPLES/ss/testSS
    checkBinFile "$bin_file"
    if [ -f "${bin_file}" ]; then
        collect_tvs tvs -name "*SSB_gNB_CUPHY*.h5"
        for tv in "${tvs[@]}"; do
            # Streams mode
            if [ $ENABLE_STREAMS -eq 1 ]; then
                test_cmd=$(shell_cmd "$bin_file" -i "$tv")
                runtest "$test_cmd" $RUN_COMPUTE_SANITIZER
            fi
            # Graphs mode
            test_cmd=$(shell_cmd "$bin_file" -i "$tv" -m 1)
            runtest "$test_cmd" $RUN_COMPUTE_SANITIZER
        done
    fi
}

function runPDCCH {
    bin_file=$CUPHY_EXAMPLES/pdcch/embed_pdcch_tf_signal
    checkBinFile "$bin_file"
    if [ -f "${bin_file}" ]; then
        collect_tvs tvs -name "*PDCCH_gNB_CUPHY*.h5"
        for tv in "${tvs[@]}"; do
            # Streams mode
            if [ $ENABLE_STREAMS -eq 1 ]; then
                test_cmd=$(shell_cmd "$bin_file" -i "$tv")
                runtest "$test_cmd" $RUN_COMPUTE_SANITIZER
            fi
            # Graphs mode
            test_cmd=$(shell_cmd "$bin_file" -i "$tv" -m 1)
            runtest "$test_cmd" $RUN_COMPUTE_SANITIZER
        done
    fi
}

function runPDSCH {
    #TODO Not all PDSCH + PDSCH component examples might be needed. Can comment some out.
    # Switched from using cuphy_ex_pdsch_tx to cuphy_ex_pdsch_tx_multi_cell, which exercises datasets, still using a TV (single-cell scenario)
    #TODO: determine appropriate default values for any additional cuphy_ex_pdsch_tx_multi_cell cli args.
    #TODO Potentially include PDSCH multi-cell with a yaml file, to exercise a multi-cell scenario

    PDSCH_CMDS=(
        "$CUPHY_EXAMPLES/pdsch_tx_multi_cell/cuphy_ex_pdsch_tx_multi_cell -i  TV_PLACEHOLDER -m 0 -s 2 -r 1 --P MODE_PLACEHOLDER -g -k -a TB_ALIGNMENT_PLACEHOLDER ANOTHER_PLACEHOLDER" #PDSCH in non-AAS mode, streams, different TB alignment per TV
        #"$CUPHY_EXAMPLES/pdsch_tx_multi_cell/cuphy_ex_pdsch_tx_multi_cell -i  TV_PLACEHOLDER -m 0 -s 2 -r 1 --P 1 -k ANOTHER_PLACEHOLDER" #PDSCH in AAS mode, streams
        "$CUPHY_EXAMPLES/pdsch_tx_multi_cell/cuphy_ex_pdsch_tx_multi_cell -i  TV_PLACEHOLDER -m 1 -s 2 -r 1 -g --P MODE_PLACEHOLDER -k -a TB_ALIGNMENT_PLACEHOLDER ANOTHER_PLACEHOLDER" #PDSCH in non-AAS mode, graphs, different TB alignment per TV
        #"$CUPHY_EXAMPLES/pdsch_tx_multi_cell/cuphy_ex_pdsch_tx_multi_cell -i  TV_PLACEHOLDER -m 1 -s 2 -r 1 --P 1 -k ANOTHER_PLACEHOLDER" #PDSCH in AAS mode, graphs
        #"$CUPHY_EXAMPLES/dl_rate_matching/dl_rate_matching TV_PLACEHOLDER 2"
        #"$CUPHY_EXAMPLES/modulation_mapper/modulation_mapper TV_PLACEHOLDER 2"
        #"$CUPHY_EXAMPLES/pdsch_dmrs/pdsch_dmrs TV_PLACEHOLDER"
    )

    for ((i = 0; i < "${#PDSCH_CMDS[@]}"; i++)); do
        pdsch_cmd=${PDSCH_CMDS[$i]} # Do not modify this as bin_file (see next line) should come first.
        bin_file=$(echo -n $pdsch_cmd | sed -e "s/ .*$//g")
        checkBinFile "$bin_file"
        if [ -f "${bin_file}" ]; then
            collect_tvs tvs -name "*PDSCH_gNB_CUPHY*.h5"
            for tv in "${tvs[@]}"; do
                # Pick different TB alignment per TV to increase test coverage for all TVnr_DLMIX_.*_PDSCH_gNB_CUPHY.*h5 or TVnr_.*_PDSCH_gNB_CUPHY_.*h5 TVs;
                # fall back to 8 byte alignment otherwise
                TB_alignment=8 # default byte alignment, unless overwritten below
                BATCHED_MEMCPY="" # default option (no batched memcpy), unless overwritten below with "-b". Only relevant if TB buffers on host
                TB_BUFFERS_ON_GPU=""  # default option (TB buffers on host), unless overwritten below with "-t"
                PROCESSING_MODE="0" # default processing mode is PDSCH_FULL_PROCESSING, unless overwritten below
                tv_num=$(echo $tv | grep "^.*TVnr[_DLMIX]*_[0-9].*PDSCH_gNB_CUPHY.*h5" | sed -e "s|^.*TVnr[_DLMIX]*_[0]*\([0-9]\+\)_PDSCH_gNB_CUPHY.*h5|\1|g")
                if [ -n "$tv_num" ]; then
                    TB_alignment=$((1 << ($tv_num % 6))) # supported TB alignments in bytes are 1, 2, 4, 8, 16, 32

                    # To extend coverage, use TB_BUFFER_ON_GPU="-t" if TV_num_mod_4 is 0 or 1 and BATCHED_MEMCPY="-b" if TV_num_mod_4 is 3 (temporarily skipping -b)
                    # TODO: uncomment -b option below, once compute-sanitizer's initcheck issue with batched async memcpy gets resolved
                    TV_num_mod_4=$(($tv_num % 4))
                    if [ $TV_num_mod_4 -le  1 ]; then
                        TB_BUFFERS_ON_GPU="-t"
                    #elif [ $TV_num_mod_4 -eq 3 ]; then
                    #    BATCHED_MEMCPY="-b"
                    fi

                    # Pick POST-FEC processing mode for a few TVs, if command had MODE_PLACEHOLDER in it, to extend testing coverage. Default is full slot processing mode.
                    # TVs picked include TVs in test mode, MU-MIMO, TVs w/ CSI-RS, etc.
                    case "$tv_num" in
                    3355|3337|3339|3853) PROCESSING_MODE=2 ;;
                    esac

                    # Pick POST-FEC-RM-SCRAMBLING processing mode for a few TVs, if command had MODE_PLACEHOLDER in it, to extend testing coverage. Default is full slot processing mode.
                    # Currently picked TV is TVnr_DLMIX_7567_PDSCH_*h5
                    case "$tv_num" in
                    7567) PROCESSING_MODE=3 ;;
                    esac

                fi
                printf -v quoted_tv '%q' "$tv"
                current_pdsch_cmd="${pdsch_cmd//TV_PLACEHOLDER/$quoted_tv}"
                current_pdsch_cmd="${current_pdsch_cmd//TB_ALIGNMENT_PLACEHOLDER/$TB_alignment}"
                current_pdsch_cmd="${current_pdsch_cmd//ANOTHER_PLACEHOLDER/$BATCHED_MEMCPY $TB_BUFFERS_ON_GPU}"
                current_pdsch_cmd="${current_pdsch_cmd//MODE_PLACEHOLDER/$PROCESSING_MODE}"
                echo "$current_pdsch_cmd"
                runtest "$current_pdsch_cmd" $RUN_COMPUTE_SANITIZER
            done
        fi
    done
    
    # PDSCH TC3361: always run with all compute-sanitizer tools (memcheck, racecheck, synccheck, initcheck)
    # independent of the global RUN_COMPUTE_SANITIZER selection.
    bin_file=$CUPHY_EXAMPLES/pdsch_tx_multi_cell/cuphy_ex_pdsch_tx_multi_cell
    if [ -f "${bin_file}" ]; then
        SAVED_RUN_COMPUTE_SANITIZER=$RUN_COMPUTE_SANITIZER
        RUN_COMPUTE_SANITIZER=15  # force all: memcheck(1)+racecheck(2)+synccheck(4)+initcheck(8)
        collect_tvs tvs -name "*3361*PDSCH_gNB_CUPHY*.h5"
        for tv in "${tvs[@]}"; do
            # Streams mode
            if [ $ENABLE_STREAMS -eq 1 ]; then
                test_cmd=$(shell_cmd "$bin_file" -i "$tv" -m 0 -s 2 -r 1 --P 0 -g -k -a 8)
                runtest "$test_cmd" 15
            fi
            # Graphs mode
            test_cmd=$(shell_cmd "$bin_file" -i "$tv" -m 1 -s 2 -r 1 --P 0 -g -k -a 8)
            runtest "$test_cmd" 15
        done
        RUN_COMPUTE_SANITIZER=$SAVED_RUN_COMPUTE_SANITIZER
    fi
}

function runCSIRS {
    bin_file=$CUPHY_EXAMPLES/csi_rs/nzp_csi_rs_test
    checkBinFile "$bin_file"
    if [ -f "${bin_file}" ]; then
        collect_tvs tvs -name "*CSIRS_gNB_CUPHY*.h5"
        for tv in "${tvs[@]}"; do
            # Streams mode
            if [ $ENABLE_STREAMS -eq 1 ]; then
                test_cmd=$(shell_cmd "$bin_file" -i "$tv")
                runtest "$test_cmd" $RUN_COMPUTE_SANITIZER
            fi
            # Graphs mode
            test_cmd=$(shell_cmd "$bin_file" -i "$tv" -m 1)
            runtest "$test_cmd" $RUN_COMPUTE_SANITIZER
        done
    fi
}

function runCSIRSRX {
    bin_file=$CUPHY_EXAMPLES/csirs_rx_multi_cell/cuphy_ex_nzp_csirs_rx_multi_cell
    checkBinFile "$bin_file"
    if [ -f "${bin_file}" ]; then
        collect_tvs tvs -name "*CSIRS_UE_CUPHY*.h5"
        for tv in "${tvs[@]}"; do
            if [[ "$tv" == *"TVnr_4062_CSIRS_UE_CUPHY_s0p1.h5" ]]; then
                continue
            fi

            # Streams mode
            if [ $ENABLE_STREAMS -eq 1 ]; then
                test_cmd=$(shell_cmd "$bin_file" -i "$tv")
                runtest "$test_cmd" $RUN_COMPUTE_SANITIZER
            fi
            # Graphs mode
            test_cmd=$(shell_cmd "$bin_file" -i "$tv" -m 1)
            runtest "$test_cmd" $RUN_COMPUTE_SANITIZER
        done
    fi
}

function runPRACH {
    bin_file=$CUPHY_EXAMPLES/prach_receiver_multi_cell/prach_receiver_multi_cell
    checkBinFile "$bin_file"
    if [ -f "${bin_file}" ]; then
        collect_tvs tvs -name "*PRACH_gNB_CUPHY*.h5"
        for tv in "${tvs[@]}"; do
            # Streams mode
            if [ $ENABLE_STREAMS -eq 1 ]; then
                test_cmd=$(shell_cmd "$bin_file" -i "$tv" -r 1 -k)
                echo "$test_cmd"
                runtest "$test_cmd" $RUN_COMPUTE_SANITIZER 'CUDA_MEMCHECK_PATCH_MODULE=1'
            fi
            # Graphs mode
            test_cmd=$(shell_cmd "$bin_file" -i "$tv" -r 1 -k -m 1)
            echo "$test_cmd"
            runtest "$test_cmd" $RUN_COMPUTE_SANITIZER 'CUDA_MEMCHECK_PATCH_MODULE=1'
        done
    fi
}

if [ -z "$PUCCH_PIPELINE_MODE_TCS" ]; then
    PUCCH_PIPELINE_MODE_TCS="6501 6514 6527 6540 6254 6744"
fi

function pucchTvCaseId {
    basename "$1" | sed -n "s/^TVnr_\([0-9]\+\)_PUCCH_.*$/\1/p"
}

function shouldRunPucchPipelineModeTv {
    local tv_case_id="$(pucchTvCaseId "$1")"
    local selected_tc=""
    for selected_tc in $PUCCH_PIPELINE_MODE_TCS; do
        if [ "$tv_case_id" = "$selected_tc" ]; then
            return 0
        fi
    done
    return 1
}

function runPUCCH {
    bin_file=$CUPHY_EXAMPLES/pucch_rx_pipeline/cuphy_ex_pucch_rx_pipeline
    checkBinFile "$bin_file"
    if [ -f "${bin_file}" ]; then
        collect_tvs tvs -name "TVnr_*PUCCH_F?_gNB_CUPHY_s*.h5"
        for tv in "${tvs[@]}"; do
            # Streams mode
            if [ $ENABLE_STREAMS -eq 1 ]; then
                test_cmd=$(shell_cmd "$bin_file" -i "$tv")
                runtest "$test_cmd" 15
                checkPucchMismatch $LOGFILE
            fi
            # Graphs mode
            test_cmd=$(shell_cmd "$bin_file" -i "$tv" -m 1)
            runtest "$test_cmd" 15
            checkPucchMismatch $LOGFILE

            # Skip-polar mode: only exercised when the TV carries the post-polar reference
            # datasets (cbEst0 / crcErrorFlags / sizes) needed for post-polar descriptor injection.
            # F2/F3 TVs regenerated after the polar-skip MR carry these; F0/F1 and older TVs
            # don't, so they're skipped silently here.
            if h5ls "${tv}" 2>/dev/null | grep -q '^cbEst0 '; then
                if [ $ENABLE_STREAMS -eq 1 ]; then
                    test_cmd=$(shell_cmd "$bin_file" -i "$tv" -s)
                    runtest "$test_cmd" 15
                    checkPucchMismatch $LOGFILE
                fi
                test_cmd=$(shell_cmd "$bin_file" -i "$tv" -m 1 -s)
                runtest "$test_cmd" 15
                checkPucchMismatch $LOGFILE
            fi

            # Skip-backend mode: targeted CI coverage for selected PUCCH TVs.
            # Only F2/F3 TVs regenerated with frontend references carry frontEndSizes;
            # F0/F1 selected cases keep full stream/graph coverage above.
            if shouldRunPucchPipelineModeTv "${tv}" && h5ls "${tv}" 2>/dev/null | grep -q "^frontEndSizes "; then
                if [ $ENABLE_STREAMS -eq 1 ]; then
                    test_cmd=$(shell_cmd "$bin_file" -i "$tv" --processing-mode 2)
                    runtest "$test_cmd" 15
                fi
                test_cmd=$(shell_cmd "$bin_file" -i "$tv" -m 1 --processing-mode 2)
                runtest "$test_cmd" 15
            fi
        done
    fi
}

function runCHEST {
    bin_file=$CUPHY_EXAMPLES/ch_est/cuphy_ex_ch_est
    checkBinFile "$bin_file"
    if [ -f "${bin_file}" ]; then
        collect_tvs tvs -name "TVnr_*PUSCH_gNB_CUPHY*s0p*.h5" "${ML_CHEST_TV_EXCLUDE[@]}"
        for tv in "${tvs[@]}"; do

            # ignore forceRxZero PUSCH test cases
            if [[ "$tv" == *"7417"* ]]; then
                continue
            fi

            if [[ "$tv" == *"7531"* ]]; then
                continue
            fi

            # ignore low SNR test case
            if [[ "$tv" == *"7489"* ]]; then
                continue
            fi

            test_cmd=$(shell_cmd "$bin_file" -i "$tv")
            runtest "$test_cmd" 7

            if [ ${PUSCH_CB_ERROR_CHECK} -ne 0 ]; then
                echo "do checkPuschResults $LOGFILE"
                checkPuschResults $LOGFILE 0
            fi
        done
    fi
}

function runCHEQ {
    bin_file=$CUPHY_EXAMPLES/channel_eq/cuphy_ex_channel_eq
    checkBinFile "$bin_file"
    if [ -f "${bin_file}" ]; then
        collect_tvs tvs -name "TVnr_*PUSCH_gNB_CUPHY*s0p*.h5"
        for tv in "${tvs[@]}"; do

            # ignore forceRxZero PUSCH test cases
            if [[ "$tv" == *"7417"* ]]; then
                continue
            fi

            if [[ "$tv" == *"7531"* ]]; then
                continue
            fi

            # ignore low SNR test case
            if [[ "$tv" == *"7489"* ]]; then
                continue
            fi

            ##################################
            # Known ChEq reference gaps below the 65 dB acceptance threshold;
            # PUSCH RX for these cases is exercised separately.
            if [[ "$tv" == *"7410"* ]]; then #ChEq SNR: 57.907 dB
                continue
            fi
            if [[ "$tv" == *"TVnr_7414_PUSCH_gNB_CUPHY"* ]]; then # ChEq SNR: 58.828 dB
                continue
            fi
            if [[ "$tv" == *"TVnr_7418_PUSCH_gNB_CUPHY"* ]]; then # ChEq SNR: 62.479 dB
                continue
            fi
            if [[ "$tv" == *"TVnr_7419_PUSCH_gNB_CUPHY"* ]]; then # MCS 25, ChEq SNR: 55.689 dB
                continue
            fi
            if [[ "$tv" == *"TVnr_7494_PUSCH_gNB_CUPHY"* ]]; then # ChEq SNR: 64.292 dB
                continue
            fi
            if [[ "$tv" == *"7453"* ]]; then #ChEq SNR: 55.498 dB
                continue
            fi
            if [[ "$tv" == *"7472"* ]]; then #ChEq SNR: 63.266 dB
                continue
            fi
            ###################################

            test_cmd=$(shell_cmd "$bin_file" -i "$tv")
            runtest "$test_cmd" 7

            if [ ${PUSCH_CB_ERROR_CHECK} -ne 0 ]; then
                echo "do checkPuschResults $LOGFILE"
                checkPuschResults $LOGFILE 0
            fi
        done
    fi
}

# Standalone ML ChEst coverage in full-slot 7.2a stream/graph modes.
function runMlChestPUSCH() (
    local build_cache="$BUILD_DIR/CMakeCache.txt"
    if [[ ! -f "$build_cache" ]]; then
        build_cache="$BUILD_DIR/../CMakeCache.txt"
    fi
    if ! grep -Eiq '^ACAR_ENABLE_ML_CHEST:BOOL=(ON|TRUE|YES|Y|1)$' "$build_cache" 2>/dev/null; then
        echo "Skipping ML ChEst standalone tests: ACAR_ENABLE_ML_CHEST is not enabled in the build cache."
        return 0
    fi

    local ml_chest_config="$CUPHY_ROOT/config/ml_chest_config.yaml"
    local ml_chest_bin="$CUPHY_EXAMPLES/pusch_rx_multi_pipe/cuphy_ex_pusch_rx_multi_pipe"
    local ls_inject_bin="$CUPHY_EXAMPLES/ch_est/cuphy_ex_ml_chest_ls_inject"
    if [[ ! -x "$ml_chest_bin" ]]; then
        checkBinFile "$ml_chest_bin"
        return 0
    fi
    if [[ ! -x "$ls_inject_bin" ]]; then
        echo "ML ChEst LS-injection testbench not found: $ls_inject_bin" >&2
        return 1
    fi
    local ml_chest_tvs=()
    collect_tvs ml_chest_tvs \( \
        -name 'TVnr_7994_PUSCH_gNB_CUPHY_s0p3.h5' -o \
        -name 'TVnr_7995_PUSCH_gNB_CUPHY_s0p7.h5' -o \
        -name 'TVnr_7996_PUSCH_gNB_CUPHY_s0p1.h5' -o \
        -name 'TVnr_7997_PUSCH_gNB_CUPHY_s0p3.h5' -o \
        -name 'TVnr_7998_PUSCH_gNB_CUPHY_s0p3.h5' -o \
        -name 'TVnr_7999_PUSCH_gNB_CUPHY_s0p7.h5' \)
    if [[ -d "$BASE_TV_PATH" ]]; then
        # Directory runs are the complete regression suite; reject missing TVs.
        local required_tv found_tv candidate
        for required_tv in \
            TVnr_7994_PUSCH_gNB_CUPHY_s0p3.h5 \
            TVnr_7995_PUSCH_gNB_CUPHY_s0p7.h5 \
            TVnr_7996_PUSCH_gNB_CUPHY_s0p1.h5 \
            TVnr_7997_PUSCH_gNB_CUPHY_s0p3.h5 \
            TVnr_7998_PUSCH_gNB_CUPHY_s0p3.h5 \
            TVnr_7999_PUSCH_gNB_CUPHY_s0p7.h5; do
            found_tv=0
            for candidate in "${ml_chest_tvs[@]}"; do
                if [[ "$(basename "$candidate")" == "$required_tv" ]]; then
                    found_tv=1
                    break
                fi
            done
            if [[ "$found_tv" == 0 ]]; then
                echo "ML ChEst standalone tests require TVs 7994-7999; missing $required_tv" >&2
                return 1
            fi
        done
    elif [[ ${#ml_chest_tvs[@]} == 0 ]]; then
        echo "Skipping ML ChEst standalone tests: no ML ChEst TVs selected."
        return 0
    fi
    if [[ ! -f "$ml_chest_config" ]]; then
        echo "ML ChEst factory config not found: $ml_chest_config" >&2
        return 1
    fi

    # INFO routing summaries/counters are written to the nvlog file, not stdout.
    # Use a private logging root so neither SDK configuration nor other tests change.
    local log_dir
    log_dir=$(mktemp -d) || return 1
    trap 'rm -rf -- "$log_dir"' EXIT
    mkdir -p "$log_dir/cuPHY/nvlog/config"
    awk '
        /^ *- 908:/ { pusch=1; found=1; print; print "      shm_level: 5"; next }
        /^ *- [0-9]+:/ { pusch=0 }
        pusch && /^ *shm_level:/ { next }
        { print }
        END { if (!found) exit 1 }
    ' "$CUPHY_ROOT/nvlog/config/nvlog_config.yaml" > "$log_dir/cuPHY/nvlog/config/nvlog_config.yaml" || return 1
    export CUBB_HOME="$log_dir" AERIAL_LOG_PATH="$log_dir"
    local expected_route='ML-based ChEst routing summary: scope=full_slot_admission setup=1 ml_admitted_groups=7 ml_admitted_samples=17 mmse_routed_groups=1 mmse_routed_samples=3 capacity=32 active_plans=0xf( |$)'
    local expected_counter='ML-based ChEst fallback counter: scope=full_slot_admission reason=dmrs_occasions slot_groups=1 total_groups=1 emitted=1 suppressed=0( |$)'

    # The model stage is checked by injecting the TV's LS input; the testbench
    # selects its SNR threshold from the TV's ml_chest_backend, fails a backend
    # TV without reference_ml_chest_H_LS_est<g>, and skips mmse or unstamped TVs.

    local tv process_mode expected_fallback
    for tv in "${ml_chest_tvs[@]}"; do
        expected_fallback='^$'
        if [[ "$(basename "$tv")" == TVnr_7999_PUSCH_gNB_CUPHY_s0p7.h5 ]]; then
            expected_fallback='ML-based ChEst fallback:.*group=0 route=MMSE reason=dmrs_occasions .*layers=1 .*start_prb=18 prbs=8 .*dmrs_occasions=3 .*dmrs_bitmap=0x884 '
        fi
        for process_mode in 0 1; do
            if [[ "$process_mode" == 0 && "$ENABLE_STREAMS" != 1 ]]; then
                continue
            fi
            echo "Running ML ChEst standalone $(basename "$tv") (mode $process_mode)"
            test_cmd=$(shell_cmd "$ml_chest_bin" -i "$tv" -r 1 -m "$process_mode" -t "$ml_chest_config")
            rm -f -- "$log_dir/pusch.log"
            runtest "$test_cmd" 0 || return $? # ML ChEst runs without compute-sanitizer.
            if [[ ! -f "$log_dir/pusch.log" ]]; then
                echo "ML ChEst standalone test did not produce its routing log" >&2
                return 1
            fi
            grep -E 'ML-based ChEst (routing summary|fallback counter):' "$log_dir/pusch.log" >> "$LOGFILE" || true
            if [[ "$PUSCH_CB_ERROR_CHECK" != 0 ]]; then
                # Keep shared test behavior; ML ChEst must reject every failure
                # even when a different frontend component already logged PASSED.
                if grep -E '(ChEst|ChEqCoef|SoftDemapper).*FAILED|ERR.*mismatch|(Error CBs|Mismatched CBs|MismatchedCRC CBs|MismatchedCRC TBs)[[:space:]]+0*[1-9][0-9]*' "$LOGFILE"; then
                    echo "ML ChEst standalone test reported a PUSCH reference-check failure" >&2
                    return 1
                fi
                if ! grep -Eq 'Error CBs[[:space:]]+[0-9]+' "$LOGFILE"; then
                    echo "ML ChEst standalone test did not report PUSCH reference-check results" >&2
                    return 1
                fi
            fi
            if ! grep -Fq 'ML-based ChEst initialized:' "$LOGFILE"; then
                echo "ML ChEst standalone test did not initialize the ML runtime" >&2
                return 1
            fi
            if grep -F 'ML-based ChEst fallback:' "$log_dir/pusch.log" | grep -Ev "$expected_fallback"; then
                echo "ML ChEst standalone test reported an unexpected MMSE fallback" >&2
                return 1
            fi
            if [[ "$expected_fallback" != '^$' ]] && ! grep -Eq "$expected_fallback" "$log_dir/pusch.log"; then
                echo "ChEst-6 did not report the expected MMSE fallback for UE group 0 with three DMRS occasions" >&2
                return 1
            fi
            if [[ "$expected_fallback" != '^$' ]]; then
                if [[ $(grep -Fc 'ML-based ChEst routing summary:' "$LOGFILE") != 1 ||
                      $(grep -Ec "$expected_route" "$LOGFILE") != 1 ||
                      $(grep -Fc 'ML-based ChEst fallback counter:' "$LOGFILE") != 1 ||
                      $(grep -Ec "$expected_counter" "$LOGFILE") != 1 ]]; then
                    echo "ChEst-6 requires seven ML groups and exactly one unsuppressed MMSE group" >&2
                    return 1
                fi
            fi
        done

        echo "Running ML ChEst LS injection $(basename "$tv")"
        test_cmd=$(shell_cmd "$ls_inject_bin" -i "$tv" --trt-yaml "$ml_chest_config")
        runtest "$test_cmd" 0 || return $?
        if ! grep -Eq 'ML ChEst LS-injection test vector .* (PASSED|SKIPPED)' "$LOGFILE"; then
            echo "ML ChEst LS-injection test failed for $(basename "$tv")" >&2
            return 1
        fi
    done
)

function runPUSCH {
    bin_file=$CUPHY_EXAMPLES/pusch_rx_multi_pipe/cuphy_ex_pusch_rx_multi_pipe
    checkBinFile "$bin_file"
    if [ -f "${bin_file}" ]; then
        # Streams mode
        if [ $ENABLE_STREAMS -eq 1 ]; then
            collect_tvs tvs -name "TVnr_*PUSCH_gNB_CUPHY*.h5" "${ML_CHEST_TV_EXCLUDE[@]}"
            for tv in "${tvs[@]}"; do
                test_cmd=$(shell_cmd "$bin_file" -i "$tv" -r 1 -m 0)
                runtest "$test_cmd" 7
                if [ ${PUSCH_CB_ERROR_CHECK} -ne 0 ]; then
                    echo "do checkPuschResults $LOGFILE"
                    checkPuschResults $LOGFILE 0
                fi
            done
        fi

        # Streams mode + sub-slot
        if [ $ENABLE_STREAMS -eq 1 ]; then
            collect_tvs tvs -name "TVnr_*PUSCH_gNB_CUPHY*.h5" "${ML_CHEST_TV_EXCLUDE[@]}"
            for tv in "${tvs[@]}"; do
                test_cmd=$(shell_cmd "$bin_file" -i "$tv" -r 1 -m 2)
                runtest "$test_cmd" 7
                if [ ${PUSCH_CB_ERROR_CHECK} -ne 0 ]; then
                    echo "do checkPuschResults $LOGFILE"
                    checkPuschResults $LOGFILE 0
                fi
            done
        fi

        # Graphs mode
        collect_tvs tvs -name "TVnr_*PUSCH_gNB_CUPHY*.h5" "${ML_CHEST_TV_EXCLUDE[@]}"
        for tv in "${tvs[@]}"; do
            test_cmd=$(shell_cmd "$bin_file" -i "$tv" -m 1 -r 1)
            runtest "$test_cmd" 7

            if [ ${PUSCH_CB_ERROR_CHECK} -ne 0 ]; then
                echo "do checkPuschResults $LOGFILE"
                checkPuschResults $LOGFILE 0
            fi
        done

        # Graphs mode + sub-slot
        collect_tvs tvs -name "TVnr_*PUSCH_gNB_CUPHY*.h5" "${ML_CHEST_TV_EXCLUDE[@]}"
        for tv in "${tvs[@]}"; do
            test_cmd=$(shell_cmd "$bin_file" -i "$tv" -m 3 -r 1)
            runtest "$test_cmd" 7

            if [ ${PUSCH_CB_ERROR_CHECK} -ne 0 ]; then
                echo "do checkPuschResults $LOGFILE"
                checkPuschResults $LOGFILE 0
            fi
        done

        # HARQ2 cases
        collect_tvs tvs -name "TVnrPUSCH_HARQ2_*_PUSCH_gNB_CUPHY_s0*.h5"
        for tv in "${tvs[@]}"; do

            # disable PUSCH TC7356 temporarily
            if [[ "$tv" == *"7356"* ]]; then
                continue
            fi

            # Streams mode
            if [ $ENABLE_STREAMS -eq 1 ]; then
                test_cmd=$(shell_cmd "$bin_file" -i "$tv" -r 1 -H 2)
                runtest "$test_cmd" 7

                if [ ${PUSCH_CB_ERROR_CHECK} -ne 0 ]; then
                    checkPuschResults $LOGFILE
                fi
            fi

            # Graphs mode
            test_cmd=$(shell_cmd "$bin_file" -i "$tv" -m 1 -r 1 -H 2)
            runtest "$test_cmd" 7

            if [ ${PUSCH_CB_ERROR_CHECK} -ne 0 ]; then
                checkPuschResults $LOGFILE
            fi
        done

        # HARQ4 cases
        collect_tvs tvs -name "TVnrPUSCH_HARQ4_*_PUSCH_gNB_CUPHY_s0*.h5"
        for tv in "${tvs[@]}"; do

            # Streams mode
            if [ $ENABLE_STREAMS -eq 1 ]; then
                test_cmd=$(shell_cmd "$bin_file" -i "$tv" -r 1 -H 4)
                runtest "$test_cmd" 7

                if [ ${PUSCH_CB_ERROR_CHECK} -ne 0 ]; then
                    checkPuschResults $LOGFILE
                fi
            fi

            # Graphs mode
            test_cmd=$(shell_cmd "$bin_file" -i "$tv" -m 1 -r 1 -H 4)
            runtest "$test_cmd" 7

            if [ ${PUSCH_CB_ERROR_CHECK} -ne 0 ]; then
                checkPuschResults $LOGFILE
            fi
        done

        # UL TTI Bundling cases
        collect_tvs tvs -name "TVnrPUSCH_HARQ4_7898_PUSCH_gNB_CUPHY_s0p0.h5"
        for tv in "${tvs[@]}"; do
            # Streams mode
            if [ $ENABLE_STREAMS -eq 1 ]; then
                test_cmd=$(shell_cmd "$bin_file" -i "$tv" -r 1 -H 7)
                runtest "$test_cmd" 7

                if [ ${PUSCH_CB_ERROR_CHECK} -ne 0 ]; then
                    checkPuschResults $LOGFILE
                fi
            fi

            # Graphs mode
            test_cmd=$(shell_cmd "$bin_file" -i "$tv" -m 1 -r 1 -H 7)
            runtest "$test_cmd" 7

            if [ ${PUSCH_CB_ERROR_CHECK} -ne 0 ]; then
                checkPuschResults $LOGFILE
            fi
        done

        # ULPIA split + Graphs mode + sub-slot
        collect_tvs tvs -name "TVnr_*PUSCH_gNB_CUPHY*.h5" "${ML_CHEST_TV_EXCLUDE[@]}"
        for tv in "${tvs[@]}"; do
            
            tv_file="$(basename "$tv")"
            case "$tv_file" in
                *_7417_*|*_7531_*|*_7532_*|*_7896_*) continue ;;
            esac

            if pusch_tv_has_ulpia_inputs "$tv"; then
                :
            else
                local ulpia_status=$?
                if [ "$ulpia_status" -eq 1 ]; then
                    continue
                fi
                return "$ulpia_status"
            fi

            test_cmd=$(shell_cmd "$bin_file" -i "$tv" -m 3 -r 1 -R 1)
            runtest "$test_cmd" 7

            if [ ${PUSCH_CB_ERROR_CHECK} -ne 0 ]; then
                echo "do checkPuschResults $LOGFILE"
                checkPuschResults $LOGFILE 0
            fi
        done

        # offloading
        collect_tvs tvs -name "TVnr_*PUSCH_gNB_CUPHY*.h5" "${ML_CHEST_TV_EXCLUDE[@]}"
        for tv in "${tvs[@]}"; do
            tv_file=$(basename "$tv")

            if [[ "$tv_file" == *"8793"* ]]; then
                test_cmd=$(shell_cmd "$bin_file" -i "$tv" -m 3 -r 1 -R 0 -F 2 -U 2 -X 100)
                runtest "$test_cmd" 7

                if [ ${PUSCH_CB_ERROR_CHECK} -ne 0 ]; then
                    echo "do checkPuschResults $LOGFILE"
                    checkPuschOffloadingResults $LOGFILE 0
                fi
            fi

            if [[ "$tv_file" == *"8712"* ]]; then
                test_cmd=$(shell_cmd "$bin_file" -i "$tv" -m 3 -r 1 -R 1 -F 2 -U 2 -X 100)
                runtest "$test_cmd" 7

                if [ ${PUSCH_CB_ERROR_CHECK} -ne 0 ]; then
                    echo "do checkPuschResults $LOGFILE"
                    checkPuschOffloadingResults $LOGFILE 0
                fi
            fi

            if [[ "$tv_file" == *"8792"* ]]; then
                test_cmd=$(shell_cmd "$bin_file" -i "$tv" -m 3 -r 1 -R 0 -F 2 -U 3 -X 100)
                runtest "$test_cmd" 7

                if [ ${PUSCH_CB_ERROR_CHECK} -ne 0 ]; then
                    echo "do checkPuschResults $LOGFILE"
                    checkPuschOffloadingResults $LOGFILE 0
                fi
            fi

            if [[ "$tv_file" == *"8752"* ]]; then
                test_cmd=$(shell_cmd "$bin_file" -i "$tv" -m 3 -r 1 -R 1 -F 2 -U 3 -X 100)
                runtest "$test_cmd" 7

                if [ ${PUSCH_CB_ERROR_CHECK} -ne 0 ]; then
                    echo "do checkPuschResults $LOGFILE"
                    checkPuschOffloadingResults $LOGFILE 0
                fi
            fi

            if [[ "$tv_file" == *"8832"* ]]; then
                test_cmd=$(shell_cmd "$bin_file" -i "$tv" -m 3 -r 1 -R 0 -F 3 -U 3 -X 100)
                runtest "$test_cmd" 7

                if [ ${PUSCH_CB_ERROR_CHECK} -ne 0 ]; then
                    echo "do checkPuschResults $LOGFILE"
                    checkPuschOffloadingResults $LOGFILE 0
                fi
            fi

            if [[ "$tv_file" == *"8792"* ]]; then
                test_cmd=$(shell_cmd "$bin_file" -i "$tv" -m 3 -r 1 -R 1 -F 3 -U 3 -X 100)
                runtest "$test_cmd" 7

                if [ ${PUSCH_CB_ERROR_CHECK} -ne 0 ]; then
                    echo "do checkPuschResults $LOGFILE"
                    checkPuschOffloadingResults $LOGFILE 0
                fi
            fi
            
            if [[ "$tv_file" == *"8752"* ]]; then
                test_cmd=$(shell_cmd "$bin_file" -i "$tv" -m 3 -r 1 -R 1 -F 2 -U 0 -X 100)
                runtest "$test_cmd" 7

                if [ ${PUSCH_CB_ERROR_CHECK} -ne 0 ]; then
                    echo "do checkPuschResults $LOGFILE"
                    checkPuschOffloadingResults $LOGFILE 0
                fi
            fi
        done
    fi
}

function runBWC {
    bin_file=$CUPHY_EXAMPLES/bfc/cuphy_ex_bfc
    checkBinFile "$bin_file"
    if [ -f "${bin_file}" ]; then
        collect_tvs tvs -name "TVnr_*_BFW_gNB_CUPHY*.h5" "${ML_BFW_TV_EXCLUDE[@]}"
        for tv in "${tvs[@]}"; do

            # Streams mode
            if [ $ENABLE_STREAMS -eq 1 ]; then
                test_cmd=$(shell_cmd "$bin_file" -i "$tv" -r 1 -m 0 -c)
                runtest "$test_cmd" $RUN_COMPUTE_SANITIZER
            fi

            # Graphs mode
            test_cmd=$(shell_cmd "$bin_file" -i "$tv" -r 1 -m 1 -c)
            runtest "$test_cmd" $RUN_COMPUTE_SANITIZER
        done
    fi
}

# Standalone MLBF coverage using the channel estimates embedded in the BFW TVs.
function runMlBfwPDSCH() (
    local build_cache="$BUILD_DIR/CMakeCache.txt"
    if [[ ! -f "$build_cache" ]]; then
        build_cache="$BUILD_DIR/../CMakeCache.txt"
    fi
    if ! grep -Eiq '^ACAR_ENABLE_ML_BFW:BOOL=(ON|TRUE|YES|Y|1)$' "$build_cache" 2>/dev/null; then
        echo "Skipping MLBF standalone tests: ACAR_ENABLE_ML_BFW is not enabled in the build cache."
        return 0
    fi
    if ! grep -Eiq '^ACAR_ML_BFW_FULL_RANK:BOOL=(ON|TRUE|YES|Y|1)$' "$build_cache"; then
        echo "MLBF standalone tests require ACAR_ML_BFW_FULL_RANK=ON for BFW-4." >&2
        return 1
    fi

    local ml_bfw_config="${DLBF_ML_CONFIG:-$CUPHY_ROOT/config/ml_bfw_config.yaml}"
    local ml_bfw_bin="$CUPHY_EXAMPLES/srs_bfw/cuphy_ex_srs_bfw"
    if [[ ! -x "$ml_bfw_bin" ]]; then
        checkBinFile "$ml_bfw_bin"
        return 0
    fi
    local ml_bfw_tvs=()
    collect_tvs ml_bfw_tvs \( \
        -name 'TVnr_9890_BFW_gNB_CUPHY_s0.h5' -o \
        -name 'TVnr_9892_BFW_gNB_CUPHY_s0.h5' -o \
        -name 'TVnr_9894_BFW_gNB_CUPHY_s0.h5' -o \
        -name 'TVnr_9896_BFW_gNB_CUPHY_s0.h5' -o \
        -name 'TVnr_9898_BFW_gNB_CUPHY_s0.h5' -o \
        -name 'TVnr_9900_BFW_gNB_CUPHY_s0.h5' -o \
        -name 'TVnr_9902_BFW_gNB_CUPHY_s0.h5' -o \
        -name 'TVnr_9904_BFW_gNB_CUPHY_s0.h5' \)
    if [[ ${#ml_bfw_tvs[@]} == 0 ]]; then
        echo "Skipping MLBF standalone tests: no MLBF TVs selected."
        return 0
    fi
    if [[ ! -f "$ml_bfw_config" ]]; then
        echo "MLBF config not found: $ml_bfw_config" >&2
        return 1
    fi
    local mi_comparator="$CUPHY_ROOT/test/ml_bfw/compare_ml_bfw_mi.py"
    local capture_dir capture_prefix output_name mode_label mi_result native_result captured_file
    local capture_cwd="$PWD"
    local mi_log="$capture_cwd/mlbf_mi.log"
    if [[ "${ENABLE_ML_BFW_MI:-0}" == 1 ]]; then
        if [[ ! -f "$mi_comparator" ]]; then
            echo "MLBF MI comparator not found: $mi_comparator" >&2
            return 1
        fi
        "$PYTHON3" -c 'import numpy, h5py' || return $?
        capture_dir=$(mktemp -d "$PWD/mlbf-mi.XXXXXX") || return $?
        capture_prefix="${capture_dir##*/}"
        # Scope cleanup to this block and this run's files, including captures
        # left in the working directory by a native or move failure.
        trap '
            if [[ -n "${output_name:-}" ]]; then
                rm -f -- "$capture_cwd/bfwDebug_$output_name" "$capture_cwd/srsDebug_$output_name"
            fi
            rm -rf -- "$capture_dir"
        ' EXIT
        trap 'exit 130' INT
        trap 'exit 143' TERM
        echo "MLBF MI temporary artifacts: $capture_dir"
        echo "MLBF MI verdict log: $mi_log"
    fi
    local mi_failed=0 capture_index=0

    local tv process_mode expected_route reference_groups reference_group_start test_cmd group_idx group_tag check_mi
    local output_args=()
    local route_count=', reason_count=[1-9][0-9]*( |$)'
    for tv in "${ml_bfw_tvs[@]}"; do
        # Successful ML-only and mixed invocations do not emit routing logs.
        expected_route='^$'
        reference_groups=0
        reference_group_start=0
        case "$(basename "$tv")" in
            TVnr_9898_BFW_gNB_CUPHY_s0.h5)
                expected_route="BFW routing: module=rZF, reason=MLBF_TARGET_SNR_NOT_PROVIDED, groups=1, mu_groups=1, su_groups=0, group=0, active_entries=0$route_count"
                reference_groups=1
                ;;
            TVnr_9900_BFW_gNB_CUPHY_s0.h5)
                # Group 0 uses MLBF; groups 1 and 2 must match their rZF references.
                reference_group_start=1
                reference_groups=3
                ;;
            TVnr_9902_BFW_gNB_CUPHY_s0.h5)
                expected_route="BFW routing: module=rZF, reason=MLBF_MULTIPLE_MU_GROUPS, groups=3, mu_groups=2, su_groups=1, group=0, active_entries=0$route_count"
                reference_groups=3
                ;;
            TVnr_9904_BFW_gNB_CUPHY_s0.h5)
                expected_route="BFW routing: module=rZF, reason=MLBF_NO_MU_GROUP, groups=2, mu_groups=0, su_groups=2, group=0, active_entries=0$route_count"
                reference_groups=2
                ;;
        esac
        check_mi=0
        if [[ "${ENABLE_ML_BFW_MI:-0}" == 1 && ( "$reference_groups" == 0 || "$reference_group_start" != 0 ) ]]; then
            check_mi=1
        fi
        for process_mode in 0 1; do
            if [[ "$process_mode" == 0 && "$ENABLE_STREAMS" != 1 ]]; then
                continue
            fi
            echo "Running MLBF standalone $(basename "$tv") (mode $process_mode)"
            output_args=()
            if [[ "$check_mi" == 1 ]]; then
                capture_index=$((capture_index + 1))
                output_name="${capture_prefix}_$(basename "$tv" .h5)_mode${process_mode}_run${capture_index}.h5"
                output_args=(--output "$output_name")
            fi
            test_cmd=$(shell_cmd "$ml_bfw_bin" --bfw "$tv" -r 1 -m "$process_mode" --ml-config "$ml_bfw_config" "${output_args[@]}")
            native_result=0
            runtest "$test_cmd" 0 || native_result=$? # MLBF runs without compute-sanitizer.
            if [[ "$check_mi" == 1 ]]; then
                # Keep the native working directory unchanged: external model paths
                # in the YAML may be relative to it. Move only this run's captures.
                for captured_file in "bfwDebug_$output_name" "srsDebug_$output_name"; do
                    if [[ -f "$captured_file" ]]; then
                        mv -- "$captured_file" "$capture_dir/" || return $?
                    fi
                done
            fi
            if [[ "$native_result" != 0 ]]; then
                return "$native_result"
            fi
            if ! grep -Fq 'ML-based BFW initialized:' "$LOGFILE"; then
                echo "MLBF standalone test did not initialize the ML runtime" >&2
                return 1
            fi
            if [[ "$expected_route" != '^$' ]] && ! grep -Eq "$expected_route" "$LOGFILE"; then
                echo "MLBF standalone test did not report the expected route" >&2
                return 1
            fi
            if grep -F 'BFW routing:' "$LOGFILE" | grep -Ev "$expected_route"; then
                echo "MLBF standalone test reported an unexpected route" >&2
                return 1
            fi
            for ((group_idx = reference_group_start; group_idx < reference_groups; ++group_idx)); do
                printf -v group_tag '%02d' "$group_idx"
                if ! grep -Fq "Test PASS: BFW cell[00] ueGrp[$group_tag]: decompressed BFW coefficents match" "$LOGFILE"; then
                    echo "MLBF rZF fallback did not pass the coefficient check for group $group_idx" >&2
                    return 1
                fi
            done
            if [[ "$check_mi" != 1 ]]; then
                continue
            fi
            mode_label=stream
            if [[ "$process_mode" == 1 ]]; then mode_label=graph; fi
            mi_result=0
            printf 'MLBF MI %s (%s)\n' "$(basename "$tv")" "$mode_label" >> "$mi_log" || return $?
            (
                set -o pipefail
                "$PYTHON3" "$mi_comparator" --reference-tv "$tv" \
                    --cuda-output "$capture_dir/bfwDebug_$output_name" \
                    --mode "$mode_label" --report "$capture_dir/${output_name%.h5}-mi.json" \
                    2>&1 | tee -a "$mi_log"
            ) || mi_result=$?
            if [[ "$mi_result" == 1 ]]; then
                mi_failed=1 # Preserve numerical failures and finish the remaining modes/TVs.
            elif [[ "$mi_result" != 0 ]]; then
                return "$mi_result" # Invalid data or incomplete coverage is an execution error.
            fi
        done
    done
    return "$mi_failed"
)

function runSRS {
    bin_file=$CUPHY_EXAMPLES/srs_rx_pipeline/cuphy_ex_srs_rx_pipeline
    checkBinFile "$bin_file"
    if [ -f "${bin_file}" ]; then
        collect_tvs tvs -name "TVnr_*_SRS_gNB_CUPHY_*.h5"
        for tv in "${tvs[@]}"; do
            # TC8565 (RKHS, -30 dB) is deferred as low priority; tracked in GT-9943.
            if [[ "$tv" == *"TVnr_8565_SRS_gNB_CUPHY_s0p0.h5" ]]; then
                echo "SKIP runSRS: $(basename "$tv") (deferred, GT-9943)"
                continue
            fi

            # Streams mode
            if [ $ENABLE_STREAMS -eq 1 ]; then
                test_cmd=$(shell_cmd "$bin_file" -i "$tv" -r 1)
                runtest "$test_cmd" $RUN_COMPUTE_SANITIZER
            else #Graphs mode, since SRS is a single node graph, testing with either stream or graph should be good enough
                test_cmd=$(shell_cmd "$bin_file" -i "$tv" -r 1 -m 1)
                runtest "$test_cmd" $RUN_COMPUTE_SANITIZER
            fi
        done
    fi
}

function runSRSTX {
    bin_file=$CUPHY_EXAMPLES/srs_tx/cuphy_ex_srs_tx
    checkBinFile "$bin_file"
    if [ -f "${bin_file}" ]; then
        collect_tvs tvs -name "*SRS_UE*_CUPHY*.h5"
        for tv in "${tvs[@]}"; do
            test_cmd=$(shell_cmd "$bin_file" -i "$tv" -k)
            runtest "$test_cmd" $RUN_COMPUTE_SANITIZER
        done
    fi
}

function runSimplex {
    bin_file=$CUPHY_EXAMPLES/simplex_decoder/cuphy_ex_simplex_decoder
    checkBinFile "$bin_file"
    if [ -f "${bin_file}" ]; then
        collect_tvs tvs -name "TVnr_*SIMPLEX_gNB_CUPHY_s*.h5"
        for tv in "${tvs[@]}"; do
            # Streams mode
            if [ $ENABLE_STREAMS -eq 1 ]; then
                test_cmd=$(shell_cmd "$bin_file" -i "$tv")
                runtest "$test_cmd" 15
                checkSimplexMismatch $LOGFILE
            fi
        done
    fi
}

function runDeRateMatch {
    bin_file=$CUPHY_EXAMPLES/pusch_rateMatch/cuphy_ex_pusch_rateMatch
    checkBinFile "$bin_file"
    if [ -f "${bin_file}" ]; then
        #limit to a subset of TCs in favor of test runtime
        collect_tvs tvs -name "TVnr_7*PUSCH_gNB_CUPHY*.h5"
        for tv in "${tvs[@]}"; do
            test_cmd=$(shell_cmd "$bin_file" -i "$tv")
            # TC7348 deliberately exceeds the supported per-CB encoded-bit limit.
            # Assert the rejection instead of consuming incomplete backend parameters.
            if [[ "${tv##*/}" == TVnr_7348_PUSCH_gNB_CUPHY_s*p*.h5 ]]; then
                local rejection_status=0
                checkwaitfile
                echo "$test_cmd"
                "$bin_file" -i "$tv" > "$LOGFILE" 2>&1 || rejection_status=$?
                cat "$LOGFILE"
                if [[ "$rejection_status" -ne 1 ]] || ! grep -Eq 'expandBackEndParameters: The number of encoded bits [0-9]+ for UE [0-9]+ in Cell [0-9]+ per CB exceeds PUSCH_MAX_ER_PER_CB_BITS\.' "$LOGFILE"; then
                    echo "TC7348 failed without the expected per-CB encoded-bit rejection" >&2
                    return 1
                fi
                echo "PASS TC7348: rejected unsupported per-CB encoded-bit count"
                continue
            fi
            runtest "$test_cmd" 0 #disable compute sanitizer for Phase 1 test
            checkDeRateMatchMismatch $LOGFILE
        done
    fi
}

function runComponentTests {
    if [ $RUN_COMPONENT_TESTS -eq 1 ]; then

        # PDSCH dl_rate_matching, modulation_mapper, pdsch_dmrs, AAS mode
        if should_run_component_test_group "pdsch"; then
            PDSCH_CMDS=(
                #"$CUPHY_EXAMPLES/pdsch_tx_multi_cell/cuphy_ex_pdsch_tx_multi_cell -i  TV_PLACEHOLDER -m 0 -s 2 -r 1 --P MODE_PLACEHOLDER -g -k -a TB_ALIGNMENT_PLACEHOLDER ANOTHER_PLACEHOLDER" #PDSCH in non-AAS mode, streams, different TB alignment per TV
                "$CUPHY_EXAMPLES/pdsch_tx_multi_cell/cuphy_ex_pdsch_tx_multi_cell -i  TV_PLACEHOLDER -m 0 -s 2 -r 1 --P 1 -k -a TB_ALIGNMENT_PLACEHOLDER ANOTHER_PLACEHOLDER" #PDSCH in AAS mode, streams
                #"$CUPHY_EXAMPLES/pdsch_tx_multi_cell/cuphy_ex_pdsch_tx_multi_cell -i  TV_PLACEHOLDER -m 1 -s 2 -r 1 --P MODE_PLACEHOLDER -g -k -a TB_ALIGNMENT_PLACEHOLDER ANOTHER_PLACEHOLDER" #PDSCH in non-AAS mode, graphs, different TB alignment per TV
                "$CUPHY_EXAMPLES/pdsch_tx_multi_cell/cuphy_ex_pdsch_tx_multi_cell -i  TV_PLACEHOLDER -m 1 -s 2 -r 1 --P 1 -k -a TB_ALIGNMENT_PLACEHOLDER ANOTHER_PLACEHOLDER" #PDSCH in AAS mode, graphs
                "$CUPHY_EXAMPLES/dl_rate_matching/dl_rate_matching TV_PLACEHOLDER 2"
                "$CUPHY_EXAMPLES/modulation_mapper/modulation_mapper TV_PLACEHOLDER 2"
                "$CUPHY_EXAMPLES/pdsch_dmrs/pdsch_dmrs TV_PLACEHOLDER"
            )

            for ((i = 0; i < "${#PDSCH_CMDS[@]}"; i++)); do
                pdsch_cmd=${PDSCH_CMDS[$i]} # Do not modify this as bin_file (see next line) should come first.
                bin_file=$(echo -n $pdsch_cmd | sed -e "s/ .*$//g")
                checkBinFile "$bin_file"
                if [ -f "${bin_file}" ]; then
                    collect_tvs tvs -name "*PDSCH_gNB_CUPHY*.h5"
                    for tv in "${tvs[@]}"; do
                        # Pick different TB alignment per TV to increase test coverage for all TVnr_DLMIX_.*_PDSCH_gNB_CUPHY.*h5 or TVnr_.*_PDSCH_gNB_CUPHY_.*h5 TVs;
                        # fall back to 8 byte alignment otherwise
                        TB_alignment=8 # default byte alignment, unless overwritten below
                        BATCHED_MEMCPY="" # default option (no batched memcpy), unless overwritten below with "-b". Only relevant if TB buffers on host
                        TB_BUFFERS_ON_GPU=""  # default option (TB buffers on host), unless overwritten below with "-t"
                        PROCESSING_MODE="0" # default processing mode is PDSCH_FULL_PROCESSING, unless overwritten below
                        tv_num=$(echo $tv | grep "^.*TVnr[_DLMIX]*_[0-9].*PDSCH_gNB_CUPHY.*h5" | sed -e "s|^.*TVnr[_DLMIX]*_[0]*\([0-9]\+\)_PDSCH_gNB_CUPHY.*h5|\1|g")
                        if [ -n "$tv_num" ]; then
                            TB_alignment=$((1 << ($tv_num % 6))) # supported TB alignments in bytes are 1, 2, 4, 8, 16, 32

                            # To extend coverage, use TB_BUFFER_ON_GPU="-t" if TV_num_mod_4 is 0 or 1 and BATCHED_MEMCPY="-b" if TV_num_mod_4 is 3 (temporarily skipping -b)
                            # TODO: uncomment -b option below, once compute-sanitizer's initcheck issue with batched async memcpy gets resolved
                            TV_num_mod_4=$(($tv_num % 4))
                            if [ $TV_num_mod_4 -le  1 ]; then
                                TB_BUFFERS_ON_GPU="-t"
                            #elif [ $TV_num_mod_4 -eq 3 ]; then
                            #    BATCHED_MEMCPY="-b"
                            fi
                        fi

                        # Pick POST-FEC processing mode for a few TVs, if command had MODE_PLACEHOLDER in it, to extend testing coverage. Default is full slot processing mode.
                        # TVs picked include TVs in test mode, MU-MIMO, TVs w/ CSI-RS, etc.
                        case "$tv_num" in
                        3355|3337|3339|3853) PROCESSING_MODE=2 ;;
                        esac

                        # Pick POST-FEC-RM-SCRAMBLING processing mode for a few TVs, if command had MODE_PLACEHOLDER in it, to extend testing coverage. Default is full slot processing mode.
                        # Currently picked TV is TVnr_DLMIX_7567_PDSCH_*h5
                        case "$tv_num" in
                        7567) PROCESSING_MODE=3 ;;
                        esac

                        printf -v quoted_tv '%q' "$tv"
                        current_pdsch_cmd="${pdsch_cmd//TV_PLACEHOLDER/$quoted_tv}"
                        current_pdsch_cmd="${current_pdsch_cmd//TB_ALIGNMENT_PLACEHOLDER/$TB_alignment}"
                        current_pdsch_cmd="${current_pdsch_cmd//ANOTHER_PLACEHOLDER/$BATCHED_MEMCPY $TB_BUFFERS_ON_GPU}"
                        current_pdsch_cmd="${current_pdsch_cmd//MODE_PLACEHOLDER/$PROCESSING_MODE}"
                        echo "$current_pdsch_cmd"
                        runtest "$current_pdsch_cmd" $RUN_COMPUTE_SANITIZER
                    done
                fi
            done
        fi

        # LDPC
        if should_run_component_test_group "ldpc"; then
            bin_file=$CUPHY_EXAMPLES/error_correction/cuphy_ex_ldpc
            checkBinFile "$bin_file"
            if [ -f "${bin_file}" ]; then
                collect_tvs tvs -name "*ldpc_BG1*.h5"
                for tv in "${tvs[@]}"; do
                    test_cmd=$(shell_cmd "$bin_file" -i "$tv" -n 10 -p 8 -f)
                    runtest "$test_cmd" $RUN_COMPUTE_SANITIZER
                done

                collect_tvs tvs -name "*ldpc_BG2*.h5"
                for tv in "${tvs[@]}"; do
                    test_cmd=$(shell_cmd "$bin_file" -i "$tv" -n 10 -p 8 -g 2)
                    runtest "$test_cmd" $RUN_COMPUTE_SANITIZER
                done

                # When no TV is provided, input data is generated. Uses the LDPC encoder to do so.
                test_cmd=$(shell_cmd "$bin_file")
                runtest "$test_cmd" $RUN_COMPUTE_SANITIZER
            fi
        fi

        # Polar
        if should_run_component_test_group "polar"; then
            bin_file=$CUPHY_EXAMPLES/polar_encoder/cuphy_ex_polar_encoder
            checkBinFile "$bin_file"
            if [ -f "${bin_file}" ]; then
                collect_tvs tvs -name "*TV_polarEnc*.h5"
                for tv in "${tvs[@]}"; do
                    test_cmd=$(shell_cmd "$bin_file" -i "$tv")
                    runtest "$test_cmd" $RUN_COMPUTE_SANITIZER
                done
            fi
        fi

        # Tests for all cuPHY make test cases that do not require a special directory.
        # These tests do not require TV input
        if should_run_component_test_group "gtests"; then
            COMPONENT_TESTS=("$BUILD_DIR/test/cfo_ta_est/test_cfo_ta_est"      #gtest for CFO and TA estimation
                "$BUILD_DIR/test/uciOnPusch_segLLRs1/test_uciOnPusch_segLLRs1" #gtest for UCI-on-PUSCH SegLLRs1 list order
                "$BUILD_DIR/test/convert/test_convert"                         #gtest for tensor descriptor conversions
                "$BUILD_DIR/test/crc/crcTest"                                  #gtest for CRC
                "$BUILD_DIR/test/crc/prepareCrcBuffersTest"                    #gtest for prepare CRC buffers (downlink)
                "$BUILD_DIR/test/descrambling/testDescrambling"                #gtest for descrambling
                "$BUILD_DIR/test/dl_rate_matching/testDlRateMatching"          #gtest for rate matching
                "$BUILD_DIR/test/modulation_mapper/testModulationMapper"       #gtest for modulation mapper
                "$BUILD_DIR/test/error_correction/test_ldpc_internal_app_addr" #gtest for LDPC
                "$BUILD_DIR/test/error_correction/test_ldpc_internal_rc"       #gtest for LDPC
                "$BUILD_DIR/test/error_correction/test_ldpc_internal_loader"   #gtest for LDPC
                "$BUILD_DIR/test/soft_demapper/test_soft_demapper_internal"    #gtest for soft demapper
                "$BUILD_DIR/test/rng/test_rng"                                 #gtest for random number generation
                "$BUILD_DIR/test/fill/test_fill"                               #gtest for tensor fill operations
                "$BUILD_DIR/test/tile/test_tile"                               #gtest for tensor tile/repmat operations
                "$BUILD_DIR/test/elementwise/test_elementwise"                 #gtest for tensor elementwise operations
                "$BUILD_DIR/test/reduction/test_reduction"                     #gtest for tensor reduction operations
                "$BUILD_DIR/test/kernelDescr/testKernelDescr"                  #gtest for kernel descriptors
                "$BUILD_DIR/test/tensor_desc_tests/tensor_desc_tests"          #gtest for tensor descriptors
            )

            for ((i = 0; i < "${#COMPONENT_TESTS[@]}"; i++)); do
                bin_file="${COMPONENT_TESTS[$i]}"
                checkBinFile "$bin_file"
                if [ -f "${bin_file}" ]; then
                    checkwaitfile
                    echo "$bin_file"
                    $bin_file | tee $LOGFILE
                    checktest $LOGFILE
                fi
            done
        fi

        # Tests for the make test cases that require a special working directory
        if should_run_component_test_group "hdf5"; then
            HDF5_TESTS=("$BUILD_DIR/test/hdf5/test_hdf5"
                "$BUILD_DIR/test/hdf5/test_hdf5_host"
            )
            cwd=$(pwd)             # save previous working directory
            HDF5_DIR="./test/hdf5" # HDF5 tests should be run from this directory
            if [ -d ${HDF5_DIR} ]; then
                cd ${HDF5_DIR}
            fi
            for ((i = 0; i < "${#HDF5_TESTS[@]}"; i++)); do
                bin_file="${cwd}/${HDF5_TESTS[$i]}"
                checkBinFile "$bin_file"
                if [ -f "${bin_file}" ]; then
                    checkwaitfile
                    echo "$bin_file"
                    $bin_file | tee $LOGFILE
                    checktest $LOGFILE
                fi
            done
            cd ${cwd} # restore working directory
        fi
    fi
}

# Function to check if BFW TV has srsTv field and extract SRS TV number(s)
# Returns space-separated list of SRS TV numbers
function get_srs_tv_from_bfw {
    local bfw_tv=$1
    # Check if srsTv dataset exists
    local srs_tv_data=$(h5dump -d /srsTv "$bfw_tv" 2>/dev/null)
    if [ -z "$srs_tv_data" ]; then
        echo ""
        return
    fi

    # Extract all numbers from the DATA section, handling multiple formats:
    # Single value: (0,0): 21523
    # Multiple values: (0,0): 21643, (0,1): 21653, ...
    # or with DATA wrapper: DATA { (0,0): 21643, (0,1): 21653 }
    local srs_tv_nums=$(echo "$srs_tv_data" | grep -A 20 "DATA" | grep -oE '\([0-9,]+\): [0-9]+' | sed -E 's/.*: ([0-9]+)/\1/' | tr '\n' ' ')

    # Remove trailing space and return
    echo "${srs_tv_nums% }"
}

function runSRSBFW {
    bin_file=$CUPHY_EXAMPLES/srs_bfw/cuphy_ex_srs_bfw
    checkBinFile "$bin_file"
    if [ -f "${bin_file}" ]; then
        collect_tvs bfw_tvs -name "TVnr_*_BFW_gNB_CUPHY_*.h5" "${ML_BFW_TV_EXCLUDE[@]}"
        for bfw_tv in "${bfw_tvs[@]}"; do

            srs_tv_nums=$(get_srs_tv_from_bfw "$bfw_tv")
            if [ -n "$srs_tv_nums" ]; then
                echo "Processing BFW TV: $bfw_tv with SRS TV numbers: $srs_tv_nums"

                # Build array of SRS TV files
                srs_tv_files=()
                all_srs_found=true

                for srs_tv_num in $srs_tv_nums; do
                    # Try both naming patterns for SRS TV; 'head -n1' is added to handle multiple files scenario
                    if ([ $srs_tv_num -ge 8000 ] && [ $srs_tv_num -le 8999 ]) || [ $srs_tv_num -le 999 ]; then
                        srs_tv=$(find "$BASE_TV_PATH" -name "TVnr_$(printf '%04d' $srs_tv_num)_SRS_gNB_CUPHY_*.h5" | head -n1)
                    else
                        srs_tv=$(find "$BASE_TV_PATH" -name "TVnr_ULMIX_$(printf '%04d' $srs_tv_num)_SRS_gNB_CUPHY_*.h5" | head -n1)
                    fi

                    if [ -n "$srs_tv" ]; then
                        srs_tv_files+=("$srs_tv")
                        echo "  Found SRS TV: $srs_tv for TC number: $srs_tv_num"
                    else
                        echo "  Error: Could not find SRS TV file for TC number: $srs_tv_num"
                        all_srs_found=false
                        break
                    fi
                done

                if [ "$all_srs_found" = true ]; then
                    # Build test command with space-separated SRS files (more concise format)
                    test_cmd=$(shell_cmd "$bin_file" --srs "${srs_tv_files[@]}" --bfw "$bfw_tv")
                    if [ -n "${DLBF_ML_CONFIG:-}" ]; then
                        printf -v dlbf_ml_config_arg '%q' "$DLBF_ML_CONFIG"
                        test_cmd="${test_cmd} --ml-config ${dlbf_ml_config_arg}"
                    fi

                    echo "Running test command: $test_cmd"
                    runtest "$test_cmd" $RUN_COMPUTE_SANITIZER
                else
                    echo "Error: Could not find all required SRS TV files for BFW TV: $bfw_tv"
                    exit 1
                fi
            fi
        done
    fi
}

#=======================================================================================================================

if [ -z "$DEBUG" ]; then
    set -e # Exit immediately on non-zero return status.
fi

TESTDIR=$(dirname $(readlink -f $0))
CUPHY_ROOT=$(
    builtin cd $TESTDIR/..
    pwd
)
BUILD_DIR=$CUPHY_ROOT/../build/cuPHY

# Initialize default values
BASE_TV_PATH='./'
GPU_ID=0
PUSCH_CB_ERROR_CHECK=1
RUN_COMPONENT_TESTS=0
RUN_COMPUTE_SANITIZER=1
PYTHON3='python3'
UNIT_TEST_BLOCK_TO_RUN_FIRST=0
CUSTOM_BUILD_DIR=""
RUN_SRS_BFW_ONLY=0
ONLY_BLOCK=""
PUSCH_CHEST_CONFIG=""
DLBF_ML_CONFIG=""
COMPONENT_TEST_FILTERS=()
VALID_COMPONENT_TEST_GROUPS=("pdsch" "ldpc" "polar" "gtests" "hdf5")

# Check for help flags first
for arg in "$@"; do
    if [[ "$arg" == "-h" ]] || [[ "$arg" == "--help" ]] || [[ "$arg" == *"-?" ]]; then
        usage
    fi
done

# Parse arguments - support both positional and optional flags
args=("$@")
positional_args=()
i=0

while [ $i -lt ${#args[@]} ]; do
    case "${args[i]}" in
    -t | --tv-path)
        if [ $((i + 1)) -lt ${#args[@]} ]; then
            BASE_TV_PATH="${args[$((i + 1))]}"
            i=$((i + 1))
        else
            echo "Error: ${args[i]} option requires an argument"
            usage 1
        fi
        ;;
    -g | --gpu)
        if [ $((i + 1)) -lt ${#args[@]} ]; then
            GPU_ID="${args[$((i + 1))]}"
            i=$((i + 1))
        else
            echo "Error: ${args[i]} option requires an argument"
            usage 1
        fi
        ;;
    -c | --cb-error-check)
        if [ $((i + 1)) -lt ${#args[@]} ]; then
            PUSCH_CB_ERROR_CHECK="${args[$((i + 1))]}"
            i=$((i + 1))
        else
            echo "Error: ${args[i]} option requires an argument"
            usage 1
        fi
        ;;
    -m | --component-tests)
        if [ $((i + 1)) -lt ${#args[@]} ]; then
            RUN_COMPONENT_TESTS="${args[$((i + 1))]}"
            i=$((i + 1))
        else
            echo "Error: ${args[i]} option requires an argument"
            usage 1
        fi
        ;;
    -s | --sanitizer)
        if [ $((i + 1)) -lt ${#args[@]} ]; then
            RUN_COMPUTE_SANITIZER="${args[$((i + 1))]}"
            i=$((i + 1))
        else
            echo "Error: ${args[i]} option requires an argument"
            usage 1
        fi
        ;;
    -p | --python)
        if [ $((i + 1)) -lt ${#args[@]} ]; then
            PYTHON3="${args[$((i + 1))]}"
            i=$((i + 1))
        else
            echo "Error: ${args[i]} option requires an argument"
            usage 1
        fi
        ;;
    -f | --first-block)
        if [ $((i + 1)) -lt ${#args[@]} ]; then
            UNIT_TEST_BLOCK_TO_RUN_FIRST="${args[$((i + 1))]}"
            i=$((i + 1))
        else
            echo "Error: ${args[i]} option requires an argument"
            usage 1
        fi
        ;;
    -b | --build-dir)
        if [ $((i + 1)) -lt ${#args[@]} ]; then
            CUSTOM_BUILD_DIR="${args[$((i + 1))]}"
            i=$((i + 1))
        else
            echo "Error: ${args[i]} option requires an argument"
            usage 1
        fi
        ;;
    -o | --only-block)
        if [ $((i + 1)) -lt ${#args[@]} ]; then
            ONLY_BLOCK="${args[$((i + 1))]}"
            i=$((i + 1))
        else
            echo "Error: ${args[i]} option requires an argument"
            usage 1
        fi
        ;;
    --pusch-chest-config)
        if [ $((i + 1)) -lt ${#args[@]} ]; then
            PUSCH_CHEST_CONFIG="${args[$((i + 1))]}"
            i=$((i + 1))
        else
            echo "Error: ${args[i]} option requires an argument"
            usage 1
        fi
        ;;
    --dlbf-ml-config)
        if [ $((i + 1)) -lt ${#args[@]} ]; then
            DLBF_ML_CONFIG="${args[$((i + 1))]}"
            i=$((i + 1))
        else
            echo "Error: ${args[i]} option requires an argument"
            usage 1
        fi
        ;;
    --component-filter)
        if [ $((i + 1)) -lt ${#args[@]} ]; then
            IFS=',' read -r -a component_test_values <<<"${args[$((i + 1))]}"
            for component_test in "${component_test_values[@]}"; do
                normalized_component_test=$(echo "$component_test" | tr '[:upper:]' '[:lower:]' | tr -d '[:space:]')
                if [ -n "$normalized_component_test" ]; then
                    add_component_test_filter "$normalized_component_test"
                fi
            done
            i=$((i + 1))
        else
            echo "Error: ${args[i]} option requires an argument"
            usage 1
        fi
        ;;
    --srs_bfw)
        RUN_SRS_BFW_ONLY=1
        ;;
    -*)
        echo "Error: Unknown option ${args[i]}"
        usage 1
        ;;
    *)
        positional_args+=("${args[i]}")
        ;;
    esac
    i=$((i + 1))
done

# Handle positional arguments for backward compatibility
if [ ${#positional_args[@]} -gt 0 ]; then
    BASE_TV_PATH=${positional_args[0]:-$BASE_TV_PATH}
fi
if [ ${#positional_args[@]} -gt 1 ]; then
    GPU_ID=${positional_args[1]:-$GPU_ID}
fi
if [ ${#positional_args[@]} -gt 2 ]; then
    PUSCH_CB_ERROR_CHECK=${positional_args[2]:-$PUSCH_CB_ERROR_CHECK}
fi
if [ ${#positional_args[@]} -gt 3 ]; then
    RUN_COMPONENT_TESTS=${positional_args[3]:-$RUN_COMPONENT_TESTS}
fi
if [ ${#positional_args[@]} -gt 4 ]; then
    RUN_COMPUTE_SANITIZER=${positional_args[4]:-$RUN_COMPUTE_SANITIZER}
fi
if [ ${#positional_args[@]} -gt 5 ]; then
    PYTHON3=${positional_args[5]:-$PYTHON3}
fi
if [ ${#positional_args[@]} -gt 6 ]; then
    UNIT_TEST_BLOCK_TO_RUN_FIRST=${positional_args[6]:-$UNIT_TEST_BLOCK_TO_RUN_FIRST}
fi

# Validate argument count for positional usage
if [ ${#positional_args[@]} -gt 7 ]; then
    echo "Error: Too many positional arguments"
    usage 1
fi

if [ -n "$PUSCH_CHEST_CONFIG" ]; then
    if [ ! -f "$PUSCH_CHEST_CONFIG" ]; then
        echo "ERROR: PUSCH channel-estimator factory config '$PUSCH_CHEST_CONFIG' is not a regular file."
        exit 2
    fi
    PUSCH_CHEST_CONFIG=$(readlink -f "$PUSCH_CHEST_CONFIG")
fi

if [ -n "$DLBF_ML_CONFIG" ]; then
    if [ ! -f "$DLBF_ML_CONFIG" ]; then
        echo "ERROR: DL BFW ML config '$DLBF_ML_CONFIG' is not a regular file."
        exit 2
    fi
    DLBF_ML_CONFIG=$(readlink -f "$DLBF_ML_CONFIG")
fi

# Set BUILD_DIR to custom path if provided
if [ -n "$CUSTOM_BUILD_DIR" ]; then
    BUILD_DIR="$CUSTOM_BUILD_DIR"
fi
CUPHY_EXAMPLES=$BUILD_DIR/examples
echo "CUPHY_EXAMPLES=${CUPHY_EXAMPLES}"

# hard checks to fail fast on a bad build path
if [[ ! -d "$BUILD_DIR" ]]; then
    echo "ERROR: BUILD_DIR '$BUILD_DIR' does not exist."
    echo "Tip: pass a correct path with:  -b /absolute/path/to/build/cuPHY"
    exit 2
fi

if [[ ! -d "$CUPHY_EXAMPLES" ]]; then
    echo "ERROR: Examples directory '$CUPHY_EXAMPLES' does not exist."
    echo "Tip: is the build complete? (make sure examples were built)"
    exit 2
fi

export CUDA_VISIBLE_DEVICES=${GPU_ID:-0}
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"

echo "PUSCH_CB_ERROR_CHECK=${PUSCH_CB_ERROR_CHECK}"

echo "RUN_COMPONENT_TESTS=${RUN_COMPONENT_TESTS}"

for selected_component_group in "${COMPONENT_TEST_FILTERS[@]}"; do
    component_group_is_valid=0
    for valid_component_group in "${VALID_COMPONENT_TEST_GROUPS[@]}"; do
        if [ "$selected_component_group" = "$valid_component_group" ]; then
            component_group_is_valid=1
            break
        fi
    done
    if [ $component_group_is_valid -eq 0 ]; then
        echo "invalid value for --component-filter: ${selected_component_group}"
        echo "valid values: ${VALID_COMPONENT_TEST_GROUPS[*]}"
        usage 1
    fi
done

if [ ${#COMPONENT_TEST_FILTERS[@]} -gt 0 ]; then
    echo "COMPONENT_TEST_FILTERS=${COMPONENT_TEST_FILTERS[*]}"
    if [ "$RUN_COMPONENT_TESTS" -ne 1 ]; then
        echo "Enabling component tests because --component-filter was specified"
        RUN_COMPONENT_TESTS=1
    fi
fi

sanitizer_selected=''
sanitizer_idx=0
sanitizer_arg=$RUN_COMPUTE_SANITIZER
if [ $sanitizer_arg -gt 15 ]; then
    usage 1
fi
while [ $sanitizer_arg -ne 0 ]; do
    sanitizer_idx=$((sanitizer_idx + 1))
    if (($sanitizer_arg & 1)); then
        sanitizer_selected=$(echo -n $sanitizer_selected ${sanitizer_tool_options[$sanitizer_idx]})
    fi
    sanitizer_arg=$(($sanitizer_arg >> 1))
done
echo "RUN_COMPUTE_SANITIZER=${RUN_COMPUTE_SANITIZER}, i.e., tools: $sanitizer_selected"

# Python3 with mypy, interrogate, pytest installed required
$PYTHON3 --version

# Validate UNIT_TEST_BLOCK_TO_RUN_FIRST
if [ $UNIT_TEST_BLOCK_TO_RUN_FIRST -lt 0 ] || [ $UNIT_TEST_BLOCK_TO_RUN_FIRST -ge ${#unit_test_blocks[@]} ]; then
    echo "invalid value for UNIT_TEST_BLOCK_TO_RUN_FIRST. Must be between 0 and $((${#unit_test_blocks[@]} - 1))"
    usage 1
fi

# Validate ONLY_BLOCK if specified
if [ -n "$ONLY_BLOCK" ]; then
    if [ $ONLY_BLOCK -lt 0 ] || [ $ONLY_BLOCK -ge ${#unit_test_blocks[@]} ]; then
        echo "invalid value for ONLY_BLOCK. Must be between 0 and $((${#unit_test_blocks[@]} - 1))"
        usage 1
    fi
fi

# If --srs_bfw flag is set, only run SRSBFW tests
if [ $RUN_SRS_BFW_ONLY -eq 1 ]; then
    runSRSBFW
    if [ $? -ne 0 ]; then
        exit 1 # Exit with an error code if runSRSBFW fails
    fi
    exit 0 # Exit with success if runSRSBFW succeeds
fi

# Manipulate unit_test_blocks array based on options
if [ -n "$ONLY_BLOCK" ]; then
    # Run only the specified block
    selected_block="${unit_test_blocks[$ONLY_BLOCK]}"
    unit_test_blocks=("$selected_block")
    echo "Running only test block $ONLY_BLOCK: $selected_block"
elif [ $UNIT_TEST_BLOCK_TO_RUN_FIRST -ne 0 ]; then
    # Reorder array to run specified block first
    first_block="${unit_test_blocks[$UNIT_TEST_BLOCK_TO_RUN_FIRST]}"
    new_blocks=("$first_block")

    # Add remaining blocks (excluding the first block)
    for i in "${!unit_test_blocks[@]}"; do
        if [ $i -ne $UNIT_TEST_BLOCK_TO_RUN_FIRST ]; then
            new_blocks+=("${unit_test_blocks[$i]}")
        fi
    done

    unit_test_blocks=("${new_blocks[@]}")
    echo "Running test block $UNIT_TEST_BLOCK_TO_RUN_FIRST first: $first_block"
fi

if [ ${#COMPONENT_TEST_FILTERS[@]} -gt 0 ]; then
    ensure_component_test_block_is_selected
    echo "Including runComponentTests because --component-filter was specified"
fi

# Run all test blocks in the (possibly modified) array
test_blocks_status=0
for test_block in "${unit_test_blocks[@]}"; do
    # Keep calls unconditional so normal-mode errexit still applies inside blocks.
    "$test_block"
    test_block_status=$?
    if [[ "$test_blocks_status" -eq 0 && "$test_block_status" -ne 0 ]]; then
        test_blocks_status=$test_block_status
    fi
done
exit "$test_blocks_status"
