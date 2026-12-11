#!/bin/bash  -e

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

#--------------------------------------------------------------------
#This script sets cuBB test parameters
#--------------------------------------------------------------------

# Identify SCRIPT_DIR
SCRIPT=$(readlink -f $0)
SCRIPT_DIR=$(dirname $SCRIPT)

# Source the valid patterns file
source "$SCRIPT_DIR/valid_perf_patterns.sh"

cuBB_SDK=$(realpath $SCRIPT_DIR/../..)

CONFIG_DIR=$cuBB_SDK
CONFIG_DIR_SET=false

valid_channels=("PUSCH" "PDSCH" "PDCCH_UL" "PDCCH_DL" "PBCH" "PUCCH" "PRACH" "CSI_RS" "SRS" "BFW_DL" "BFW_UL" "all")
valid_fapi_deadline_groups=("DL_TTI_REQ" "UL_TTI_REQ" "TX_DATA_REQ" "UL_DCI_REQ" "DL_BFW_CVI_REQ" "UL_BFW_CVI_REQ")

show_usage() {
    echo "Script to set cuBB test configurations."
    echo "Usage: $0 <pattern> [options]"
    echo
    echo "Arguments:"
    echo "  pattern_name             Name of the pattern (required)"
    echo "  Please provide one of the following patterns as the argument:"
    echo "  ${valid_perf_patterns[*]}"
    echo
    echo "Options:"
    echo "  --help         , -h         Show this help message and exit"
    echo "  --BFP=N        , -B N       Set BFP type (acceptable values: 9,14 | default: 9)"
    echo "  --compression=N  , -o N      Set compression method (acceptable values: 1 (BFP), 4 (mod compression) | default: 1)"
    echo "  --channels  <channel_names> OR <bit_mask>   Specify participating channels passed to ru_emulator/test_mac (default: all)"
    echo "                                              Please provide one or more of the following channels. Channel names can be separated by ',' or '+'"
    echo "                                              ${valid_channels[*]}"
    echo "                                              Alternatively, one can specify the channel bit-mask as a hex value (eg:0xF) b0:PUSCH,b1:PDSCH,b2:PDCCH_UL,b3:PDCCH_DL,b4:PBCH,b5:PUCCH,b6:PRACH,b7:CSI_RS,b8:SRS,b9:DL_BFW,b10:UL_BFW "
    echo "  --DGL=N        , -d N       Enable (1) or disable (0) device graph launch (default: 1)"
    echo "  --green-ctx=N  , -g N       Enable (1) or disable (0) green-context (default: 0)"
    echo "  --gc-wqs=N                  Enable (1) or disable (0) green context workqueues (default: 1)"
    echo "  --data-lake=N  , -l N       Enable (1) or disable (0) datalake (default: 0)"
    echo "  --dlc-tb=N     , -t N       Enable (1) or disable (0) # Enable/Disable DLC testbench (default: 0)"
    echo "  --gpu-tb=N                  Enable (1) or disable (0) TestMAC GPU_DATA TB path (fapi_tb_loc=3 / pdsch_tb_source=l2_gpu_data; default: 0)"
    echo "  --ehq=N        , -q N       Enable (1) or disable (0) early-HARQ in PUSCH (default: 1)"
    echo "  --log-nic-timings           Enable additional debug logs related to NIC timings (disabled by default)"
    echo "  --ru-worker-tracing         Enable RU C-plane worker tracing logs (disabled by default)"
    echo "  --reduced-logging           Enable reduced logging mode - disables detailed tracing and processing time logs (disabled by default)"
    echo "  --ulpia                     Enable ULPI-A (DMRS-BF-EQ) split PUSCH on the active cells (profile ulpi_64tr_phase4 for mMIMO patterns, else ulpi_4t4r_phase4)"
    echo "  --mlchest                   Enable ML PUSCH channel estimation (disabled by default)"
    echo "  --mlchest-config=FILE       Override the deployment YAML when using --mlchest"
    echo "  --mlbfw                    Enable ML DL BFW (default: disabled)"
    echo "  --mlbfw-config=FILE         Override the deployment YAML when using --mlbfw"
    echo "  --cupti                     Enable CUPTI tracing (disabled by default)"
    echo "  --num-cells=N  , -c N       Set number of cells (default: 20)"
    echo "  --cell-topology=TOPOLOGY    Set per-carrier cell counts for carrier aggregation patterns (for example: 1C_2C). Only needed for 52a/b/c/d patterns."
    echo "  --num-ports=N  , -p N       Set number of NIC ports (default: 1, acceptable values: 1 to 24)"
    echo "  --ru-type=N, --rut=N         Set O-RU type on all cells in cuPHY controller and RU emulator YAML (optional)"
    echo "                              1 = SINGLE_SECT_MODE, 2 = MULTI_SECT_MODE, 3 = OTHER_MODE"
    echo "                              If omitted, existing values in the YAML files are left unchanged"
    echo "  --num-slots=N  , -T N       Set number of test slots (default: 600000)"
    echo "  --STT=N        , -s N       Set schedule total time (default: 455000 for 4T4R and 480000 for MIMO)"
    echo "  --mig-profile=PROFILE       Size the controller for one MIG instance of this profile (e.g. 1g.16gb)"
    echo "  --enable_32dl=N, -e N       Enable (1) or disable (0) enable_32dl (default: 0)"
    echo "  --work-cancel=N, -w N       Set work cancellation mode (0: disable, 1: conditional graph nodes, 2: device graph launch | default: 2)"
    echo "  --dlc-packing=N             Set DL C-plane core packing scheme (0: default, 1: fixed per-cell, 2: dynamic workload-based [not yet supported] | default: 0)"
    echo "  --dlc-core-index=<array>    Set DL C-plane core index per cell for scheme=1 (e.g., --dlc-core-index=[0,1,2] for 3 cells)"
    echo "  --pmu=N        , -m N       Set pmu_metrics mode (0: disabled, 1: general counters (platform agnostic), 2: topdown metrics (Grace only), 3: cache metrics (Grace only) | default: 0)"
    echo "  --force        , -f         Force re-generation of configuration"
    echo "  --cubb-sdk=PATH             Set cuBB SDK path"
    echo "                              Default: auto-detect (../../ from script dir)"
    echo "  --config_dir <path>         Specify the path to the directory containing config files. (default: "\$cuBB_SDK")"
    echo "                              the testBenches scripts will modify configuration files and write output files to this location"
    echo "  --cicd <test_case_string>   Parse a test case string (e.g., F08_6C_79_MODCOMP_STT480000_EH_1P)"
    echo "                              This option is primarily for CI/CD integration and will parse the test case"
    echo "                              string to extract pattern, cells, and other parameters automatically"
    echo "  --fapi-tx-deadline-enable=N Enable (1) or disable (0) FAPI TX deadline in testMAC (default: 0)"
    echo "  --fapi-deadlines=<pairs>    When deadline is enabled, override deadlines (us) for specific groups."
    echo "                              Format: GROUP:value,GROUP:value (e.g. DL_TTI_REQ:530,UL_TTI_REQ:664)."
    echo "                              Valid groups: ${valid_fapi_deadline_groups[*]}. Unspecified groups remain unchanged."
    echo
    echo "Example:"
    echo "  $0 59c --num-cells=20 -B 9 -T 30000 --ehq=0 --channels PUSCH+PDSCH+CSI_RS"
    echo "  $0 59c --fapi-tx-deadline-enable=1 --fapi-deadlines=DL_TTI_REQ:530,UL_TTI_REQ:664"
    echo "  $0 59c --num-cells=20 --ru-type=1"
    echo "  $0 52a --num-cells=8 --cell-topology=4C_4C"
}

# Always select the module explicitly so subsequent non-ML cases cannot inherit ML ChEst.
configure_mlchest() {
    if [[ -n "$MLCHEST_CONFIG" || "$MLCHEST_ENABLED" == 1 ]]; then
        local mlchest_config="${MLCHEST_CONFIG:-$cuBB_SDK/cuPHY/config/ml_chest_config.yaml}"
        if [[ ! -r "$mlchest_config" || ! -f "$mlchest_config" ]]; then
            echo "Error: ML ChEst config is not a readable file: $mlchest_config"
            return 1
        fi
        mlchest_config=$(realpath "$mlchest_config") || return 1
        MLCHEST_CONFIG_PATH="$mlchest_config" yq -i \
            '.cuphydriver_config.puschrx_chest_factory_settings_filename = strenv(MLCHEST_CONFIG_PATH)' "$CUPHY_YAML" || return 1
        echo "Setting ML ChEst configuration to $mlchest_config"
    fi
    yq -i ".cuphydriver_config.ml_chest_enabled = $MLCHEST_ENABLED" "$CUPHY_YAML" || return 1
    echo "Setting ml_chest_enabled to $MLCHEST_ENABLED"
}

# Always select the module explicitly so subsequent non-ML cases cannot inherit ML-BFW.
configure_mlbfw() {
    if [[ "$MLBFW_ENABLED" == 1 ]]; then
        if [[ "$MUMIMO" != ON ]]; then
            echo "Error: --mlbfw requires MUMIMO configuration"
            return 1
        fi
    fi
    if [[ -n "$MLBFW_CONFIG" ]]; then
        local mlbfw_config="$MLBFW_CONFIG"
        if [[ ! -r "$mlbfw_config" || ! -f "$mlbfw_config" ]]; then
            echo "Error: ML BFW config is not a readable file: $mlbfw_config"
            return 1
        fi
        mlbfw_config=$(realpath "$mlbfw_config") || return 1
        MLBFW_CONFIG_PATH="$mlbfw_config" yq -i \
            '.cuphydriver_config.ml_bfw_config_filename = strenv(MLBFW_CONFIG_PATH)' "$CUPHY_YAML" || return 1
        echo "Setting ML DL BFW configuration to $mlbfw_config"
    elif [[ "$MLBFW_ENABLED" == 1 ]]; then
        yq -i '.cuphydriver_config.ml_bfw_config_filename = "cuPHY/config/ml_bfw_config.yaml"' "$CUPHY_YAML" || return 1
    fi
    yq -i ".cuphydriver_config.ml_bfw_enable = $MLBFW_ENABLED" "$CUPHY_YAML" || return 1
    echo "Setting ml_bfw_enable to $MLBFW_ENABLED"
}

# Helper function to compute the number of DLC tasks/cores available
# This mirrors the logic in cuphydriver_api.cpp get_num_dlc_tasks()
# Arguments:
#   $1 - num_workers: number of DL workers from the logical cores config
#   $2 - commViaCpu: 1 if GL4 mode (gpu_init_comms_via_cpu), 0 otherwise
#   $3 - mMIMO_enable: 1 if MIMO enabled, 0 otherwise
# Returns: number of DLC tasks via echo
get_num_dlc_tasks() {
    local num_workers=$1
    local commViaCpu=$2
    local mMIMO_enable=$3

    # Ensure minimum number of workers required
    if [ "$num_workers" -lt 2 ]; then
        echo 0
        return
    fi

    if [ "$commViaCpu" -eq 1 ]; then
        if [ "$mMIMO_enable" -eq 1 ]; then
            if [ "$num_workers" -gt 3 ]; then
                echo $((num_workers - 3))
            else
                echo 1
            fi
        else
            if [ "$num_workers" -gt 2 ]; then
                echo $((num_workers - 2))
            else
                echo 1
            fi
        fi
    elif [ "$mMIMO_enable" -eq 1 ]; then
        if [ "$num_workers" -gt 5 ]; then
            echo $((num_workers - 2))
        else
            echo "$num_workers"
        fi
    else
        echo $((num_workers - 1))
    fi
}

# Helper function to generate DLC core index array for fixed packing scheme
# For every group of 3 cells:
#   - First cell (index 0, 3, 6, ...) gets a dedicated DLC core
#   - Next two cells (indices 1,2 and 4,5 and 7,8, ...) share a DLC core
# This means each group of 3 cells uses 2 DLC cores
# Arguments:
#   $1 - num_cells: total number of cells
#   $2 - num_dlc_cores: total available DLC cores
# Returns: array string like "[0,1,1,2,3,3,4,5,5]" via echo
# Example: 9 cells, 6 DLC cores -> [0,1,1,2,3,3,4,5,5]
generate_dlc_core_index_grouped() {
    local num_cells=$1
    local num_dlc_cores=$2

    # Calculate required cores: each group of 3 cells needs 2 cores
    local num_groups=$(( (num_cells + 2) / 3 ))
    local required_cores=$((num_groups * 2))

    if [ "$num_dlc_cores" -lt "$required_cores" ]; then
        echo "Error: Not enough DLC cores ($num_dlc_cores) for fixed packing scheme with $num_cells cells (need $required_cores cores for $num_groups groups)" >&2
        return 1
    fi

    local result="["

    for ((cell_idx=0; cell_idx<num_cells; cell_idx++)); do
        if [ "$cell_idx" -gt 0 ]; then
            result="${result},"
        fi

        # Determine which group of 3 this cell belongs to
        local group_idx=$((cell_idx / 3))
        local pos_in_group=$((cell_idx % 3))

        if [ "$pos_in_group" -eq 0 ]; then
            # First cell in group gets dedicated core (even core index: 0, 2, 4, ...)
            local core_idx=$((group_idx * 2))
            result="${result}${core_idx}"
        else
            # Second and third cells in group share a core (odd core index: 1, 3, 5, ...)
            local core_idx=$((group_idx * 2 + 1))
            result="${result}${core_idx}"
        fi
    done

    result="${result}]"
    echo "$result"
}

# Default values
NUM_CELLS=20
CELL_TOPOLOGY=""
NUM_PORTS=1
TEST_SLOTS=600000
BFP=9
DEVICE_GRAPH_LAUNCH_ENABLED=1
EARLY_HARQ_ENABLED=1
WORK_CANCEL_MODE=2
USE_GREEN_CONTEXT=0
USE_GC_WQS=1 # Use green contexts work queues (default enabled, but relevant only if USE_GREEN_CONTEXT is set)
STT_DEFAULT=455000
STT=""
LOG_NIC_TIMINGS=false
RU_WORKER_TRACING=false
REDUCED_LOGGING=false
ULPIA_ENABLED=false
MIG_PROFILE=""
MLCHEST_ENABLED=0
MLCHEST_CONFIG=""
MLBFW_ENABLED=0
MLBFW_CONFIG=""
CUPTI_TRACING=false
PMU_METRICS=0
CHANNELS="all"
CHANNELS_dec=0
COMPRESSION=1
DATALAKE=0
DLC_TB_ENABLED=0
GPU_TB_ENABLED=0
ENABLE_32DL=0
DLC_CORE_PACKING_SCHEME=0
DLC_CORE_PACKING_SCHEME_USER_SPECIFIED=false
DLC_CORE_INDEX=""
DLC_CORE_INDEX_USER_SPECIFIED=false
FAPI_TX_DEADLINE_ENABLE=0
FAPI_DEADLINES=""
RU_TYPE=""
# Parse command-line arguments
BFP_EXPLICITLY_SET=false
while [[ $# -gt 0 ]]; do
    case $1 in
        --BFP*|-B)
            BFP_EXPLICITLY_SET=true
            if [[ "$1" == *"="* ]]; then
                # Option with equals sign
                option="${1%%=*}"
                value="${1#*=}"
                if [[ -z "$value" ]]; then
                    echo "Error: Missing value for $option option"
                    exit 1
                fi
            else
                # Option without equals sign
                option="$1"
                if [[ -z "$2" || "$2" == -* ]]; then
                    echo "Error: Missing value for $option option"
                    exit 1
                fi
                value="$2"
                shift
            fi
            BFP="$value"
            shift
            ;;
        --rut=*)
            RU_TYPE="${1#*=}"
            shift
            ;;
        --rut)
            if [[ -z "$2" || "$2" == -* ]]; then
                echo "Error: Missing value for $1 option"
                exit 1
            fi
            RU_TYPE="$2"
            shift 2
            ;;
        --channels*|--DGL*|--dlc-tb*|--gpu-tb*|--ehq*|--green-ctx*|--gc-wqs*|--num-cells*|--cell-topology*|--num-ports*|--num-slots*|--STT*|--work-cancel*|--pmu*|--compression*|--data-lake*|--ru-type*|--mig-profile*)
            if [[ "$1" == *"="* ]]; then
                # Option with equals sign
                option="${1%%=*}"
                value="${1#*=}"
                if [[ -z "$value" ]]; then
                    echo "Error: Missing value for $option option"
                    exit 1
                fi
            else
                # Option without equals sign
                option="$1"
                if [[ -z "$2" || "$2" == -* ]]; then
                    echo "Error: Missing value for $option option"
                    exit 1
                fi
                value="$2"
                shift
            fi
            case $option in
                --channels) CHANNELS="$value" ;;
                --DGL) DEVICE_GRAPH_LAUNCH_ENABLED="$value" ;;
                --dlc-tb) DLC_TB_ENABLED="$value" ;;
                --gpu-tb) GPU_TB_ENABLED="$value" ;;
                --ehq) EARLY_HARQ_ENABLED="$value" ;;
                --green-ctx) USE_GREEN_CONTEXT="$value" ;;
                --gc-wqs) USE_GC_WQS="$value" ;;
                --num-cells) NUM_CELLS="$value" ;;
                --cell-topology) CELL_TOPOLOGY="$value" ;;
                --num-ports) NUM_PORTS="$value" ;;
                --num-slots) TEST_SLOTS="$value" ;;
                --STT) STT="$value" ;;
                --work-cancel) WORK_CANCEL_MODE="$value" ;;
                --pmu) PMU_METRICS="$value" ;;
                --compression) COMPRESSION="$value" ;;
                --data-lake) DATALAKE="$value" ;;
                --ru-type) RU_TYPE="$value" ;;
                --mig-profile) MIG_PROFILE="$value" ;;
                *) echo "Unknown option: $option"; exit 1 ;;
            esac
            shift
            ;;
        --cubb-sdk=*)
          cuBB_SDK="${1#*=}"
          shift
          ;;
        --cubb-sdk)
          if [[ -z "$2" || "$2" == -* ]]; then
            echo "Error: Missing value for $1 option"
            show_usage
            exit 1
          fi
          cuBB_SDK="$2"
          shift 2
          ;;
        --config_dir=*)
          CONFIG_DIR="${1#*=}"
          CONFIG_DIR_SET=true
          shift
          ;;
        --config_dir)
          if [[ -z "$2" || "$2" == -* ]]; then
            echo "Error: Missing value for $1 option"
            show_usage
            exit 1
          fi
          CONFIG_DIR="$2"
          CONFIG_DIR_SET=true
          shift 2
          ;;
        -h|--help)
           show_usage
           exit 0
           ;;
        -d|-g|-q|-c|-p|-T|-s|-w|-m|-o|-l|-t)
            if [[ -z "$2" || "$2" == -* ]]; then
                echo "Error: Missing value for $1 option"
                exit 1
            fi
            case $1 in
                -d) DEVICE_GRAPH_LAUNCH_ENABLED="$2" ;;
                -q) EARLY_HARQ_ENABLED="$2" ;;
                -g) USE_GREEN_CONTEXT="$2" ;;
                -c) NUM_CELLS="$2" ;;
                -p) NUM_PORTS="$2" ;;
                -T) TEST_SLOTS="$2" ;;
                -s) STT="$2" ;;
                -w) WORK_CANCEL_MODE="$2" ;;
                -m) PMU_METRICS="$2" ;;
                -o) COMPRESSION="$2" ;;
                -l) DATALAKE="$2" ;;
                -t) DLC_TB_ENABLED="$2" ;;
            esac
            shift 2
            ;;
        --cicd)
            if [[ -z "$2" || "$2" == -* ]]; then
                echo "Error: Missing value for $1 option"
                exit 1
            fi
            CICD_TEST_CASE=$2
            shift
            ;;
        --log-nic-timings)
            LOG_NIC_TIMINGS=true
            shift
            ;;
        --ru-worker-tracing)
            RU_WORKER_TRACING=true
            shift
            ;;
        --reduced-logging)
            REDUCED_LOGGING=true
            shift
            ;;
        --ulpia)
            ULPIA_ENABLED=true
            shift
            ;;
        --mlchest)
            MLCHEST_ENABLED=1
            shift
            ;;
        --mlchest-config=*)
            MLCHEST_CONFIG="${1#*=}"
            if [[ -z "$MLCHEST_CONFIG" ]]; then
                echo "Error: --mlchest-config requires a filename"
                exit 1
            fi
            shift
            ;;
        --mlbfw)
            MLBFW_ENABLED=1
            shift
            ;;
        --mlbfw-config=*)
            MLBFW_CONFIG="${1#*=}"
            if [[ -z "$MLBFW_CONFIG" ]]; then
                echo "Error: --mlbfw-config requires a filename"
                exit 1
            fi
            shift
            ;;
        --cupti)
            CUPTI_TRACING=true
            shift
            ;;
        --force|-f)
            FORCE=true
            shift
            ;;
        --enable_32dl)
            ENABLE_32DL="$2"
            shift 2
            ;;
        --dlc-packing=*)
            DLC_CORE_PACKING_SCHEME="${1#*=}"
            DLC_CORE_PACKING_SCHEME_USER_SPECIFIED=true
            shift
            ;;
        --dlc-packing)
            if [[ -z "$2" || "$2" == -* ]]; then
                echo "Error: Missing value for $1 option"
                exit 1
            fi
            DLC_CORE_PACKING_SCHEME="$2"
            DLC_CORE_PACKING_SCHEME_USER_SPECIFIED=true
            shift 2
            ;;
        --dlc-core-index=*)
            DLC_CORE_INDEX="${1#*=}"
            DLC_CORE_INDEX_USER_SPECIFIED=true
            shift
            ;;
        --dlc-core-index)
            if [[ -z "$2" || "$2" == -* ]]; then
                echo "Error: Missing value for $1 option"
                exit 1
            fi
            DLC_CORE_INDEX="$2"
            DLC_CORE_INDEX_USER_SPECIFIED=true
            shift 2
            ;;
        --fapi-tx-deadline-enable=*)
            FAPI_TX_DEADLINE_ENABLE="${1#*=}"
            shift
            ;;
        --fapi-tx-deadline-enable)
            if [[ -z "$2" || "$2" == -* ]]; then
                echo "Error: Missing value for $1 option"
                exit 1
            fi
            FAPI_TX_DEADLINE_ENABLE="$2"
            shift 2
            ;;
        --fapi-deadlines=*)
            FAPI_DEADLINES="${1#*=}"
            shift
            ;;
        --fapi-deadlines)
            if [[ -z "$2" || "$2" == -* ]]; then
                echo "Error: Missing value for $1 option"
                exit 1
            fi
            FAPI_DEADLINES="$2"
            shift 2
            ;;
        -*)
            echo "Unknown option: $1"
            exit 1
            ;;
        *)
            # Assume the first non-option argument is the pattern name
            pattern_name=${1,,} # Convert the pattern name to lowercase
            shift
            ;;
    esac
done

if [[ -n "$MLCHEST_CONFIG" && "$MLCHEST_ENABLED" != 1 ]]; then
    echo "Error: --mlchest-config requires --mlchest"
    exit 1
fi
if [[ -n "$MLCHEST_CONFIG" ]]; then
    # Preserve the caller's relative path before multi-L2 setup changes directory.
    MLCHEST_CONFIG=$(realpath -m -- "$MLCHEST_CONFIG") || exit 1
fi

if [[ -n "$MLBFW_CONFIG" && "$MLBFW_ENABLED" != 1 ]]; then
    echo "Error: --mlbfw-config requires --mlbfw"
    exit 1
fi

# Accept only the MIG profiles that have a sizing block near the end of this
# script, and check before any YAML is edited.
case "$MIG_PROFILE" in
    ""|1g.16gb) ;;
    *)
        echo "Error: no controller sizing for MIG profile '$MIG_PROFILE'"
        exit 1
        ;;
esac
if [[ -n "$MLBFW_CONFIG" ]]; then
    # Preserve the caller's relative path before multi-L2 setup changes directory.
    MLBFW_CONFIG=$(realpath -m -- "$MLBFW_CONFIG") || exit 1
fi

# Apply CONFIG_DIR logic after all parsing is complete
if [[ "$CONFIG_DIR_SET" == "false" ]]; then
    CONFIG_DIR="$cuBB_SDK"
fi

# Maximum number of NIC ports (must match MAX_NUM_OF_NIC_PORT_SUPPORTED).
# MGX ARC Pro: up to 3x CX8 NICs × 8 ports/NIC = 24 ports.
MAX_PORTS=24

# Validate NUM_PORTS value
if [ "$NUM_PORTS" -lt 1 ] || [ "$NUM_PORTS" -gt "$MAX_PORTS" ]; then
    echo "Error: NUM_PORTS must be between 1 and $MAX_PORTS (got $NUM_PORTS)."
    exit 1
fi

if [ "$CHANNELS" != "all" ]; then
    if [[ "$CHANNELS" =~ ^0x[0-9A-Fa-f]+$ ]]; then
        echo "Channel list specified as bit mask."
        CHANNELS_dec=$(printf "%d" $CHANNELS)
        if [[ $CHANNELS_dec -gt 2047 ]]; then
            echo "Error: Invalid channel bitmask '$CHANNELS' found in channels. Max value 0x7FF"
            exit 1
        fi
    else
        # Split the string on + and , using parameter expansion
        IFS='+,' read -ra channel_list <<< "$CHANNELS"

        # If channels are separated using , change it to +
        NEW_CHANNELS=""

        # Validate each individual channel name
        for channel in "${channel_list[@]}"; do
            if [[ ! " ${valid_channels[*]} " =~ " $channel " ]]; then
                echo "Error: Invalid channel '$channel' found in channels."
                echo "List of valid channels: ${valid_channels[*]}"
                exit 1
            fi
            if [ -n "$NEW_CHANNELS" ]; then
            NEW_CHANNELS="$NEW_CHANNELS"+"$channel"
            else
            NEW_CHANNELS="$channel"
            fi
        done
        CHANNELS=$NEW_CHANNELS
    fi
fi

if [ -n "$CICD_TEST_CASE" ]; then

    # F08_X_NC[_NC...]_YY_extra
    #     - X  = pattern (0, A, B, C, D, E, F)
    #     - N  = number of cells - can be 2 digits; carrier aggregation patterns (52a/b/c/d) use one N per carrier group
    #     - YY = F08 pattern (e.g. 03, 05, 11, 14, etc.)
    #     - Z  = Compression (e.g. 9, 14 - can be 2 digits) NOTE that this is NOT used here
    #     - extra = stuff like "restart" for test with restarting cells
    #         - "restart" - treat it the same for all parameters we parse
    #         - "BFP9" or "BFP14" - compression bits
    #         - Can be chained together. E.g. _BFP14_restart
    #         - 2P for dual port
    if [[ $CICD_TEST_CASE =~ ^[0-9]+$ ]]; then
        echo "$CICD_TEST_CASE"
        exit 0
    fi

    if [[ "$CICD_TEST_CASE" =~ ^F08_([0ABCDEF])_(.*)$ ]]; then
        f08_pattern="${BASH_REMATCH[1]}"
        remainder="${BASH_REMATCH[2]}"
        cell_topology=""
        num_cells=0

        while [[ "$remainder" =~ ^([0-9]{1,2})C_(.*)$ ]]; do
            group_cells=$((10#${BASH_REMATCH[1]}))
            remainder="${BASH_REMATCH[2]}"
            if [[ -n "$cell_topology" ]]; then
                cell_topology+="_"
            fi
            cell_topology+="${group_cells}C"
            num_cells=$((num_cells + group_cells))
        done

        if [[ -z "$cell_topology" || ! "$remainder" =~ ^([0-9]+[a-z]*)(.*)$ ]]; then
            echo "Error: Invalid CI/CD test case '$CICD_TEST_CASE'"
            exit 1
        fi

        pattern_name="${BASH_REMATCH[1]}"
        extra="${BASH_REMATCH[2]}"
        ehq=0

        # Check if the pattern name is valid
        if [[ ! " ${valid_perf_patterns[*]} " =~ " $pattern_name " ]]; then
            echo "Error: Invalid pattern name '$pattern_name'. Please provide one of the following patterns: ${valid_perf_patterns[*]}"
            exit 1
        fi

        CMD="$pattern_name"
        if [[ "$cell_topology" == *_* ]]; then
            CMD="$CMD --cell-topology=$cell_topology"
        fi

        # Convert the string into an array, split by underscore
        IFS='_' read -ra parts <<< "$extra"

        # Loop over each part and match patterns
        for part in "${parts[@]}"; do
            case "$part" in
                BFP[0-9]*)
                    bfp=${part:3}
                    CMD="$CMD --BFP=$bfp"
                    ;;
                CCDF)
                    ccdf=true
                    ;;
                STT[0-9]*)
                    CMD="$CMD --STT=${part:3}"
                    ;;
                EH)
                    ehq=1
                    ;;
                GC)
                    CMD="$CMD --green-ctx=1"
                    ;;
                GPUTB)
                    CMD="$CMD --gpu-tb=1"
                    ;;
                MLCHEST)
                    CMD="$CMD --mlchest"
                    ;;
                MLBFW)
                    CMD="$CMD --mlbfw"
                    ;;
                DL)
                    CMD="$CMD --data-lake=1"
                    ;;
                [1-9]P|1[0-9]P|2[0-4]P)
                    num_ports=${part%P}
                    ;;
            esac
        done
        #CMD="$CMD --BFP=$bfp"
        if [[ $ehq -eq 0 ]]; then
            CMD="$CMD --ehq=0"
        fi
        CMD="$CMD --num-cells=$num_cells"
        if [[ -v num_ports ]]; then
            CMD="$CMD --num-ports=$num_ports"
        fi

        if [[ " ${mimo_patterns[*]} " =~ " $pattern_name " ]]; then
            # CICD nees to get this information so that we can pass it to setup1_DU.sh script
            # CICD needs to remove this flag before calling test_config.sh
            CMD="$CMD --mumimo=1"
        fi

        echo $CMD
    else
        exit 1
    fi

    exit 0
fi

# Check if the first argument is empty
if [[ -z "${pattern_name}" ]]; then
  echo "Error: pattern argument missing"
  show_usage
  exit 1
fi

# Check if the pattern name is valid
if [[ ! " ${valid_perf_patterns[*]} " =~ " $pattern_name " ]]; then
    echo "Error: Invalid pattern name '$pattern_name'. Please provide one of the following patterns: ${valid_perf_patterns[*]}"
    exit 1
fi

if [[ ! "$NUM_CELLS" =~ ^[1-9][0-9]*$ ]]; then
    echo "Error: --num-cells must be a positive integer. Got: '$NUM_CELLS'"
    exit 1
fi

expected_topology_groups=1
case "$pattern_name" in
    52a|52b|52c)
        expected_topology_groups=2
        ;;
    52d)
        expected_topology_groups=3
        ;;
esac

if [[ -z "$CELL_TOPOLOGY" ]]; then
    if [[ "$expected_topology_groups" -gt 1 ]]; then
        echo "Error: Pattern $pattern_name requires --cell-topology with $expected_topology_groups groups."
        exit 1
    fi
    CELL_TOPOLOGY="${NUM_CELLS}C"
fi

if [[ ! "$CELL_TOPOLOGY" =~ ^[1-9][0-9]*C(_[1-9][0-9]*C)*$ ]]; then
    echo "Error: Invalid cell topology '$CELL_TOPOLOGY'. Expected a value such as 1C_2C."
    exit 1
fi

IFS='_' read -ra topology_groups <<< "$CELL_TOPOLOGY"
if [[ "${#topology_groups[@]}" -ne "$expected_topology_groups" ]]; then
    echo "Error: Pattern $pattern_name requires $expected_topology_groups cell-count group(s), but '$CELL_TOPOLOGY' has ${#topology_groups[@]}."
    exit 1
fi

topology_total=0
for group in "${topology_groups[@]}"; do
    group_cells="${group%C}"
    topology_total=$((topology_total + group_cells))
done

if [[ "$topology_total" -ne "$NUM_CELLS" ]]; then
    echo "Error: Cell topology '$CELL_TOPOLOGY' contains $topology_total total cells, but --num-cells is $NUM_CELLS."
    exit 1
fi

# Variables appended to VARS (in TEST_CONFIG_FILE) by this script
    TEST_VARS="PATTERN PATTERN_MODE CHANNELS NUM_CELLS CELL_TOPOLOGY NUM_PORTS TEST_SLOTS WORK_CANCEL_MODE WC_MODE BFP EARLY_HARQ_ENABLED EHQ_STATUS DEVICE_GRAPH_LAUNCH_ENABLED DGL_STATUS USE_GREEN_CONTEXT USE_GC_WQS GC_STATUS PMU_METRICS STT DLC_TB_ENABLED GPU_TB_ENABLED FAPI_TX_DEADLINE_ENABLE FAPI_DEADLINES RU_TYPE ML2_CELL_MASK0 ML2_CELL_MASK1 ML2_CELL_LIST0 ML2_CELL_LIST1 TESTMAC1_YAML MLBFW_ENABLED TEST_MIG_PROFILE"

TEST_CONFIG_FILE=$CONFIG_DIR/testBenches/phase4_test_scripts/test_config_summary.sh
if [[ ! -f $TEST_CONFIG_FILE ]]; then
    echo "$TEST_CONFIG_FILE is missing. Please run setup1_DU.sh and setup2_RU.sh first"
    exit 1
fi

# Preserve this invocation's selection when reusing a summary from a prior run.
requested_mlbfw_enabled=$MLBFW_ENABLED
source $TEST_CONFIG_FILE
MLBFW_ENABLED=$requested_mlbfw_enabled
if [[ ! -v DU_SETUP_COMPLETE ]] || [[ ! -v RU_SETUP_COMPLETE ]]; then
    echo "Error: Please run setup1_DU.sh and setup2_RU.sh before executing $0."
    exit 1
fi

# Validate required variables for port configuration
for ((p=0; p<NUM_PORTS; p++)); do
    du_mac_var="DU_MAC_ADDRESS_${p}"
    ru_pcie_var="RU_PCIE_${p}"
    if [[ ! -v "$du_mac_var" ]] || [[ ! -v "$ru_pcie_var" ]]; then
        echo "Error: $NUM_PORTS-port configuration requires DU_MAC_ADDRESS_$p and RU_PCIE_$p variables."
        echo "Please ensure setup1_DU.sh and setup2_RU.sh were run with at least $NUM_PORTS interfaces (e.g. --du-eth0..--du-eth$((NUM_PORTS-1)))."
        exit 1
    fi
done

if [[ "$FORCE" != true ]] && [[ -v TEST_CONFIG_DONE ]]; then
    echo "Error: $0 has already been run."
    echo "   use --force to regenerate configs"
    exit 1
fi

if [[ "$FORCE" = true ]]; then
    # remove all TEST_VARS (%% leaves the space before PATTERN; trim it so
    # re-appending below does not accumulate extra spaces across -f runs)
    VARS="${VARS%%PATTERN*}"
    VARS="${VARS%"${VARS##*[![:space:]]}"}"
fi

# GPU index is chosen by setup1_DU.sh (this script also runs on the RU, which
# may have no GPU). DU_GPU_INDEX in the summary is that choice; do not re-query.


#--------------------------------------------------------------
# Additional considerations for some cases
#--------------------------------------------------------------
if [[ "$DATALAKE" -eq 1 ]]; then
    yq -i '.cuphydriver_config.data_core = 30' "$CUPHY_YAML"
    yq -i '.cuphydriver_config.datalake_address = "localhost"' "$CUPHY_YAML"
    yq -i '.cuphydriver_config.datalake_samples = 10000' "$CUPHY_YAML"
elif [[ "$DATALAKE" -eq 0 ]]; then
    yq -i 'del(.cuphydriver_config.data_core)' "$CUPHY_YAML"
    yq -i 'del(.cuphydriver_config.datalake_address)' "$CUPHY_YAML"
    yq -i 'del(.cuphydriver_config.datalake_samples)' "$CUPHY_YAML"
else
    echo "Error: DATALAKE must either be 0 or 1"
    exit 1
fi

if [[ "$pattern_name" == "62c" ]] || [[ "$pattern_name" == "63c" ]]; then
    yq -i '.cuphydriver_config.pusch_aggr_per_ctx = 9' $CUPHY_YAML
    yq -i '.cuphydriver_config.prach_aggr_per_ctx = 4' $CUPHY_YAML
    yq -i '.cuphydriver_config.ul_input_buffer_per_cell = 15' $CUPHY_YAML
    yq -i '.cuphydriver_config.max_harq_pools = 512' $CUPHY_YAML
fi

if [[ "$pattern_name" == "71" ]] || [[ "$pattern_name" == "79a" ]] || [[ "$pattern_name" == "79b" ]] || [[ "$pattern_name" == "81b" ]] || [[ "$pattern_name" == "81d" ]]; then
    yq -i '.cuphydriver_config.pusch_aggr_per_ctx = 4' $CUPHY_YAML
    yq -i '.cuphydriver_config.srs_aggr_per_ctx = 5' $CUPHY_YAML
fi

# Check if pattern is a MIMO case
if [[ " ${mimo_patterns[*]} " =~ " $pattern_name " ]]; then
    if [[ $MUMIMO != "ON" ]]; then
        echo "Error: pattern_name $pattern_name should use MIMO"
        exit 1
    fi

    STT_DEFAULT=480000
fi

# Check if pattern is a DFT-S-OFDM case
if [[ " ${dft_s_ofdm_patterns[*]} " =~ " $pattern_name " ]]; then
    yq -i '.cuphydriver_config.pusch_dftsofdm = 1' $CUPHY_YAML
fi
#--------------------------------------------------------------
# testMAC MIMO configuration
#--------------------------------------------------------------
if [[ "$MUMIMO" == "ON" ]]; then
    yq -i '.indicationPerSlot.srsIndPerSlot = 2' $TESTMAC_YAML
fi

#--------------------------------------------------------------
# testMAC configuration
#--------------------------------------------------------------
if [ -z "$STT" ]; then
    STT="$STT_DEFAULT"
fi
yq -i ".schedule_total_time = $STT" $TESTMAC_YAML
yq -i '.builder_thread_enable = 1' $TESTMAC_YAML
yq -i '.fapi_delay_bit_mask = 0xFF' $TESTMAC_YAML
yq -i ".test_slots = $TEST_SLOTS" $TESTMAC_YAML

#--------------------------------------------------------------
# TestMAC / PHY GPU_DATA TB path (fapi_tb_loc=3)
# offset=-1: immediate cudaMemcpyAsync per staged segment; offset=0: immediate cuMemcpyBatchAsync;
# offset=1..250000: cuMemcpyBatchAsync at SLOT.ind + offset.
# Keep these in sync with test_mac_configs::GPU_TB_* constants.
#--------------------------------------------------------------
# Validate before arithmetic so a non-numeric arg gets a friendly error.
if [[ "$GPU_TB_ENABLED" != "0" && "$GPU_TB_ENABLED" != "1" ]]; then
    echo "Error: --gpu-tb must be either 0 or 1 (got '$GPU_TB_ENABLED')"
    exit 1
fi
# Written onto cuphycontroller pdsch_tb_source on both --gpu-tb=0 and =1 so P4
# does not replace the values comment with a one-shot enable/disable note.
PDSCH_TB_SOURCE_COMMENT='pdsch_tb_source: l1_h2d | l2_gpu_data. l1_h2d: PHY copies TB H2D into pdsch_tb_buffer (default; fapi_tb_loc 0/1/2). l2_gpu_data: L2 stages NVIPC GPU_DATA; PHY skips alloc and H2D (fapi_tb_loc 3)'
GPU_TB_BUF_SIZE=576000   # test_mac_configs::GPU_TB_DEFAULT_BUF_SIZE
GPU_TB_POOL_LEN=50       # test_mac_configs::GPU_TB_POOL_LEN_PER_CELL
GPU_TB_BATCH_OFFSET_NS=200000 # matches test_mac_config.yaml (SLOT.ind + 200 us)
# Do not use yq `// 1`: loc 0 (inline) is falsy and would be rewritten to 1.
FAPI_TB_LOC=$(yq -r '.fapi_tb_loc' "$TESTMAC_YAML")
if [ "$FAPI_TB_LOC" = "null" ] || [ -z "$FAPI_TB_LOC" ]; then
    FAPI_TB_LOC=1
fi
# Survives a later --gpu-tb=0 in a new test_config.sh process (loc is already 3 then).
FAPI_TB_LOC_RESTORE_FILE="${TESTMAC_YAML}.pre_gpu_tb_fapi_tb_loc"
if [ "$GPU_TB_ENABLED" -eq 1 ]; then
    if [[ "$MULTI_L2" == true ]]; then
        echo "Error: --gpu-tb=1 is not supported with --multi-l2 (nvipc_multi_instances.yaml has no gpu_data pool)"
        exit 1
    fi
    if [ "$FAPI_TB_LOC" = "2" ]; then
        echo "Error: --gpu-tb=1 is not supported with fapi_tb_loc=2 (CPU_LARGE)"
        exit 1
    fi
    # Stash 0/1 before forcing 3. Skip if already 3 so a second enable does not stash 3.
    if [ "$FAPI_TB_LOC" != "3" ]; then
        printf '%s\n' "$FAPI_TB_LOC" > "$FAPI_TB_LOC_RESTORE_FILE"
    fi
    yq -i '.fapi_tb_loc = 3' "$TESTMAC_YAML"
    yq -i ".offset_to_start_gpu_batched_copy_ns = ${GPU_TB_BATCH_OFFSET_NS}" "$TESTMAC_YAML"
    # Required by test_mac_configs.cpp when fapi_tb_loc=3 (also set above for all runs).
    yq -i '.builder_thread_enable = 1' "$TESTMAC_YAML"
    yq -i "with(.cuphydriver_config.pdsch_tb_source; . = \"l2_gpu_data\" | . line_comment = \"\" | . head_comment = \"${PDSCH_TB_SOURCE_COMMENT}\")" "$CUPHY_YAML"
    # pool_len is per-cell; phy_mac_transport scales by cell count
    yq -i ".transport.shm_config.mempool_size.gpu_data.buf_size = $GPU_TB_BUF_SIZE" "$L2A_YAML"
    yq -i ".transport.shm_config.mempool_size.gpu_data.pool_len = $GPU_TB_POOL_LEN" "$L2A_YAML"
    # cuda_device_id is written by setup1_DU.sh. Do not change it here.
    echo "GPU_TB enabled: testMAC fapi_tb_loc=3, batched offset=${GPU_TB_BATCH_OFFSET_NS}ns, builder_thread_enable=1; cuphy pdsch_tb_source=l2_gpu_data; L2A gpu_data pool_len=$GPU_TB_POOL_LEN"
else
    # Only reset the GPUTB-coupling keys; leave cuda_device_id / buf_size alone.
    # cuda_device_id is the configured DU GPU index, which may be non-zero.
    # Do not force fapi_tb_loc=1: that would silently drop CPU_LARGE (2) to CPU_DATA.
    # Undo leftover GPU_DATA (3) from a prior --gpu-tb=1 run; leave 0/1/2 unchanged.
    # Prefer the stashed pre-GPU loc (inline 0 vs CPU_DATA 1); default 1 if none.
    if [ "$FAPI_TB_LOC" = "3" ]; then
        RESTORE_LOC=1
        if [ -f "$FAPI_TB_LOC_RESTORE_FILE" ]; then
            read -r RESTORE_LOC < "$FAPI_TB_LOC_RESTORE_FILE" || true
            rm -f "$FAPI_TB_LOC_RESTORE_FILE"
        fi
        case "$RESTORE_LOC" in
            0|1) ;;
            *) RESTORE_LOC=1 ;;
        esac
        yq -i ".fapi_tb_loc = ${RESTORE_LOC}" "$TESTMAC_YAML"
    fi
    yq -i '.offset_to_start_gpu_batched_copy_ns = -1' "$TESTMAC_YAML"
    # Match the non-GPUTB builder setting written above so a prior --gpu-tb=1 edit
    # cannot leave an unexpected builder_thread_enable across runs of this block.
    yq -i '.builder_thread_enable = 1' "$TESTMAC_YAML"
    yq -i "with(.cuphydriver_config.pdsch_tb_source; . = \"l1_h2d\" | . line_comment = \"\" | . head_comment = \"${PDSCH_TB_SOURCE_COMMENT}\")" "$CUPHY_YAML"
    yq -i '.transport.shm_config.mempool_size.gpu_data.pool_len = 0' "$L2A_YAML"
fi

#--------------------------------------------------------------
# FAPI TX deadline configuration (testMAC)
#--------------------------------------------------------------
if [ "$FAPI_TX_DEADLINE_ENABLE" -eq 1 ] || [ "$FAPI_TX_DEADLINE_ENABLE" -eq 0 ]; then
    yq -i ".fapi_tx_deadline_enable = $FAPI_TX_DEADLINE_ENABLE" $TESTMAC_YAML
else
    echo "Error: --fapi-tx-deadline-enable must be 0 or 1"
    exit 1
fi

if [ -n "$FAPI_DEADLINES" ]; then
    # Validate and apply key:value pairs (e.g. DL_TTI_REQ:530,UL_TTI_REQ:664)
    IFS=',' read -ra DEADLINE_PAIRS <<< "$FAPI_DEADLINES"
    for pair in "${DEADLINE_PAIRS[@]}"; do
        [[ -z "$pair" ]] && continue
        if [[ "$pair" =~ ^([^:]+):([0-9]+)$ ]]; then
            group_name="${BASH_REMATCH[1]}"
            deadline_val="${BASH_REMATCH[2]}"
            if [[ ! " ${valid_fapi_deadline_groups[*]} " =~ " $group_name " ]]; then
                echo "Error: Invalid FAPI deadline group '$group_name'. Valid groups: ${valid_fapi_deadline_groups[*]}"
                exit 1
            fi
            # Update only this group's deadline in the YAML list; others remain unchanged
            yq -i "(.fapi_tx_deadline[] | select(.group_id == \"$group_name\")).deadline = $deadline_val" $TESTMAC_YAML
        else
            echo "Error: Invalid fapi-deadlines pair '$pair'. Expected format: GROUP:value (e.g. DL_TTI_REQ:530)"
            exit 1
        fi
    done
    echo "FAPI deadline overrides applied: $FAPI_DEADLINES"
fi

#--------------------------------------------------------------
# cuPHY controller configuration
#--------------------------------------------------------------
# Conformance settings
yq -i '.cuphydriver_config.pusch_tdi = 1' $CUPHY_YAML
yq -i '.cuphydriver_config.pusch_cfo = 1' $CUPHY_YAML
yq -i '.cuphydriver_config.pusch_to = 1' $CUPHY_YAML
yq -i '.cuphydriver_config.puxch_polarDcdrListSz = 8' $CUPHY_YAML

PATTERN_MODE=$(get_pattern_mode "$pattern_name")
if [ "$PATTERN_MODE" == "peak" ]; then
    yq -i '.cuphydriver_config.cells[].pusch_nMaxPrb = 273' $CUPHY_YAML
    echo "pusch_nMaxPrb       : 273"
elif [ "$PATTERN_MODE" == "average" ]; then
    yq -i '.cuphydriver_config.cells[].pusch_nMaxPrb = 136' $CUPHY_YAML
    echo "pusch_nMaxPrb       : 136"
else
    echo "Error: PATTERN must be either 'peak' or 'average'"
    exit 1
fi

if [ "$DEVICE_GRAPH_LAUNCH_ENABLED" -eq 1 ] || [ "$DEVICE_GRAPH_LAUNCH_ENABLED" -eq 0 ]; then
    yq -i ".cuphydriver_config.pusch_deviceGraphLaunchEn = $DEVICE_GRAPH_LAUNCH_ENABLED" $CUPHY_YAML
else
    echo "Error: --DGL|-d must be either 0 or 1"
    exit 1
fi

if [ "$WORK_CANCEL_MODE" -ge 0 ] && [ "$WORK_CANCEL_MODE" -le 2 ]; then
    yq -i ".cuphydriver_config.pusch_workCancelMode = $WORK_CANCEL_MODE" $CUPHY_YAML
else
    echo "Error: --work-cancel|-w must be either 0, 1 or 2"
    exit 1
fi

if [ "$USE_GREEN_CONTEXT" -eq 1 ] || [ "$USE_GREEN_CONTEXT" -eq 0 ]; then
    yq -i ".cuphydriver_config.use_green_contexts = $USE_GREEN_CONTEXT" $CUPHY_YAML
else
    echo "Error: --green-ctx|-g must be either 0 or 1"
    exit 1
fi
if [ "$USE_GC_WQS" -eq 1 ] || [ "$USE_GC_WQS" -eq 0 ]; then
    yq -i ".cuphydriver_config.use_gc_workqueues = $USE_GC_WQS" $CUPHY_YAML
else
    echo "Error: --gc-wqs must be either 0 or 1"
    exit 1
fi
yq -i ".cuphydriver_config.pmu_metrics = $PMU_METRICS" $CUPHY_YAML
# Update number of cells
yq -i ".cuphydriver_config.cell_group_num = $NUM_CELLS" $CUPHY_YAML
# Enable DL core affinity by default
yq -i '.cuphydriver_config.enable_dl_core_affinity = 1' $CUPHY_YAML

# DL C-plane core packing scheme configuration
# For pattern 89, default to fixed per-cell packing scheme if not specified by user
if [ "$pattern_name" == "89" ] && [ "$DLC_CORE_PACKING_SCHEME_USER_SPECIFIED" = false ]; then
    DLC_CORE_PACKING_SCHEME=1
    echo "Pattern 89 detected: defaulting to fixed per-cell DLC packing scheme (--dlc-packing=1)"
fi

if [ "$DLC_CORE_PACKING_SCHEME" -eq 2 ]; then
    echo "Error: dlc_core_packing_scheme=2 (dynamic workload-based) is not yet supported"
    exit 1
fi

if [ "$DLC_CORE_PACKING_SCHEME" -ge 0 ] && [ "$DLC_CORE_PACKING_SCHEME" -le 2 ]; then
    yq -i ".cuphydriver_config.dlc_core_packing_scheme = $DLC_CORE_PACKING_SCHEME" $CUPHY_YAML
else
    echo "Error: --dlc-packing must be 0, 1, or 2"
    exit 1
fi

# Print the first $2 entries of list key $1 in the physical cores YAML, as a flow list.
first_worker_cores() {
    yq -o=json -I=0 ".${1} | to_entries | map(select(.key < ${2})) | map(.value)" "$PHYSICAL_CORES_DU_YAML"
}

# RTX PRO 4500: run with only the UL/DL workers the cell count needs. The cores
# come from physical_cores_du.yaml, written by setup1_DU.sh, so a later run with
# more cells gets the full lists back.
PHYSICAL_CORES_DU_YAML=${CONFIG_DIR}/testBenches/phase4_test_scripts/physical_cores_du.yaml
if echo "$DU_GPU_NAME" | grep -qi 'RTX PRO 4500' &&
    [[ "$CONTROLLER_MODE" != "F08_GL4" && "$MUMIMO" != "ON" && "$DLC_CORE_PACKING_SCHEME" -eq 0 ]]; then
    if [[ -f "$PHYSICAL_CORES_DU_YAML" ]]; then
        ul_full=$(yq '.ul_worker_threads | length' "$PHYSICAL_CORES_DU_YAML")
        dl_full=$(yq '.dl_worker_threads | length' "$PHYSICAL_CORES_DU_YAML")
        if [ "$NUM_CELLS" -le 6 ]; then
            ul_keep=1; dl_keep=1
        elif [ "$NUM_CELLS" -le 9 ]; then
            ul_keep=2; dl_keep=1
        elif [ "$NUM_CELLS" -le 16 ]; then
            ul_keep=2; dl_keep=2
        else
            ul_keep=$ul_full; dl_keep=$dl_full
        fi
        ul_cores=$(first_worker_cores ul_worker_threads "$ul_keep")
        dl_cores=$(first_worker_cores dl_worker_threads "$dl_keep")
        yq -i ".cuphydriver_config.workers_ul = ${ul_cores}" "$CUPHY_YAML"
        yq -i ".cuphydriver_config.workers_dl = ${dl_cores}" "$CUPHY_YAML"
        NUM_DL_WORKERS=$(yq '.cuphydriver_config.workers_dl | length' "$CUPHY_YAML")
        echo "RTX PRO 4500, ${NUM_CELLS} cells: workers_ul=${ul_cores} (of ${ul_full}), workers_dl=${dl_cores} (of ${dl_full})"
    else
        echo "Warning: $PHYSICAL_CORES_DU_YAML not found; keeping the UL/DL worker cores from setup1_DU.sh"
    fi
fi

# Compute the number of DLC tasks/cores available for bound checking and auto-generation
# NUM_DL_WORKERS should already be set by setup1_DU.sh in test_config_summary.sh
echo "NUM_DL_WORKERS (from test_config_summary.sh): $NUM_DL_WORKERS"

# Determine commViaCpu (1 for GL4/SPRK mode, 0 otherwise)
if [[ "$CUPHY_HOST_TYPE" == "_GL4" || "$CUPHY_HOST_TYPE" == "_SPRK" ]]; then
    COMM_VIA_CPU=1
else
    COMM_VIA_CPU=0
fi

# Determine mMIMO_enable (1 if MUMIMO is ON, 0 otherwise)
if [[ "$MUMIMO" == "ON" ]]; then
    MMIMO_ENABLE=1
else
    MMIMO_ENABLE=0
fi

# Calculate the number of DLC tasks available
NUM_DLC_TASKS=$(get_num_dlc_tasks "$NUM_DL_WORKERS" "$COMM_VIA_CPU" "$MMIMO_ENABLE")
echo "DLC tasks available: $NUM_DLC_TASKS (DL workers: $NUM_DL_WORKERS, commViaCpu: $COMM_VIA_CPU, mMIMO: $MMIMO_ENABLE)"

# Set per-cell dlc_core_index when packing scheme is 1 (fixed per-cell)
if [ "$DLC_CORE_PACKING_SCHEME" -eq 1 ]; then
    # Auto-generate dlc-core-index for pattern 89 if not specified by user
    if [ -z "$DLC_CORE_INDEX" ] && [ "$DLC_CORE_INDEX_USER_SPECIFIED" = false ]; then
        if [ "$pattern_name" == "89" ]; then
            # Auto-generate for fixed packing scheme: cells at index 0,3,6,... get dedicated cores
            DLC_CORE_INDEX=$(generate_dlc_core_index_grouped "$NUM_CELLS" "$NUM_DLC_TASKS")
            if [ $? -ne 0 ]; then
                echo "Error: Failed to auto-generate dlc_core_index for fixed packing scheme"
                exit 1
            fi
            echo "Auto-generated dlc_core_index (fixed packing scheme): $DLC_CORE_INDEX"
        else
            echo "Error: --dlc-core-index must be specified when --dlc-packing=1"
            exit 1
        fi
    fi

    # Parse the dlc_core_index array (e.g., [0,1,2])
    # Remove brackets and split by comma
    DLC_CORE_INDEX_CLEAN=$(echo "$DLC_CORE_INDEX" | tr -d '[]' | tr -d ' ')
    IFS=',' read -ra DLC_CORE_INDEX_ARR <<< "$DLC_CORE_INDEX_CLEAN"
    
    if [ "${#DLC_CORE_INDEX_ARR[@]}" -lt "$NUM_CELLS" ]; then
        echo "Error: dlc_core_index array has ${#DLC_CORE_INDEX_ARR[@]} elements but NUM_CELLS is $NUM_CELLS"
        exit 1
    fi

    # Bound checking: ensure all indices are within the available DLC tasks
    if [ "$DLC_CORE_INDEX_USER_SPECIFIED" = true ]; then
        for ((i=0; i<NUM_CELLS; i++)); do
            core_idx=${DLC_CORE_INDEX_ARR[$i]}
            if [ "$core_idx" -ge "$NUM_DLC_TASKS" ]; then
                echo "Error: dlc_core_index[$i]=$core_idx exceeds available DLC tasks ($NUM_DLC_TASKS)"
                echo "  Maximum valid index is $((NUM_DLC_TASKS - 1))"
                exit 1
            fi
            if [ "$core_idx" -lt 0 ]; then
                echo "Error: dlc_core_index[$i]=$core_idx is negative (must be >= 0)"
                exit 1
            fi
        done
        echo "Bound checking passed: all dlc_core_index values are within range [0, $((NUM_DLC_TASKS - 1))]"
    fi
    
    # Set dlc_core_index for each cell
    CELL_COUNT=$(yq '.cuphydriver_config.cells | length' $CUPHY_YAML)
    for ((i=0; i<CELL_COUNT && i<NUM_CELLS; i++)); do
        yq -i ".cuphydriver_config.cells[$i].dlc_core_index = ${DLC_CORE_INDEX_ARR[$i]}" $CUPHY_YAML
    done
    echo "DL C-plane core packing scheme: fixed per-cell"
    echo "  dlc_core_index mapping: ${DLC_CORE_INDEX_ARR[*]}"
else
    echo "DL C-plane core packing scheme: default"
fi

#--------------------------------------------------------------
# cuPHY controller MIMO configuration
#--------------------------------------------------------------
if [[ "$MUMIMO" == "ON" ]]; then
    echo "Setting mtu size to 8192"
    yq -i '.cuphydriver_config.nics[0].mtu = 8192' $CUPHY_YAML
    yq -i '.cuphydriver_config.fix_beta_dl = 0' $CUPHY_YAML
    yq -i '.cuphydriver_config.mMIMO_enable = 1' $CUPHY_YAML
    yq -i '.cuphydriver_config.enable_srs = 1' $CUPHY_YAML
    # Dispatch on controller mode first
    if [[ $CONTROLLER_MODE == "F08_GL4" ]]; then
        # GL4 mode settings
        yq -i '.cuphydriver_config.mps_sm_ul_order = 6' $CUPHY_YAML
        yq -i '.cuphydriver_config.mps_sm_srs = 14' $CUPHY_YAML
        yq -i '.cuphydriver_config.max_harq_pools = 256' $CUPHY_YAML
        yq -i '.cuphydriver_config.total_num_srs_chest_buffers = 3072' $CUPHY_YAML
        yq -i '.cuphydriver_config.ul_input_buffer_per_cell = 5' $CUPHY_YAML
        yq -i '.cuphydriver_config.bfw_c_plane_chaining_mode = 1' $CUPHY_YAML    
        yq -i '.cuphydriver_config.cells[].srs_prb_stride = 273' $CUPHY_YAML
    else
        yq -i ".cuphydriver_config.total_num_srs_chest_buffers = $((1024 * NUM_CELLS))" $CUPHY_YAML
        # CG1 mode settings - dispatch on green context
        yq -i '.cuphydriver_config.mps_sm_ul_order = 10' $CUPHY_YAML
        if [ "$USE_GREEN_CONTEXT" -eq 1 ]; then
            yq -i '.cuphydriver_config.mps_sm_srs = 48' $CUPHY_YAML
        else
            yq -i '.cuphydriver_config.mps_sm_srs = 32' $CUPHY_YAML
        fi
        # Adjust SM provisioning for RTX Pro 4500/6000-class GPUs
        if echo "$DU_GPU_NAME" | grep -qiE 'RTX[^,]*4500|RTX Pro 4500|GB203'; then
            yq -i '.cuphydriver_config.mps_sm_pusch = 40' $CUPHY_YAML
            yq -i '.cuphydriver_config.mps_sm_pdsch = 80' $CUPHY_YAML
        elif echo "$DU_GPU_NAME" | grep -qiE 'NVIDIA RTX PRO 6000|RTX Pro 6000'; then
            yq -i '.cuphydriver_config.mps_sm_pusch = 168' $CUPHY_YAML
            yq -i '.cuphydriver_config.mps_sm_pdsch = 168' $CUPHY_YAML
        fi
    fi
    yq -i '.cuphydriver_config.dlc_bfw_enable_divide_per_cell = 1' $CUPHY_YAML
    yq -i '.cuphydriver_config.ulc_alloc_cplane_bfw_txq = 1' $CUPHY_YAML
    yq -i '.cuphydriver_config.ul_srs_aggr3_task_launch_offset_ns = 500000' $CUPHY_YAML

    # Update eAxC IDs for MIMO
    MIMO_EAXC_IDS="[32512, 32513, 32514, 32515, 32516, 32517, 32518, 32519, 32520, 32521, 32522, 32523, 32524, 32525, 32526, 32527]"
    if [[ "$ENABLE_32DL" -eq 1 ]]; then
        MIMO_EAXC_IDS_PDSCH="[32512, 32513, 32514, 32515, 32516, 32517, 32518, 32519, 32520, 32521, 32522, 32523, 32524, 32525, 32526, 32527, 32528, 32529, 32530, 32531, 32532, 32533, 32534, 32535, 32536, 32537, 32538, 32539, 32540, 32541, 32542, 32543]"
    else
        MIMO_EAXC_IDS_PDSCH="[32512, 32513, 32514, 32515, 32516, 32517, 32518, 32519, 32520, 32521, 32522, 32523, 32524, 32525, 32526, 32527]"
    fi
    yq -i ".cuphydriver_config.cells[].eAxC_id_ssb_pbch = $MIMO_EAXC_IDS" $CUPHY_YAML
    yq -i ".cuphydriver_config.cells[].eAxC_id_pdcch = $MIMO_EAXC_IDS" $CUPHY_YAML
    yq -i ".cuphydriver_config.cells[].eAxC_id_pdsch = $MIMO_EAXC_IDS_PDSCH" $CUPHY_YAML
    yq -i ".cuphydriver_config.cells[].eAxC_id_csirs = $MIMO_EAXC_IDS" $CUPHY_YAML
    yq -i ".cuphydriver_config.cells[].eAxC_id_pusch = $MIMO_EAXC_IDS" $CUPHY_YAML
    yq -i ".cuphydriver_config.cells[].eAxC_id_pucch = $MIMO_EAXC_IDS" $CUPHY_YAML

    SRS_EAXC_IDS="[32576, 32577, 32578, 32579, 32580, 32581, 32582, 32583, 32584, 32585, 32586, 32587, 32588, 32589, 32590, 32591, 32592, 32593, 32594, 32595, 32596, 32597, 32598, 32599, 32600, 32601, 32602, 32603, 32604, 32605, 32606, 32607, 32608, 32609, 32610, 32611, 32612, 32613, 32614, 32615, 32616, 32617, 32618, 32619, 32620, 32621, 32622, 32623, 32624, 32625, 32626, 32627, 32628, 32629, 32630, 32631, 32632, 32633, 32634, 32635, 32636, 32637, 32638, 32639]"
    yq -i ".cuphydriver_config.cells[].eAxC_id_srs = $SRS_EAXC_IDS" $CUPHY_YAML

    PRACH_EAXC_IDS="[32544, 32545, 32546, 32547, 32548, 32549, 32550, 32551, 32552, 32553, 32554, 32555, 32556, 32557, 32558, 32559]"
    yq -i ".cuphydriver_config.cells[].eAxC_id_prach = $PRACH_EAXC_IDS" $CUPHY_YAML

    yq -i '.cuphydriver_config.cells[].T1a_max_cp_ul_ns = 535000' $CUPHY_YAML
    yq -i '.cuphydriver_config.cells[].Ta4_min_ns_srs = 75729' $CUPHY_YAML
    yq -i '.cuphydriver_config.cells[].Ta4_max_ns_srs = 1200014' $CUPHY_YAML
    yq -i 'with(.cuphydriver_config.cells[].Tcp_adv_dl_ns; . = 324000 | . line_comment = "Override to 324000(324us) for M-MIMO 64T64R tests per ORAN IOT Profile-1 Entry1 requirements")' $CUPHY_YAML

#   sed -i "s/dlc_bfw_enable_divide_per_cell: [0-9]\+/dlc_bfw_enable_divide_per_cell: 1/g" $CUPHY_YAML
#   sed -i "s/ulc_bfw_enable_divide_per_cell: [0-9]\+/ulc_bfw_enable_divide_per_cell: 1/g" $CUPHY_YAML
#   sed -i "s/T1a_min_cp_ul_ns: [0-9]\+/T1a_min_cp_ul_ns: 285000/g" $CUPHY_YAML
#   sed -i "s/T1a_min_cp_dl_ns: [0-9]\+/T1a_min_cp_dl_ns: 419000/g" $CUPHY_YAML
#   sed -i "s/T1a_max_cp_dl_ns: [0-9]\+/T1a_max_cp_dl_ns: 669000/g" $CUPHY_YAML
else
    yq -i '.cuphydriver_config.bfw_c_plane_chaining_mode = 0' $CUPHY_YAML
fi

#--------------------------------------------------------------
# l2a MIMO configuration
#--------------------------------------------------------------
if [[ "$MUMIMO" == "ON" ]]; then
    echo "Setting enable_precoding to 0"
    yq -i '.enable_precoding = 0' $L2A_YAML
    echo "Setting l2a_allowed_latency to 200us"
    yq -i '.l2a_allowed_latency = 200000' $L2A_YAML
fi
#--------------------------------------------------------------
# RU emulator configuration
#--------------------------------------------------------------
if [[ -n "$RU_TYPE" ]]; then
    if [[ ! "$RU_TYPE" =~ ^[123]$ ]]; then
        echo "Error: --ru-type / --rut must be 1 (SINGLE_SECT_MODE), 2 (MULTI_SECT_MODE), or 3 (OTHER_MODE)"
        exit 1
    fi
    yq -i ".cuphydriver_config.cells[].ru_type = $RU_TYPE" $CUPHY_YAML
    yq -i ".ru_emulator.cell_configs[].ru_type = $RU_TYPE" $RU_YAML
    echo "ru_type $RU_TYPE applied to all cells (cuPHY controller and RU emulator)"
fi

# ULPI-A (DMRS-BF-EQ) split PUSCH. The profile is named in ulpi_profiles.yaml, which both the
# controller and the RU emulator read; a cell opts in through its ulpi_profile key. Written on
# every run, enabled or not, so a previous --ulpia run cannot leak into this one.
# Reset every cell first, then opt in only the active ones. Enabling ULPI-A on inactive
# cells is not harmless: each one claims the same profile eAxC group and its own RX queue.
yq -i '.cuphydriver_config.cells[].ulpi_profile = "ulpi_disabled"' $CUPHY_YAML
yq -i '.ru_emulator.cell_configs[].ulpi_profile = "ulpi_disabled"' $RU_YAML
# The ULPI-A PUSCH STREAM1 priority is set later, in the RTX Pro 4500 block. Reset it to the
# default here so that a previous --ulpia run cannot leave it in place.
yq -i '.cuphydriver_config.pusch_stream1_priority = -2' "$CUPHY_YAML"
if [[ "$ULPIA_ENABLED" == true ]]; then
    # mMIMO (64TR) patterns use the 64TR profile, every other pattern the 4T4R one.
    if [[ "$MMIMO_ENABLE" -eq 1 ]]; then
        ULPIA_PROFILE="ulpi_64tr_phase4"
    else
        ULPIA_PROFILE="ulpi_4t4r_phase4"
    fi
    for ((ulpia_i = 0; ulpia_i < NUM_CELLS; ulpia_i++)); do
        yq -i ".cuphydriver_config.cells[$ulpia_i].ulpi_profile = \"$ULPIA_PROFILE\"" $CUPHY_YAML
        yq -i ".ru_emulator.cell_configs[$ulpia_i].ulpi_profile = \"$ULPIA_PROFILE\"" $RU_YAML
    done
    echo "ULPI-A enabled ($ULPIA_PROFILE) on the first $NUM_CELLS cell(s) (cuPHY controller and RU emulator)"
fi
# Enable ULPI-A in testMAC
if [[ "$ULPIA_ENABLED" == true ]]; then
    yq -i '.ulpi_a_enable = 1' "$TESTMAC_YAML"
else
    yq -i '.ulpi_a_enable = 0' "$TESTMAC_YAML"
fi
yq -i '.ru_emulator.enable_beam_forming = 1' $RU_YAML
yq -i '.ru_emulator.aerial_fh_split_rx_tx_mempool = 1' $RU_YAML
yq -i '.ru_emulator.oam_cell_ctrl_cmd = 1' $RU_YAML

# Interleave non-mMIMO PRACH with PUSCH/PUCCH by symbol only on CG1 RU hosts;
# elsewhere PRACH follows all PUSCH/PUCCH symbols. Set both ways so a reused
# RU YAML does not keep a stale value.
ru_prach_interleave_ul_tx=0
if [[ "$RU_HOST_TYPE" == "_CG1" ]]; then
    ru_prach_interleave_ul_tx=1
fi
yq -i ".ru_emulator.prach_interleave_ul_tx = $ru_prach_interleave_ul_tx" "$RU_YAML"

# Enable/Disable DLC testbench
if [ "$DLC_TB_ENABLED" -eq 1 ]; then
    yq -i '.ru_emulator.dlc_tb = 1' $RU_YAML
elif [ "$DLC_TB_ENABLED" -eq 0 ]; then
    yq -i '.ru_emulator.dlc_tb = 0' $RU_YAML
else
    echo "Error: --dlc-tb|-t must be either 0 or 1"
    exit 1
fi

if [[ "$MUMIMO" == "ON" ]]; then
    echo "Setting aerial_fh_mtu size to 8192"
    yq -i '.ru_emulator.aerial_fh_mtu = 8192' $RU_YAML
    yq -i '.ru_emulator.enable_mmimo = 1' $RU_YAML
    yq -i '.ru_emulator.fix_beta_dl = 0' $RU_YAML

    yq -i '.ru_emulator.aerial_fh_txq_size = 512' $RU_YAML
    yq -i '.ru_emulator.aerial_fh_rxq_size = 512' $RU_YAML

    EAXC_IDS="[32512, 32513, 32514, 32515, 32516, 32517, 32518, 32519, 32520, 32521, 32522, 32523, 32524, 32525, 32526, 32527]"
    if [[ "$ENABLE_32DL" -eq 1 ]]; then
       EAXC_IDS_PDSCH="[32512, 32513, 32514, 32515, 32516, 32517, 32518, 32519, 32520, 32521, 32522, 32523, 32524, 32525, 32526, 32527, 32528, 32529, 32530, 32531, 32532, 32533, 32534, 32535, 32536, 32537, 32538, 32539, 32540, 32541, 32542, 32543]"
    else
        EAXC_IDS_PDSCH="[32512, 32513, 32514, 32515, 32516, 32517, 32518, 32519, 32520, 32521, 32522, 32523, 32524, 32525, 32526, 32527]"
    fi
    yq -i ".ru_emulator.cell_configs[].eAxC_UL = $EAXC_IDS" $RU_YAML
    yq -i ".ru_emulator.cell_configs[].eAxC_DL = $EAXC_IDS_PDSCH" $RU_YAML

    PRACH_EAXC_IDS="[32544, 32545, 32546, 32547, 32548, 32549, 32550, 32551, 32552, 32553, 32554, 32555, 32556, 32557, 32558, 32559]"
    yq -i ".ru_emulator.cell_configs[].eAxC_prach_list = $PRACH_EAXC_IDS" $RU_YAML

    SRS_EAXC_IDS="[32576, 32577, 32578, 32579, 32580, 32581, 32582, 32583, 32584, 32585, 32586, 32587, 32588, 32589, 32590, 32591, 32592, 32593, 32594, 32595, 32596, 32597, 32598, 32599, 32600, 32601, 32602, 32603, 32604, 32605, 32606, 32607, 32608, 32609, 32610, 32611, 32612, 32613, 32614, 32615, 32616, 32617, 32618, 32619, 32620, 32621, 32622, 32623, 32624, 32625, 32626, 32627, 32628, 32629, 32630, 32631, 32632, 32633, 32634, 32635, 32636, 32637, 32638, 32639]"
    yq -i ".ru_emulator.cell_configs[].eAxC_srs_list = $SRS_EAXC_IDS" $RU_YAML
    yq -i '.ru_emulator.oran_timing_info.ul_u_plane_tx_offset_srs = 521' $RU_YAML #Providing a 400us lead time (see Ta4_max_ns_srs above) for RUE to transmit all the SRS U-Plane packets of a symbol before the end of the Tx window (6C peak workload)
    yq -i '.ru_emulator.oran_timing_info.dl_c_plane_timing_delay = 669' $RU_YAML
    yq -i '.ru_emulator.oran_timing_info.dl_c_plane_window_size = 250' $RU_YAML
    yq -i '.ru_emulator.oran_timing_info.ul_c_plane_timing_delay = 535' $RU_YAML
    yq -i '.ru_emulator.oran_timing_info.ul_c_plane_window_size = 250' $RU_YAML
    yq -i '.ru_emulator.split_srs_txq = 1' $RU_YAML
    yq -i '.ru_emulator.enable_srs_eaxcid_pacing = 1' $RU_YAML
    
    # SRS pacing parameters - pattern-specific configurations
    if [[ "$pattern_name" == "79a" || "$pattern_name" == "79b" ]]; then
        # Pattern 79a/79b: 4 SRS symbols in slot *3, 2 in *4, 2 in *5, 16 eAxC IDs per window
        yq -i '.ru_emulator.srs_pacing_s3_srs_symbols = 4' $RU_YAML
        yq -i '.ru_emulator.srs_pacing_s4_srs_symbols = 2' $RU_YAML
        yq -i '.ru_emulator.srs_pacing_s5_srs_symbols = 2' $RU_YAML
        yq -i '.ru_emulator.srs_pacing_eaxcids_per_tx_window = 16' $RU_YAML
        yq -i '.ru_emulator.srs_pacing_eaxcids_per_symbol = 64' $RU_YAML
    elif [[ "$pattern_name" == "81a" || "$pattern_name" == "81c" ]]; then
        # Pattern 81a/81c: 4 SRS symbols in slot *3, 8 eAxC IDs per window
        yq -i '.ru_emulator.srs_pacing_s3_srs_symbols = 4' $RU_YAML
        yq -i '.ru_emulator.srs_pacing_s4_srs_symbols = 0' $RU_YAML
        yq -i '.ru_emulator.srs_pacing_s5_srs_symbols = 0' $RU_YAML
        yq -i '.ru_emulator.srs_pacing_eaxcids_per_tx_window = 8' $RU_YAML
        yq -i '.ru_emulator.srs_pacing_eaxcids_per_symbol = 64' $RU_YAML
    elif [[ "$pattern_name" == "81b" || "$pattern_name" == "81d" ]]; then
        # Pattern 81b/81d: 2 SRS symbols in slot *3, 1 in *4, 1 in *5, 8 eAxC IDs per window
        yq -i '.ru_emulator.srs_pacing_s3_srs_symbols = 2' $RU_YAML
        yq -i '.ru_emulator.srs_pacing_s4_srs_symbols = 1' $RU_YAML
        yq -i '.ru_emulator.srs_pacing_s5_srs_symbols = 1' $RU_YAML
        yq -i '.ru_emulator.srs_pacing_eaxcids_per_tx_window = 8' $RU_YAML
        yq -i '.ru_emulator.srs_pacing_eaxcids_per_symbol = 64' $RU_YAML
    else
        # Default configuration for other MIMO patterns
        yq -i '.ru_emulator.srs_pacing_s3_srs_symbols = 2' $RU_YAML
        yq -i '.ru_emulator.srs_pacing_s4_srs_symbols = 0' $RU_YAML
        yq -i '.ru_emulator.srs_pacing_s5_srs_symbols = 0' $RU_YAML
        yq -i '.ru_emulator.srs_pacing_eaxcids_per_tx_window = 4' $RU_YAML
        yq -i '.ru_emulator.srs_pacing_eaxcids_per_symbol = 64' $RU_YAML
    fi

    if [[ "$pattern_name" == "89" ]]; then
        yq -i '.ru_emulator.min_ul_cores_per_cell_mmimo = 2' $RU_YAML
    fi
fi

echo "Setting RU emulator network interfaces"

# Set first port values
yq -i ".ru_emulator.nics[0].nic_interface = \"$RU_PCIE_0\"" $RU_YAML
yq -i ".ru_emulator.peers[0].peerethaddr = \"$DU_MAC_ADDRESS_0\"" $RU_YAML

# Resize nics and peers arrays to NUM_PORTS
NIC_COUNT=$(yq '.ru_emulator.nics | length' $RU_YAML)
if [ "$NIC_COUNT" -gt "$NUM_PORTS" ]; then
    echo "Contracting RU emulator nics array from $NIC_COUNT to $NUM_PORTS entries"
    for ((p=NIC_COUNT-1; p>=NUM_PORTS; p--)); do
        yq -i "del(.ru_emulator.nics[$p])" $RU_YAML
    done
elif [ "$NIC_COUNT" -lt "$NUM_PORTS" ]; then
    echo "Expanding RU emulator nics array from $NIC_COUNT to $NUM_PORTS entries"
    for ((p=NIC_COUNT; p<NUM_PORTS; p++)); do
        yq -i ".ru_emulator.nics[$p] = .ru_emulator.nics[0]" $RU_YAML
    done
fi

PEER_COUNT=$(yq '.ru_emulator.peers | length' $RU_YAML)
if [ "$PEER_COUNT" -gt "$NUM_PORTS" ]; then
    echo "Contracting RU emulator peers array from $PEER_COUNT to $NUM_PORTS entries"
    for ((p=PEER_COUNT-1; p>=NUM_PORTS; p--)); do
        yq -i "del(.ru_emulator.peers[$p])" $RU_YAML
    done
elif [ "$PEER_COUNT" -lt "$NUM_PORTS" ]; then
    echo "Expanding RU emulator peers array from $PEER_COUNT to $NUM_PORTS entries"
    for ((p=PEER_COUNT; p<NUM_PORTS; p++)); do
        yq -i ".ru_emulator.peers[$p] = .ru_emulator.peers[0]" $RU_YAML
    done
fi

# Set each port's values
for ((p=0; p<NUM_PORTS; p++)); do
    ru_pcie_var="RU_PCIE_${p}"
    du_mac_var="DU_MAC_ADDRESS_${p}"
    yq -i ".ru_emulator.nics[$p].nic_interface = \"${!ru_pcie_var}\"" $RU_YAML
    yq -i ".ru_emulator.peers[$p].peerethaddr = \"${!du_mac_var}\"" $RU_YAML
done

# Distribute cells across ports: cell i → port (i % NUM_PORTS)
echo "Distributing RU emulator cells across $NUM_PORTS ports (cell i → port i % $NUM_PORTS)"
CELL_COUNT=$(yq '.ru_emulator.cell_configs | length' $RU_YAML)
for ((i=0; i<CELL_COUNT; i++)); do
    port=$((i % NUM_PORTS))
    yq -i ".ru_emulator.cell_configs[$i].peer = $port" $RU_YAML
    yq -i ".ru_emulator.cell_configs[$i].nic = $port" $RU_YAML
done

# Ceil BASE/NUM_PORTS to the next power-of-2, capped at BASE (so 1P is unchanged).
ceil_mbuf_pool_per_port() {
    local base=$1
    local ports=$2
    local size=$((base / ports))
    local pow2=1
    if [ "$size" -lt 1 ]; then
        size=1
    fi
    while [ "$pow2" -lt "$size" ]; do
        pow2=$((pow2 * 2))
    done
    size=$pow2
    if [ "$size" -gt "$base" ]; then
        size=$base
    fi
    echo "$size"
}

# Scale RU FH CPU mbuf pools inversely with port count so total hugepage
# usage stays roughly constant vs each pool's 1-port baseline.
# TX and RX are scaled independently. Persist baselines in
# aerial_fh_cpu_mbuf_pool_{tx,rx}_size_1p_base on first configure so
# --force / reconfigure does not re-scale already-reduced pool sizes.
RU_TX_MBUF_POOL_BASE=$(yq -r '.ru_emulator.aerial_fh_cpu_mbuf_pool_tx_size_1p_base // ""' "$RU_YAML")
if ! [[ "$RU_TX_MBUF_POOL_BASE" =~ ^[1-9][0-9]*$ ]]; then
    RU_TX_MBUF_POOL_BASE=$(yq -r '.ru_emulator.aerial_fh_cpu_mbuf_pool_tx_size // ""' "$RU_YAML")
    if ! [[ "$RU_TX_MBUF_POOL_BASE" =~ ^[1-9][0-9]*$ ]]; then
        echo "Error: RU YAML missing/invalid aerial_fh_cpu_mbuf_pool_tx_size"
        exit 1
    fi
    echo "Capturing RU 1-port TX mbuf pool baseline from YAML: $RU_TX_MBUF_POOL_BASE"
    yq -i ".ru_emulator.aerial_fh_cpu_mbuf_pool_tx_size_1p_base = $RU_TX_MBUF_POOL_BASE" "$RU_YAML"
fi
RU_RX_MBUF_POOL_BASE=$(yq -r '.ru_emulator.aerial_fh_cpu_mbuf_pool_rx_size_1p_base // ""' "$RU_YAML")
if ! [[ "$RU_RX_MBUF_POOL_BASE" =~ ^[1-9][0-9]*$ ]]; then
    RU_RX_MBUF_POOL_BASE=$(yq -r '.ru_emulator.aerial_fh_cpu_mbuf_pool_rx_size // ""' "$RU_YAML")
    if ! [[ "$RU_RX_MBUF_POOL_BASE" =~ ^[1-9][0-9]*$ ]]; then
        echo "Error: RU YAML missing/invalid aerial_fh_cpu_mbuf_pool_rx_size"
        exit 1
    fi
    echo "Capturing RU 1-port RX mbuf pool baseline from YAML: $RU_RX_MBUF_POOL_BASE"
    yq -i ".ru_emulator.aerial_fh_cpu_mbuf_pool_rx_size_1p_base = $RU_RX_MBUF_POOL_BASE" "$RU_YAML"
fi
RU_TX_MBUF_POOL_SIZE=$(ceil_mbuf_pool_per_port "$RU_TX_MBUF_POOL_BASE" "$NUM_PORTS")
RU_RX_MBUF_POOL_SIZE=$(ceil_mbuf_pool_per_port "$RU_RX_MBUF_POOL_BASE" "$NUM_PORTS")
echo "Setting RU aerial_fh_cpu_mbuf_pool_tx_size=$RU_TX_MBUF_POOL_SIZE (1P base=$RU_TX_MBUF_POOL_BASE), rx_size=$RU_RX_MBUF_POOL_SIZE (1P base=$RU_RX_MBUF_POOL_BASE) for $NUM_PORTS port(s)"
yq -i ".ru_emulator.aerial_fh_cpu_mbuf_pool_tx_size = $RU_TX_MBUF_POOL_SIZE" "$RU_YAML"
yq -i ".ru_emulator.aerial_fh_cpu_mbuf_pool_rx_size = $RU_RX_MBUF_POOL_SIZE" "$RU_YAML"

#--------------------------------------------------------------
# cuPHY controller network interface configuration
#--------------------------------------------------------------
echo "Setting cuPHY controller network interface values"

# Set first port NIC interface
yq -i ".cuphydriver_config.nics[0].nic = \"$DU_PCIE_0\"" $CUPHY_YAML

# Resize nics array to NUM_PORTS
NIC_COUNT=$(yq '.cuphydriver_config.nics | length' $CUPHY_YAML)
if [ "$NIC_COUNT" -gt "$NUM_PORTS" ]; then
    echo "Contracting cuPHY controller nics array from $NIC_COUNT to $NUM_PORTS entries"
    for ((p=NIC_COUNT-1; p>=NUM_PORTS; p--)); do
        yq -i "del(.cuphydriver_config.nics[$p])" $CUPHY_YAML
    done
elif [ "$NIC_COUNT" -lt "$NUM_PORTS" ]; then
    echo "Expanding cuPHY controller nics array from $NIC_COUNT to $NUM_PORTS entries"
    for ((p=NIC_COUNT; p<NUM_PORTS; p++)); do
        yq -i ".cuphydriver_config.nics[$p] = .cuphydriver_config.nics[0]" $CUPHY_YAML
    done
fi

# Set each port's NIC interface
for ((p=0; p<NUM_PORTS; p++)); do
    du_pcie_var="DU_PCIE_${p}"
    yq -i ".cuphydriver_config.nics[$p].nic = \"${!du_pcie_var}\"" $CUPHY_YAML
done

# Scale DU FH CPU mbuf pools inversely with port count so total hugepage
# usage stays roughly constant vs the 1-port baseline.
# Persist the baseline in cuphydriver_config.cpu_mbufs_1p_base on first
# configure so --force / reconfigure does not re-scale an already-reduced
# nics[].cpu_mbufs.
DU_MBUF_POOL_BASE=$(yq -r '.cuphydriver_config.cpu_mbufs_1p_base // ""' "$CUPHY_YAML")
if ! [[ "$DU_MBUF_POOL_BASE" =~ ^[1-9][0-9]*$ ]]; then
    DU_MBUF_POOL_BASE=$(yq -r '.cuphydriver_config.nics[0].cpu_mbufs // ""' "$CUPHY_YAML")
    if ! [[ "$DU_MBUF_POOL_BASE" =~ ^[1-9][0-9]*$ ]]; then
        echo "Error: DU YAML missing/invalid cuphydriver_config.nics[0].cpu_mbufs"
        exit 1
    fi
    echo "Capturing DU 1-port mbuf pool baseline from YAML: $DU_MBUF_POOL_BASE"
    yq -i ".cuphydriver_config.cpu_mbufs_1p_base = $DU_MBUF_POOL_BASE" "$CUPHY_YAML"
fi
DU_MBUF_POOL_SIZE=$(ceil_mbuf_pool_per_port "$DU_MBUF_POOL_BASE" "$NUM_PORTS")
echo "Setting DU cuphydriver_config.nics[].cpu_mbufs to $DU_MBUF_POOL_SIZE for $NUM_PORTS port(s) (1P base=$DU_MBUF_POOL_BASE)"
for ((p=0; p<NUM_PORTS; p++)); do
    yq -i ".cuphydriver_config.nics[$p].cpu_mbufs = $DU_MBUF_POOL_SIZE" "$CUPHY_YAML"
done

# Distribute cells across ports: cell i → port (i % NUM_PORTS)
echo "Distributing cuPHY controller cells across $NUM_PORTS ports (cell i → port i % $NUM_PORTS)"
CELL_COUNT=$(yq '.cuphydriver_config.cells | length' $CUPHY_YAML)
for ((i=0; i<CELL_COUNT; i++)); do
    port=$((i % NUM_PORTS))
    du_pcie_var="DU_PCIE_${port}"
    du_mac_var="DU_MAC_ADDRESS_${port}"
    yq -i ".cuphydriver_config.cells[$i].nic = \"${!du_pcie_var}\"" $CUPHY_YAML
    yq -i ".cuphydriver_config.cells[$i].src_mac_addr = \"${!du_mac_var}\"" $CUPHY_YAML
done

#--------------------------------------------------------------
# Setting time window to accept packets on DU
#--------------------------------------------------------------
# transfer window can be anywhere between T0+50us to T0+331us, for perf tests reduce this time window
if [[ $CUPHY_HOST_TYPE == "_CG1" || $CUPHY_HOST_TYPE == "_GL4" || $CUPHY_HOST_TYPE == "_SPRK" || $CUPHY_HOST_TYPE == "_MGX1" ]];then
    # 51 us transfer window on GH, T0+331-51->ul_u_plane_tx_offset = 280
    echo "Setting ul_u_plane_tx_offset to 280"
    yq -i '.ru_emulator.oran_timing_info.ul_u_plane_tx_offset = 280' $RU_YAML
else
    # 100 us transfer window on ROYB, T0+331-100->ul_u_plane_tx_offset = 231
    echo "Setting ul_u_plane_tx_offset to 231"
    yq -i '.ru_emulator.oran_timing_info.ul_u_plane_tx_offset = 231' $RU_YAML
fi


#--------------------------------------------------------------
# Logging configuration
#--------------------------------------------------------------
yq -i '.cuphydriver_config.ul_order_timeout_log_interval_ns = 0' $CUPHY_YAML
yq -i '.cuphydriver_config.ul_order_timeout_gpu_log_enable = 1' $CUPHY_YAML
yq -i '.nvlog.nvlog_tags[] |= select(.* == "DRV.UL_PACKET_SUMMARY") .shm_level = 5' $NVLOG_YAML
yq -i '.nvlog.nvlog_tags[] |= select(.* == "DRV.SRS_PACKET_SUMMARY") .shm_level = 5' $NVLOG_YAML

# Suppress per-packet late UL TX INFO logs on RTX PRO 6000; keep aggregate counters.
# Restore the default on other GPUs when reusing a previously generated YAML.
ru_ul_late_tx_log_level=5
if echo "$DU_GPU_NAME" | grep -qiE 'NVIDIA RTX PRO 6000|RTX Pro 6000'; then
    ru_ul_late_tx_log_level=4
fi
yq -i ".nvlog.nvlog_tags[] |= select(.* == \"RU.UL_LATE_TX\") .shm_level = $ru_ul_late_tx_log_level" "$NVLOG_YAML"

# Enable detailed tracing and processing time logs unless reduced-logging mode is enabled
if [ "$REDUCED_LOGGING" != true ]; then
    yq -i '.cuphydriver_config.enable_cpu_task_tracing = 1' $CUPHY_YAML
    yq -i '.cuphydriver_config.enable_compression_tracing = 1' $CUPHY_YAML
    yq -i '.cuphydriver_config.enable_prepare_tracing = 1' $CUPHY_YAML
    yq -i '.nvlog.nvlog_tags[] |= select(.* == "L2A.PROCESSING_TIMES") .shm_level = 5' $NVLOG_YAML
    yq -i '.nvlog.nvlog_tags[] |= select(.* == "MAC.PROCESSING_TIMES") .shm_level = 5' $NVLOG_YAML
    yq -i '.nvlog.nvlog_tags[] |= select(.* == "L2A.TICK_TIMES") .shm_level = 5' $NVLOG_YAML
    yq -i '.nvlog.nvlog_tags[] |= select(.* == "DRV.MAP_DL") .shm_level = 5' $NVLOG_YAML
    yq -i '.nvlog.nvlog_tags[] |= select(.* == "DRV.MAP_UL") .shm_level = 5' $NVLOG_YAML
    yq -i '.nvlog.nvlog_tags[] |= select(.* == "DRV.FUNC_DL") .shm_level = 5' $NVLOG_YAML
    yq -i '.nvlog.nvlog_tags[] |= select(.* == "DRV.FUNC_UL") .shm_level = 5' $NVLOG_YAML
else
    echo "Reduced logging mode enabled - skipping detailed tracing and processing time logs"
fi

# Enable CUPTI tracing if requested
if [ "$CUPTI_TRACING" = true ]; then
    echo "Enabling CUPTI tracing"
    yq -i '.cuphydriver_config.cupti_enable_tracing = 1' $CUPHY_YAML
fi

#Logging/cuphy settings for latency summary
#ToDo may be add an option to disable extended logging?
if [ "$LOG_NIC_TIMINGS" = true ]; then

    echo "Enabled extended logging for latency summary"
    yq -i '.nvlog.nvlog_tags[] |= select(.* == "DRV.SYMBOL_TIMINGS") .shm_level = 5' $NVLOG_YAML
    yq -i '.nvlog.nvlog_tags[] |= select(.* == "DRV.SYMBOL_TIMINGS_SRS") .shm_level = 5' $NVLOG_YAML

    yq -i '.nvlog.nvlog_tags[] |= select(.* == "DRV.PACKET_TIMINGS") .shm_level = 5' $NVLOG_YAML
    yq -i '.nvlog.nvlog_tags[] |= select(.* == "DRV.PACKET_TIMINGS_SRS") .shm_level = 5' $NVLOG_YAML

    yq -i '.nvlog.nvlog_tags[] |= select(.* == "RU.SYMBOL_TIMINGS") .shm_level = 5' $NVLOG_YAML
    yq -i '.nvlog.nvlog_tags[] |= select(.* == "FH.TX_TIMINGS") .shm_level = 5' $NVLOG_YAML
    yq -i '.nvlog.nvlog_tags[] |= select(.* == "RU.TX_TIMINGS_SUM") .shm_level = 5' $NVLOG_YAML

    yq -i '.cuphydriver_config.ul_rx_pkt_tracing_level = 1' $CUPHY_YAML
    yq -i '.cuphydriver_config.ul_rx_pkt_tracing_level_srs = 1' $CUPHY_YAML
    
fi

#Logging settings for RU C-plane worker tracing
if [ "$RU_WORKER_TRACING" = true ]; then

    echo "Enabled RU C-plane worker tracing logs"
    yq -i '.nvlog.nvlog_tags[] |= select(.* == "RU.CP_WORKER_TRACING") .shm_level = 5' $NVLOG_YAML

    yq -i '.ru_emulator.enable_cplane_worker_tracing = 1' $RU_YAML
    
fi

#--------------------------------------------------------------
# early-HARQ related changes
#--------------------------------------------------------------
if [ "$EARLY_HARQ_ENABLED" -eq 1 ]; then
    yq -i '.indicationPerSlot.uciIndPerSlot = 2' $TESTMAC_YAML
elif [ "$EARLY_HARQ_ENABLED" -eq 0 ]; then
    # For non-early-HARQ
    yq -i '.indicationPerSlot.uciIndPerSlot = 0' $TESTMAC_YAML
else
    echo "Error: --ehq|-q must be either 0 or 1"
    exit 1
fi

#--------------------------------------------------------------
# BFP and compression method related changes
#--------------------------------------------------------------
if [ "$BFP_EXPLICITLY_SET" = true ] && [ "$COMPRESSION" != "1" ]; then
    echo "Warning: BFP value is set but compression method is not set to BFP (1). This may lead to unexpected behavior."
fi

if [ "$COMPRESSION" -eq 1 ] || [ "$COMPRESSION" -eq 4 ]; then
    if [ "$COMPRESSION" -eq 1 ]; then
        # For BFP compression method
        if [ "$BFP" -eq 9 ] || [ "$BFP" -eq 14 ]; then
            yq -i "with(.cuphydriver_config.cells[].dl_iq_data_fmt; .comp_meth = 1 | .bit_width = $BFP)" $CUPHY_YAML
            yq -i "with(.cuphydriver_config.cells[].ul_iq_data_fmt; .comp_meth = 1 | .bit_width = $BFP)" $CUPHY_YAML
            yq -i "with(.ru_emulator.cell_configs[].dl_iq_data_fmt; .comp_meth = 1 | .bit_width = $BFP)" $RU_YAML
            yq -i "with(.ru_emulator.cell_configs[].ul_iq_data_fmt; .comp_meth = 1 | .bit_width = $BFP)" $RU_YAML
        else
            echo "Error: BFP must be either 9 or 14"
            exit 1
        fi
    else
        # For mod compression method
        yq -i "with(.cuphydriver_config.cells[].dl_iq_data_fmt; .comp_meth = 4 | .bit_width = 9)" $CUPHY_YAML
        yq -i "with(.ru_emulator.cell_configs[].dl_iq_data_fmt; .comp_meth = 4 | .bit_width = 9)" $RU_YAML

        yq -i ".cuphydriver_config.bfw_beta_prescaler = 16384" $CUPHY_YAML
    fi
else
    echo "Error: Compression method must be either 1 (BFP) or 4 (mod compression)"
    exit 1
fi

if [[ $CONTROLLER_MODE == "F08_GL4" ]];then
    yq -i '.cuphydriver_config.gpu_init_comms_via_cpu = 1' $CUPHY_YAML
    echo "Setting gpu_init_comms_via_cpu to 1"
fi

#==============================================================
# Multi-L2 Configuration
#==============================================================
if [[ "$MULTI_L2" == true ]]; then
    # Create second testMAC config file
    TESTMAC1_YAML=${CONFIG_DIR}/cuPHY-CP/testMAC/testMAC/test_mac_config_1.yaml
    cp "$TESTMAC_YAML" "$TESTMAC1_YAML"

    # Configure nvipc_config_file in L2A_YAML to use nvipc_multi_instances.yaml
    MULTI_NVIPC_YAML=${CONFIG_DIR}/cuPHY-CP/cuphycontroller/config/nvipc_multi_instances.yaml
    if [[ ! -f "$MULTI_NVIPC_YAML" ]]; then
        echo "Error: $MULTI_NVIPC_YAML not found"
        exit 1
    fi

    yq -i '.nvipc_config_file = "nvipc_multi_instances.yaml"' "$L2A_YAML"

    # Calculate cell masks and lists for splitting cells between two instances
    half_cell_num=$(((NUM_CELLS+1)/2))
    cell_mask0=0
    cell_mask1=0
    cell_list0=""
    cell_list1=""

    # Build cell_mask0 and cell_list0 for first half of cells
    for cell_id in $(seq 0 $(($half_cell_num-1))); do
        bit=$((2 ** $cell_id))
        cell_mask0=$(($cell_mask0 | $bit))
        if [ "$cell_list0" != "" ]; then
            cell_list0="${cell_list0}, "
        fi
        cell_list0="${cell_list0}$cell_id"
        # echo "cell_id=${cell_id} half_cell_num=$half_cell_num cell_list0=$cell_list0"
    done

    # Build cell_mask1 and cell_list1 for second half of cells
    for cell_id in $(seq $half_cell_num $(($NUM_CELLS-1))); do
        bit=$((2 ** $cell_id))
        cell_mask1=$(($cell_mask1 | $bit))
        if [ "$cell_list1" != "" ]; then
            cell_list1="${cell_list1}, "
        fi
        cell_list1="${cell_list1}$cell_id"
    done

    # Format as hex
    printf -v ML2_CELL_MASK0 "0x%02X" $cell_mask0
    printf -v ML2_CELL_MASK1 "0x%02X" $cell_mask1
    ML2_CELL_LIST0="[$cell_list0]"
    ML2_CELL_LIST1="[$cell_list1]"

    echo "Multi-L2 cell configuration:"
    echo "  First instance:  cell_mask=$ML2_CELL_MASK0 cell_list=$ML2_CELL_LIST0"
    echo "  Second instance: cell_mask=$ML2_CELL_MASK1 cell_list=$ML2_CELL_LIST1"

    # Update nvipc_multi_instances.yaml with cell lists
    yq -i ".transport[0].phy_cells = $ML2_CELL_LIST0" "$MULTI_NVIPC_YAML" 2>/dev/null || echo "Warning: Failed to update transport 0 phy_cells"
    yq -i ".transport[1].phy_cells = $ML2_CELL_LIST1" "$MULTI_NVIPC_YAML" 2>/dev/null || echo "Warning: Failed to update transport 1 phy_cells"

    # Configure second testMAC instance
    yq -i '.transport.shm_config.prefix = "nvipc1"' "$TESTMAC1_YAML"
    yq -i '.log_name = "testmac1.log"' "$TESTMAC1_YAML"
    yq -i '.oam_server_addr = "0.0.0.0:50053"' "$TESTMAC1_YAML"

    cd $cuBB_SDK/cubb_scripts/autoconfig/l1_core_config
    PHYSICAL_CORES_YAML=${CONFIG_DIR}/testBenches/phase4_test_scripts/physical_cores_du.yaml

    # Auto-assign CPU cores for second testMAC instance
    python3 auto_override_yaml_cores.py "$PHYSICAL_CORES_YAML" -1 "$TESTMAC1_YAML"
    python3 auto_override_yaml_cores.py "$PHYSICAL_CORES_YAML" -m "$MULTI_NVIPC_YAML"

    second_half_cell_num=$((NUM_CELLS-half_cell_num))
    echo "Configured Multi-L2 test with ${half_cell_num} + ${second_half_cell_num} = ${NUM_CELLS} cells"
else
    ML2_CELL_MASK0=""
    ML2_CELL_MASK1=""
    ML2_CELL_LIST0=""
    ML2_CELL_LIST1=""
    TESTMAC1_YAML=""
    yq -i '.nvipc_config_file = "null"' "$L2A_YAML"
    echo "Configured Single-L2 test with total ${NUM_CELLS} cells"
fi

if [ "$WORK_CANCEL_MODE" -eq 2 ]; then
    WC_MODE="enabled using device graphs"
elif [ "$WORK_CANCEL_MODE" -eq 1 ]; then
    WC_MODE="enabled using conditional nodes"
else
    WC_MODE="disabled"
fi

if [ "$EARLY_HARQ_ENABLED" -eq 1 ]; then
    EHQ_STATUS=enabled
else
    EHQ_STATUS=disabled
fi

if [ "$DEVICE_GRAPH_LAUNCH_ENABLED" -eq 1 ]; then
    DGL_STATUS=enabled
else
    DGL_STATUS=disabled
fi

if [ "$USE_GREEN_CONTEXT" -eq 1 ]; then
    GC_STATUS=enabled
else
    GC_STATUS=disabled
fi

# TB copy pacing is off by default (the keys are absent from the controller
# YAMLs). Reset it here so a YAML generated earlier for an RTX Pro 6000 run does
# not keep pacing on for another GPU or config; the RTX Pro 6000 branch below
# enables it again.
for pace_key in pusch_tb_d2h_pace_chunk_kb pusch_tb_d2h_pace_gap_us \
                pdsch_tb_h2d_pace_chunk_kb pdsch_tb_h2d_pace_gap_us pdsch_tb_h2d_pace_slot_mask; do
    yq -i ".cuphydriver_config.${pace_key} = 0" "$CUPHY_YAML"
done

#
# Final GPU-based SM cap to handle RTX Pro 4500/6000-class GPUs.
# This override is applied at the end to ensure it takes effect regardless of earlier branches.
#
if [[ "$CONTROLLER_MODE" != "F08_GL4" ]]; then
    if echo "$DU_GPU_NAME" | grep -qiE 'NVIDIA RTX PRO 4500|RTX[^,]*4500|GB203'; then
        echo "Detected GPU '$DU_GPU_NAME' → applying RTX Pro 4500 SM and YAML overrides"
	    if [[ "$MUMIMO" == "ON" ]]; then
            yq -i '.cuphydriver_config.mps_sm_pusch = 40' "$CUPHY_YAML"
            yq -i '.cuphydriver_config.mps_sm_pdsch = 82' "$CUPHY_YAML"
            # MGX Arc Pro RAN GPU is RTX PRO 4500 (~32 GiB). mMIMO BFW is ~3.6 GiB/cell;
            # each NIC maps a 1 GiB DOCA GPU TX ring, so multi-port adds +1 GiB/NIC vs 1P
            # and can OOM on the last cell's PDSCH (F08_3C_79_2P on MGX1). Only trim
            # when NUM_PORTS>1; 1P keeps the default 512 HARQ pools.
            if [ "$NUM_PORTS" -gt 1 ]; then
                echo "RTX Pro 4500 mMIMO ${NUM_PORTS}P: max_harq_pools=256, ul_input_buffer_per_cell=5"
                yq -i '.cuphydriver_config.max_harq_pools = 256' "$CUPHY_YAML"
                yq -i '.cuphydriver_config.ul_input_buffer_per_cell = 5' "$CUPHY_YAML"
            else
                # Explicitly restore defaults so a prior 2P run's YAML edit does not stick.
                yq -i '.cuphydriver_config.max_harq_pools = 512' "$CUPHY_YAML"
                yq -i '.cuphydriver_config.ul_input_buffer_per_cell = 10' "$CUPHY_YAML"
            fi
	    else
            yq -i '.cuphydriver_config.mps_sm_pusch = 80' "$CUPHY_YAML"
            yq -i '.cuphydriver_config.mps_sm_pucch = 10' "$CUPHY_YAML"
            yq -i '.cuphydriver_config.mps_sm_prach = 8' "$CUPHY_YAML"
            yq -i '.cuphydriver_config.mps_sm_pdsch = 66' "$CUPHY_YAML"
            yq -i '.cuphydriver_config.mps_sm_pdcch = 8' "$CUPHY_YAML"
            yq -i '.cuphydriver_config.mps_sm_pbch = 8' "$CUPHY_YAML"
            yq -i '.cuphydriver_config.mps_sm_gpu_comms = 16' "$CUPHY_YAML"
            yq -i '.cuphydriver_config.split_ul_cuda_streams = 1' "$CUPHY_YAML"
            # ULPI-A: run the STREAM1 PUSCH slots (slot % 10 in {3, 4}) above the other PUSCH slots.
            # DL (-4) stays higher. Without --ulpia the default (-2) applies.
            if [[ "$ULPIA_ENABLED" == true ]]; then
                yq -i '.cuphydriver_config.pusch_stream1_priority = -3' "$CUPHY_YAML"
                # ULPI-A: 24 SMs for GPU_COMM. With 16-22 the DL pre-prepare kernel can wait
                # 200-400 us for SMs and the DL U-plane is late. With 24 no such stall was seen.
                yq -i '.cuphydriver_config.mps_sm_gpu_comms = 24' "$CUPHY_YAML"
            fi
            # Restore defaults after a prior mMIMO 2P edit of the shared CUPHY_YAML.
            yq -i '.cuphydriver_config.max_harq_pools = 512' "$CUPHY_YAML"
            yq -i '.cuphydriver_config.ul_input_buffer_per_cell = 10' "$CUPHY_YAML"
	    fi
        yq -i '.cuphydriver_config.mps_sm_srs = 16' "$CUPHY_YAML"
        yq -i '.cuphydriver_config.enable_dl_core_affinity = 0' "$CUPHY_YAML"
    elif echo "$DU_GPU_NAME" | grep -qiE 'NVIDIA RTX PRO 6000|RTX Pro 6000'; then
        echo "Detected GPU '$DU_GPU_NAME' → applying RTX Pro 6000 SM and YAML overrides"
        yq -i '.cuphydriver_config.mps_sm_pusch = 168' "$CUPHY_YAML"
        yq -i '.cuphydriver_config.mps_sm_pucch = 23' "$CUPHY_YAML"
        yq -i '.cuphydriver_config.mps_sm_prach = 12' "$CUPHY_YAML"
        yq -i '.cuphydriver_config.mps_sm_ul_order = 30' "$CUPHY_YAML"
        yq -i '.cuphydriver_config.mps_sm_pdsch = 168' "$CUPHY_YAML"
        yq -i '.cuphydriver_config.mps_sm_pdcch = 18' "$CUPHY_YAML"
        yq -i '.cuphydriver_config.mps_sm_pbch = 18' "$CUPHY_YAML"
        yq -i '.cuphydriver_config.mps_sm_gpu_comms = 37' "$CUPHY_YAML"
        if [[ "$MUMIMO" != "ON" ]]; then
            yq -i '.cuphydriver_config.split_ul_cuda_streams = 1' "$CUPHY_YAML"
            yq -i '.cuphydriver_config.split_pucch_cuda_streams = 1' "$CUPHY_YAML"
            # ULPI-A: run the STREAM1 PUSCH slots (slot % 10 in {3, 4}) above the other PUSCH
            # slots, as on RTX Pro 4500. Slot *4's PUSCH runs while slot *5's PUSCH setup and
            # ULPI-A order kernel are on the GPU; at equal priority (-2) its GPU run is ~250 us
            # longer than slot *5's for the same workload. DL (-4) stays higher.
            if [[ "$ULPIA_ENABLED" == true ]]; then
                yq -i '.cuphydriver_config.pusch_stream1_priority = -3' "$CUPHY_YAML"
            fi
        fi
        yq -i '.cuphydriver_config.mps_sm_srs = 16' "$CUPHY_YAML"
        yq -i '.cuphydriver_config.max_harq_pools = 512' "$CUPHY_YAML"
        yq -i '.cuphydriver_config.enable_dl_core_affinity = 0' "$CUPHY_YAML"
        yq -i '.cuphydriver_config.cplane_processing_dl_batch_size = 7' "$CUPHY_YAML"
        # Pace the bulk TB copies that share the GPU PCIe link with the NIC's DL
        # U-plane reads (tuned for pattern 103 at 32 cells):
        # - PUSCH TB D2H: paced in every UL slot. It runs only after PUSCH
        #   completes, which lands in the DL egress of the slots that follow.
        # - PDSCH TB H2D: paced only for slot % 10 == 8 (bit 8). That copy is
        #   submitted early (preponed) and overlaps slot % 10 == 7 egress; the
        #   other DL slots' copies do not overlap a heavy burst. The mask depends
        #   on how early the H2D is submitted and on the pattern, so revisit it
        #   if either changes.
        # - ULPI-A: PUSCH completes later (ULPI-A U-plane arrives ~T0+1190 us), so the
        #   paced D2H sits on the t0_to_pusch_completion critical path; 256 KiB chunks
        #   add ~8 x 10 us of gaps per slot. 1 MiB chunks (~2 gaps at 32 cells) close
        #   slot *4 PUSCH timing while keeping DL U-plane on time.
        if [[ "$ULPIA_ENABLED" == true ]]; then
            yq -i '.cuphydriver_config.pusch_tb_d2h_pace_chunk_kb = 1024' "$CUPHY_YAML"
        else
            yq -i '.cuphydriver_config.pusch_tb_d2h_pace_chunk_kb = 256' "$CUPHY_YAML"
        fi
        yq -i '.cuphydriver_config.pusch_tb_d2h_pace_gap_us = 10' "$CUPHY_YAML"
        yq -i '.cuphydriver_config.pdsch_tb_h2d_pace_chunk_kb = 1024' "$CUPHY_YAML"
        yq -i '.cuphydriver_config.pdsch_tb_h2d_pace_gap_us = 5' "$CUPHY_YAML"
        yq -i '.cuphydriver_config.pdsch_tb_h2d_pace_slot_mask = 0x100' "$CUPHY_YAML"
    fi
fi

# A MIG instance has only part of the GPU. This runs after the per-GPU overrides
# above so the instance's sizing wins. No mps_sm_* value may exceed the instance's
# SM count: cuphydriver refuses an MPS context larger than the device
# (cuphydriver/src/common/mps.cpp). The profile is recorded in the summary so
# run2_cuPHYcontroller.sh can refuse a launch that does not match this sizing.
TEST_MIG_PROFILE="$MIG_PROFILE"
case "$MIG_PROFILE" in
    "") ;;
    1g.16gb)
        # Half an RTX Pro 4500: 36 SMs and about 16 GB. Of the values above, only
        # PUSCH and PDSCH ask for more than 36 SMs. HARQ pools are halved from 512.
        echo "MIG profile $MIG_PROFILE → mps_sm_pusch 36, mps_sm_pdsch 36, max_harq_pools 256"
        yq -i '.cuphydriver_config.mps_sm_pusch = 36' "$CUPHY_YAML"
        yq -i '.cuphydriver_config.mps_sm_pdsch = 36' "$CUPHY_YAML"
        yq -i '.cuphydriver_config.max_harq_pools = 256' "$CUPHY_YAML"
        ;;
    *)
        echo "Error: no controller sizing for MIG profile '$MIG_PROFILE'"
        exit 1
        ;;
esac

configure_mlchest || exit 1
configure_mlbfw || exit 1

PATTERN=$pattern_name
for var in ${TEST_VARS}; do
    printf "%-20s : %-20s\n" "$var" "${!var}"
done

# Preserve the index setup1_DU.sh stored. Do not invent one on the RU.
if [[ -n "${DU_GPU_INDEX:-}" && " ${VARS} " != *" DU_GPU_INDEX "* ]]; then
    VARS="${VARS} DU_GPU_INDEX"
fi
if [[ -n "${CUDA_DEVICE_ORDER:-}" && " ${VARS} " != *" CUDA_DEVICE_ORDER "* ]]; then
    VARS="${VARS} CUDA_DEVICE_ORDER"
fi

# First run: VARS lacks TEST_VARS / TEST_CONFIG_DONE.
# --force: those names were stripped from VARS above; always re-append them.
# (Without --force, an already-configured summary exits earlier.)
TEST_CONFIG_DONE=1
VARS="$VARS $TEST_VARS TEST_CONFIG_DONE"

# update test_config_summary.sh
> "$TEST_CONFIG_FILE"  # Clear the file before writing
for var in ${VARS}; do
    echo "$var=\"${!var}\"" >> "$TEST_CONFIG_FILE"
done
chmod +x "$TEST_CONFIG_FILE"
