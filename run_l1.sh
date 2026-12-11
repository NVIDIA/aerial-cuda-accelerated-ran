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

# This script to be used after getting into the docker image, or as a docker entrypoint,
# with aerial compiled as in testBenches/phase4_test_scripts/build_aerial_sdk.sh

export cuBB_SDK=${cuBB_SDK:-$(pwd)}
export CUDA_DEVICE_MAX_CONNECTIONS=8
config_file=""
if [[ -n "$1" ]]; then
    config_file=$1
fi

stop_mps() {
    # Stop existing MPS
    export CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps
    export CUDA_MPS_LOG_DIRECTORY=/var/log/nvidia-mps

    if ! pgrep -f '[n]vidia-cuda-mps-control' > /dev/null; then
        return 0
    fi

    echo quit | sudo -E nvidia-cuda-mps-control

    # Verify the daemon actually stopped. A non-zero quit exit is OK if the
    # process is gone (TOCTOU race between pgrep above and quit).
    if pgrep -f '[n]vidia-cuda-mps-control' > /dev/null; then
        echo "Error: Failed to stop MPS daemon" >&2
        return 1
    fi
}

restart_mps() {
    # Stop existing MPS
    stop_mps || return 1

    # Start MPS
    export CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps
    export CUDA_MPS_LOG_DIRECTORY=/var/log/nvidia-mps
    sudo -E nvidia-cuda-mps-control -d || return 1
    echo start_server -uid 0 | sudo -E nvidia-cuda-mps-control || return 1
    sleep 1  # Give daemon time to start
    if ! pgrep -f nvidia-cuda-mps > /dev/null; then
        echo "Error: MPS daemon failed to start" >&2
        return 1
    fi
}

# Write a yq expression back to a YAML file. Deployment configs under
# /opt/nvidia/cuBB are often root-owned; fall back to sudo the way the
# RU_MAC edit does.
write_yaml() {
    local expr="$1"
    local file="$2"
    local tmp
    tmp=$(mktemp)
    if ! yq "$expr" "$file" > "$tmp"; then
        rm -f "$tmp"
        echo "Error: failed to update $file" >&2
        return 1
    fi
    if [[ -w "$file" ]]; then
        cp "$tmp" "$file" || { rm -f "$tmp"; return 1; }
    else
        sudo cp "$tmp" "$file" || { rm -f "$tmp"; return 1; }
    fi
    rm -f "$tmp"
}

# On MGX ARC Pro the checked-in YAML GPU index is 0, which is the AI GPU.
# The fronthaul NIC can register memory only on the GPU that shares its
# PCIe switch (0002:06:00.0, usually index 1). Pick that GPU and rewrite
# the controller and L2-adapter YAML when they name a different device.
configure_mgx_gpu() {
    local cuphy_yaml="$1"
    local selector="${cuBB_SDK}/testBenches/phase4_test_scripts/select_du_gpu.sh"
    if [[ ! -f "$selector" ]]; then
        echo "Error: GPU selector not found: $selector" >&2
        return 1
    fi
    # shellcheck source=testBenches/phase4_test_scripts/select_du_gpu.sh
    source "$selector"

    # Autoselect from this host. A leftover DU_GPU_INDEX would skip that
    # and keep whatever a previous run exported.
    unset DU_GPU_INDEX
    export CUPHY_HOST_TYPE="_MGX1"

    local nic_bdf
    nic_bdf=$(yq -r '.cuphydriver_config.nics[0].nic // ""' "$cuphy_yaml")
    if [[ -n "$nic_bdf" && "$nic_bdf" != "null" ]]; then
        export DU_PCIE_0="$nic_bdf"
    else
        unset DU_PCIE_0
    fi

    select_du_gpu || return 1

    local -a yaml_gpus=()
    local gpu_val yaml_mismatch=0
    while IFS= read -r gpu_val; do
        [[ -z "$gpu_val" || "$gpu_val" == "null" ]] && continue
        yaml_gpus+=("$gpu_val")
        if [[ "$gpu_val" != "$DU_GPU_INDEX" ]]; then
            yaml_mismatch=1
        fi
    done < <(yq -r '.cuphydriver_config.gpus[], .cuphydriver_config.nics[].gpu' "$cuphy_yaml")

    if (( ${#yaml_gpus[@]} == 0 )); then
        yaml_mismatch=1
    fi

    if [[ "$yaml_mismatch" -eq 1 ]]; then
        echo "run_l1: MGX GPU index in $(basename "$cuphy_yaml") is ${yaml_gpus[*]:-unset}; NIC ${nic_bdf:-unknown} uses GPU ${DU_GPU_INDEX}"
        write_yaml ".cuphydriver_config.gpus = [${DU_GPU_INDEX}] | .cuphydriver_config.nics[].gpu = ${DU_GPU_INDEX}" \
            "$cuphy_yaml" || return 1
    else
        echo "run_l1: MGX GPU index ${DU_GPU_INDEX} already set in $(basename "$cuphy_yaml")"
    fi

    local l2_name l2_yaml l2_gpu
    l2_name=$(yq -r '.l2adapter_filename // ""' "$cuphy_yaml")
    if [[ -z "$l2_name" || "$l2_name" == "null" ]]; then
        return 0
    fi
    l2_yaml="$(dirname "$cuphy_yaml")/${l2_name}"
    if [[ ! -f "$l2_yaml" ]]; then
        echo "Error: L2 adapter YAML not found: $l2_yaml" >&2
        return 1
    fi
    l2_gpu=$(yq -r '.transport.shm_config.cuda_device_id // ""' "$l2_yaml")
    if [[ "$l2_gpu" != "$DU_GPU_INDEX" ]]; then
        echo "run_l1: L2 adapter CUDA device ${l2_gpu:-unset} -> ${DU_GPU_INDEX} in $(basename "$l2_yaml")"
        write_yaml ".transport.shm_config.cuda_device_id = ${DU_GPU_INDEX}" "$l2_yaml" || return 1
    fi
}

get_platform_name() {
    local _dmi=/sys/devices/virtual/dmi/id
    if [[ ! -r "$_dmi/board_vendor" || ! -r "$_dmi/board_name" || ! -r "$_dmi/board_version" ]]; then
        echo "Error: Could not read DMI files: Vendor: $_dmi/board_vendor, Name: $_dmi/board_name, Version: $_dmi/board_version" >&2
        return
    fi
    local _board_vendor _board_name _board_version _platform_name
    _board_vendor=$(tr -d '\0\r\n' < "$_dmi/board_vendor")
    _board_name=$(tr -d '\0\r\n' < "$_dmi/board_name")
    _board_version=$(tr -d '\0\r\n' < "$_dmi/board_version")

    # Some MGX systems leave board_vendor empty. Do not produce a platform
    # name with a misleading leading dash in that case.
    if [[ -n "$_board_vendor" ]]; then
        _platform_name="${_board_vendor}-${_board_name}-${_board_version}"
    else
        _platform_name="${_board_name}-${_board_version}"
    fi
    echo "${_platform_name}"
}

_arch=$(uname -m)
cuphy_bin="cuPHY-CP/cuphycontroller/examples/cuphycontroller_scf"
l1_bin="${cuBB_SDK}/build.${_arch}/${cuphy_bin}"
if [[ ! -x "${l1_bin}" ]]; then
    l1_bin="${cuBB_SDK}/build/${cuphy_bin}"
fi
if [[ ! -x "${l1_bin}" ]]; then
    echo "Error: Binary not found or not executable (checked build and build.${_arch})" >&2
    exit 1
fi

_platform_name=$(get_platform_name)
if [[ -z "$_platform_name" ]]; then
    echo "Error: Failed to detect platform" >&2
    exit 1
fi

# 1 when DMI identifies MGX ARC Pro (QuantaEdge EGN77C-2U). The vendor
# prefix is present on ARC Pro ("Quanta Cloud Technology Inc.-QuantaEdge
# EGN77C-2U-B0") and absent on some MGX boards, so match the board name
# anywhere in the string.
_mgx_arc=0
case $_platform_name in
    "NVIDIA-P4242-A04")
        export UCX_REG_MT_THRESH=inf
        config_file=${config_file:-P5G_WNC_DGX}
        ;;
    "Supermicro-G1SMH-G-1.02")
        config_file=${config_file:-P5G_WNC_GH}
        ;;
    *"QuantaEdge EGN77C-2U"*)
        echo "Detected MGX ARC Pro: $_platform_name"
        _mgx_arc=1
        config_file=${config_file:-P5G_MGX}
        ;;
    *)
        echo "Unknown platform: $_platform_name"
        config_file=${config_file:-P5G_WNC_GH}
        echo "Using default config file: cuphycontroller_${config_file}.yaml"
        ;;
esac

cuphy_yaml="${cuBB_SDK}/cuPHY-CP/cuphycontroller/config/cuphycontroller_${config_file}.yaml"
if [[ ! -f "$cuphy_yaml" ]]; then
    echo "Error: cuphycontroller YAML not found: $cuphy_yaml" >&2
    exit 1
fi

if [[ "$_mgx_arc" -eq 1 ]]; then
    configure_mgx_gpu "$cuphy_yaml" || exit 1
fi

if [[ -n "${RU_MAC:-}" ]]; then
    if ! [[ "$RU_MAC" =~ ^([0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}$ ]]; then
        echo "Error: RU_MAC must be an Ethernet MAC like aa:bb:cc:dd:ee:ff (got: $RU_MAC)" >&2
        exit 1
    fi
    echo "Applying RU_MAC=$RU_MAC to first dst_mac_addr in $cuphy_yaml"
    sudo sed -i "0,/dst_mac_addr:/{s/dst_mac_addr:.*/dst_mac_addr: $RU_MAC/}" "$cuphy_yaml"
fi

# MPS is incompatible with cuphycontroller when use_green_contexts is enabled.
_use_green_contexts=$(yq -r '.cuphydriver_config.use_green_contexts // 0' "$cuphy_yaml")
_use_green_contexts=${_use_green_contexts,,}
if [[ "$_use_green_contexts" == "true" || "$_use_green_contexts" == "1" ]]; then
    echo "run_l1: use_green_contexts enabled ($cuphy_yaml) — stopping MPS"
    if ! stop_mps; then
        echo "Error: Failed to stop MPS for green-context configuration" >&2
        exit 1
    fi
else
    if ! restart_mps; then
        echo "Error: Failed to restart MPS" >&2
        exit 1
    fi
fi

sudo -E "${l1_bin}" "${config_file}"

