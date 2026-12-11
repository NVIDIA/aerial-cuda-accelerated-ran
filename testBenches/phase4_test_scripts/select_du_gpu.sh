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

# Select the CUDA device index cuphycontroller should use and write it into
# the controller YAML and the submodule YAMLs that must stay on the same GPU.
#
# One cuphycontroller instance uses one GPU. The index is the nvidia-smi
# ordinal, which follows PCI bus order. CUDA's default device order is
# FASTEST_FIRST, so that same number can name a different device. Selecting
# a GPU exports CUDA_DEVICE_ORDER=PCI_BUS_ID for this process and its
# children (cuphycontroller, testMAC, and the MPS daemon). Leave
# CUDA_VISIBLE_DEVICES unset so the ordinal is not remapped again. On a
# multi-GPU host the RAN GPU is the one that shares a PCIe switch with the
# fronthaul NIC. When the switch ports do not compare equal, it is the only
# GPU in the NIC's PCI domain (MGX ARC Pro PVT: NIC and RAN GPU are on
# domain 0002, the AI GPU is on domain 0000). When the platform has no PCIe
# switch, it is the GPU on the NIC's NUMA node. A single-GPU host (MGX ARC
# Pro EVT) uses GPU 0. Pass an explicit index to override.
#
# MGX ARC Pro PVT places the AI workload on GPU 0 and the RAN workload on the
# GPU behind the fronthaul NIC's PCIe switch, which is GPU 1 on that platform.

# Known RAN GPU on MGX ARC Pro when the fronthaul NIC cannot be identified.
# PCI address of the GPU that shares the fronthaul PCIe switch.
_DU_GPU_MGX_RAN_BDF="0002:06:00.0"

_du_gpu_normalize_bdf() {
    local bdf
    bdf=$(printf '%s' "$1" | tr '[:upper:]' '[:lower:]')
    bdf="${bdf// /}"
    if [[ "$bdf" =~ ^([0-9a-f]+):([0-9a-f]{2}):([0-9a-f]{2})\.([0-7])$ ]]; then
        printf '%04x:%s:%s.%s\n' "$((16#${BASH_REMATCH[1]}))" \
            "${BASH_REMATCH[2]}" "${BASH_REMATCH[3]}" "${BASH_REMATCH[4]}"
        return 0
    fi
    return 1
}

# Upstream port of the PCIe switch above bdf.
# Empty when the endpoint's parent is a root port (that parent's parent is
# the host bridge, named pci*). The id is the bridge directly under the root
# port, so a GPU with an extra on-board bridge still matches a NIC that sits
# one level higher on the same switch.
# SYSFS_PCI_DEVICES overrides /sys/bus/pci/devices for tests.
_du_gpu_switch_upstream() {
    local bdf="$1"
    local root="${SYSFS_PCI_DEVICES:-/sys/bus/pci/devices}"
    local dev="${root}/${bdf}"
    local cur parent base prev="" endpoint
    [[ -e "$dev" ]] || return 0
    cur=$(readlink -f "$dev")
    endpoint="$cur"
    while [[ "$cur" != "/" ]]; do
        parent=$(dirname "$cur")
        base=$(basename "$parent")
        if [[ "$base" == pci* ]]; then
            # cur is the root port. prev is its child.
            if [[ -z "$prev" || "$prev" == "$endpoint" ]]; then
                return 0
            fi
            basename "$prev"
            return 0
        fi
        prev="$cur"
        cur="$parent"
    done
}

_du_gpu_reject_visible_devices() {
    # ${var+set} is set for an explicit empty value as well as a non-empty one.
    # CUDA_VISIBLE_DEVICES="" exposes no devices, while nvidia-smi still lists them.
    if [[ "${CUDA_VISIBLE_DEVICES+set}" == "set" ]]; then
        if [[ -z "$CUDA_VISIBLE_DEVICES" ]]; then
            echo "Error: CUDA_VISIBLE_DEVICES is set but empty, so CUDA exposes no devices." >&2
        else
            echo "Error: CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} remaps CUDA ordinals." >&2
        fi
        echo "Unset it so cuphycontroller YAML GPU indices match nvidia-smi." >&2
        return 1
    fi
}

# nvidia-smi index is PCI-bus order. Keep that order for every later CUDA
# and MPS process. Replacing a different CUDA_DEVICE_ORDER is required:
# FASTEST_FIRST would write the RAN index and then run on the AI GPU.
_du_gpu_lock_device_order() {
    if [[ -n "${CUDA_DEVICE_ORDER:-}" && "$CUDA_DEVICE_ORDER" != "PCI_BUS_ID" ]]; then
        echo "Replacing CUDA_DEVICE_ORDER=${CUDA_DEVICE_ORDER} with PCI_BUS_ID so the YAML GPU index matches nvidia-smi." >&2
    fi
    export CUDA_DEVICE_ORDER=PCI_BUS_ID
}

_du_gpu_refresh_name() {
    local name
    if name=$(nvidia-smi -i "$DU_GPU_INDEX" --query-gpu=name --format=csv,noheader); then
        DU_GPU_NAME="$name"
    fi
}

_du_gpu_use_index() {
    local idx="$1"
    local reason="$2"
    if [[ ! "$idx" =~ ^[0-9]+$ ]]; then
        echo "Error: GPU index must be a non-negative integer (got '${idx}')" >&2
        return 1
    fi
    _du_gpu_reject_visible_devices || return 1
    if ! nvidia-smi -i "$idx" --query-gpu=index --format=csv,noheader >/dev/null; then
        echo "Error: GPU index ${idx} is not present on this host" >&2
        return 1
    fi
    DU_GPU_INDEX="$idx"
    export DU_GPU_INDEX
    _du_gpu_lock_device_order
    _du_gpu_refresh_name
    if [[ -n "$reason" ]]; then
        echo "DU GPU index: ${DU_GPU_INDEX} (${reason})"
    fi
}

# NVIDIA display-class BDFs. Used when nvidia-smi does not report bus ids.
# SYSFS_PCI_DEVICES overrides /sys/bus/pci/devices for tests.
_du_gpu_pci_display_bdfs() {
    local root="${SYSFS_PCI_DEVICES:-/sys/bus/pci/devices}"
    local dev vendor class bdf
    local -a found=()
    if [[ -d "$root" ]]; then
        for dev in "$root"/*; do
            [[ -e "$dev/vendor" && -e "$dev/class" ]] || continue
            vendor=$(cat "$dev/vendor" 2>/dev/null) || continue
            class=$(cat "$dev/class" 2>/dev/null) || continue
            [[ "$vendor" == "0x10de" ]] || continue
            # VGA 0x0300, 3D 0x0302, display 0x0380.
            [[ "$class" =~ ^0x03(00|02|80) ]] || continue
            bdf=$(basename "$dev")
            bdf=$(_du_gpu_normalize_bdf "$bdf") || continue
            found+=("$bdf")
        done
    fi
    if (( ${#found[@]} == 0 )); then
        while IFS= read -r bdf; do
            [[ -z "$bdf" ]] && continue
            bdf=$(_du_gpu_normalize_bdf "$bdf") || continue
            found+=("$bdf")
        done < <(lspci -D 2>/dev/null | awk '/NVIDIA/ && /VGA|3D|Display/ {print $1}')
    fi
    if (( ${#found[@]} > 0 )); then
        printf '%s\n' "${found[@]}" | sort -u
    fi
}

# Print "<index> <bdf>" lines for every GPU.
# Real nvidia-smi CSV is "index, bus-id". The CICD testMAC nvidia-smi ignores
# --query-gpu and prints the lspci device name, so a name-only line is not a
# missing GPU.
_du_gpu_query_host_gpus() {
    local line idx bdf
    local -a parsed_idx=() parsed_bdf=() raw=() bad=()
    while IFS= read -r line; do
        [[ -z "$line" ]] && continue
        raw+=("$line")
        idx="${line%%,*}"
        bdf="${line#*,}"
        idx="${idx// /}"
        if [[ "$line" != *,* ]] || [[ ! "$idx" =~ ^[0-9]+$ ]] || ! bdf=$(_du_gpu_normalize_bdf "$bdf"); then
            bad+=("$line")
            continue
        fi
        parsed_idx+=("$idx")
        parsed_bdf+=("$bdf")
    done < <(nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader)

    # A mix of valid and unparseable lines is not a short GPU list. Selecting
    # the valid subset would look like a single-GPU host and skip NIC affinity.
    if (( ${#parsed_idx[@]} > 0 && ${#bad[@]} > 0 )); then
        echo "Error: nvidia-smi GPU list is incomplete (${#bad[@]} of ${#raw[@]} lines have no usable PCI address): ${bad[*]}" >&2
        echo "Refusing to select from a partial GPU list." >&2
        return 1
    fi

    local i
    if (( ${#parsed_idx[@]} > 0 )); then
        for i in "${!parsed_idx[@]}"; do
            printf '%s %s\n' "${parsed_idx[$i]}" "${parsed_bdf[$i]}"
        done
        return 0
    fi

    local -a bdfs=()
    while IFS= read -r bdf; do
        [[ -z "$bdf" ]] && continue
        bdfs+=("$bdf")
    done < <(_du_gpu_pci_display_bdfs)

    # One name and no PCI device: still the single GPU the stub reported.
    if (( ${#bdfs[@]} == 0 && ${#raw[@]} == 1 )); then
        printf '0\n'
        return 0
    fi
    if (( ${#bdfs[@]} == 0 )); then
        echo "Error: Unable to parse GPU PCI address from nvidia-smi: ${raw[*]:-no output}" >&2
        return 1
    fi
    for i in "${!bdfs[@]}"; do
        printf '%s %s\n' "$i" "${bdfs[$i]}"
    done
}

_du_gpu_nic_bdf() {
    local raw=""
    if [[ -n "${DU_PCIE_0:-}" ]]; then
        raw="$DU_PCIE_0"
    elif [[ -n "${DU_ETH_INTERFACE_0:-}" ]] && [[ -d "/sys/class/net/${DU_ETH_INTERFACE_0}" ]]; then
        raw=$(ethtool -i "${DU_ETH_INTERFACE_0}" 2>/dev/null | awk '/bus-info:/ {print $2}')
    fi
    [[ -n "$raw" ]] || return 1
    _du_gpu_normalize_bdf "$raw"
}

_du_gpu_autoselect() {
    local -a gpu_index=() gpu_bdf=()
    local line idx bdf query_out
    if ! query_out=$(_du_gpu_query_host_gpus); then
        return 1
    fi
    while IFS= read -r line; do
        [[ -z "$line" ]] && continue
        idx="${line%% *}"
        bdf="${line#* }"
        gpu_index+=("$idx")
        gpu_bdf+=("$bdf")
    done <<< "$query_out"

    local ngpu=${#gpu_index[@]}
    if (( ngpu == 0 )); then
        echo "Error: nvidia-smi reported no GPUs" >&2
        return 1
    fi
    if (( ngpu == 1 )); then
        _du_gpu_use_index "${gpu_index[0]}" "only GPU on the host"
        return
    fi

    local nic_bdf=""
    nic_bdf=$(_du_gpu_nic_bdf || true)

    local -a switch_hits=()
    local nic_switch=""
    if [[ -n "$nic_bdf" ]]; then
        nic_switch=$(_du_gpu_switch_upstream "$nic_bdf")
    fi
    if [[ -n "$nic_switch" ]]; then
        local i gpu_switch
        for i in "${!gpu_bdf[@]}"; do
            gpu_switch=$(_du_gpu_switch_upstream "${gpu_bdf[$i]}")
            if [[ -n "$gpu_switch" && "$gpu_switch" == "$nic_switch" ]]; then
                switch_hits+=("${gpu_index[$i]}")
            fi
        done
        if (( ${#switch_hits[@]} == 1 )); then
            _du_gpu_use_index "${switch_hits[0]}" \
                "shares PCIe switch ${nic_switch} with NIC ${nic_bdf}"
            return
        fi
        if (( ${#switch_hits[@]} > 1 )); then
            echo "Error: NIC ${nic_bdf} shares PCIe switch ${nic_switch} with more than one GPU: ${switch_hits[*]}" >&2
            echo "Pass --gpu=N to select one." >&2
            return 1
        fi
    fi

    # Switch ports did not name a single GPU. On MGX ARC Pro PVT the fronthaul
    # NIC and the RAN GPU share a PCI domain and the AI GPU does not
    # (0002:03:00.0 with 0002:06:00.0, AI GPU at 0000:01:00.0). A domain that
    # contains every GPU does not disambiguate.
    if [[ -n "$nic_bdf" ]]; then
        local nic_domain="${nic_bdf%%:*}"
        local -a domain_hits=()
        local i gpu_domain
        for i in "${!gpu_bdf[@]}"; do
            gpu_domain="${gpu_bdf[$i]%%:*}"
            if [[ -n "$gpu_domain" && "$gpu_domain" == "$nic_domain" ]]; then
                domain_hits+=("${gpu_index[$i]}")
            fi
        done
        if (( ${#domain_hits[@]} == 1 )); then
            _du_gpu_use_index "${domain_hits[0]}" \
                "same PCI domain ${nic_domain} as NIC ${nic_bdf}"
            return
        fi
    fi

    # NUMA is the affinity rule only when the NIC is not behind a PCIe switch.
    # A switch with no matching GPU is not a reason to fall through to NUMA:
    # that can select the AI GPU on MGX ARC Pro PVT.
    local -a numa_hits=()
    local nic_numa="-1"
    if [[ -z "$nic_switch" && -n "$nic_bdf" && -r "/sys/bus/pci/devices/${nic_bdf}/numa_node" ]]; then
        nic_numa=$(cat "/sys/bus/pci/devices/${nic_bdf}/numa_node")
    fi
    if [[ "$nic_numa" =~ ^[0-9]+$ ]]; then
        local i gpu_numa gpu_node
        for i in "${!gpu_bdf[@]}"; do
            gpu_node="/sys/bus/pci/devices/${gpu_bdf[$i]}/numa_node"
            [[ -r "$gpu_node" ]] || continue
            gpu_numa=$(cat "$gpu_node")
            if [[ "$gpu_numa" == "$nic_numa" ]]; then
                numa_hits+=("${gpu_index[$i]}")
            fi
        done
        if (( ${#numa_hits[@]} == 1 )); then
            _du_gpu_use_index "${numa_hits[0]}" \
                "same NUMA node ${nic_numa} as NIC ${nic_bdf}"
            return
        fi
        if (( ${#numa_hits[@]} > 1 )) && [[ "${CUPHY_HOST_TYPE:-}" != "_MGX1" ]]; then
            echo "Error: NIC ${nic_bdf} has no PCIe-switch GPU, and NUMA node ${nic_numa} contains GPUs: ${numa_hits[*]}" >&2
            echo "Pass --gpu=N to select one." >&2
            return 1
        fi
    fi

    # MGX ARC Pro: the RAN GPU is the device at the known fronthaul-switch BDF
    # when switch, domain, and NUMA did not already select a peer. A NIC that
    # sits behind a switch still needs this path: an unmatched upstream port
    # used to skip the known BDF and fail setup on PVT. EVT has one GPU and
    # returned above.
    if [[ -z "${CUPHY_HOST_TYPE:-}" || "${CUPHY_HOST_TYPE}" == "_MGX1" ]]; then
        local i
        for i in "${!gpu_bdf[@]}"; do
            if [[ "${gpu_bdf[$i]}" == "$_DU_GPU_MGX_RAN_BDF" ]]; then
                _du_gpu_use_index "${gpu_index[$i]}" \
                    "MGX RAN GPU at ${_DU_GPU_MGX_RAN_BDF}"
                return
            fi
        done
    fi

    echo "Error: ${ngpu} GPUs are present and none is uniquely tied to NIC ${nic_bdf:-unknown}." >&2
    echo "The RAN GPU must share a PCIe switch with the fronthaul NIC, or the same NUMA node when there is no switch." >&2
    echo "Pass --gpu=N. On MGX ARC Pro PVT the RAN GPU is typically 1 (GPU 0 is the AI device). EVT has one GPU, index 0." >&2
    return 1
}

# MIG may restrict NVML to one parent even on a multi-GPU host. Resolve
# the supported MGX RAN PCI identity directly; the visible-device count
# alone must not promote an AI-parent MIG to the RAN device.
_du_gpu_use_mig() {
    local requested="${1:-}" parent mig_listing name
    if [[ "${CUPHY_HOST_TYPE:-}" != "_MGX1" || ! "${CUDA_VISIBLE_DEVICES:-}" =~ ^MIG-[0-9a-fA-F]{8}(-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}$ ]]; then
        echo "Error: MIG selection requires an MGX1 DU and an explicit MIG UUID" >&2
        return 1
    fi
    if [[ -n "$requested" && "$requested" != "0" ]]; then
        echo "Error: the allocated MIG device must use CUDA ordinal 0" >&2
        return 1
    fi
    if ! parent=$(command nvidia-smi -i "$_DU_GPU_MGX_RAN_BDF" --query-gpu=uuid --format=csv,noheader); then
        echo "Error: unable to identify the MIG device's RAN parent" >&2
        return 1
    fi
    if [[ ! "$parent" =~ ^GPU-[0-9a-fA-F]{8}(-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}$ ]]; then
        echo "Error: invalid RAN parent GPU UUID" >&2
        return 1
    fi
    if ! mig_listing=$(command nvidia-smi -L) || ! awk \
        -v parent="$parent" -v selected="$CUDA_VISIBLE_DEVICES" '
        /^GPU [0-9]+:/ { in_parent = index($0, "(UUID: " parent ")") > 0; next }
        in_parent && index($0, "(UUID: " selected ")") { found = 1 }
        END { exit !found }
    ' <<< "$mig_listing"; then
        echo "Error: selected MIG device is not a child of the RAN GPU $parent" >&2
        return 1
    fi
    export DU_GPU_INDEX=0 CUDA_VISIBLE_DEVICES
    _du_gpu_lock_device_order
    if name=$(command nvidia-smi -i "$parent" --query-gpu=name --format=csv,noheader); then
        DU_GPU_NAME="$name"
    fi
    echo "RAN MIG: parent=$parent UUID=$CUDA_VISIBLE_DEVICES CUDA index=$DU_GPU_INDEX"
}

# Resolve DU_GPU_INDEX.
# $1, when set, is an explicit CUDA device index and replaces any saved value.
# An already exported DU_GPU_INDEX is kept when no argument is passed.
select_du_gpu() {
    if [[ "${CUDA_VISIBLE_DEVICES:-}" == MIG-* ]]; then
        _du_gpu_use_mig "${1:-}"
        return
    fi
    local requested="${1:-}"
    if [[ -n "$requested" ]]; then
        _du_gpu_use_index "$requested" "requested on the command line"
        return
    fi
    if [[ -n "${DU_GPU_INDEX:-}" ]]; then
        _du_gpu_use_index "$DU_GPU_INDEX" ""
        return
    fi
    _du_gpu_autoselect
}

# Write the selected GPU index into cuphycontroller and the submodule YAMLs
# that allocate GPU memory for the same instance.
#   $1 GPU index
#   $2 cuphycontroller YAML
#   $3 L2 adapter YAML
#   $4 testMAC YAML (optional)
#   $5 nvIPC multi-instance YAML (optional; skipped when the file is absent)
apply_du_gpu_yaml() {
    local gpu="$1"
    local cuphy_yaml="$2"
    local l2a_yaml="$3"
    local testmac_yaml="${4:-}"
    local nvipc_yaml="${5:-}"

    if [[ ! "$gpu" =~ ^[0-9]+$ ]]; then
        echo "Error: refusing to write GPU index '${gpu}' into YAML" >&2
        return 1
    fi
    if [[ ! -f "$cuphy_yaml" ]]; then
        echo "Error: cuphycontroller YAML not found: ${cuphy_yaml}" >&2
        return 1
    fi
    if [[ ! -f "$l2a_yaml" ]]; then
        echo "Error: L2 adapter YAML not found: ${l2a_yaml}" >&2
        return 1
    fi

    yq -i ".cuphydriver_config.gpus = [${gpu}] | .cuphydriver_config.nics[].gpu = ${gpu}" \
        "$cuphy_yaml" || return 1
    yq -i ".transport.shm_config.cuda_device_id = ${gpu}" "$l2a_yaml" || return 1

    if [[ -n "$testmac_yaml" ]]; then
        if [[ ! -f "$testmac_yaml" ]]; then
            echo "Error: testMAC YAML not found: ${testmac_yaml}" >&2
            return 1
        fi
        yq -i ".transport.shm_config.cuda_device_id = ${gpu}" "$testmac_yaml" || return 1
    fi

    if [[ -n "$nvipc_yaml" && -f "$nvipc_yaml" ]]; then
        yq -i ".transport[].shm_config.cuda_device_id = ${gpu}" "$nvipc_yaml" || return 1
    fi

    echo "Configured GPU index ${gpu} in cuphycontroller, L2 adapter, and nvIPC YAML"
}
