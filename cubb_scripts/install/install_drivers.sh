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

#
# install_drivers.sh - Install DOCA-Host and OFED drivers for NVIDIA Aerial
#
# This script installs:
#   - Build dependencies and tools
#   - DOCA-Host package
#   - DOCA OFED drivers
#   - Mellanox firmware updater
#   - NVIDIA GPU driver
#
# Usage: ./install_drivers.sh [--dry-run] [--verbose] [--uninstall]
#

# Suppress interactive apt dialogs
export DEBIAN_FRONTEND=noninteractive

# Source common functions and versions
_SCRIPT_DIR="$(dirname "${BASH_SOURCE[0]}")"
[[ -f "$_SCRIPT_DIR/includes.sh" ]] && source "$_SCRIPT_DIR/includes.sh" || { echo "ERROR: includes.sh not found: $_SCRIPT_DIR/includes.sh" >&2; exit 1; }

usage() {
    echo "Usage: $0 [OPTIONS]"
    echo ""
    echo "Install DOCA-Host, OFED drivers, and GPU driver for NVIDIA Aerial"
    echo ""
    echo "Options:"
    echo "  --dry-run               Show commands without executing"
    echo "  --verbose               Print commands before executing"
    echo "  --show-time             Show timing for each command (can also use SHOW_TIME=1)"
    echo "  --uninstall             Uninstall the GPU driver and exit"
    echo "  --docker                Install Docker and NVIDIA Container Toolkit only"
    echo "  --status                Show driver and interface status only"
    echo "  -h, --help              Show this help message"
    echo ""
    echo "Examples:"
    echo "  $0 --dry-run --verbose       # Preview what will be done"
    echo "  SHOW_TIME=1 $0               # Show timing for each step"
    echo "  $0 --show-time --verbose     # Show commands and timing"
    exit "${1:-0}"
}

# Parse common arguments (--dry-run, --verbose) and populate REMAINING_ARGS
parse_common_args "$@"
verify_secure_boot_disabled

UNINSTALL_DRIVERS=0
DOCKER_ONLY=0
STATUS_ONLY=0
FAILED=0
NIC_CONFIG_POWER_CYCLE_REQUIRED=0
NIC_CONFIG_POWER_CYCLE_MARKER="${_SCRIPT_DIR}/.stamps/nic_config_power_cycle_required"

for arg in "${REMAINING_ARGS[@]}"; do
    case $arg in
        --uninstall) UNINSTALL_DRIVERS=1 ;;
        --docker) DOCKER_ONLY=1 ;;
        --status) STATUS_ONLY=1 ;;
        -h|--help) usage ;;
        *) echo "Unknown option: $arg"; usage 1 ;;
    esac
done

# Fix broken dpkg state
# Parameters:
#   $1 - Mode: "uninstall" or "install" (default: install)
fix_broken_packages() {
    local mode="${1:-install}"
    echo_and_log "[INFO] Checking for broken package state..."

    # Check if dpkg is in a broken state
    # Status codes: iU=Unpacked, iF=Failed-config, iH=Half-installed, or R=Reinst-required
    local broken_packages
    broken_packages=$(dpkg -l | grep -E '^(iU|iF|iH|.[^ ]R)' | awk '{print $2}' || true)

    if [[ -n $broken_packages ]]; then
        echo_and_log "[WARN] Found packages in broken state:"
        echo_and_log "$broken_packages"
        echo_and_log "[INFO] Attempting to fix broken package state..."

        # Try to configure any unconfigured packages
        execute sudo dpkg --configure -a || true

        # Force remove packages that are in failed/half-installed state
        # This includes nvidia, doca, and related packages
        local failed_packages
        failed_packages=$(dpkg -l | grep -E '^(iU|iF|iH|.[^ ]R)' | grep -E '(nvidia|libnvidia|doca-|mlnx-)' | awk '{print $2}' || true)

        if [[ -n $failed_packages ]]; then
            echo_and_log "[INFO] Force removing broken nvidia/doca/mlnx packages:"
            echo_and_log "$failed_packages"
            echo_and_log "[INFO] NOTE: dpkg warnings about 'very bad inconsistent state' are expected during force-removal"
            for pkg in $failed_packages; do
                execute "sudo dpkg --remove --force-remove-reinstreq $pkg" || true
            done
            echo_and_log "[INFO] Broken packages removed - they will be cleanly reinstalled later"
        fi

        # Only try to fix dependencies during installation, not during uninstall
        if [[ "$mode" == "install" ]]; then
            echo_and_log "[INFO] Fixing remaining broken dependencies..."
            execute sudo apt --fix-broken install -y || true
        else
            echo_and_log "[INFO] Skipping dependency fix during uninstall mode"
        fi

        # Clean apt cache to remove problematic .deb files
        execute sudo apt clean

        echo_and_log "[INFO] Broken package state resolution complete"
    else
        echo_and_log "[INFO] No broken packages detected"
    fi
}

uninstall_docker() {
    echo_and_log "[INFO] Uninstalling Docker..."
    execute "sudo systemctl stop docker.socket" || true
    execute "sudo systemctl disable docker.socket" || true
    execute "sudo systemctl stop docker.service" || true
    execute "sudo systemctl disable docker.service" || true
    execute "sudo systemctl stop containerd.service" || true
    execute "sudo systemctl disable containerd.service" || true
    execute "sudo systemctl daemon-reload" || true
    execute sudo apt remove -y docker docker-engine docker.io containerd runc
    execute sudo apt purge -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
    execute sudo apt remove $(dpkg --get-selections docker.io docker-compose docker-compose-v2 docker-doc podman-docker containerd runc | cut -f1)
    execute sudo apt autoremove -y
    execute sudo apt clean
    #execute sudo rm -rf /var/lib/docker
    #execute sudo rm -rf /var/lib/containerd
    echo_and_log "[INFO] Docker container images not removed"
    echo_and_log "[INFO] Docker uninstalled successfully"
}

# Install Docker
install_docker() {
    echo_and_log "[INFO] Installing Docker..."

    # Any installed Docker version is accepted.
    if command -v docker &> /dev/null; then
        local current_version
        current_version=$(docker --version 2>/dev/null | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | head -1)
        if [[ -n $current_version ]]; then
            echo_and_log "[INFO] Docker ${current_version} already installed, skipping"
            add_user_to_docker
            if [[ $DRYRUN -eq 1 ]]; then
                echo_and_log "[DRY-RUN] Would reinitialize Docker access after adding ${SUDO_USER:-$USER} to the docker group"
            else
                unset INIT_DOCKER_CMD_DONE
                init_docker_cmd
            fi
            return
        fi
    fi

    echo_and_log "[INFO] Installing the latest Docker from the Docker repository..."
    execute_or_die "sudo apt install -y \
        docker-ce \
        docker-ce-cli \
        containerd.io \
        docker-buildx-plugin \
        docker-compose-plugin \
        docker-model-plugin"

    # Enable and start Docker
    execute sudo systemctl enable docker
    execute sudo systemctl start docker

    add_user_to_docker

    # Re-initialize docker command wrapper now that the user is in the docker group.
    # init_docker_cmd ran at sourcing time (before add_user_to_docker) so its cached
    # DOCKER_PREFIX may be stale. Unsetting INIT_DOCKER_CMD_DONE forces a re-check,
    # which will detect the new group membership and switch to 'sg docker' if needed.
    if [[ $DRYRUN -eq 1 ]]; then
        echo_and_log "[DRY-RUN] Would reinitialize Docker access after adding ${SUDO_USER:-$USER} to the docker group"
    else
        unset INIT_DOCKER_CMD_DONE
        init_docker_cmd
    fi

    echo_and_log "[INFO] Docker installation complete"
}

# Setup APT repositories and GPG keys for Docker and NVIDIA Container Toolkit
setup_apt_repositories() {
    echo_and_log "[INFO] Setting up APT repositories..."
    echo_and_log "[INFO] Removing Docker repository /etc/apt/sources.list.d/docker.*"
    execute sudo rm -f /etc/apt/sources.list.d/docker.*
    echo_and_log "[INFO] Updating APT repositories after removing sources"
    execute sudo apt update

    # Create keyrings directory
    execute sudo install -m 0755 -d /etc/apt/keyrings

    local codename=$(. /etc/os-release && echo $VERSION_CODENAME)

    # Add Docker repository certificate
    echo_and_log "[INFO] Adding Docker certificate..."
    execute "sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg | sudo gpg --batch --yes --dearmor -o /etc/apt/keyrings/docker.gpg"
    execute sudo chmod a+r /etc/apt/keyrings/docker.gpg

    # Add Docker repository using .sources format
    echo_and_log "[INFO] Adding Docker repository..."
    if [[ $DRYRUN -ne 1 ]]; then
        sudo tee /etc/apt/sources.list.d/docker.sources > /dev/null <<EOF
Types: deb
URIs: https://download.docker.com/linux/ubuntu
Suites: ${codename}
Components: stable
Signed-By: /etc/apt/keyrings/docker.gpg
#One-line style .list files are deprecated and may eventually be removed, but not before 2029.
EOF
    else
        echo_and_log "[DRY-RUN] sudo tee /etc/apt/sources.list.d/docker.sources"
    fi

    if [[ "$INSTALL_GPU" != "1" ]]; then
        echo_and_log "[INFO] GPU-less platform: skipping NVIDIA Container Toolkit repository"
        execute sudo apt update
        return
    fi

    # Add NVIDIA container toolkit GPG key
    echo_and_log "[INFO] Adding NVIDIA Container Toolkit GPG key..."
    if [[ $DRYRUN -ne 1 ]]; then
        execute_or_die "curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --batch --yes --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg"
    else
        echo_and_log "[DRY-RUN] curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --batch --yes --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg"
    fi

    # Add NVIDIA container toolkit repository
    echo_and_log "[INFO] Adding NVIDIA Container Toolkit repository..."
    execute "curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
        sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
        sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list > /dev/null"

    # Update package lists with new repositories
    execute sudo apt update
    execute sudo apt --fix-broken install -y
    execute sudo dpkg --configure -a
}

# Install NVIDIA Container Toolkit
install_nvidia_container_toolkit() {
    echo_and_log "[INFO] Installing NVIDIA Container Toolkit..."

    local toolkit_package_version="${NVIDIA_CONTAINER_TOOLKIT_VERSION}${NVIDIA_CONTAINER_TOOLKIT_VERSION_SUFFIX}"
    execute_or_die "sudo apt install -y --allow-downgrades \
        libnvidia-container1=${toolkit_package_version} \
        libnvidia-container-tools=${toolkit_package_version} \
        nvidia-container-toolkit-base=${toolkit_package_version} \
        nvidia-container-toolkit=${toolkit_package_version}"

    # Configure Docker runtime
    echo_and_log "[INFO] Configuring Docker runtime for NVIDIA..."
    execute sudo nvidia-ctk runtime configure --runtime=docker
    execute sudo systemctl restart docker

    # Verify installation
    echo_and_log "[INFO] Verifying NVIDIA container toolkit..."
    execute_retry_or_die 3 "docker run --rm --runtime=nvidia --gpus all ubuntu nvidia-smi"
}

# Download and install DOCA-Host deb package
install_doca_host() {
    echo_and_log "[INFO] Installing DOCA ${DOCA_VERSION} (${DOCA_OFED_VERSION})..."
    if [[ -f "${DOCA_DEB}" && -s "${DOCA_DEB}" ]]; then
        echo_and_log "[INFO] Using existing ${DOCA_DEB} ($(du -h "${DOCA_DEB}" | cut -f1))"
    else
        execute_or_die "wget -nv ${DOCA_URL}"
    fi

    echo_and_log "[INFO] Installing DOCA-Host package..."
    execute_or_die sudo dpkg -i "${DOCA_DEB}"

    echo_and_log "[INFO] Updating package lists after DOCA repo addition..."
    execute_or_die sudo apt update

    # doca-ofed provides rshim and MFT on OFED platforms. Dell R750 uses the
    # Ubuntu inbox mlx5 driver, so install those tools and MFT kernel modules
    # directly instead.
    if [[ "$INSTALL_DOCA_OFED" != "1" ]]; then
        echo_and_log "[INFO] Dell R750 uses the Ubuntu inbox mlx5 driver; installing rshim, MFT, and MFT kernel modules from the DOCA repository"
        if command -v ofed_info &>/dev/null && [[ -x /usr/sbin/ofed_uninstall.sh ]]; then
            execute_or_die "sudo /usr/sbin/ofed_uninstall.sh --force"
        fi
        execute_or_die "sudo apt install -y rshim"
        execute "sudo systemctl restart rshim"
        execute_or_die "sudo apt install -y mft kernel-mft-dkms"
        verify_mft_version
        return
    fi

    echo_and_log "[INFO] Installing DOCA tools, OFED, and firmware updater..."
    local openibd_cur="/etc/infiniband/openib.conf"
    local openibd_orig="/etc/infiniband/openib.conf.dpkg-old"
    if [[ -f $openibd_orig ]]; then
        if diff -q "$openibd_cur" "$openibd_orig" >/dev/null 2>&1; then
            echo_and_log "[INFO] OFED configuration file is unchanged, skipping copy"
        else
            local openibd_backup="${openibd_cur}.old-$(date +%Y-%m-%dT%H%M%S)"
            echo_and_log "[INFO] OFED configuration file has changed, backing up current version to $openibd_backup, because this can break openibd installation"
            copy_file "$openibd_cur" "$openibd_backup"
            copy_file "$openibd_orig" "$openibd_cur"
       fi
    fi
    execute_or_die sudo apt -y install doca-tools doca-ofed mlnx-fw-updater
    verify_mft_version
}

verify_mft_version() {
    echo_and_log "[INFO] Verifying MFT version (expected: ${MFT_VERSION})..."
    if [[ $DRYRUN -eq 1 ]]; then
        echo_and_log "[DRY-RUN] Would verify MFT version ${MFT_VERSION} after DOCA tools install"
        return 0
    fi

    if command -v mst &>/dev/null; then
        local mst_output
        mst_output=$(sudo mst version 2>&1 || true)
        echo_and_log "$mst_output"
        if ! echo "$mst_output" | grep -q "${MFT_VERSION}"; then
            echo_and_log "[WARN] MFT version did not report ${MFT_VERSION}; DOCA packages may have changed package formatting"
        fi
    else
        echo_and_log "[WARN] mst command not found after DOCA tools install"
        FAILED=1
    fi
}

# Start MST (Mellanox Software Tools)
start_mst() {
    echo_and_log "[INFO] Starting MST (Mellanox Software Tools) driver set..."
    execute_or_die sudo mst start
}

#---------------------------------------------------------------------------------------------------------------------------------------
# Verify that NIC_DEV (set in versions.sh per platform) matches the NIC present and exists.
# Uses ibdev2netdev -v to get the chip name and builds the expected pciconf path; compares to NIC_DEV.
# Returns: 0 if device exists and matches NIC_DEV, 1 otherwise.
#---------------------------------------------------------------------------------------------------------------------------------------
check_nic_pciconf_device() {
    local device found=0
    if [[ $DRYRUN -eq 1 ]]; then
        echo_and_log "[DRY-RUN] Would verify NIC device(s): ${NIC_CONFIG_DEVICES:-${NIC_DEV:-auto-detect}}"
        return 0
    fi

    for device in ${NIC_CONFIG_DEVICES:-${NIC_DEV:-}}; do
        found=1
        if [[ ! -e "$device" ]]; then
            echo_and_log "[ERROR] Expected NIC device not found: $device" >&2
            return 1
        fi
        echo_and_log "[INFO] Found expected NIC device: $device"
    done
    [[ $found -eq 1 ]] || { echo_and_log "[ERROR] No NIC device is configured for $PLATFORM"; return 1; }
}

#=======================================================================================================================================
# Configure NIC firmware features required for Aerial CUDA-Accelerated RAN
#=======================================================================================================================================
record_nic_config_power_cycle_required() {
    [[ $DRYRUN -eq 1 ]] && return
    mkdir -p "$(dirname "$NIC_CONFIG_POWER_CYCLE_MARKER")"
    printf '%s\n' "$(cat /proc/sys/kernel/random/boot_id)" > "$NIC_CONFIG_POWER_CYCLE_MARKER"
}

verify_nic_config_power_cycle_completed() {
    [[ ! -f "$NIC_CONFIG_POWER_CYCLE_MARKER" ]] && return 0

    if [[ $DRYRUN -eq 1 ]]; then
        echo_and_log "[DRY-RUN] Would verify the cold power cycle required by pending ConnectX-8 mlxconfig changes"
        return 0
    fi

    local config_boot_id current_boot_id
    config_boot_id=$(cat "$NIC_CONFIG_POWER_CYCLE_MARKER")
    current_boot_id=$(cat /proc/sys/kernel/random/boot_id)
    if [[ "$config_boot_id" == "$current_boot_id" ]]; then
        echo_and_log "[ERROR] ConnectX-8 mlxconfig settings were changed during this boot."
        echo_and_log "[ERROR] Perform a full BMC/host power cycle (not sudo reboot), then re-run make install."
        return 2
    fi

    rm -f "$NIC_CONFIG_POWER_CYCLE_MARKER"
    return 0
}

configure_nic_firmware() {
    check_nic_pciconf_device || { FAILED=1; return 1; }

    local desired_params=(
        "FLEX_PARSER_PROFILE_ENABLE=4"
        "PROG_PARSE_GRAPH=1"
        "REAL_TIME_CLOCK_ENABLE=1"
        "ACCURATE_TX_SCHEDULER=1"
        "CQE_COMPRESSION=1"
    )

    if [[ "$NIC_DEVICE_TYPE" == "BlueField2" || "$NIC_DEVICE_TYPE" == "BlueField3" || "$NIC_DEVICE_TYPE" == "ConnectX8" ]]; then
        desired_params+=(
            "LINK_TYPE_P1=2"
            "LINK_TYPE_P2=2"
        )
    fi

    if [[ "$NIC_DEVICE_TYPE" == "BlueField2" || "$NIC_DEVICE_TYPE" == "BlueField3" ]]; then
        desired_params+=(
            "INTERNAL_CPU_MODEL=1"
            "INTERNAL_CPU_PAGE_SUPPLIER=1"
            "INTERNAL_CPU_ESWITCH_MANAGER=1"
            "INTERNAL_CPU_IB_VPORT0=1"
            "INTERNAL_CPU_OFFLOAD_ENGINE=1"
        )
    fi

    if [[ "$NIC_DEVICE_TYPE" == "BlueField3" ]]; then
        desired_params+=(
            "EXP_ROM_VIRTIO_NET_PXE_ENABLE=0"
            "EXP_ROM_VIRTIO_NET_UEFI_ARM_ENABLE=0"
            "EXP_ROM_VIRTIO_NET_UEFI_x86_ENABLE=0"
            "EXP_ROM_VIRTIO_BLK_UEFI_ARM_ENABLE=0"
            "EXP_ROM_VIRTIO_BLK_UEFI_x86_ENABLE=0"
        )
    fi

    desired_nic_param_regex() {
        case "$1" in
            CQE_COMPRESSION) echo "(AGGRESSIVE|1)" ;;
            PROG_PARSE_GRAPH|REAL_TIME_CLOCK_ENABLE|ACCURATE_TX_SCHEDULER) echo "(True|1)" ;;
            LINK_TYPE_P1|LINK_TYPE_P2) echo "(ETH|2)" ;;
            INTERNAL_CPU_MODEL) echo "(EMBEDDED_CPU|1)" ;;
            INTERNAL_CPU_PAGE_SUPPLIER|INTERNAL_CPU_ESWITCH_MANAGER|INTERNAL_CPU_IB_VPORT0) echo "(EXT_HOST_PF|1)" ;;
            INTERNAL_CPU_OFFLOAD_ENGINE) echo "(DISABLED|1)" ;;
            *) echo "$2" ;;
        esac
    }

    local param_names
    param_names=$(printf '%s\n' "${desired_params[@]}" | cut -d= -f1 | paste -sd'|' -)

    local marker="${_SCRIPT_DIR}/.stamps/nic_config_power_cycle_required"
    if [[ -f "$marker" ]]; then
        local config_boot current_boot
        config_boot=$(cat "$marker" 2>/dev/null || true)
        current_boot=$(cat /proc/sys/kernel/random/boot_id 2>/dev/null || echo unknown)
        if [[ "$config_boot" == "$current_boot" ]]; then
            echo_and_log "[ERROR] BlueField mlxconfig changes require a full BMC/host cold power cycle."
            echo_and_log "[ERROR] Re-run make install after the host returns."
            return 2
        fi
        # A new boot ID proves only that Linux restarted; operators must ensure the
        # documented full BMC/host cold power cycle was performed.
        execute "rm -f '$marker'"
    fi

    local device output entry param set_value desired_regex set_output set_status
    local query_output query_status device_applied_update
    local device_needs_update any_update=0
    local params_to_set=()
    for device in ${NIC_CONFIG_DEVICES:-$NIC_DEV}; do
        params_to_set=()
        device_needs_update=0
        echo_and_log "[INFO] Checking ${NIC_DEVICE_TYPE:-NIC} settings on $device"
        if [[ $DRYRUN -eq 1 ]]; then
            echo_and_log "[DRY-RUN] sudo mlxconfig -d $device q | grep -E '$param_names'"
            echo_and_log "[DRY-RUN] If required: sudo mlxconfig -d $device --yes set <parameter>"
            continue
        fi

        query_output=$(sudo mlxconfig -d "$device" q 2>&1)
        query_status=$?
        if [[ $query_status -ne 0 ]]; then
            echo_and_log "$query_output"
            echo_and_log "[ERROR] Failed to query NIC firmware settings on $device"
            get_system_status
            exit $query_status
        fi
        output=$(echo "$query_output" | grep -E "$param_names" || true)
        echo_and_log "$output"
        for entry in "${desired_params[@]}"; do
            param="${entry%%=*}"
            set_value="${entry#*=}"
            if ! echo "$output" | grep -qE "^[[:space:]]*${param}([[:space:]]|\$)"; then
                echo_and_log "[INFO] $device: $param is not a configurable parameter on this firmware; skipping (assuming fixed/default behavior)"
                continue
            fi
            desired_regex=$(desired_nic_param_regex "$param" "$set_value")
            if ! echo "$output" | grep -qE "${param}.*${desired_regex}"; then
                echo_and_log "[INFO] $device: $param needs update (want $set_value)"
                device_needs_update=1
                params_to_set+=("$entry")
            fi
        done

        if [[ $device_needs_update -eq 0 ]]; then
            echo_and_log "[INFO] $device settings already match the guide"
            continue
        fi

        device_applied_update=0
        for entry in "${params_to_set[@]}"; do
            param="${entry%%=*}"
            echo_and_log "Executing: sudo mlxconfig -d '$device' --yes set '$entry'"
            set_output=$(sudo mlxconfig -d "$device" --yes set "$entry" 2>&1)
            set_status=$?
            echo_and_log "$set_output"
            if [[ $set_status -ne 0 ]]; then
                if echo "$set_output" | grep -qE "Failed to find Param|Unknown Parameter"; then
                    echo_and_log "[WARN] $device: $param is not a configurable parameter on this firmware; skipping (assuming fixed/default behavior)"
                    continue
                fi
                echo_and_log "[ERROR] Command failed with exit code $set_status"
                get_system_status
                exit $set_status
            fi
            device_applied_update=1
        done
        [[ $device_applied_update -eq 1 ]] && any_update=1
    done

    if [[ $any_update -eq 0 && $DRYRUN -eq 0 ]]; then
        return 0
    fi

    if [[ "$NIC_DEVICE_TYPE" == "ConnectX8" ]]; then
        if [[ $DRYRUN -eq 1 ]]; then
            echo_and_log "[DRY-RUN] If ConnectX-8 mlxconfig changes are needed, a full BMC/host power cycle will be required."
            return 0
        fi
        record_nic_config_power_cycle_required
        echo_and_log "[IMPORTANT] ConnectX-8 mlxconfig settings were updated successfully."
        echo_and_log "[IMPORTANT] Perform a full BMC/host power cycle (not sudo reboot), then re-run make install."
        return 2
    fi

    if [[ "$NIC_DEVICE_TYPE" == "BlueField3" ]]; then
        if [[ $DRYRUN -eq 0 ]]; then
            mkdir -p "$(dirname "$marker")"
            cat /proc/sys/kernel/random/boot_id > "$marker"
        fi
        echo_and_log "[IMPORTANT] BlueField mlxconfig changes require a full BMC/host cold power cycle."
        echo_and_log "[IMPORTANT] Re-run make install after the host returns."
        [[ $DRYRUN -eq 1 ]] && return 0
        return 2
    fi

    echo_and_log "[INFO] Resetting $NIC_DEV to activate ConnectX firmware settings"
    execute_or_die "sudo mlxfwreset -d '$NIC_DEV' --yes --level 3 r > /dev/null"
}

# Display version and status information
show_status() {
    if [[ $DRYRUN -eq 1 ]]; then
        local nic_driver="OFED"
        [[ "$INSTALL_DOCA_OFED" == "1" ]] || nic_driver="the inbox mlx5_core driver"
        if [[ "$INSTALL_GPU" == "1" ]]; then
            echo_and_log "[DRY-RUN] Would verify GPU driver ${GPU_DRIVER_VERSION}, Docker, ${nic_driver}, MST, and aerial interface status"
        else
            echo_and_log "[DRY-RUN] Would verify Docker, ${nic_driver}, MST, and aerial interface status"
        fi
        return 0
    fi

    if [[ "$INSTALL_GPU" == "1" ]]; then
        echo_and_log "[INFO] GPU driver version (expected: ${GPU_DRIVER_VERSION}):"
        local gpu_driver_version
        gpu_driver_version=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 || true)
        if [[ -z "$gpu_driver_version" ]]; then
            echo_and_log "[ERROR] GPU driver is not installed or nvidia-smi is unavailable"
            FAILED=1
        else
            echo_and_log "  $gpu_driver_version"
            if [[ "$gpu_driver_version" != "$GPU_DRIVER_VERSION" ]]; then
                echo_and_log "[ERROR] GPU driver version mismatch. Expected ${GPU_DRIVER_VERSION}"
                FAILED=1
            fi
        fi
        echo ""
    fi

    echo_and_log "[INFO] Docker version:"
    local docker_version
    docker_version=$(docker --version 2>/dev/null) || { echo_and_log "[ERROR] Docker is not installed"; FAILED=1; return; }
    echo_and_log "  $docker_version"

    echo ""
    if [[ "$INSTALL_DOCA_OFED" == "1" ]]; then
        echo_and_log "[INFO] OFED version:"
        ofed_info -s || { echo_and_log "[WARN] Could not get OFED version"; FAILED=1; }
    else
        echo_and_log "[INFO] Ubuntu inbox mlx5 driver:"
        modinfo mlx5_core 2>/dev/null | grep -E '^(filename|version):' || {
            echo_and_log "[WARN] Could not verify the inbox mlx5_core driver"
            FAILED=1
        }
    fi

    # Platforms that request PCIe Relaxed Ordering must report it enabled by the loaded driver.
    # The driver only reads the option at load time. The install reloads the modules to apply it;
    # if they were in use and could not be reloaded, this is a warning until the next reboot.
    # --status treats it as a failure.
    if [[ "${NVIDIA_MODULE_OPTIONS:-}" == *NVreg_EnablePCIERelaxedOrderingMode=1* ]]; then
        echo ""
        local ro_mode
        ro_mode=$(grep '^EnablePCIERelaxedOrderingMode:' /proc/driver/nvidia/params 2>/dev/null | awk '{print $2}')
        if [[ "$ro_mode" == "1" ]]; then
            echo_and_log "[INFO] EnablePCIERelaxedOrderingMode: 1"
        else
            echo_and_log "[WARN] EnablePCIERelaxedOrderingMode is '${ro_mode:-unavailable}' in the loaded driver (expected 1); reboot after GPU workloads finish to apply /etc/modprobe.d/nvidia.conf"
            [[ $STATUS_ONLY -eq 1 ]] && FAILED=1
        fi
    fi

    echo ""
    echo_and_log "[INFO] MST version:"
    execute "sudo mst version" || { echo_and_log "[WARN] Could not get MST version"; FAILED=1; }

    echo ""
    echo_and_log "[INFO] MST status:"
    execute "sudo mst status -v" || { echo_and_log "[WARN] Could not get MST status"; FAILED=1; }

    echo ""
    echo_and_log "[INFO] Checking ConnectX link status on aerial interfaces..."

    # Check only the fronthaul interfaces this platform actually provisions. Platforms such
    # as MGX ARC Pro deliberately leave their other ports alone (AERIAL_NET_BUSINFO_REGEX in
    # versions.sh restricts renaming to CX8-0), so a stale aerialNN name left on one of those
    # unprovisioned, uncabled ports must not fail the install. Fall back to discovery when a
    # platform does not declare its fronthaul interfaces.
    local AERIAL_INTERFACES
    if [[ -n "${AERIAL_FH_INTERFACES:-}" ]]; then
        local fh_iface
        AERIAL_INTERFACES=""
        for fh_iface in ${AERIAL_FH_INTERFACES}; do
            if [[ -e "/sys/class/net/${fh_iface}" ]]; then
                AERIAL_INTERFACES+="${fh_iface} "
            fi
        done
    else
        AERIAL_INTERFACES=$(ip -o link show | grep -oE 'aerial0[0-9]+' | sort -u)
    fi

    if [[ -z ${AERIAL_INTERFACES// /} ]]; then
        echo_and_log "[WARN] No aerial fronthaul interfaces found (run 'make net' to create them)"
        return
    fi

    local interfaces_down=1
    for IFACE in $AERIAL_INTERFACES; do
        # Get PCI address for this interface
        local pci_addr
        pci_addr=$(ethtool -i "$IFACE" 2>/dev/null | grep "bus-info" | awk '{print $2}')

        if [[ -z $pci_addr ]]; then
            echo_and_log "[WARN] Could not get PCI address for $IFACE"
            FAILED=1
            continue
        fi

        local mlxlink_output
        mlxlink_output=$(sudo mlxlink -d "$pci_addr" 2>/dev/null) || {
            echo_and_log "[WARN] $IFACE ($pci_addr): mlxlink query failed"
            FAILED=1
            continue
        }

        local state physical_state speed
        state=$(echo "$mlxlink_output" | grep "^State" | awk -F: '{print $2}' | xargs)
        physical_state=$(echo "$mlxlink_output" | grep "^Physical state" | awk -F: '{print $2}' | xargs)
        speed=$(echo "$mlxlink_output" | grep "^Speed" | awk -F: '{print $2}' | xargs)

        if [[ "$state" == *"Active"* ]] && [[ "$physical_state" == *"LinkUp"* || "$physical_state" == *"ETH_AN_FSM_ENABLE"* ]]; then
            interfaces_down=0
            if [[ "$speed" == *"100G"* ]]; then
                echo_and_log "[INFO] $IFACE ($pci_addr): OK - ${speed}, ${physical_state}"
            elif [[ "$speed" == *"10G"* ]]; then
                echo_and_log "[INFO] $IFACE ($pci_addr): OK - ${speed}, ${physical_state} (note: 10G link speed)"
            else
                echo_and_log "[INFO] $IFACE ($pci_addr): OK - ${speed}, ${physical_state}"
            fi
        else
            echo_and_log "[WARN] $IFACE ($pci_addr): ${state}, ${physical_state}, ${speed} (expected: Active, LinkUp or ETH_AN_FSM_ENABLE)"
        fi
    done

    if [[ $interfaces_down -eq 1 ]]; then
        echo_and_log "[ERROR] No aerial interfaces are up"
        FAILED=1
        return
    fi
}

# Track display managers stopped by unload_nvidia_modules so install_gpu_driver can restart them
STOPPED_DISPLAY_MANAGERS=()

# Unload nvidia kernel modules (non-fatal)
unload_nvidia_modules() {
    echo_and_log "[INFO] Attempting to unload nvidia kernel modules..."

    # Refuse to run inside a GUI session before changing any service state: stopping the display
    # manager would kill this terminal and the script, and nothing would restore nvidia-persistenced.
    local dm dm_pid pid ppid
    for dm in gdm3 gdm lightdm sddm xdm; do
        systemctl is-active --quiet "$dm" 2>/dev/null || continue

        # Walk our process ancestry to see if we are a descendant of this display manager.
        dm_pid=$(systemctl show -p MainPID --value "$dm" 2>/dev/null || true)
        [[ -n "$dm_pid" && "$dm_pid" != "0" ]] || continue
        pid=$$
        while [[ $pid -gt 1 ]]; do
            if [[ $pid -eq $dm_pid ]]; then
                echo_and_log "[ERROR] This script is running inside a GUI session managed by $dm (PID $dm_pid)."
                echo_and_log "[ERROR] Stopping $dm would kill your terminal and abort this script mid-install."
                echo_and_log "[ERROR] Please re-run from an SSH session or a virtual console (Ctrl+Alt+F2)."
                exit 1
            fi
            ppid=$(awk '{print $4}' /proc/$pid/stat 2>/dev/null) || break
            [[ "$ppid" == "$pid" ]] && break  # init is its own parent
            pid=$ppid
        done
    done

    # Step 1: Mask and stop nvidia-persistenced — it auto-reloads modules and holds
    # nvidia-modeset open, causing "module in use" errors during rmmod.
    # Both mask (prevents restart) and stop (kills running instance) are required.
    echo_and_log "[INFO] Masking and stopping nvidia-persistenced to prevent module reload..."
    execute "sudo systemctl mask nvidia-persistenced 2>/dev/null || true"
    execute "sudo systemctl stop nvidia-persistenced 2>/dev/null || true"

    # Stop any active display managers — on desktop systems (e.g. DGX Spark with gdm3)
    # the display manager holds the GPU open via Wayland/X11, blocking module unload.
    # On headless servers none of these will be active, so this is a safe no-op there.
    STOPPED_DISPLAY_MANAGERS=()
    for dm in gdm3 gdm lightdm sddm xdm; do
        systemctl is-active --quiet "$dm" 2>/dev/null || continue
        echo_and_log "[INFO] Stopping display manager $dm..."
        execute "sudo systemctl stop $dm || true"
        STOPPED_DISPLAY_MANAGERS+=("$dm")
    done

    # Check if any nvidia modules are currently loaded
    local modules
    modules=$(lsmod | awk '/^[^[:space:]]*(nvidia|nv_|gdrdrv)/ {print $1}')

    if [[ -z $modules ]]; then
        echo_and_log "[INFO] No nvidia kernel modules currently loaded"
        return
    fi

    # Step 2: Unload in the correct dependency order.
    # nvidia_uvm and nvidia_drm are non-fatal (may not be present);
    # nvidia_modeset and nvidia follow after.
    local ordered_modules=(nvidia_uvm nvidia_drm nvidia_modeset nvidia)
    for m in "${ordered_modules[@]}"; do
        if lsmod | grep -q "^${m} "; then
            echo_and_log "[INFO] Unloading $m..."
            if [[ $DRYRUN -eq 1 ]]; then
                echo_and_log "[DRY-RUN] sudo rmmod $m"
            else
                sudo rmmod "$m" 2>/dev/null || true
            fi
        fi
    done

    # Unload any remaining nvidia-related modules not covered by the ordered list
    local remaining
    remaining=$(lsmod | awk '/^[^[:space:]]*(nvidia|nv_|gdrdrv)/ {print $1}')
    for m in $remaining; do
        echo_and_log "[INFO] Unloading remaining module $m..."
        if [[ $DRYRUN -eq 1 ]]; then
            echo_and_log "[DRY-RUN] sudo rmmod $m"
        else
            sudo rmmod "$m" 2>/dev/null || true
        fi
    done

    # Step 3: Verify modules are gone before continuing
    local still_loaded
    still_loaded=$(lsmod | awk '/^[^[:space:]]*(nvidia|nv_|gdrdrv)/ {print $1}')

    if [[ -n $still_loaded ]]; then
        echo_and_log "[WARN] Some nvidia modules could not be unloaded (still in use):"
        echo_and_log "$still_loaded"
        echo_and_log "[INFO] This is OK - continuing with package operations"
        echo_and_log "[INFO] NOTE: Reboot required for driver changes to take full effect"
    else
        echo_and_log "[INFO] All nvidia kernel modules successfully unloaded"
    fi
}
# Restore services stopped by unload_nvidia_modules: unmask+start nvidia-persistenced
# and restart any display managers that were stopped.
restore_gpu_services() {
    echo_and_log "[INFO] Unmasking and restarting nvidia-persistenced..."
    execute "sudo systemctl unmask nvidia-persistenced || true"
    execute "sudo systemctl start nvidia-persistenced || true"

    local dm
    for dm in "${STOPPED_DISPLAY_MANAGERS[@]}"; do
        echo_and_log "[INFO] Restarting display manager $dm..."
        execute "sudo systemctl start $dm || true"
    done
}

# Uninstall GPU drivers
uninstall_drivers() {
    echo_and_log "[INFO] Uninstalling GPU drivers..."

    unload_nvidia_modules
    fix_broken_packages "uninstall"

    # Remove nvidia/gdrdrv packages - find installed packages matching patterns
    echo_and_log "[INFO] Finding installed nvidia/gdrdrv packages..."
    local nvidia_packages
    # Get package names and strip architecture suffix (e.g., :arm64, :amd64)
    # Use ^i. to match any install state (ii=installed, iF=failed, iU=unpacked, etc.)
    # Exclude nvidia-disable-aqc-nic (config package with known broken post-removal script)
    nvidia_packages=$(dpkg -l | \
        grep -E '^i..*(cuda-compat|cuda-drivers|gdrdrv|libnvidia-|libnvsdm|libxnvctrl|nv-docker-gpus|nvidia-compute-utils|nvidia-conf-xconfig|nvidia-container-toolkit|nvidia-dkms|nvidia-driver|nvidia-fabricmanager|nvidia-firmware|nvidia-headless|nvidia-imex|nvidia-kernel|nvidia-modprobe|nvidia-open|nvidia-persistenced|nvidia-settings|nvidia-system-core|nvidia-system-utils|nvidia-utils|nvidia-xconfig|xserver-xorg-video-nvidia|nvidia.*-580|nvidia.*-590)' | \
        grep -v 'nvidia-disable-aqc-nic' | \
        awk '{print $2}' | \
        sed 's/:.*$//' | \
        sort -u || true)

    if [[ -n $nvidia_packages ]]; then
        echo_and_log "[INFO] Removing nvidia packages using dpkg (bypassing dependency checks):"
        echo_and_log "$nvidia_packages"
        # Use dpkg directly to avoid apt trying to resolve dependencies by installing packages
        for pkg in $nvidia_packages; do
            echo_and_log "[INFO] Removing $pkg..."
            execute "sudo dpkg --purge --force-all $pkg"
        done

        autoremove_until_clean
    else
        echo_and_log "[INFO] No nvidia packages found to remove"
    fi

    restore_gpu_services

    echo_and_log "[INFO] GPU driver uninstallation complete"
}

# Install GPU driver
install_gpu_driver() {
    echo_and_log "[INFO] Installing GPU driver ${GPU_DRIVER_VERSION}..."

    # Skip if the correct version is already installed
    local installed_version
    installed_version=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 || true)
    if [[ "$installed_version" == "$GPU_DRIVER_VERSION" ]]; then
        echo_and_log "[INFO] GPU driver ${GPU_DRIVER_VERSION} already installed, skipping"
        return
    fi

    unload_nvidia_modules

    # Download driver if not already present
    if [[ -f "${GPU_DRIVER_FILE}" && -s "${GPU_DRIVER_FILE}" ]]; then
        echo_and_log "[INFO] Using existing ${GPU_DRIVER_FILE} ($(du -h "${GPU_DRIVER_FILE}" | cut -f1))"
    else
        echo_and_log "[INFO] Downloading from ${GPU_DRIVER_URL}..."
        execute_or_die "wget -nv -O ${GPU_DRIVER_FILE} ${GPU_DRIVER_URL}"
    fi

    # Install driver
    echo_and_log "[INFO] Running GPU driver installer..."
    # NOTE: The libglvnd warning from the installer is non-fatal — nvidia-smi working
    # afterwards confirms a successful install.
    execute_or_die sudo sh "${GPU_DRIVER_FILE}" --silent -m kernel-open

    restore_gpu_services

    echo_and_log "[INFO] GPU driver installation complete"
}

# Install GDRCopy driver (GPU Direct RDMA)
install_gdrdrv() {
    if [[ $PLATFORM == "DGX-Spark" ]]; then
        echo_and_log "[INFO] Skipping GDRCopy driver installation on DGX Spark"
        return
    fi

    echo_and_log "[INFO] Installing GDRCopy driver ${GDRDRV_VERSION}..."

    if [[ -f "${GDRDRV_FILE}" && -s "${GDRDRV_FILE}" ]]; then
        echo_and_log "[INFO] Using existing ${GDRDRV_FILE} ($(du -h "${GDRDRV_FILE}" | cut -f1))"
    else
        echo_and_log "[INFO] Downloading GDRCopy driver from ${GDRDRV_URL}..."
        execute_or_die "wget -nv ${GDRDRV_URL}"
    fi

    execute_or_die sudo dpkg -i "${GDRDRV_FILE}"

    echo_and_log "[INFO] GDRCopy driver installation complete"
}

# Configure platform-specific NVIDIA kernel module options.
configure_nvidia_module_options() {
    if [[ -n "${NVIDIA_MODULE_OPTIONS:-}" ]]; then
        echo_and_log "[INFO] Configuring NVIDIA kernel module options for ${PLATFORM}..."
        write_file /etc/modprobe.d/nvidia.conf "$NVIDIA_MODULE_OPTIONS"
        execute_or_die sudo update-initramfs -u -k all
    fi
}

# Apply the PCIe Relaxed Ordering option to the running driver. The driver reads module options
# only when it loads, so reload it instead of waiting for a reboot. Non-fatal: if the modules
# are in use (for example by GPU workloads), the reboot message from show_status applies.
reload_nvidia_modules_for_options() {
    [[ "${NVIDIA_MODULE_OPTIONS:-}" == *NVreg_EnablePCIERelaxedOrderingMode=1* ]] || return 0

    local ro_mode
    ro_mode=$(grep '^EnablePCIERelaxedOrderingMode:' /proc/driver/nvidia/params 2>/dev/null | awk '{print $2}')
    if [[ "$ro_mode" == "1" ]]; then
        echo_and_log "[INFO] PCIe Relaxed Ordering is already enabled in the loaded driver"
        return 0
    fi
    if ! lsmod | grep -q '^nvidia '; then
        echo_and_log "[INFO] nvidia module is not loaded; PCIe Relaxed Ordering applies when it loads"
        return 0
    fi
    if [[ $DRYRUN -eq 1 ]]; then
        echo_and_log "[DRY-RUN] would reload the nvidia kernel modules to apply PCIe Relaxed Ordering"
        return 0
    fi

    echo_and_log "[INFO] Reloading nvidia kernel modules to apply PCIe Relaxed Ordering..."
    # lsmod lists the most recently loaded module first; reverse it to reload dependencies first.
    local loaded_modules m
    loaded_modules=$(lsmod | awk '/^[^[:space:]]*(nvidia|nv_|gdrdrv)/ {print $1}' | tac)

    unload_nvidia_modules
    if lsmod | grep -q '^nvidia '; then
        echo_and_log "[WARN] nvidia module is in use; reboot after GPU workloads finish to apply PCIe Relaxed Ordering"
    fi

    # Load every module that was loaded before, including the ones unloaded ahead of an in-use
    # nvidia module. modprobe of a module that is already loaded is a no-op.
    local failed_modules=""
    for m in $loaded_modules; do
        echo_and_log "[INFO] Loading $m..."
        sudo modprobe "$m" || failed_modules+=" $m"
    done
    restore_gpu_services

    if [[ -n "$failed_modules" ]]; then
        echo_and_log "[ERROR] Could not reload nvidia kernel modules:${failed_modules}"
        get_system_status
        exit 1
    fi
}

# Install rcu_affinity_manager.sh script
install_rcu_affinity_manager() {
    echo_and_log "[INFO] Installing rcu_affinity_manager.sh..."

    local SRC_FILE="${_SCRIPT_DIR}/../infra/rcu_affinity_manager.sh"
    local DST_FILE="/usr/local/bin/rcu_affinity_manager.sh"

    if [[ ! -f $SRC_FILE ]]; then
        echo "============================================"
        echo_and_log "[WARN] rcu_affinity_manager.sh will not be installed because source file not found: $SRC_FILE"
        echo "============================================"
        return
    fi

    copy_file "$SRC_FILE" "$DST_FILE"
    echo_and_log "[INFO] Installed $DST_FILE"
}

# Main execution
main() {
    # Wait for apt/dpkg lock unless this run only shows the status (no apt).
    if [[ $STATUS_ONLY -eq 0 ]]; then
        check_and_release_apt_lock 300 || exit 1
    fi

    # Handle uninstall option
    if [[ $UNINSTALL_DRIVERS -eq 1 ]]; then
        echo_and_log "[INFO] Starting driver removal..."
        echo ""
        uninstall_drivers
        echo ""
        echo "============================================"
        if [[ $FAILED -eq 1 ]]; then
            echo_and_log "[ERROR] Driver removal completed with errors"
            exit 1
        else
            echo_and_log "[INFO] Driver removal completed successfully!"
        fi
        return
    fi

    # Handle docker-only option
    if [[ $DOCKER_ONLY -eq 1 ]]; then
        if [[ "$INSTALL_GPU" == "1" ]]; then
            echo_and_log "[INFO] Installing Docker and NVIDIA Container Toolkit..."
        else
            echo_and_log "[INFO] Installing Docker..."
        fi
        echo ""
        install_docker
        [[ "$INSTALL_GPU" == "1" ]] && install_nvidia_container_toolkit
        echo ""
        echo "============================================"
        if [[ $FAILED -eq 1 ]]; then
            echo_and_log "[ERROR] Docker installation completed with errors"
            exit 1
        else
            echo_and_log "[INFO] Docker installation completed successfully!"
        fi
        return
    fi

    # A normal install or status check must not continue in the same boot after
    # ConnectX-8 mlxconfig changes. On the first run after a cold cycle, this
    # removes the completed marker and resumes the idempotent installation.
    verify_nic_config_power_cycle_completed || return $?

    # Handle status-only option
    if [[ $STATUS_ONLY -eq 1 ]]; then
        echo_and_log "[INFO] Checking driver and interface status..."
        echo ""
        show_status
        echo ""
        echo "============================================"
        if [[ $FAILED -eq 1 ]]; then
            echo_and_log "[ERROR] Status check completed with errors"
            exit 1
        else
            echo_and_log "[INFO] Status check completed successfully!"
        fi
        return
    fi

    echo_and_log "[INFO] Starting driver installation..."

    # Sub-stamp helpers for resumable installs.
    # Each major step group touches a sub-stamp so that if the script is interrupted
    # (e.g., docker group not yet active) and re-run, completed groups are skipped.
    # Sub-stamps share the same .stamps/ directory used by the Makefile.
    local _sub_stamp_dir="${_SCRIPT_DIR}/.stamps"
    _step_done() {
        local step="$1"
        local stamp="${_sub_stamp_dir}/drivers_${step}"
        local dependency
        local dependencies=(
            "${_SCRIPT_DIR}/install_drivers.sh"
            "${_SCRIPT_DIR}/includes.sh"
            "${_VERSIONS_SH}"
        )

        [[ -f "$stamp" ]] || return 1

        if [[ "$step" == "doca" ]]; then
            dependencies+=(
                "${_SCRIPT_DIR}/install_nic_fw.sh"
                "${_SCRIPT_DIR}/../infra/rcu_affinity_manager.sh"
            )
        fi

        for dependency in "${dependencies[@]}"; do
            if [[ -e "$dependency" && "$dependency" -nt "$stamp" ]]; then
                echo_and_log "[INFO] ${stamp##*/} is stale because ${dependency##*/} changed; re-running ${step} step"
                return 1
            fi
        done

        return 0
    }
    _stamp_step() { [[ $DRYRUN -eq 0 ]] && mkdir -p "$_sub_stamp_dir" && touch "${_sub_stamp_dir}/drivers_${1}"; true; }

    # A completed sub-step must not hide newer installer code or version pins.
    local _sub_stamp
    for _sub_stamp in "${_sub_stamp_dir}"/drivers_*; do
        [[ -e "$_sub_stamp" ]] || continue
        if [[ "${_SCRIPT_DIR}/install_drivers.sh" -nt "$_sub_stamp" \
              || "${_SCRIPT_DIR}/install_nic_fw.sh" -nt "$_sub_stamp" \
              || "${_SCRIPT_DIR}/../../cuPHY-CP/container/versions.sh" -nt "$_sub_stamp" ]]; then
            echo_and_log "[INFO] Removing stale driver sub-stamp: $_sub_stamp"
            [[ $DRYRUN -eq 0 ]] && rm -f "$_sub_stamp"
        fi
    done

    # These are idempotent / fast — run every time
    fix_broken_packages "install"
    setup_apt_repositories
    install_docker

    # Group 1: DOCA + NIC firmware (download-heavy, skip if already done)
    if _step_done "doca"; then
        echo_and_log "[INFO] Skipping DOCA/NIC firmware install (sub-stamp exists)"
    else
        if _step_done "doca_packages"; then
            echo_and_log "[INFO] Skipping DOCA package install (sub-stamp exists)"
        else
            install_doca_host
            # Ensure mlx5 RDMA modules load at boot (required for GPUDirect)
            write_file /etc/modules-load.d/mlx5.conf << 'EOF'
mlx5_ib
ib_uverbs
EOF
            _stamp_step "doca_packages"

        fi

        start_mst
        local nic_fw_opts=()
        [[ $DRYRUN -eq 1 ]] && nic_fw_opts+=(--dry-run)
        [[ $VERBOSE -eq 1 ]] && nic_fw_opts+=(--verbose)
        "${_SCRIPT_DIR}/install_nic_fw.sh" "${nic_fw_opts[@]}"
        local nic_fw_rc=$?
        [[ $nic_fw_rc -eq 0 ]] || return "$nic_fw_rc"
        configure_nic_firmware
        local nic_config_rc=$?
        [[ $nic_config_rc -eq 0 ]] || return "$nic_config_rc"
        install_rcu_affinity_manager
        _stamp_step "doca"
    fi

    # Group 2: GPU driver + GDRCopy (download-heavy, skip if already done)
    if [[ "$INSTALL_GPU" != "1" ]]; then
        echo_and_log "[INFO] GPU-less platform: skipping GPU driver and GDRCopy"
    elif _step_done "gpu"; then
        echo_and_log "[INFO] Skipping GPU driver / GDRCopy install (sub-stamp exists)"
    else
        install_gpu_driver
        configure_nvidia_module_options
        reload_nvidia_modules_for_options
        install_gdrdrv
        if [[ -n "${MIG_MODE:-}" ]]; then
            execute_or_die "sudo nvidia-smi -mig '$MIG_MODE'"
        fi
        _stamp_step "gpu"
    fi

    # Group 3: NVIDIA container toolkit + Docker verification
    # This is the step that requires docker group membership to be active.
    # If it failed on a previous run (e.g., user not yet in docker group),
    # log out, log back in, then re-run make drivers to retry only this step.
    if [[ "$INSTALL_GPU" != "1" ]]; then
        echo_and_log "[INFO] GPU-less platform: skipping NVIDIA Container Toolkit"
    elif _step_done "toolkit"; then
        echo_and_log "[INFO] Skipping NVIDIA container toolkit install (sub-stamp exists)"
    else
        install_nvidia_container_toolkit
        _stamp_step "toolkit"
    fi

    echo ""
    echo "============================================"
    echo_and_log "Installation complete! Displaying status..."
    echo "============================================"
    echo ""

    show_status

    echo ""
    echo "============================================"
    if [[ $FAILED -eq 1 ]]; then
        echo_and_log "[ERROR] Driver installation completed with errors"
        exit 1
    elif [[ $NIC_CONFIG_POWER_CYCLE_REQUIRED -eq 1 ]]; then
        echo_and_log "[IMPORTANT] Driver components installed, but a ConnectX-8 cold power cycle is required."
        return 2
    else
        echo_and_log "[INFO] Driver installation completed successfully!"
    fi
    echo "============================================"
}

main "$@"
