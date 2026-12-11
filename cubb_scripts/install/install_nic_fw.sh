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

# Install and verify NIC firmware declared by versions.sh.
# BlueField-3 platforms install a BFB through every configured rshim device.
# ConnectX-7/8 platforms select a firmware image by each NIC's PSID from the
# firmware directory (NIC_FW_BUNDLE_DIR) and flash it with flint. An image with a
# public download URL in versions.sh (DGX Spark) is downloaded into that directory
# when it is missing. The other images come from a separately distributed bundle
# that must be unpacked there before installing.

_SCRIPT_DIR="$(dirname "${BASH_SOURCE[0]}")"
[[ -f "$_SCRIPT_DIR/includes.sh" ]] && source "$_SCRIPT_DIR/includes.sh" || { echo "ERROR: includes.sh not found: $_SCRIPT_DIR/includes.sh" >&2; exit 1; }

usage() {
    echo "Usage: $0 [OPTIONS]"
    echo ""
    echo "Install or verify the platform NIC firmware"
    echo ""
    echo "Options:"
    echo "  --dry-run        Show commands without executing"
    echo "  --verbose        Print commands before executing"
    echo "  --check          Verify the exact final firmware version only"
    echo "  --rshim=N        Override the configured rshim list with rshimN"
    echo "  -h, --help       Show this help message"
    exit "${1:-0}"
}

CHECK_ONLY=0
RSHIM_NUMS="${BFB_RSHIMS:-}"
NIC_FW_BUNDLE_DIR="${NIC_FW_BUNDLE_DIR:-${_SCRIPT_DIR}/nic_fw_bundle}"
NIC_FW_RESTART_MARKER="${_SCRIPT_DIR}/.stamps/nic_fw_power_cycle_required"

parse_nic_fw_args() {
    parse_common_args "$@"
    verify_secure_boot_disabled
    set -- "${REMAINING_ARGS[@]}"
    while [[ $# -gt 0 ]]; do
        case $1 in
            --check) CHECK_ONLY=1; shift ;;
            --rshim=*) RSHIM_NUMS="${1#*=}"; shift ;;
            --rshim)
                if [[ $# -lt 2 || -z "${2:-}" || "$2" == -* ]]; then
                    echo "Missing value for --rshim" >&2
                    usage 1
                fi
                RSHIM_NUMS="$2"
                shift 2
                ;;
            -h|--help) usage ;;
            *) echo "Unknown option: $1" >&2; usage 1 ;;
        esac
    done
}

current_boot_id() {
    cat /proc/sys/kernel/random/boot_id 2>/dev/null || echo unknown
}

check_pending_firmware_restart() {
    [[ -f "$NIC_FW_RESTART_MARKER" ]] || return 0

    local flash_boot current_boot
    flash_boot=$(cat "$NIC_FW_RESTART_MARKER" 2>/dev/null || true)
    current_boot=$(current_boot_id)
    if [[ "$flash_boot" == "$current_boot" ]]; then
        if [[ "$PLATFORM" == "DGX-Spark" ]]; then
            echo_and_log "[ERROR] NIC firmware was updated during this boot. Reboot the host, then re-run make install."
        else
            echo_and_log "[ERROR] NIC firmware was updated during this boot. A full BMC/host cold power cycle is required."
            echo_and_log "[ERROR] A warm reboot is not sufficient. Re-run make install after the host returns."
        fi
        return 2
    fi

    if [[ "$PLATFORM" != "DGX-Spark" ]]; then
        # A new boot ID proves only that Linux restarted; operators must ensure
        # the documented full BMC/host cold power cycle was performed.
        echo_and_log "[INFO] Detected a new boot after the NIC firmware update; ensure the required cold power cycle was performed"
    else
        echo_and_log "[INFO] Detected the required reboot after the NIC firmware update"
    fi
    execute "rm -f '$NIC_FW_RESTART_MARKER'"
}

firmware_devices() {
    if [[ -n "${NIC_CONFIG_DEVICES:-}" ]]; then
        printf '%s\n' $NIC_CONFIG_DEVICES
    elif [[ -n "${NIC_DEV:-}" ]]; then
        printf '%s\n' "$NIC_DEV"
    fi
}

get_fw_version() {
    local device="$1"
    if [[ $DRYRUN -eq 1 ]]; then
        echo_and_log "[DRY-RUN] sudo mlxfwmanager -d $device --query (would report current firmware)" >&2
        return 1
    fi

    sudo mlxfwmanager -d "$device" --query 2>/dev/null \
        | awk '$1 == "FW" { print $2; exit }'
}

check_nic_psid() {
    [[ -n "${NIC_PSID:-}" ]] || return 0

    local device actual failed=0
    while read -r device; do
        [[ -n "$device" ]] || continue
        if [[ $DRYRUN -eq 1 ]]; then
            echo_and_log "[DRY-RUN] Would verify $device PSID is $NIC_PSID"
            continue
        fi
        if [[ ! -e "$device" ]]; then
            echo_and_log "[ERROR] Expected NIC device not found: $device"
            failed=1
            continue
        fi
        actual=$(sudo mlxfwmanager -d "$device" --query 2>/dev/null \
            | awk -F: '/PSID/ {gsub(/^[[:space:]]+|[[:space:]]+$/, "", $2); print $2; exit}')
        if [[ "$actual" != "$NIC_PSID" ]]; then
            echo_and_log "[ERROR] $device PSID is ${actual:-unknown}; this profile only supports $NIC_PSID"
            failed=1
        else
            echo_and_log "[INFO] $device PSID: $actual"
        fi
    done < <(firmware_devices)
    return "$failed"
}

check_nic_fw_version() {
    if [[ -z "${NIC_FW_VERSION:-}" ]]; then
        echo_and_log "[INFO] No explicit NIC firmware target is defined for $PLATFORM; check skipped"
        return 0
    fi

    local device current failed=0 found=0
    echo_and_log "[INFO] Verifying NIC firmware target ${NIC_FW_VERSION}"
    while read -r device; do
        [[ -n "$device" ]] || continue
        found=1
        current=$(get_fw_version "$device" || true)
        if [[ $DRYRUN -eq 1 ]]; then
            echo_and_log "[DRY-RUN] $device firmware state is unknown; update path will be shown"
            failed=1
        elif [[ "$current" == "$NIC_FW_VERSION" ]]; then
            echo_and_log "[INFO] $device firmware: $current (expected)"
        else
            echo_and_log "[WARN] $device firmware: ${current:-unknown}; expected $NIC_FW_VERSION"
            failed=1
        fi
    done < <(firmware_devices)

    if [[ $found -eq 0 ]]; then
        echo_and_log "[ERROR] No NIC devices are configured for $PLATFORM"
        return 1
    fi
    return "$failed"
}

download_bfb() {
    if [[ -f "$BFB_FILE" && -s "$BFB_FILE" ]]; then
        echo_and_log "[INFO] Using existing $BFB_FILE ($(du -h "$BFB_FILE" | cut -f1))"
    else
        echo_and_log "[INFO] Downloading $BFB_FILE from $BFB_URL"
        execute_or_die "wget -nv -O '$BFB_FILE' '$BFB_URL'"
    fi
}

rshims_ready() {
    local num
    for num in $RSHIM_NUMS; do
        [[ -d "/dev/rshim${num}" ]] || return 1
    done
}

# Inspect only this restart's logs by filtering journalctl with the invocation ID,
# so an old drop-mode event from a previous service run cannot trigger force.
# Return 0 for drop mode, 1 for no drop mode, and 2 if logs cannot be checked.
rshim_startup_drop_mode() {
    local invocation logs attempt
    invocation=$(sudo systemctl show rshim --property=InvocationID --value) || return 2
    if [[ ! "$invocation" =~ ^[[:xdigit:]]{32}$ ]]; then
        echo_and_log "[WARN] Cannot identify the restarted rshim service invocation"
        return 2
    fi
    # The daemon can report drop mode a few seconds after systemctl returns.
    for ((attempt=0; attempt<5; attempt++)); do
        sleep 1
        logs=$(sudo journalctl -u rshim "_SYSTEMD_INVOCATION_ID=$invocation" --no-pager -o cat) || return 2
        if grep -qi 'drop mode' <<< "$logs"; then
            echo_and_log "$logs"
            return 0
        fi
    done
    return 1
}

wait_for_rshims() {
    local attempt
    for ((attempt=0; attempt<30; attempt++)); do
        rshims_ready && return 0
        sleep 1
    done
    return 1
}

rshim_diagnostics() {
    execute "sudo systemctl status rshim --no-pager"
    execute "sudo journalctl -u rshim -n 50 --no-pager"
}

install_bfb() {
    local rshim_num rshim_dev startup_status=0

    execute_or_die "sudo systemctl restart rshim"
    if [[ $DRYRUN -eq 1 ]]; then
        echo_and_log "[DRY-RUN] Would poll this rshim restart's logs for drop mode for up to 5 seconds"
        echo_and_log "[DRY-RUN] On drop mode, stop rshim and run rshim -F -l 3 (leave the forced daemon running until the cold power cycle); otherwise continue to bfb-install"
    else
        rshim_startup_drop_mode || startup_status=$?
        if [[ $startup_status -eq 2 ]]; then
            echo_and_log "[WARN] Cannot inspect rshim startup logs; continuing without forcing ownership"
        fi
    fi
    if [[ $DRYRUN -eq 0 && $startup_status -eq 0 ]]; then
        echo_and_log "[WARN] rshim startup logs report drop mode; forcing host ownership"
        rshim_diagnostics
        execute_or_die "sudo systemctl stop rshim"
        execute_or_die "sudo rshim -F -l 3"
        echo_and_log "[INFO] Leaving the forced rshim daemon running until the required cold power cycle"
    fi
    # Wait for every configured /dev/rshimN directory before flashing any card.
    if [[ $DRYRUN -eq 0 ]] && ! wait_for_rshims; then
        echo_and_log "[ERROR] Missing configured rshim device(s): $RSHIM_NUMS; BFB installation aborted"
        rshim_diagnostics
        return 1
    fi

    for rshim_num in $RSHIM_NUMS; do
        rshim_dev="/dev/rshim${rshim_num}"
        echo_and_log "[INFO] Installing $BFB_FILE through $rshim_dev"
        execute_or_die "sudo bfb-install -r '$rshim_dev' -b '$BFB_FILE'"
    done

    local wait_seconds="${BFB_WAIT_SECONDS:-120}"
    echo_and_log "[INFO] Allowing BlueField initialization to finish (${wait_seconds}s)"
    if [[ $DRYRUN -eq 1 ]]; then
        echo_and_log "[DRY-RUN] sleep $wait_seconds"
    else
        sleep "$wait_seconds"
    fi
}

record_firmware_restart_required() {
    if [[ $DRYRUN -eq 1 ]]; then
        if [[ "$PLATFORM" == "DGX-Spark" ]]; then
            echo_and_log "[DRY-RUN] Would record that a host reboot is required"
        else
            echo_and_log "[DRY-RUN] Would record that a full cold power cycle is required"
        fi
        return
    fi
    mkdir -p "$(dirname "$NIC_FW_RESTART_MARKER")"
    current_boot_id > "$NIC_FW_RESTART_MARKER"
}

select_nic_fw_image() {
    local psid="$1" name
    case "$psid" in
        NVD0000000087) name="${NIC_FW_FILE_NVD0000000087:-}" ;;
        NVD0000000141) name="${NIC_FW_FILE_NVD0000000141:-}" ;;
        *)
            echo_and_log "[ERROR] Unsupported NIC PSID: ${psid:-unknown}"
            return 1
            ;;
    esac
    if [[ -z "$name" ]]; then
        echo_and_log "[ERROR] No ${NIC_FW_VERSION} firmware image configured for PSID $psid on $PLATFORM"
        return 1
    fi
    SELECTED_NIC_FW_FILE="${NIC_FW_BUNDLE_DIR}/${name}"
    SELECTED_NIC_FW_URL=""
    SELECTED_NIC_FW_SHA256=""
    case "$psid" in
        NVD0000000087)
            SELECTED_NIC_FW_URL="${NIC_FW_URL_NVD0000000087:-}"
            SELECTED_NIC_FW_SHA256="${NIC_FW_SHA256_NVD0000000087:-}"
            ;;
    esac
}

# The public firmware download is covered by NVIDIA's host NIC firmware EULA. Interactive runs
# are asked to accept it; a non-interactive run must set NIC_FW_ACCEPT_EULA=yes.
accept_nic_fw_eula() {
    local eula="${NIC_FW_EULA_URL:-https://networking-docs.nvidia.com/hostnicfweula}" answer
    echo_and_log "[INFO] The NIC firmware is downloaded from NVIDIA and is licensed under the NVIDIA host NIC firmware EULA:"
    echo_and_log "[INFO]   $eula"
    if [[ "${NIC_FW_ACCEPT_EULA:-}" == "yes" ]]; then
        echo_and_log "[INFO] EULA accepted with NIC_FW_ACCEPT_EULA=yes"
        return 0
    fi
    if [[ -t 0 ]]; then
        read -r -p "Do you accept the EULA and download the firmware? y/n " answer
        [[ "$answer" == "y" ]] && return 0
        echo_and_log "[ERROR] EULA not accepted; the firmware was not downloaded"
        return 1
    fi
    echo_and_log "[ERROR] Read the EULA, then re-run with NIC_FW_ACCEPT_EULA=yes to accept it and download the firmware"
    return 1
}

# Download the zip from $2, check its sha256 ($3) and extract the image $1 (a path in NIC_FW_BUNDLE_DIR).
fetch_nic_fw_image() {
    local image="$1" url="$2" sha256="$3"
    local dir name zip actual
    dir=$(dirname "$image")
    name=$(basename "$image")
    if [[ -z "$sha256" ]]; then
        echo_and_log "[ERROR] No sha256 is configured for $url"
        return 1
    fi
    command -v unzip >/dev/null 2>&1 || { echo_and_log "[ERROR] unzip is required to extract the NIC firmware"; return 1; }
    accept_nic_fw_eula || return 1
    mkdir -p "$dir" || return 1
    zip=$(mktemp "$dir/.download.XXXXXX") || return 1
    echo_and_log "[INFO] Downloading $url"
    if ! wget -nv -O "$zip" "$url"; then
        rm -f "$zip"
        echo_and_log "[ERROR] Download of $url failed"
        return 1
    fi
    actual=$(sha256sum "$zip" | awk '{print $1}')
    if [[ "$actual" != "$sha256" ]]; then
        rm -f "$zip"
        echo_and_log "[ERROR] sha256 of the download is $actual; expected $sha256"
        return 1
    fi
    # Extract to a temporary name and rename, so an interrupted extraction never leaves a partial image
    # that the next run would take for a complete one.
    if ! unzip -p "$zip" "$name" > "$zip.img" || [[ ! -s "$zip.img" ]]; then
        rm -f "$zip" "$zip.img"
        echo_and_log "[ERROR] Could not extract $name from the downloaded zip"
        return 1
    fi
    rm -f "$zip"
    mv -f "$zip.img" "$image"
}

install_nic_firmware() {
    local device query psid current image_query image_psid image_version i
    local devices=() psids=() files=() versions=() urls=() sha256s=()
    local needs_update=0
    if [[ $DRYRUN -eq 1 ]]; then
        echo_and_log "[DRY-RUN] MST must be installed and running to query each NIC's PSID and determine its firmware image; NIC queries are skipped during dry-run."
        for device in $NIC_FW_DEVICES; do
            echo_and_log "[DRY-RUN] Would query $device, select its firmware image by PSID, and install firmware $NIC_FW_VERSION if needed."
        done
        return 0
    fi
    # Resolve every NIC before checking the bundle or flashing.
    for device in $NIC_FW_DEVICES; do
        query=$(sudo flint -d "$device" q) || return 1
        psid=$(printf '%s\n' "$query" | awk '$1 == "PSID:" {print $2; exit}')
        current=$(printf '%s\n' "$query" | awk '$1 == "FW" && $2 == "Version:" {print $3; exit}')
        [[ -n "$current" ]] || { echo_and_log "[ERROR] Cannot read firmware version on $device"; return 1; }
        select_nic_fw_image "$psid" || return 1
        devices+=("$device")
        psids+=("$psid")
        versions+=("$current")
        files+=("$SELECTED_NIC_FW_FILE")
        urls+=("$SELECTED_NIC_FW_URL")
        sha256s+=("$SELECTED_NIC_FW_SHA256")
        echo_and_log "[INFO] $device PSID=$psid current=$current target=$NIC_FW_VERSION image=${SELECTED_NIC_FW_FILE##*/}"
        [[ "$current" == "$NIC_FW_VERSION" ]] || needs_update=1
    done
    [[ ${#devices[@]} -gt 0 ]] || { echo_and_log "[ERROR] No NIC devices configured"; return 1; }
    [[ $needs_update -eq 1 ]] || return 0
    [[ $CHECK_ONLY -eq 0 ]] || return 1

    # Validate all needed images before the first burn. Never force a PSID change.
    for ((i=0; i<${#devices[@]}; i++)); do
        [[ "${versions[i]}" != "$NIC_FW_VERSION" ]] || continue
        if [[ ! -s "${files[i]}" && -n "${urls[i]}" ]]; then
            fetch_nic_fw_image "${files[i]}" "${urls[i]}" "${sha256s[i]}" || return 1
        fi
        if [[ ! -s "${files[i]}" ]]; then
            echo_and_log "[ERROR] Firmware image not found: ${files[i]}"
            echo_and_log "[ERROR] Download the NIC firmware bundle (zip) and unzip it so the image files are directly in:"
            echo_and_log "[ERROR]   $NIC_FW_BUNDLE_DIR"
            echo_and_log "[ERROR] The directory can be changed with NIC_FW_BUNDLE_DIR."
            return 1
        fi
        image_query=$(flint -i "${files[i]}" q) || return 1
        image_psid=$(printf '%s\n' "$image_query" | awk '$1 == "PSID:" {print $2; exit}')
        image_version=$(printf '%s\n' "$image_query" | awk '$1 == "FW" && $2 == "Version:" {print $3; exit}')
        if [[ "$image_psid" != "${psids[i]}" || "$image_version" != "$NIC_FW_VERSION" ]]; then
            echo_and_log "[ERROR] ${files[i]} has PSID=$image_psid version=$image_version; expected ${psids[i]} / $NIC_FW_VERSION"
            return 1
        fi
    done
    for ((i=0; i<${#devices[@]}; i++)); do
        [[ "${versions[i]}" != "$NIC_FW_VERSION" ]] || continue
        echo_and_log "[INFO] Flashing $NIC_FW_VERSION (${psids[i]}) to ${devices[i]}"
        execute_or_die "sudo flint -d $(printf '%q' "${devices[i]}") -i $(printf '%q' "${files[i]}") -y b"
        # Preserve the restart requirement even if a later NIC fails to flash.
        record_firmware_restart_required
    done
    if [[ "$PLATFORM" == "DGX-Spark" ]]; then
        echo_and_log "[IMPORTANT] NIC firmware was updated; reboot the host, then re-run make install."
    else
        echo_and_log "[IMPORTANT] NIC firmware was updated; perform a full BMC/host cold power cycle, then re-run make install."
    fi
    return 2
}

main() {
    parse_nic_fw_args "$@"
    echo "============================================"
    echo_and_log "NIC Firmware Installation"
    echo_and_log "Platform: $PLATFORM"
    echo_and_log "Target:   ${NIC_FW_VERSION:-package managed}"
    echo_and_log "BFB:      ${BFB_FILE:-not used}"
    echo "============================================"

    check_pending_firmware_restart || exit $?
    # mlxfwmanager requires the /dev/mst device nodes created by MST, including
    # when this script is invoked directly by make check after a reboot.
    execute_or_die "sudo mst start"
    case "${NIC_DEVICE_TYPE:-}" in
        ConnectX7|ConnectX8)
            install_nic_firmware
            return $?
            ;;
    esac
    check_nic_psid || return 1

    if check_nic_fw_version; then
        echo_and_log "[INFO] NIC firmware is at the documented target"
        exit 0
    fi

    if [[ $CHECK_ONLY -eq 1 ]]; then
        exit 1
    fi

    if [[ -z "${BFB_FILE:-}" ]]; then
        if [[ $DRYRUN -eq 1 ]]; then
            echo_and_log "[DRY-RUN] mlnx-fw-updater would install the compatible image; make check will require ${NIC_FW_VERSION:-the documented target}"
            return 0
        fi
        # Installing mlnx-fw-updater attempts a firmware update in its post-install
        # script. The firmware version is still mismatched, so retry the updater and
        # verify the documented target below.
        echo_and_log "[INFO] Updating ConnectX firmware with mlnx-fw-updater"
        execute "sudo mlnx-fw-updater"
        if check_nic_fw_version; then
            echo_and_log "[INFO] NIC firmware is now at the documented target"
            return 0
        fi
        echo_and_log "[ERROR] mlnx-fw-updater did not install the documented firmware target ${NIC_FW_VERSION:-unknown}"
        return 1
    fi
    if [[ -z "$RSHIM_NUMS" ]]; then
        echo_and_log "[ERROR] BFB_RSHIMS is empty for BlueField platform $PLATFORM"
        return 1
    fi

    download_bfb || return $?
    install_bfb || return $?
    record_firmware_restart_required

    echo ""
    echo_and_log "[IMPORTANT] The BFB was installed on rshim device(s): $RSHIM_NUMS"
    echo_and_log "[IMPORTANT] Perform a full BMC/host cold power cycle, then re-run make install."
    [[ $DRYRUN -eq 1 ]] && return 0
    return 2
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    main "$@"
fi
