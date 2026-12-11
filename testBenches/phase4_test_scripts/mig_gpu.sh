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

# Put the DU's GPU into, or back out of, a single-instance MIG layout.
#
#   --status              print the MIG state; changes nothing
#   --check off           exit 0 only if MIG is off now and after reboot, with
#                         no GPU instances (a GPU without MIG support passes);
#                         changes nothing
#   --reset [--wait SEC]  destroy every instance and turn MIG off. Does nothing
#                         when the GPU is already clean. With --wait, keep
#                         retrying for SEC seconds while another client still
#                         holds an instance.
#   --enable PROFILE      from a clean GPU: turn MIG on, create one GPU instance
#                         with its compute instance, print its MIG UUID on stdout
#
# --gpu <index|UUID|PCI address> selects the GPU. Without it: the only GPU on
# a single-GPU host, else the RAN GPU of an MGX DU (CUPHY_HOST_TYPE=_MGX1).
# Any other multi-GPU host must pass --gpu. No other GPU is ever touched.
#
# This script runs inside the Phase 4 containers, which are privileged. It
# never resets the GPU, reboots, or changes persistence mode. A failure prints
# one line starting with MIG_<ACTION>_FAILED on stderr and exits 1.
# Exit status: 0 success, 1 failed or refused, 2 usage error.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=select_du_gpu.sh
source "$SCRIPT_DIR/select_du_gpu.sh"

ACTION=""
CHECK_TARGET=""
PROFILE=""
WAIT_SECONDS=0
GPU_ARG=""

usage() {
    cat <<EOF
Usage: $(basename "$0") <action> [--gpu <index|UUID|PCI address>]

Actions:
  --status               print the MIG state
  --check off            exit 0 only if MIG is off with no instances
  --reset [--wait SEC]   destroy all instances and turn MIG off
  --enable <profile>     create one instance (e.g. 1g.16gb); print its MIG UUID
EOF
}

usage_error() { echo "Error: $*" >&2; usage >&2; exit 2; }
info() { echo "$*" >&2; }
die() { echo "MIG_${ACTION^^}_FAILED: $*" >&2; exit 1; }

# ---------------------------------------------------------------------------
# Pure parsers: text in, values out. No nvidia-smi calls.
# ---------------------------------------------------------------------------

# "nvidia-smi mig -lgi" table on stdin -> one "<profile> <gpu-instance-id>" per line.
parse_instances() {
    sed -nE 's/^\|[[:space:]]*[0-9]+[[:space:]]+MIG[[:space:]]+([^[:space:]]+)[[:space:]]+[0-9]+[[:space:]]+([0-9]+)[[:space:]].*/\1 \2/p'
}

# "nvidia-smi -L" on stdin, parent GPU UUID in $1 -> that GPU's MIG device UUIDs.
parse_mig_devices() {
    awk -v parent="$1" '
        /^GPU [0-9]+:/ { in_parent = index($0, "(UUID: " parent ")") > 0; next }
        in_parent && match($0, /MIG-[0-9a-fA-F-]+/) { print substr($0, RSTART, RLENGTH) }'
}

# "nvidia-smi mig -lgip" table on stdin, profile in $1 -> success if offered.
parse_profile_offered() {
    awk -v profile="$1" '$3 == "MIG" && $4 == profile { found = 1 } END { exit !found }'
}

# ---------------------------------------------------------------------------
# Imperative shell: talks to nvidia-smi.
# ---------------------------------------------------------------------------

SUDO=""
[[ $EUID -eq 0 ]] || SUDO="sudo -n"

smi_mutate() { $SUDO nvidia-smi "$@"; }

resolve_gpu() {
    local selector="$GPU_ARG" all count
    if [[ -z "$selector" ]]; then
        all=$(nvidia-smi --query-gpu=uuid --format=csv,noheader) || die "cannot list GPUs"
        count=$(grep -c . <<< "$all" || true)
        if [[ "$count" -eq 1 ]]; then
            selector="$all"
        elif [[ "${CUPHY_HOST_TYPE:-}" == "_MGX1" ]]; then
            selector="$_DU_GPU_MGX_RAN_BDF"
        else
            die "host has $count GPUs and is not an MGX DU; select one with --gpu"
        fi
    fi
    GPU_UUID=$(nvidia-smi -i "$selector" --query-gpu=uuid --format=csv,noheader) \
        || die "cannot find GPU '$selector'"
    [[ "$GPU_UUID" =~ ^GPU-[0-9a-fA-F-]{36}$ ]] || die "unexpected GPU identity '$GPU_UUID'"
}

mig_current() { nvidia-smi -i "$GPU_UUID" --query-gpu=mig.mode.current --format=csv,noheader; }
mig_pending() { nvidia-smi -i "$GPU_UUID" --query-gpu=mig.mode.pending --format=csv,noheader; }

# One "<profile> <id>" line per GPU instance. Only meaningful while MIG is on.
# An enabled GPU without instances makes the driver exit 6 instead of printing
# an empty table.
gpu_instances() {
    local out rc=0
    out=$(smi_mutate mig -i "$GPU_UUID" -lgi 2>&1) || rc=$?
    if [[ $rc -ne 0 ]]; then
        [[ $rc -eq 6 && "$out" == *"No GPU instances found"* ]] && return 0
        die "cannot list GPU instances: $out"
    fi
    parse_instances <<< "$out"
}

# Instances that exist right now: none while MIG is off.
current_instances() {
    [[ "$(mig_current)" == "Enabled" ]] || return 0
    gpu_instances
}

mig_devices() { nvidia-smi -L | parse_mig_devices "$GPU_UUID"; }

# GPUs without MIG support report the mode as N/A.
mig_unsupported() { [[ "$(mig_current)" == *N/A* ]]; }

is_clean() {
    mig_unsupported && return 0
    [[ "$(mig_current)" == "Disabled" && "$(mig_pending)" == "Disabled" && -z "$(current_instances)" ]]
}

# Print a "nvidia-smi mig" listing as nvidia-smi formats it, or "none".
show_listing() {
    local out rc=0
    out=$(smi_mutate mig -i "$GPU_UUID" "$1" 2>&1) || rc=$?
    if [[ $rc -eq 0 ]]; then
        info "$out"
    elif [[ $rc -eq 6 && "$out" == *"Not Found"* ]]; then
        info "  none"
    else
        die "cannot list $2: $out"
    fi
}

do_status() {
    info "GPU: $GPU_UUID"
    info "MIG mode: current=$(mig_current) pending=$(mig_pending)"
    if mig_unsupported; then
        info "This GPU does not support MIG"
    elif [[ "$(mig_current)" == "Enabled" ]]; then
        info "GPU instances:"
        show_listing -lgi "GPU instances"
        info "Compute instances:"
        show_listing -lci "compute instances"
        info "MIG devices: $(mig_devices | tr '\n' ' ')"
    fi
}

do_check_off() {
    is_clean || die "GPU $GPU_UUID is not MIG-off (current=$(mig_current) pending=$(mig_pending) instances=$(current_instances | tr '\n' ';'))"
}

destroy_instances_once() {
    # Compute instances first, then their GPU instances. Either may report
    # nothing to destroy or "In use by another client"; the listing decides.
    smi_mutate mig -i "$GPU_UUID" -dci >&2 || true
    smi_mutate mig -i "$GPU_UUID" -dgi >&2 || true
}

do_reset() {
    local deadline=$((SECONDS + WAIT_SECONDS)) remaining
    mig_unsupported && { info "GPU $GPU_UUID has no MIG support; nothing to reset"; return 0; }
    if [[ "$(mig_current)" == "Enabled" ]]; then
        # Destroy only when something exists; nvidia-smi reports "Not Found" otherwise.
        remaining=$(gpu_instances)
        while [[ -n "$remaining" ]]; do
            destroy_instances_once
            remaining=$(gpu_instances)
            [[ -z "$remaining" ]] && break
            if [[ $SECONDS -ge $deadline ]]; then
                die "GPU instances remain ($(tr '\n' ';' <<< "$remaining")); another process still holds the GPU"
            fi
            sleep 2
        done
    fi
    # Reached only with no instances left, so the mode change cannot be left
    # pending behind a GPU reset.
    if [[ "$(mig_current)" != "Disabled" || "$(mig_pending)" != "Disabled" ]]; then
        info "Turning MIG mode off"
        smi_mutate -i "$GPU_UUID" -mig 0 >&2 || die "nvidia-smi -mig 0 failed"
    fi
    is_clean || die "MIG still on after reset (current=$(mig_current) pending=$(mig_pending)); a GPU reset or reboot is needed and this script does neither"
    info "MIG is off on $GPU_UUID"
}

do_enable() {
    local instances devices
    mig_unsupported && die "GPU $GPU_UUID does not support MIG"
    is_clean || die "GPU $GPU_UUID is not MIG-off; run --reset first"
    info "Turning MIG mode on"
    smi_mutate -i "$GPU_UUID" -mig 1 >&2 || die "nvidia-smi -mig 1 failed"
    [[ "$(mig_current)" == "Enabled" ]] \
        || die "the driver deferred the MIG mode change (pending=$(mig_pending)); a GPU reset or reboot is needed and this script does neither"
    nvidia-smi mig -i "$GPU_UUID" -lgip | parse_profile_offered "$PROFILE" \
        || die "profile $PROFILE is not offered by this GPU"
    info "Creating one $PROFILE instance with its compute instance"
    smi_mutate mig -i "$GPU_UUID" -cgi "$PROFILE" -C >&2 || die "creating the $PROFILE instance failed"
    instances=$(gpu_instances)
    [[ "$(grep -c . <<< "$instances")" -eq 1 && "${instances%% *}" == "$PROFILE" ]] \
        || die "expected exactly one $PROFILE instance, found: ${instances:-none}"
    devices=$(mig_devices)
    [[ "$(grep -c . <<< "$devices")" -eq 1 ]] \
        || die "expected exactly one MIG device, found: ${devices:-none}"
    echo "$devices"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --status) ACTION="status"; shift ;;
        --check)
            [[ "${2:-}" == "off" ]] || usage_error "--check takes 'off'"
            ACTION="check"; CHECK_TARGET="off"; shift 2 ;;
        --reset) ACTION="reset"; shift ;;
        --enable)
            [[ "${2:-}" =~ ^[0-9]+g\.[0-9]+gb$ ]] || usage_error "--enable needs a profile such as 1g.16gb"
            ACTION="enable"; PROFILE="$2"; shift 2 ;;
        --wait)
            [[ "${2:-}" =~ ^[0-9]+$ ]] || usage_error "--wait needs a number of seconds"
            WAIT_SECONDS="$2"; shift 2 ;;
        --gpu)
            [[ -n "${2:-}" ]] || usage_error "--gpu needs a value"
            GPU_ARG="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) usage_error "unknown argument '$1'" ;;
    esac
done
[[ -n "$ACTION" ]] || usage_error "choose an action"
[[ $WAIT_SECONDS -eq 0 || "$ACTION" == "reset" ]] || usage_error "--wait applies only to --reset"

command -v nvidia-smi >/dev/null || die "nvidia-smi not found"
resolve_gpu
case "$ACTION" in
    status) do_status ;;
    check)  do_check_off ;;
    reset)  do_reset ;;
    enable) do_enable ;;
esac
