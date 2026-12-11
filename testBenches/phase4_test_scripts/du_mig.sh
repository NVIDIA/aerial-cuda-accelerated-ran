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

# MIG sequence of the DU's GPU for run2_cuPHYcontroller.sh (the DU) and
# run3_testMAC.sh (TestMAC). Source this file after select_du_gpu.sh has set
# DU_GPU_INDEX. SCRIPT_DIR must name the directory holding mig_gpu.sh and
# select_du_gpu.sh.
#
# DU: every test starts from a whole GPU (du_mig_require_whole_gpu). A MIG
# test then enters its instance (du_mig_enter), publishes the instance for the
# TestMAC container (du_mig_publish) and gives the GPU back (du_mig_leave).
#
# TestMAC: waits for the published instance (du_mig_await) and points its
# YAML at it (du_mig_point_testmac_at). TestMAC must not open a CUDA context
# before then: a context on the whole GPU would block the DU from enabling MIG.
#
# After du_mig_enter, select_du_gpu reports DU_GPU_INDEX=0, which on MGX is
# the other GPU. Every reset therefore targets the parent GPU's UUID that
# du_mig_require_whole_gpu recorded before MIG was enabled.

# DU and TestMAC containers share /dev/shm (host IPC). The file holds the MIG
# UUID the DU created; the TestMAC container waits for it before using the GPU.
_DU_MIG_READY_FILE="/dev/shm/aerial_du_mig_uuid"

# Seconds to keep retrying a reset while another client holds the instance.
# At test start a leftover client is rare; at test end TestMAC may still be exiting.
_DU_MIG_START_RESET_WAIT=30
_DU_MIG_EXIT_RESET_WAIT=60
# Seconds TestMAC waits for the DU to publish its instance. The DU may first
# spend up to _DU_MIG_START_RESET_WAIT resetting a GPU left in MIG mode.
_DU_MIG_READY_WAIT=180

DU_MIG_PARENT_GPU=""

du_mig_gpu() { "$SCRIPT_DIR/mig_gpu.sh" --gpu "$DU_MIG_PARENT_GPU" "$@"; }

# The caller has already stopped MPS. Resets the DU's GPU when MIG is left on.
du_mig_require_whole_gpu() {
    rm -f "$_DU_MIG_READY_FILE"
    DU_MIG_PARENT_GPU=$(nvidia-smi -i "$DU_GPU_INDEX" --query-gpu=uuid --format=csv,noheader) || {
        echo "Error: cannot identify the DU GPU (index $DU_GPU_INDEX)" >&2
        return 1
    }
    if ! du_mig_gpu --check off 2>/dev/null; then
        echo "DU GPU $DU_MIG_PARENT_GPU is not MIG-off at test start; resetting it"
        du_mig_gpu --reset --wait "$_DU_MIG_START_RESET_WAIT"
    fi
}

# du_mig_enter <profile> <cuphycontroller yaml> <l2 adapter yaml> <testMAC yaml>
# Creates the instance, makes it the only CUDA device (ordinal 0) and points
# every YAML at it.
du_mig_enter() {
    local profile="$1" cuphy_yaml="$2" l2a_yaml="$3" testmac_yaml="$4" mig_uuid
    mig_uuid=$(du_mig_gpu --enable "$profile") || return 1
    export CUDA_VISIBLE_DEVICES="$mig_uuid"
    select_du_gpu || return 1
    apply_du_gpu_yaml "$DU_GPU_INDEX" "$cuphy_yaml" "$l2a_yaml" "$testmac_yaml"
}

# Tell the TestMAC container the instance is ready. The write is atomic.
du_mig_publish() {
    local staging="${_DU_MIG_READY_FILE}.$$"
    printf '%s\n' "$CUDA_VISIBLE_DEVICES" > "$staging" && mv -f "$staging" "$_DU_MIG_READY_FILE"
}

# The caller has stopped MPS. Retries while the TestMAC container lets go.
du_mig_leave() {
    rm -f "$_DU_MIG_READY_FILE"
    du_mig_gpu --reset --wait "$_DU_MIG_EXIT_RESET_WAIT"
}

# TestMAC: wait until the DU publishes an instance that exists now, then make
# it the only CUDA device. A file left by an aborted run is ignored unless its
# instance is still live under the DU's GPU.
du_mig_await() {
    local deadline=$((SECONDS + _DU_MIG_READY_WAIT)) mig_uuid="" seen="" why
    why=$(mktemp) || return 1
    while true; do
        mig_uuid=$(cat "$_DU_MIG_READY_FILE" 2>/dev/null) || mig_uuid=""
        if [[ -n "$mig_uuid" ]]; then
            seen="$mig_uuid"
            # A TestMAC container that started before the DU created the instance
            # lacks the instance's device files in /dev, and only root can add them.
            # nvidia-smi adds them when it runs as root; CI runs this as a normal user.
            sudo -n nvidia-smi -L >/dev/null 2>&1 || true
            export CUDA_VISIBLE_DEVICES="$mig_uuid"
            # Exports DU_GPU_INDEX=0 only for a live instance of the DU's GPU.
            if select_du_gpu 2>"$why"; then
                rm -f "$why"
                return 0
            fi
            unset CUDA_VISIBLE_DEVICES
        fi
        if [[ $SECONDS -ge $deadline ]]; then
            if [[ -n "$seen" ]]; then
                echo "Error: the DU published $seen in $_DU_MIG_READY_FILE, but it never passed the MIG check here:" >&2
                cat "$why" >&2
            else
                echo "Error: the DU did not publish a MIG instance in $_DU_MIG_READY_FILE within ${_DU_MIG_READY_WAIT} s" >&2
            fi
            rm -f "$why"
            return 1
        fi
        sleep 2
    done
}

# TestMAC opens its CUDA context on this device. Only TestMAC's own YAML is
# written: the controller and L2 adapter YAMLs belong to the DU.
du_mig_point_testmac_at() {
    yq -i ".transport.shm_config.cuda_device_id = ${DU_GPU_INDEX}" "$1"
}
