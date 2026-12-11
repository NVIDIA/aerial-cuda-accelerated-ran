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

# Mandatory configurations
export CUBB_HOST="${CUBB_HOST:-}"
export CUBB_SDK="${CUBB_SDK:-/opt/nvidia/cuBB}"
export GNB_SERVER="${GNB_SERVER:-}"
export RU_SERVER="${RU_SERVER:-}"
export HOST_CONFIG="${HOST_CONFIG:-MGX1_MGX1}"

# Mandatory configurations
# Not using NFS to share the cuBB code tree between gNB and RU
export gNB_RU_Share=0
# Restore the initial config yaml files by config_ori backup yaml
export RESTORE_CONFIG_BY_GIT=0

# Mandatory： TV_SRC and LOG_BASE must be set to a path shared by the top-script host and both containers; this is validated before startup.
export TV_SRC="${TV_SRC:-}"
export LOG_BASE="${LOG_BASE:-}"

# Optional configurations for debug the test scripts
export SSH_LOG_EXEC=1

# Runtime diagnostics. Callers can override any value before invoking this script.
export SHM_LEVEL="${SHM_LEVEL:-5}"
export LOG_SIZE="${LOG_SIZE:-32000000}"
export NVIPC_PCAP_ENABLE="${NVIPC_PCAP_ENABLE:-0}"
export TRY="${TRY:-0}"

# Optional configurations
export FORCE_REBUILD_CUBB="${FORCE_REBUILD_CUBB:-1}"

# When set to 1, leave the gNB/RU containers started by this script running on
# exit (skip the docker stop in cleanup_started_containers) so their state/logs
# can be inspected after the tests finish.
export KEEP_CONTAINER_AFTER_TEST="${KEEP_CONTAINER_AFTER_TEST:-}"

# When set to 1, remove any existing gNB/RU container with docker rm -f and
# create a fresh container before the test.
export FORCE_RESTART_CONTAINER="${FORCE_RESTART_CONTAINER:-}"

# cuMAC-CP test configurations
export FORCE_RENEW_CUMAC_CP_TV=1

SCRIPT_DIR="${CUBB_HOST}/cuPHY-CP/testMAC/scripts"
source "$SCRIPT_DIR/env.sh" || exit 1
source "$SCRIPT_DIR/config.sh"

################################################################################
# Test start from here
################################################################################
if [[ -z "$CUBB_HOST" || ! -d "$CUBB_HOST" ]]; then
    echo "Error: CUBB_HOST=${CUBB_HOST} is not set or not exists"
    exit 1
fi

# Checks the hosts, then that the gNB/RU containers are running with CUBB_HOST
# mounted at CUBB_SDK (starting or creating them if needed).
ensure_remote_containers || exit 1

cd "$CUBB_HOST" || exit 1

test_status=0
run_test() {
    "${SCRIPT_DIR}/run_cumcp_cubb_test.sh" "$@" || test_status=1
}

################################################################################
# cuBB tests
################################################################################

# F08 4C 60c BFP9 STT455000 EH 1P
run_test "F08_4C_60c_BFP9_STT455000_EH_1P" 30 --test cubb

################################################################################
# cuMAC-CP tests
################################################################################

# 4T4R
run_test "F08_4C_60c_BFP9_STT455000_EH_1P" 20 1 0 --cumac_task 0xF --build_dir build.perf.aarch64 --test cumcp-sa
run_test "F08_4C_60c_BFP9_STT455000_EH_1P" 20 1 0 --cumac_task 0xF --build_dir build.perf.aarch64 --test other

# PFM SORT
run_test "F08_4C_60c_BFP9_STT455000_EH_1P" 20 1 0 --cumac_task 0x10 --build_dir build.perf.aarch64 --test cumcp-sa
run_test "F08_2C_60c_BFP9_STT455000_EH_1P" 20 1 0 --cumac_task 0x10 --build_dir build.perf.aarch64 --test other

# UE GROUP GPU_SHARE=0
run_test "F08_3C_66c_BFP9_STT455000_EH_1P" 20 1 0 --cumac_task 0x20 --build_dir build.perf.aarch64 --test cumcp-sa

# UE GROUP GPU_SHARE=1
run_test "F08_3C_66c_BFP9_STT455000_EH_1P" 20 1 1 --cumac_task 0x20 --build_dir build.perf.aarch64 --test cumcp-sa

# UE GROUP GPU_SHARE=2
run_test "F08_3C_66c_BFP9_STT455000_EH_1P" 20 1 2 --cumac_task 0x20 --build_dir build.perf.aarch64

# UE GROUP separate test steps
run_test "F08_3C_66c_BFP9_STT455000_EH_1P" 20 1 2 --cumac_task 0x20 --build_dir build.perf.aarch64 --test cubb-srs
run_test "F08_3C_66c_BFP9_STT455000_EH_1P" 20 1 2 --cumac_task 0x20 --build_dir build.perf.aarch64 --test cumcp-sa
run_test "F08_3C_66c_BFP9_STT455000_EH_1P" 20 1 2 --cumac_task 0x20 --build_dir build.perf.aarch64 --test other

exit "$test_status"
