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

# cuMAC-CP + cuBB Test Script — Environment Configuration
# Source this file from run_cumcp_cubb_test.sh (do not execute directly).

# ── Server hostnames / IPs ──────────────────────────────────────────────────
# GNB_SERVER: hostname or IP of the gNB/DU server
export GNB_SERVER="${GNB_SERVER:-}"

# RU_SERVER: hostname or IP of the RU server
# For QA the top-script server is the RU server, so this may equal $(hostname)
export RU_SERVER="${RU_SERVER:-}"

# ── SSH credentials ─────────────────────────────────────────────────────────
# Shared defaults — applied to both servers when per-server overrides are not set.
# When SSH key auth is configured, leave SSH_PASS unset.
export SSH_USER="${SSH_USER:-${USER}}"
export SSH_PASS="${SSH_PASS:-}"

# Per-server overrides — set when gNB and RU use different credentials.
# Leave unset to fall back to the shared SSH_USER / SSH_PASS above.
export GNB_SSH_USER="${GNB_SSH_USER:-${SSH_USER}}"
export GNB_SSH_PASS="${GNB_SSH_PASS:-${SSH_PASS}}"
export RU_SSH_USER="${RU_SSH_USER:-${SSH_USER}}"
export RU_SSH_PASS="${RU_SSH_PASS:-${SSH_PASS}}"

# ── Container naming ─────────────────────────────────────────────────────────
# Developer environment : c_aerial_${SSH_USER}
# QA environment        : cuBB_CICD
export CONTAINER="${CONTAINER:-c_aerial_${SSH_USER}}"

# ── SDK / NFS path ───────────────────────────────────────────────────────────
# CUBB_HOST: host-side SDK tree mounted at CUBB_SDK inside each container.
#   Shared mode uses the same NFS path on gNB and RU; non-shared mode uses the
#   corresponding host-local path on both servers.
#   Example (shared):     /home/aerial/nfs/cubb/tot
#   Example (non-shared): /home/aerial/aerial_sdk
export CUBB_HOST="${CUBB_HOST:-}"

# CUBB_SDK: value exported as $cuBB_SDK inside containers — the SDK install path.
#   Always set; defaults to /opt/nvidia/cuBB and is normally DIFFERENT from
#   CUBB_HOST (the NFS data path).  This variable is ONLY used inside container
#   SSH commands; all NFS file access (YAML edits, logs, test vectors) uses CUBB_HOST.
#   ENG (gNB_RU_Share=1): the NFS holds the full SDK, but cuBB_SDK is still the
#   in-container install path (default /opt/nvidia/cuBB), not CUBB_HOST.
export CUBB_SDK="${CUBB_SDK:-/opt/nvidia/cuBB}"

# gNB_RU_Share: set to 1 when the gNB and RU share the same NFS-mounted SDK (ENG
#   "share" setup).  The orchestrator then skips the redundant RU-side
#   copy_test_files / setup / test_config steps and the NFS artifact exchange.
#   Default 0 (gNB and RU are separate hosts): those RU-side steps run.
export gNB_RU_Share="${gNB_RU_Share:-0}"

# ── Host configuration ───────────────────────────────────────────────────────
# HOST_CONFIG: <DU_HOST>_<RU_HOST> platform string passed to parse_test_config_params.sh.
#   Valid combinations: CG1_R750  CG1_CG1  GL4_R750  SPRK_R750  (see phase4 README)
#   Example: SPRK_R750 (SPARK DU + x86 RU)
export HOST_CONFIG="${HOST_CONFIG:-}"

# SSH_LOG_EXEC: set to 1 to log the full expanded command being executed.
export SSH_LOG_EXEC="${SSH_LOG_EXEC:-0}"

# ── Validation ───────────────────────────────────────────────────────────────
_env_errors=0
for _var in GNB_SERVER RU_SERVER CUBB_HOST HOST_CONFIG; do
    if [ -z "${!_var}" ]; then
        echo "ERROR [env.sh]: ${_var} is not set. Edit env.sh or export it before running."
        _env_errors=$((_env_errors + 1))
    fi
done
if [ $_env_errors -gt 0 ]; then
    return 1 2>/dev/null || exit 1
fi

# Derived: per-server SSH user@ prefixes (empty string when username is unset)
_GNB_SSH_USER_AT="${GNB_SSH_USER:+${GNB_SSH_USER}@}"
_RU_SSH_USER_AT="${RU_SSH_USER:+${RU_SSH_USER}@}"
export _GNB_SSH_USER_AT _RU_SSH_USER_AT

# ── SSH logging hook ──────────────────────────────────────────────────────────
# Default: plain timestamped echo.
# Override in the calling script for structured logging, e.g.:
#   _ssh_log() { log_cmd "$1"; }
_ssh_log() { echo "[SSH ][$(date -u '+%H:%M:%S.%6N')] $*"; }

# Log the full expanded command being executed. Set SSH_LOG_EXEC=1 to enable.
_ssh_log_exec() {
    if [ "${SSH_LOG_EXEC}" = "1" ]; then
        echo "[EXEC][$(date -u '+%H:%M:%S.%6N')] $*";
    fi
    return 0;
}

# ── SSH helpers ───────────────────────────────────────────────────────────────
# Run cmd synchronously inside the named container on server (foreground).
# $4 = user@ prefix (e.g. "${_GNB_SSH_USER_AT}"), $5 = password (empty = key auth)
#
# ⚠️  Single-quote limitation: cmd is embedded inside bash -c '...', so any
# literal single quotes in cmd will break the shell quoting and cause the
# remote command to fail or misbehave.  Callers must NOT include single quotes
# in the cmd string.  Use double quotes or escape sequences instead.
_ssh_exec() {
    local server="$1"; local cmd="$2"; local flags="${3:--tt}"
    local user_at="${4:-}"; local pass="${5:-}"
    local full_cmd="export cuBB_SDK=${CUBB_SDK} && ${cmd}"
    local container_cmd="docker exec -i ${CONTAINER} bash -c '${full_cmd}'"
    if [ -n "${pass}" ]; then
        # Pass the password via the SSHPASS env var (sshpass -e) instead of -p so
        # it is not exposed in the process listing (/proc/*/cmdline, ps aux).
        # Do not interpolate ${pass} into the log line — that would leak credentials.
        _ssh_log_exec "SSHPASS=<redacted> sshpass -e ssh ${flags} \"${user_at}${server}\" \"${container_cmd}\""
        SSHPASS="${pass}" sshpass -e ssh ${flags} "${user_at}${server}" "${container_cmd}"
    else
        _ssh_log_exec "ssh ${flags} \"${user_at}${server}\" \"${container_cmd}\""
        ssh ${flags} "${user_at}${server}" "${container_cmd}"
    fi
}

# Execute cmd inside gNB container (foreground, returns exit code).
ssh_gnb() {
    local cmd="$1"
    _ssh_log "ssh gNB[${GNB_SERVER}]: ${cmd}"
    _ssh_exec "${GNB_SERVER}" "$cmd" "-tt" "${_GNB_SSH_USER_AT}" "${GNB_SSH_PASS}"
}

# Execute cmd inside RU container (foreground).
ssh_ru() {
    local cmd="$1"
    _ssh_log "ssh RU[${RU_SERVER}]: ${cmd}"
    _ssh_exec "${RU_SERVER}" "$cmd" "-tt" "${_RU_SSH_USER_AT}" "${RU_SSH_PASS}"
}

# Execute cmd inside the gNB container in the background.
# The SSH+docker-exec process is backgrounded on the TOP-SCRIPT server so its
# output is redirected to ${LOG_PATH}/screenlog_${title}.log via NFS — no
# dependency on screen being installed on the remote host, and no requirement
# for the remote host to have NFS mounted at the log path.
# title must match what check_result_cumcp.py expects: "mac" for testMAC, "cum" for cuMAC-CP.
#
# ⚠️  Single-quote limitation: cmd is embedded inside bash -c '...', so any
# literal single quotes in cmd will break the shell quoting and cause the
# remote command to fail or misbehave.  Callers must NOT include single quotes
# in the cmd string.  Use double quotes or escape sequences instead.
ssh_gnb_bg() {
    local title="$1"; local cmd="$2"
    _ssh_log "ssh gNB[${GNB_SERVER}] [bg:${title}]: ${cmd}"
    local logfile="${LOG_PATH}/screenlog_${title}.log"
    local full_cmd="export cuBB_SDK=${CUBB_SDK} && ${cmd}"
    if [ -n "${GNB_SSH_PASS:-}" ]; then
        SSHPASS="${GNB_SSH_PASS}" sshpass -e ssh "${_GNB_SSH_USER_AT}${GNB_SERVER}" \
            "docker exec -i ${CONTAINER} bash -c '${full_cmd}; echo ${title}_exit_code=\$?'" \
            > "${logfile}" 2>&1 &
    else
        ssh "${_GNB_SSH_USER_AT}${GNB_SERVER}" \
            "docker exec -i ${CONTAINER} bash -c '${full_cmd}; echo ${title}_exit_code=\$?'" \
            > "${logfile}" 2>&1 &
    fi
}

# Execute cmd inside the RU container in the background.
# Same pattern as ssh_gnb_bg: SSH is backgrounded on the top-script server,
# output redirected to NFS screenlog directly.
#
# ⚠️  Single-quote limitation: cmd is embedded inside bash -c '...', so any
# literal single quotes in cmd will break the shell quoting and cause the
# remote command to fail or misbehave.  Callers must NOT include single quotes
# in the cmd string.  Use double quotes or escape sequences instead.
ssh_ru_bg() {
    local title="$1"; local cmd="$2"
    _ssh_log "ssh RU[${RU_SERVER}] [bg:${title}]: ${cmd}"
    local logfile="${LOG_PATH}/screenlog_${title}.log"
    local full_cmd="export cuBB_SDK=${CUBB_SDK} && ${cmd}"
    if [ -n "${RU_SSH_PASS:-}" ]; then
        SSHPASS="${RU_SSH_PASS}" sshpass -e ssh "${_RU_SSH_USER_AT}${RU_SERVER}" \
            "docker exec -i ${CONTAINER} bash -c '${full_cmd}; echo ${title}_exit_code=\$?'" \
            > "${logfile}" 2>&1 &
    else
        ssh "${_RU_SSH_USER_AT}${RU_SERVER}" \
            "docker exec -i ${CONTAINER} bash -c '${full_cmd}; echo ${title}_exit_code=\$?'" \
            > "${logfile}" 2>&1 &
    fi
}

# ── Remote container management ───────────────────────────────────────────────
# Used by run_cubb_share.sh / run_cubb_no_share.sh before the orchestrator starts, so every
# run begins with running gNB/RU containers whose SDK and data mounts are valid.
#
# CHECK_REMOTE_CONTAINERS: 1 = ensure the containers are running (default).
# CHECK_CUBB_MOUNT: 1 = validate the configured mounts before reuse (default).
# KEEP_CONTAINER_AFTER_TEST: 1 = leave containers started here running on exit.
# FORCE_RESTART_CONTAINER: 1 = remove existing containers before recreating them.
# Empty KEEP/FORCE values preserve the normal stop/reuse behavior.
export CHECK_REMOTE_CONTAINERS="${CHECK_REMOTE_CONTAINERS:-1}"
export CHECK_CUBB_MOUNT="${CHECK_CUBB_MOUNT:-1}"
export KEEP_CONTAINER_AFTER_TEST="${KEEP_CONTAINER_AFTER_TEST:-}"
export FORCE_RESTART_CONTAINER="${FORCE_RESTART_CONTAINER:-}"

# endpoint (user@server) -> "existing" | "gnb" | "ru". Anything other than
# "existing" was started by this script and is stopped again on exit.
declare -gA STARTED_CONTAINER_ENDPOINTS=()

# Execute a command on a remote host, reusing the SSH users/passwords configured
# at the beginning of this file.
remote_host_exec() {
    local server="$1" user="$2" pass="$3" cmd="$4"
    if [ -n "$pass" ]; then
        SSHPASS="$pass" sshpass -e ssh "${user:+${user}@}${server}" "$cmd"
    else
        ssh "${user:+${user}@}${server}" "$cmd"
    fi
}

# check_container_bind_mount role server user pass destination expected_source
# Paths are compared after readlink -f because Docker records resolved sources
# while callers may configure symlinks.
check_container_bind_mount() {
    local role="$1" server="$2" user="$3" pass="$4"
    local destination="$5" expected="$6"
    local fmt out src real exp_real

    fmt='{{range .Mounts}}{{if eq .Destination "'"${destination}"'"}}{{.Source}}{{end}}{{end}}'
    out=$(remote_host_exec "$server" "$user" "$pass" \
        "src=\$(docker inspect -f '${fmt}' ${CONTAINER} 2>/dev/null); echo MOUNT_SRC=\$src; echo MOUNT_REAL=\$(readlink -f \"\$src\" 2>/dev/null); echo EXPECTED_REAL=\$(readlink -f '${expected}' 2>/dev/null)") || {
        echo "Error: cannot inspect mounts of $role container ${CONTAINER} on ${server}" >&2
        return 1
    }
    out=$(echo "$out" | tr -d '\r')
    src=$(sed -n 's/^MOUNT_SRC=//p' <<<"$out" | tail -1)
    real=$(sed -n 's/^MOUNT_REAL=//p' <<<"$out" | tail -1)
    exp_real=$(sed -n 's/^EXPECTED_REAL=//p' <<<"$out" | tail -1)

    if [[ -z "$src" ]]; then
        echo "Error: $role container ${CONTAINER} on ${server} has nothing mounted at ${destination} (expected ${expected})" >&2
        return 1
    fi
    if [[ "$src" != "$expected" && ( -z "$real" || -z "$exp_real" || "$real" != "$exp_real" ) ]]; then
        echo "Error: $role container ${CONTAINER} on ${server} mounts ${src} at ${destination}, but ${expected} is expected." >&2
        echo "       Remove the stale container and rerun: ssh ${user:+${user}@}${server} docker stop ${CONTAINER}" >&2
        return 1
    fi
    echo "$role container ${CONTAINER} on ${server}: ${expected} is mounted at ${destination}."
}

# Verify that a configured data path is exposed through its most-specific
# containing bind mount. This accepts both a direct child mount and a shared
# parent mount while rejecting a parent whose host source maps somewhere else.
check_container_data_mount() {
    local role="$1" server="$2" user="$3" pass="$4" path="${5%/}"
    local mounts src destination best_src="" best_destination=""
    local candidate out candidate_real expected_real

    mounts=$(remote_host_exec "$server" "$user" "$pass" \
        "docker inspect -f '{{range .Mounts}}{{printf \"%s|%s\\n\" .Source .Destination}}{{end}}' ${CONTAINER} 2>/dev/null") || {
        echo "Error: cannot inspect mounts of $role container ${CONTAINER} on ${server}" >&2
        return 1
    }
    mounts=$(echo "$mounts" | tr -d '\r')

    while IFS='|' read -r src destination; do
        [[ -n "$src" && -n "$destination" ]] || continue
        if [[ "$path" == "$destination" || "$path" == "$destination"/* ]]; then
            if (( ${#destination} > ${#best_destination} )); then
                best_src="$src"
                best_destination="$destination"
            fi
        fi
    done <<<"$mounts"

    if [[ -z "$best_destination" ]]; then
        echo "Error: $role container ${CONTAINER} on ${server} has no bind mount containing ${path}." >&2
        return 1
    fi

    candidate="${best_src}${path#"$best_destination"}"
    out=$(remote_host_exec "$server" "$user" "$pass" \
        "echo CANDIDATE_REAL=\$(readlink -f '${candidate}' 2>/dev/null); echo EXPECTED_REAL=\$(readlink -f '${path}' 2>/dev/null)") || return 1
    out=$(echo "$out" | tr -d '\r')
    candidate_real=$(sed -n 's/^CANDIDATE_REAL=//p' <<<"$out" | tail -1)
    expected_real=$(sed -n 's/^EXPECTED_REAL=//p' <<<"$out" | tail -1)

    if [[ "$candidate" != "$path" &&
          ( -z "$candidate_real" || -z "$expected_real" || "$candidate_real" != "$expected_real" ) ]]; then
        echo "Error: $role container ${CONTAINER} on ${server} exposes ${path} from ${candidate}, not the expected host path ${path}." >&2
        return 1
    fi
    echo "$role container ${CONTAINER} on ${server}: ${path} is available through ${best_destination}."
}

# Verify the SDK plus every configured test-vector and log mount before reuse.
check_container_mount() {
    local role="$1" server="$2" user="$3" pass="$4"

    [[ "$CHECK_CUBB_MOUNT" == "1" ]] || return 0

    check_container_bind_mount "$role" "$server" "$user" "$pass" \
        "$CUBB_SDK" "$CUBB_HOST" || return 1
    if [[ -n "${TV_SRC:-}" ]]; then
        check_container_data_mount "$role" "$server" "$user" "$pass" "$TV_SRC" || return 1
    fi
    if [[ -n "${LOG_BASE:-}" ]]; then
        check_container_data_mount "$role" "$server" "$user" "$pass" "$LOG_BASE" || return 1
    fi
}

# Echo AERIAL_EXTRA_FLAGS for container creation. Standard run_aerial.sh mounts
# are skipped; custom non-empty TV/log paths are bind-mounted at the same path.
container_extra_flags() {
    local flags="${AERIAL_EXTRA_FLAGS:-}"
    local tv_src="${TV_SRC:-}" log_base="${LOG_BASE:-}"
    case "${tv_src%/}/" in
        /|/mnt/cicd_tvs/*) ;;
        *) flags+="${flags:+ }-v ${tv_src}:${tv_src}" ;;
    esac
    case "${log_base%/}/" in
        /|/var/log/aerial/*) ;;
        *) flags+="${flags:+ }-v ${log_base}:${log_base}" ;;
    esac
    echo "$flags"
}

# run_aerial.sh has fixed SDK destination and container-name conventions.
validate_container_creation_settings() {
    local role="$1" user="$2"
    local expected_container="c_aerial_${user}"

    if [[ "$CUBB_SDK" != "/opt/nvidia/cuBB" ]]; then
        echo "Error: cannot create $role container with CUBB_SDK=${CUBB_SDK}; run_aerial.sh requires /opt/nvidia/cuBB." >&2
        return 1
    fi
    if [[ "$CONTAINER" != "$expected_container" ]]; then
        echo "Error: cannot create $role container ${CONTAINER}; run_aerial.sh creates ${expected_container} for remote user ${user}." >&2
        return 1
    fi
}

# Start/create one container if needed, then verify its mounts.
ensure_remote_container() {
    local role="$1" server="$2" user="$3" pass="$4"
    local endpoint="${user}@${server}" state

    if [[ -n "${STARTED_CONTAINER_ENDPOINTS[$endpoint]+x}" ]]; then
        return 0
    fi

    state=$(remote_host_exec "$server" "$user" "$pass" \
        "docker inspect -f '{{.State.Running}}' ${CONTAINER} 2>/dev/null || echo missing") || return 1
    state=$(echo "$state" | tr -d '\r' | tail -1)

    if [[ "${FORCE_RESTART_CONTAINER:-}" == "1" &&
          ( "$state" == "true" || "$state" == "false" ) ]]; then
        validate_container_creation_settings "$role" "$user" || return 1
        echo "FORCE_RESTART_CONTAINER=1: removing $role container ${CONTAINER} on ${server} ..."
        remote_host_exec "$server" "$user" "$pass" "docker rm -f ${CONTAINER}" || return 1
        state="missing"
    fi

    case "$state" in
        true)
            check_container_mount "$role" "$server" "$user" "$pass" || return 1
            echo "$role container ${CONTAINER} is already running on ${server}."
            STARTED_CONTAINER_ENDPOINTS["$endpoint"]="existing"
            ;;
        false)
            check_container_mount "$role" "$server" "$user" "$pass" || return 1
            echo "Starting stopped $role container ${CONTAINER} on ${server} ..."
            remote_host_exec "$server" "$user" "$pass" "docker start ${CONTAINER}" || return 1
            STARTED_CONTAINER_ENDPOINTS["$endpoint"]="$role"
            ;;
        missing)
            validate_container_creation_settings "$role" "$user" || return 1
            local extra_flags; extra_flags=$(container_extra_flags)
            echo "Creating $role container ${CONTAINER} on ${server} from ${CUBB_HOST} ${extra_flags:+with AERIAL_EXTRA_FLAGS=\"${extra_flags}\"} ..."
            remote_host_exec "$server" "$user" "$pass" \
                "test -x ${CUBB_HOST}/cuPHY-CP/container/run_aerial.sh || { echo \"Error: ${CUBB_HOST}/cuPHY-CP/container/run_aerial.sh not found on \$(hostname)\" >&2; exit 1; }; \
                 cd ${CUBB_HOST} && export AERIAL_EXTRA_FLAGS=\"${extra_flags}\" && ${CUBB_HOST}/cuPHY-CP/container/run_aerial.sh -d" || return 1
            STARTED_CONTAINER_ENDPOINTS["$endpoint"]="$role"
            remote_host_exec "$server" "$user" "$pass" \
                "docker inspect -f '{{.State.Running}}' ${CONTAINER}" | grep -q true || {
                echo "Error: container ${CONTAINER} did not start on ${server}" >&2
                return 1
            }
            check_container_mount "$role" "$server" "$user" "$pass" || return 1
            ;;
        *)
            echo "Error: cannot determine container ${CONTAINER} state on ${server}: ${state}" >&2
            return 1
            ;;
    esac
}

# Stop only containers started by this script unless explicitly retained.
cleanup_started_containers() {
    local rc=$? endpoint role server user pass
    trap - EXIT INT TERM HUP
    if [[ "${KEEP_CONTAINER_AFTER_TEST:-0}" == "1" ]]; then
        echo "KEEP_CONTAINER_AFTER_TEST=1: leaving started containers running; skipping docker stop."
        exit "$rc"
    fi
    for endpoint in "${!STARTED_CONTAINER_ENDPOINTS[@]}"; do
        role="${STARTED_CONTAINER_ENDPOINTS[$endpoint]}"
        [[ "$role" == "existing" ]] && continue
        if [[ "$role" == "gnb" ]]; then
            server="$GNB_SERVER"; user="$GNB_SSH_USER"; pass="$GNB_SSH_PASS"
        else
            server="$RU_SERVER"; user="$RU_SSH_USER"; pass="$RU_SSH_PASS"
        fi
        echo "Stopping container ${CONTAINER} started by this script on ${server} ..."
        remote_host_exec "$server" "$user" "$pass" "docker stop ${CONTAINER}" || true
    done
    exit "$rc"
}

# Ensure both remote containers are running and correctly mounted.
ensure_remote_containers() {
    case "$CHECK_REMOTE_CONTAINERS" in
        0) return 0 ;;
        1) ;;
        *) echo "Error: CHECK_REMOTE_CONTAINERS must be 0 or 1" >&2; return 1 ;;
    esac
    case "$FORCE_RESTART_CONTAINER" in
        ""|0|1) ;;
        *) echo "Error: FORCE_RESTART_CONTAINER must be empty, 0, or 1" >&2; return 1 ;;
    esac

    trap cleanup_started_containers EXIT
    trap 'exit 130' INT TERM HUP

    ensure_remote_container "gnb" "$GNB_SERVER" "$GNB_SSH_USER" "$GNB_SSH_PASS" || return 1
    ensure_remote_container "ru" "$RU_SERVER" "$RU_SSH_USER" "$RU_SSH_PASS" || return 1
}
