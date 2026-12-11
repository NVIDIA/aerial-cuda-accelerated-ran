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

# Collect the live LLS-C1 timing configuration from the server and/or client
# node into OUT/<role>/ , preserving each file's original absolute path, and
# write a MANIFEST (optionally a runtime STATUS). The MANIFEST records the host
# and SSH user, so keep OUT outside any shared source tree.
#
# Runs from a controller that can reach the nodes over SSH/scp (any host with
# SSH access to both nodes). Connection parameters are configurable by environment:
#
#   PPS_SERVER_HOST   server node address   (required for --role server or both)
#   PPS_CLIENT_HOST   client node address   (required for --role client or both)
#   PPS_SSH_USER      SSH username          (default $USER)
#   PPS_SSH_PASS      SSH password          (default empty -> use SSH key/agent;
#                                            if set, sshpass reads it from the
#                                            SSHPASS environment, not from argv.
#                                            The host key must already be in
#                                            known_hosts.)
#   PPS_WITH_STATUS   1 = also capture runtime STATUS.txt over SSH (default 0)
#   PPS_COLLECT_OUT   output directory OUT  (default $PWD/lls-c1-configs)
#
# server = GNSS -> ts2phc -> NIC PHC, ptp4l grandmaster.   client = ptp4l-synced node.
#
# Usage:
#   ./collect_configs.sh [--role server|client|both] [--out DIR]   (default both)
#   ./collect_configs.sh --role server          # one role
#   PPS_SERVER_HOST=192.0.2.10 PPS_SSH_USER=lab PPS_SSH_PASS=secret \
#       ./collect_configs.sh --role server
set -u

OUT="${PPS_COLLECT_OUT:-$PWD/lls-c1-configs}"

SERVER_HOST="${PPS_SERVER_HOST:-}"
CLIENT_HOST="${PPS_CLIENT_HOST:-}"
SSH_USER="${PPS_SSH_USER:-${USER:-root}}"
SSH_PASS="${PPS_SSH_PASS:-}"
WITH_STATUS="${PPS_WITH_STATUS:-0}"

usage() {
  cat <<EOF
usage: $0 [--role server|client|both] [--out DIR]

Copy the LLS-C1 timing configuration of each node over SSH into DIR/<role>/
(default \$PPS_COLLECT_OUT, else $PWD/lls-c1-configs) with a MANIFEST.txt.
Nodes and credentials come from PPS_SERVER_HOST, PPS_CLIENT_HOST, PPS_SSH_USER,
PPS_SSH_PASS; PPS_WITH_STATUS=1 also captures STATUS.txt. Run it on a
controller host, not on the nodes.

Options:
  --role ROLE   server, client or both (default both)
  --out DIR     output directory
  -h, --help    show this help

Example:
  PPS_SERVER_HOST=<server> PPS_CLIENT_HOST=<client> $0 --role both
EOF
  exit "${1:-0}"
}

ROLES="server client"
while [ $# -gt 0 ]; do
  case "$1" in
    --role)
      [ $# -ge 2 ] || { echo "missing value for --role"; usage 2; }
      [ "$2" = both ] && ROLES="server client" || ROLES="$2"; shift 2 ;;
    --out)
      [ $# -ge 2 ] || { echo "missing value for --out"; usage 2; }
      OUT="$2"; shift 2 ;;
    -h|--help) usage 0 ;;
    *) echo "unknown arg: $1"; usage 2 ;;
  esac
done

# Transport. With a password, sshpass -e reads SSHPASS so the secret is not an
# argv (visible in ps). Host keys are not auto-accepted.
if [ -n "$SSH_PASS" ]; then
  command -v sshpass >/dev/null || { echo "RESULT=FAIL reason=PPS_SSH_PASS-set-but-sshpass-missing"; exit 2; }
  export SSHPASS="$SSH_PASS"
  PFX=(sshpass -e)
  OPTS=(-o ConnectTimeout=20 -o StrictHostKeyChecking=yes)
else
  PFX=()
  OPTS=(-o BatchMode=yes -o ConnectTimeout=20 -o StrictHostKeyChecking=yes)
fi

scp_get() { "${PFX[@]}" scp -q -r "${OPTS[@]}" "$SSH_USER@$1:$2" "$3" 2>/dev/null; }
ssh_run() { "${PFX[@]}" ssh "${OPTS[@]}" "$SSH_USER@$1" "$2" 2>/dev/null; }

# Mode-specific or optional-feature files. A reachable host may lack these.
optional_path() {
  case "$1" in
    /etc/synced|\
    /etc/systemd/system/dpll-comparator-logger.service|\
    /usr/local/sbin/dpll-comparator-logger|\
    /etc/linuxptp|\
    /etc/systemd/system/ts2phc-lls-c1.service|\
    /etc/chrony/conf.d|\
    /etc/udev/rules.d/99-pps-gp52.rules|\
    /etc/systemd/system/th500-gp52-gp72-pps.service|\
    /etc/modprobe.d/th500_gp52_gp72_pps.conf|\
    /etc/lls-c1-boot.conf|\
    /etc/systemd/system/lls-c1-links.service)
      return 0 ;;
    *) return 1 ;;
  esac
}

# Config files common to both roles.
COMMON="
/etc/chrony/chrony.conf
/etc/chrony/conf.d
/etc/udev/rules.d/99-pps-gp52.rules
/etc/ptp.conf
/etc/systemd/system/th500-gp52-gp72-pps.service
/etc/modprobe.d/th500_gp52_gp72_pps.conf
/etc/systemd/system/dpll-comparator-logger.service
/usr/local/sbin/dpll-comparator-logger
/etc/lls-c1-boot.conf
/etc/systemd/system/lls-c1-links.service
"
SERVER="
/etc/linuxptp
/etc/systemd/system/ts2phc-lls-c1.service
"
CLIENT="
/etc/synced
"

host_for_role() { case "$1" in server) echo "$SERVER_HOST";; client) echo "$CLIENT_HOST";; esac; }
files_for_role() { printf '%s' "$COMMON"; [ "$1" = server ] && printf '%s' "$SERVER"; [ "$1" = client ] && printf '%s' "$CLIENT"; }

collect_role() {
  local role="$1" host dst stage man fail=0
  case "$role" in
    server|client) ;;
    *) echo "RESULT=FAIL reason=bad-role:$role"; return 2 ;;
  esac
  host=$(host_for_role "$role")
  [ -n "$host" ] || {
    echo "RESULT=FAIL reason=missing-PPS_${role^^}_HOST"
    return 2
  }
  # Collect into a staging directory and swap it in only after the required
  # transfers succeed. An unreachable host or a failed copy must not destroy a
  # previously saved collection.
  dst="$OUT/${role}"
  stage=$(mktemp -d "$OUT/.${role}.XXXXXX") || {
    echo "RESULT=FAIL reason=mktemp-failed role=$role"; return 1; }
  man="$stage/MANIFEST.txt"
  {
    echo "# LLS-C1 config collection"
    echo "role=$role host=$host user=$SSH_USER"
    echo "collected_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo
    printf '%-10s %-10s %-64s %s\n' STATUS BYTES SHA256 PATH
  } > "$man"

  if ! "${PFX[@]}" ssh "${OPTS[@]}" "$SSH_USER@$host" true; then
    echo "UNREACHABLE host=$host" >> "$man"
    echo "===== $role / $host ====="; cat "$man"
    echo "RESULT=FAIL reason=unreachable host=$host role=$role"
    echo "NOTE: keeping previous $dst (if any); discarded partial collection"
    rm -rf "$stage"
    return 1
  fi

  local src dest
  for src in $(files_for_role "$role"); do
    dest="$stage$src"
    mkdir -p "$(dirname "$dest")"
    if scp_get "$host" "$src" "$dest"; then
      if [ -f "$dest" ]; then
        printf '%-10s %-10s %-64s %s\n' PRESENT "$(stat -c %s "$dest")" "$(sha256sum "$dest" | awk '{print $1}')" "$src" >> "$man"
      else
        find "$dest" -type f | sort | while read -r ff; do
          printf '%-10s %-10s %-64s %s\n' PRESENT "$(stat -c %s "$ff")" "$(sha256sum "$ff" | awk '{print $1}')" "${ff#"$stage"}" >> "$man"
        done
      fi
    else
      if ! optional_path "$src"; then
        # Required file could not be copied: fail the collection.
        printf '%-10s %-10s %-64s %s\n' MISSING - - "$src" >> "$man"
        fail=1
      elif ssh_run "$host" "test -e '$src'"; then
        # Optional path exists on the reachable host but the copy failed: a real
        # transfer error, not a benign absence.
        printf '%-10s %-10s %-64s %s\n' FAILED - - "$src" >> "$man"
        fail=1
      else
        st=$?
        if [ "$st" = 1 ]; then
          printf '%-10s %-10s %-64s %s\n' MISSING - - "$src" >> "$man"
        else
          # test -e could not run (ssh error): treat as a transfer failure.
          printf '%-10s %-10s %-64s %s\n' FAILED - - "$src" >> "$man"
          fail=1
        fi
      fi
    fi
  done

  if [ "$WITH_STATUS" = 1 ]; then
    ssh_run "$host" '
      echo "# runtime status host=$(hostname -s) $(date -u +%Y-%m-%dT%H:%M:%SZ)"; echo
      echo "## services (is-enabled / is-active)"
      for u in th500-gp52-gp72-pps chrony ptp4l phc2sys ts2phc ts2phc-lls-c1 dpll-comparator-logger; do
        printf "%-28s %s / %s\n" "$u" "$(systemctl is-enabled $u 2>&1|head -1)" "$(systemctl is-active $u 2>&1|head -1)"
      done
      echo; echo "## GP52/GP72 counters"
      P=/sys/module/th500_gp52_gp72_pps/parameters
      if [ -r $P/events ]; then for x in events rejected_events output_pulses_armed output_skipped output_last_error; do printf "%-24s %s\n" "$x" "$(cat $P/$x)"; done
        for d in /sys/class/pps/pps*; do [ "$(cat $d/name 2>/dev/null)" = th500-gp52 ] && echo "gp52_pps_device /dev/${d##*/}"; done
      else echo "module not loaded"; fi
      echo; echo "## chrony"; chronyc -n sources 2>/dev/null | head -8
      chronyc tracking 2>/dev/null | grep -E "Reference ID|Stratum|System time|RMS offset|Leap status"
      echo; echo "## ptp4l (pmc)"; pmc -u -b 0 "GET CURRENT_DATA_SET" 2>/dev/null | grep -E "portState|offsetFromMaster|meanPathDelay" || echo "pmc unavailable"
    ' > "$stage/STATUS.txt" 2>&1 || fail=1
    [ -s "$stage/STATUS.txt" ] || echo "STATUS unavailable (ssh)" > "$stage/STATUS.txt"
  fi

  echo "===== $role / $host ====="
  cat "$man"
  grep -c '^PRESENT' "$man" | awk '{print "files_present="$1}'
  grep -c '^MISSING'  "$man" | awk '{print "files_missing="$1}'
  grep -c '^FAILED'   "$man" | awk '{print "files_failed="$1}'
  echo

  if [ "$fail" = 0 ]; then
    # Publish atomically. Renames within $OUT are atomic, so the published path
    # is never left in a half-deleted state and the previous copy stays
    # recoverable if the final move fails.
    local bak=""
    if [ -e "$dst" ]; then
      bak="${dst}.prev.$$"
      if ! mv "$dst" "$bak"; then
        echo "RESULT=FAIL reason=publish-backup-failed role=$role"
        rm -rf "$stage"
        return 1
      fi
    fi
    if ! mv "$stage" "$dst"; then
      echo "RESULT=FAIL reason=publish-failed role=$role"
      [ -n "$bak" ] && mv "$bak" "$dst"   # restore the previous collection
      rm -rf "$stage"
      return 1
    fi
    [ -n "$bak" ] && rm -rf "$bak"
  else
    echo "NOTE: required or failed transfers present; keeping previous $dst, discarded partial collection"
    rm -rf "$stage"
  fi
  return "$fail"
}

mkdir -p "$OUT"
rc=0
for r in $ROLES; do
  collect_role "$r" || rc=1
done
echo "RESULT=$([ $rc = 0 ] && echo PASS || echo FAIL) out=$OUT"
exit $rc
