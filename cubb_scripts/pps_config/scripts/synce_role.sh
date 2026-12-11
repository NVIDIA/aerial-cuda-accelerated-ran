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

# SyncE for both LLS-C1 roles, in PPS or legacy mode (setup_pps.sh and
# setup_legacy.sh run it with --with-synce). Start the server first.
#
# server: all board CX8s transmit on the shared board-DPLL reference, so no servo
#   is needed; esmc_server.py, installed as lls-c1-esmc.service, sends ESMC
#   quality messages on every listed NIC (QL PRC while the DPLL runs the GNSS
#   server profile, EEC1 otherwise). PASS = ESMC PDUs leave every link that is up.
# client: synced from the DOCA Firefly image (synced -c /etc/synced/synced.conf,
#   synced's default backend, ql_minimum=EEC1) tracks the server's ESMC and
#   returns DNU. Only a NIC with a SyncE controller can track; on MGX ARC-Pro
#   that is NIC0 (NIC1/NIC2 refuse the SyncE registers). PASS = the LATEST state is TRACKING and no flapping in 60 s.
# Each role removes the other role's SyncE piece first.
set -u
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=common.sh
. "$SCRIPT_DIR/common.sh"

LIB=/usr/local/lib/lls-c1-esmc
UNIT=lls-c1-esmc.service
IMG=nvcr.io/nvidia/doca/doca_firefly@sha256:cf348907d46a7aa2016fc26ea3599f499e5c35cb7ed86b5d3b34c40d3687a320
CTR=synce
CFD=/etc/synced

usage() {
  cat <<EOF
usage: sudo $0 --role server|client [--iface IFLIST] [--twtr SECONDS]
       sudo $0 [--role server|client] --uninstall

Setup step: SyncE. The server sends ESMC quality messages (lls-c1-esmc.service,
QL from the board DPLL GNSS state); the client tracks SyncE with synced.
Normally run by setup_pps.sh / setup_legacy.sh with --with-synce.

Options:
  --role server   install lls-c1-esmc.service: ESMC on every --iface NIC
                  (default: one port on every detected board NIC)
  --role client   run synced in the '$CTR' container on ONE NIC0 port
                  (default: aerial00)
  --iface IFLIST  interface name(s), comma/space separated, repeatable
  --twtr SECONDS  client wait-to-restore time (default 0)
  --uninstall     remove the role's SyncE piece (both when --role is omitted)
  -h, --help      show this help

Examples:
  sudo $0 --role server --iface aerial00,eno3np0
  sudo $0 --role client
  sudo $0 --uninstall
EOF
  exit "${1:-0}"
}

server_uninstall() {
  [ -e "/etc/systemd/system/$UNIT" ] || [ -d "$LIB" ] || return 0
  # disable --now also fails when only $LIB is left; what matters is that no
  # ESMC sender survives before its files are deleted.
  systemctl disable --now "$UNIT" >/dev/null 2>&1
  if systemctl is-active --quiet "$UNIT" || pgrep -f "$LIB/esmc_server.py" >/dev/null; then
    echo "RESULT=FAIL reason=esmc-server-still-running unit=$UNIT"
    return 1
  fi
  rm -f "/etc/systemd/system/$UNIT"
  rm -rf "$LIB"
  systemctl daemon-reload
  echo "  $UNIT removed"
}

client_uninstall() {
  if command -v docker >/dev/null && docker inspect "$CTR" >/dev/null 2>&1; then
    docker rm -f "$CTR" >/dev/null || { echo "RESULT=FAIL reason=remove-synced-container"; return 1; }
    echo "  synced container '$CTR' removed"
  fi
  rm -rf "$CFD"
}

server_install() {
  local ifaces=$1 i args="" up=0 n fail=0 ql
  for i in $ifaces; do args="$args --iface $i"; done
  command -v tcpdump >/dev/null || { echo "RESULT=FAIL reason=tcpdump-missing"; return 2; }
  client_uninstall || return 1

  install -d -m 0755 "$LIB"
  install -m 0755 "$SCRIPT_DIR/esmc_server.py" "$LIB/esmc_server.py" || return 1
  cat > "/etc/systemd/system/$UNIT" <<EOF
[Unit]
Description=LLS-C1 SyncE server: ESMC quality messages on every fronthaul NIC
After=network.target lls-c1-links.service

[Service]
Type=simple
ExecStart=/usr/bin/python3 $LIB/esmc_server.py$args
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF
  systemctl daemon-reload || return 1
  systemctl enable "$UNIT" >/dev/null 2>&1 || return 1
  systemctl restart "$UNIT" || return 1
  sleep 3
  systemctl is-active --quiet "$UNIT" || {
    journalctl -u "$UNIT" -n 10 --no-pager -o cat
    echo "RESULT=FAIL reason=$UNIT-not-active"; return 1; }

  for i in $ifaces; do
    if [ "$(cat "/sys/class/net/$i/operstate" 2>/dev/null)" != up ]; then
      echo "  $i: link down - not verified (PDUs start when the link comes up)"
      continue
    fi
    up=$((up + 1))
    # ESMC only: Slow Protocol subtype 0x0a, ITU-T OUI 00-19-a7, ITU subtype 0x0001
    # (LACP shares EtherType 0x8809).
    n=$(timeout 5 tcpdump -Q out -e -nn -i "$i" -c 2 \
      'ether proto 0x8809 and ether[14] = 0x0a and ether[15:2] = 0x0019 and ether[17] = 0xa7 and ether[18:2] = 0x0001' \
      2>/dev/null | grep -c 0x8809)
    echo "  $i: $n ESMC PDUs out in 5 s (want 2)"
    [ "$n" -ge 2 ] || fail=1
  done
  journalctl -u "$UNIT" -n 3 --no-pager -o cat
  ql=$(python3 "$LIB/esmc_server.py" --status 2>&1)
  echo "  $ql"
  [ "$up" -ge 1 ] || { echo "RESULT=FAIL reason=no-fronthaul-link-up"; return 1; }
  [ $fail = 0 ] || { echo "RESULT=FAIL reason=esmc-not-sent (rollback: $0 --role server --uninstall)"; return 1; }
  echo "RESULT=PASS step=synce-server ifaces='$ifaces' links_up=$up ${ql##* }"
}

client_install() {
  local ifc=$1 twtr=$2 cf=$CFD/synced.conf csv=/var/log/dpll-comparator/samples.csv
  local state flaps
  pps_iface_synce_capable "$ifc"
  case $? in
    0) ;;
    1) echo "RESULT=FAIL reason=nic-has-no-synce-controller iface=$ifc (take SyncE through the client's NIC0)"
       return 2 ;;
    *) echo "WARN: cannot pre-check SyncE support on $ifc (mlxreg missing?)" ;;
  esac
  command -v docker >/dev/null || { echo "RESULT=FAIL reason=docker-missing"; return 2; }
  server_uninstall || return 1
  docker image inspect "$IMG" >/dev/null 2>&1 || docker pull "$IMG" || { echo "RESULT=FAIL reason=image-pull"; return 2; }
  mkdir -p "$CFD"
  cat > "$cf" <<C
[global]
log_file=/run/synced.log
log_size_limit=100
twtr_seconds=$twtr
priority=1
verbose=1
debug=0
ql_minimum=EEC1

[$ifc]
priority=1
C
  snap() { [ -r "$csv" ] && awk -F, -v t=$(( $(date +%s) - 60 )) -v l="$1" 'NR>1 && $5=="true" && $2>t {n++; s+=$4} END{if(n) printf "%s comparator last 60 s: n=%d mean=%.2f ns\n", l, n, s/n}' "$csv"; }
  snap before
  docker rm -f "$CTR" >/dev/null 2>&1
  docker run -d --name "$CTR" --network host --privileged --restart no \
    -v "$CFD:$CFD:ro" --entrypoint /usr/bin/synced "$IMG" -c "$cf" >/dev/null \
    || { echo "RESULT=FAIL reason=container-start"; return 1; }
  sleep 30
  L() { docker exec "$CTR" cat /run/synced.log; }
  echo "parsed: $(L | grep -oE 'ql_minimum: [0-9-]+' | tail -1) (want 1)"
  echo "== events"; L | grep -nE 'Transferring to TRACKING|Stopping TRACKING|To:   QL' | tail -6
  # synced truncates its log at log_size_limit, so line numbers are not stable
  # across the window. Poll every 5 s and count transition lines that were not
  # in the log when the window opened; wall-clock steps cannot hide one.
  local base seen=""
  T() { L | grep -E 'Transferring to TRACKING|Stopping TRACKING' | sort -u; }
  base=$(T)
  for _ in $(seq 12); do
    sleep 5
    seen=$(printf '%s\n%s\n' "$seen" "$(T)" | sort -u)
  done
  state=$(L | grep -oE 'Group #0: is in [A-Z_]+' | tail -1 | awk '{print $NF}')
  flaps=$(comm -13 <(printf '%s\n' "$base" | sort -u) <(printf '%s\n' "$seen" | sort -u) | awk 'NF {n++} END {print n + 0}')
  echo "latest state: $state (want TRACKING)   transitions in last 60 s: $flaps (want 0)"
  L | grep -E 'Group #0: is in' | tail -2
  snap after
  if [ "$state" = TRACKING ] && [ "$flaps" = 0 ]; then
    echo "RESULT=PASS step=synce role=client iface=$ifc"
  else
    echo "RESULT=FAIL step=synce role=client iface=$ifc (rollback: $0 --role client --uninstall)"
    return 1
  fi
}

ROLE="" IFLIST="" TWTR=0 UNINSTALL=0
[ $# -gt 0 ] || usage 2
while [ $# -gt 0 ]; do
  case "$1" in
    --role)  [ $# -ge 2 ] || { echo "missing value for --role"; usage 2; }; ROLE=$2; shift 2 ;;
    --iface) [ $# -ge 2 ] || { echo "missing value for --iface"; usage 2; }; IFLIST="$IFLIST $2"; shift 2 ;;
    --twtr)  [[ "${2:-}" =~ ^[0-9]+$ ]] || { echo "--twtr needs a whole number of seconds"; usage 2; }; TWTR=$2; shift 2 ;;
    --uninstall) UNINSTALL=1; shift ;;
    -h|--help) usage 0 ;;
    *) echo "unknown arg: $1"; usage 2 ;;
  esac
done
[ "$(id -u)" = 0 ] || { echo "RESULT=FAIL reason=run-as-root"; exit 2; }

if [ "$UNINSTALL" = 1 ]; then
  case "$ROLE" in
    server) server_uninstall || exit 1 ;;
    client) client_uninstall || exit 1 ;;
    "") server_uninstall || exit 1; client_uninstall || exit 1 ;;
    *) echo "RESULT=FAIL reason=bad-role role=$ROLE"; usage 2 ;;
  esac
  echo "RESULT=PASS step=synce-uninstall role=${ROLE:-all}"
  exit 0
fi

case "$ROLE" in server|client) ;; *) echo "RESULT=FAIL reason=bad-or-missing-role"; usage 2 ;; esac
[ -n "${IFLIST// /}" ] || IFLIST=$(pps_default_iflist "$ROLE")
IFACES=$(pps_iface_list "$IFLIST" | tr '\n' ' '); IFACES=${IFACES% }
[ -n "$IFACES" ] || { echo "RESULT=FAIL reason=empty-iface-list"; exit 2; }
for i in $IFACES; do
  [ -e "/sys/class/net/$i" ] || { echo "RESULT=FAIL reason=no-such-iface iface=$i"; exit 2; }
done
if [ "$ROLE" = server ]; then
  server_install "$IFACES"
else
  [ "${IFACES// /}" = "$IFACES" ] \
    || { echo "RESULT=FAIL reason=client-takes-one-iface got='$IFACES'"; exit 2; }
  client_install "$IFACES" "$TWTR"
fi
