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

# Bring every fronthaul interface up at boot (tx_port_ts on, pause off). The SFP
# ports come up admin-down after a power cycle, so ptp4l/ts2phc would otherwise
# start with those ports FAULTY.
#
# The board DPLL (SiT95316) registers are also lost on a power cycle but are NOT
# re-applied here: the client DPLL setup must run after the server is fully
# configured (its PHC on TAI), and the boot order of two nodes cannot be
# guaranteed. Re-run setup_pps.sh (server first, then client) after a power cycle.
#
# Usage:
#   lls_c1_boot.sh install --iface LIST   (setup_pps.sh runs this)
#   lls_c1_boot.sh uninstall
#   lls_c1_boot.sh links                  (run by lls-c1-links.service)
#
# install copies this script and common.sh to /usr/local/lib/lls-c1 (the source
# tree may not be mounted at boot), writes /etc/lls-c1-boot.conf and enables
# lls-c1-links.service.
set -u
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=common.sh
. "$SCRIPT_DIR/common.sh"

LIB=/usr/local/lib/lls-c1
CONF=/etc/lls-c1-boot.conf
UNIT=lls-c1-links.service

usage() {
  cat <<EOF
usage: sudo $0 install [--iface LIST] | uninstall | links

Boot persistence: the SFP fronthaul ports come up admin-down after a power
cycle; $UNIT brings the listed links up at boot, before ptp4l and ts2phc.

Commands:
  install --iface LIST  copy this script and common.sh to $LIB, write $CONF
                        and enable $UNIT (setup_pps.sh runs this).
                        LIST is repeatable and/or comma/space separated;
                        default: one port on every detected board NIC
  uninstall             disable and remove $UNIT, $CONF and $LIB
  links                 bring the listed links up (run by $UNIT); fails
                        when the first (primary) link is missing

Options:
  -h, --help            show this help
EOF
  exit "${1:-0}"
}

cmd=${1:-}; shift || true
case "$cmd" in
  install|uninstall|links) ;;
  -h|--help) usage 0 ;;
  *) [ -n "$cmd" ] && echo "unknown command: $cmd"; usage 2 ;;
esac
[ "$(id -u)" = 0 ] || { echo "RESULT=FAIL reason=run-as-root"; exit 2; }

do_install() {
  local iflist="" ifaces f
  while [ $# -gt 0 ]; do
    case "$1" in
      --iface) [ $# -ge 2 ] || { echo "missing value for --iface"; return 2; }; iflist="$iflist $2"; shift 2 ;;
      -h|--help) usage 0 ;;
      *) echo "unknown arg: $1"; usage 2 ;;
    esac
  done
  [ -n "${iflist// /}" ] || iflist=$(pps_detect_nics | tr '\n' ' ')
  ifaces=$(pps_iface_list "${iflist:-aerial00}" | tr '\n' ' ')
  [ -n "${ifaces// /}" ] || { echo "RESULT=FAIL reason=empty-iface-list"; return 2; }

  install -d -m 0755 "$LIB"
  for f in lls_c1_boot.sh common.sh; do
    install -m 0755 "$SCRIPT_DIR/$f" "$LIB/$f" || return 1
  done
  printf 'IFACES="%s"\n' "${ifaces% }" > "$CONF" \
    || { echo "RESULT=FAIL reason=write-$CONF"; return 1; }

  cat > "/etc/systemd/system/$UNIT" <<EOF || { echo "RESULT=FAIL reason=write-$UNIT"; return 1; }
[Unit]
Description=LLS-C1 fronthaul links up (tx_port_ts on, pause off)
After=network.target nvidia.service
Before=ptp4l.service ts2phc-lls-c1.service

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=$LIB/lls_c1_boot.sh links

[Install]
WantedBy=multi-user.target
EOF
  systemctl daemon-reload || return 1
  systemctl enable "$UNIT" >/dev/null 2>&1 || return 1
  echo "installed: $LIB, $CONF ($(cat "$CONF")), enabled $UNIT"
  echo "RESULT=PASS step=boot-persist"
}

do_uninstall() {
  systemctl disable --now "$UNIT" >/dev/null 2>&1 || true
  rm -f "/etc/systemd/system/$UNIT" "$CONF"
  rm -rf "$LIB"
  systemctl daemon-reload
  echo "RESULT=PASS step=boot-persist-uninstall"
}

do_links() {
  local i t rc=0 primary="" pfail=0
  # shellcheck disable=SC1090
  [ -r "$CONF" ] && . "$CONF" || { echo "RESULT=FAIL reason=missing-$CONF"; exit 2; }
  for i in ${IFACES:-}; do
    : "${primary:=$i}"
    for (( t=0; t<60; t++ )); do [ -e "/sys/class/net/$i" ] && break; sleep 1; done
    [ -e "/sys/class/net/$i" ] || { echo "warn: $i not present after 60 s"; rc=1; [ "$i" = "$primary" ] && pfail=1; continue; }
    ip link set dev "$i" up || { echo "warn: cannot set $i up"; rc=1; [ "$i" = "$primary" ] && pfail=1; }
    ethtool --set-priv-flags "$i" tx_port_ts on 2>/dev/null || echo "warn: tx_port_ts not set on $i"
    ethtool -A "$i" rx off tx off 2>/dev/null || true
    echo "prepared $i"
  done
  # The primary (first) link carries the timing; a missing secondary link must
  # not fail the unit. Dependent units only order After= it, so ptp4l still starts.
  if [ $pfail = 1 ]; then echo "RESULT=FAIL step=links reason=primary-link-$primary"; return 1; fi
  [ $rc = 0 ] && echo "RESULT=PASS step=links" || echo "RESULT=PASS step=links warn=missing-or-failed-links"
  return 0
}

case "$cmd" in
  install)   do_install "$@" ;;
  uninstall) do_uninstall ;;
  links)     do_links ;;
esac
