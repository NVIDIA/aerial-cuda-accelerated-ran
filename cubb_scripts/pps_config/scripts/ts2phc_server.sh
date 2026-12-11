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

# Server: ts2phc disciplines every fronthaul NIC's PHC from GNSS (NMEA ToD + that
# NIC's own DPLL 1PPS on its EXTTS pin 0). A single ts2phc instance owns the GNSS
# TTY and drives one [iface] section per NIC, so it is the only writer of each of
# those PHCs; ptp4l is stopped here and restarted as a serverOnly grandmaster by
# the next step.
#
# Usage: ts2phc_server.sh [-h|--help] [IFLIST] [GNSS_TTY]
#   IFLIST   comma- or space-separated fronthaul interface names
#            (e.g. aerial00,eno3np0). Empty or omitted: one port on every detected board
#            NIC. The first is the primary NIC; the rest are secondary fronthaul links. Each NIC
#            on CX8 has its own PHC and its own DPLL 1PPS EXTTS input, so one
#            instance disciplines all of them (channel 0 / pin 0 per device).
#   GNSS_TTY GNSS NMEA serial port (default /dev/ttyACM0).
# Binary: /usr/local/sbin/ts2phc when it is 4.4 or later (install_ts2phc.sh),
# else the packaged /usr/sbin/ts2phc. With 4.4+ the config enables
# ts2phc.holdover (TS2PHC_HOLDOVER seconds, default 3600; 0 disables): when the
# NMEA time of day is lost, the PHCs keep following the DPLL 1PPS. Holdover
# needs the LOCKED_STABLE servo state ('s3'), enabled by servo_offset_threshold.
# Set DRYRUN=1 to print the generated config and the launch command, then exit
# without stopping any writer, touching the TTY, or starting the service.
set -u
usage() {
  cat <<EOF
usage: sudo $0 [IFLIST] [GNSS_TTY]

Server setup step: one ts2phc instance (ts2phc-lls-c1.service) disciplines
every fronthaul NIC's PHC from GNSS: NMEA time of day from GNSS_TTY plus that
NIC's DPLL 1PPS on its EXTTS pin 0. Stops ptp4l (the next setup step restarts
it as the grandmaster). Normally run by setup_pps.sh --role server.

Arguments:
  IFLIST       comma/space separated interface names, first = primary
               (default: one port on every detected board NIC)
  GNSS_TTY     GNSS NMEA serial port (default /dev/ttyACM0)

Options:
  -h, --help   show this help

Environment:
  TS2PHC_HOLDOVER=SEC  ts2phc.holdover with ts2phc 4.4+ (default 3600; 0 disables)
  FORCE=1              run on a node whose /etc/ptp.conf has clientOnly 1
  DRYRUN=1             print the config and launch command; change nothing

Uses /usr/local/sbin/ts2phc when it is 4.4 or later (install_ts2phc.sh), else
the packaged /usr/sbin/ts2phc.
EOF
  exit "${1:-0}"
}
case "${1:-}" in
  -h|--help) usage 0 ;;
  -*) echo "unknown arg: $1"; usage 2 ;;
esac
[ $# -le 2 ] || { echo "too many arguments"; usage 2; }
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=common.sh
. "$SCRIPT_DIR/common.sh"
DRYRUN=${DRYRUN:-0}
[ "$DRYRUN" = 1 ] || [ "$(id -u)" = 0 ] || { echo "RESULT=FAIL reason=run-as-root"; exit 2; }
# Stopping ptp4l on a PTP client leaves its PHC and system time free-running.
if grep -qE '^[[:space:]]*clientOnly[[:space:]]+1' /etc/ptp.conf 2>/dev/null && [ "${FORCE:-0}" != 1 ]; then
  echo "RESULT=FAIL reason=client-node (/etc/ptp.conf has clientOnly 1; ts2phc is server-only; FORCE=1 overrides)"
  exit 2
fi
IFLIST=${1:-}; TTY=${2:-/dev/ttyACM0}
[ -n "${IFLIST// /}" ] || IFLIST=$(pps_default_iflist server)
CONF=/etc/linuxptp/ts2phc-lls-c1.conf; UNIT=/etc/systemd/system/ts2phc-lls-c1.service
LEAP=/usr/share/zoneinfo/leap-seconds.list
HOLDOVER=${TS2PHC_HOLDOVER:-3600}
[[ "$HOLDOVER" =~ ^[0-9]+$ ]] || { echo "RESULT=FAIL reason=bad-TS2PHC_HOLDOVER value=$HOLDOVER"; exit 2; }

# Version "MAJOR.MINOR" -> MAJOR*100+MINOR; 0 when unreadable.
ts2phc_ver() { "$1" -v 2>&1 | awk -F. '/^[0-9]+\.[0-9]+/{v=$1*100+$2; exit} END{print v+0}'; }
BIN=/usr/sbin/ts2phc
[ -x /usr/local/sbin/ts2phc ] && [ "$(ts2phc_ver /usr/local/sbin/ts2phc)" -ge 404 ] && BIN=/usr/local/sbin/ts2phc
BINVER=$("$BIN" -v 2>&1 | head -1)
HOLD_OK=0; [ "$(ts2phc_ver "$BIN")" -ge 404 ] && [ "$HOLDOVER" -gt 0 ] && HOLD_OK=1
if [ "$HOLD_OK" = 1 ]; then
  echo "ts2phc: $BIN $BINVER, holdover $HOLDOVER s"
else
  echo "ts2phc: $BIN $BINVER, no holdover (needs 4.4+: install_ts2phc.sh)"
fi

# Resolve the interface list to (iface, PHC) pairs. Every interface must exist
# and expose a PHC; a typo must fail here rather than silently drop a NIC.
IFACES=$(pps_iface_list "$IFLIST")
[ -n "$IFACES" ] || { echo "RESULT=FAIL reason=empty-iface-list"; exit 2; }
CLK_ARGS=""
for IF in $IFACES; do
  ip link show "$IF" >/dev/null 2>&1 || { echo "RESULT=FAIL reason=no-interface-$IF"; exit 2; }
  PHC=$(pps_iface_phc "$IF") || { echo "RESULT=FAIL reason=no-phc-for-$IF"; exit 2; }
  echo "$IF -> /dev/ptp$PHC"
  CLK_ARGS="$CLK_ARGS -c $IF"
done
NCLK=$(printf '%s\n' "$IFACES" | grep -c .)

# Build the config body: a global section plus one port section per NIC. Each
# NIC phase-aligns from its own 1PPS on its EXTTS channel 0 / pin 0.
conf_body() {
  cat <<C
[global]
use_syslog              0
logging_level           6
ts2phc.nmea_serialport  $TTY
ts2phc.nmea_baudrate    9600
leapfile                $LEAP
C
  if [ "$HOLD_OK" = 1 ]; then
    cat <<C
ts2phc.holdover         $HOLDOVER
servo_offset_threshold  100
servo_num_offset_values 10
C
  fi
  for IF in $IFACES; do
    cat <<C

[$IF]
ts2phc.channel          0
ts2phc.pin_index        0
ts2phc.extts_polarity   rising
ts2phc.extts_correction 0
C
  done
}

exp=$(awk '/^#@/{print $2}' $LEAP 2>/dev/null); now=$(( $(date +%s) + 2208988800 ))
leap_ok=0; [ "${exp:-0}" -gt "$now" ] && leap_ok=1

if [ "$DRYRUN" = 1 ]; then
  echo "## DRYRUN: would write $CONF"
  conf_body | sed 's/^/  | /'
  echo "## DRYRUN: would launch: $BIN -s nmea -f $CONF$CLK_ARGS -m"
  [ "$leap_ok" = 1 ] && echo "## leap file OK ($LEAP)" \
    || echo "## WARN leap file expired/missing ($LEAP) - real run would fail until refreshed"
  echo "RESULT=PASS step=ts2phc-server mode=dryrun nclk=$NCLK"
  exit 0
fi
[ "$leap_ok" = 1 ] || { echo "RESULT=FAIL reason=leap-file-expired ($LEAP)"; exit 2; }

# one writer per PHC / one owner of the GNSS TTY. Previous writers must be
# stopped before ts2phc starts; a failed stop must not fall through. ptp4l is
# restarted as serverOnly by the next step. Stop our own unit first so a re-run
# does not still hold $TTY and trip the in-use guard below.
rollback() { echo "rollback: systemctl enable --now ptp4l (or $SCRIPT_DIR/ptp4l_role.sh --role server)"; }
pps_require_stopped ptp4l || { rollback; exit 1; }
pps_require_stopped phc2sys || { rollback; exit 1; }
pps_require_stopped ts2phc-lls-c1 ts2phc || { rollback; exit 1; }
pps_require_stopped ts2phc || { rollback; exit 1; }

# anything STILL holding the TTY now is a foreign owner (e.g. gpsd) we must not clobber
fuser -s "$TTY" 2>/dev/null && { echo "RESULT=FAIL reason=$TTY-in-use"; fuser -v "$TTY"; rollback; exit 2; }

mkdir -p /etc/linuxptp
conf_body > $CONF
# A ts2phc_holdover_test.sh run that was killed can leave its runtime override.
rm -f /run/systemd/system/ts2phc-lls-c1.service.d/zz-nmea-relay.conf
cat > $UNIT <<U
[Unit]
Description=LLS-C1 server: ts2phc NIC PHCs from GNSS NMEA + DPLL 1PPS
After=network-online.target th500-gp52-gp72-pps.service
Wants=network-online.target

[Service]
ExecStart=$BIN -s nmea -f $CONF$CLK_ARGS -m
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
U
systemctl daemon-reload && systemctl enable --now ts2phc-lls-c1.service
echo "## waiting 20 s for ts2phc to lock (expect ' s2 '/' s3 ' offset lines, one per NIC per second)"
for i in 5 10 15 20; do
  sleep 5
  last=$(journalctl -u ts2phc-lls-c1 --since "-5 s" --no-pager -o cat 2>/dev/null | tail -1)
  echo "  ts2phc: +${i}s/20s ${last:-<no log yet>}"
done
journalctl -u ts2phc-lls-c1 --since "-20 s" --no-pager -o cat | tail -6
log10=$(journalctl -u ts2phc-lls-c1 --since "-10 s" --no-pager -o cat)
# Each locked clock contributes ~1 's2' (or 's3', stable) line per second. Require at least 8 per
# PHC over the 10 s window so a silently-unlocked secondary NIC is caught even
# when the other NICs log enough lines to cover it in an aggregate count.
want=8; bad=""; seen=" "
for IF in $IFACES; do
  PHC=$(pps_iface_phc "$IF")
  echo "pins ($IF/ptp$PHC): $(for p in /sys/class/ptp/ptp$PHC/pins/*; do [ -e "$p" ] && printf '%s=%s ' ${p##*/} "$(cat $p)"; done)"
  case "$seen" in *" $PHC "*) continue ;; esac
  seen="$seen$PHC "
  n=$(printf '%s\n' "$log10" | grep -cE "/dev/ptp$PHC offset .* s[23] ")
  echo "s2/s3 lines in last 10 s for $IF (/dev/ptp$PHC): $n (want >= $want)"
  [ "$n" -ge "$want" ] || bad="$bad $IF"
done
[ -z "$bad" ] && echo "RESULT=PASS step=ts2phc-server nclk=$NCLK holdover=$([ "$HOLD_OK" = 1 ] && echo "$HOLDOVER" || echo off)" \
  || { echo "RESULT=FAIL step=ts2phc-server nclk=$NCLK unlocked:${bad}"; rollback; exit 1; }
