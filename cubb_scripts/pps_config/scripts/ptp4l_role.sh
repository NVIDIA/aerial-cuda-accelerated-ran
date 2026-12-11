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

# ptp4l role on the fronthaul link(s) (domain 24, L2, HW timestamps; existing
# ptp4l.service + /etc/ptp.conf). A single ptp4l instance spans all NICs: with
# more than one interface it sets boundary_clock_jbod 1 so one process masters
# (server) or slaves (client) a port on each NIC's own PHC.
#   server: serverOnly 1 (never becomes a PTP SLAVE, so it never writes the
#           ts2phc-owned PHCs), config clockClass 248 / accuracy 0xfe; at run
#           time lls-c1-clockclass.service (ptp_clock_class.py) sets the class
#           from the DPLL GNSS state
#   client: clientOnly 1
# Both roles add delayAsymmetry 0 to [global] only when [global] has none; an
# existing (calibrated) value is never overwritten.
# Prints prior values (rollback).
# Usage: ptp4l_role.sh [-h|--help] --role server|client [--iface IFLIST] [--iface IFACE ...]
#   --iface may be repeated and/or comma/space separated; interface names.
#   server: any number, first = primary; default one port on every detected
#   board NIC. client: exactly one; default aerial00. Missing [iface] sections are
#   appended to /etc/ptp.conf; the primary section's body is the template
#   (or the first existing port section's body if the primary has none).
# Set DRYRUN=1 to print the resulting /etc/ptp.conf (to a temp copy) and the key
# changes without touching the live config or restarting ptp4l.
set -u
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=common.sh
. "$SCRIPT_DIR/common.sh"
DRYRUN=${DRYRUN:-0}
ROLE=""; IFLIST=""
usage() {
  cat <<EOF
usage: sudo $0 --role server|client [--iface IFLIST]

Setup step: set the ptp4l role in /etc/ptp.conf (domain 24, L2, hardware
timestamps) and restart ptp4l.service. One ptp4l instance spans every listed
NIC (boundary_clock_jbod 1 with more than one). Prints the prior values
(rollback). Normally run by setup_pps.sh and setup_legacy.sh.

Options:
  --role server|client  server: serverOnly 1 grandmaster (clockClass set at run
                        time by lls-c1-clockclass.service).
                        client: clientOnly 1. (required)
  --iface IFLIST        interface name(s); repeatable and/or comma/space separated.
                          server: any number, first = primary.
                                  Default: one port on every detected board NIC.
                          client: exactly one. Default: aerial00.
  -h, --help            show this help

Environment:
  DRYRUN=1              print the resulting /etc/ptp.conf (temp copy) and the key
                        changes; touch neither the live config nor ptp4l

Missing [iface] sections are appended, using the primary section's body as the
template. delayAsymmetry 0 is added to [global] only when it has none.

Examples:
  sudo $0 --role server --iface aerial00,eno3np0
  sudo DRYRUN=1 $0 --role client
EOF
  exit "${1:-0}"
}
while [ $# -gt 0 ]; do
  case "$1" in
    --role) [ $# -ge 2 ] || { echo "missing value for --role"; usage 2; }; ROLE=$2; shift 2 ;;
    --iface) [ $# -ge 2 ] || { echo "missing value for --iface"; usage 2; }; IFLIST="$IFLIST $2"; shift 2 ;;
    -h|--help) usage 0 ;;
    *) echo "unknown arg: $1"; usage 2 ;;
  esac
done
case "$ROLE" in
  server|client) ;;
  *) echo "RESULT=FAIL reason=bad-or-missing-role"; usage 2 ;;
esac
[ "$DRYRUN" = 1 ] || [ "$(id -u)" = 0 ] || { echo "RESULT=FAIL reason=run-as-root"; exit 2; }
[ -n "${IFLIST// /}" ] || IFLIST=$(pps_default_iflist "$ROLE")
IFACES=$(pps_iface_list "$IFLIST")
[ -n "$IFACES" ] || { echo "RESULT=FAIL reason=empty-iface-list"; exit 2; }
PRIMARY=$(printf '%s\n' "$IFACES" | head -1)
NIF=$(printf '%s\n' "$IFACES" | grep -c .)
[ "$ROLE" = client ] && [ "$NIF" -gt 1 ] && {
  echo "RESULT=FAIL reason=client-takes-one-iface got='$(printf '%s ' $IFACES)'"; exit 2; }
CF=/etc/ptp.conf
if [ "$DRYRUN" = 1 ]; then
  [ -r $CF ] || { echo "RESULT=FAIL reason=no-$CF"; exit 2; }
else
  [ -w $CF ] || { echo "RESULT=FAIL reason=no-$CF"; exit 2; }
fi
case "$ROLE" in
  server) KV="serverOnly=1 clientOnly=0 delayAsymmetry=0 clockClass=248 clockAccuracy=0xfe"; WANT=MASTER;;
  client) KV="serverOnly=0 clientOnly=1 delayAsymmetry=0"; WANT=SLAVE;;
esac

# The template for any port section we add is the body of an existing port
# section: the primary's if present, otherwise the first port section in the
# file (e.g. a client re-pointed from aerial00 to a single secondary NIC, whose
# section the previous run pruned). Refuse if there is no port section at all
# rather than guess the port options.
TEMPLATE=$PRIMARY
awk -v s="[$PRIMARY]" '$0==s{f=1} END{exit !f}' "$CF" || \
  TEMPLATE=$(awk '/^\[/{s=$0; gsub(/[][]/,"",s); if(s!="global"){print s; exit}}' "$CF")
[ -n "$TEMPLATE" ] || { echo "RESULT=FAIL reason=ptp.conf-has-no-port-section"; exit 2; }
[ "$TEMPLATE" = "$PRIMARY" ] || echo "no [$PRIMARY] section; using [$TEMPLATE] as the port template"

# Extract the template port section body (lines after [TEMPLATE] up to the next
# section header or EOF). Used verbatim for any NIC section we append.
primary_body() {
  awk -v s="[$TEMPLATE]" '
    $0==s {inb=1; next}
    /^\[/ {inb=0}
    inb {print}
  ' "$CF"
}

# client PHC must have exactly one writer: ptp4l. Do not restart ptp4l while
# ts2phc or phc2sys is still running.
if [ "$DRYRUN" != 1 ] && [ "$ROLE" = client ]; then
  pps_require_stopped ts2phc-lls-c1 ts2phc || exit 1
  pps_require_stopped ts2phc || exit 1
  pps_require_stopped phc2sys || exit 1
fi

# In DRYRUN edit a throwaway copy so the live config is never touched.
if [ "$DRYRUN" = 1 ]; then
  WORK=$(mktemp); cp "$CF" "$WORK"; CF=$WORK
fi

for IF in $IFACES; do
  PHC=$(pps_iface_phc "$IF") && echo "$IF -> /dev/ptp$PHC" \
    || echo "$IF -> (no PHC; interface may be down) " 
done

printf "PRIOR:"; for kv in $KV; do k=${kv%%=*}; printf " %s=%s" $k "$(awk -v k=$k '$1==k{print $2}' $CF | head -1)"; done
printf " boundary_clock_jbod=%s\n" "$(awk '$1=="boundary_clock_jbod"{print $2}' $CF | head -1)"

for kv in $KV; do
  k=${kv%%=*}; v=${kv#*=}
  if [ "$k" = delayAsymmetry ]; then
    awk '/^\[/{g=($0=="[global]")} g && $1=="delayAsymmetry"{f=1} END{exit !f}' $CF \
      || sed -i "/^\[global\]/a $k $v" $CF
  elif grep -qE "^[[:space:]]*$k[[:space:]]" $CF; then sed -i -E "s/^[[:space:]]*$k[[:space:]].*/$k $v/" $CF
  else sed -i "/^\[global\]/a $k $v" $CF; fi
done

# Capture the template port body before pruning (the template may be pruned).
body=$(primary_body)

# Prune stale port sections so /etc/ptp.conf reflects exactly the requested
# NICs: keep [global] and only the listed interfaces. This lets the client pick
# one NIC (NIC0/NIC1/NIC2) for a back-to-back test without leftover sections
# from a previous multi-NIC run making ptp4l open ports it should not.
keep=" $(printf '%s ' $IFACES)"
tmp=$(mktemp)
awk -v keep="$keep" '
  /^\[/ { s=$0; gsub(/[][]/,"",s); drop = (s!="global") && (index(keep," " s " ")==0);
          if (drop) next }
  { if (!drop) print }
' "$CF" > "$tmp" && cat "$tmp" > "$CF"; rm -f "$tmp"

# boundary_clock_jbod lets one ptp4l span multiple PHCs (one per NIC). Enable it
# only for a multi-NIC config; a single NIC keeps the plain single-PHC instance.
if [ "$NIF" -gt 1 ]; then jb=1; else jb=0; fi
if grep -qE '^[[:space:]]*boundary_clock_jbod[[:space:]]' $CF; then
  sed -i -E "s/^[[:space:]]*boundary_clock_jbod[[:space:]].*/boundary_clock_jbod $jb/" $CF
elif [ "$jb" = 1 ]; then
  sed -i "/^\[global\]/a boundary_clock_jbod $jb" $CF
fi

# Ensure every listed NIC has a port section; append missing ones using the
# primary's body so secondary links inherit delay_mechanism / transport.
for IF in $IFACES; do
  awk -v s="[$IF]" '$0==s{f=1} END{exit !f}' "$CF" && continue
  { printf '\n[%s]\n' "$IF"; printf '%s\n' "$body"; } >> "$CF"
  echo "appended section [$IF]"
done

printf "NOW:  "; for kv in $KV; do k=${kv%%=*}; printf " %s=%s" $k "$(awk -v k=$k '$1==k{print $2}' $CF | head -1)"; done
printf " boundary_clock_jbod=%s\n" "$(awk '$1=="boundary_clock_jbod"{print $2}' $CF | head -1)"
grep -E '^(domainNumber|network_transport|time_stamping|delay_mechanism|twoStepFlag)' $CF | tr -s ' ' | tr '\n' ';'; echo
echo "sections: $(awk '/^\[/{s=$0;gsub(/[][]/,"",s); if(s!="global") printf "%s ", s}' $CF)"

if [ "$DRYRUN" = 1 ]; then
  echo "## DRYRUN: resulting /etc/ptp.conf (not applied):"
  sed 's/^/  | /' "$CF"
  rm -f "$WORK"
  echo "RESULT=PASS step=ptp4l role=$ROLE mode=dryrun nif=$NIF jbod=$jb"
  exit 0
fi

# Bring each listed interface administratively up and enable TX HW timestamping
# before ptp4l starts. In PPS mode the stock ptp4l.service only prepares its
# original interface, so secondary NICs would otherwise go FAULTY (ptp4l cannot
# timestamp their Delay_Req). Idempotent on an already-configured primary.
ptp4l_prepare_iface() {
  local IF=$1 rc=0
  ip link set dev "$IF" up 2>/dev/null || { echo "  warn: cannot set $IF up"; rc=1; }
  ethtool --set-priv-flags "$IF" tx_port_ts on 2>/dev/null \
    || echo "  warn: tx_port_ts not set on $IF (unsupported?)"
  ethtool -A "$IF" rx off tx off 2>/dev/null || true
  return $rc
}
for IF in $IFACES; do ptp4l_prepare_iface "$IF" && echo "prepared $IF (up + tx_port_ts, pause off)"; done
# Give just-enabled links a moment to negotiate carrier before counting.
sleep 3

# How many of the listed NICs are actually up: only those can reach WANT, so a
# down secondary link does not fail the step (it is reported, not required).
count_up() { local n=0 IF; for IF in $IFACES; do [ "$(cat /sys/class/net/$IF/operstate 2>/dev/null)" = up ] && n=$((n+1)); done; echo $n; }
count_state() { pmc -u -b 0 -d 24 'GET PORT_DATA_SET' 2>/dev/null | awk -v w=$WANT '/portState/ && $2==w {n++} END{print n+0}'; }
up=$(count_up)
[ "$(cat /sys/class/net/$PRIMARY/operstate 2>/dev/null)" = up ] || {
  echo "RESULT=FAIL reason=primary-$PRIMARY-not-up"; exit 1; }

systemctl enable ptp4l >/dev/null 2>&1; systemctl restart ptp4l
nst=0; t0=$SECONDS; while [ $((SECONDS-t0)) -lt 90 ]; do
  nst=$(count_state)
  [ "$nst" -ge "$up" ] && break; sleep 3; done
echo "ports in $WANT: $nst of $up up-interface(s) after $((SECONDS-t0)) s"
pmc -u -b 0 -d 24 'GET PORT_DATA_SET' 2>/dev/null | awk '/portIdentity|portState/{print "  "$1" "$2}'
pmc -u -b 0 -d 24 'GET PARENT_DATA_SET' 2>/dev/null | grep -E 'grandmasterIdentity|gm.ClockQuality|grandmasterClockClass'
[ "$ROLE" = client ] && { sleep 15; pmc -u -b 0 -d 24 'GET TIME_STATUS_NP' 2>/dev/null | grep -E 'master_offset|gmIdentity'; journalctl -u ptp4l --since "-8 s" -o cat --no-pager | tail -3; }
# Judge the links and port states as they are now, not as first sampled.
up=$(count_up); nst=$(count_state)
[ "$nst" -ge "$up" ] && [ "$up" -ge 1 ] || { echo "RESULT=FAIL step=ptp4l role=$ROLE nif=$NIF up=$up got=$nst"; exit 1; }

# Server: lls-c1-clockclass advertises the GNSS state as the clockClass
# (6 locked, 7 holdover, 160 out of holdover spec, 248 never locked).
CC_LIB=/usr/local/lib/lls-c1-clockclass CC_UNIT=lls-c1-clockclass.service
if [ "$ROLE" = server ]; then
  install -d -m 0755 $CC_LIB
  install -m 0755 "$SCRIPT_DIR/ptp_clock_class.py" "$SCRIPT_DIR/esmc_server.py" $CC_LIB/ || exit 1
  cat > /etc/systemd/system/$CC_UNIT <<EOF
[Unit]
Description=LLS-C1 PTP server: GNSS state as the advertised clockClass
After=ptp4l.service
Wants=ptp4l.service

[Service]
Type=simple
ExecStart=/usr/bin/python3 $CC_LIB/ptp_clock_class.py --domain 24
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF
  systemctl daemon-reload && systemctl enable $CC_UNIT >/dev/null 2>&1 && systemctl restart $CC_UNIT || {
    echo "RESULT=FAIL reason=$CC_UNIT-start"; exit 1; }
  cc=""; t0=$SECONDS
  while [ $((SECONDS-t0)) -lt 30 ]; do
    cc=$(pmc -u -b 0 -d 24 'GET GRANDMASTER_SETTINGS_NP' 2>/dev/null | awk '$1=="clockClass"{print $2}')
    [ -n "$cc" ] && [ "$cc" != 248 ] && break; sleep 2
  done
  echo "clockClass ${cc:-?} after $((SECONDS-t0)) s ($CC_UNIT; 248 = DPLL not GNSS-locked yet)"
  journalctl -u $CC_UNIT -n 3 --no-pager -o cat
else
  if [ -e /etc/systemd/system/$CC_UNIT ] || [ -d $CC_LIB ]; then
    systemctl disable --now $CC_UNIT >/dev/null 2>&1
    rm -rf /etc/systemd/system/$CC_UNIT $CC_LIB; systemctl daemon-reload
    echo "$CC_UNIT removed (client role)"
  fi
fi
echo "RESULT=PASS step=ptp4l role=$ROLE nif=$NIF up=$up"
