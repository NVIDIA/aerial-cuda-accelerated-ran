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

# Back-to-back PTP functional test for a multi-NIC LLS-C1 pair WITHOUT RUs.
# Cable one port of each NIC under test between the two hosts (server <-> client).
#
#   server (default): free-running ptp4l grandmaster over every listed NIC
#           (boundary_clock_jbod). Needs no GNSS/ts2phc/DPLL, so it isolates the
#           PTP transport + HW-timestamp path on each NIC.
#   server --pps: full PPS-mode server bring-up (setup_pps.sh --role server):
#           GNSS -> DPLL -> ts2phc disciplines EVERY listed NIC's PHC, and ptp4l
#           is a serverOnly grandmaster on all of them. Then reports per NIC.
#   server --report: read-only per-NIC report (ptp4l port state, ts2phc offset).
#   client: slave to ONE chosen NIC and measure the recovered offset; --cycle
#           re-runs the client across a list of NICs in turn. A NIC without
#           carrier is SKIPPED (ptp4l is not reconfigured for it).
#
#   client --pps: full PPS-mode client bring-up per NIC (setup_pps.sh --role
#           client --iface NIC): the NIC's 1PPS becomes the board-DPLL reference
#           (NIC0 IN0_N, NIC1 IN0_P, NIC2 IN1_N) -> PLLB -> GP52 -> chrony, and
#           ptp4l slaves that NIC. Then measures as above and reports chrony.
#
# Without --pps the client drives ptp4l only (via ptp4l_role.sh) and leaves the
# board DPLL, GP52 and chrony as they are, so it exercises PTP PHC recovery,
# not the chain to CLOCK_REALTIME.
#
# Client end state: nothing is restored. ptp4l (with --pps also the DPLL /
# GP52 / chrony chain) stays on the last NIC in the list that had carrier,
# printed as 'end state:'. Re-run on the NIC you want for normal operation.
#
# Usage:
#   test_b2b_ptp.sh --role server [--pps] [--iface "aerial00 eno3np0 eno11np0"]
#   test_b2b_ptp.sh --role server --report [--iface LIST]
#   test_b2b_ptp.sh --role client --iface eno3np0
#   test_b2b_ptp.sh --role client --cycle "aerial00 eno3np0 eno11np0"
#   test_b2b_ptp.sh --role client --pps --cycle "aerial00 eno3np0 eno11np0"
#
#   --iface      repeatable and/or comma/space separated; interface names
#                (server: all GM NICs, first = primary NIC, default one port on
#                every detected board NIC; client: the NIC to slave to, default
#                aerial00).
#   --pps        run the full setup_pps.sh bring-up (server: once over all
#                NICs; client: once per tested NIC, that NIC as primary).
#                Extra setup_pps.sh options can be passed in SETUP_PPS_ARGS
#                (e.g. SETUP_PPS_ARGS="--skip-packages").
#   --report     server: read-only report, change nothing.
#   --cycle      client: test each NIC in the list sequentially.
#   --settle N   client: seconds to wait after ptp4l reaches SLAVE (default 30).
#   --window N   client: seconds of 1 Hz offset sampling (default 60).
#   --max-ns N   client: PASS if every sample has |master_offset| < N (default 100).
#   --expect-gm  client: required grandmasterIdentity (e.g. 001122.fffe.334455).
set -u
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=common.sh
. "$SCRIPT_DIR/common.sh"
ROLE=""; IFLIST=""; CYCLE=""; PPS=0; REPORT=0
SETTLE=30; WINDOW=60; MAXNS=100; EXPECT_GM=""
usage() {
  cat <<EOF
usage: sudo $0 --role server|client [options]

Back-to-back PTP functional test of a multi-NIC LLS-C1 pair without RUs: one
port of each NIC under test cabled between the two hosts. The server is a
ptp4l grandmaster on every listed NIC; the client slaves to one NIC at a time
and checks the recovered offset. A client NIC without carrier is skipped.

Options:
  --role server|client  node role (required)
  --iface IFLIST        repeatable and/or comma/space separated.
                          server: every grandmaster NIC, first = primary.
                                  Default: one port on every detected board NIC.
                          client: the NIC to slave to. Default: aerial00.
  --pps                 full setup_pps.sh bring-up (server: once over all NICs;
                        client: once per tested NIC, that NIC as primary)
  --report              server: read-only per-NIC report, change nothing
  --cycle LIST          client: test each NIC in LIST in turn
  --settle SEC          client: wait after ptp4l reaches SLAVE (default 30)
  --window SEC          client: 1 Hz offset sampling window (default 60)
  --max-ns NS           client: PASS if every |master_offset| < NS (default 100)
  --expect-gm ID        client: required grandmasterIdentity
  -h, --help            show this help

Environment:
  SETUP_PPS_ARGS        extra setup_pps.sh options with --pps (e.g. --skip-packages)

Nothing is restored on the client: ptp4l (with --pps also the DPLL/GP52/chrony
chain) stays on the last configured NIC, printed as 'end state:'.

Examples:
  sudo $0 --role server --iface aerial00,eno3np0,eno11np0
  sudo $0 --role client --cycle "aerial00 eno3np0 eno11np0"
  sudo $0 --role client --pps --cycle "aerial00 eno3np0"
EOF
  exit "${1:-0}"
}
while [ $# -gt 0 ]; do
  case "$1" in
    --role)   [ $# -ge 2 ] || { echo "missing value for --role"; usage 2; }; ROLE=$2; shift 2 ;;
    --iface)  [ $# -ge 2 ] || { echo "missing value for --iface"; usage 2; }; IFLIST="$IFLIST $2"; shift 2 ;;
    --cycle)  [ $# -ge 2 ] || { echo "missing value for --cycle"; usage 2; }; CYCLE=$2; shift 2 ;;
    --settle) [ $# -ge 2 ] || { echo "missing value for --settle"; usage 2; }; SETTLE=$2; shift 2 ;;
    --window) [ $# -ge 2 ] || { echo "missing value for --window"; usage 2; }; WINDOW=$2; shift 2 ;;
    --max-ns) [ $# -ge 2 ] || { echo "missing value for --max-ns"; usage 2; }; MAXNS=$2; shift 2 ;;
    --expect-gm) [ $# -ge 2 ] || { echo "missing value for --expect-gm"; usage 2; }; EXPECT_GM=$2; shift 2 ;;
    --pps)    PPS=1; shift ;;
    --report) REPORT=1; shift ;;
    -h|--help) usage 0 ;;
    *) echo "unknown arg: $1"; usage 2 ;;
  esac
done
case "$ROLE" in server|client) ;; *) echo "RESULT=FAIL reason=bad-or-missing-role"; usage 2 ;; esac
[ "$(id -u)" = 0 ] || { echo "RESULT=FAIL reason=run-as-root"; exit 2; }
[[ $SETTLE =~ ^[0-9]+$ && $WINDOW =~ ^[1-9][0-9]*$ && $MAXNS =~ ^[1-9][0-9]*$ ]] || {
  echo "RESULT=FAIL reason=bad-number (--settle >= 0, --window and --max-ns > 0, whole numbers)"; exit 2; }
[ -n "${IFLIST// /}" ] || IFLIST=$(pps_default_iflist "$ROLE")

PMC="pmc -u -b 0 -d 24"

# Map ptp4l portNumber -> interface via /etc/ptp.conf section order (ptp4l
# numbers ports 1..N in the order the [iface] sections appear). Prints the
# per-port state with its interface name.
report_ports() {
  local sections
  sections=$(awk '/^\[/{s=$0; gsub(/[][]/,"",s); if(s!="global") print s}' /etc/ptp.conf)
  echo "  ptp4l port states:"
  $PMC 'GET PORT_DATA_SET' 2>/dev/null | awk '
    /portIdentity/{pid=$2} /portState/{print pid" "$2}' | while read -r pid st; do
    n=${pid##*-}
    ifc=$(printf '%s\n' "$sections" | sed -n "${n}p")
    printf "    port %-2s %-12s %s\n" "$n" "${ifc:-?}" "$st"
  done
}

# Link state of one interface: carrier + speed, and whether ptp4l can use it.
link_line() {
  local ifc=$1 car sp phc
  car=$(cat "/sys/class/net/$ifc/carrier" 2>/dev/null || echo 0)
  sp=$(cat "/sys/class/net/$ifc/speed" 2>/dev/null || echo "?")
  phc=$(pps_iface_phc "$ifc" || echo none)
  printf "    %-12s ptp=%-4s carrier=%s speed=%s\n" "$ifc" "$phc" "$car" "$sp"
}

# Last ts2phc offset per listed NIC (ts2phc logs by /dev/ptpN).
report_ts2phc() {
  local ifc phc line
  systemctl is-active --quiet ts2phc-lls-c1 || { echo "  ts2phc-lls-c1: not active"; return 1; }
  echo "  ts2phc (GNSS 1PPS -> NIC PHC), last sample per NIC:"
  local log; log=$(journalctl -u ts2phc-lls-c1 --since "-5 s" -o cat --no-pager 2>/dev/null)
  local rc=0
  for ifc in $(pps_iface_list "$IFLIST"); do
    phc=$(pps_iface_phc "$ifc") || { printf "    %-12s no PHC\n" "$ifc"; rc=1; continue; }
    line=$(printf '%s\n' "$log" | grep "/dev/ptp$phc offset" | tail -1)
    if printf '%s' "$line" | grep -qE ' s[23] '; then
      printf "    %-12s /dev/ptp%-3s %s\n" "$ifc" "$phc" "${line#*offset}"
    else
      printf "    %-12s /dev/ptp%-3s NOT LOCKED (%s)\n" "$ifc" "$phc" "${line:-no samples}"; rc=1
    fi
  done
  return $rc
}

configure() {
  local role=$1; shift
  local pp="" i
  for i in "$@"; do pp="$pp --iface $i"; done
  # shellcheck disable=SC2086
  bash "$SCRIPT_DIR/ptp4l_role.sh" --role "$role" $pp
}

echo "===== back-to-back PTP test  role=$ROLE ====="

if [ "$ROLE" = server ]; then
  IFACES=$(pps_iface_list "$IFLIST")
  echo "server NICs: $(printf '%s ' $IFACES)"
  if [ "$REPORT" = 1 ]; then
    echo "  links:"; for i in $IFACES; do link_line "$i"; done
    report_ts2phc; report_ports
    echo "RESULT=PASS step=b2b-server-report"
    exit 0
  fi
  if [ "$PPS" = 1 ]; then
    pp=""; for i in $IFACES; do pp="$pp --iface $i"; done
    echo "## PPS server: setup_pps.sh --role server$pp ${SETUP_PPS_ARGS:-}"
    # shellcheck disable=SC2086
    bash "$SCRIPT_DIR/setup_pps.sh" --role server $pp ${SETUP_PPS_ARGS:-} \
      || { echo "RESULT=FAIL step=b2b-server mode=pps (setup_pps.sh failed)"; exit 1; }
    echo "  links:"; for i in $IFACES; do link_line "$i"; done
    report_ts2phc || { echo "RESULT=FAIL step=b2b-server mode=pps reason=ts2phc-not-locked"; exit 1; }
    report_ports
    echo "RESULT=PASS step=b2b-server mode=pps (GNSS-disciplined GM on the NICs above)"
    exit 0
  fi
  echo "free-running grandmaster (no GNSS/ts2phc/DPLL; transport test only)"
  # Clean start as in setup_pps.sh: no ts2phc/phc2sys/chrony left writing the PHCs,
  # perouts disarmed, DPLL role profiles back to factory.
  bash "$SCRIPT_DIR/stop_all.sh" || { echo "RESULT=FAIL step=b2b-server reason=stop-all"; exit 1; }
  configure server $IFACES || { echo "RESULT=FAIL step=b2b-server"; exit 1; }
  report_ports
  echo "RESULT=PASS step=b2b-server mode=freerun"
  exit 0
fi

# ---- client ----
LIST=$(pps_iface_list "${CYCLE:-$IFLIST}")

# Sample TIME_STATUS_NP / PORT_DATA_SET at 1 Hz for WINDOW s and judge.
# Prints one stats line and returns 0 on PASS.
measure_client() {
  local ifc=$1 t st off gm pres d out
  out=$(mktemp)
  for (( t=0; t<WINDOW; t++ )); do
    st=$($PMC 'GET PORT_DATA_SET' 2>/dev/null | awk '/portState/{print $2; exit}')
    read -r off gm pres < <($PMC 'GET TIME_STATUS_NP' 2>/dev/null | awk '
      /master_offset/{o=$2} /gmIdentity/{g=$2} /gmPresent/{p=$2} END{print o, g, p}')
    echo "$t ${st:-?} ${off:-?} ${gm:-?} ${pres:-?}" >> "$out"
    sleep 1
  done
  d=$($PMC 'GET CURRENT_DATA_SET' 2>/dev/null | awk '/meanPathDelay/{print $2}')
  awk -v max="$MAXNS" -v egm="$EXPECT_GM" -v ifc="$ifc" -v d="${d:-?}" '
    { n++
      ok = ($2=="SLAVE" && $5=="true" && $3 ~ /^-?[0-9]+$/ && (egm=="" || $4==egm))
      if (!ok) { bad++; if (!first) first=$0; next }
      v=$3+0; a=(v<0)?-v:v; s+=v; ss+=v*v; m++
      if (m==1 || v<mn) mn=v; if (m==1 || v>mx) mx=v; if (a>amax) amax=a
      if (a>=max) over++
      gm=$4 }
    END {
      if (m>0) { mean=s/m; rms=sqrt(ss/m) }
      printf "  NIC=%s samples=%d valid=%d over_%dns=%d min=%s max=%s mean=%.1f rms=%.1f max_abs=%s meanPathDelay=%s gm=%s\n",
        ifc, n, m, max, over+0, (m?mn:"?"), (m?mx:"?"), mean, rms, (m?amax:"?"), d, (gm?gm:"?")
      if (bad) printf "  invalid samples=%d (not SLAVE / no GM / wrong GM); first: %s\n", bad, first
      exit !(m==n && n>0 && over+0==0)
    }' "$out"
  local rc=$?
  rm -f "$out"
  return $rc
}

npass=0; nfail=0; nskip=0; summary=""; left=""; partial=""
for ifc in $LIST; do
  echo
  echo "----- client slaving to $ifc -----"
  if ! ip link show "$ifc" >/dev/null 2>&1; then
    echo "  SKIP: $ifc not present on this host"; nskip=$((nskip+1)); summary="$summary $ifc=SKIP(absent)"; continue
  fi
  # Gate on carrier BEFORE touching ptp4l, so an uncabled NIC leaves the
  # current client configuration in place.
  ip link set dev "$ifc" up 2>/dev/null
  for (( w=0; w<10; w++ )); do [ "$(cat "/sys/class/net/$ifc/carrier" 2>/dev/null)" = 1 ] && break; sleep 1; done
  link_line "$ifc"
  if [ "$(cat "/sys/class/net/$ifc/carrier" 2>/dev/null)" != 1 ]; then
    echo "  SKIP: $ifc has no carrier (cable/module not detected)"
    nskip=$((nskip+1)); summary="$summary $ifc=SKIP(no-link)"; continue
  fi
  # A failed setup may have changed part of the configuration: the end state is
  # unknown until a later NIC configures successfully.
  if [ "$PPS" = 1 ]; then
    echo "  ## PPS client: setup_pps.sh --role client --iface $ifc ${SETUP_PPS_ARGS:-}"
    # shellcheck disable=SC2086
    bash "$SCRIPT_DIR/setup_pps.sh" --role client --iface "$ifc" ${SETUP_PPS_ARGS:-} 2>&1 | sed 's/^/    /'
    if [ "${PIPESTATUS[0]}" != 0 ]; then
      echo "  RESULT=FAIL nic=$ifc (setup_pps.sh client failed)"
      partial=$ifc; nfail=$((nfail+1)); summary="$summary $ifc=FAIL(setup)"; continue
    fi
  elif ! configure client "$ifc"; then
    echo "  RESULT=FAIL nic=$ifc (ptp4l did not reach SLAVE)"
    partial=$ifc; nfail=$((nfail+1)); summary="$summary $ifc=FAIL(no-slave)"; continue
  fi
  left=$ifc partial=""
  echo "  settling ${SETTLE}s, then sampling master_offset for ${WINDOW}s (limit |offset| < ${MAXNS} ns)"
  sleep "$SETTLE"
  report_ports
  ok=1
  measure_client "$ifc" || ok=0
  if [ "$PPS" = 1 ]; then
    echo "  chrony: $(chronyc -n sources 2>/dev/null | awk '$2=="GP52"{print; exit}')"
    echo "  chrony: $(chronyc tracking 2>/dev/null | awk -F': *' '/^(System time|Leap status)/{printf "%s=%s  ", $1, $2}')"
    chronyc -n sources 2>/dev/null | grep -q '^#\* *GP52' || { echo "  chrony is not selecting GP52"; ok=0; }
  fi
  if [ "$ok" = 1 ]; then
    echo "  RESULT=PASS nic=$ifc"; npass=$((npass+1)); summary="$summary $ifc=PASS"
  else
    echo "  RESULT=FAIL nic=$ifc"; nfail=$((nfail+1)); summary="$summary $ifc=FAIL"
  fi
done

echo
echo "client summary:$summary"
[ "$PPS" = 1 ] || echo "note: PTP plane only; add --pps to also move the client DPLL/GP52/chrony chain to each NIC."
if [ -n "$partial" ]; then
  echo "end state: unknown: configuration for $partial failed part-way${left:+ (last configured: $left)}; check with status.sh"
else
  echo "end state: ptp4l client ${left:+on $left}${left:-unchanged (no NIC configured)}$([ "$PPS" = 1 ] && [ -n "$left" ] && echo ", DPLL/GP52/chrony on $left")"
fi
if [ "$nfail" -gt 0 ] || [ "$npass" = 0 ]; then
  echo "RESULT=FAIL step=b2b-client pass=$npass fail=$nfail skip=$nskip"; exit 1
fi
echo "RESULT=PASS step=b2b-client pass=$npass fail=$nfail skip=$nskip"
