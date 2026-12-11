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

# LLS-C1 timing status (read-only). Reports THIS node's role (server/client) and
# timing mode (pps/legacy), lists the related service states (with the state
# expected for the detected mode), and shows key clock-sync health. Changes
# nothing. Run it ON the node; root is not required but gives fuller detail
# (pmc / phc_ctl / journalctl may need sudo).
#
# Role   is read from /etc/ptp.conf (clientOnly) and cross-checked against the
#        live ptp4l portState (MASTER=server, SLAVE=client).
# Mode   is read from /etc/lls-c1-timing-mode (written by setup_pps.sh=pps /
#        setup_legacy.sh=legacy); if absent it is inferred from the services.
# Usage: status.sh [-h|--help]
set -u

usage() {
  cat <<EOF
usage: [sudo] $0

LLS-C1 timing status (read-only). Detects this node's role (server/client) and
timing mode (pps/legacy), lists the related services against the state expected
for that mode, and reports clock-sync health, time-error warnings and whether
the node is SETTLED. Changes nothing.

Options:
  -h, --help   show this help

Role is read from /etc/ptp.conf (clientOnly) and cross-checked with the ptp4l
portState; mode from /etc/lls-c1-timing-mode (else inferred from the services).
Root is not required, but without it several checks print SKIP.
EOF
  exit "${1:-0}"
}
case "${1:-}" in
  -h|--help) usage 0 ;;
  "") ;;
  *) echo "unknown arg: $1"; usage 2 ;;
esac
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=common.sh
. "$SCRIPT_DIR/common.sh"
IFACE_DEFAULT=aerial00
PTPCONF=/etc/ptp.conf
MODEFILE=/etc/lls-c1-timing-mode
TCONF=/etc/linuxptp/ts2phc-lls-c1.conf
ESMC=/usr/local/lib/lls-c1-esmc/esmc_server.py
CSV=/var/log/dpll-comparator/samples.csv
P=/sys/module/th500_gp52_gp72_pps/parameters
UNITS="th500-gp52-gp72-pps chrony ptp4l phc2sys phc2sys-lls-c1-nics ts2phc-lls-c1 dpll-comparator-logger lls-c1-esmc lls-c1-clockclass"

say(){ printf '%s\n' "$*"; }
hr(){  printf '%s\n' "-------------------------------------------------------------------"; }

ROOT=0; [ "$(id -u)" = 0 ] && ROOT=1
HOST=$(hostname -s)
[ "$ROOT" = 1 ] || say "(note: not root - pmc/phc_ctl/journalctl detail may be limited; re-run with sudo)"

# ---- snapshot: every source below is read once; later sections parse these ---
declare -A EN ACT PHCOF
for u in $UNITS; do
  EN[$u]=$(systemctl is-enabled "$u" 2>/dev/null)
  ACT[$u]=$(systemctl is-active "$u" 2>/dev/null)
done
act(){ [ "${ACT[$1]:-}" = active ]; }

# ---- role + iface from /etc/ptp.conf -----------------------------------------
role=unknown; roletag=""; IFACE=""
if [ -r "$PTPCONF" ]; then
  if   grep -qE '^[[:space:]]*clientOnly[[:space:]]+1' "$PTPCONF"; then role=client
  elif grep -qE '^[[:space:]]*clientOnly[[:space:]]+0' "$PTPCONF"; then role=server
  fi
  roletag=$(grep -E '^#[[:space:]]*Role:' "$PTPCONF" | head -1 | sed 's/^#[[:space:]]*Role:[[:space:]]*//')
  # All non-global sections are fronthaul NICs (one ptp4l instance spans them).
  IFACES=$(awk '/^\[/{s=$0; gsub(/[][]/,"",s); if(s!="global") print s}' "$PTPCONF")
  IFACE=$(printf '%s\n' "$IFACES" | head -1)
fi
: "${IFACE:=$IFACE_DEFAULT}"
: "${IFACES:=$IFACE}"

# ---- mode from the marker file, else inferred from services ------------------
mode=$(cat "$MODEFILE" 2>/dev/null | tr -d '[:space:]'); mode_src="$MODEFILE"
if [ -z "$mode" ]; then
  mode_src="inferred(services)"
  if   act chrony  && ! act phc2sys; then mode=pps
  elif act phc2sys && ! act chrony ; then mode=legacy
  else mode=unknown; fi
fi

PDS=$(pmc -u -b 0 -d 24 'GET PORT_DATA_SET' 2>/dev/null)
TSN=""; [ "$role" = server ] || TSN=$(pmc -u -b 0 -d 24 'GET TIME_STATUS_NP' 2>/dev/null)
CTRK="" CSRC=""
if [ "$mode" = pps ] && command -v chronyc >/dev/null 2>&1; then
  CTRK=$(chronyc -n tracking 2>/dev/null)
  CSRC=$(chronyc -n sources 2>/dev/null)
fi
esmc_q="" esmc_sent=""
if [ -x "$ESMC" ] || act lls-c1-esmc; then
  esmc_q=$(timeout 10 python3 "$ESMC" --status 2>&1 | head -1)
  esmc_sent=$(cat /run/lls-c1-esmc.state 2>/dev/null)
fi
TJ=""; [ "$mode" = pps ] && [ "$role" = server ] && TJ=$(journalctl -u ts2phc-lls-c1 --since -30s -o cat 2>/dev/null)
read -r thold tthr <<< "$(awk '$1=="ts2phc.holdover"{h=$2} $1=="servo_offset_threshold"{t=$2} END{print (h==""?"-":h), (t==""?0:t)}' "$TCONF" 2>/dev/null)"
[ "${thold:--}" = - ] && thold=""
CSV_FRESH=0
[ -r "$CSV" ] && [ $(( $(date +%s) - $(stat -Lc %Y "$CSV") )) -lt 10 ] && CSV_FRESH=1
fresh_csv() { [ "$CSV_FRESH" = 1 ]; }
for ifc in $IFACES; do PHCOF[$ifc]=$(pps_iface_phc "$ifc" 2>/dev/null); done

# ---- cross-check role via live ptp4l portState -------------------------------
pstate=$(awk '/portState/{print $2; exit}' <<< "$PDS")
case "$pstate" in MASTER) role_pmc=server;; SLAVE) role_pmc=client;; *) role_pmc="";; esac

say "================= LLS-C1 timing status ================="
say "host : $HOST    time(UTC): $(date -u +%Y-%m-%dT%H:%M:%SZ)"
say "ROLE : $role${roletag:+  (ptp.conf Role: $roletag)}${role_pmc:+  [live ptp4l portState=$pstate -> $role_pmc]}"
say "MODE : $mode   (source: $mode_src)"
say "iface: $(printf '%s ' $IFACES) (primary=$IFACE)"
[ -n "$role_pmc" ] && [ "$role" != unknown ] && [ "$role_pmc" != "$role" ] && \
  say "WARN : ptp.conf role ($role) disagrees with live ptp4l ($role_pmc)"
hr

# ---- services (enabled / active, vs expected for this mode) ------------------
exp(){ # echo y|n|- : expected-active for "$mode:$1"
  case "$mode:$1" in
    pps:chrony|pps:ptp4l) echo y;;
    pps:phc2sys)        echo n;;
    pps:ts2phc-lls-c1|pps:lls-c1-clockclass) [ "$role" = server ] && echo y || echo n;;
    legacy:ptp4l|legacy:phc2sys) echo y;;
    legacy:chrony|legacy:ts2phc-lls-c1|legacy:lls-c1-clockclass) echo n;;
    *) echo -;;
  esac
}
say "## services                enabled   / active       expect"
for u in $UNITS; do
  en=${EN[$u]:-n/a}
  ac=${ACT[$u]:-unknown}
  e=$(exp "$u"); mark=""
  [ "$e" = y ] && [ "$ac" != active ] && mark="  <- expected ACTIVE"
  [ "$e" = n ] && [ "$ac" = active  ] && mark="  <- expected inactive"
  printf "%-26s %-9s / %-12s %s%s\n" "$u" "$en" "$ac" "$e" "$mark"
done
if command -v docker >/dev/null 2>&1; then
  sc=$(docker ps --filter name=synce --format '{{.Names}} {{.Status}}' 2>/dev/null)
  say "synce client (docker, optional) ${sc:-not running}"
fi
[ -x "$ESMC" ] && say "synce server: $esmc_q sent: ${esmc_sent:--}"
hr

# ---- GP52/GP72 kernel driver counters (driver installed outside these scripts) -
say "## GP52/GP72 kernel driver (prerequisite)"
if [ -r "$P/events" ]; then
  for x in events rejected_events output_pulses_armed output_skipped output_last_error; do
    printf "  %-22s %s\n" "$x" "$(cat "$P/$x" 2>/dev/null)"
  done
  for d in /sys/class/pps/pps*; do
    [ "$(cat "$d/name" 2>/dev/null)" = th500-gp52 ] && say "  gp52_pps_device        /dev/${d##*/}"
  done
else
  say "  module th500_gp52_gp72_pps not loaded  <- install and load it (PPS mode needs it)"
fi
hr

# ---- clock sync health -------------------------------------------------------
say "## clock sync"
if command -v phc_ctl >/dev/null 2>&1; then
  ktai=$(python3 -c 'import time; print(round(time.clock_gettime(time.CLOCK_TAI) - time.time()))' 2>/dev/null)
  for ifc in $IFACES; do
    phc=${PHCOF[$ifc]}
    oper=$(cat "/sys/class/net/$ifc/operstate" 2>/dev/null)
    [ -n "$phc" ] || { say "  NIC $ifc : no PHC (oper=$oper)"; continue; }
    d=$(python3 - "$ifc" <<'PY' 2>/dev/null
import subprocess, sys, time, re
o = subprocess.run(["phc_ctl", sys.argv[1], "get"], capture_output=True, text=True).stdout
m = re.search(r"clock time is (\d+)", o)
print(int(m.group(1)) - int(time.clock_gettime(time.CLOCK_TAI)) if m else "?")
PY
)
    say "  NIC $ifc (ptp$phc, oper=$oper) PHC vs CLOCK_TAI : ${d} s (want ~0 when PHC is on TAI; kernel TAI-UTC ${ktai:-?} s)"
  done
fi
pmc -u -b 0 -d 24 'GET CURRENT_DATA_SET' 2>/dev/null | grep -E 'offsetFromMaster|meanPathDelay' | sed 's/^/  ptp4l /'
nport=$(grep -c portState <<< "$PDS")
[ -n "$pstate" ] && say "  ptp4l portState        $pstate  (ports reporting: ${nport:-0})"
[ "$role" = client ] && grep -E 'master_offset|gmPresent' <<< "$TSN" | sed 's/^/  ptp4l /'
if [ "$mode" = pps ] && command -v chronyc >/dev/null 2>&1; then
  awk '$2=="GP52"{print "  chrony GP52 state      "$1"  (want #*)"}' <<< "$CSRC"
  grep -E 'Reference ID|System time|RMS offset' <<< "$CTRK" | sed 's/^/  chrony /'
fi
hr

# ---- phase settlement: shared by the two PPS end-to-end measurements --------
# PLLB (0.1 mHz loop) can keep moving its output phase after a (re)lock while
# every lock bit already reads OK. This is informational and is not counted in
# time_error_warnings.
SETTLE_MIN=${SETTLE_MIN:-90}
SETTLE_SLOPE=${SETTLE_SLOPE:-1}   # ns/min
SETTLE_GAP=${SETTLE_GAP:-10}      # ns
unsettled="" unknown=""
st(){ # name verdict detail
  say "  $(printf '%-38s' "$1") $2  ($3)"
  case $2 in SETTLED) ;; UNKNOWN) unknown="$unknown, $1" ;; *) unsettled="$unsettled, $1" ;; esac
}
PLLB_REC=""
if act lls-c1-esmc || act lls-c1-clockclass; then PLLB_REC=$(cat /run/lls-c1-pllb.state 2>/dev/null); fi
WSTAMP=$(stat -c %Y /run/lls-c1-dpll-write.stamp 2>/dev/null)
epoch() {
  local s
  s=$(sed -n 's/.*since=\([0-9]*\).*/\1/p' <<< "$PLLB_REC")
  echo $(( ${WSTAMP:-0} > ${s:-0} ? ${WSTAMP:-0} : ${s:-0} ))
}
# Six 5-minute medians over the last 30 minutes of the current DPLL epoch.
# Before all six bins are populated, report SETTLING with slope N/A.
wander() {
  local f accept_plla_holdover=0
  # On the client PLLA is only a passive phase detector, so 0x42 remains usable
  # when the measured branch is valid and PLLB (the timebase) is locked.
  [ "$role" = client ] && accept_plla_holdover=1
  for f in $(ls -1t /var/log/dpll-comparator/samples_*.csv 2>/dev/null | head -2); do tail -n 2100 "$f"; done |
  python3 -c '
import sys, time, statistics as s
win, nb, now, epoch = 1800.0, 6, time.time(), float(sys.argv[3])
accept_plla_holdover = sys.argv[4] == "1"
bins = [[] for _ in range(nb)]
for l in sys.stdin:
    p = l.rstrip().split(",")
    try: t, v = float(p[1]), float(p[3])
    except (IndexError, ValueError): continue
    valid = p[8] == "locked" or (
        accept_plla_holdover and p[5] == "0x42" and p[6] == "0x44")
    if 0 <= now - t < win and t >= epoch and p[4] == "true" and valid:
        bins[min(nb - 1, int((t - now + win) * nb / win))].append(v)
counts = [len(b) for b in bins]
ready = sum(n >= 0.8 * win / nb for n in counts)
if ready < nb:
    age = min(win, max(0.0, now - epoch)) / 60
    print("SETTLING", f"slope N/A; window {age:.0f}/30 min; {sum(counts)} usable samples"); sys.exit()
x = [(i + 0.5) * win / nb / 60 for i in range(nb)]
y = [s.median(b) for b in bins]
mx, my = sum(x) / nb, sum(y) / nb
k = sum((a - mx) * (b - my) for a, b in zip(x, y)) / sum((a - mx) ** 2 for a in x)
d = y[-1] - s.median(v for b in bins for v in b)
kmax, dmax = float(sys.argv[1]), float(sys.argv[2])
print("SETTLED" if abs(k) <= kmax and abs(d) <= dmax else "SETTLING",
      f"slope {k:+.2f} ns/min (<= {kmax:g}), newest-30min median {d:+.1f} ns (<= {dmax:g}); 5-min medians",
      " ".join(f"{m:.0f}" for m in y))
' "$SETTLE_SLOPE" "$SETTLE_GAP" "$(epoch)" "$accept_plla_holdover"
}
lock_age() {
  local rec=$PLLB_REC pllb="" since="" origin="" w=$WSTAMP m ge=""
  if [ -n "$rec" ]; then
    pllb=$(sed -n 's/.*pllb=\(0x[0-9a-f]*\).*/\1/p' <<< "$rec")
    since=$(sed -n 's/.*since=\([0-9]*\).*/\1/p' <<< "$rec")
    origin=$(sed -n 's/.*origin=\([a-z-]*\).*/\1/p' <<< "$rec")
    [ "$pllb" = 0x44 ] || { echo "SETTLING PLLB status ${pllb:-?}, not locked"; return; }
  fi
  if [ -n "$w" ] && { [ -z "$since" ] || [ "$w" -gt "$since" ]; }; then since=$w origin=write; fi
  [ -n "$since" ] || { echo "UNKNOWN no PLLB lock record or DPLL write since boot"; return; }
  m=$(( ($(date +%s) - since) / 60 ))
  case $origin in
    esmc-start) ge=">="; origin="PLLB lock (ESMC start)" ;;
    clockclass-start) ge=">="; origin="PLLB lock (clockClass start)" ;;
    write) origin="last DPLL write" ;;
    *) origin="PLLB lock" ;;
  esac
  if [ $m -ge "$SETTLE_MIN" ]; then echo "SETTLED $ge$m min since $origin (>= $SETTLE_MIN)"
  else echo "SETTLING $ge$m of $SETTLE_MIN min since $origin"; fi
}
phase_settlement() {
  local w="" l why
  if act dpll-comparator-logger && fresh_csv; then
    if [ "$role" = client ] || [ -e /run/lls-c1-gp72-comparator.state ]; then w=$(wander); fi
  fi
  case "$w" in
    SETTLED*|SETTLING*) echo "$w" ;;
    *) l=$(lock_age)
       if ! act dpll-comparator-logger; then why="comparator logger not running"
       elif [ -n "$w" ]; then why="${w#NODATA }"
       else why="no fresh logger samples or GP72 comparator not set up"; fi
       echo "${l%% *} slope N/A; ${l#* }; $why" ;;
  esac
}
PHASE_SETTLEMENT=""
[ "$mode" = pps ] && PHASE_SETTLEMENT=$(phase_settlement)

# ---- time error and jitter: one line per servo, OK when |value| <= limit -----
# Limits (ns) are health thresholds for a settled node, not spec limits.
LIM_PHC=100      # ts2phc / ptp4l / phc2sys PHC-to-reference offset
LIM_NIC=100      # secondary NIC PHC vs primary NIC PHC
LIM_SYS=100      # CLOCK_REALTIME vs its reference (chrony or phc2sys)
LIM_PCIE=300     # CLOCK_REALTIME - PHC over PCIe: under load 10-12% of reads exceed 100 ns
LIM_GP72=300     # GP72 - GNSS: includes the PLLB output phase, which walks after a relock
nwarn=0
chk() {  # label value limit [unit [suffix]]
  local v=${2:-} a suffix=${5:-}
  if [ -z "$v" ] && [ "$ROOT" = 0 ]; then
    printf '  %-44s %8s %-3s SKIP (needs root)\n' "$1" "?" "${4:-ns}"; return
  fi
  if ! [[ $v =~ ^-?[0-9]+$ ]]; then
    printf '  %-44s %8s %-3s WARN (no data)\n' "$1" "?" "${4:-ns}"; nwarn=$((nwarn + 1)); return
  fi
  a=${v#-}
  if [ "$a" -le "$3" ]; then
    printf '  %-44s %8s %-3s OK   (<= %s)%s\n' "$1" "$v" "${4:-ns}" "$3" "${suffix:+  $suffix}"
  else
    printf '  %-44s %8s %-3s WARN (> %s)%s\n' "$1" "$v" "${4:-ns}" "$3" "${suffix:+  $suffix}"; nwarn=$((nwarn + 1))
  fi
}
# "MEAN_RMS MAX" over the last 30 s of 'rms R max M' summary lines of a
# phc2sys/ptp4l unit (optionally one sink). Rated on the mean rms: a single
# PCIe read-latency spike shows in max but is not a clock error.
declare -A JRN
jstat() {  # unit [sink]
  awk -v s="${2:-}" '(s=="" || index($0," "s" ")) && / rms / {
        for(i=1;i<NF;i++){ if($i=="rms") r=$(i+1); if($i=="max") m=$(i+1) }
        n++; rs+=r; if(m>mx) mx=m }
      END{ if(n) printf "%d %d\n", rs/n + 0.5, mx }' <<< "${JRN[$1]}"
}
chk_j() {  # label unit limit [sink]
  local st mx
  [ -n "${JRN[$2]+x}" ] || JRN[$2]=$(journalctl -u "$2" --since -30s -o cat 2>/dev/null)
  st=$(jstat "$2" "${4:-}")
  mx=${st#* }; [ -n "$st" ] || mx='?'
  chk "$1 mean rms (max $mx)" "${st%% *}" "$3"
}
# Round half away from zero; %d truncates and %.0f can print -0.
ns_of_s() { awk '{v = $1 * 1e9 * ($2=="slow" ? -1 : 1); printf "%d", v < 0 ? -int(-v + 0.5) : int(v + 0.5)}'; }

say "## time error and jitter (last ~30 s; WARN = investigate)"
prim=$(printf '%s\n' "$IFACES" | head -1)
if [ "$role" = server ]; then
  for ifc in $(printf '%s\n' "$IFACES" | tail -n +2); do
    chk "NIC PHC $ifc - $prim" "$(pps_phc_diff_ns "$prim" "$ifc" 2>/dev/null)" $LIM_NIC
  done
fi
if [ "$mode" = pps ]; then
  if [ "$role" = server ]; then
    for ifc in $IFACES; do
      phc=${PHCOF[$ifc]}; [ -n "$phc" ] || continue
      m=$(awk -v d="/dev/ptp$phc" '$2==d && $3=="offset"{v=$4<0?-$4:$4; if(v>m)m=v; n++} END{if(n) print m}' <<< "$TJ")
      chk "ts2phc max|offset| $ifc (GNSS 1PPS)" "$m" $LIM_PHC
    done
    tbin=$(systemctl show ts2phc-lls-c1 -p ExecStart --value 2>/dev/null | sed -n 's/.*path=\([^ ;]*\).*/\1/p')
    say "  ts2phc ${tbin:-?} $("${tbin:-/usr/sbin/ts2phc}" -v 2>&1 | head -1), holdover ${thold:-off} s"
    # NMEA time of day lost: 'holdover' lines while ts2phc keeps steering from
    # the 1PPS, 'lost holdover lock' once a PHC is no longer steered.
    read -r nh nl ns <<< "$(awk '/ holdover$/{h++} /lost holdover lock/{l++} /rmc time stamp stale/{s++} END{printf "%d %d %d", h, l, s}' <<< "$TJ")"
    if [ "${nh:-0}" -gt 0 ] || [ "${nl:-0}" -gt 0 ] || [ "${ns:-0}" -gt 0 ]; then
      say "  ts2phc NMEA time of day lost (30 s): holdover lines $nh, lost-holdover $nl, stale-RMC $ns  WARN"
      nwarn=$((nwarn + 1))
    fi
  else
    chk "ptp4l master_offset (now)" "$(awk '/master_offset/{print $2}' <<< "$TSN")" $LIM_PHC
    chk_j "ptp4l" ptp4l $LIM_PHC
  fi
  chk "chrony CLOCK_REALTIME - GP52" "$(awk '/^System time/{print $4, $6}' <<< "$CTRK" | ns_of_s)" $LIM_SYS
  chk "chrony GP52 sample std-dev" "$(chronyc -n sourcestats 2>/dev/null | awk '$1=="GP52"{v=$NF; u=v; sub(/[0-9.]+/,"",u); sub(/[a-z]+$/,"",v); printf "%.0f", v*(u=="us"?1000:u=="ms"?1e6:1)}')" $LIM_SYS
  # End to end: the PHC is GNSS time (server: ts2phc; client: via PTP), so this
  # shows any GP52-path delay that the chrony lines above cannot see (about
  # -360 ns on MGX with the driver latency parameters at 0; ~0 after
  # calibrate_gp52_gp72.sh). The whole-second part must be -(TAI-UTC):
  # a PHC left on UTC also gives a small residual, with 0 s.
  phase_suffix="${PHASE_SETTLEMENT%% *} (${PHASE_SETTLEMENT#* })"
  d=$(pps_sys_phc_diff_ns "$prim" 2>/dev/null)
  tai_utc=$(awk '!/^#/ && NF >= 2 {v=$2} END{print v}' /usr/share/zoneinfo/leap-seconds.list 2>/dev/null)
  if [ -n "$d" ] && [ -n "$tai_utc" ] && [ "${d#* }" != "-$tai_utc" ]; then
    say "  CLOCK_REALTIME - $prim PHC whole seconds: ${d#* } s  WARN (want -$tai_utc, TAI-UTC)  $phase_suffix"
    nwarn=$((nwarn + 1))
  else
    chk "CLOCK_REALTIME - $prim PHC (${d#* } s)" "${d%% *}" $LIM_PCIE ns "$phase_suffix"
  fi
  # GP72 is CLOCK_REALTIME at a pin; PLLA/TDC measures it against the GNSS 1PPS
  # input. It includes the PLLB output phase vs its GNSS input, which wanders by
  # up to ~±300 ns for minutes after a PLLB (re)lock.
  if [ "$role" = server ]; then
    if act dpll-comparator-logger && fresh_csv; then
      # The logger reads the TDC once a second; reuse its sample.
      g=$(tail -1 "$CSV" | awk -F, '$5=="true" && $9=="locked"{printf "%.0f", $4}')
      chk "GP72 - GNSS 1PPS (latest logger sample)" "$g" $LIM_GP72 ns "$phase_suffix"
    elif [ "$ROOT" = 0 ]; then
      say "  GP72 - GNSS 1PPS: needs root"
    else
      g=$(bash "$SCRIPT_DIR/gp72_comparator.sh" --read 2>/dev/null | tail -1)
      case "$g" in
        -[0-9]*|[0-9]*) chk "GP72 - GNSS 1PPS (1 TDC sample)" "$(printf '%.0f' "$g")" $LIM_GP72 ns "$phase_suffix" ;;
        inactive) say "  GP72 - GNSS 1PPS: comparator not set up (sudo $SCRIPT_DIR/gp72_comparator.sh --setup)" ;;
        busy)     say "  GP72 - GNSS 1PPS: DPLL I2C busy (another DPLL tool is running)" ;;
        *)        chk "GP72 - GNSS 1PPS (${g:-no reply})" "" $LIM_GP72 ;;
      esac
    fi
  fi
  if [ "$role" = client ] && fresh_csv; then
    say "  comparator (SMA 1PPS server-client, uncalibrated): $(awk -F, -v t=$(( $(date +%s) - 60 )) 'NR>1 && $5=="true" && $2>t {n++; s+=$4} END{if(n) printf "mean %.1f ns over %d samples", s/n, n; else print "no samples"}' "$CSV")"
  fi
elif [ "$mode" = legacy ]; then
  [ "$role" = client ] && {
    chk "ptp4l master_offset (now)" "$(awk '/master_offset/{print $2}' <<< "$TSN")" $LIM_PHC
    chk_j "ptp4l" ptp4l $LIM_PHC; }
  chk_j "phc2sys REALTIME-PHC" phc2sys $LIM_SYS
  if [ "$role" = server ] && act phc2sys-lls-c1-nics; then
    for ifc in $(printf '%s\n' "$IFACES" | tail -n +2); do
      chk_j "phc2sys $ifc-$prim" phc2sys-lls-c1-nics $LIM_NIC "$ifc"
    done
  fi
fi
if act lls-c1-esmc; then
  # The daemon's sent QL can lag the DPLL verdict by its hold / wait-to-restore time.
  q=$esmc_q sent=$esmc_sent
  case "$sent" in
    ql=PRC*) say "  SyncE server QL: PRC  OK   ($q)";;
    ql=*) case "$q" in
            *ql=PRC*) say "  SyncE server QL: WARN (sending ${sent%% *}: DPLL locked, wait-to-restore running; $sent)";;
            *) say "  SyncE server QL: WARN (sending ${sent%% *}; $q; DPLL not on the locked GNSS profile)";;
          esac; nwarn=$((nwarn + 1));;
    *) case "$q" in *ql=PRC*) say "  SyncE server QL: PRC  OK   ($q)";;
         *) say "  SyncE server QL: WARN ($q; DPLL not on the locked GNSS profile)"; nwarn=$((nwarn + 1));; esac;;
  esac
fi
# PTP grandmaster clockClass (server: its own, set by lls-c1-clockclass; client:
# from Announce): 6 GNSS-locked, 7 holdover, 160 out of holdover spec, 248 not locked.
if [ "$mode" = pps ] && act ptp4l; then
  cc=$(pmc -u -b 0 -d 24 'GET PARENT_DATA_SET' 2>/dev/null | awk '$1=="gm.ClockClass"{print $2; exit}')
  case "$cc" in
    6) say "  PTP GM clockClass: 6  OK   (GNSS-locked)";;
    7) say "  PTP GM clockClass: WARN (7: server in GNSS holdover within spec, or relocked and in its 300 s wait-to-restore)"; nwarn=$((nwarn + 1));;
    "") if [ "$ROOT" = 0 ]; then say "  PTP GM clockClass: SKIP (needs root)"
        else say "  PTP GM clockClass: WARN (no PARENT_DATA_SET from ptp4l)"; nwarn=$((nwarn + 1)); fi;;
    *) say "  PTP GM clockClass: WARN ($cc; want 6. 160 = holdover out of spec, 248 = server not GNSS-locked or lls-c1-clockclass not running)"; nwarn=$((nwarn + 1));;
  esac
fi
if command -v docker >/dev/null 2>&1 && docker inspect synce >/dev/null 2>&1; then
  s=$(docker exec synce cat /run/synced.log 2>/dev/null | grep -E 'Group #0: is in' | tail -1 | sed 's/.*Group #0: //')
  case "$s" in *TRACKING*) say "  SyncE client: OK   ($s)";;
    *) say "  SyncE client: WARN (${s:-no state}; want TRACKING)"; nwarn=$((nwarn + 1));; esac
fi

if [ "$mode" = pps ]; then
  hr; say "## settled (informational; not counted in time_error_warnings)"
  if [ "$role" = server ]; then wlabel="PLLB: GP72 - GNSS wander (30 min)"; else wlabel="PLLB: SMA server-client wander (30 min)"; fi
  st "$wlabel" "${PHASE_SETTLEMENT%% *}" "${PHASE_SETTLEMENT#* }"
  if [ "$role" = server ]; then
    # ts2phc reports s3 (LOCKED_STABLE) only with servo_offset_threshold set.
    if [ "${tthr:-0}" = 0 ]; then ts=s2 tre='^s[23]$' tnote=" (no servo_offset_threshold)"; else ts=s3 tre='^s3$' tnote=""; fi
    # Every configured interface must resolve to a PHC with records; one without
    # a PHC (listed as no-phc:IFACE) or without records is not settled.
    devs=""; for ifc in $IFACES; do
      if [ -n "${PHCOF[$ifc]}" ]; then devs="$devs /dev/ptp${PHCOF[$ifc]}"; else devs="$devs no-phc:$ifc"; fi; done
    t=$(awk -v re="$tre" -v devs="$devs" '$3=="offset"{n[$2]++; if($5 ~ re) ok[$2]++}
      END{k=split(devs, c, " "); for(i=1; i<=k; i++) if(!(c[i] in n)) n[c[i]]=0
          for(d in n){t++; if(n[d] > 0 && ok[d]==n[d]) g++; else b=b" "d} printf "%d %d%s", t, g, b}' <<< "$TJ")
    read -r tn tg tbad <<< "$t"
    if [ "${tn:-0}" -gt 0 ] && [ "$tn" = "$tg" ]; then st "ts2phc servo" SETTLED "$ts on all $tn PHCs, 30 s$tnote"
    else st "ts2phc servo" SETTLING "$ts on ${tg:-0}/${tn:-0} PHCs, 30 s${tbad:+; not $ts:$tbad}$tnote"; fi
  else
    ps=$pstate
    up=$(( $(date +%s) - $(date -d "$(systemctl show ptp4l -p ActiveEnterTimestamp --value 2>/dev/null)" +%s 2>/dev/null || date +%s) ))
    tr=$(journalctl -u ptp4l --since -5min -o cat 2>/dev/null | grep -cE 'UNCALIBRATED|LISTENING|FAULTY|INITIALIZING')
    if [ "$ps" = SLAVE ] && [ "$up" -ge 300 ] && [ "${tr:-0}" = 0 ]; then st "ptp4l port" SETTLED "SLAVE, no state change in 5 min"
    else st "ptp4l port" SETTLING "${ps:-no reply}, up $((up / 60)) min, state changes in 5 min: ${tr:-?}"; fi
  fi
  c=$(awk '$2=="GP52"{print $1}' <<< "$CSRC")
  read -r rf sk <<< "$(awk '/^Residual freq/{r=$4} /^Skew/{k=$3} END{print r, k}' <<< "$CTRK")"
  if [ "$c" = '#*' ] && awk -v r="${rf:-9}" -v k="${sk:-9}" 'BEGIN{exit !((r<0?-r:r) < 0.05 && k < 0.05)}'; then
    st "chrony GP52" SETTLED "selected, residual freq $rf ppm, skew $sk ppm"
  else st "chrony GP52" SETTLING "${c:-GP52 not listed}, residual freq ${rf:-?} ppm, skew ${sk:-?} ppm (want < 0.05)"; fi
  if [ -n "$unsettled" ]; then say "  overall: SETTLING (${unsettled#, })"
  elif [ -n "$unknown" ]; then say "  overall: UNKNOWN (${unknown#, })"
  else say "  overall: SETTLED"; fi
fi
hr
say "SUMMARY: role=$role mode=$mode iface=$IFACE host=$HOST time_error_warnings=$nwarn"
