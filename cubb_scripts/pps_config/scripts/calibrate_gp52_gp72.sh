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

# Calibrate the static latency parameters of the GP52/GP72 kernel driver
# (th500_gp52_gp72_pps) on this node, in PPS mode, and store them in
# /etc/modprobe.d/th500_gp52_gp72_pps.conf. The parameters are read at module
# load, so each step reloads the module (chrony stopped around it).
#
#   input   tsc_cpu_offset_ns: drive CLOCK_REALTIME - PHC(primary NIC) to 0. Both
#           roles: the PHC carries the PLLB 1PPS second (ts2phc on the server, PTP
#           on the client) and chrony steers CLOCK_REALTIME to the GP52 capture of
#           the same edge, so the residual is the capture-path latency.
#           capture_latency_ns is kept: only the sum of the two is observable.
#   output  output_latency_ns (server only): drive GP72 - GNSS 1PPS, read by the
#           board DPLL TDC (gp72_comparator.sh --setup), to 0. The mean includes
#           the PLLB output phase vs its GNSS input, which differs per PLLB lock;
#           the step runs only on a settled PLLB lock and still carries that
#           lock's offset (README "Known offsets"). A client has no GNSS
#           reference: pass the server's value with --output-latency.
#
# Both residuals include the PLLB output phase, which walks for 1-2 h after a
# DPLL relock (setup_pps.sh, power cycle). A measured step (input, or the server
# output) therefore runs only when status.sh reports "overall: SETTLED"; the
# output step also needs the 30-minute GP72 - GNSS wander verdict.
#
# Each step is a measured secant: apply the correction, measure again, check the
# slope (input +1, output -1 ns/ns), up to --iter rounds. A failed step, or
# Ctrl-C, restores the values from before the run, printed as ROLLBACK.

set -u
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
. "$SCRIPT_DIR/common.sh"

MOD=th500_gp52_gp72_pps
P=/sys/module/$MOD/parameters
CONF=/etc/modprobe.d/$MOD.conf
UNIT=th500-gp52-gp72-pps.service
CSV_DIR=/var/log/dpll-comparator
IFACE="" CHECK=0 FORCE=0 DO_IN=1 DO_OUT=1 OUT_SET="" WINDOW=300 TOL=10 ITER=3 APPLIED=0
LIMIT=10000   # |parameter| bound (ns) accepted by this script

usage() {
  cat <<EOF
usage: sudo $0 [options]

Calibrate the GP52/GP72 driver latency parameters of this node (PPS mode) and
store them in $CONF. Run only when status.sh reports "overall: SETTLED".

Options:
  --iface IFACE         primary NIC (default: the role's primary)
  --check               measure and report only; change nothing
  --input-only          calibrate tsc_cpu_offset_ns only (CLOCK_REALTIME - PHC)
  --output-only         calibrate output_latency_ns only (server: GP72 - GNSS)
  --output-latency NS   set output_latency_ns to NS (client: the server's value)
  --window SEC          output measurement window (default 300, minimum 60)
  --tol NS              accept |residual| <= NS (default 10)
  --iter N              maximum corrections per step (default 3)
  --force               calibrate even when status.sh does not report SETTLED
  -h, --help            show this help

A failed step, or Ctrl-C, restores the previous values (printed as ROLLBACK).

Examples:
  sudo $0 --check
  sudo $0                          # server
  sudo $0 --output-latency -6      # client, value from the server
EOF
  exit "${1:-0}"
}
while [ $# -gt 0 ]; do
  case $1 in
    --iface|--output-latency|--window|--tol|--iter) [ $# -ge 2 ] || { echo "missing value for $1"; usage 2; } ;;
  esac
  case $1 in
    --iface) IFACE=$2; shift 2 ;;
    --check) CHECK=1; shift ;;
    --input-only) DO_OUT=0; shift ;;
    --output-only) DO_IN=0; shift ;;
    --output-latency) OUT_SET=$2; shift 2 ;;
    --window) WINDOW=$2; shift 2 ;;
    --tol) TOL=$2; shift 2 ;;
    --iter) ITER=$2; shift 2 ;;
    --force) FORCE=1; shift ;;
    -h|--help) usage 0 ;;
    *) echo "unknown arg: $1"; usage 2 ;;
  esac
done
fail() { echo "RESULT=FAIL step=gp52-gp72-calibration reason=$*"; exit 1; }
# No leading zeros: bash arithmetic and the module's int parameters read them as octal.
INT='^(0|[1-9][0-9]*)$'
[[ "$TOL" =~ $INT ]] || fail "bad --tol $TOL"
[[ "$ITER" =~ $INT ]] || fail "bad --iter $ITER"
[[ "$WINDOW" =~ $INT ]] && [ "$WINDOW" -ge 60 ] || fail "bad --window $WINDOW (integer >= 60)"
if [ -n "$OUT_SET" ]; then
  [[ "${OUT_SET#-}" =~ $INT ]] && [ "${OUT_SET#-}" -le $LIMIT ] || fail "bad --output-latency $OUT_SET (integer, |NS| <= $LIMIT)"
fi
[ "$(id -u)" = 0 ] || fail not-root
[ -d $P ] || fail "driver-not-loaded ($MOD)"
[ $CHECK = 1 ] || systemctl cat $UNIT >/dev/null 2>&1 || fail "no-$UNIT (the driver's unit reloads the module)"

if systemctl is-enabled --quiet ts2phc-lls-c1 2>/dev/null || systemctl is-active --quiet ts2phc-lls-c1; then
  ROLE=server
  systemctl is-active --quiet ts2phc-lls-c1 || fail "ts2phc-lls-c1-not-active (enabled: server role)"
else
  ROLE=client
fi
[ -n "$IFACE" ] || IFACE=$(pps_default_iflist "$ROLE" | awk '{print $1}')
pps_iface_phc "$IFACE" >/dev/null || fail "no-phc-on-$IFACE"
why=$(pps_sys_writer_ok) || fail "$why"
[ "$ROLE" = server ] && [ -n "$OUT_SET" ] && echo "note: --output-latency given; the GP72 measurement step is skipped"

CAP0=$(cat $P/capture_latency_ns) TSC0=$(cat $P/tsc_cpu_offset_ns) OUT0=$(cat $P/output_latency_ns)
CAP=$CAP0 TSC=$TSC0 OUT=$OUT0
echo "role=$ROLE iface=$IFACE current capture_latency_ns=$CAP0 tsc_cpu_offset_ns=$TSC0 output_latency_ns=$OUT0"
echo "ROLLBACK: options $MOD capture_latency_ns=$CAP0 tsc_cpu_offset_ns=$TSC0 output_latency_ns=$OUT0 (write to $CONF, then: systemctl stop chrony; systemctl restart $UNIT; systemctl start chrony)"

# Integer magnitude, for parameters and step sizes.
abs() { local v=${1%.*}; echo "${v#-}"; }
# True when |$1| > $2, in floating point (measured residuals are fractional).
over_tol() { awk -v e="$1" -v t="$2" 'BEGIN{exit !((e < 0 ? -e : e) > t)}'; }

# chrony selected GP52 and its System time within 50 ns, three reads in a row.
wait_chrony() {
  local t0=$SECONDS ok=0 st
  while [ $((SECONDS - t0)) -lt 900 ]; do
    sleep 5
    chronyc -n sources 2>/dev/null | grep -q '^#\* *GP52' || { ok=0; continue; }
    st=$(chronyc tracking 2>/dev/null | awk '/^System time/{printf "%d", $4 * 1e9}')
    [ -n "$st" ] && [ "$(abs "$st")" -le 50 ] && ok=$((ok + 1)) || ok=0
    [ $ok -ge 3 ] && [ $((SECONDS - t0)) -ge 60 ] && return 0
  done
  return 1
}

# Reload the module with CAP/TSC/OUT. Other option lines in $CONF are kept;
# its comments are replaced.
apply() {
  local tmp
  [ "$CAP/$TSC/$OUT" = "$CAP0/$TSC0/$OUT0" ] && APPLIED=0 || APPLIED=1
  tmp=$(mktemp) || return 1
  { grep -v -e "^options $MOD " -e '^#' -e '^$' "$CONF" 2>/dev/null
    echo "# TH500 GP52/GP72 static timestamp-path latencies (ns), written by calibrate_gp52_gp72.sh $(date -u +%F)."
    echo "#   capture_latency_ns + tsc_cpu_offset_ns: CLOCK_REALTIME - NIC PHC (input path)."
    echo "#   output_latency_ns: GP72 - GNSS 1PPS on the GNSS server; the client uses the server's value."
    echo "options $MOD capture_latency_ns=$CAP tsc_cpu_offset_ns=$TSC output_latency_ns=$OUT"
  } > "$tmp" && install -m 0644 "$tmp" "$CONF"; rm -f "$tmp"
  echo "$(date -u +%T) reload: capture_latency_ns=$CAP tsc_cpu_offset_ns=$TSC output_latency_ns=$OUT"
  systemctl stop chrony || return 1
  systemctl restart $UNIT || { systemctl start chrony; return 1; }
  [ "$(cat $P/capture_latency_ns)/$(cat $P/tsc_cpu_offset_ns)/$(cat $P/output_latency_ns)" = "$CAP/$TSC/$OUT" ] ||
    { echo "parameters not applied"; systemctl start chrony; return 1; }
  systemctl start chrony || return 1
  wait_chrony || { echo "chrony did not settle on GP52 within 900 s"; return 1; }
  sleep 30
}

restore() {
  echo "restoring the previous parameters"
  CAP=$CAP0 TSC=$TSC0 OUT=$OUT0
  apply || echo "WARN: restore failed; apply the ROLLBACK line by hand"
}

# Median of 15 CLOCK_REALTIME - PHC residuals (each already a median of 9 reads).
measure_in() {
  local i r s v=()
  for i in $(seq 15); do
    read -r r s < <(pps_sys_phc_diff_ns "$IFACE") || return 1
    [ "$s" = -37 ] || { echo "whole-second offset $s s, want -37" >&2; return 1; }
    v+=("$r"); sleep 1
  done
  printf '%s\n' "${v[@]}" | sort -n | awk '{a[NR]=$1} END{print a[int((NR+1)/2)]}'
}

# Mean GP72 - GNSS from the comparator log over the next WINDOW seconds
# (samples with both PLLs locked only). Prints "MEAN N STD".
measure_out() {
  local t0
  t0=$(date +%s); sleep "$WINDOW"
  for f in $(ls -1t $CSV_DIR/samples_*.csv 2>/dev/null | head -2); do tail -n $((WINDOW + 200)) "$f"; done |
    python3 -c '
import sys, statistics as s
t0, win = float(sys.argv[1]), float(sys.argv[2])
v = []
for l in sys.stdin:
    p = l.rstrip().split(",")
    try: t, x = float(p[1]), float(p[3])
    except (IndexError, ValueError): continue
    if t0 <= t < t0 + win and p[4] == "true" and p[8] == "locked" and abs(x) < 1e6:
        v.append(x)
if len(v) < 0.8 * win: print("NODATA", len(v)); sys.exit(1)
print(f"{s.mean(v):.1f} {len(v)} {s.pstdev(v):.1f}")
' "$t0" "$WINDOW"
}

# status.sh settled section, read once before any change.
ST=$(SETTLE_SLOPE=1 SETTLE_GAP=10 "$SCRIPT_DIR/status.sh" 2>/dev/null)
OVERALL=$(grep -m1 'overall: ' <<<"$ST" | sed 's/^ *//')
PLLB=$(grep -m1 'PLLB: ' <<<"$ST" | sed 's/^ *//; s/  */ /g')
case "$OVERALL" in 'overall: SETTLED'*) SETTLED=1 ;; *) SETTLED=0 ;; esac
echo "status.sh: ${OVERALL:-no settled verdict}; ${PLLB:-no PLLB line}"

# PLLB settled: locked (0x44) and the 30-minute GP72 - GNSS wander flat.
pllb_settled() {
  case "$PLLB" in *'GP72 - GNSS wander'*SETTLED*) return 0 ;; *) return 1 ;; esac
}

# One secant step. $1 name, $2 measure function, $3 expected slope sign (+1/-1),
# $4 parameter variable name. The correction is new = old - err / slope.
calibrate() {
  local name=$1 fn=$2 sgn=$3 var=$4 e0 e1 p0 p1 k n=0 m
  m=$($fn) || { echo "$name: measurement failed"; return 1; }
  e0=${m%% *}; p0=${!var}
  echo "$name: residual $m ns at $var=$p0"
  while over_tol "$e0" "$TOL"; do
    [ $n -lt "$ITER" ] || { echo "$name: still $e0 ns after $ITER corrections"; return 1; }
    [ -n "${k:-}" ] || k=$sgn
    p1=$(awk -v p="$p0" -v e="$e0" -v k="$k" 'BEGIN{printf "%d", p - e / k + (p - e / k >= 0 ? 0.5 : -0.5)}')
    [ "$(abs "$p1")" -le $LIMIT ] || { echo "$name: $var=$p1 outside +-$LIMIT ns"; return 1; }
    [ "$p1" != "$p0" ] || break
    printf -v "$var" '%s' "$p1"
    apply || return 1
    m=$($fn) || { echo "$name: measurement failed"; return 1; }
    e1=${m%% *}; n=$((n + 1))
    echo "$name: residual $m ns at $var=$p1"
    # Slope only from steps well above the measurement noise.
    if [ "$(abs $((p1 - p0)))" -ge 30 ]; then
      k=$(awk -v a="$e0" -v b="$e1" -v p="$p0" -v q="$p1" 'BEGIN{printf "%.3f", (b - a) / (q - p)}')
      awk -v k="$k" -v s="$sgn" 'BEGIN{exit !(k * s >= 0.6 && k * s <= 1.4)}' ||
        { echo "$name: measured slope $k ns/ns, expected ${sgn}1: the model does not hold"; return 1; }
    fi
    e0=$e1; p0=$p1
  done
  echo "$name: OK residual $e0 ns (|r| <= $TOL) with $var=${!var}"
}

if [ $CHECK = 1 ]; then
  [ $SETTLED = 1 ] || echo "WARN: node not SETTLED: the residuals include a PLLB phase that is still moving"
  m=$(measure_in) || fail "check-measurement-failed (input)"
  echo "input: CLOCK_REALTIME - PHC($IFACE) residual $m ns (tol $TOL)"
  if [ "$ROLE" = server ] && [ -e /run/lls-c1-gp72-comparator.state ]; then
    echo "output: measuring GP72 - GNSS for $WINDOW s"
    o=$(measure_out) || fail "check-measurement-failed (output: $o)"
    echo "output: GP72 - GNSS mean/n/std $o ns"
  fi
  echo "RESULT=PASS step=gp52-gp72-calibration mode=check role=$ROLE settled=$SETTLED input_ns=$m output=${o:-n/a}"
  exit 0
fi

out_note=kept
[ -n "$OUT_SET" ] && out_note=set
DO_OUT_MEAS=0
if [ $DO_OUT = 1 ] && [ "$ROLE" = server ] && [ -z "$OUT_SET" ]; then
  if [ -e /run/lls-c1-gp72-comparator.state ] && systemctl is-active --quiet dpll-comparator-logger; then
    DO_OUT_MEAS=1
  else
    out_note="skipped(no-gp72-comparator: run gp72_comparator.sh --setup)"
  fi
fi
if { [ $DO_IN = 1 ] || [ $DO_OUT_MEAS = 1 ]; } && [ $SETTLED = 0 ]; then
  [ $FORCE = 1 ] || fail "not-settled (${OVERALL:-no status.sh verdict}; wait for overall: SETTLED, or --force)"
  echo "WARN: --force: calibrating on a node that is not SETTLED"
fi
trap 'systemctl is-active --quiet chrony || systemctl start chrony' EXIT
trap 'trap - INT TERM; [ "$APPLIED" = 1 ] && restore; exit 130' INT TERM
changed=0
if [ -n "$OUT_SET" ] && [ "$OUT_SET" != "$OUT" ]; then
  OUT=$OUT_SET; apply || { restore; fail reload; }; changed=1
fi
if [ $DO_IN = 1 ]; then
  calibrate input measure_in 1 TSC || { restore; fail input; }
fi
if [ $DO_OUT_MEAS = 1 ]; then
  if ! pllb_settled && [ $FORCE = 0 ]; then
    out_note="skipped(pllb-not-settled)"; echo "output: skipped: ${PLLB:-no PLLB line in status.sh}"
  else
    pllb_settled || echo "WARN: --force: output step without a SETTLED GP72 - GNSS wander verdict"
    calibrate output measure_out -1 OUT || { restore; fail output; }
    out_note=calibrated
  fi
fi
trap - INT TERM
[ "$CAP/$TSC/$OUT" != "$CAP0/$TSC0/$OUT0" ] || [ $changed = 1 ] || echo "no change needed"
echo "RESULT=PASS step=gp52-gp72-calibration role=$ROLE capture_latency_ns=$CAP tsc_cpu_offset_ns=$TSC output_latency_ns=$OUT output=$out_note"
