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

# Server measurement (setup_pps.sh --role server runs --setup by default):
# PLLA/TDC compares the Grace GP72 1PPS output, looped back into IN1_P, against
# the GNSS 1PPS on IN3_N. status.sh shows one --read sample.
#   GNSS -> PLLB -> OUT3 -> GP52 -> chrony -> CLOCK_REALTIME -> GP72 -> IN1_P
# phase_ns = GP72 - GNSS: the time error of the CPU clock at a hardware pin,
# measured against the GNSS source that PLLB tracks.
#   EA 0x0f -> 0x0d    open IN1_P; F2 stays 0x07 (IN3_N open)
#   PLLA priority 0x11 x6  -> IN1_P primary
#   0x0a: 1e=0x0a (external ZDB feedback = IN3_N), 1f=0xb8 (TDC_EN), 2b=0x76 (ZDB_ENABLE)
#   OUT11 dummy output declared (required by the TDC method)
# PLLB (sync path) is not touched: its priority table only lists IN3_N, so an
# open IN1_P is never selected. On the server PLLA otherwise has no qualified
# input. The prior values are saved and --off restores them.
set -u
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=common.sh
. "$SCRIPT_DIR/common.sh"
STATE=/run/lls-c1-gp72-comparator.state
# Original TDC taps while tdc_ns has the test taps programmed. tdc_ns runs in a
# subshell, so this run's EXIT cleanup restores from this file (before the
# logger restarts). A file left by another run is never replayed: the taps may
# have changed since; tdc_ns refuses to read until it is resolved by hand.
TAPS=/run/lls-c1-gp72-tdc-taps.state
TAPS_OWNED=0   # set under the DPLL lock below
taps_saved() {
  local t
  t=$(cat "$TAPS" 2>/dev/null) || return 1
  [[ $t =~ ^0x[0-9a-f]{2}\ 0x[0-9a-f]{2}\ 0x[0-9a-f]{2}$ ]] && echo "$t"
}
usage() {
  cat <<EOF
usage: sudo $0 MODE

Measures the GP72 1PPS output against the GNSS 1PPS on the server DPLL
(PLLA/TDC; phase_ns = GP72 - GNSS). PLLB and the GNSS input are not touched.

Modes:
  --status        show masks, PLLA/PLLB state and one TDC reading (no
                  configuration change; does not stop a running logger)
  --read          print one GP72 - GNSS sample in ns, or inactive / busy /
                  unlocked / torn / half (exit 0 only for a sample)
  --setup         open IN1_P, point PLLA/TDC at GP72 vs GNSS (saves prior values)
  --measure SEC   log SEC seconds (>= 120) with dpll_comparator_logger.sh,
                  then summarize with analyze_comparator.sh (needs --setup)
  --off           restore the values saved by --setup
  -h, --help      show this help

Prerequisite: server profile (setup_pps.sh --role server): F2=0x07,
PLLB priority 0xaa x6, PLLB locked; GP72 output enabled in the driver.
Example:
  sudo $0 --setup && sudo $0 --measure 3600 && sudo $0 --off
EOF
  exit "${1:-0}"
}
MODE=""; SEC=""; LOGGER_STOPPED=0
case "${1:-}" in
  --status|--read|--setup|--off) MODE=${1#--} ;;
  --measure) MODE=measure; SEC=${2:-}
             [[ "$SEC" =~ ^[0-9]+$ ]] && [ "$SEC" -ge 120 ] || { echo "--measure needs SECONDS >= 120"; exit 2; } ;;
  -h|--help) usage 0 ;;
  *) echo "unknown arg: $1"; usage 2 ;;
esac
[ "$(id -u)" = 0 ] || { echo "RESULT=FAIL reason=run-as-root"; exit 2; }
C=/sys/bus/i2c/devices/i2c-PRP0001:01
[ -e $C ] && [ ! -L $C/driver ] || { echo "RESULT=FAIL reason=client-absent-or-sit9531x-bound"; exit 2; }

if [ "$MODE" = measure ]; then
  [ -e $STATE ] || { echo "RESULT=FAIL step=gp72-measure reason=comparator-not-set-up (run --setup)"; exit 1; }
  # The logger takes the DPLL I2C lock itself; do not hold it here.
  pps_stop_dpll_logger || exit 1
  echo "## logging GP72 - GNSS for $SEC s (dpll_comparator_logger.sh)"
  # The logger exits 0 on TERM after restoring its TDC taps. A full window is
  # exit 0 after SEC seconds; anything else is an early exit, an outside TERM
  # or a failed restore.
  t0=$SECONDS
  timeout --preserve-status -s TERM "$SEC" bash "$SCRIPT_DIR/dpll_comparator_logger.sh"; rc=$?
  [ "$rc" = 0 ] && [ $((SECONDS - t0)) -lt "$SEC" ] && rc=early-stop
  [ "$rc" = 0 ] || { pps_resume_dpll_logger; echo "RESULT=FAIL step=gp72-measure reason=logger-exit-$rc"; exit 1; }
  out=$(bash "$SCRIPT_DIR/analyze_comparator.sh"); rc=$?
  lrc=0; pps_resume_dpll_logger || lrc=1
  printf '%s\n' "$out"
  n=0 m="" d=""
  for kv in $(printf '%s\n' "$out" | grep '^\[skip-first-1min\]' | sed 's/= */=/g'); do
    case $kv in n=*) n=${kv#n=} ;; mean=*) m=${kv#mean=} ;; std=*) d=${kv#std=} ;; esac
  done
  [ "$lrc" = 0 ] || { echo "RESULT=FAIL step=gp72-measure reason=logger-not-restarted n=$n mean_ns=$m std_ns=$d"; exit 1; }
  if [ "$rc" = 0 ] && [ "$n" -gt 0 ] 2>/dev/null; then
    echo "RESULT=PASS step=gp72-measure n=$n mean_ns=$m std_ns=$d"
  else
    echo "RESULT=FAIL step=gp72-measure reason=no-valid-samples"; exit 1
  fi
  exit 0
fi

if [ "$MODE" = status ]; then
  # Read-only: never stop a running logger (a --measure run in progress).
  exec 9>/run/dpll-i2c.lock && flock -n 9 || { echo "DPLL I2C busy (comparator logger or another DPLL script running)"; exit 1; }
elif [ "$MODE" = read ]; then
  # The ESMC server and the logger hold the lock briefly once a second.
  exec 9>/run/dpll-i2c.lock && flock -w 3 9 || { echo busy; exit 1; }
else
  pps_dpll_lock || exit 1
  LOGGER_STOPPED=1
fi
# Under the lock: a snapshot present now belongs to another run.
[ -e "$TAPS" ] || TAPS_OWNED=1
B=1 A=0x69 TO=5
HA=0 HOLDOVER=0 WP_PAGE=
page(){ timeout $TO i2cset -y $B $A 0xff "$1" >/dev/null || exit 3; }
rd(){ page "$1"; timeout $TO i2cget -y $B $A "$2" || exit 3; }
wr(){ pps_dpll_mark_write; page "$1"; timeout $TO i2cset -y $B $A "$2" "$3" >/dev/null || exit 3; }
rdn(){ local p=$1; shift; page $p; local o=; for r in "$@"; do o="$o $(timeout $TO i2cget -y $B $A $r)"; done; echo "$o"; }
cleanup_cmp() {
  local rc=$? cerr=0 rel
  if [ "$HOLDOVER" = 1 ]; then
    rel=$(printf '0x%02x' $((HA & ~0x10)))
    timeout 5 i2cset -y "$B" "$A" 0xff 0x0a >/dev/null 2>&1 \
      && timeout 5 i2cset -y "$B" "$A" 0x6f "$rel" >/dev/null 2>&1 \
      || cerr=1
  fi
  if [ -n "$WP_PAGE" ]; then
    timeout 5 i2cset -y "$B" "$A" 0xff "$WP_PAGE" >/dev/null 2>&1 \
      && timeout 5 i2cset -y "$B" "$A" 0xbd 0x00 >/dev/null 2>&1 \
      || cerr=1
  fi
  if [ -e "$TAPS" ] && [ "$TAPS_OWNED" = 1 ]; then
    local t
    # shellcheck disable=SC2086
    if t=$(taps_saved) && pps_tdc_restore $t && rm "$TAPS"; then :
    else cerr=1; echo "WARN: TDC taps saved in $TAPS not restored: $(cat "$TAPS" 2>/dev/null)" >&2; fi
  fi
  # tdc_ns runs in a subshell, so its write-unlock of page 0x0a is not tracked here.
  timeout 5 i2cset -y "$B" "$A" 0xff 0x0a >/dev/null 2>&1 \
    && timeout 5 i2cset -y "$B" "$A" 0xbd 0x00 >/dev/null 2>&1 \
    || cerr=1
  timeout 5 i2cset -y "$B" "$A" 0xff 0x00 >/dev/null 2>&1 || cerr=1
  if [ "$cerr" = 1 ]; then
    echo "RESULT=FAIL reason=dpll-cleanup-failed" >&2
    [ "$rc" -eq 0 ] && rc=3
  fi
  if [ "$LOGGER_STOPPED" = 1 ]; then flock -u 9; pps_resume_dpll_logger || { [ "$rc" -eq 0 ] && rc=3; }; fi
  exit "$rc"
}
trap cleanup_cmp EXIT

# One TDC reading in ns (same sequence and scale as dpll_comparator_logger.sh).
tdc_ns() {
  local b3 b4 bd r1 r2 m
  # No output on an i2c failure (the callers' i2c-error case); a failed
  # restore also prints the values still to restore.
  if [ -e "$TAPS" ]; then
    echo "WARN: $TAPS left by an earlier run (saved taps: $(cat "$TAPS" 2>/dev/null)). Check page 0x0a" \
         "0xb3/0xb4/0xbd (i2cset -y $B $A 0xff 0x0a; i2cset -y $B $A 0xbd 0xc3; i2cset -y $B $A 0xb3 V;" \
         "i2cset -y $B $A 0xb4 V; i2cset -y $B $A 0xbd V; i2cset -y $B $A 0xff 0x00), then remove the file" >&2
    return 1
  fi
  page 0x0a
  b3=$(timeout $TO i2cget -y $B $A 0xb3) && b4=$(timeout $TO i2cget -y $B $A 0xb4) \
    && bd=$(timeout $TO i2cget -y $B $A 0xbd) || return 1
  { echo "$b3 $b4 $bd" > "$TAPS.tmp" && mv -f "$TAPS.tmp" "$TAPS"; } || return 1
  WP_PAGE=0x0a
  if ! { timeout $TO i2cset -y $B $A 0xbd 0xc3 && timeout $TO i2cset -y $B $A 0xb4 0x80 \
         && timeout $TO i2cset -y $B $A 0xb3 0x45; }; then
    pps_tdc_restore "$b3" "$b4" "$bd" && rm "$TAPS"; return 1
  fi
  for _ in 1 2 3; do timeout $TO i2cget -y $B $A 0xd0 >/dev/null; done
  r1=$(for r in 0xb5 0xb6 0xb7 0xb8 0xb9; do timeout $TO i2cget -y $B $A $r; done | tr '\n' ' ')
  r2=$(for r in 0xb5 0xb6 0xb7 0xb8 0xb9; do timeout $TO i2cget -y $B $A $r; done | tr '\n' ' ')
  pps_tdc_restore "$b3" "$b4" "$bd" || return 1
  rm "$TAPS" || return 1
  WP_PAGE=
  [ "$r1" = "$r2" ] || { echo "torn"; return; }
  # shellcheck disable=SC2086
  set -- $r1
  m=$(( $1 + ($2<<8) + ($3<<16) + ($4<<24) + (($5 & 7)<<32) )); [ $(( ($5>>3) & 1 )) = 1 ] || m=$(( -m ))
  # The TDC code is feedback (GNSS) - reference (GP72); report GP72 - GNSS.
  awk -v c=$m 'BEGIN{printf "%.3f", -c*1e9/4917800734}'
}
show() {
  echo "EA=$(rd 0x02 0xea) F2=$(rd 0x02 0xf2) PLLA_PRIO=$(rdn 0x01 0x16 0x17 0x18 0x19 0x1a 0x1b) PLLB_PRIO=$(rdn 0x01 0x1c 0x1d 0x1e 0x1f 0x20 0x21)"
  echo "0a:1e/1f/2b=$(rdn 0x0a 0x1e 0x1f 0x2b) 00:24=$(rd 0x00 0x24)  PLLA=$(rd 0x0a 0x06) PLLB=$(rd 0x0b 0x06) hold=$(rd 0x00 0x06)"
}
plla_locked() { case $(rd 0x0a 0x06) in 0x40|0x60|0x70) return 0;; esac; return 1; }
# PLLA priority table: force PLLA holdover -> PROGRAM -> write -> apply -> release.
plla_prio() {
  HA=$(rd 0x0a 0x6f) || exit 3
  HOLDOVER=1
  wr 0x0a 0x6f "$(printf '0x%02x' $((HA | 0x10)))"; sleep 1
  wr 0x00 0x0f 0x01; page 0x01
  local r v; for r in 0x16 0x17 0x18 0x19 0x1a 0x1b; do v=$1; shift; timeout $TO i2cset -y $B $A $r "$v" >/dev/null || exit 3; done
  wr 0x00 0x0f 0x10; sleep 1; wr 0x00 0x0f 0x40; sleep 1; wr 0x00 0x0f 0x00
  wr 0x0a 0x6f "$(printf '0x%02x' $((HA & ~0x10)))"
  HOLDOVER=0
}
set_ea() { WP_PAGE=0x02; wr 0x02 0xbd 0xc3; wr 0x02 0xea "$1"; wr 0x02 0x0f 0x02; wr 0x02 0xbd 0x00; WP_PAGE=; sleep 3; }
set_tdc() { WP_PAGE=0x0a; wr 0x0a 0xbd 0xc3; wr 0x0a 0x1e "$1"; wr 0x0a 0x1f "$2"; wr 0x0a 0x2b "$3"; wr 0x0a 0xbd 0x00; WP_PAGE=; }

case $MODE in
status)
  show
  if plla_locked && [ "$(rd 0x0a 0x1e)/$(rd 0x0a 0x1f)" = "0x0a/0xb8" ]; then
    echo "GP72 - GNSS: $(tdc_ns) ns (one reading)"
  else
    echo "GP72 comparator not active (run --setup)"
  fi
  [ -e $STATE ] && echo "saved prior values: $(cat $STATE)"
  exit 0 ;;
read)
  [ "$(rdn 0x01 0x16 0x17 0x18 0x19 0x1a 0x1b)" = " 0x11 0x11 0x11 0x11 0x11 0x11" ] &&
    [ "$(rd 0x0a 0x1e)/$(rd 0x0a 0x1f)" = "0x0a/0xb8" ] || { echo inactive; exit 1; }
  plla_locked || { echo unlocked; exit 1; }
  v=torn
  for _ in 1 2 3; do
    v=$(tdc_ns)
    [ -n "$v" ] || { echo i2c-error; exit 3; }
    [ "$v" = torn ] && continue
    awk -v x="$v" 'BEGIN{exit !(x < 1e6 && x > -1e6)}' && { echo "$v"; exit 0; }
    v=half
  done
  echo "$v"; exit 1 ;;
off)
  [ -e $STATE ] || { echo "nothing to restore: $STATE not found"; show; exit 0; }
  # shellcheck disable=SC1090
  . $STATE
  echo "## restoring EA=$oEA PLLA_PRIO=$oPA 0a:1e/1f/2b=$o1e $o1f $o2b 00:24=$o24"
  # shellcheck disable=SC2086
  plla_prio $oPA
  set_tdc "$o1e" "$o1f" "$o2b"
  wr 0x00 0x24 "$o24"
  set_ea "$oEA"
  wr 0x0a 0x05 0x01
  show
  [ "$(rd 0x02 0xea)" = "$oEA" ] && [ "$(rd 0x0b 0x06)" = 0x44 ] || { echo "RESULT=FAIL step=gp72-comparator-off"; exit 1; }
  rm -f $STATE
  echo "RESULT=PASS step=gp72-comparator-off"; exit 0 ;;
esac

# --- setup ---
[ "$(rd 0x02 0xf2)" = 0x07 ] || { echo "RESULT=FAIL reason=not-server-profile F2=$(rd 0x02 0xf2) (want 0x07, GNSS on IN3_N)"; exit 1; }
[ "$(rdn 0x01 0x1c 0x1d 0x1e 0x1f 0x20 0x21)" = " 0xaa 0xaa 0xaa 0xaa 0xaa 0xaa" ] || { echo "RESULT=FAIL reason=PLLB-priority-not-GNSS"; exit 1; }
# Right after setup_pps.sh reloads the PLLB profile, PLLB may still be acquiring.
t0=$SECONDS
until [ "$(rd 0x0b 0x06)" = 0x44 ] || [ $((SECONDS-t0)) -ge 300 ]; do
  echo "  waiting for PLLB lock (0x44): +$((SECONDS-t0))s/300s status=$(rd 0x0b 0x06)"; sleep 5
done
[ "$(rd 0x0b 0x06)" = 0x44 ] || { echo "RESULT=FAIL reason=PLLB-not-locked PLLB=$(rd 0x0b 0x06)"; exit 1; }
[ "$(cat /sys/module/th500_gp52_gp72_pps/parameters/enable_output 2>/dev/null)" = Y ] || {
  echo "RESULT=FAIL reason=gp72-output-disabled (load th500_gp52_gp72_pps with enable_output=1)"; exit 1; }
oEA=$(rd 0x02 0xea) || exit 3
if [ -e $STATE ]; then
  echo "prior values already saved by an earlier --setup: $(cat $STATE)"
else
  # Every rollback value must be read before the state file exists.
  oPA=$(rdn 0x01 0x16 0x17 0x18 0x19 0x1a 0x1b) && o1e=$(rd 0x0a 0x1e) && o1f=$(rd 0x0a 0x1f) &&
    o2b=$(rd 0x0a 0x2b) && o24=$(rd 0x00 0x24) || { echo "RESULT=FAIL reason=i2c (rollback snapshot)"; exit 3; }
  [[ "$oPA" =~ ^( 0x[0-9a-f]{2}){6}$ ]] || { echo "RESULT=FAIL reason=i2c (PLLA priority snapshot '$oPA')"; exit 3; }
  echo "oEA=$oEA oPA=\"$oPA\" o1e=$o1e o1f=$o1f o2b=$o2b o24=$o24" > $STATE.tmp && mv $STATE.tmp $STATE ||
    { echo "RESULT=FAIL reason=cannot-write-$STATE"; exit 1; }
  echo "ROLLBACK (saved to $STATE): $(cat $STATE)"
fi
cEA=$(printf '0x%02x' $((oEA & ~0x02)))
echo "## opening IN1_P (GP72): EA $oEA -> $cEA; F2 stays 0x07"
set_ea "$cEA"
echo "## programming PLLA priority 0x11 x6 (IN1_P) + TDC feedback IN3_N (force-holdover -> program -> apply); ~4 s"
plla_prio 0x11 0x11 0x11 0x11 0x11 0x11
set_tdc 0x0a 0xb8 0x76
o24=$(rd 0x00 0x24)
if [ $(( o24 & 0x08 )) = 0 ]; then
  page 0x04; i=0
  for v in 0x01 0x25 0x1f 0xaf 0x1e 0x40 0x00 0x00 0x00 0x02 0xd7 0x00 0x30; do timeout $TO i2cset -y $B $A $((0x60+i)) $v >/dev/null || exit 3; i=$((i+1)); done
  timeout $TO i2cset -y $B $A 0x6e 0x6c >/dev/null
  wr 0x00 0x24 "$(printf '0x%02x' $((o24 | 0x08)))"; echo "OUT11 declared, 00:24=$(rd 0x00 0x24)"
fi
wr 0x0a 0x05 0x01
echo "## restarting PLLA; polling status for lock, up to 120 s (accept 0x60/0x70/0x40)"
t0=$SECONDS
until plla_locked || [ $((SECONDS-t0)) -ge 120 ]; do
  echo "  waiting for PLLA lock: +$((SECONDS-t0))s/120s status=$(rd 0x0a 0x06)"; sleep 2
done
show
FAIL=0
plla_locked || FAIL=1
[ "$(rd 0x0b 0x06)" = 0x44 ] || { echo "PLLB lost lock"; FAIL=1; }
if [ $FAIL = 0 ]; then
  # A torn reading is retried by the next one; at least one must be a number.
  v="" bad=0 num=0
  for _ in 1 2 3 4 5; do
    s=$(tdc_ns) && [ -n "$s" ] || { bad=1; s=i2c-error; }
    [[ $s =~ ^-?[0-9]+(\.[0-9]+)?$ ]] && num=$((num + 1))
    v="$v $s"; sleep 1
  done
  echo "GP72 - GNSS (5 readings, ns):$v  (codes must vary: a constant value means a stale TDC)"
  [ $bad = 0 ] || { echo "RESULT=FAIL step=gp72-comparator-setup reason=tdc-read-or-restore (restore with: sudo $0 --off)"; exit 1; }
  [ $num -gt 0 ] || { echo "RESULT=FAIL step=gp72-comparator-setup reason=no-numeric-tdc-reading (restore with: sudo $0 --off)"; exit 1; }
  trap - EXIT; page 0x00; flock -u 9
  pps_resume_dpll_logger || { echo "RESULT=FAIL step=gp72-comparator-setup reason=logger-not-restarted"; exit 1; }
  echo "RESULT=PASS step=gp72-comparator-setup"; exit 0
fi
echo "RESULT=FAIL step=gp72-comparator-setup (restore with: sudo $0 --off)"; exit 1
