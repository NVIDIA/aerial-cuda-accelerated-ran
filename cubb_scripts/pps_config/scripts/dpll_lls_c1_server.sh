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

# Server LLS-C1 DPLL profile (GNSS reference), three verified stages:
#   A  masks GNSS-only (EA=0x0d F2=0x07; IN1_P open for the GP72 comparator, any EA
#      other than 0x0d becomes 0x0f) + PLLB loop profile (page 0x0B, full reload;
#      --loop 0.1m (default) or 1m, see PLLB_* in common.sh)
#   B  IntSync global route   page 0x00 reg 0x40 = 0x4f
#   C  PLLB IntSync generator page 0x1b regs 0x51/0x54/0x55 = 04/02/28
# Prereq: dpll_common_path.sh --role server (PLLB priority 0xaa x6) already PASSed.
# Stops at the first failed stage. Rollback bytes (factory 20 mHz baseline) are printed.
set -u
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=common.sh
. "$SCRIPT_DIR/common.sh"
LOOP=${PLLB_LOOP:-0.1m}
usage() {
  cat <<EOF
usage: sudo $0 [--loop 0.1m|1m]

Server setup step: load the LLS-C1 server DPLL profile (GNSS reference) in
three verified stages: GNSS-only masks + PLLB loop profile, IntSync route,
PLLB IntSync generator. Stops at the first failed stage; prints ROLLBACK bytes.
Normally run by setup_pps.sh --role server.

Options:
  --loop 0.1m|1m   PLLB loop bandwidth (default 0.1m)
  -h, --help       show this help

Environment:
  PLLB_LOOP        default for --loop

Prerequisite: dpll_common_path.sh --role server (PASS).
EOF
  exit "${1:-0}"
}
while [ $# -gt 0 ]; do
  case $1 in
    --loop) [ $# -ge 2 ] || { echo "missing value for --loop"; usage 2; }; LOOP=$2; shift 2 ;;
    -h|--help) usage 0 ;;
    *) echo "unknown arg: $1"; usage 2 ;;
  esac
done
case $LOOP in 1m) TGT=$PLLB_1M ;; 0.1m) TGT=$PLLB_01M ;; *) echo "RESULT=FAIL reason=bad-loop ($LOOP; want 1m or 0.1m)"; exit 2 ;; esac
[ "$(id -u)" = 0 ] || { echo "RESULT=FAIL reason=run-as-root"; exit 2; }
C=/sys/bus/i2c/devices/i2c-PRP0001:01
[ -e $C ] && [ ! -L $C/driver ] || { echo "RESULT=FAIL reason=client-absent-or-sit9531x-bound"; exit 2; }
pps_dpll_lock || exit 1
B=1 A=0x69 TO=5 WP_PAGE=
# Messages go to stderr: rd runs inside $(...), and its exit 3 only leaves that subshell.
page(){ timeout $TO i2cset -y $B $A 0xff "$1" >/dev/null || { echo "RESULT=FAIL reason=i2c" >&2; exit 3; }; }
rd(){ page "$1"; timeout $TO i2cget -y $B $A "$2" || { echo "RESULT=FAIL reason=i2c" >&2; exit 3; }; }
wr(){ pps_dpll_mark_write; page "$1"; timeout $TO i2cset -y $B $A "$2" "$3" >/dev/null || { echo "RESULT=FAIL reason=i2c" >&2; exit 3; }; }
rdn(){ local p=$1; shift; page $p; local o=; for r in "$@"; do o="$o $(timeout $TO i2cget -y $B $A $r)"; done; echo "$o"; }
cleanup_srv() {
  local rc=$? cerr=0
  if [ -n "$WP_PAGE" ]; then
    timeout 5 i2cset -y "$B" "$A" 0xff "$WP_PAGE" >/dev/null 2>&1 \
      && timeout 5 i2cset -y "$B" "$A" 0xbd 0x00 >/dev/null 2>&1 \
      || cerr=1
  fi
  timeout 5 i2cset -y "$B" "$A" 0xff 0x00 >/dev/null 2>&1 || cerr=1
  if [ "$cerr" = 1 ]; then
    echo "RESULT=FAIL reason=dpll-cleanup-failed" >&2
    [ "$rc" -eq 0 ] && rc=3
  fi
  flock -u 9; pps_resume_dpll_logger || { [ "$rc" -eq 0 ] && rc=3; }
  exit "$rc"
}
trap cleanup_srv EXIT
fail(){ echo "STAGE $1 FAILED: $2"; echo "RESULT=FAIL step=dpll-lls-c1-server stage=$1"; exit 1; }
waitb(){ local t0=$SECONDS x; while [ $((SECONDS-t0)) -lt ${1:-120} ]; do x=$(rd 0x0b 0x06) || exit 3; [ "$x" = 0x44 ] && { echo "  PLLB=0x44 after $((SECONDS-t0)) s"; return 0; }; sleep 2; done; echo "  PLLB=$x after $((SECONDS-t0)) s"; return 1; }

[ "$(rdn 0x01 0x1c 0x1d 0x1e 0x1f 0x20 0x21)" = " 0xaa 0xaa 0xaa 0xaa 0xaa 0xaa" ] || { echo "RESULT=FAIL reason=PLLB-priority-not-GNSS (run dpll_common_path.sh --role server)"; exit 2; }

REGS=$PLLB_REGS
echo "ROLLBACK: masks EA=$(rd 0x02 0xea) F2=$(rd 0x02 0xf2) | 0x0B [$REGS] =$(rdn 0x0b $REGS) | 0x00:0x40=$(rd 0x00 0x40) | 0x1b 51/54/55 =$(rdn 0x1b 0x51 0x54 0x55)"

echo "== Stage A: GNSS-only masks + ${LOOP}Hz PLLB profile"
# dpll_common_path.sh --role server leaves IN1_P open (EA=0x0d) for the GP72 comparator; keep it.
cur=$(rd 0x02 0xea) || exit 3
EA=0x0f; [ "$cur" = 0x0d ] && EA=0x0d
WP_PAGE=0x02; wr 0x02 0xbd 0xc3; wr 0x02 0xea $EA; wr 0x02 0xf2 0x07; wr 0x02 0x0f 0x02; wr 0x02 0xbd 0x00; WP_PAGE=
cur=$(rdn 0x0b $REGS)
if [ "$cur" = "$TGT" ]; then echo "  profile already at target"; else
  from=$(pps_pllb_profile_name "$cur")
  [ "$from" != unknown ] || fail A "page 0x0B is neither the 20 mHz baseline nor an LLS-C1 profile:$cur"
  echo "  page 0x0B: $from -> $LOOP"
  WP_PAGE=0x0b; wr 0x0b 0xbd 0xc3
  set -- $TGT; for r in $REGS; do timeout $TO i2cset -y $B $A $r $1 >/dev/null || exit 3; shift; done
  wr 0x0b 0x0f 0x10; sleep 1; wr 0x0b 0x0f 0x40; sleep 1
  wr 0x0b 0xbd 0x00; WP_PAGE=
fi
waitb 180 || fail A "PLLB did not relock"
sleep 5
[ "$(rdn 0x0b $REGS)" = "$TGT" ] || fail A "profile readback mismatch:$(rdn 0x0b $REGS)"
[ "$(rd 0x02 0xea)/$(rd 0x02 0xf2)" = "$EA/0x07" ] || fail A "masks reverted: $(rd 0x02 0xea)/$(rd 0x02 0xf2)"
echo "  profile + masks verified; hold=$(rd 0x00 0x06)"

echo "== Stage B: IntSync global route 0x00:0x40=0x4f"
WP_PAGE=0x00; wr 0x00 0xbd 0xc3; wr 0x00 0x40 0x4f; wr 0x00 0x0f 0x02; wr 0x00 0xbd 0x00; WP_PAGE=; sleep 3
[ "$(rd 0x00 0x40)" = 0x4f ] || fail B "0x40=$(rd 0x00 0x40)"
waitb 60 || fail B "PLLB lost lock"
echo "  0x40=0x4f; hold=$(rd 0x00 0x06) PLLC=$(rd 0x0c 0x06)"

echo "== Stage C: PLLB IntSync generator 0x1b:51/54/55=04/02/28"
WP_PAGE=0x1b; wr 0x1b 0xbd 0xc3; wr 0x1b 0x51 0x04; wr 0x1b 0x54 0x02; wr 0x1b 0x55 0x28
wr 0x1b 0x0f 0x02; wr 0x1b 0xbd 0x00; WP_PAGE=; sleep 5
[ "$(rdn 0x1b 0x51 0x54 0x55)" = " 0x04 0x02 0x28" ] || fail C "readback:$(rdn 0x1b 0x51 0x54 0x55)"
waitb 60 || fail C "PLLB lost lock"
x=; t0=$SECONDS; while [ $((SECONDS-t0)) -lt 120 ]; do x=$(rd 0x0c 0x06) || exit 3; [ "$x" = 0x44 ] && break; sleep 2; done
echo "  PLLC=$x after $((SECONDS-t0)) s (want 0x44); hold=$(rd 0x00 0x06) (PVT reference 0x00)"
[ "$x" = 0x44 ] || fail C "PLLC not locked"

echo "== Final"
echo "  PLLB=$(rd 0x0b 0x06) PLLC=$(rd 0x0c 0x06) hold=$(rd 0x00 0x06) IN3_N qual p06:0x96=$(rd 0x06 0x96)"
P=/sys/module/th500_gp52_gp72_pps/parameters
[ -r $P/events ] || fail final "GP52 driver not loaded (th500_gp52_gp72_pps)"
e0=$(cat $P/events); sleep 10; ev=$(( $(cat $P/events)-e0 )); echo "  GP52 events 10 s: $ev"
chronyc -n sources 2>/dev/null | awk '$2=="GP52"'
[ "$ev" -ge 9 ] || fail final "GP52 events in 10 s: $ev (want >= 9)"
case $LOOP in
  1m)   echo "Note: 1 mHz loop; after a GNSS relock the phase can still drift to the PLLB phase loss-of-lock limit and re-lock (README §7). Lock != settled." ;;
  0.1m) echo "Note: 0.1 mHz loop first-order settling ~26 min, full 1-2 h. Lock != settled." ;;
esac
page 0x00; trap - EXIT; flock -u 9; pps_resume_dpll_logger
echo "RESULT=PASS step=dpll-lls-c1-server loop=$LOOP"
