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

# Optional measurement (receiving node): PLLA/TDC compares the 1PPS arriving on IN2_P
# (other node's OUT9 over SMA) against this node's client PLLB reference, the
# 1PPS of the NIC that dpll_common_path.sh --role client selected:
#   reference      client masks EA/F2   comparator EA/F2   0x0a:1e (feedback)
#   IN0_N (NIC0)   0x0d / 0x0e          0x0b / 0x0e        0x07
#   IN0_P (NIC1)   0x0c / 0x0f          0x0a / 0x0f        0x00
#   IN1_N (NIC2)   0x0d / 0x0d          0x0b / 0x0d        0x08
#   -> only IN2_P and the reference open
#   PLLA priority 0x22 x6  -> primary IN2_P
#   0x0a: 1e=<reference code> (external ZDB feedback), 1f=0xb8 (TDC_EN), 2b=0x76 (ZDB_ENABLE)
#   OUT11 dummy output declared (required by the TDC method)
# PLLB (sync path) is not touched: F2 and the reference bit stay as they are. The
# input masks are global, so this script refuses to run when F2=0x07 (server GNSS
# on IN3_N): the comparator mask would close that input. It runs on the client.
set -u
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=common.sh
. "$SCRIPT_DIR/common.sh"
usage() {
  cat <<EOF
usage: sudo $0

Client only: point the DPLL PLLA/TDC comparator at the 1PPS arriving on IN2_P
(the server OUT9 over SMA) against the client PLLB reference (its NIC 1PPS).
PLLB is not touched. Refuses to run on a server (F2=0x07). Prints ROLLBACK
values. Normally run by setup_pps.sh --role client --with-comparator.

Options:
  -h, --help   show this help

Prerequisite: dpll_common_path.sh --role client (PASS).
EOF
  exit "${1:-0}"
}
case "${1:-}" in
  '') ;;
  -h|--help) usage 0 ;;
  *) echo "unknown arg: $1"; usage 2 ;;
esac
[ "$(id -u)" = 0 ] || { echo "RESULT=FAIL reason=run-as-root"; exit 2; }
C=/sys/bus/i2c/devices/i2c-PRP0001:01
[ -e $C ] && [ ! -L $C/driver ] || { echo "RESULT=FAIL reason=client-absent-or-sit9531x-bound"; exit 2; }
pps_dpll_lock || exit 1
B=1 A=0x69 TO=5
HA=0 HOLDOVER=0 WP_PAGE=
page(){ timeout $TO i2cset -y $B $A 0xff "$1" >/dev/null || exit 3; }
rd(){ page "$1"; timeout $TO i2cget -y $B $A "$2" || exit 3; }
wr(){ pps_dpll_mark_write; page "$1"; timeout $TO i2cset -y $B $A "$2" "$3" >/dev/null || exit 3; }
rdn(){ local p=$1; shift; page $p; local o=; for r in "$@"; do o="$o $(timeout $TO i2cget -y $B $A $r)"; done; echo "$o"; }
# On any exit, release a forced PLLA holdover and any write-protect we opened,
# then return to page 0. A failed program/apply write must not strand PLLA in
# holdover, or later comparator readings can no longer track phase. Mirrors
# dpll_common_path.sh's cleanup.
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
  timeout 5 i2cset -y "$B" "$A" 0xff 0x00 >/dev/null 2>&1 || cerr=1
  if [ "$cerr" = 1 ]; then
    echo "RESULT=FAIL reason=dpll-cleanup-failed" >&2
    [ "$rc" -eq 0 ] && rc=3
  fi
  flock -u 9; pps_resume_dpll_logger || { [ "$rc" -eq 0 ] && rc=3; }
  exit "$rc"
}
trap cleanup_cmp EXIT

oEA=$(rd 0x02 0xea) || exit 3; oF2=$(rd 0x02 0xf2) || exit 3
echo "ROLLBACK: EA=$oEA F2=$oF2 PLLA_PRIO=$(rdn 0x01 0x16 0x17 0x18 0x19 0x1a 0x1b) 0a:1e/1f/2b=$(rdn 0x0a 0x1e 0x1f 0x2b) 00:24=$(rd 0x00 0x24)"
if [ "$oF2" = 0x07 ]; then
  echo "RESULT=FAIL reason=server-comparator-would-mask-GNSS-IN3_N"
  echo "F2=0x07 keeps PLLB on GNSS IN3_N. The comparator mask closes that input."
  echo "Run comparator_setup.sh on the client, where PLLB follows its NIC 1PPS."
  exit 1
fi
# The TDC now compares the SMA 1PPS: drop a GP72 comparator marker left from an
# earlier gp72_comparator.sh --setup (kpi_test.sh and status.sh read it).
rm -f /run/lls-c1-gp72-comparator.state
# Match on the IN0_P/IN3_P bits only: a previous comparator run leaves EA with
# IN1_P closed and IN2_P open, so re-runs see a different EA.
case "$oF2/$(( oEA & 0x09 ))" in
  0x0e/9) REF=IN0_N; cEA=0x0b; FB=0x07 ;;
  0x0f/8) REF=IN0_P; cEA=0x0a; FB=0x00 ;;
  0x0d/9) REF=IN1_N; cEA=0x0b; FB=0x08 ;;
  *) echo "RESULT=FAIL reason=unexpected-masks-EA=$oEA-F2=$oF2 (run dpll_common_path.sh --role client first)"
     exit 1 ;;
esac
echo "client PLLB reference: $REF; comparator masks EA=$cEA F2=$oF2, feedback 0x0a:1e=$FB"

WP_PAGE=0x02; wr 0x02 0xbd 0xc3; wr 0x02 0xea $cEA; wr 0x02 0xf2 $oF2; wr 0x02 0x0f 0x02; wr 0x02 0xbd 0x00; WP_PAGE=; sleep 3
q=; for i in $(seq 1 10); do q=$(rd 0x06 0x06); [ -n "$q" ] && [ $(( q & 0x0f )) = 0 ] && break; sleep 1; done
ref_mon="PLLB=$(rd 0x0b 0x06)"
[ "$REF" = IN0_N ] && ref_mon="$ref_mon IN0_N mon=$(rd 0x06 0x92)"
echo "IN2_P mon=$q  $ref_mon  (mon low nibble 0 = qualified)"
[ -n "$q" ] && [ $(( q & 0x0f )) = 0 ] || { echo "RESULT=FAIL reason=IN2_P-not-qualified (cable / sender OUT9)"; exit 1; }

echo "## programming PLLA priority table + TDC (force-holdover -> program -> apply); ~4 s"
# rd's own `|| exit 3` runs in the command-substitution subshell, so capture the
# status here: an empty HA would corrupt the holdover read-modify-write below.
HA=$(rd 0x0a 0x6f) || exit 3
HOLDOVER=1
wr 0x0a 0x6f "$(printf '0x%02x' $((HA | 0x10)))"; sleep 1
wr 0x00 0x0f 0x01; page 0x01; for r in 0x16 0x17 0x18 0x19 0x1a 0x1b; do timeout $TO i2cset -y $B $A $r 0x22 >/dev/null || exit 3; done
wr 0x00 0x0f 0x10; sleep 1; wr 0x00 0x0f 0x40; sleep 1; wr 0x00 0x0f 0x00
wr 0x0a 0x6f "$(printf '0x%02x' $((HA & ~0x10)))"
HOLDOVER=0

WP_PAGE=0x0a; wr 0x0a 0xbd 0xc3; wr 0x0a 0x1e $FB; wr 0x0a 0x1f 0xb8; wr 0x0a 0x2b 0x76; wr 0x0a 0xbd 0x00; WP_PAGE=
if [ "$(rd 0x00 0x24)" != 0x0f ]; then
  page 0x04; i=0
  for v in 0x01 0x25 0x1f 0xaf 0x1e 0x40 0x00 0x00 0x00 0x02 0xd7 0x00 0x30; do timeout $TO i2cset -y $B $A $((0x60+i)) $v >/dev/null || exit 3; i=$((i+1)); done
  timeout $TO i2cset -y $B $A 0x6e 0x6c >/dev/null; wr 0x00 0x24 0x0f; echo "OUT11 declared, 00:24=0x0f"
fi

wr 0x0a 0x05 0x01
# PLLA status: 0x60/0x70 = locked, inputs offset; 0x40 = locked, inputs nearly
# coincident. On this passive TDC path PLLA can remain in 0x42 while both inputs
# are qualified and the raw TDC keeps updating; status.sh and kpi_report.py
# accept that state when PLLB is locked. The logger verifies the changing TDC
# samples after setup.
echo "## restarting PLLA; polling status for lock, up to 120 s (accept 0x60/0x70/0x40, or live 0x42)"
pA=; t0=$SECONDS
while [ $((SECONDS-t0)) -lt 120 ]; do
  pA=$(rd 0x0a 0x06); case $pA in 0x60|0x70|0x40|0x42) break;; esac
  echo "  waiting for PLLA lock: +$((SECONDS-t0))s/120s status=$pA (accept 0x60/0x70/0x40, or live 0x42)"
  sleep 2
done
h=$(rd 0x00 0x06)
pb=$(rd 0x0b 0x06)
echo "PLLA=$pA after $((SECONDS-t0)) s  PLLB=$pb  hold=$h"
echo "EA=$(rd 0x02 0xea) F2=$(rd 0x02 0xf2) PLLA_PRIO=$(rdn 0x01 0x16 0x17 0x18 0x19 0x1a 0x1b) 0a:1e/1f/2b=$(rdn 0x0a 0x1e 0x1f 0x2b)"
case $pA in
  0x60|0x70|0x40)
    [ -n "$h" ] && [ $(( h & 1 )) = 0 ] && {
      echo "RESULT=PASS step=comparator-setup (confirm liveness: varying codes in the logger)"
      exit 0
    }
    ;;
  0x42)
    [ "$pb" = 0x44 ] && {
      echo "RESULT=PASS step=comparator-setup state=0x42 pllb=0x44 (confirm changing TDC samples in logger)"
      exit 0
    }
    ;;
esac
echo "RESULT=FAIL step=comparator-setup"; exit 1
