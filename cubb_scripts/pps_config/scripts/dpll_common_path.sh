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

# Step 2 - common DPLL path: reference -> PLLB -> OUT3 -> GP52.
#   --role server : PLLB locked to IN3_N (GNSS 1PPS)
#   --role client : PLLB locked to the --iface NIC's 1PPS (that PHC is later
#                   disciplined by ptp4l; default aerial00, any port netdev on
#                   NIC0..2). Each CX8 has its own back-path input:
#                   NIC0 -> IN0_N, NIC1 -> IN0_P, NIC2 -> IN1_N.
# Input masks: 0x02:0xea = IN0..3_P, 0x02:0xf2 = IN0..3_N, bit n = INn, set =
# masked. IN1_P (GP72 loopback) stays open in both roles.
# Touches only input masks and the PLLB priority table, then restarts PLLB.
# Server: a PLLB that is locked with the target masks and priority table already
# in place is kept (no restart): every relock costs 1-2 h of settling, and some
# relocks walk off and lose lock again. --restart forces the restart. A client
# always restarts: stop_all.sh disarmed its NIC 1PPS and ptp4l may have stepped it.
# PLLA / comparator / OUT11 are configured by the optional comparator step.
# Prints the prior register values as a rollback line; writes no backup file.
# Restarts dpll-comparator-logger (if enabled) on exit. The setup wrappers pass
# --no-logger-resume: their next DPLL step (dpll_lls_c1_server.sh, or the
# comparator setup) restarts it once the comparator inputs are valid again.
set -u
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=common.sh
. "$SCRIPT_DIR/common.sh"
usage() {
  cat <<EOF
usage: sudo $0 --role server|client [options]

Setup step: common DPLL path reference -> PLLB -> OUT3 -> GP52. Programs the
input masks and the PLLB priority table, then restarts PLLB and checks GP52.
A server PLLB that is locked with these values already is kept (no restart).
Normally run by setup_pps.sh.

Options:
  --role server|client  server: PLLB <- IN3_N (GNSS 1PPS).
                        client: PLLB <- the --iface NIC's 1PPS (also arms its
                        perout). (required)
  --iface IFACE         a port netdev on NIC0..2 (client default: aerial00)
  --restart             server: reprogram and relock PLLB even when unchanged
  --no-logger-resume    leave dpll-comparator-logger stopped on exit (setup
                        wrappers; their later DPLL steps restart it)
  -h, --help            show this help

Examples:
  sudo $0 --role server
  sudo $0 --role client --iface aerial00
EOF
  exit "${1:-0}"
}
ROLE=""; IFACE=""; IFACE_SET=0; RESTART=0; RESUME=1
while [ $# -gt 0 ]; do
  case "$1" in
    --role)
      [ $# -ge 2 ] || { echo "missing value for --role"; usage 2; }
      ROLE=$2; shift 2 ;;
    --iface)
      [ $# -ge 2 ] || { echo "missing value for --iface"; usage 2; }
      IFACE=$(pps_iface_list "$2" | head -1); IFACE_SET=1; shift 2 ;;
    --restart) RESTART=1; shift ;;
    --no-logger-resume) RESUME=0; shift ;;
    -h|--help) usage 0 ;;
    *) echo "unknown arg: $1"; usage 2 ;;
  esac
done
[ "$(id -u)" = 0 ] || { echo "RESULT=FAIL reason=run-as-root"; exit 2; }
case "$ROLE" in
  server) EA=0x0d; F2=0x07; PB=0xaa; REF="IN3_N (GNSS)";;
  client)
    : "${IFACE:=$(pps_default_iflist client)}"
    read -r NIC IN <<< "$(pps_iface_dpll_input "$IFACE")"
    case "$IN" in
      IN0_N) EA=0x0d; F2=0x0e; PB=0x77 ;;
      IN0_P) EA=0x0c; F2=0x0f; PB=0x00 ;;
      IN1_N) EA=0x0d; F2=0x0d; PB=0x88 ;;
      *) echo "RESULT=FAIL reason=no-dpll-input-for-$IFACE"; exit 2 ;;
    esac
    REF="$IN ($NIC 1PPS, $IFACE)";;
  *) echo "RESULT=FAIL reason=bad-or-missing-role"; usage 2;;
esac

C=/sys/bus/i2c/devices/i2c-PRP0001:01
[ -e "$C" ] || { echo "RESULT=FAIL reason=dpll-client-absent"; exit 2; }
[ ! -L "$C/driver" ] || { echo "RESULT=FAIL reason=sit9531x-bound (unbind before raw I2C)"; exit 2; }
command -v i2cget >/dev/null || { echo "RESULT=FAIL reason=i2c-tools-missing"; exit 2; }
B=1 A=0x69 TO=5
HA=0 HB=0 HOLDOVER=0 WP_PAGE=
resume_logger() { [ "$RESUME" = 0 ] || pps_resume_dpll_logger; }
pps_dpll_lock || { resume_logger; exit 1; }
# Messages go to stderr: rd runs inside $(...), and its exit 3 only leaves that subshell.
page(){ timeout $TO i2cset -y $B $A 0xff "$1" >/dev/null || { echo "RESULT=FAIL reason=i2c" >&2; exit 3; }; }
rd(){ page "$1"; timeout $TO i2cget -y $B $A "$2" || { echo "RESULT=FAIL reason=i2c" >&2; exit 3; }; }
wr(){ pps_dpll_mark_write; page "$1"; timeout $TO i2cset -y $B $A "$2" "$3" >/dev/null || { echo "RESULT=FAIL reason=i2c" >&2; exit 3; }; }
cleanup_dpll() {
  local rc=$? cerr=0 rel
  if [ "$HOLDOVER" = 1 ]; then
    rel=$(printf '0x%02x' $((HA & ~0x10)))
    timeout 5 i2cset -y "$B" "$A" 0xff 0x0a >/dev/null 2>&1 \
      && timeout 5 i2cset -y "$B" "$A" 0x6f "$rel" >/dev/null 2>&1 \
      || cerr=1
    rel=$(printf '0x%02x' $((HB & ~0x10)))
    timeout 5 i2cset -y "$B" "$A" 0xff 0x0b >/dev/null 2>&1 \
      && timeout 5 i2cset -y "$B" "$A" 0x6f "$rel" >/dev/null 2>&1 \
      || cerr=1
  fi
  if [ -n "$WP_PAGE" ]; then
    timeout 5 i2cset -y "$B" "$A" 0xff "$WP_PAGE" >/dev/null 2>&1 \
      && timeout 5 i2cset -y "$B" "$A" 0xbd 0x00 >/dev/null 2>&1 \
      || cerr=1
  fi
  timeout 5 i2cset -y "$B" "$A" 0xff 0x00 >/dev/null 2>&1 || cerr=1
  flock -u 9
  resume_logger || { [ "$rc" -eq 0 ] && rc=3; }
  if [ "$cerr" = 1 ]; then
    echo "RESULT=FAIL reason=dpll-cleanup-failed" >&2
    [ "$rc" -eq 0 ] && rc=3
  fi
  exit "$rc"
}
trap cleanup_dpll EXIT

echo "===== DPLL common path, role=$ROLE, PLLB reference=$REF ====="

if [ "$ROLE" = client ] || [ "$IFACE_SET" = 1 ]; then
  : "${IFACE:=$(pps_default_iflist client)}"
  PHC=$(ethtool -T "$IFACE" 2>/dev/null | awk '/PTP Hardware Clock:/{print $4; exit}')
  case "$PHC" in
    ''|none) echo "RESULT=FAIL reason=no-phc-for-$IFACE"; exit 2 ;;
  esac
fi
if [ "$ROLE" = client ]; then
  # NIC 1PPS output -> its DPLL input. Use the selected interface's PHC, not a
  # hard-coded ptp0 that may belong to a different port.
  PTP_SYS=/sys/class/ptp/ptp$PHC
  pin="$PTP_SYS/pins/mlx5_pps1"
  period="$PTP_SYS/period"
  [ -w "$pin" ] && [ -w "$period" ] || {
    echo "RESULT=FAIL reason=perout-sysfs-inaccessible iface=$IFACE phc=$PHC"; exit 2; }
  echo '2 0' > "$pin" || { echo "RESULT=FAIL reason=perout-pin-write"; exit 1; }
  echo '0 0 0 1 0' > "$period" || { echo "RESULT=FAIL reason=perout-period-write"; exit 1; }
  echo "NIC $IFACE perout pin: $(cat "$pin")"
  # The client follows one NIC: release a perout left on a previously chosen one.
  for p in /sys/class/ptp/ptp*/pins/mlx5_pps1; do
    [ "$p" = "$pin" ] && continue
    [ "$(cat "$p" 2>/dev/null)" = '2 0' ] || continue
    if echo '0 0 0 0 0' > "${p%/pins/*}/period" && echo '0 0' > "$p"; then
      echo "released stale perout: $p"
    else
      echo "RESULT=FAIL reason=stale-perout-release-failed pin=$p"; exit 1
    fi
  done
fi

# --- capture prior state (printed as rollback) ---
oEA=$(rd 0x02 0xea) || exit 3; oF2=$(rd 0x02 0xf2) || exit 3
page 0x01; oPB=""; for r in 0x1c 0x1d 0x1e 0x1f 0x20 0x21; do oPB="$oPB $(timeout $TO i2cget -y $B $A $r)"; done
HA=$(rd 0x0a 0x6f) || exit 3; HB=$(rd 0x0b 0x6f) || exit 3
echo "PRIOR: EA=$oEA F2=$oF2 PLLB_PRIO=$oPB"
echo "ROLLBACK_VALUES: EA=$oEA F2=$oF2 PLLB_PRIO=$oPB"

pB=$(rd 0x0b 0x06) || exit 3
if [ "$ROLE" = server ] && [ $RESTART = 0 ] && [ "$oEA" = $EA ] && [ "$oF2" = $F2 ] && [ "$oPB" = " $PB $PB $PB $PB $PB $PB" ] &&
   [ "$pB" = 0x44 ] && [ $((HA & 0x10)) = 0 ] && [ $((HB & 0x10)) = 0 ]; then
  echo "## masks and PLLB priority already at target, PLLB locked (0x44): lock kept, no restart (--restart forces one)"
  KEPT=1
else
  KEPT=0
fi

if [ $KEPT = 0 ]; then
echo "## programming input masks + PLLB priority table (force-holdover -> program -> apply); ~4 s"
# --- input masks (bit SET = masked; protected registers need 0xbd unlock) ---
WP_PAGE=0x02
wr 0x02 0xbd 0xc3; wr 0x02 0xea $EA; wr 0x02 0xf2 $F2; wr 0x02 0xbd 0x00
WP_PAGE=

# --- PLLB priority table: force holdover -> PROGRAM -> write -> apply -> release ---
# HOLDOVER stays set until both PLLs are released, so a failed write still
# clears forced holdover from the EXIT trap.
HOLDOVER=1
wr 0x0a 0x6f "$(printf '0x%02x' $((HA | 0x10)))"; wr 0x0b 0x6f "$(printf '0x%02x' $((HB | 0x10)))"; sleep 1
wr 0x00 0x0f 0x01
page 0x01; for r in 0x1c 0x1d 0x1e 0x1f 0x20 0x21; do
  timeout $TO i2cset -y $B $A $r $PB >/dev/null || { echo "RESULT=FAIL reason=i2c"; exit 3; }
done
wr 0x00 0x0f 0x10; sleep 1; wr 0x00 0x0f 0x40; sleep 1; wr 0x00 0x0f 0x00
# always release forced holdover (bit4), never restore a captured stuck value
wr 0x0a 0x6f "$(printf '0x%02x' $((HA & ~0x10)))"; wr 0x0b 0x6f "$(printf '0x%02x' $((HB & ~0x10)))"
HOLDOVER=0

# --- restart PLLB and wait for lock (this hardware may sit at 0x40 >60 s) ---
echo "## restarting PLLB; polling status for lock (0x44), up to 180 s (0x40 = acquiring)"
wr 0x0b 0x05 0x01
FAIL=0; pB=; t0=$SECONDS
while [ $((SECONDS - t0)) -lt 180 ]; do
  pB=$(rd 0x0b 0x06) || exit 3; [ "$pB" = 0x44 ] && break
  echo "  waiting for PLLB lock: +$((SECONDS - t0))s/180s status=$pB (want 0x44)"
  sleep 2
done
echo "PLLB=$pB after $((SECONDS - t0)) s (want 0x44)"; [ "$pB" = 0x44 ] || FAIL=1

# --- verify (masks re-read after settling; readback right after write is not proof) ---
echo "## settling 5 s before re-reading masks/priority"
sleep 5
else
FAIL=0
fi
nEA=$(rd 0x02 0xea) || exit 3; nF2=$(rd 0x02 0xf2) || exit 3
page 0x01; nPB=""; for r in 0x1c 0x1d 0x1e 0x1f 0x20 0x21; do nPB="$nPB $(timeout $TO i2cget -y $B $A $r)"; done
echo "EA=$nEA F2=$nF2 PLLB_PRIO=$nPB (want $EA $F2 $PB x6)"
[ "$nEA" = $EA ] && [ "$nF2" = $F2 ] || FAIL=1
[ "$nPB" = " $PB $PB $PB $PB $PB $PB" ] || FAIL=1
h=$(rd 0x00 0x06) || exit 3; echo "hold=$h"

P=/sys/module/th500_gp52_gp72_pps/parameters
if [ -r $P/events ]; then
  echo "## measuring GP52 PPS events over 10 s (want ~10)"
  e0=$(cat $P/events)
  for i in 2 4 6 8 10; do sleep 2; echo "  GP52 measuring: +${i}s/10s events so far +$(( $(cat $P/events) - e0 ))"; done
  e1=$(cat $P/events)
  echo "GP52 events in 10 s: $((e1 - e0)) (want 10)"; [ $((e1 - e0)) -ge 9 ] || FAIL=1
else
  echo "GP52 driver not loaded - install and load th500_gp52_gp72_pps first"; FAIL=1
fi

[ $FAIL = 0 ] && echo "RESULT=PASS step=dpll-common role=$ROLE pllb=$([ $KEPT = 1 ] && echo kept || echo restarted)" || echo "RESULT=FAIL step=dpll-common role=$ROLE"
exit $FAIL
