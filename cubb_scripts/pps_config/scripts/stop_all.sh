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

# Stop every LLS-C1 timing service of both roles and both modes (PPS and legacy)
# and keep it from starting at boot. Nothing is deleted (see uninstall_all.sh).
# setup_pps.sh and setup_legacy.sh run it first, so every setup starts clean.
# Each item is only touched when present (idempotent).
#
#   services          stopped + disabled: dpll-comparator-logger, lls-c1-esmc,
#                     lls-c1-clockclass, ts2phc-lls-c1, ts2phc, phc2sys-lls-c1-nics, phc2sys, ptp4l,
#                     chrony and lls-c1-links. Leftover processes are killed. The
#                     GP52/GP72 kernel driver is not managed here and stays loaded.
#   synce container   stopped, restart policy "no"
#   NIC 1PPS perout   disarmed on every PHC, so a later PHC step cannot hit an
#                     armed perout
#   DPLL (SiT95316)   role profiles restored to factory:
#     server profile (dpll_lls_c1_server.sh):
#         0x1b:51/54/55 PLLB IntSync generator 04/02/28 -> 00/00/00
#         0x00:0x40     IntSync route          0x4f     -> 0x0f
#         page 0x0B     1 mHz / 0.1 mHz PLLB profile    -> 20 mHz baseline
#     comparator (client comparator_setup.sh, server gp72_comparator.sh):
#         PLLA priority 0x01:0x16..0x1b 0x22 x6 -> 71 82 30 00 00 00
#         0x0a:1e/1f/2b ZDB/TDC                 -> 0a b0 76
#         0x00:0x24 output enables (OUT11)      -> 0x07
#       The OUT11 dummy definition on page 0x04 stays; its output is disabled.
#     Masks and the PLLB priority table are not touched: dpll_common_path.sh
#     rewrites them. Factory values were read from a power-cycled SiT95316.
#     Skipped with a note when the DPLL is not reachable over I2C.
set -u
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=common.sh
. "$SCRIPT_DIR/common.sh"

usage() {
  cat <<EOF
usage: sudo $0 [--keep-dpll server|client]

Stop and disable every LLS-C1 timing service (both roles, PPS and legacy modes),
stop the SyncE container, disarm the NIC 1PPS perouts and restore the DPLL role
profiles to factory. Nothing is removed; uninstall_all.sh does that.

Options:
  --keep-dpll ROLE  keep ROLE's DPLL profile (the role about to be set up
                    again; setup_pps.sh and setup_legacy.sh pass it)
  -h, --help        show this help
EOF
  exit "${1:-0}"
}

KEEP_DPLL=""
while [ $# -gt 0 ]; do
  case "$1" in
    --keep-dpll) [ $# -ge 2 ] || { echo "missing value for --keep-dpll"; usage 2; }; KEEP_DPLL=$2; shift 2 ;;
    -h|--help) usage 0 ;;
    *) echo "unknown arg: $1"; usage 2 ;;
  esac
done
case "$KEEP_DPLL" in ""|server|client) ;; *) echo "RESULT=FAIL reason=bad-keep-dpll value=$KEEP_DPLL"; usage 2 ;; esac
[ "$(id -u)" = 0 ] || { echo "RESULT=FAIL reason=run-as-root"; exit 2; }

DONE=""

# ---- services -----------------------------------------------------------------
# unit:process. Consumers before the clocks they read.
UNITS="dpll-comparator-logger:- lls-c1-esmc:- lls-c1-clockclass:- ts2phc-lls-c1:ts2phc ts2phc:ts2phc
phc2sys-lls-c1-nics:phc2sys phc2sys:phc2sys ptp4l:ptp4l chrony:chronyd lls-c1-links:-"
for e in $UNITS; do
  u=${e%%:*} p=${e#*:}
  load=$(systemctl show "$u.service" -p LoadState --value 2>/dev/null)
  if [ -n "$load" ] && [ "$load" != not-found ]; then
    act=$(systemctl show "$u.service" -p ActiveState --value 2>/dev/null)
    en=$(systemctl is-enabled "$u.service" 2>/dev/null)
    case "$act" in inactive|failed|unknown|"") need=0 ;; *) need=1 ;; esac
    case "$en" in enabled|enabled-runtime|bad) need=1 ;; esac
    if [ "$need" = 1 ]; then
      if ! systemctl disable --now "$u.service" >/dev/null 2>&1; then
        # Unit file deleted under a running unit: disable cannot resolve it, so
        # stop it and drop the dangling enablement links instead.
        systemctl stop "$u.service" >/dev/null 2>&1 \
          || { echo "RESULT=FAIL reason=stop-disable-$u"; exit 1; }
        find /etc/systemd/system -name "$u.service" -xtype l -delete
        systemctl daemon-reload
      fi
      ! systemctl is-active --quiet "$u.service" || { echo "RESULT=FAIL reason=still-active-$u"; exit 1; }
      echo "  $u: stopped + disabled (was $act/$en)"; DONE="$DONE $u"
    fi
  fi
done
# Only after every unit is down, so no unit-managed process is killed.
for e in $UNITS; do
  p=${e#*:}
  [ "$p" = - ] && continue
  if pgrep -x "$p" >/dev/null 2>&1; then
    pkill -TERM -x "$p" >/dev/null 2>&1 || true
    sleep 1
    ! pgrep -x "$p" >/dev/null 2>&1 || { echo "RESULT=FAIL reason=still-running-$p"; exit 1; }
    echo "  $p: leftover process killed"; DONE="$DONE kill-$p"
  fi
done

if command -v docker >/dev/null && docker inspect synce >/dev/null 2>&1; then
  docker update --restart no synce >/dev/null 2>&1 || true
  if [ "$(docker inspect -f '{{.State.Running}}' synce 2>/dev/null)" = true ]; then
    docker stop synce >/dev/null || { echo "RESULT=FAIL reason=stop-synce-container"; exit 1; }
    echo "  synce container: stopped"; DONE="$DONE synce-container"
  fi
fi
rm -f /etc/lls-c1-timing-mode

for pin in /sys/class/ptp/ptp*/pins/mlx5_pps1; do
  [ -e "$pin" ] || continue
  d=${pin%/pins/*}
  [ "$(cat "$pin")" = "2 0" ] || continue
  echo '0 0 0 0 0' > "$d/period" && echo '0 0' > "$pin" \
    || { echo "RESULT=FAIL reason=perout-disarm-${d##*/}"; exit 1; }
  echo "  perout disarmed on ${d##*/}"; DONE="$DONE perout-${d##*/}"
done

# ---- DPLL role profiles -------------------------------------------------------
C=/sys/bus/i2c/devices/i2c-PRP0001:01
if [ ! -e "$C" ] || [ -L "$C/driver" ] || ! command -v i2cget >/dev/null; then
  echo "  DPLL: not reachable (absent, sit9531x bound, or no i2c-tools); registers not reset"
  echo "RESULT=PASS step=stop-all stopped:${DONE:- none}"
  exit 0
fi

LLS_REGS=$PLLB_REGS LLS_BASE=$PLLB_BASE
PLLA_PRIO_FACTORY="0x71 0x82 0x30 0x00 0x00 0x00"

pps_dpll_lock || exit 1
B=1 A=0x69 TO=5
HA=0 HOLDOVER=0 WP_PAGE= FINAL=
# rd/rdn run inside $(...): they return 3, and the caller reports and exits.
i2c_fail(){ echo "RESULT=FAIL reason=i2c${1:+-$1}"; exit 3; }
page(){ timeout $TO i2cset -y $B $A 0xff "$1" >/dev/null || { echo "i2c: page $1 select failed" >&2; return 3; }; }
rd(){ page "$1" || return 3; timeout $TO i2cget -y $B $A "$2" || { echo "i2c: read $1:$2 failed" >&2; return 3; }; }
wr(){ pps_dpll_mark_write; page "$1" || i2c_fail "page-$1"; timeout $TO i2cset -y $B $A "$2" "$3" >/dev/null || i2c_fail "write-$1:$2"; }
rdn(){
  local p=$1 o="" r v; shift
  page "$p" || return 3
  for r in "$@"; do
    v=$(timeout $TO i2cget -y $B $A "$r") || { echo "i2c: read $p:$r failed" >&2; return 3; }
    o="$o $v"
  done
  echo "$o"
}
cleanup() {
  local rc=$? cerr=0
  if [ "$HOLDOVER" = 1 ]; then
    timeout 5 i2cset -y $B $A 0xff 0x0a >/dev/null 2>&1 || cerr=1
    timeout 5 i2cset -y $B $A 0x6f "$(printf '0x%02x' $((HA & ~0x10)))" >/dev/null 2>&1 || cerr=1
  fi
  if [ -n "$WP_PAGE" ]; then
    timeout 5 i2cset -y $B $A 0xff "$WP_PAGE" >/dev/null 2>&1 \
      && timeout 5 i2cset -y $B $A 0xbd 0x00 >/dev/null 2>&1 \
      || cerr=1
  fi
  timeout 5 i2cset -y $B $A 0xff 0x00 >/dev/null 2>&1 || cerr=1
  if [ "$cerr" = 1 ]; then
    echo "RESULT=FAIL reason=dpll-cleanup-failed"; echo "RESULT=FAIL reason=dpll-cleanup-failed" >&2
    [ "$rc" -eq 0 ] && rc=3
  elif [ "$rc" -eq 0 ] && [ -n "$FINAL" ]; then
    echo "$FINAL"
  fi
  exit "$rc"
}
trap cleanup EXIT

if [ "$KEEP_DPLL" != server ]; then
  g=$(rdn 0x1b 0x51 0x54 0x55) || i2c_fail intsync-generator
  if [ "$g" != " 0x00 0x00 0x00" ]; then
    echo "  PLLB IntSync generator 0x1b:51/54/55 =$g -> 00 00 00"
    WP_PAGE=0x1b; wr 0x1b 0xbd 0xc3
    wr 0x1b 0x51 0x00; wr 0x1b 0x54 0x00; wr 0x1b 0x55 0x00; wr 0x1b 0x0f 0x02
    wr 0x1b 0xbd 0x00; WP_PAGE=; sleep 3
    g=$(rdn 0x1b 0x51 0x54 0x55) || i2c_fail intsync-generator
    [ "$g" = " 0x00 0x00 0x00" ] || { echo "RESULT=FAIL reason=intsync-generator-readback"; exit 1; }
    DONE="$DONE intsync-generator"
  fi
  r=$(rd 0x00 0x40) || i2c_fail intsync-route
  if [ "$r" != 0x0f ]; then
    echo "  IntSync route 0x00:0x40 = $r -> 0x0f"
    WP_PAGE=0x00; wr 0x00 0xbd 0xc3; wr 0x00 0x40 0x0f; wr 0x00 0x0f 0x02; wr 0x00 0xbd 0x00; WP_PAGE=; sleep 3
    r=$(rd 0x00 0x40) || i2c_fail intsync-route
    [ "$r" = 0x0f ] || { echo "RESULT=FAIL reason=intsync-route-readback"; exit 1; }
    DONE="$DONE intsync-route"
  fi
  cur=$(rdn 0x0b $LLS_REGS) || i2c_fail pllb-profile
  # A reset interrupted between register writes leaves each register at either
  # its baseline or an LLS-C1 target value; finish that reset instead of rejecting it.
  read -ra cv <<< "$cur"; read -ra bv <<< "$LLS_BASE"; read -ra t1 <<< "$PLLB_1M"; read -ra t2 <<< "$PLLB_01M"
  known=1
  for k in "${!bv[@]}"; do
    case "${cv[$k]:-}" in "${bv[$k]}"|"${t1[$k]}"|"${t2[$k]}") ;; *) known=0 ;; esac
  done
  if [ "$cur" != "$LLS_BASE" ] && [ "$known" = 1 ]; then
    from=$(pps_pllb_profile_name "$cur")
    if [ "$from" != unknown ]; then
      echo "  page 0x0B $from LLS-C1 PLLB profile -> 20 mHz baseline (full reload)"
    else
      echo "  page 0x0B partially reset ($cur) -> 20 mHz baseline (full reload)"
    fi
    WP_PAGE=0x0b; wr 0x0b 0xbd 0xc3
    # shellcheck disable=SC2086
    set -- $LLS_BASE
    for r in $LLS_REGS; do wr 0x0b "$r" "$1"; shift; done
    wr 0x0b 0x0f 0x10; sleep 1
    wr 0x0b 0x0f 0x40; sleep 1
    wr 0x0b 0xbd 0x00; WP_PAGE=; sleep 3
    cur=$(rdn 0x0b $LLS_REGS) || i2c_fail pllb-profile
    [ "$cur" = "$LLS_BASE" ] || { echo "RESULT=FAIL reason=pllb-profile-readback:$cur"; exit 1; }
    DONE="$DONE lls-c1-pllb-profile"
  elif [ "$cur" != "$LLS_BASE" ]; then
    echo "RESULT=FAIL reason=page-0x0B-unknown (neither baseline nor LLS-C1 target):$cur"; exit 1
  fi
fi

if [ "$KEEP_DPLL" != client ]; then
  prio=$(rdn 0x01 0x16 0x17 0x18 0x19 0x1a 0x1b) || i2c_fail plla-prio
  zdb=$(rdn 0x0a 0x1e 0x1f 0x2b) || i2c_fail zdb
  oe=$(rd 0x00 0x24) || i2c_fail output-enable
  if [ "$prio" != " $PLLA_PRIO_FACTORY" ] || [ "$zdb" != " 0x0a 0xb0 0x76" ] || [ "$oe" != 0x07 ]; then
    echo "  comparator config: PLLA_PRIO=$prio 0a:1e/1f/2b=$zdb 00:24=$oe -> factory"
    HA=$(rd 0x0a 0x6f) || i2c_fail holdover
    HOLDOVER=1
    wr 0x0a 0x6f "$(printf '0x%02x' $((HA | 0x10)))"; sleep 1
    # shellcheck disable=SC2086
    set -- $PLLA_PRIO_FACTORY
    wr 0x00 0x0f 0x01; page 0x01 || i2c_fail plla-prio
    for r in 0x16 0x17 0x18 0x19 0x1a 0x1b; do timeout $TO i2cset -y $B $A $r "$1" >/dev/null || i2c_fail plla-prio; shift; done
    wr 0x00 0x0f 0x10; sleep 1; wr 0x00 0x0f 0x40; sleep 1; wr 0x00 0x0f 0x00
    WP_PAGE=0x0a; wr 0x0a 0xbd 0xc3; wr 0x0a 0x1e 0x0a; wr 0x0a 0x1f 0xb0; wr 0x0a 0x2b 0x76; wr 0x0a 0xbd 0x00; WP_PAGE=
    wr 0x0a 0x6f "$(printf '0x%02x' $((HA & ~0x10)))"
    HOLDOVER=0
    wr 0x00 0x24 0x07
    wr 0x0a 0x05 0x01; sleep 3
    prio=$(rdn 0x01 0x16 0x17 0x18 0x19 0x1a 0x1b) || i2c_fail plla-prio
    zdb=$(rdn 0x0a 0x1e 0x1f 0x2b) || i2c_fail zdb
    oe=$(rd 0x00 0x24) || i2c_fail output-enable
    pa=$(rd 0x0a 0x06) || i2c_fail plla-status
    echo "  now: PLLA_PRIO=$prio 0a:1e/1f/2b=$zdb 00:24=$oe PLLA=$pa"
    [ "$prio" = " $PLLA_PRIO_FACTORY" ] && [ "$zdb" = " 0x0a 0xb0 0x76" ] && [ "$oe" = 0x07 ] \
      || { echo "RESULT=FAIL reason=comparator-revert-readback"; exit 1; }
    DONE="$DONE comparator-dpll"
  fi
  # The saved prior values are stale once PLLA is back to factory.
  rm -f /run/lls-c1-gp72-comparator.state
fi

FINAL="RESULT=PASS step=stop-all keep_dpll=${KEEP_DPLL:-none} stopped:${DONE:- none}"
exit 0
