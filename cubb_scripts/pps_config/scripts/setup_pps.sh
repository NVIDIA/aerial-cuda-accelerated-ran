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

# One-launch LLS-C1 bring-up: runs every configuration step for a node, in the
# README "Run order", by calling the existing per-step scripts. Fail-fast — stops
# at the first step whose RESULT is not PASS.
#
# Run it ON the node being configured, as root. Because ptp4l (and SyncE) on the
# client must come up AFTER the server, bring the two nodes up in order:
#
#     # on the server node:
#     sudo ./setup_pps.sh --role server
#     # then on the client node:
#     sudo ./setup_pps.sh --role client
#
# Steps (per README):
#   server: nic-clock-mode -> stop-all -> packages -> gp52-driver check ->
#           dpll_common_path -> chrony_gp52 -> dpll_lls_c1_server ->
#           ts2phc_server -> ptp4l_role [-> gp72_comparator --setup]
#           [-> synce_role --role server]
#   client: nic-clock-mode -> stop-all -> packages -> gp52-driver check ->
#           ptp4l_role -> dpll_common_path -> chrony_gp52 -> client-settle
#           [-> comparator] [-> synce_role --role client]
#   both:   -> boot-persist (links-up unit; skip with --no-persist)
#
# The TH500 GP52/GP72 PPS kernel driver (module th500_gp52_gp72_pps) is not part
# of these scripts: install and load it beforehand. The gp52-driver step checks
# that it is loaded and, when /etc/modprobe.d/th500_gp52_gp72_pps.conf sets no
# latency parameters, writes the calibrated defaults (DRV_LATENCY_DEFAULTS) and
# reloads the module. A node's own calibration (calibrate_gp52_gp72.sh) is kept.
#
# Options:
#   --role server|client   (required)
#   --iface IFLIST       fronthaul interface name(s), e.g. aerial00 or eno3np0.
#                        Repeatable and/or comma/space separated.
#                        server: any number; the FIRST is the primary (closes the
#                          board-DPLL / GP52 / chrony loop), the rest are disciplined
#                          on the PTP plane by ts2phc. Default: one port on every
#                          detected board NIC (NIC0 first; per NIC the lowest port
#                          with carrier, else its first port).
#                        client: exactly ONE; it is the ptp4l slave port, the board-
#                          DPLL reference and, with --with-synce, the SyncE input
#                          (NIC0 only). Default aerial00.
#                        Every detected board NIC must run with mlxconfig
#                        REAL_TIME_CLOCK_ENABLE=1; the nic-clock-mode step sets it
#                        when missing and stops, because it applies only after a
#                        reboot (warm reboot is enough).
#   --gnss  TTY          GNSS serial port    (default /dev/ttyACM0, server only)
#   --with-synce         include the SyncE step. server: ESMC on every --iface NIC
#                        (synce_role.sh). client: synced tracks on the primary
#                        NIC, which must be NIC0 (needs docker + Firefly)
#   --with-comparator    include the SMA 1PPS comparator + logger (client only)
#   --no-comparator      server: skip the GP72 vs GNSS comparator (PLLA/TDC,
#                        gp72_comparator.sh), which is set up by default and
#                        read by status.sh
#   --skip-packages      skip the apt install step (for re-runs)
#   --no-driver-params   leave the driver latency parameters untouched
#   --no-persist         do not install lls-c1-links.service (lls_c1_boot.sh),
#                        which brings the fronthaul links up at boot
#   -h | --help
# Set DRYRUN=1 to resolve the interface list and generate the ts2phc / ptp4l
# configs (via their own DRYRUN) without stopping writers or touching hardware.
set -u

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=common.sh
. "$SCRIPT_DIR/common.sh"

ROLE=""; IFLIST=""; GNSS="/dev/ttyACM0"
WITH_SYNCE=0; WITH_COMP=""; SKIP_PKG=0; PERSIST=1; DRV_PARAMS=1
# GP52/GP72 driver latency defaults (ns), from calibrate_gp52_gp72.sh on an MGX
# TH500 server/client pair with settled PLLB locks. Re-run the calibration per
# node once status.sh reports SETTLED.
DRV_LATENCY_DEFAULTS="capture_latency_ns=209 tsc_cpu_offset_ns=157 output_latency_ns=-6"
DRYRUN=${DRYRUN:-0}

usage() {
  cat <<EOF
usage: sudo $0 --role server|client [options]

One-launch LLS-C1 PPS-mode bring-up. Set up the server first, then the client.

Options:
  --role server|client  node role (required)
  --iface IFLIST        fronthaul interface name(s), e.g. aerial00, eno3np0 or
                        eno11np0; repeatable and/or comma/space separated.
                          server: any number, first = primary.
                                  Default: one port on every detected board NIC.
                          client: exactly one. Default: aerial00.
  --gnss TTY            GNSS serial port (server only, default /dev/ttyACM0)
  --with-synce          server: send ESMC on every NIC.
                        client: track SyncE (primary must be a NIC0 port).
  --with-comparator     client only: SMA 1PPS comparator + logger
  --no-comparator       server: skip the GP72 vs GNSS comparator (default on)
  --skip-packages       skip the apt install step (for re-runs)
  --no-driver-params    leave the GP52/GP72 driver latency parameters untouched
                        (default: write the calibrated defaults when
                        /etc/modprobe.d/th500_gp52_gp72_pps.conf sets none)
  --no-persist          do not install the boot-time links-up unit
  -h, --help            show this help

Environment:
  DRYRUN=1              resolve interfaces and generate configs only

Prerequisite: the TH500 GP52/GP72 PPS kernel driver (th500_gp52_gp72_pps) is
installed and loaded; it is provided separately and not managed by this script.

The first step needs REAL_TIME_CLOCK_ENABLE=1 on every board NIC. If one is off
it sets it and stops: reboot the node (sudo reboot), then run the command again.

Examples:
  sudo $0 --role server
  sudo $0 --role server --iface aerial00,eno3np0,eno11np0 --with-synce
  sudo $0 --role client --skip-packages
  sudo $0 --role client --iface eno3np0

Check afterwards: sudo $SCRIPT_DIR/status.sh
EOF
  exit "${1:-0}"
}

[ $# -gt 0 ] || usage 0

while [ $# -gt 0 ]; do
  case "$1" in
    --role)
      [ $# -ge 2 ] || { echo "missing value for --role"; usage 2; }
      ROLE="$2"; shift 2 ;;
    --iface)
      [ $# -ge 2 ] || { echo "missing value for --iface"; usage 2; }
      IFLIST="$IFLIST $2"; shift 2 ;;
    --gnss)
      [ $# -ge 2 ] || { echo "missing value for --gnss"; usage 2; }
      GNSS="$2"; shift 2 ;;
    --with-synce) WITH_SYNCE=1; shift ;;
    --with-comparator) WITH_COMP=1; shift ;;
    --no-comparator) WITH_COMP=0; shift ;;
    --skip-packages) SKIP_PKG=1; shift ;;
    --no-persist) PERSIST=0; shift ;;
    --no-driver-params) DRV_PARAMS=0; shift ;;
    -h|--help) usage 0 ;;
    *) echo "unknown arg: $1"; usage 2 ;;
  esac
done

case "$ROLE" in
  server|client) ;;
  *) echo "RESULT=FAIL reason=bad-or-missing-role"; usage 2 ;;
esac
if [ -z "$WITH_COMP" ]; then
  [ "$ROLE" = server ] && WITH_COMP=1 || WITH_COMP=0
fi

[ "$DRYRUN" = 1 ] || [ "$(id -u)" = 0 ] || { echo "RESULT=FAIL reason=run-as-root"; exit 2; }

# Resolve the fronthaul interface list. The first element is the primary NIC;
# IFACE keeps the primary for the single-NIC steps (DPLL, perout, chrony loop).
if [ -z "${IFLIST// /}" ]; then
  IFLIST=$(pps_default_iflist "$ROLE")
  echo "detected board NICs: $(pps_detect_nics | tr '\n' ' ')-> default $ROLE --iface: $IFLIST"
fi
IFACES=$(pps_iface_list "$IFLIST")
[ -n "$IFACES" ] || { echo "RESULT=FAIL reason=empty-iface-list"; exit 2; }
IFLIST=$(printf '%s ' $IFACES); IFLIST=${IFLIST% }
for i in $IFACES; do
  [ -e "/sys/class/net/$i" ] || { echo "RESULT=FAIL reason=no-such-iface iface=$i"; exit 2; }
done
if [ "$ROLE" = client ] && [ "$(printf '%s\n' "$IFACES" | wc -l)" -gt 1 ]; then
  echo "RESULT=FAIL reason=client-takes-one-iface got='$IFLIST' (pick one, e.g. --iface eno3np0)"
  exit 2
fi
IFACE=$(printf '%s\n' "$IFACES" | head -1)
echo "fronthaul interfaces: $IFLIST (primary=$IFACE)"

# The primary NIC closes the client board-DPLL loop through its own 1PPS
# back-path (NIC0 IN0_N, NIC1 IN0_P, NIC2 IN1_N), so it must be a port of one of
# the three board CX8s and have a PHC. Secondary NICs may land on any PHC.
PHC=$(pps_iface_phc "$IFACE") \
  || { echo "RESULT=FAIL reason=primary-iface-has-no-phc iface=$IFACE"; exit 2; }
DPLL_IN=$(pps_iface_dpll_input "$IFACE") \
  || { echo "RESULT=FAIL reason=primary-iface-not-on-board-cx8 iface=$IFACE"; exit 2; }
echo "primary $IFACE: /dev/ptp$PHC, DPLL back-path $DPLL_IN"

# DRYRUN: resolve + generate the PTP-plane configs only, touch nothing.
if [ "$DRYRUN" = 1 ]; then
  echo "## DRYRUN setup-pps role=$ROLE primary=$IFACE list='$(printf '%s ' $IFACES)'"
  rc=0
  if [ "$ROLE" = server ]; then
    FORCE=1 DRYRUN=1 bash "$SCRIPT_DIR/ts2phc_server.sh" "$IFLIST" "$GNSS" || rc=1
  fi
  pp=""; for i in $IFACES; do pp="$pp --iface $i"; done
  # shellcheck disable=SC2086
  DRYRUN=1 bash "$SCRIPT_DIR/ptp4l_role.sh" --role "$ROLE" $pp || rc=1
  [ $rc = 0 ] && echo "RESULT=PASS step=setup-pps role=$ROLE mode=dryrun" \
    || echo "RESULT=FAIL step=setup-pps role=$ROLE mode=dryrun"
  exit $rc
fi

# A clock switch while cuBB is running is unsafe. Check executable names, not
# arguments, to avoid matching this script's own command line.
if ps -eo state=,comm= | awk '$1 !~ /^Z/ &&
    ($2 ~ /^cuphycontrol/ || $2=="test_mac" || $2=="cumac_cp" ||
     $2=="ru_emulator") {found=1} END {exit !found}'; then
  echo "RESULT=FAIL reason=cubb-process-running"
  exit 1
fi

# SyncE tracking needs the NIC0 SyncE controller; check before changing anything.
if [ "$ROLE" = client ] && [ "$WITH_SYNCE" = 1 ]; then
  pps_iface_synce_capable "$IFACE"
  case $? in
    0) ;;
    1) echo "RESULT=FAIL reason=primary-nic-synce-absent iface=$IFACE"
       echo "SyncE tracking needs the client's NIC0 as the primary --iface"; exit 2 ;;
    *) echo "RESULT=FAIL reason=primary-nic-synce-unknown iface=$IFACE (needs mlxreg and a PCI netdev)"; exit 2 ;;
  esac
fi

# ---- step runner (fail-fast) --------------------------------------------------
DONE=""
run_step() {
  local name="$1"; shift
  echo
  echo "==================================================================="
  echo "## STEP: $name   (role=$ROLE)"
  echo "==================================================================="
  if "$@"; then
    echo ">>> OK: $name"
    DONE="$DONE $name"
  else
    local rc=$?
    echo ">>> FAILED (rc=$rc): $name"
    echo
    echo "RESULT=FAIL step=setup-pps role=$ROLE failed=$name"
    echo "completed:$DONE"
    exit "$rc"
  fi
}

# ---- step implementations -----------------------------------------------------
# Clean start: every timing service of both roles and modes stopped and disabled
# (stop_all.sh), perouts disarmed, and the other role's DPLL profile reset. This
# role's DPLL profile is kept; a server re-run also keeps a locked PLLB
# (dpll_common_path.sh), a client re-run relocks to its re-armed NIC 1PPS.
# SyncE left from an earlier run is removed; --with-synce re-adds it.
step_stop_all() {
  local out
  bash "$SCRIPT_DIR/stop_all.sh" --keep-dpll "$ROLE" || return 1
  if [ -e /etc/systemd/system/phc2sys-lls-c1-nics.service ]; then
    rm -f /etc/systemd/system/phc2sys-lls-c1-nics.service
    systemctl daemon-reload
    echo "  phc2sys-lls-c1-nics.service removed (legacy only)"
  fi
  out=$(bash "$SCRIPT_DIR/synce_role.sh" --uninstall) || { echo "$out"; return 1; }
  grep -v '^RESULT=' <<<"$out" || true
}

step_packages() {
  NEEDRESTART_MODE=l DEBIAN_FRONTEND=noninteractive apt-get install -y \
    i2c-tools linuxptp busybox || return 1
  [ "$ROLE" = server ] || return 0
  pps_install_ubxtool
}

# Every board CX8 must run in real-time-clock mode (one PHC per ASIC, shared by
# its PFs). Otherwise the client DPLL drops the NIC 1PPS into holdover once ptp4l
# steers the PHC, and the per-PF PHCs can fill the 16-entry kernel PPS table
# before the GP52 driver loads. The setting lives in NIC flash and applies only
# after a reboot, so a missing one is set here and the run stops.
step_nic_clock_mode() {
  local i bdf mode pending="" unknown=0
  for i in $(pps_detect_nics); do
    bdf=$(basename "$(readlink -f "/sys/class/net/$i/device")")
    if ! mode=$(pps_nic_rtc_mode "$bdf"); then
      echo "  $bdf ($i): REAL_TIME_CLOCK_ENABLE unreadable (mlxconfig missing?)"; unknown=1; continue
    fi
    echo "  $bdf ($i): REAL_TIME_CLOCK_ENABLE current=${mode% *} next_boot=${mode#* }"
    [ "${mode% *}" = True ] && continue
    if [ "${mode#* }" != True ]; then
      mlxconfig -y -d "$bdf" set REAL_TIME_CLOCK_ENABLE=1 >/dev/null || {
        echo "RESULT=FAIL reason=mlxconfig-set-failed bdf=$bdf"; return 1; }
      echo "  $bdf: set REAL_TIME_CLOCK_ENABLE=1 (applies at the next reboot)"
    fi
    pending="$pending $bdf"
  done
  if [ "$unknown" != 0 ]; then
    echo "RESULT=FAIL reason=nic-clock-mode-unverified (REAL_TIME_CLOCK_ENABLE=1 is required; install mlxconfig / check the NIC)"
    return 1
  fi
  [ -z "$pending" ] && return 0
  echo "RESULT=FAIL reason=nic-clock-mode-needs-reboot nics='${pending# }'"
  echo "REAL_TIME_CLOCK_ENABLE=1 is stored in NIC flash; it takes effect at the next reboot."
  echo "Reboot the node (sudo reboot; a warm reboot is enough), then re-run this command."
  return 1
}

# The GP52/GP72 driver is installed and loaded outside these scripts; it must be
# loaded before the DPLL and chrony steps read its GP52 1PPS events.
step_driver_check() {
  local P=/sys/module/th500_gp52_gp72_pps/parameters
  if [ ! -r "$P/events" ]; then
    echo "RESULT=FAIL reason=gp52-driver-not-loaded"
    echo "Install and load the TH500 GP52/GP72 PPS kernel driver (th500_gp52_gp72_pps)"
    echo "first; it is provided separately and is not managed by these scripts."
    return 1
  fi
  echo "driver loaded; events=$(cat "$P/events")"
  [ "$DRV_PARAMS" = 1 ] || { echo "latency parameters untouched (--no-driver-params)"; return 0; }
  step_driver_params
}

# Latency parameters: a value already in the modprobe conf (node calibration)
# is kept; a missing one gets its default. The module reads them at load, so it
# is reloaded when the loaded values differ (chrony is stopped by stop-all).
step_driver_params() {
  local P=/sys/module/th500_gp52_gp72_pps/parameters
  local conf=/etc/modprobe.d/th500_gp52_gp72_pps.conf unit=th500-gp52-gp72-pps.service
  local kv k v add="" want="" have="" opts
  opts=$(grep -h '^options th500_gp52_gp72_pps ' "$conf" 2>/dev/null | tr '\n' ' ')
  for kv in $DRV_LATENCY_DEFAULTS; do
    k=${kv%%=*}; v=$(grep -o "\b$k=-\?[0-9]\+" <<<"$opts" | tail -1)
    if [ -n "$v" ]; then v=${v#*=}; else v=${kv#*=}; add="$add $kv"; fi
    want="$want $k=$v"; have="$have $k=$(cat "$P/$k")"
  done
  if [ -n "$add" ]; then
    { echo "# TH500 GP52/GP72 latency defaults (ns), written by setup_pps.sh $(date -u +%F); refine with calibrate_gp52_gp72.sh."
      echo "options th500_gp52_gp72_pps${add}"; } >> "$conf" \
      || { echo "RESULT=FAIL reason=write-$conf"; return 1; }
    echo "  $conf: added${add}"
  else
    echo "  $conf: kept (node calibration)"
  fi
  [ "$have" = "$want" ] && { echo "  loaded:$have"; return 0; }
  if ! systemctl cat "$unit" >/dev/null 2>&1; then
    echo "RESULT=FAIL reason=driver-params-not-loaded loaded:$have conf:$want (reload th500_gp52_gp72_pps by hand or use --no-driver-params)"
    return 1
  fi
  systemctl restart "$unit" || return 1
  have=""
  for kv in $want; do have="$have ${kv%%=*}=$(cat "$P/${kv%%=*}")"; done
  [ "$have" = "$want" ] || { echo "  reload did not apply:$have (want$want)"; return 1; }
  echo "  module reloaded:$have"
}

step_dpll_common() {
  # A logger left from a previous comparator run changes the DPLL page every
  # second. Stop it before the first register write; the DPLL scripts also
  # take /run/dpll-i2c.lock.
  pps_stop_dpll_logger || return 1
  bash "$SCRIPT_DIR/dpll_common_path.sh" --role "$ROLE" --iface "$IFACE" --no-logger-resume
}
step_chrony()      { bash "$SCRIPT_DIR/chrony_gp52.sh"; }
step_dpll_server() { bash "$SCRIPT_DIR/dpll_lls_c1_server.sh"; }
# ts2phc disciplines every fronthaul NIC (one instance, one section per NIC);
# ptp4l spans them in a single instance (boundary_clock_jbod when >1).
# --role server is explicit and the old clock writers are stopped: a former
# client's clientOnly 1 in /etc/ptp.conf is replaced by the ptp4l step.
step_ts2phc()      { FORCE=1 bash "$SCRIPT_DIR/ts2phc_server.sh" "$IFLIST" "$GNSS"; }
step_ptp4l()       {
  local pp="" i
  for i in $IFACES; do pp="$pp --iface $i"; done
  # shellcheck disable=SC2086
  bash "$SCRIPT_DIR/ptp4l_role.sh" --role "$ROLE" $pp
}

# ptp4l can step the client NIC PHC. PLLB and chrony follow that 1PPS, so a
# SLAVE port state is not yet a recovered timing chain.
step_client_settle() {
  (
    pps_dpll_lock || exit 1
    B=1 A=0x69 TO=5
    trap 'timeout 5 i2cset -y "$B" "$A" 0xff 0x00 >/dev/null 2>&1 || true' EXIT
    dpll_rd() {
      timeout "$TO" i2cset -y "$B" "$A" 0xff "$1" >/dev/null || return 1
      timeout "$TO" i2cget -y "$B" "$A" "$2"
    }
    echo "## waiting up to 120 s for client PLLB to re-lock (0x44) after the PTP step"
    pB="" t0=$SECONDS
    while [ $((SECONDS - t0)) -lt 120 ]; do
      pB=$(dpll_rd 0x0b 0x06) || { echo "RESULT=FAIL reason=i2c"; exit 1; }
      [ "$pB" = 0x44 ] && break
      echo "  PLLB=$pB"
      sleep 2
    done
    [ "$pB" = 0x44 ] || { echo "RESULT=FAIL reason=client-PLLB-not-locked status=${pB:-missing}"; exit 1; }

    P=/sys/module/th500_gp52_gp72_pps/parameters
    [ -r "$P/events" ] || { echo "RESULT=FAIL reason=gp52-events-unreadable"; exit 1; }
    e0=$(cat "$P/events")
    sleep 10
    e1=$(cat "$P/events")
    echo "GP52 events in 10 s after PTP: $((e1 - e0))"
    [ $((e1 - e0)) -ge 8 ] || { echo "RESULT=FAIL reason=gp52-not-counting-after-ptp"; exit 1; }

    leap="" ok=0
    echo "## waiting up to 60 s for chrony to select GP52 and report a synchronized system clock"
    for (( i=0; i<12; i++ )); do
      leap=$(chronyc tracking 2>/dev/null | awk -F: '/Leap status/{gsub(/^[[:space:]]+/,"",$2); print $2; exit}')
      case "$leap" in
        Normal|"Insert second"|"Delete second")
          chronyc -n sources 2>/dev/null | grep -q '^#\* *GP52' && { ok=1; break; } ;;
      esac
      sleep 5
    done
    [ "$ok" = 1 ] || { echo "RESULT=FAIL reason=chrony-not-relocked-on-GP52 leap=${leap:-unknown}"; exit 1; }
    # PLLB may have lost lock during the GP52 and chrony waits.
    pB=$(dpll_rd 0x0b 0x06) || { echo "RESULT=FAIL reason=i2c"; exit 1; }
    [ "$pB" = 0x44 ] || { echo "RESULT=FAIL reason=client-PLLB-lost-lock status=$pB"; exit 1; }
    echo "client settle: PLLB=$pB GP52=$((e1 - e0))/10s leap=$leap chrony=GP52"
  )
}
step_synce_server() {
  local pp="" i
  for i in $IFACES; do pp="$pp --iface $i"; done
  # shellcheck disable=SC2086
  bash "$SCRIPT_DIR/synce_role.sh" --role server $pp
}
step_synce_client() { bash "$SCRIPT_DIR/synce_role.sh" --role client --iface "$IFACE"; }
step_persist()     {
  local pp="" i
  for i in $IFACES; do pp="$pp --iface $i"; done
  # shellcheck disable=SC2086
  bash "$SCRIPT_DIR/lls_c1_boot.sh" install $pp
}

# Client: SMA cross-node phase; server: GP72 - GNSS (status.sh settled section).
install_comparator_logger() {
  install -m 0755 "$SCRIPT_DIR/dpll_comparator_logger.sh" /usr/local/sbin/dpll-comparator-logger
  cat > /etc/systemd/system/dpll-comparator-logger.service <<'U'
[Unit]
Description=DPLL PLLA/TDC 1PPS phase logger
After=th500-gp52-gp72-pps.service

[Service]
ExecStart=/usr/local/sbin/dpll-comparator-logger
Restart=on-failure
RestartSec=10

[Install]
WantedBy=multi-user.target
U
  systemctl daemon-reload
  systemctl enable dpll-comparator-logger.service >/dev/null 2>&1
  systemctl restart dpll-comparator-logger.service
  sleep 2
  systemctl is-active --quiet dpll-comparator-logger.service || {
    echo "dpll-comparator-logger.service not active"; return 1; }
}
step_comparator() { bash "$SCRIPT_DIR/comparator_setup.sh" && install_comparator_logger; }
step_gp72_comparator() { bash "$SCRIPT_DIR/gp72_comparator.sh" --setup && install_comparator_logger; }

# ---- orchestrate --------------------------------------------------------------
echo "LLS-C1 one-launch bring-up: role=$ROLE primary=$IFACE ifaces='$IFACES' gnss=$GNSS" \
     "synce=$WITH_SYNCE comparator=$WITH_COMP"

run_step nic-clock-mode      step_nic_clock_mode
run_step stop-all            step_stop_all
[ "$SKIP_PKG" = 1 ]    || run_step packages            step_packages
run_step gp52-driver         step_driver_check

if [ "$ROLE" = server ]; then
  run_step dpll-common-path   step_dpll_common
  run_step chrony-gp52        step_chrony
  run_step dpll-lls-c1-server step_dpll_server
  run_step ts2phc-server      step_ts2phc
  run_step ptp4l-server       step_ptp4l
  [ "$WITH_COMP" = 1 ]  && run_step gp72-comparator step_gp72_comparator
  [ "$WITH_SYNCE" = 1 ] && run_step synce-server step_synce_server
else
  # ptp4l steps the NIC PHC onto the server time first; the 1PPS perout is armed
  # (dpll-common-path) only afterwards, because a large PHC step under an armed
  # perout can stall the CX8 PPS output until a power cycle.
  run_step ptp4l-client       step_ptp4l
  run_step dpll-common-path   step_dpll_common
  run_step chrony-gp52        step_chrony
  run_step client-settle      step_client_settle
  [ "$WITH_COMP" = 1 ]  && run_step comparator   step_comparator
  [ "$WITH_SYNCE" = 1 ] && run_step synce-client step_synce_client
fi
[ "$PERSIST" = 1 ] && run_step boot-persist step_persist

echo pps > /etc/lls-c1-timing-mode 2>/dev/null || true
echo
echo "RESULT=PASS step=setup-pps role=$ROLE mode=pps"
echo "completed:$DONE"
[ "$ROLE" = server ] && echo \
  "Note: the 0.1 mHz PLLB loop keeps settling for ~26 min (first-order) to 1-2 h; lock != settled."
pps_print_hint pps "$ROLE" "$IFLIST" "$WITH_SYNCE" "$WITH_COMP"
exit 0
