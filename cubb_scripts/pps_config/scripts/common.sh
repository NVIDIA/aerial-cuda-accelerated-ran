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

# Shared helpers for the LLS-C1 PPS scripts. Source this file; do not execute it.

# Stop and disable a clock writer. $1 is the systemd unit, $2 the process name
# (default: the unit name). A missing unit is success. A unit that stays active,
# or a process that survives SIGTERM, is failure: the caller must not start a
# second writer of the same clock.
pps_require_stopped() {
  local unit=$1
  local proc=${2:-$1}
  local state
  state=$(systemctl show "$unit" -p LoadState --value 2>/dev/null || true)
  if [ -n "$state" ] && [ "$state" != "not-found" ]; then
    if ! systemctl disable --now "$unit" >/dev/null 2>&1; then
      echo "RESULT=FAIL reason=stop-disable-$unit" >&2
      return 1
    fi
    if systemctl is-active --quiet "$unit"; then
      echo "RESULT=FAIL reason=still-active-$unit" >&2
      return 1
    fi
  fi
  if pgrep -x "$proc" >/dev/null 2>&1; then
    pkill -TERM -x "$proc" >/dev/null 2>&1 || true
    sleep 1
    if pgrep -x "$proc" >/dev/null 2>&1; then
      echo "RESULT=FAIL reason=still-running-$proc" >&2
      return 1
    fi
  fi
  echo "$unit: stopped"
}

# PPS mode has one writer of CLOCK_REALTIME: chronyd on GP52. Long tests that
# use system time as their reference call this and abort when another writer
# (phc2sys, a manual chrony stop) changes it under them. Prints the reason.
# phc2sys writes CLOCK_REALTIME when named, by default (no -c), with -a -r, or
# possibly via -f CONF. The legacy secondary-NIC phc2sys (-s IF -c IF...) does not.
pps_sys_writer_ok() {
  local l t a r c f
  local -a tok
  pgrep -x chronyd >/dev/null 2>&1 || { echo "chronyd-not-running"; return 1; }
  while read -r l; do
    [ -n "$l" ] || continue
    read -ra tok <<< "${l#* }"
    a=0 r=0 c=0 f=0
    for t in "${tok[@]}"; do
      case "$t" in
        *CLOCK_REALTIME*) c=2 ;;
        -c*) [ "$c" = 2 ] || c=1 ;;
        -f*) f=1 ;;
        -a) a=1 ;;
        -r|-rr) r=1 ;;
      esac
    done
    if [ "$c" = 2 ] || { [ "$a" = 1 ] && [ "$r" = 1 ]; } || [ "$f" = 1 ] || { [ "$c" = 0 ] && [ "$a" = 0 ]; }; then
      echo "phc2sys-writing-CLOCK_REALTIME"; return 1
    fi
  done < <(pgrep -a -x phc2sys 2>/dev/null)
  return 0
}

# The comparator logger retargets the DPLL page once a second. Stop it, but do
# not disable it: a later comparator step may enable it again.
pps_stop_dpll_logger() {
  local state
  state=$(systemctl show dpll-comparator-logger.service -p LoadState --value 2>/dev/null || true)
  if [ -n "$state" ] && [ "$state" != "not-found" ]; then
    if ! systemctl stop dpll-comparator-logger.service >/dev/null 2>&1; then
      echo "RESULT=FAIL reason=stop-comparator-logger" >&2
      return 1
    fi
    if systemctl is-active --quiet dpll-comparator-logger.service; then
      echo "RESULT=FAIL reason=comparator-logger-still-active" >&2
      return 1
    fi
  fi
  # The bracket keeps this pgrep/pkill from matching its own command line.
  if pgrep -f '[d]pll_comparator_logger\.sh' >/dev/null 2>&1; then
    pkill -TERM -f '[d]pll_comparator_logger\.sh' >/dev/null 2>&1 || true
    sleep 1
    if pgrep -f '[d]pll_comparator_logger\.sh' >/dev/null 2>&1; then
      echo "RESULT=FAIL reason=comparator-logger-still-running" >&2
      return 1
    fi
  fi
}

# Start the logger service again after a script stopped it, if it is enabled.
# Returns 1 (with a warning) when the start fails.
pps_resume_dpll_logger() {
  systemctl is-enabled --quiet dpll-comparator-logger.service 2>/dev/null || return 0
  systemctl start dpll-comparator-logger.service >/dev/null 2>&1 && return 0
  echo "WARN: dpll-comparator-logger did not start again (systemctl start dpll-comparator-logger)" >&2
  return 1
}

# Hold /run/dpll-i2c.lock for the rest of this process. The logger uses the
# same file, so every DPLL register script must call this before i2cget/i2cset.
pps_dpll_lock() {
  pps_stop_dpll_logger || return 1
  exec 9>/run/dpll-i2c.lock || {
    echo "RESULT=FAIL reason=dpll-i2c-lock-open" >&2
    return 1
  }
  if ! flock -w 10 9; then
    echo "RESULT=FAIL reason=dpll-i2c-lock-held" >&2
    return 1
  fi
}

# Every DPLL loop-configuration write calls this: the stamp's mtime is the last
# DPLL write (status.sh settled section). Lock-only and read-only sessions, and
# the TDC tap writes of a comparator reading (pps_tdc_restore, tdc_ns, the
# logger), which only route the phase comparator, leave it alone.
pps_dpll_mark_write() { touch /run/lls-c1-dpll-write.stamp 2>/dev/null || true; }

# Restore the DPLL TDC tap registers 0x0a:0xb3/0xb4/0xbd to $1 $2 $3 (caller
# holds the DPLL lock; uses the caller's B, A). After a successful page select
# each write is attempted; any failure prints the values still to restore.
pps_tdc_restore() {
  local e=0
  if timeout 5 i2cset -y "$B" "$A" 0xff 0x0a >/dev/null 2>&1; then
    timeout 5 i2cset -y "$B" "$A" 0xb3 "$1" >/dev/null 2>&1 || e=1
    timeout 5 i2cset -y "$B" "$A" 0xb4 "$2" >/dev/null 2>&1 || e=1
    timeout 5 i2cset -y "$B" "$A" 0xbd "$3" >/dev/null 2>&1 || e=1
  else e=1; fi
  [ $e = 0 ] || echo "WARN: TDC registers not restored: restore 0x0a:0xb3=$1 0xb4=$2 0xbd=$3" >&2
  return $e
}

# Install ubxtool (u-blox receiver control and status). It
# ships in the gpsd package, but gpsd must never own the receiver: ts2phc reads
# its NMEA. The gpsd units are masked and its udev hotplug rule shadowed before
# the package can start them; both stay in place while the package is installed.
pps_install_ubxtool() {
  [ -e /etc/udev/rules.d/60-gpsd.rules ] || : > /etc/udev/rules.d/60-gpsd.rules || return 1
  udevadm control --reload 2>/dev/null || true
  systemctl mask gpsd.service gpsd.socket gpsdctl@.service >/dev/null 2>&1 || return 1
  NEEDRESTART_MODE=l DEBIAN_FRONTEND=noninteractive apt-get install -y gpsd python3-gps || return 1
  command -v ubxtool >/dev/null || { echo "RESULT=FAIL reason=ubxtool-missing-after-gpsd-install"; return 1; }
  ! systemctl is-active --quiet gpsd.service gpsd.socket \
    || { echo "RESULT=FAIL reason=gpsd-active (it would take the GNSS serial port)"; return 1; }
}

# PLLB loop profiles on page 0x0B of the SiT95316: register list, factory 20 mHz
# baseline, and the two LLS-C1 GNSS targets (SiTime LLC1 GNSS init sequence).
#   0.1m  0.1 mHz loop, fast-hop re-lock on (0x47=0x87). Default.
#   1m    1 mHz loop, fast-hop re-lock off (0x47=0x85); SiTime's GNSS recommendation.
# With either profile, a relock after holdover leaves a 0.2-2 ppb frequency error
# that the loop does not remove; the phase walks to the PLLB phase loss-of-lock
# limit (~250-300 ns), PLLB re-acquires with a phase step, and the cycle repeats
# until one re-acquisition lands close enough (README §7).
PLLB_REGS="0x10 0x11 0x12 0x13 0x14 0x15 0x19 0x23 0x26 0x2b 0x2c 0x2e 0x37 0x47 0x4d 0x4f 0x57 0x58 0x6f 0x7f"
PLLB_BASE=" 0x86 0x2c 0xa7 0x86 0x2c 0x63 0x7a 0x13 0xe8 0x32 0x51 0xa6 0x00 0x87 0x02 0x37 0x40 0x00 0x06 0x40"
PLLB_1M=" 0xaa 0x4c 0x8a 0xaa 0x4c 0xa7 0x7a 0x10 0xe8 0x32 0x51 0xb5 0x00 0x85 0x02 0x2f 0x40 0x00 0x06 0x40"
PLLB_01M=" 0x8d 0x6f 0x6d 0x8d 0x6f 0x8a 0x7a 0x10 0xe8 0x32 0x51 0xb6 0x00 0x87 0x02 0x2f 0x40 0x00 0x06 0x40"
# Print the profile name (base, 1m, 0.1m) for a page 0x0B readback, else "unknown".
pps_pllb_profile_name() {
  case "$1" in
    "$PLLB_BASE") echo base ;; "$PLLB_1M") echo 1m ;; "$PLLB_01M") echo 0.1m ;; *) echo unknown ;;
  esac
}

# Resolve an interface to its PTP hardware clock index (the N in /dev/ptpN).
# Prints N on success; returns non-zero when the interface has no PHC. Every
# multi-NIC script resolves the PHC per interface this way instead of assuming a
# fixed /dev/ptp number: the index depends on probe order and on the NIC's
# clock mode (each PF gets its own PHC unless REAL_TIME_CLOCK_ENABLE is set), so
# it is not stable across boots or platforms.
pps_iface_phc() {
  local ifc=$1 phc
  phc=$(ethtool -T "$ifc" 2>/dev/null | awk '/PTP Hardware Clock:/{print $4; exit}')
  case "$phc" in
    ''|none) return 1 ;;
    *) printf '%s\n' "$phc" ;;
  esac
}

# Print PHC(iface $1) - PHC(iface $2) in ns: the tightest of 20 bracketed reads
# of both dynamic POSIX clocks. Returns non-zero when either has no PHC.
pps_phc_diff_ns() {
  local a b
  a=$(pps_iface_phc "$1") && b=$(pps_iface_phc "$2") || return 1
  python3 - "$a" "$b" <<'PY'
import os, sys, time
fa, fb = (os.open(f"/dev/ptp{n}", os.O_RDONLY) for n in sys.argv[1:3])
ca, cb = (((~fd) << 3) | 3 for fd in (fa, fb))
best = None
for _ in range(20):
    t0 = time.clock_gettime_ns(ca); tb = time.clock_gettime_ns(cb); t1 = time.clock_gettime_ns(ca)
    if best is None or t1 - t0 < best[0]:
        best = (t1 - t0, (t0 + t1) // 2 - tb)
print(best[1])
PY
}

# Print "RESIDUAL_NS SECONDS" for CLOCK_REALTIME - PHC(iface $1): the whole-second
# part (-TAI-UTC, -37 s, since the PHC runs TAI) and the sub-second residual.
# Uses the driver-bracketed PTP_SYS_OFFSET_EXTENDED read (~0.5 us window vs ~1.9 us
# for two clock_gettime syscalls; PRECISE needs PCIe PTM, absent on this board) and
# prints the median of 9 best-of-25 rounds: one read scatters ~±16 ns (32 ns
# system-counter steps), the median repeats within a few ns. Returns non-zero when
# there is no PHC.
# The midpoint assumes a symmetric PCIe read. On MGX one more PCIe switch (NIC1/
# NIC2) adds ~224 ns to the window but moves the midpoint < 35 ns, so no read
# bias is subtracted.
pps_sys_phc_diff_ns() {
  local p
  p=$(pps_iface_phc "$1") || return 1
  python3 - "$p" <<'PY'
import fcntl, os, struct, sys, time
fd = os.open(f"/dev/ptp{sys.argv[1]}", os.O_RDWR)
N = 25
size = 16 + N * 3 * 16                                   # struct ptp_sys_offset_extended
REQ = (3 << 30) | (size << 16) | (ord('=') << 8) | 9     # PTP_SYS_OFFSET_EXTENDED
rounds = []
for _ in range(9):
    buf = bytearray(size)
    struct.pack_into('I', buf, 0, N)
    fcntl.ioctl(fd, REQ, buf)
    best = None
    for i in range(N):
        s0, n0, _, sp, np_, _, s1, n1, _ = struct.unpack_from('qIIqIIqII', buf, 16 + i * 48)
        t0, tp, t1 = s0 * 10**9 + n0, sp * 10**9 + np_, s1 * 10**9 + n1
        if best is None or t1 - t0 < best[0]:
            best = (t1 - t0, (t0 + t1) // 2 - tp)
    rounds.append(best[1])
    time.sleep(0.05)
d = sorted(rounds)[len(rounds) // 2]
s = round(d / 1e9)
print(d - s * 10**9, s)
PY
}

# Map an interface to the board-DPLL (SiT95316) input wired to its NIC's 1PPS
# output (MGX ARC-Pro): NIC0 (0002:03) -> IN0_N, NIC1 (0002:09) -> IN0_P,
# NIC2 (0002:0a) -> IN1_N. Prints "NICn INx_y"; returns non-zero for an
# interface on any other device, which has no back-path into the DPLL.
pps_iface_dpll_input() {
  local bdf
  bdf=$(basename "$(readlink -f "/sys/class/net/$1/device" 2>/dev/null)" 2>/dev/null)
  case "${bdf%:*.*}" in
    "${PPS_NIC_BUS[0]}") echo "NIC0 IN0_N" ;;
    "${PPS_NIC_BUS[1]}") echo "NIC1 IN0_P" ;;
    "${PPS_NIC_BUS[2]}") echo "NIC2 IN1_N" ;;
    *) return 1 ;;
  esac
}

# PCI domain:bus of the board CX8s (MGX ARC-Pro), indexed by NIC number. Only
# these NICs have a 1PPS path to and from the board DPLL.
PPS_NIC_BUS=(0002:03 0002:09 0002:0a)

# Print the fronthaul port to use on board NIC $1 (0..2): its lowest-numbered
# PF with carrier, else its lowest-numbered PF. An admin-down port reports no
# carrier, so on a freshly booted node (SFP ports admin-down) this is PF .0.
# Returns 1 when that NIC is absent or has no bound netdev.
pps_nic_port() {
  local bus=${PPS_NIC_BUS[$1]:-} n first=""
  [ -n "$bus" ] || return 1
  for n in /sys/bus/pci/devices/"$bus":00.*/net/*; do
    [ -e "$n" ] || continue
    [ -n "$first" ] || first=${n##*/}
    [ "$(cat "$n/carrier" 2>/dev/null)" = 1 ] && { printf '%s\n' "${n##*/}"; return 0; }
  done
  [ -n "$first" ] || return 1
  printf '%s\n' "$first"
}

# Print one fronthaul port per detected board NIC, NIC0 first (N = 1..3 lines).
pps_detect_nics() {
  local i
  for i in "${!PPS_NIC_BUS[@]}"; do pps_nic_port "$i" || true; done
}

# Print the default interface list for a role.
#   server: one port on every detected NIC (ts2phc / ptp4l / SyncE drive them all)
#   client: aerial00 (NIC0), else NIC0's detected port
pps_default_iflist() {
  local l
  if [ "$1" = server ]; then
    l=$(pps_detect_nics | tr '\n' ' ')
  elif [ -e /sys/class/net/aerial00 ]; then
    l=aerial00
  else
    l=$(pps_nic_port 0 || true)
  fi
  l=${l% }
  printf '%s\n' "${l:-aerial00}"
}

# Print "CURRENT NEXT_BOOT" of the CX8 firmware clock mode (mlxconfig
# REAL_TIME_CLOCK_ENABLE) for PCI function $1, each True or False. Returns
# non-zero when it cannot be read (no mlxconfig, no device).
# The value lives in NIC flash; a change applies only after a reboot.
pps_nic_rtc_mode() {
  local v
  command -v mlxconfig >/dev/null || return 1
  v=$(timeout 30 mlxconfig -d "$1" -e q REAL_TIME_CLOCK_ENABLE 2>/dev/null |
      awk '/REAL_TIME_CLOCK_ENABLE/{c=$(NF-1); n=$NF; sub(/\(.*/,"",c); sub(/\(.*/,"",n); print c, n; exit}')
  [ -n "$v" ] || return 1
  printf '%s\n' "$v"
}

# Report whether an interface's CX8 has a SyncE controller, i.e. can track a
# SyncE input (the SyncE quality register MSECQ is readable). On MGX ARC-Pro only
# NIC0 has one; NIC1/NIC2 refuse the register. Returns 0 yes, 1 no, 2 unknown
# (no mlxreg, no PCI device).
pps_iface_synce_capable() {
  local bdf
  bdf=$(basename "$(readlink -f "/sys/class/net/$1/device" 2>/dev/null)" 2>/dev/null)
  [ -n "$bdf" ] && command -v mlxreg >/dev/null || return 2
  timeout 30 mlxreg -d "$bdf" --reg_name MSECQ --get >/dev/null 2>&1 || return 1
}

# Print how to check status and time error after a setup run.
# Usage: pps_print_hint MODE(pps|legacy) ROLE(server|client) "IFACES" SYNCE(0|1) [COMPARATOR(0|1)]
pps_print_hint() {
  local mode=$1 role=$2 ifaces=$3 synce=$4 comp=${5:-0} dir prim sec="" i
  dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
  prim=${ifaces%% *}
  for i in ${ifaces#"$prim"}; do sec="${sec:+$sec }$i"; done
  echo
  echo "==================================================================="
  echo "## HINT: check status / time error ($mode $role, ifaces: $ifaces)"
  echo "==================================================================="
  echo "  All-in-one (services, clocks, per-servo time error and jitter with OK/WARN):"
  echo "    sudo $dir/status.sh"
  echo "  Live checks (healthy settled values):"
  case "$mode:$role" in
    pps:server)
      echo "    sudo journalctl -fu ts2phc-lls-c1 -o cat    # '/dev/ptpN offset X': |X| < 100 ns on every NIC"
      echo "    sudo chronyc sources                        # GP52 line starts '#*' (selected)"
      echo "    sudo chronyc tracking                       # System time <= 100 ns"
      echo "    sudo phc_ctl $prim cmp 2>/dev/null       # CLOCK_REALTIME - GNSS (PHC): -37 s (TAI-UTC) + <= 300 ns (PCIe read)"
      echo "    sudo pmc -u -b 0 -d 24 'GET PORT_DATA_SET'  # portState MASTER on every port"
      [ "$comp" = 1 ] && \
      echo "    sudo $dir/gp72_comparator.sh --measure 600  # GP72 - GNSS 1PPS for 10 min; watch its std-dev / p2p" ;;
    pps:client)
      echo "    sudo journalctl -fu ptp4l -o cat            # 'rms R max M': R < 100 ns (lone max spikes = read jitter)"
      echo "    sudo pmc -u -b 0 -d 24 'GET TIME_STATUS_NP' # master_offset < 100 ns, gmPresent true"
      echo "    sudo chronyc sources                        # GP52 line starts '#*' (selected)"
      echo "    sudo chronyc tracking                       # System time <= 100 ns"
      echo "    sudo phc_ctl $prim cmp 2>/dev/null       # CLOCK_REALTIME - GNSS (PHC via PTP): -37 s (TAI-UTC) + <= 300 ns (PCIe read)"
      [ "$comp" = 1 ] && \
      echo "    sudo $dir/analyze_comparator.sh             # server-client 1PPS phase (SMA comparator); watch its std-dev / p2p" ;;
    legacy:server)
      echo "    sudo journalctl -fu phc2sys -o cat          # 'CLOCK_REALTIME rms R max M': R <= 100 ns"
      [ -n "$sec" ] && \
      echo "    sudo journalctl -fu phc2sys-lls-c1-nics -o cat # per NIC ($sec): rms < 100 ns"
      echo "    sudo pmc -u -b 0 -d 24 'GET PORT_DATA_SET'  # portState MASTER on every port"
      echo "    (time is the free-running PHC seeded from CLOCK_TAI; it is not GNSS-traceable)" ;;
    legacy:client)
      echo "    sudo journalctl -fu ptp4l -o cat            # 'rms R max M': R < 100 ns (lone max spikes = read jitter)"
      echo "    sudo pmc -u -b 0 -d 24 'GET TIME_STATUS_NP' # master_offset < 100 ns, gmPresent true"
      echo "    sudo journalctl -fu phc2sys -o cat          # 'CLOCK_REALTIME rms R max M': R <= 100 ns" ;;
  esac
  if [ "$synce" = 1 ]; then
    if [ "$role" = server ]; then
      echo "    sudo python3 /usr/local/lib/lls-c1-esmc/esmc_server.py --status # ql=PRC (EEC1 = DPLL not GNSS-locked)"
      echo "    sudo journalctl -fu lls-c1-esmc -o cat      # QL changes, send errors"
    else
      echo "    sudo docker exec synce cat /run/synced.log | grep 'is in' | tail -3 # TRACKING, frequency_diff a few ppb"
      echo "    (synced is not restarted after a reboot: sudo docker update --restart unless-stopped synce)"
    fi
  fi
  echo "  Switch / roll back:"
  if [ "$mode" = pps ]; then
    echo "    sudo $dir/setup_legacy.sh --role $role [--iface ...] [--with-synce]"
  else
    echo "    sudo $dir/setup_pps.sh --role $role [--iface ...] [--with-synce]   (server first, then client)"
  fi
  echo "    sudo $dir/stop_all.sh              # stop + disable every timing service"
  echo "    sudo $dir/uninstall_all.sh --yes   # remove everything these scripts installed"
}

# Normalise an interface list given as one argument (comma- and/or
# space-separated) into one interface per line, order preserved and de-duped.
# The FIRST element is the primary NIC (any board CX8): it alone closes the board-DPLL /
# GP52 / chrony loop and, on a client, tracks SyncE. Any further elements are secondary
# fronthaul links disciplined only on the PTP plane (ts2phc server / ptp4l
# client), with no board-DPLL or chrony role.
pps_iface_list() {
  local raw="$1" seen=" " ifc
  raw=${raw//,/ }
  for ifc in $raw; do
    [ -n "$ifc" ] || continue
    case "$seen" in *" $ifc "*) continue ;; esac
    seen="$seen$ifc "
    printf '%s\n' "$ifc"
  done
}
