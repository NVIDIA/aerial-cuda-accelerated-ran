#!/usr/bin/env bash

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

# setup_legacy.sh - switch LLS-C1 timing to the legacy path:
#   ptp4l -> NIC PHC ; phc2sys -> CLOCK_REALTIME  (disables GP52/chrony/ts2phc).
# Applies the change by default; pass --preflight for a read-only dry run that
# checks everything but touches no services or clocks. Run server first, then
# client. Without --with-synce this does not touch SiT95316 registers.
#
# --with-synce:
#   server: before ptp4l starts, the board DPLL is put on the GNSS server profile
#           (dpll_common_path.sh + dpll_lls_c1_server.sh) so every NIC transmits a
#           GNSS-traceable frequency; then synce_role.sh --role server sends ESMC (QL PRC while
#           locked) on every --iface NIC. Needs the GNSS antenna.
#   client: synced tracks SyncE on the primary NIC once legacy PTP is up. The
#           primary must be NIC0 (the only CX8 with a SyncE controller).
set -Eeuo pipefail

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=common.sh
. "$SCRIPT_DIR/common.sh"

role= iflist= apply=1 changed=0 need_phc_seed=0 with_synce=0
nics_unit=phc2sys-lls-c1-nics.service
usage() {
    cat <<EOF
usage: sudo $0 --role server|client [options]

Switch LLS-C1 timing to the legacy path: ptp4l -> NIC PHC, phc2sys ->
CLOCK_REALTIME (GP52/chrony/ts2phc disabled). Set up the server first, then
the client.

Options:
  --role server|client  node role (required)
  --iface IFLIST        fronthaul interface name(s), e.g. aerial00, eno3np0 or
                        eno11np0; repeatable and/or comma/space separated.
                          server: any number, first = primary (its PHC drives
                                  phc2sys -> CLOCK_REALTIME).
                                  Default: one port on every detected board NIC.
                          client: exactly one. Default: aerial00.
  --with-synce          server: put the DPLL on the GNSS profile and send ESMC
                                on every NIC (needs the GNSS antenna).
                        client: track SyncE (primary must be a NIC0 port).
  --preflight           read-only dry run: check everything, change nothing
  --apply               apply the change (default)
  -h, --help            show this help

Without --with-synce the SiT95316 DPLL registers are not touched.

Examples:
  sudo $0 --role server
  sudo $0 --role server --iface aerial00,eno3np0,eno11np0 --with-synce
  sudo $0 --role client --preflight
  sudo $0 --role client --iface eno3np0

Check afterwards: sudo $SCRIPT_DIR/status.sh
EOF
  exit "${1:-0}"
}
fail() { echo "RESULT=FAIL reason=$*" >&2; exit 1; }
on_exit() {
    local rc=$?
    if (( rc != 0 && changed )); then
        echo 'STOP: timing transition is incomplete; do not start cuBB.' >&2
        echo 'Inspect active AND enabled clock writers before any recovery.' >&2
    fi
}
trap on_exit EXIT

while (( $# )); do
    case "$1" in
        --role)  (( $# >= 2 )) || { echo "missing value for --role"; usage 2; }; role=$2; shift 2 ;;
        --iface) (( $# >= 2 )) || { echo "missing value for --iface"; usage 2; }; iflist="$iflist $2"; shift 2 ;;
        --apply) apply=1; shift ;;
        --with-synce) with_synce=1; shift ;;
        --preflight) apply=0; shift ;;
        -h|--help) usage 0 ;;
        *) echo "unknown arg: $1"; usage 2 ;;
    esac
done
case "$role" in
    server) client_only=0; server_only=1; want=MASTER ;;
    client) client_only=1; server_only=0; want=SLAVE ;;
    *) echo "RESULT=FAIL reason=bad-or-missing-role"; usage 2 ;;
esac

# Resolve the interface list (comma/space separated, de-duped, order kept). The
# first element is the primary NIC that drives phc2sys -> CLOCK_REALTIME; the
# rest are extra fronthaul links that ptp4l masters/slaves in the same instance.
if [[ -z ${iflist// /} ]]; then
    iflist=$(pps_default_iflist "$role")
    echo "detected board NICs: $(pps_detect_nics | tr '\n' ' ')-> default $role --iface: $iflist"
fi
mapfile -t ifaces < <(pps_iface_list "$iflist")
(( ${#ifaces[@]} >= 1 )) || fail empty-iface-list
for i in "${ifaces[@]}"; do
    [[ $i =~ ^[a-zA-Z0-9_.:-]+$ ]] || fail "invalid-iface=$i"
    [[ -e /sys/class/net/$i ]] || fail "no-such-iface=$i"
done
[[ $role == server ]] || (( ${#ifaces[@]} == 1 )) \
    || fail "client-takes-one-iface got='${ifaces[*]}' (pick one, e.g. --iface eno3np0)"
iface=${ifaces[0]}
(( EUID == 0 )) || fail run-as-root

phc=$(ethtool -T "$iface" 2>/dev/null |
    awk -F: '/PTP Hardware Clock:/{gsub(/[[:space:]]/,"",$2); print $2; exit}')
[[ $phc =~ ^[0-9]+$ ]] || fail "primary-iface-has-no-PHC=$iface"
# PPS mode may have armed the 1PPS perout on any board NIC (the client arms the
# one it follows), so every PHC with a perout pin is disarmed, not only the
# primary's.
perouts=()
for pin in /sys/class/ptp/ptp*/pins/mlx5_pps1; do
    [[ -e $pin ]] || continue
    period=${pin%/pins/*}/period
    [[ -r $pin && -w $pin && -w $period ]] || fail "perout-sysfs-inaccessible=$pin"
    state=$(<"$pin")
    [[ $state == '0 0' || $state == '2 0' ]] || fail "unexpected-pin=${pin%/pins/*}:$state"
    perouts+=("$pin")
done
(( ${#perouts[@]} )) || fail no-perout-pin-found
pin_before=$(for pin in "${perouts[@]}"; do
    d=${pin%/pins/*}; printf '%s=%s;' "${d##*/}" "$(<"$pin")"; done)
[[ -x /usr/sbin/ptp4l && -x /usr/sbin/phc2sys ]] || fail linuxptp-tools-missing
command -v pmc >/dev/null && command -v phc_ctl >/dev/null || fail linuxptp-tools-missing
command -v python3 >/dev/null || fail python3-missing
if (( with_synce )); then
    if [[ $role == client ]]; then
        command -v docker >/dev/null || fail docker-missing-for-synce
        synce_rc=0; pps_iface_synce_capable "$iface" || synce_rc=$?
        (( synce_rc != 1 )) || fail "primary-nic-has-no-synce-controller=$iface (SyncE tracking needs NIC0)"
    else
        command -v tcpdump >/dev/null || fail tcpdump-missing-for-synce
        command -v i2cget >/dev/null || fail i2c-tools-missing-for-synce
    fi
fi

# A clock switch while cuBB is running is unsafe. Check executable names, not
# arguments, to avoid matching this script's own command line.
if ps -eo state=,comm= | awk '$1 !~ /^Z/ &&
    ($2 ~ /^cuphycontrol/ || $2=="test_mac" || $2=="cumac_cp" ||
     $2=="ru_emulator") {found=1} END {exit !found}'; then
    fail cubb-process-running
fi
systemctl is-active --quiet systemd-timesyncd && fail timesyncd-also-active

# The kernel CLOCK_TAI offset must be the TAI-UTC leap offset (last entry of
# leap-seconds.list) so that the server PHC (on TAI, from ts2phc/GNSS)
# validates against CLOCK_TAI below. On a fresh boot - exactly what the README mandates before running this - the offset
# is 0 because nothing has set it yet (chrony drives UTC; phc2sys, which would
# set it, is not running). So set it here rather than failing. --preflight only
# reports it.
read_kernel_tai() {
    python3 - <<'PY'
import time
r0 = time.clock_gettime_ns(time.CLOCK_REALTIME)
t = time.clock_gettime_ns(time.CLOCK_TAI)
r1 = time.clock_gettime_ns(time.CLOCK_REALTIME)
print(round((t - (r0 + r1) // 2) / 1e9))
PY
}
set_kernel_tai() {
    python3 - "$1" <<'PY'
import ctypes, os, sys
class Timex(ctypes.Structure):
    _fields_ = [
        ("modes", ctypes.c_uint),
        ("offset", ctypes.c_long), ("freq", ctypes.c_long),
        ("maxerror", ctypes.c_long), ("esterror", ctypes.c_long),
        ("status", ctypes.c_int),
        ("constant", ctypes.c_long), ("precision", ctypes.c_long),
        ("tolerance", ctypes.c_long),
        ("time_sec", ctypes.c_long), ("time_usec", ctypes.c_long),
        ("tick", ctypes.c_long), ("ppsfreq", ctypes.c_long),
        ("jitter", ctypes.c_long),
        ("shift", ctypes.c_int),
        ("stabil", ctypes.c_long), ("jitcnt", ctypes.c_long),
        ("calcnt", ctypes.c_long), ("errcnt", ctypes.c_long),
        ("stbcnt", ctypes.c_long),
        ("tai", ctypes.c_int),
        ("pad", ctypes.c_int * 11),
    ]
ADJ_TAI = 0x0080
tx = Timex(); tx.modes = ADJ_TAI; tx.constant = int(sys.argv[1])
libc = ctypes.CDLL("libc.so.6", use_errno=True)
if libc.adjtimex(ctypes.byref(tx)) < 0:
    raise SystemExit("adjtimex failed: " + os.strerror(ctypes.get_errno()))
PY
}

leapfile=/usr/share/zoneinfo/leap-seconds.list
tai_utc=$(awk '!/^#/ && NF >= 2 {v=$2} END{print v}' "$leapfile" 2>/dev/null || true)
[[ $tai_utc =~ ^[0-9]+$ ]] || fail "no-TAI-UTC-in=$leapfile"
tai_off=$(read_kernel_tai)
if [[ $tai_off != "$tai_utc" ]]; then
    if (( apply )); then
        echo "## kernel TAI offset=$tai_off; setting to $tai_utc (TAI-UTC leap offset)"
        set_kernel_tai "$tai_utc" || fail cannot-set-kernel-TAI-offset
        tai_off=$(read_kernel_tai)
        [[ $tai_off == "$tai_utc" ]] || fail "kernel-TAI=$tai_off-after-set-expected-$tai_utc"
    else
        echo "## PREFLIGHT: kernel TAI offset=$tai_off; --apply would set it to $tai_utc"
    fi
fi

# PHC should already be on the TAI scale in a healthy PPS configuration.
# Refuse to seed a grandmaster PHC from an unverified system clock.
phc_tai_error_ns() {
    python3 - "$iface" <<'PY'
import re, subprocess, sys, time
t0 = time.clock_gettime_ns(time.CLOCK_TAI)
p = subprocess.run(["phc_ctl", sys.argv[1], "get"], capture_output=True, text=True)
t1 = time.clock_gettime_ns(time.CLOCK_TAI)
if p.returncode:
    raise SystemExit("phc_ctl get failed: " + p.stderr.strip())
m = re.search(r"clock time is\s+(\d+)(?:\.(\d+))?", p.stdout + p.stderr)
if not m:
    raise SystemExit("cannot parse phc_ctl get output")
frac = ((m.group(2) or "") + "000000000")[:9]
phc_ns = int(m.group(1)) * 10**9 + int(frac)
print(phc_ns - (t0 + t1) // 2)
PY
}

# Cold boot leaves the NIC PHC on UTC, TAI-UTC seconds behind CLOCK_TAI. Seed it
# from CLOCK_TAI on --apply, after the baseline check and after competing
# writers stop. A PHC already within 1 s is left alone.
if [[ $role == server ]]; then
    server_error=$(phc_tai_error_ns) || fail cannot-read-server-PHC
    if (( ${server_error#-} > 1000000000 )); then
        if (( apply )); then
            echo "## server PHC is ${server_error} ns from CLOCK_TAI; will seed from CLOCK_TAI after writers stop"
            need_phc_seed=1
        else
            echo "## PREFLIGHT: server PHC error ${server_error} ns; --apply would seed PHC from CLOCK_TAI"
        fi
    fi
fi

verify_system_clock_baseline() {
    local leap="" i ok=0
    if pgrep -x chronyd >/dev/null; then
        echo "## waiting up to 60 s for chrony to report a synchronized system clock"
        for (( i=0; i<12; i++ )); do
            leap=$(chronyc tracking 2>/dev/null | awk -F: '/Leap status/{gsub(/^[[:space:]]+/,"",$2); print $2; exit}')
            case "$leap" in
                Normal|"Insert second"|"Delete second") ok=1; break ;;
            esac
            sleep 5
        done
        (( ok )) || fail "system-clock-not-synchronized leap=${leap:-unknown}"
    fi
    # A year in range is not proof the clock was disciplined. The kernel keeps
    # STA_UNSYNC set until NTP or chrony clears it, including when chronyd is
    # not running. Refuse to copy that clock onto the grandmaster PHC.
    python3 - <<'PY' || fail system-clock-not-synchronized
import ctypes, os, sys
STA_UNSYNC = 0x0040
class Timex(ctypes.Structure):
    _fields_ = [
        ("modes", ctypes.c_uint),
        ("offset", ctypes.c_long), ("freq", ctypes.c_long),
        ("maxerror", ctypes.c_long), ("esterror", ctypes.c_long),
        ("status", ctypes.c_int),
        ("constant", ctypes.c_long), ("precision", ctypes.c_long),
        ("tolerance", ctypes.c_long),
        ("time_sec", ctypes.c_long), ("time_usec", ctypes.c_long),
        ("tick", ctypes.c_long), ("ppsfreq", ctypes.c_long),
        ("jitter", ctypes.c_long),
        ("shift", ctypes.c_int),
        ("stabil", ctypes.c_long), ("jitcnt", ctypes.c_long),
        ("calcnt", ctypes.c_long), ("errcnt", ctypes.c_long),
        ("stbcnt", ctypes.c_long),
        ("tai", ctypes.c_int),
        ("pad", ctypes.c_int * 11),
    ]
tx = Timex()
libc = ctypes.CDLL("libc.so.6", use_errno=True)
if libc.adjtimex(ctypes.byref(tx)) < 0:
    raise SystemExit("adjtimex failed: " + os.strerror(ctypes.get_errno()))
sys.exit(0 if (tx.status & STA_UNSYNC) == 0 else 1)
PY
    python3 - <<'PY' || fail system-clock-baseline-out-of-range
import sys, time
now = time.time()
sys.exit(0 if 1767225600 <= now <= 2051222400 else 1)
PY
}

seed_server_phc() {
    python3 - "$iface" <<'PY' || fail phc-seed-failed
import subprocess, sys, time
tai = time.clock_gettime(time.CLOCK_TAI)
p = subprocess.run(["phc_ctl", sys.argv[1], "set", f"{tai:.9f}"],
                   capture_output=True, text=True)
if p.returncode:
    raise SystemExit(p.stderr.strip() or p.stdout.strip() or "phc_ctl set failed")
PY
    server_error=$(phc_tai_error_ns) || fail cannot-read-server-PHC
    (( ${server_error#-} <= 1000000000 )) ||
        fail "server-PHC-not-on-TAI-scale-error-ns=$server_error"
    echo "PHC_SEED=PASS error_ns=$server_error"
}

# Confirm the UTC baseline while chronyd can still report it, before either
# mode reports success. The seed itself runs only after writers have stopped.
if (( need_phc_seed )); then
    verify_system_clock_baseline
fi

echo "PREFLIGHT=PASS role=$role iface=$iface PHC=/dev/ptp$phc pins=$pin_before kernel_TAI=$tai_off synce=$with_synce"
if (( ! apply )); then
    echo 'RESULT=PASS mode=read-only-preflight (no services or clocks changed)'
    exit 0
fi

# There is no automatic rollback after a clock step: re-enabling the old writer
# alongside the new one would be more dangerous than stopping for inspection.
changed=1
echo 'TRANSITION=STARTED; maintenance window required; no automatic rollback'
# Clean start: every timing service of both roles and modes stopped and disabled,
# perouts disarmed, DPLL role profiles reset. A SyncE server keeps the DPLL GNSS
# profile it is about to re-apply.
keep=()
[[ $role == server ]] && (( with_synce )) && keep+=(--keep-dpll server)
bash "$SCRIPT_DIR/stop_all.sh" ${keep[@]+"${keep[@]}"} || fail stop-all
rm -f /etc/systemd/system/$nics_unit
# SyncE from an earlier run is removed; --with-synce re-adds it once legacy PTP is up.
out=$(bash "$SCRIPT_DIR/synce_role.sh" --uninstall) || fail remove-synce
grep -v '^RESULT=' <<<"$out" || true
! pgrep -x chronyd >/dev/null || fail chronyd-process-remains
! pgrep -x ts2phc >/dev/null || fail ts2phc-process-remains
! pgrep -x phc2sys >/dev/null || fail phc2sys-process-remains

if (( need_phc_seed )); then
    echo "## seeding server PHC from CLOCK_TAI"
    seed_server_phc
fi
# The server PHC free-runs on the NIC oscillator (the board DPLL's frequency).
# A frequency adjustment left by the last servo (ts2phc in PPS mode: up to a few
# ppb) would otherwise stay and drift legacy time by microseconds per hour.
if [[ $role == server ]]; then
    phc_ctl "$iface" freq 0 >/dev/null 2>&1 || fail cannot-reset-server-PHC-frequency
    echo "## server PHC frequency adjustment reset to 0 (free-run)"
fi

for pin in "${perouts[@]}"; do
    [[ $(<"$pin") == '2 0' ]] || continue
    printf '0 0 0 0 0\n' > "${pin%/pins/*}/period" || fail "perout-disable-write=$pin"
    printf '0 0\n' > "$pin" || fail "perout-pin-release-write=$pin"
done
for pin in "${perouts[@]}"; do
    [[ $(<"$pin") == '0 0' ]] || fail "perout-pin-readback=$pin"
done
sleep 2
for pin in "${perouts[@]}"; do
    [[ $(<"$pin") == '0 0' ]] || fail "perout-pin-rearmed=$pin"
done
echo 'PEROUT=software-disarmed physical-waveform=NOT_VERIFIED'

# The NIC reference frequency must be on GNSS before ptp4l starts, so the
# grandmaster PHC does not see a frequency change after clients have locked.
if (( with_synce )) && [[ $role == server ]]; then
    echo '## SyncE: board DPLL -> GNSS server profile'
    bash "$SCRIPT_DIR/dpll_common_path.sh" --role server --no-logger-resume || fail synce-dpll-common-path
    bash "$SCRIPT_DIR/dpll_lls_c1_server.sh" || fail synce-dpll-lls-c1-server
fi

# These are intentional persistent changes. No backup file is written on-host;
# the pre-change configuration must be documented before approving --apply.
# One ptp4l instance spans every NIC; boundary_clock_jbod is set when more than
# one interface is listed so each NIC's own PHC gets its own port.
jbod=0; (( ${#ifaces[@]} > 1 )) && jbod=1
# A calibrated delayAsymmetry ([global] or per port) survives the rewrite.
declare -A asym=()
while read -r sec v; do asym[$sec]=$v; done < <(awk '/^\[/{s=substr($0,2,length($0)-2)} $1=="delayAsymmetry"{print s, $2}' /etc/ptp.conf 2>/dev/null)
{
cat <<EOF
[global]
clockAccuracy                   0xfe
clockClass                      248
delayAsymmetry                  ${asym[global]:-0}
serverOnly                      $server_only
dataset_comparison              G.8275.x
G.8275.defaultDS.localPriority  128
maxStepsRemoved                 255
logAnnounceInterval             -3
logSyncInterval                 -4
logMinDelayReqInterval          -4
G.8275.portDS.localPriority     128
network_transport               L2
domainNumber                    24
tx_timestamp_timeout            30
clientOnly                      $client_only
clock_servo                     pi
step_threshold                  1.0
egressLatency                   28
pi_proportional_const           4.65
pi_integral_const               0.1
EOF
(( jbod )) && echo "boundary_clock_jbod             1"
for i in "${ifaces[@]}"; do
cat <<EOF

[$i]
announceReceiptTimeout          3
delay_mechanism                 E2E
network_transport               L2
EOF
if [ -n "${asym[$i]:-}" ]; then printf '%-32s%s\n' delayAsymmetry "${asym[$i]}"; fi
done
} > /etc/ptp.conf

# Bring up and prepare every fronthaul interface before ptp4l starts.
prestart=""
for i in "${ifaces[@]}"; do
    prestart+="ExecStartPre=/usr/sbin/ifconfig $i up"$'\n'
    prestart+="ExecStartPre=-/usr/sbin/ethtool --set-priv-flags $i tx_port_ts on"$'\n'
    prestart+="ExecStartPre=-/usr/sbin/ethtool -A $i rx off tx off"$'\n'
done
cat > /etc/systemd/system/ptp4l.service <<EOF
[Unit]
Description=Precision Time Protocol (PTP) service
After=network.target nvidia.service
ConditionPathExists=/sys/class/net/$iface

[Service]
Type=simple
Restart=always
RestartSec=5s
${prestart}ExecStart=/usr/sbin/ptp4l -f /etc/ptp.conf

[Install]
WantedBy=multi-user.target
EOF

cat > /etc/systemd/system/phc2sys.service <<EOF
[Unit]
Description=Primary NIC PHC to system clock, TAI-to-UTC offset
Requires=ptp4l.service
After=ptp4l.service

[Service]
Type=simple
Restart=always
RestartSec=5s
ExecStart=/usr/sbin/phc2sys -s $iface -c CLOCK_REALTIME -n 24 -O -$tai_utc -S 0 -F 0.00002 -R 256 -u 256

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable --now ptp4l || fail start-ptp4l
systemctl is-active --quiet ptp4l && systemctl is-enabled --quiet ptp4l || fail ptp4l-state

# The client PHC must be PTP-locked before CLOCK_REALTIME follows it.
stable=0
for (( i=0; i<90; i++ )); do
    port=$(timeout 5 pmc -u -b 0 -d 24 'GET PORT_DATA_SET' 2>/dev/null |
        awk '/portState/{print $2; exit}')
    if [[ $port == "$want" ]]; then
        if [[ $role == server ]]; then
            ((++stable >= 3)) && break
        else
            data=$(timeout 5 pmc -u -b 0 -d 24 'GET TIME_STATUS_NP' 2>/dev/null || true)
            offset=$(awk '/master_offset/{print $2; exit}' <<<"$data")
            present=$(awk '/gmPresent/{print $2; exit}' <<<"$data")
            if [[ $offset =~ ^-?[0-9]+$ && $present == true ]] &&
                (( ${offset#-} <= 1000 )); then
                ((++stable >= 3)) && break
            else
                stable=0
            fi
        fi
    else
        stable=0
    fi
    sleep 1
done
(( stable >= 3 )) || fail "PTP-not-stable-role=$role-port=${port:-unknown}"

if [[ $role == server ]]; then
    # A master must already have a plausible TAI-scale PHC. Do not use the
    # local CLOCK_TAI comparison on a client: its CLOCK_REALTIME is precisely
    # what phc2sys has not corrected yet, and may be many seconds wrong.
    phc_error=$(phc_tai_error_ns) || fail cannot-read-locked-PHC
    (( ${phc_error#-} <= 1000000000 )) || fail "PHC-not-on-TAI-scale-error-ns=$phc_error"
    echo "PTP=PASS role=$role port=$port PHC_minus_TAI_ns=$phc_error"
else
    echo "PTP=PASS role=$role port=$port gmPresent=$present master_offset_ns=$offset PHC_TAI_check=deferred-until-phc2sys"
fi

systemctl enable --now phc2sys || fail start-phc2sys
systemctl is-active --quiet phc2sys && systemctl is-enabled --quiet phc2sys || fail phc2sys-state
! systemctl is-active --quiet chrony && ! systemctl is-enabled --quiet chrony || fail chrony-competing

# linuxptp phc_ctl cmp prints CLOCK_REALTIME - PHC. Expect -(TAI-UTC) seconds.
stable=0
want_ns=$(( -tai_utc * 1000000000 ))
for (( i=0; i<90; i++ )); do
    line=$(timeout 5 phc_ctl "$iface" cmp 2>&1 || true)
    delta=$(sed -nE 's/.*offset from CLOCK_REALTIME is (-?[0-9]+)ns.*/\1/p' <<<"$line" | tail -1)
    if [[ $delta =~ ^-[0-9]+$ ]] && (( delta >= want_ns - 5000 && delta <= want_ns + 5000 )); then
        ((++stable >= 3)) && break
    else
        stable=0
    fi
    sleep 1
done
(( stable >= 3 )) || fail "system-PHC-not-converged-last-offset-ns=${delta:-unknown}"

# A serverOnly ptp4l never adjusts its PHCs and legacy runs no ts2phc, so every
# other NIC's PHC is slaved to the primary PHC (offset 0) by a second phc2sys.
# -N 15 keeps the fastest of 15 PHC reads per update: cross-NIC PCIe read jitter
# otherwise roughly doubles the servo noise.
if [[ $role == server ]]; then
    sinks=(); seen_phc=" $phc "
    for i in "${ifaces[@]:1}"; do
        p=$(pps_iface_phc "$i") || fail "no-phc-for=$i"
        [[ $seen_phc == *" $p "* ]] && continue
        seen_phc+="$p "; sinks+=("$i")
    done
    if (( ${#sinks[@]} )); then
        cat > /etc/systemd/system/$nics_unit <<EOF
[Unit]
Description=Secondary NIC PHCs follow the primary NIC PHC ($iface)
Requires=ptp4l.service
After=ptp4l.service

[Service]
Type=simple
Restart=always
RestartSec=5s
ExecStart=/usr/sbin/phc2sys -s $iface$(printf ' -c %s' "${sinks[@]}") -O 0 -n 24 -F 0.00002 -R 16 -N 15 -u 16

[Install]
WantedBy=multi-user.target
EOF
        systemctl daemon-reload
        systemctl enable --now "$nics_unit" || fail "start-$nics_unit"
        for s in "${sinks[@]}"; do
            stable=0
            for (( n=0; n<60; n++ )); do
                d=$(pps_phc_diff_ns "$iface" "$s" 2>/dev/null || true)
                if [[ $d =~ ^-?[0-9]+$ ]] && (( ${d#-} <= 1000 )); then
                    ((++stable >= 3)) && break
                else
                    stable=0
                fi
                sleep 1
            done
            (( stable >= 3 )) || fail "secondary-PHC-not-following=$s last-offset-ns=${d:-unknown}"
            echo "SECONDARY_PHC=PASS $iface-$s=${d}ns"
        done
    fi
fi

synce=off
if (( with_synce )); then
    if [[ $role == server ]]; then
        pp=(); for i in "${ifaces[@]}"; do pp+=(--iface "$i"); done
        bash "$SCRIPT_DIR/synce_role.sh" --role server "${pp[@]}" || fail synce-server
    else
        bash "$SCRIPT_DIR/synce_role.sh" --role client --iface "$iface" || fail synce-client
    fi
    synce=on
fi
echo legacy > /etc/lls-c1-timing-mode
echo "RESULT=PASS mode=legacy role=$role synce=$synce CLOCK_REALTIME_minus_PHC_ns=$delta"
pps_print_hint legacy "$role" "${ifaces[*]}" "$with_synce"
