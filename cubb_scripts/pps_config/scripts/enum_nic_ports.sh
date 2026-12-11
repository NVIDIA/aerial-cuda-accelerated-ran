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

# enum_nic_ports.sh - read-only inventory of the kernel PPS slots and their
# owners (the GP52 PPS driver needs a free slot in the 16-entry table). Also
# groups the CX8 NICs by ASIC and lists the PHC each fronthaul port lands on,
# so a multi-NIC LLS-C1 bring-up can pick one fronthaul interface per ASIC,
# and reports each ASIC's REAL_TIME_CLOCK_ENABLE setting (needs root/mlxconfig).
set -u
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=common.sh
. "$SCRIPT_DIR/common.sh"
usage() {
    cat <<EOF
usage: [sudo] $0

Read-only inventory: the kernel PPS slots and their owners (the GP52 driver
needs a free slot), the CX8 NICs grouped by ASIC with the PHC of each port,
and REAL_TIME_CLOCK_ENABLE per ASIC. Changes nothing.

Options:
  -h, --help   show this help

Run with sudo for the REAL_TIME_CLOCK_ENABLE column (needs mlxconfig).
EOF
    exit "${1:-0}"
}
case "${1:-}" in
    "") ;;
    -h|--help) usage 0 ;;
    *) echo "unknown arg: $1"; usage 2 ;;
esac
printf '%-7s %-11s %-16s %-12s %-9s %-5s %-5s %-6s\n' \
    PPS PTP BDF NET oper vfs used drv
for s in /sys/class/pps/pps*; do
    [ -r "$s/name" ] || continue
    pps=$(basename "$s"); name=$(cat "$s/name")
    # map pps -> ptp -> pci bdf -> netdev
    ptp="$name"
    dev=/sys/class/ptp/$ptp/device
    bdf=NA; net=NA; oper=NA; vfs=NA; drv=NA
    if [ -e "$dev" ]; then
        bdf=$(basename "$(readlink -f "$dev")")
        d=/sys/bus/pci/devices/$bdf
        drv=$(basename "$(readlink -f "$d/driver" 2>/dev/null)" 2>/dev/null)
        vfs=$(cat "$d/sriov_numvfs" 2>/dev/null)
        net=$(ls "$d/net" 2>/dev/null | head -1)
        [ -n "$net" ] && oper=$(cat /sys/class/net/$net/operstate 2>/dev/null)
    fi
    used=no
    fuser -s "/dev/$ptp" "/dev/$pps" 2>/dev/null && used=YES
    hasip=no
    [ -n "$net" ] && [ "$net" != NA ] && [ -n "$(ip -o address show dev "$net" 2>/dev/null)" ] && hasip=YES
    printf '%-7s %-11s %-16s %-12s %-9s %-5s %-5s %-6s ip=%s\n' \
        "$pps" "$ptp" "$bdf" "${net:-NA}" "$oper" "$vfs" "$used" "$drv" "$hasip"
done
echo "## total pps: $(find /sys/class/pps -maxdepth 1 -name 'pps[0-9]*' | wc -l)"

# Group CX8 NICs by ASIC (PCI domain:bus:dev, ignoring the function) and show
# the PHC each port lands on. On CX8 every enabled PF enumerates its own PHC, so
# the PTP scripts resolve the PHC per fronthaul interface at runtime - do not
# assume NIC1->ptp1 / NIC2->ptp2. Pick ONE fronthaul port per ASIC for the
# ts2phc / ptp4l interface list (the primary must be a port of a board CX8:
# NIC0, NIC1 or NIC2).
echo "## CX8 ASICs (one fronthaul port per ASIC feeds the LLS-C1 PTP plane):"
asics=$(for n in /sys/class/net/*; do
    d=$(basename "$n"); [ -e "$n/device" ] || continue
    drv=$(basename "$(readlink -f "$n/device/driver" 2>/dev/null)" 2>/dev/null)
    [ "$drv" = mlx5_core ] || continue
    bdf=$(basename "$(readlink -f "$n/device")")
    echo "${bdf%.*}"
done | sort -u)
rtc_off="" rtc_pending="" rtc_unknown=""
for a in $asics; do
    echo "  ASIC $a:"
    first=""
    for n in /sys/class/net/*; do
        d=$(basename "$n"); [ -e "$n/device" ] || continue
        bdf=$(basename "$(readlink -f "$n/device")")
        [ "${bdf%.*}" = "$a" ] || continue
        phc=$(ethtool -T "$d" 2>/dev/null | awk '/PTP Hardware Clock:/{print $4; exit}')
        oper=$(cat "$n/operstate" 2>/dev/null)
        printf "    %-14s %-16s ptp=%-4s oper=%s\n" "$d" "$bdf" "${phc:-NA}" "$oper"
        if [ -z "$first" ] || [[ $bdf < $first ]]; then first=$bdf; fi
    done
    # One setting per ASIC: in RTC mode all its PFs share one PHC.
    if mode=$(pps_nic_rtc_mode "$first"); then
        cur=${mode% *} nxt=${mode#* }
        if [ "$cur" = True ]; then
            st=OK
        elif [ "$nxt" = True ]; then
            st="PENDING (reboot)"; rtc_pending="$rtc_pending $first"
        else
            st=OFF; rtc_off="$rtc_off $first"
        fi
        echo "    REAL_TIME_CLOCK_ENABLE current=$cur next_boot=$nxt  $st"
    else
        if [ "$(id -u)" = 0 ]; then why="mlxconfig missing or query failed"; else why="not root"; fi
        echo "    REAL_TIME_CLOCK_ENABLE unknown ($why)"
        rtc_unknown="$rtc_unknown $first"
    fi
done
if [ -n "$rtc_off$rtc_pending$rtc_unknown" ]; then
    echo "## hint: REAL_TIME_CLOCK_ENABLE=1 is required on every board NIC for LLS-C1"
    echo "##   (one PHC per ASIC; otherwise ptp4l steering drops the DPLL into holdover)."
    if [ -n "$rtc_unknown" ]; then
        if [ "$(id -u)" = 0 ]; then
            echo "##   unknown:${rtc_unknown} - mlxconfig missing or the query failed; re-run."
        else
            echo "##   unknown:${rtc_unknown} - re-run with sudo (needs mlxconfig)."
        fi
    fi
    [ -z "$rtc_off" ] || {
        echo "##   off:${rtc_off} - setup_pps.sh sets it, or per NIC:"
        for b in $rtc_off; do echo "##     sudo mlxconfig -y -d $b set REAL_TIME_CLOCK_ENABLE=1"; done
        echo "##   then reboot the node (a warm reboot is enough)."; }
    [ -z "$rtc_pending" ] || echo "##   pending:${rtc_pending} - set in NIC flash; reboot the node to apply."
fi
echo "RESULT=PASS step=enum-nic-ports asics=$(wc -w <<<"$asics") rtc_off=$(wc -w <<<"$rtc_off") rtc_pending=$(wc -w <<<"$rtc_pending") rtc_unknown=$(wc -w <<<"$rtc_unknown")"
