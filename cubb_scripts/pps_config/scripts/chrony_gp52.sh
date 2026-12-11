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

# Step 3 - chrony disciplines CLOCK_REALTIME from GP52 (same on server and client).
#   - stops/disables phc2sys (only one writer may own CLOCK_REALTIME)
#   - stable PPS name via udev: /dev/pps-gp52 -> the "th500-gp52" PPS device
#   - GP52 refclock with trust+prefer; NTP pool kept only to label the second
#   - waits for chrony to select GP52 ("#*"), then checks GP72 output health
# Does not touch ptp4l or the DPLL.
set -u
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=common.sh
. "$SCRIPT_DIR/common.sh"
usage() {
  cat <<EOF
usage: sudo $0

Setup step (server and client): chrony disciplines CLOCK_REALTIME from the GP52
1PPS. Stops and disables phc2sys, adds the /dev/pps-gp52 udev name and the GP52
refclock, waits for chrony to select GP52, then checks the GP72 output.
Does not touch ptp4l or the DPLL. Normally run by setup_pps.sh.

Options:
  -h, --help   show this help
EOF
  exit "${1:-0}"
}
case "${1:-}" in
  '') ;;
  -h|--help) usage 0 ;;
  *) echo "unknown arg: $1"; usage 2 ;;
esac
[ "$(id -u)" = 0 ] || { echo "RESULT=FAIL reason=run-as-root"; exit 2; }
P=/sys/module/th500_gp52_gp72_pps/parameters
[ -r $P/events ] || { echo "RESULT=FAIL reason=gp52-driver-not-loaded"; exit 2; }
dev=; for d in /sys/class/pps/pps*; do [ "$(cat $d/name)" = th500-gp52 ] && dev=${d##*/}; done
[ -n "$dev" ] || { echo "RESULT=FAIL reason=no-th500-gp52-pps-device"; exit 2; }
echo "GP52 PPS device: /dev/$dev"

# 1. one writer of CLOCK_REALTIME. chrony is about to own it, so phc2sys must
# actually be gone before chronyd starts. ts2phc writes the NIC PHC, not
# CLOCK_REALTIME, and keeps running beside chrony.
pps_require_stopped phc2sys || exit 1

# 2. stable device name
cat > /etc/udev/rules.d/99-pps-gp52.rules <<'R'
KERNEL=="pps[0-9]*", ATTR{name}=="th500-gp52", SYMLINK+="pps-gp52", MODE="0660"
R
udevadm control --reload && udevadm trigger --subsystem-match=pps && sleep 1
[ "$(readlink -f /dev/pps-gp52)" = "/dev/$dev" ] || { echo "RESULT=FAIL reason=udev-symlink"; exit 1; }
echo "/dev/pps-gp52 -> /dev/$dev"

# 3. chrony
command -v chronyd >/dev/null || { NEEDRESTART_MODE=l apt-get install -y chrony >/dev/null && echo "chrony installed"; }
grep -qE '^\s*confdir\s+/etc/chrony/conf.d' /etc/chrony/chrony.conf || { echo "RESULT=FAIL reason=chrony.conf-has-no-confdir"; exit 1; }
mkdir -p /etc/chrony/conf.d
f=/etc/chrony/conf.d/mgx-gp52.conf
[ -e $f ] && { echo "--- previous $f ---"; cat $f; echo "---"; }
cat > $f <<'C'
# GP52 1PPS from the DPLL (OUT3). NTP sources in chrony.conf only label the second.
refclock PPS /dev/pps-gp52 refid GP52 poll 0 precision 1e-7 prefer trust
C
systemctl enable chrony >/dev/null 2>&1
systemctl restart chrony || { echo "RESULT=FAIL reason=chrony-restart"; exit 1; }

# 4. wait for GP52 selected
echo "## waiting up to 300 s for chrony to select GP52 (state #* = selected)"
sel=; t0=$SECONDS
while [ $((SECONDS - t0)) -lt 300 ]; do
  sel=$(chronyc -n sources 2>/dev/null | awk '$2=="GP52"{print $1}')
  [ "$sel" = "#*" ] && break
  echo "  waiting for GP52 select: +$((SECONDS - t0))s/300s state='${sel:-?}' (want #*)"
  sleep 5
done
chronyc -n sources | head -4
chronyc tracking | grep -E 'Reference ID|Stratum|System time|RMS offset'
FAIL=0
if [ "$sel" = "#*" ]; then echo "GP52 selected after $((SECONDS - t0)) s"
else echo "GP52 not selected after $((SECONDS - t0)) s (state '$sel')"; FAIL=1; fi

# 5. GP72 output health. The generator arms only after calibration_intervals
# (~12) consecutive stable 1 s CLOCK_REALTIME snapshots, so it cannot pass until
# chrony has converged (no steps, slew < 1000 ppm). Sampling one fixed window
# right after 'chrony restart' trips output_last_error=2 (rate-not-ready) when
# CLOCK_REALTIME is still settling (e.g. coming out of legacy/TAI). Poll instead:
# pass as soon as pulses arm with no skips (~12 s once the clock is steady),
# tolerating up to 120 s for chrony to settle a large post-toggle offset.
echo "## checking GP72 output health, up to 120 s (want armed pulses, no skips)"
da=0; ds=0; FAIL5=1; t5=$SECONDS
while [ $((SECONDS - t5)) -lt 120 ]; do
  a0=$(cat $P/output_pulses_armed); s0=$(cat $P/output_skipped); sleep 5
  da=$(( $(cat $P/output_pulses_armed)-a0 )); ds=$(( $(cat $P/output_skipped)-s0 ))
  [ "$da" -ge 4 ] && [ "$ds" -eq 0 ] && { FAIL5=0; break; }
  echo "  GP72 health: +$((SECONDS - t5))s/120s armed +$da skipped +$ds last_error=$(cat $P/output_last_error) (want armed>=4, skipped=0)"
done
echo "GP72: armed +$da skipped +$ds after $((SECONDS - t5)) s" \
     "last_error=$(cat $P/output_last_error) rate_intervals=$(cat $P/output_rate_window_intervals)"
[ "$FAIL5" = 0 ] || FAIL=1

[ $FAIL = 0 ] && echo "RESULT=PASS step=chrony-gp52" || echo "RESULT=FAIL step=chrony-gp52"
exit $FAIL
