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

# Remove everything the LLS-C1 timing scripts installed, for both roles and both
# modes. Runs stop_all.sh first (services stopped and disabled, DPLL role profiles
# restored to factory), then deletes the custom units and their files. Each item
# is only touched when present (idempotent).
#
# Kept: OS packages (chrony, linuxptp, ...), the stock ptp4l.service /
# phc2sys.service units and /etc/ptp.conf (cuBB's install_services.sh owns them;
# left disabled), the DOCA Firefly image, the comparator data in
# /var/log/dpll-comparator/, REAL_TIME_CLOCK_ENABLE in NIC flash, the GP52/GP72
# latency options in /etc/modprobe.d/th500_gp52_gp72_pps.conf, and the GP52/GP72
# kernel driver (installed and managed outside these scripts).
set -u
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)

usage() {
  cat <<EOF
usage: sudo $0 --yes

Stop everything (stop_all.sh), then remove every LLS-C1 timing unit and file:
ts2phc-lls-c1, phc2sys-lls-c1-nics, lls-c1-esmc, lls-c1-clockclass, lls-c1-links,
dpll-comparator-logger, the synce container, the chrony GP52, udev, ts2phc
and synced configs, and /usr/local/sbin/ts2phc (install_ts2phc.sh).

Kept: OS packages, the stock ptp4l/phc2sys units and /etc/ptp.conf (disabled),
the gpsd unit masks and the empty /etc/udev/rules.d/60-gpsd.rules (gpsd stays
installed for ubxtool and must not take the GNSS serial port), the DOCA Firefly image, /var/log/dpll-comparator/, the GP52/GP72 latency
options in /etc/modprobe.d/th500_gp52_gp72_pps.conf and the GP52/GP72 kernel
driver (not managed by these scripts).
Set up again with setup_pps.sh or setup_legacy.sh.

Options:
  --yes        required: confirm the removal
  -h, --help   show this help
EOF
  exit "${1:-0}"
}

YES=0
[ $# -gt 0 ] || usage 0
while [ $# -gt 0 ]; do
  case "$1" in
    --yes|-y) YES=1; shift ;;
    -h|--help) usage 0 ;;
    *) echo "unknown arg: $1"; usage 2 ;;
  esac
done
[ "$YES" = 1 ] || usage 2
[ "$(id -u)" = 0 ] || { echo "RESULT=FAIL reason=run-as-root"; exit 2; }

bash "$SCRIPT_DIR/stop_all.sh" || { echo "RESULT=FAIL step=uninstall-all reason=stop-all-failed"; exit 1; }

REMOVED=""
rm_path() {  # path...
  local f
  for f in "$@"; do
    [ -e "$f" ] || [ -L "$f" ] || continue
    rm -rf "$f" || { echo "RESULT=FAIL reason=remove-$f"; exit 1; }
    echo "  removed $f"; REMOVED="$REMOVED $f"
  done
}

out=$(bash "$SCRIPT_DIR/synce_role.sh" --uninstall) \
  || { echo "$out"; echo "RESULT=FAIL reason=synce-uninstall"; exit 1; }
grep -v '^RESULT=' <<<"$out" || true

rm_path /etc/systemd/system/ts2phc-lls-c1.service /etc/linuxptp/ts2phc-lls-c1.conf \
        /usr/local/sbin/ts2phc /run/systemd/system/ts2phc-lls-c1.service.d/zz-nmea-relay.conf \
        /etc/systemd/system/phc2sys-lls-c1-nics.service \
        /etc/systemd/system/lls-c1-clockclass.service /usr/local/lib/lls-c1-clockclass \
        /etc/systemd/system/lls-c1-links.service /etc/lls-c1-boot.conf /usr/local/lib/lls-c1 \
        /etc/systemd/system/dpll-comparator-logger.service /usr/local/sbin/dpll-comparator-logger \
        /etc/chrony/conf.d/mgx-gp52.conf /etc/udev/rules.d/99-pps-gp52.rules \
        /etc/lls-c1-timing-mode

systemctl daemon-reload
udevadm control --reload 2>/dev/null || true

echo "RESULT=PASS step=uninstall-all removed:${REMOVED:- none}"
echo "Set up again with: sudo $SCRIPT_DIR/setup_pps.sh --role server|client"
