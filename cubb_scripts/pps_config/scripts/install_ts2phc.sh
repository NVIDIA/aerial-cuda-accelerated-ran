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

# Server, optional: build ts2phc alone from upstream linuxptp and install it as
# /usr/local/sbin/ts2phc. ts2phc 4.4 adds ts2phc.holdover: after the NMEA
# time of day is lost (GNSS without a fix), it keeps disciplining the NIC PHCs
# from the DPLL 1PPS. Ubuntu 24.04 ships linuxptp 4.0, which has no holdover.
# Only ts2phc is replaced; the packaged ptp4l / phc2sys / pmc stay in place.
# ts2phc_server.sh uses /usr/local/sbin/ts2phc when it is 4.4 or later.
set -u
REPO=https://git.code.sf.net/p/linuxptp/code
TAG=v4.4 DST=/usr/local/sbin/ts2phc
usage() {
  cat <<EOF
usage: sudo $0 [--version TAG] [--uninstall]

Builds ts2phc from linuxptp (git tag, default $TAG) and installs it as $DST.
Needs git, make, gcc and access to $REPO.
Afterwards re-run ts2phc_server.sh (or setup_pps.sh --role server) so the
ts2phc-lls-c1 unit uses it and gets the holdover settings.

Options:
  --version TAG   linuxptp git tag (v4.4 or later for holdover)
  --uninstall     remove $DST (re-run ts2phc_server.sh afterwards)
  -h, --help      show this help
EOF
  exit "${1:-0}"
}
UNINSTALL=0
while [ $# -gt 0 ]; do
  case "$1" in
    --version) [ $# -ge 2 ] || { echo "missing value for $1"; usage 2; }; TAG=$2; shift 2 ;;
    --uninstall) UNINSTALL=1; shift ;;
    -h|--help) usage 0 ;;
    *) echo "unknown arg: $1"; usage 2 ;;
  esac
done
[ "$(id -u)" = 0 ] || { echo "RESULT=FAIL reason=run-as-root"; exit 2; }

if [ "$UNINSTALL" = 1 ]; then
  rm -f "$DST"
  echo "RESULT=PASS step=install-ts2phc removed=$DST (re-run ts2phc_server.sh)"
  exit 0
fi
for c in git make gcc; do
  command -v $c >/dev/null || { echo "RESULT=FAIL reason=missing-$c"; exit 2; }
done
W=$(mktemp -d) || exit 2
trap 'rm -rf "$W"' EXIT
echo "## building ts2phc $TAG from $REPO"
git clone -q --depth 1 --branch "$TAG" "$REPO" "$W/linuxptp" \
  || { echo "RESULT=FAIL reason=git-clone-failed tag=$TAG"; exit 1; }
make -C "$W/linuxptp" -j"$(nproc)" ts2phc >"$W/build.log" 2>&1 \
  || { tail -20 "$W/build.log"; echo "RESULT=FAIL reason=build-failed"; exit 1; }
install -m 0755 "$W/linuxptp/ts2phc" "$DST" || { echo "RESULT=FAIL reason=install-failed"; exit 1; }
v=$("$DST" -v 2>&1)
echo "installed $DST version $v (packaged: $(/usr/sbin/ts2phc -v 2>&1))"
warn=""
# Same version rule as ts2phc_server.sh, which ignores $DST below 4.4.
if [ "$(awk -F. '/^[0-9]+\.[0-9]+/{v=$1*100+$2; exit} END{print v+0}' <<<"$v")" -lt 404 ]; then
  echo "WARN: $DST $v is older than 4.4: ts2phc_server.sh will keep using /usr/sbin/ts2phc"
  warn=" warn=version-below-4.4"
fi
echo "next: sudo $(cd "$(dirname "$0")" && pwd)/ts2phc_server.sh   # regenerate unit + holdover config"
echo "RESULT=PASS step=install-ts2phc version=$v$warn"
