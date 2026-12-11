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

# Continuous PLLA/TDC phase logger, 1 sample/s -> /var/log/dpll-comparator/samples_<date_time>.csv
# (newest run also symlinked as samples.csv; at most 10 rotating logs are kept)
# Columns: utc,unix,code,phase_ns,branch,plla,pllb,hold,lock
#   code     : raw signed TDC code = feedback - reference (PLLA ZDB feedback 0x0a:1e
#              minus the PLLA priority input). A +1000 ns shift of a NIC 1PPS on
#              the feedback input moves it by +1000 ns.
#   phase_ns : reference - feedback = -code in ns: SMA comparator server - client
#              (IN2_P - client NIC 1PPS), GP72 comparator GP72 - GNSS (IN1_P - IN3_N)
#   branch=true : |phase| < 1 ms (the real phase of IN2_P vs the client NIC 1PPS reference)
#   branch=half : opposite half-cycle latch (~500.27 ms) - never average with "true"
#   lock=locked/unlocked : locked only for the documented states
#     PLLA 0x40/0x60/0x70 (0x60 and 0x70 are locked with inputs offset) and PLLB 0x44.
#     Bit 0x20 alone is not loss of lock: 0x60 and 0x70 both have it set.
# Run as the dpll-comparator-logger systemd unit. The DPLL configuration scripts
# stop it (pps_dpll_lock in common.sh): they retarget PLLA/TDC. /run/dpll-i2c.lock
# is held per sample, not for the run: lls-c1-esmc reads the DPLL once a second and
# advertises QL EEC1 when it cannot.
set -u
usage() {
  cat <<EOF
usage: sudo $0

Log the DPLL PLLA/TDC comparator phase once a second to
/var/log/dpll-comparator/samples_<date_time>.csv (newest also samples.csv;
10 logs kept) until SIGINT/SIGTERM. Normally run by dpll-comparator-logger.service.

Options:
  -h, --help   show this help

Columns: utc,unix,code,phase_ns,branch,plla,pllb,hold,lock (see the header of
this script). Summarize a log with analyze_comparator.sh.
EOF
  exit "${1:-0}"
}
case "${1:-}" in
  '') ;;
  -h|--help) usage 0 ;;
  *) echo "unknown arg: $1"; usage 2 ;;
esac
B=1 A=0x69 FV=4917800734
D=/var/log/dpll-comparator; mkdir -p $D
exec 9>/run/dpll-i2c.lock; flock -w 5 9 || { echo "another DPLL I2C user holds the lock"; exit 1; }
# New timestamped log per (re)start (e.g. samples_20261029_150502.csv); 'samples.csv' points to the latest.
CSV="$D/samples_$(date +%Y%m%d_%H%M%S).csv"
echo "utc,unix,code,phase_ns,branch,plla,pllb,hold,lock" > "$CSV"
ln -sfn "$CSV" "$D/samples.csv"
# Retain at most 10 rotating logs; delete the oldest beyond that.
ls -1t "$D"/samples_*.csv 2>/dev/null | tail -n +11 | xargs -r rm -f
g(){ i2cget -y $B $A $1; }
p(){ i2cset -y $B $A 0xff $1; }
rd(){ p $1; g $2; }
p 0x0a; b3=$(g 0xb3); b4=$(g 0xb4); bd=$(g 0xbd)
[ -n "$b3" ] && [ -n "$b4" ] && [ -n "$bd" ] || { p 0x00; echo "cannot read the TDC tap registers"; exit 1; }
cleanup(){
  local rc=${1:-$?}
  trap - EXIT INT TERM
  local e=0
  if flock -w 5 9 && p 0x0a; then
    i2cset -y $B $A 0xb3 $b3 || e=1; i2cset -y $B $A 0xb4 $b4 || e=1; i2cset -y $B $A 0xbd $bd || e=1
    p 0x00 || e=1
  else e=1; fi
  if [ $e = 1 ]; then
    echo "WARN: TDC tap registers not restored: restore 0x0a:0xb3=$b3 0xb4=$b4 0xbd=$bd" >&2
    [ "$rc" = 0 ] && rc=3
  fi
  exit "$rc"
}
trap 'cleanup 0' INT TERM
trap cleanup EXIT
p 0x0a && i2cset -y $B $A 0xbd 0xc3 && i2cset -y $B $A 0xb4 0x80 && i2cset -y $B $A 0xb3 0x45 \
  || { echo "cannot set the TDC tap registers"; exit 1; }
p 0x00; flock -u 9
n=0; bad=0
while true; do
  flock -w 2 9 || { bad=$((bad+1)); sleep 1; continue; }
  p 0x0a; g 0xd0 >/dev/null; g 0xd0 >/dev/null; g 0xd0 >/dev/null
  r1=$(for r in 0xb5 0xb6 0xb7 0xb8 0xb9; do g $r; done | tr '\n' ' ')
  r2=$(for r in 0xb5 0xb6 0xb7 0xb8 0xb9; do g $r; done | tr '\n' ' ')
  if [ "$r1" = "$r2" ] && [ "$(wc -w <<<"$r1")" -eq 5 ]; then
    set -- $r1
    m=$(( $1 + ($2<<8) + ($3<<16) + ($4<<24) + (($5 & 7)<<32) )); [ $(( ($5>>3) & 1 )) = 1 ] || m=$(( -m ))
    ns=$(awk -v c=$m -v f=$FV 'BEGIN{printf "%.3f", -c*1e9/f}')
    br=$(awk -v x=$ns 'BEGIN{print (x<1e6 && x>-1e6) ? "true" : "half"}')
    pa=$(rd 0x0a 0x06); pb=$(rd 0x0b 0x06); ho=$(rd 0x00 0x06)
    lk=unlocked
    case "$pa" in 0x40|0x60|0x70)
      case "$pb" in 0x44) lk=locked ;; esac
      ;;
    esac
    echo "$(date -u +%FT%T.%3NZ),$(date +%s.%3N),$m,$ns,$br,$pa,$pb,$ho,$lk" >> $CSV
    n=$((n+1))
  else bad=$((bad+1)); fi
  flock -u 9
  [ $((n % 60)) = 0 ] && [ $n -gt 0 ] && echo "samples=$n torn_rejected=$bad"
  sleep 1
done
