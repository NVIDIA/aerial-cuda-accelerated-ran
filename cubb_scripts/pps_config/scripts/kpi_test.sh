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

# Long-run timing KPI test for one LLS-C1 node. Changes nothing except that it
# may start dpll_comparator_logger.sh for the window, which sets the DPLL TDC
# debug tap and restores it on exit. status.sh shows one reading per value; this
# script samples at 1 Hz for a whole window and reports
# min / max / mean / std / p2p / |x| p99 / MTIE per series (kpi_report.py):
#   - CLOCK_REALTIME - primary NIC PHC, system time at each GP52 1PPS edge,
#     ptp4l and chrony offsets, GP72 driver counters (kpi_collect.py)
#   - GP72 - GNSS 1PPS on the DPLL TDC (server, GP72 comparator set up): the
#     CLOCK_REALTIME - GNSS error measured in hardware at the DPLL pins
#   - SMA server - client 1PPS on the DPLL TDC (client with a running logger)
#   - ts2phc / ptp4l / phc2sys servo offsets from the journal, same window
# A running comparator logger is reused; otherwise one is started for the window
# when the GP72 comparator answers.
set -u
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=common.sh
. "$SCRIPT_DIR/common.sh"
DUR=3600 IFACE="" OUT="" GP72=auto
usage() {
  cat <<EOF
usage: sudo $0 [options]

Samples this node's timing KPIs once a second for a window and prints the
statistics (min, max, mean, std, p2p, |x| p99, MTIE 1/10/100 s) per series.

Options:
  --duration SEC   window length (default $DUR)
  --iface IFACE    primary NIC (default: first section of /etc/ptp.conf, else aerial00)
  --out DIR        output directory (default /var/log/lls-c1-kpi/<host>_<date_time>)
  --no-gp72        do not log the DPLL comparator (GP72 - GNSS on the server,
                   SMA server - client on a client) even if it is set up
  -h, --help       show this help

Output: DIR/kpi.csv, DIR/gp72.csv (server) or DIR/sma.csv (client),
DIR/journal.txt, DIR/report.txt.
For PLLB-related values, start the window at least 1-2 h after any DPLL
reconfiguration (PLLB settling). Example:
  sudo $0 --duration 3600
EOF
  exit "${1:-0}"
}
num() { [[ "${2:-}" =~ ^[0-9]+$ ]] && [ "$2" -gt 0 ] || { echo "$1 needs a positive whole number"; exit 2; }; }
while [ $# -gt 0 ]; do
  case "$1" in
    --duration) num "$1" "${2:-}"; DUR=$2; shift 2 ;;
    --iface)    [ $# -ge 2 ] || { echo "--iface needs IFACE"; exit 2; }; IFACE=$2; shift 2 ;;
    --out)      [ $# -ge 2 ] || { echo "--out needs DIR"; exit 2; }; OUT=$2; shift 2 ;;
    --no-gp72)  GP72=no; shift ;;
    -h|--help)  usage 0 ;;
    *) echo "unknown arg: $1"; usage 2 ;;
  esac
done
[ "$(id -u)" = 0 ] || { echo "RESULT=FAIL reason=run-as-root"; exit 2; }
if [ -z "$IFACE" ] && [ -r /etc/ptp.conf ]; then
  IFACE=$(awk '/^\[/{s=$0; gsub(/[][]/,"",s); if(s!="global") {print s; exit}}' /etc/ptp.conf)
fi
: "${IFACE:=aerial00}"
pps_iface_phc "$IFACE" >/dev/null || { echo "RESULT=FAIL reason=no-PHC iface=$IFACE"; exit 2; }
host=$(hostname -s)
: "${OUT:=/var/log/lls-c1-kpi/${host}_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$OUT" || exit 2

LOGGER="" OWN_PID="" CMP=""
if [ "$GP72" = auto ]; then
  # Service: /usr/local/sbin/dpll-comparator-logger; manual: dpll_comparator_logger.sh.
  if systemctl is-active --quiet dpll-comparator-logger 2>/dev/null ||
     pgrep -f '(^|/)(dpll_comparator_logger\.sh|dpll-comparator-logger)( |$)' >/dev/null 2>&1; then
    LOGGER=existing
    # The TDC compares GP72 - GNSS only while the GP72 comparator is set up.
    if [ -e /run/lls-c1-gp72-comparator.state ]; then CMP=gp72; else CMP=sma; fi
  else
    case "$(bash "$SCRIPT_DIR/gp72_comparator.sh" --read 2>/dev/null | tail -1)" in
      -[0-9]*|[0-9]*) LOGGER=own CMP=gp72 ;;
    esac
  fi
fi
case $CMP in
  gp72) CMP_LABEL="GP72 - GNSS" ;;
  sma)  CMP_LABEL="SMA server - client 1PPS" ;;
  *)    CMP_LABEL="comparator" ;;
esac
cleanup() {
  [ -n "$OWN_PID" ] && kill -TERM "$OWN_PID" 2>/dev/null
  [ -n "${KPI_PID:-}" ] && kill -TERM "$KPI_PID" 2>/dev/null
  wait 2>/dev/null
}
trap 'cleanup; echo "RESULT=FAIL reason=interrupted"; exit 1' INT TERM

echo "## $(date -u +%FT%TZ) KPI window ${DUR} s on $host, iface $IFACE, $CMP_LABEL: ${LOGGER:-not logged}"
echo "## output: $OUT"
t0=$(date +%s)
if [ "$LOGGER" = own ]; then
  timeout -s TERM "$DUR" bash "$SCRIPT_DIR/dpll_comparator_logger.sh" >/dev/null 2>&1 &
  OWN_PID=$!
fi
python3 "$SCRIPT_DIR/kpi_collect.py" "$IFACE" "$DUR" "$OUT/kpi.csv" &
KPI_PID=$!
wait "$KPI_PID"; rc=$?; KPI_PID=""
[ -n "$OWN_PID" ] && { wait "$OWN_PID" 2>/dev/null; OWN_PID=""; }
t1=$(date +%s)
[ "$rc" = 0 ] || { echo "RESULT=FAIL reason=kpi_collect-exit-$rc"; exit 1; }

min_samples=$((DUR * 9 / 10))
read -r samples sys_phc_samples < <(
  awk -F, 'NR > 1 { n++; if ($3 != "") p++ } END { print n+0, p+0 }' "$OUT/kpi.csv"
)
[ "$samples" -ge "$min_samples" ] || {
  echo "RESULT=FAIL reason=insufficient-samples samples=$samples minimum=$min_samples"
  exit 1
}
[ "$sys_phc_samples" -ge "$min_samples" ] || {
  echo "RESULT=FAIL reason=insufficient-sys-phc-samples samples=$sys_phc_samples minimum=$min_samples"
  exit 1
}

args=("$host=$OUT/kpi.csv")
if [ -n "$LOGGER" ]; then
  # Keep only this window's rows (the logger CSV may be older or still growing).
  awk -F, -v a="$t0" -v b="$t1" 'NR==1 || ($2 >= a && $2 <= b)' \
    /var/log/dpll-comparator/samples.csv > "$OUT/$CMP.csv"
  cmp_samples=$(python3 - "$OUT/$CMP.csv" "$CMP" <<'PY'
import csv
import sys

path, mode = sys.argv[1:]
rows = list(csv.DictReader(open(path, newline="", encoding="utf-8")))
valid = 0
for index, row in enumerate(rows):
    if row.get("branch") != "true" or row.get("phase_ns") in ("", "nan", None):
        continue
    if row.get("lock") == "locked":
        valid += 1
        continue
    if mode != "sma" or row.get("plla") != "0x42" or row.get("pllb") != "0x44":
        continue
    nearby = rows[max(0, index - 5):index + 6]
    codes = {
        sample.get("code")
        for sample in nearby
        if sample.get("plla") == "0x42"
        and sample.get("pllb") == "0x44"
        and sample.get("code") not in ("", None)
    }
    if len(codes) > 1:
        valid += 1
print(valid)
PY
  )
  [ "$cmp_samples" -ge "$min_samples" ] || {
    echo "RESULT=FAIL reason=insufficient-$CMP-samples samples=$cmp_samples minimum=$min_samples"
    exit 1
  }
  args+=("--$CMP" "$host=$OUT/$CMP.csv")
fi
journalctl -o short-unix --since "@$t0" --until "@$t1" -u ts2phc-lls-c1 -u ptp4l \
  -u phc2sys -u phc2sys-lls-c1-nics > "$OUT/journal.txt" 2>/dev/null
[ -s "$OUT/journal.txt" ] && args+=(--journal "$host=$OUT/journal.txt")
python3 "$SCRIPT_DIR/kpi_report.py" "${args[@]}" | tee "$OUT/report.txt"
[ "${PIPESTATUS[0]}" = 0 ] || { echo "RESULT=FAIL reason=kpi_report-failed out=$OUT"; exit 1; }
echo "RESULT=PASS step=kpi-test duration_s=$((t1 - t0)) out=$OUT"
