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

# analyze_comparator.sh - summary stats of the comparator phase result: the client SMA
# 1PPS comparator (server - client) or the server GP72 comparator (GP72 - GNSS).
#
# Reports count / min / max / mean / std-dev / peak-to-peak of the phase_ns column from a
# dpll-comparator log (samples_<date_time>.csv). Rows are qualified so disturbed / transition
# readings do not pollute the numbers:
#   - branch must be "true"   ("half" rows are the ~500 ms opposite half-cycle latch)
#   - PLL status must be a documented lock state, not "bit 0x20 is clear".
#     PLLA 0x40 / 0x60 / 0x70 are locked (0x60 and 0x70 are locked with the inputs
#     offset). PLLB 0x44 is locked. Holdover such as 0x62 / 0x63 is dropped.
#   The observed plla/pllb distributions and the invalid/unlocked counts are printed.
# Summaries printed (all in ns):
#   [skip-first-1min] qualifying rows after the first 60 s (drops warm-up/acquisition).
#   [recent-2min]     qualifying rows in the last 120 s.
#   [all]             all qualifying (locked) rows.
# Time windows use the 'unix' epoch column.
set -uo pipefail

D=/var/log/dpll-comparator
usage() {
  cat <<EOF
usage: $0 [LOGFILE]

Summarize a dpll-comparator log (samples_<date_time>.csv): count, min, max,
mean, std-dev and peak-to-peak of phase_ns over locked, true-branch rows, for
the whole log, after the first minute, and for the last 2 minutes. Read-only.

Arguments:
  LOGFILE      comparator CSV (default: $D/samples.csv,
               else the newest samples_*.csv there)

Options:
  -h, --help   show this help
EOF
  exit "${1:-0}"
}
case "${1:-}" in
  -h|--help) usage 0 ;;
  -*) echo "unknown arg: $1"; usage 2 ;;
esac
[ $# -le 1 ] || { echo "too many arguments"; usage 2; }

if [ "$#" -ge 1 ] && [ -n "${1:-}" ]; then
  LOG="$1"
elif [ -e "$D/samples.csv" ]; then
  LOG="$(readlink -f "$D/samples.csv" 2>/dev/null || echo "$D/samples.csv")"
else
  LOG="$(ls -1t "$D"/samples_*.csv 2>/dev/null | head -1 || true)"
fi

[ -n "${LOG:-}" ]  || { echo "ERROR: no log file found in $D and none given" >&2; exit 1; }
[ -r "$LOG" ]      || { echo "ERROR: cannot read log file: $LOG" >&2; exit 1; }

echo "log: $LOG"
echo "lock states: PLLA 0x40/0x60/0x70, PLLB 0x44"

awk -F, '
  function norm(s) { return tolower(s) }
  function locked_plla(s) { s=norm(s); return s=="0x40" || s=="0x60" || s=="0x70" }
  function locked_pllb(s) { s=norm(s); return s=="0x44" }
  function stat(label, n, s, ss, mn, mx,    mean, var, sd) {
    if (n==0) { printf "%-18s n=0 (no samples)\n", label; return }
    mean=s/n; var=(n>1)?(ss - s*s/n)/(n-1):0; if (var<0) var=0; sd=sqrt(var)
    printf "%-18s n=%-8d min=%12.3f  max=%12.3f  mean=%10.3f  std=%10.3f  peak-to-peak=%12.3f\n",
           label, n, mn, mx, mean, sd, mx-mn
  }
  function qualifies() {                         # branch + lock + non-empty gates
    if (bc  && $bc!="true")  return 0
    if (pla && !locked_plla($pla)) return 0
    if (plb && !locked_pllb($plb)) return 0
    if ($pc=="")             return 0
    return 1
  }
  # ---- PASS 1: header + time range over qualifying rows ----
  FNR==NR {
    if (FNR==1) {
      for (i=1;i<=NF;i++) h[$i]=i
      pc=h["phase_ns"]; bc=h["branch"]; pla=h["plla"]; plb=h["pllb"]; uc=h["utc"]; tc=h["unix"]
      if (!pc) { print "ERROR: no phase_ns column in header" > "/dev/stderr"; exit 2 }
      next
    }
    if (!qualifies()) next
    if (tc && $tc!="") { t=$tc+0; if(!haveT){tmin=t; tmax=t; haveT=1} else {if(t<tmin)tmin=t; if(t>tmax)tmax=t} }
    next
  }
  # ---- PASS 2: accumulate ----
  FNR==1 { next }
  {
    total++
    if (bc && $bc!="true") { rhalf++; next }
    if (pla) plc[$pla]++
    if (plb) plbc[$plb]++
    if ((pla && !locked_plla($pla)) || (plb && !locked_pllb($plb))) { runlocked++; next }
    if ($pc=="") { rempty++; next }
    v=$pc+0
    t=(tc && $tc!="") ? $tc+0 : ""

    nA++; sA+=v; ssA+=v*v; if(nA==1||v<mnA)mnA=v; if(nA==1||v>mxA)mxA=v
    if (uc) { if (nA==1) first=$uc; last=$uc }

    if (haveT && t!="" && t >= tmin+60)  { nC++; sC+=v; ssC+=v*v; if(nC==1||v<mnC)mnC=v; if(nC==1||v>mxC)mxC=v }
    if (haveT && t!="" && t >= tmax-120)  { nD++; sD+=v; ssD+=v*v; if(nD==1||v<mnD)mnD=v; if(nD==1||v>mxD)mxD=v }
  }
  END {
    if (uc && first!="") printf "range: %s .. %s\n", first, last
    if (haveT) printf "duration: %.1f s\n", tmax-tmin
    invalid = rhalf+0 + runlocked+0 + rempty+0
    printf "rows: total=%d   valid=%d   invalid=%d [half=%d unlocked=%d empty=%d]\n",
           total+0, nA+0, invalid, rhalf+0, runlocked+0, rempty+0
    if (pla) { printf "plla seen (branch=true):"; for (k in plc)  printf " %s=%d", k, plc[k];  print "" }
    if (plb) { printf "pllb seen (branch=true):"; for (k in plbc) printf " %s=%d", k, plbc[k]; print "" }
    print  "--- all values in ns ---"
    stat("[skip-first-1min]", nC+0, sC+0, ssC+0, mnC+0, mxC+0)
    stat("[recent-2min]",     nD+0, sD+0, ssD+0, mnD+0, mxD+0)
    stat("[all]",             nA+0, sA+0, ssA+0, mnA+0, mxA+0)
    if (!haveT) print "NOTE: no usable 'unix' column - time-window summaries unavailable"
  }
' "$LOG" "$LOG"
