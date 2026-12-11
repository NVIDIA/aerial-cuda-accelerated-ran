#!/usr/bin/env python3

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

"""usage: kpi_report.py [--skip SEC] NODE=FILE.csv ... [--gp72 NODE=FILE.csv ...]
                     [--sma NODE=FILE.csv ...] [--journal NODE=FILE.txt ...]

Summarize kpi_collect.py CSVs, comparator logs and servo journal dumps.
Read-only; normally run by kpi_test.sh.

Arguments:
  NODE=FILE.csv          kpi_collect.py CSV of node NODE

Options:
  --skip SEC             drop the first SEC seconds of every series (e.g. a
                         load-onset transient)
  --gp72 NODE=FILE.csv   following files: dpll_comparator_logger.sh CSVs from
                         a server (GP72 - GNSS 1PPS on the DPLL TDC)
  --sma NODE=FILE.csv    following files: the same logger's CSVs from a client
                         (SMA server - client 1PPS)
  --journal NODE=FILE    following files: servo journal dumps (ts2phc, ptp4l,
                         phc2sys)
  -h, --help             show this help

Stats per series (ns): n, min, max, mean, std, p2p, |x| p99, |x| max,
MTIE(1/10/100 s) over windows of real duration (sample timestamps; a gap in the
record shortens a window, never stretches it).

Example:
  kpi_report.py server=kpi.csv --gp72 server=gp72.csv --journal server=journal.txt
"""
import csv, re, sys
from typing import Callable

from kpi_metrics import TOL, mtie, stats


def row(name: str, v: "list[float]", t: "list[float]") -> None:
    s = stats(v)
    if not s:
        print(f"  {name:<34} no data")
        return
    n, lo, hi, m, sd, pp, p99, mx = s
    mt = " ".join(f"{(x if x is not None else float('nan')):7.0f}"
                  for x in (mtie(v, t, tau) for tau in (1, 10, 100)))
    print(f"  {name:<34} {n:5d} {lo:8.0f} {hi:8.0f} {m:9.1f} {sd:8.1f} {pp:8.0f} {p99:8.0f} {mx:8.0f}   {mt}")


def timed(pairs):
    """[(t or None, ...)] past the first --skip s; any unknown t -> 1 Hz by index."""
    if any(p[0] is None for p in pairs):
        pairs = [(float(i),) + tuple(p[1:]) for i, p in enumerate(pairs)]
    return [p for p in pairs if p[0] - pairs[0][0] > skip - TOL] if skip and pairs else pairs


def fnum(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def load(path, tk):
    p = timed([(fnum(r.get(tk)), r) for r in csv.DictReader(open(path))])
    return [r for _, r in p], [t for t, _ in p]


def col(rows: "list[dict]", ts: "list[float]", k: str,
        f: Callable[[str], float] = float) -> "tuple[list, list[float]]":
    sel = [(f(r[k]), t) for r, t in zip(rows, ts) if r.get(k) not in ("", None)]
    return [x for x, _ in sel], [t for _, t in sel]


hdr = (f"  {'series (ns)':<34} {'n':>5} {'min':>8} {'max':>8} {'mean':>9} {'std':>8} {'p2p':>8} "
       f"{'|x|p99':>8} {'|x|max':>8}   MTIE 1s   10s    100s")
groups = {"": [], "--gp72": [], "--sma": [], "--journal": []}
cur, skip, argv = "", 0, sys.argv[1:]
if not argv or "-h" in argv or "--help" in argv:
    print(__doc__)
    sys.exit(0 if argv else 2)
it = iter(argv)
for a in it:
    if a == "--skip":
        v = next(it, "")
        if not (v.isascii() and v.isdigit()):
            sys.exit(f"--skip needs whole seconds, got {v!r}")
        skip = int(v)
    elif a in groups:
        cur = a
    elif a.startswith("-"):
        print(f"unknown arg: {a}\n" + __doc__.split("\n\n", 1)[0], file=sys.stderr)
        sys.exit(2)
    elif "=" in a:
        groups[cur].append(a)
    else:
        sys.exit(f"expected NODE=FILE, got {a!r}")
if skip:
    print(f"(first {skip} s of every series skipped)")
for a in groups[""]:
    node, path = a.split("=", 1)
    rows, ts = load(path, "mono")
    print(f"\n== {node}: {path}  ({len(rows)} s)")
    print(hdr)
    row("CLOCK_REALTIME - NIC PHC", *col(rows, ts, "sys_phc_ns"))
    g, gt = col(rows, ts, "gp52_ns")
    row("CLOCK_REALTIME @ GP52 1PPS edge", g, gt)
    if g:
        m = sum(g) / len(g)
        row("  same, mean removed", [x - m for x in g], gt)
    row("ptp4l master_offset", *col(rows, ts, "ptp_off_ns"))
    row("chrony last offset", *col(rows, ts, "chrony_off_ns"))
    sk = col(rows, ts, "gp72_skipped", int)[0]
    er = col(rows, ts, "gp72_err", int)[0]
    ev = col(rows, ts, "gp52_events", int)[0]
    if sk:
        evs = f"{ev[-1] - ev[0]} in {len(rows)} s" if ev else "n/a"
        print(f"  GP72 skipped pulses in window: {sk[-1] - sk[0]}   last_error!=0 samples: "
              f"{sum(1 for x in er if x)}   GP52 events: {evs}")
for opt, what, label in (("--gp72", "GP72 comparator", "GP72 - GNSS 1PPS (DPLL TDC)"),
                         ("--sma", "SMA comparator", "SMA server - client 1PPS (TDC)")):
    for a in groups[opt]:
        node, path = a.split("=", 1)
        rows, ts = load(path, "unix")
        # The SMA comparator uses PLLA/TDC as a passive phase detector between
        # two clocks PLLA does not control. Its TDC data remains valid while
        # PLLA alternates between 0x40 and fast-lock/holdover 0x42; require a
        # valid branch and locked client PLLB in that state. GP72 keeps the
        # stricter logger lock verdict.
        def comparator_valid(r):
            return r.get("lock") == "locked" or (
                opt == "--sma" and r.get("plla") == "0x42"
                and r.get("pllb") == "0x44")

        def passive_tdc_live(index):
            r = rows[index]
            if not (opt == "--sma" and r.get("plla") == "0x42"
                    and r.get("pllb") == "0x44"):
                return True
            nearby = rows[max(0, index - 5):index + 6]
            codes = {sample.get("code") for sample in nearby
                     if sample.get("plla") == "0x42"
                     and sample.get("pllb") == "0x44"
                     and sample.get("code") not in ("", None)}
            return len(codes) > 1

        ok = [(float(r["phase_ns"]), t) for index, (r, t) in
              enumerate(zip(rows, ts))
              if r.get("branch") == "true" and comparator_valid(r)
              and passive_tdc_live(index)
              and r.get("phase_ns") not in ("", "nan")]
        print(f"\n== {node} {what}: {path}  ({len(rows)} samples)")
        print(hdr)
        row(label, [x for x, _ in ok], [t for _, t in ok])
        print(f"  samples excluded (unlocked / half-cycle / unreadable): {len(rows) - len(ok)}")
for a in groups["--journal"]:
    node, path = a.split("=", 1)
    print(f"\n== {node} servo journal: {path}")
    print(hdr)
    series, summ = {}, {}
    for ln in open(path):
        t = fnum(ln.split(" ", 1)[0])        # -o short-unix stamp
        # s2 locked, s3 locked stable (ts2phc 4.4); the bracket with a dot is the
        # program's own uptime stamp, not the journal's [pid].
        m = re.search(r"(\w+)\[\d+\.\d+\]: (.*?)\s*offset\s+(-?\d+) s(\d) freq\s+([-+]?\d+)", ln)
        if m and m.group(4) in ("2", "3"):
            key = f"{m.group(1)} {m.group(2)}".strip()
            series.setdefault(key, []).append((t, int(m.group(3)), int(m.group(5))))
            continue
        m = re.search(r"\] (CLOCK_REALTIME )?rms\s+(\d+) max\s+(\d+) freq\s+([-+]?\d+) \+/-\s+(\d+)", ln)
        if m:
            k = "phc2sys REALTIME<-PHC" if m.group(1) else "ptp4l PHC<-master"
            summ.setdefault(k, []).append((t,) + tuple(int(m.group(i)) for i in (2, 3, 4, 5)))
    for k in sorted(series):
        s = timed(series[k])
        st = [p[0] for p in s]
        row(f"{k} offset"[:34], [p[1] for p in s], st)
        row(f"{k} freq (ppb)"[:34], [p[2] for p in s], st)
    for k in sorted(summ):
        s = timed(summ[k])
        st = [p[0] for p in s]
        print(f"  {k}: {len(s)} 1 s summaries")
        row(f"  {k} rms"[:34], [p[1] for p in s], st)
        row(f"  {k} max |offset|"[:34], [p[2] for p in s], st)
        row(f"  {k} freq (ppb)"[:34], [p[3] for p in s], st)
        row(f"  {k} freq +/- (ppb)"[:34], [p[4] for p in s], st)
