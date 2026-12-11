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

"""Phase 2 nsys per-kernel latency parser.

Extracts per-kernel timing statistics from a .nsys-rep file (or a pre-exported
.sqlite) produced by ``nsys profile -t cuda``.  All GPU kernel launches are
captured unconditionally — no static kernel-name classification map is used.
This makes the output directly comparable across NN model implementations
(TensorRT, ML-based ChEst, etc.) that may introduce different kernel names.

Both stream mode (proc-mode 0) and graph mode (proc-mode 1) are supported:
``nsys profile --cuda-graph-trace node`` expands CUDA graph nodes so CUPTI
captures individual kernel launches in both modes.

Usage:
    python3 nsys_parser.py <report.nsys-rep|report.sqlite> \\
        [-o p2_kernel_latency.json] [--exclude-infra] [--top N]

Output JSON schema::

    {
      "source": "p2_PUSCH7201.nsys-rep",
      "kernel_count": 13000,
      "total_kernel_busy_us": 223640.3,
      "kernels": [
        {
          "kernel": "ldpc2_BG2_split_index_bp_x2_desc_dyn_highp_tb",
          "count": 1000,
          "latency": {
            "sum_us": 163080.1,
            "mean_us": 163.08,
            "min_us": 162.59,
            "max_us": 163.59,
            "p50_us": 163.01,
            "p90_us": 163.36,
            "p99_us": 163.46
          }
        }
      ]
    }
"""

import argparse
import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
from collections import defaultdict


# Known infrastructure / scheduling kernels that contribute no PUSCH compute.
# Excluded only when --exclude-infra is passed.
_INFRA_EXACT = frozenset({"delay_kernel_us", "graphs_empty_kernel"})
_INFRA_PREFIXES = ("convert_kernel",)


def _export_sqlite(nsys_rep: str, out_sqlite: str) -> None:
    result = subprocess.run(
        ["nsys", "export", "--type", "sqlite",
         "--force-overwrite", "true", "-o", out_sqlite, nsys_rep],
        capture_output=True, text=True, check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"nsys export failed (exit {result.returncode}):\n{result.stderr.strip()}"
        )


def _percentile(sorted_vals: list, p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = (len(sorted_vals) - 1) * p / 100.0
    lo = int(idx)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (idx - lo)


def _shorten(name: str) -> str:
    """Strip template parameters, leading return-type words, and namespace prefix."""
    # Iteratively strip innermost template brackets until stable (handles arbitrary nesting)
    prev = None
    while prev != name:
        prev = name
        name = re.sub(r'<[^<>]*>', '', name)
    # Strip argument list
    name = name.split('(')[0]
    # Drop namespace prefix (keep last component)
    name = name.split('::')[-1].strip()
    # Demangled CUDA kernels often have a leading return type (e.g. "void ").
    # Remove any single leading lowercase word followed by a space.
    name = re.sub(r'^[a-z_][a-z_0-9]* +', '', name)
    return name


def _query_kernels(sqlite_path: str) -> list:
    """Return [(display_name, duration_ns), …] for all GPU kernel launches."""
    conn = sqlite3.connect(sqlite_path)
    try:
        cur = conn.cursor()
        # Prefer demangled name (human-readable); fall back to short name.
        for name_col in ("demangledName", "shortName"):
            try:
                cur.execute(f"""
                    SELECT s.value, (k.end - k.start)
                    FROM   CUPTI_ACTIVITY_KIND_KERNEL k
                    JOIN   StringIds s ON k.{name_col} = s.id
                    WHERE  k.end > k.start
                    ORDER  BY k.start
                """)
                rows = cur.fetchall()
                if rows:
                    return rows
            except sqlite3.OperationalError:
                continue
        print("WARNING: no kernel rows found — CUPTI_ACTIVITY_KIND_KERNEL table may be "
              "empty or use an unexpected schema. Check proc-mode and nsys permissions.",
              file=sys.stderr)
        return []
    finally:
        conn.close()


def _build_stats(durations_ns: list) -> dict:
    us = sorted(d / 1000.0 for d in durations_ns)
    total = sum(us)
    return {
        "sum_us":  round(total, 3),
        "mean_us": round(total / len(us), 3),
        "min_us":  round(us[0], 3),
        "max_us":  round(us[-1], 3),
        "p50_us":  round(_percentile(us, 50), 3),
        "p90_us":  round(_percentile(us, 90), 3),
        "p99_us":  round(_percentile(us, 99), 3),
    }


def parse(report: str, exclude_infra: bool = False, top: int = 0) -> dict:
    """Parse *report* (.nsys-rep or .sqlite) and return the latency dictionary."""
    if not os.path.isfile(report):
        raise FileNotFoundError(f"Report not found: {report}")

    is_sqlite = report.endswith(".sqlite")
    tmp_ctx = tempfile.TemporaryDirectory() if not is_sqlite else None
    try:
        if is_sqlite:
            sqlite_path = report
        else:
            sqlite_path = os.path.join(tmp_ctx.name, "report.sqlite")
            print(f"Exporting {os.path.basename(report)} to SQLite …", flush=True)
            _export_sqlite(report, sqlite_path)

        print("Querying kernel launches …", flush=True)
        rows = _query_kernels(sqlite_path)
    finally:
        if tmp_ctx:
            tmp_ctx.cleanup()

    by_kernel: dict = defaultdict(list)
    for full_name, dur_ns in rows:
        short = _shorten(full_name)
        if exclude_infra:
            if short in _INFRA_EXACT or any(short.startswith(p) for p in _INFRA_PREFIXES):
                continue
        by_kernel[short].append(dur_ns)

    kernels_out = [
        {"kernel": name, "count": len(durs), "latency": _build_stats(durs)}
        for name, durs in sorted(by_kernel.items(), key=lambda x: -sum(x[1]))
    ]

    if top:
        kernels_out = kernels_out[:top]

    total_busy_us = round(sum(k["latency"]["sum_us"] for k in kernels_out), 3)

    return {
        "source": os.path.basename(report),
        "kernel_count": sum(k["count"] for k in kernels_out),
        "total_kernel_busy_us": total_busy_us,
        "kernels": kernels_out,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("report",
                        help=".nsys-rep or pre-exported .sqlite report file")
    parser.add_argument("-o", "--output", default="p2_kernel_latency.json",
                        help="Output JSON path (default: p2_kernel_latency.json)")
    parser.add_argument("--exclude-infra", action="store_true", dest="exclude_infra",
                        help="Exclude known infra kernels (delay_kernel_us, "
                             "graphs_empty_kernel, convert_kernel)")
    parser.add_argument("--top", type=int, default=0,
                        help="Keep only the top N kernels by total GPU time (default: all)")
    args = parser.parse_args()

    try:
        result = parse(args.report, exclude_infra=args.exclude_infra, top=args.top)
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)

    n = result["kernel_count"]
    total = result["total_kernel_busy_us"]
    unique = len(result["kernels"])
    print(f"Wrote {unique} unique kernels ({n} total launches, "
          f"{total:.1f} µs busy) → {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
