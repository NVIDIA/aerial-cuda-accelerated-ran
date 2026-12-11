#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""Read GPU-specific constants from the captures instead of hard-coding them.

Two questions need device constants:
  - peak DRAM bandwidth (GB/s)  -> the DRAM speed-of-light ceiling
  - SM count, GPU/chip name     -> context / reporting

Rather than trust a pre-configured ``peak_dram_bw_gbps``, derive them from the
artifacts that were just captured:

  Nsight Systems SQLite  ``TARGET_INFO_GPU`` (chipName, name, smCount, and -- on
                         some nsys versions -- a memory-bandwidth column).
  Nsight Compute report  the ``details`` page exposes the device's peak memory
                         bandwidth + name + SM count (this is the value NCU
                         itself uses as the 100% line for Memory SOL%, so it is
                         the authoritative peak for roofline parity).

``resolve_device_info`` merges across a sweep's load points, preferring NCU for
peak bandwidth (roofline parity) and nsys for chip/SM identity, and records the
source of each field. An explicit config value always wins (treated as an
override) -- everything else is auto-derived.
"""

from __future__ import annotations

import csv
import io
import re
import shutil
import sqlite3
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# Nsight Systems SQLite
# ---------------------------------------------------------------------------

def from_nsys_sqlite(path: str) -> Dict[str, Any]:
    """GPU identity (+ bandwidth if the nsys version stores it) from one db."""
    info: Dict[str, Any] = {}
    p = Path(path)
    if not p.exists() or p.suffix != ".sqlite":
        return info
    try:
        conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
    except sqlite3.Error:
        try:
            conn = sqlite3.connect(str(p))
        except sqlite3.Error:
            return info
    try:
        cur = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' "
            "AND name='TARGET_INFO_GPU'")
        if cur.fetchone() is None:
            return info
        cur = conn.execute("SELECT * FROM TARGET_INFO_GPU LIMIT 1")
        cols = [d[0] for d in cur.description]
        row = cur.fetchone()
        if not row:
            return info
        rec = {c: row[i] for i, c in enumerate(cols)}
        lc = {c.lower(): c for c in cols}

        def first(*names: str) -> Optional[Any]:
            for n in names:
                c = lc.get(n.lower())
                if c is not None and rec.get(c) not in (None, ""):
                    return rec[c]
            return None

        name = first("name", "chipName")
        if name:
            info["gpu_name"] = str(name)
        chip = first("chipName")
        if chip:
            info["chip_name"] = str(chip)
        sm = first("smCount", "multiprocessorCount", "smCounts")
        if sm is not None:
            try:
                info["sm_count"] = int(sm)
            except (TypeError, ValueError):
                pass
        # Device capacity columns. These give a denominator for the memory
        # headroom axis and a ceiling for the achieved-clock read-back without
        # needing nvidia-smi, which is not available when analysis runs off-host.
        for key, cols in (
            ("total_memory_bytes", ("totalMemory", "totalMem", "globalMemorySize")),
            ("l2_cache_bytes", ("l2CacheSize",)),
            ("max_clock_mhz", ("clockRate",)),
            ("max_warps_per_sm", ("maxWarpsPerSm",)),
            # The per-SM budgets a launch competes for. Together with a
            # kernel's block shape, register count and shared-memory request
            # they say how many of its CTAs fit on one SM at once, which is
            # what separates "this kernel left the SMs empty because its grid
            # is small" from "because each CTA is expensive" -- two findings
            # with different fixes that a breadth number alone conflates.
            #
            # Queried rather than tabulated per architecture. A table of
            # register-file sizes by compute capability is a table that is
            # wrong about the next part, and this one is sitting in the
            # capture already.
            ("max_registers_per_sm", ("maxRegistersPerSm",)),
            ("max_shmem_per_sm", ("maxShmemPerSm",)),
            ("max_blocks_per_sm", ("maxBlocksPerSm",)),
            ("threads_per_warp", ("threadsPerWarp",)),
        ):
            val = first(*cols)
            if val is None:
                continue
            try:
                num = float(val)
            except (TypeError, ValueError):
                continue
            if key == "max_clock_mhz":
                # nsys stores clockRate in Hz; some versions use kHz.
                num = num / 1e6 if num > 1e8 else (num / 1e3 if num > 1e5 else num)
                info[key] = round(num, 1)
            else:
                info[key] = int(num)

        # Some nsys versions expose a raw memory-bandwidth column (bytes/s).
        bw = first("memoryBandwidth", "dramBandwidth", "memBandwidth")
        if bw is not None:
            try:
                bw = float(bw)
                # heuristic: bytes/s -> GB/s; if already GB/s leave as-is
                info["peak_dram_bw_gbps"] = bw / 1e9 if bw > 1e6 else bw
            except (TypeError, ValueError):
                pass
    except sqlite3.Error:
        pass
    finally:
        conn.close()
    return info


# ---------------------------------------------------------------------------
# Nsight Compute report (details page)
# ---------------------------------------------------------------------------

_NUM_RX = re.compile(r"[-+]?\d[\d,]*\.?\d*")


def _to_float(s: str) -> Optional[float]:
    try:
        return float(s.replace(",", ""))
    except ValueError:
        return None


def _ncu_peak_from_sol(path: str, ncu_bin: str = "ncu") -> Optional[float]:
    """Device peak DRAM BW (GB/s) from NCU's own SpeedOfLight definition.

    NCU computes ``gpu__dram_throughput.pct = dram__bytes.sum.per_second /
    peak * 100``, so ``peak = per_second / (pct/100)`` is exact (modulo the
    printed rounding) and **independent of how loaded the profiled kernels
    are** -- unlike the achieved Memory Throughput, which is meaningless for
    the near-idle warm-up kernels these reports often contain. We take the
    median over kernels with a meaningful DRAM load (pct > 1%) so low-load
    rounding can't skew the estimate. Returns None if the metrics are absent.
    """
    if not (shutil.which(ncu_bin) or Path(ncu_bin).exists()):
        return None
    bw_col = "dram__bytes.sum.per_second"
    pct_col = "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed"
    try:
        proc = subprocess.run(
            [ncu_bin, "--import", str(path), "--csv", "--page", "raw",
             "--metrics", f"{bw_col},{pct_col}"],
            check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, timeout=60)
    except (subprocess.SubprocessError, OSError):
        return None
    ests: List[float] = []
    unit_bw = "gbyte/s"
    try:
        for r in csv.DictReader(io.StringIO(proc.stdout)):
            bw_s = (r.get(bw_col) or "").strip()
            pct_s = (r.get(pct_col) or "").strip()
            bw = _to_float(bw_s)
            pct = _to_float(pct_s)
            if bw is None:
                # NCU emits a units row (e.g. "Gbyte/s") right after the header.
                if bw_s and "/s" in bw_s.lower():
                    unit_bw = bw_s.lower()
                continue
            if pct is None or pct <= 1.0:
                continue
            peak = bw / (pct / 100.0)
            if "tbyte" in unit_bw:
                peak *= 1000.0
            elif "mbyte" in unit_bw:
                peak /= 1000.0
            elif unit_bw == "byte/s":
                peak /= 1e9
            ests.append(peak)
    except (csv.Error, ValueError, TypeError, OverflowError):
        return None
    if not ests:
        return None
    ests.sort()
    return ests[len(ests) // 2]   # median


def from_ncu_report(path: str, ncu_bin: str = "ncu") -> Dict[str, Any]:
    """Peak DRAM BW (GB/s), device name and SM count from an .ncu-rep.

    Uses the NCU ``details`` CSV. The peak memory bandwidth printed there is the
    GB/s figure NCU uses as the Memory SOL 100% reference, so it matches the
    roofline used by the per-kernel analysis.
    """
    info: Dict[str, Any] = {}
    p = Path(path)
    if not p.exists() or p.suffix != ".ncu-rep":
        return info
    if not (shutil.which(ncu_bin) or Path(ncu_bin).exists()):
        return info
    try:
        proc = subprocess.run(
            [ncu_bin, "--import", str(p), "--csv", "--page", "details"],
            check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, timeout=60)
    except (subprocess.SubprocessError, OSError):
        return info

    text = proc.stdout
    # Structured pass: parse the CSV and look at (Metric Name, Value, Unit).
    try:
        reader = csv.DictReader(io.StringIO(text))
        for r in reader:
            mn = (r.get("Metric Name") or "").strip()
            mv = (r.get("Metric Value") or "").strip()
            mu = (r.get("Metric Unit") or "").strip().lower()
            ml = mn.lower()
            if not mn:
                continue
            if "peak_dram_bw_gbps" not in info and (
                    "memory" in ml and ("peak" in ml or "max" in ml)
                    and ("bandwidth" in ml or "byte/s" in mu or "gbyte" in mu)):
                v = _to_float(mv)
                if v is not None:
                    # normalize to GB/s
                    if "tbyte" in mu:
                        v *= 1000.0
                    elif "byte/s" in mu and v > 1e6:
                        v /= 1e9
                    info["peak_dram_bw_gbps"] = v
            if "sm_count" not in info and (
                    ml in ("sm count", "number of sms")
                    or "multiprocessor" in ml):
                v = _to_float(mv)
                if v is not None:
                    info["sm_count"] = int(v)
            if "gpu_name" not in info and "device name" in ml and mv:
                info["gpu_name"] = mv.strip('"')
    except (csv.Error, ValueError, TypeError, OverflowError):
        pass

    # The details page rarely names an explicit "peak memory bandwidth" metric
    # (and a loose text scan misfires on rule-description prose -- it once
    # picked a stray "114" out of an advisory sentence). Derive the peak from
    # NCU's own SOL ratio instead: exact, and robust to near-idle kernels.
    if "peak_dram_bw_gbps" not in info:
        peak = _ncu_peak_from_sol(path, ncu_bin)
        if peak is not None:
            info["peak_dram_bw_gbps"] = peak
    return info


# ---------------------------------------------------------------------------
# Merge across a sweep
# ---------------------------------------------------------------------------

def resolve_device_info(
        nsys_paths: List[str],
        ncu_paths: List[str],
        ncu_bin: str = "ncu",
        overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Merge device info from all captures.

    Precedence: explicit ``overrides`` (config) > NCU (peak BW / roofline) >
    nsys (identity). Returns the resolved fields plus a ``_source`` map naming
    where each value came from.
    """
    overrides = {k: v for k, v in (overrides or {}).items() if v is not None}
    out: Dict[str, Any] = {}
    src: Dict[str, str] = {}

    def take(d: Dict[str, Any], source: str, keys: List[str]) -> None:
        for k in keys:
            if k in out or d.get(k) is None:
                continue
            out[k] = d[k]
            src[k] = source

    # NCU first for peak bandwidth (roofline parity) + identity.
    for pth in ncu_paths:
        take(from_ncu_report(pth, ncu_bin), f"ncu:{Path(pth).name}",
             ["peak_dram_bw_gbps", "sm_count", "gpu_name"])
    # nsys for chip/SM identity (and bandwidth if NCU missed it). The capacity
    # columns come only from nsys: they are the denominators for the memory
    # axis and the achieved-clock read-back.
    for pth in nsys_paths:
        take(from_nsys_sqlite(pth), f"nsys:{Path(pth).name}",
             ["gpu_name", "chip_name", "sm_count", "peak_dram_bw_gbps",
              "total_memory_bytes", "l2_cache_bytes", "max_clock_mhz",
              "max_warps_per_sm", "max_registers_per_sm", "max_shmem_per_sm",
              "max_blocks_per_sm", "threads_per_warp"])

    # explicit config overrides win.
    for k, v in overrides.items():
        out[k] = v
        src[k] = "config"

    out["_source"] = src
    return out
