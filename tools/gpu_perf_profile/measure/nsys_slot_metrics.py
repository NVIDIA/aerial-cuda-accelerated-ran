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

"""Slot-level GPU metrics from an Nsight Systems capture.

This module is the data layer for ``utilization_analyzer.py``. It reads an
``nsys``-exported SQLite database (or a ``.nsys-rep`` it exports on the fly)
and provides three things needed to answer the utilization
questions (see ``docs/methodology_measurement.md``):

1. **Duty cycle + idle-gap classification** (the temporal axis ``D``).
   Over the CUPTI kernel intervals, per slot, it separates idle time into
   *end-of-slot slack* (work finished early, waiting for the next slot ->
   excess capacity) vs *inter-kernel gaps* (serialization / dependency ->
   inefficiency). Slots are defined by NVTX ranges when available, else by a
   fixed slot period / budget.

2. **Resource speed-of-light time series** (the throughput axis ``S``).
   SM active %, SM issue %, DRAM GB/s and %, L2 %, PCIe GB/s, tensor %.
   Sector-based (Blackwell / GB20x) scaling is applied to byte/GB-s counters
   exactly as ``nsys_parser._scale_metric_value`` does (x32 sectors->bytes).

3. A **busy-only mask** so ``S`` can be summarized *while the GPU is busy*
   rather than diluted by idle samples.

The kernel-interval and GPU-metric SQL schemas mirror what
``tools/batchProcessNsysCaptures/nsys_parser.py`` reads
(``CUPTI_ACTIVITY_KIND_KERNEL``, ``GPU_METRICS`` +
``TARGET_INFO_GPU_METRICS``, ``TARGET_INFO_GPU.chipName``,
``NVTX_EVENTS``); we query the DB directly to avoid pulling in the parser's
large CLI/Bokeh surface.
"""

from __future__ import annotations
if not __package__:
    raise SystemExit('run this as a module, from the tool directory: '
                     'PYTHONPATH=.. python3 -m gpu_perf_profile.measure.nsys_slot_metrics')

import os
import re
import shutil
import sqlite3
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


from ..common import slot_grid as sg  # noqa: E402


# ---------------------------------------------------------------------------
# DB open / export
# ---------------------------------------------------------------------------

def ensure_sqlite(path: str | Path, nsys_bin: str = "nsys") -> Path:
    """Return a path to a SQLite DB for *path*.

    Accepts an existing ``.sqlite``/``.db`` directly, or exports a
    ``.nsys-rep`` to a sibling ``.sqlite`` (cached: skipped if it already
    exists and is newer than the report).
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"nsys input not found: {p}")
    if p.suffix.lower() in (".sqlite", ".db"):
        return p
    if p.suffix.lower() == ".nsys-rep":
        out = p.with_suffix(".sqlite")
        if out.exists() and out.stat().st_mtime >= p.stat().st_mtime:
            return out
        exe = shutil.which(nsys_bin) or nsys_bin
        cmd = [exe, "export", "--type", "sqlite", "--force-overwrite", "true",
               "-o", str(out), str(p)]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True)
        if proc.returncode != 0 or not out.exists():
            raise RuntimeError(
                f"nsys export failed for {p}: "
                f"{proc.stderr.strip() or proc.stdout.strip()}")
        return out
    raise ValueError(f"Unsupported nsys input extension: {p.suffix}")


def open_db(path: str | Path, nsys_bin: str = "nsys") -> sqlite3.Connection:
    """A row-keyed connection to *path*, exporting a .nsys-rep first if needed."""
    sqlite_path = ensure_sqlite(path, nsys_bin=nsys_bin)
    conn = sqlite3.connect(str(sqlite_path))
    conn.row_factory = sqlite3.Row
    return conn


def _has_table(conn: sqlite3.Connection, name: str) -> bool:
    cur = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name=?", (name,))
    return cur.fetchone() is not None


def _has_column(conn: sqlite3.Connection, table: str, column: str) -> bool:
    """Whether *table* has *column*, for the columns nsys does not always emit.

    Which fields land in the kernel table depends on what the capture traced,
    so a SELECT naming one that is absent is a plain OperationalError that
    aborts the whole read. Asking first costs one pragma per table.
    """
    if not _has_table(conn, table):
        return False
    try:
        rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    except sqlite3.Error:
        return False
    return any(str(r[1]) == column for r in rows)


def get_chip_name(conn: sqlite3.Connection) -> Optional[str]:
    """The GPU's chip name as nsys recorded it, or None if it did not."""
    if not _has_table(conn, "TARGET_INFO_GPU"):
        return None
    try:
        row = conn.execute(
            "SELECT chipName FROM TARGET_INFO_GPU LIMIT 1").fetchone()
        return row[0] if row and row[0] else None
    except sqlite3.Error:
        return None


def is_sector_based(conn: sqlite3.Connection) -> bool:
    """Blackwell / GB-series store DRAM/L2/L1 counters in 32 B sectors.

    Chip-name based, so it is necessarily coarse: it is right for every
    ``dram__``/``lts__``/``l1tex__`` sector counter on a GB part, but it is
    NOT a statement about every counter on such a part. In particular the
    C2C counters are byte-based on GB20B -- see ``is_c2c_proxy``, which
    callers must consult before applying the sector conversion.
    """
    chip = get_chip_name(conn)
    return bool(chip and chip.upper().startswith("GB"))


# Marker that the capture config puts in the display name of a DRAM row that
# is actually fed from the chip-to-chip link rather than a DRAM counter.
_C2C_MARKER = "(c2c)"


def is_c2c_proxy(metric_name: str) -> bool:
    """True when a "DRAM ..." row is really the C2C chip-to-chip proxy.

    GB20B (the DGX Spark GB10 die) exposes no ``dram__`` counter at all, so
    the DRAM rows in the n1x pass configs are fed from
    ``ctc__{rx,tx}_bytes_data_user``. Those counters are BYTE-based, whereas
    ``dram__sectors_op_*`` on a discrete GB part is sector-based, so the 32 B
    conversion must not be applied to them even though ``is_sector_based`` is
    true for the chip and the row is named "DRAM" (it is named that way
    deliberately, so the DRAM logical metrics resolve on both platforms).

    The capture config signals this by putting "(C2C)" in the display name;
    TARGET_INFO_GPU_METRICS carries only ``metricName``, so the name is the
    only in-band channel available.
    """
    return _C2C_MARKER in (metric_name or "").lower()


def dram_bytes_metric_ids(
    conn: sqlite3.Connection
) -> Tuple[Optional[int], Optional[int], int, bool]:
    """Resolve the DRAM read/write ``[Bytes]`` rows and their byte scale.

    Returns ``(read_id, write_id, bytes_per_unit, is_proxy)``. Handles both
    forms of the row:

      ``DRAM Read Bandwidth [Bytes]``        dram__sectors_op_read,
                                             32 B per unit on a GB chip
      ``DRAM Read Bandwidth (C2C) [Bytes]``  ctc__rx_bytes_data_user,
                                             already bytes, so 1 per unit

    Callers must use the returned scale rather than applying
    ``is_sector_based`` themselves, which is what makes the C2C proxy come
    out in the right units. ``(None, None, 1, False)`` if neither is present.
    """
    try:
        rows = conn.execute(
            "SELECT metricId, metricName FROM TARGET_INFO_GPU_METRICS").fetchall()
    except sqlite3.Error:
        return None, None, 1, False
    read_id = write_id = None
    proxy = False
    for mid, mname in rows:
        nm = (mname or "").lower()
        if "dram" not in nm or "bytes" not in nm:
            continue
        if "read" in nm and read_id is None:
            read_id = int(mid)
            proxy = proxy or is_c2c_proxy(mname)
        elif "write" in nm and write_id is None:
            write_id = int(mid)
            proxy = proxy or is_c2c_proxy(mname)
    if read_id is None and write_id is None:
        return None, None, 1, False
    scale = 1 if proxy else (_BYTES_PER_SECTOR if is_sector_based(conn) else 1)
    return read_id, write_id, scale, proxy


_BYTES_PER_SECTOR = 32


# ---------------------------------------------------------------------------
# Kernel intervals
# ---------------------------------------------------------------------------

@dataclass
class KernelIntervals:
    """Every kernel's start and end, as parallel arrays.

    Arrays rather than a list of objects because the union-of-intervals and
    per-slot bucketing downstream are vectorised over them.
    """
    starts: np.ndarray            # ns, int64
    ends: np.ndarray              # ns, int64
    names: List[str] = field(default_factory=list)
    #: CTAs per launch (gridX*gridY*gridZ), or an empty list when the capture
    #: was read without geometry or the export has no grid columns. Empty
    #: rather than a list of ones: "this launch covered the whole device" and
    #: "we did not ask" are different statements and only one of them is a
    #: measurement.
    ctas: List[Optional[int]] = field(default_factory=list)
    #: The rest of the launch shape, on the same terms as ``ctas``: threads
    #: per CTA, registers per thread, and static plus dynamic shared memory
    #: in bytes. Read together with the grid because they are the other half
    #: of the same question -- the grid says how many CTAs there are to
    #: place, these say how many of them will fit on an SM at once.
    threads: List[Optional[int]] = field(default_factory=list)
    regs: List[Optional[int]] = field(default_factory=list)
    shmem: List[Optional[int]] = field(default_factory=list)

    @property
    def n(self) -> int:
        """How many kernels."""
        return int(self.starts.size)

    @property
    def span(self) -> Tuple[int, int]:
        """(first start, last end) in ns, or (0, 0) if there are no kernels."""
        if self.n == 0:
            return (0, 0)
        return (int(self.starts.min()), int(self.ends.max()))


def get_kernel_intervals(
    conn: sqlite3.Connection,
    start_ns: Optional[int] = None,
    end_ns: Optional[int] = None,
    with_names: bool = False,
    demangled: bool = False,
    with_geometry: bool = False,
) -> KernelIntervals:
    """Return CUPTI kernel (start, end) intervals, sorted by start.

    ``demangled`` prefers ``demangledName`` over ``shortName``. Several workload
    kernels carry their channel token only in the namespace or the parameter
    types that ``shortName`` strips -- ``fused_dmrs`` is PDSCH solely by its
    ``pdschDmrsDescr`` argument -- so channel attribution needs the long name.
    Delay-kernel matching wants the short one, hence the default.

    ``with_geometry`` reads the launch shape: ``gridX/Y/Z`` into
    :attr:`KernelIntervals.ctas`, and the block shape, register count and
    shared-memory request into the fields beside it. The grid says how far
    across the device a launch can reach -- a kernel that occupies a stretch
    of the timeline with a handful of CTAs and one that occupies the same
    stretch with a full grid draw the same bar and are not the same demand on
    the machine. The others say how much of an SM each of those CTAs costs,
    which is what separates a launch that left the machine idle because its
    grid was small from one that did so because its CTAs were expensive.

    Each shape column is taken only if the export has it, and independently
    of the others, because the set of columns nsys writes moves between
    versions and a missing ``registersPerThread`` should cost the register
    term rather than the whole read.
    """
    if not _has_table(conn, "CUPTI_ACTIVITY_KIND_KERNEL"):
        return KernelIntervals(np.array([], dtype=np.int64),
                               np.array([], dtype=np.int64), [])
    cols = "k.start AS s, k.end AS e"
    # Launch geometry is optional in two directions: the caller may not want
    # it, and an export may not carry it. Both end in ctas=None per kernel
    # rather than in an exception or a fabricated grid.
    def _have(*names: str) -> bool:
        return with_geometry and all(
            _has_column(conn, "CUPTI_ACTIVITY_KIND_KERNEL", c) for c in names)

    want_geom = _have("gridX", "gridY", "gridZ")
    want_block = _have("blockX", "blockY", "blockZ")
    want_regs = _have("registersPerThread")
    want_shmem = _have("staticSharedMemory", "dynamicSharedMemory")
    if want_geom:
        cols += ", k.gridX AS gx, k.gridY AS gy, k.gridZ AS gz"
    if want_block:
        cols += ", k.blockX AS bx, k.blockY AS by_, k.blockZ AS bz"
    if want_regs:
        cols += ", k.registersPerThread AS rpt"
    if want_shmem:
        cols += (", k.staticSharedMemory AS ssm, "
                 "k.dynamicSharedMemory AS dsm")
    join = ""
    name_sel = ""
    if with_names and _has_table(conn, "StringIds"):
        # shortName -> StringIds.value
        name_sel = ", si.value AS kname"
        join = "LEFT JOIN StringIds si ON k.shortName = si.id"
        if demangled:
            name_sel = ", COALESCE(dn.value, si.value) AS kname"
            join += " LEFT JOIN StringIds dn ON k.demangledName = dn.id"
    where = []
    if start_ns is not None:
        where.append(f"k.start >= {int(start_ns)}")
    if end_ns is not None:
        where.append(f"k.start <= {int(end_ns)}")
    wc = (" WHERE " + " AND ".join(where)) if where else ""
    q = (f"SELECT {cols}{name_sel} FROM CUPTI_ACTIVITY_KIND_KERNEL k "
         f"{join}{wc} ORDER BY k.start")
    starts: List[int] = []
    ends: List[int] = []
    names: List[str] = []
    ctas: List[Optional[int]] = []
    threads: List[Optional[int]] = []
    regs: List[Optional[int]] = []
    shmem: List[Optional[int]] = []

    def _prod(row, *keys) -> Optional[int]:
        try:
            v = 1
            for k in keys:
                v *= int(row[k])
            return v
        except (TypeError, ValueError):
            return None

    for row in conn.execute(q):
        starts.append(int(row["s"]))
        ends.append(int(row["e"]))
        if with_names:
            names.append(row["kname"] if "kname" in row.keys() and row["kname"]
                         else "")
        if want_geom:
            ctas.append(_prod(row, "gx", "gy", "gz"))
        if want_block:
            threads.append(_prod(row, "bx", "by_", "bz"))
        if want_regs:
            try:
                regs.append(int(row["rpt"]))
            except (TypeError, ValueError):
                regs.append(None)
        if want_shmem:
            try:
                shmem.append(int(row["ssm"]) + int(row["dsm"]))
            except (TypeError, ValueError):
                shmem.append(None)
    return KernelIntervals(
        np.asarray(starts, dtype=np.int64),
        np.asarray(ends, dtype=np.int64),
        names,
        ctas,
        threads,
        regs,
        shmem,
    )


def merge_intervals(
    starts: Sequence[int], ends: Sequence[int]
) -> List[Tuple[int, int]]:
    """Merge possibly-overlapping [start, end) intervals (concurrent kernels)."""
    if len(starts) == 0:
        return []
    order = np.argsort(np.asarray(starts))
    s = np.asarray(starts)[order]
    e = np.asarray(ends)[order]
    merged: List[Tuple[int, int]] = []
    cur_s, cur_e = int(s[0]), int(e[0])
    for i in range(1, len(s)):
        si, ei = int(s[i]), int(e[i])
        if si <= cur_e:
            cur_e = max(cur_e, ei)
        else:
            merged.append((cur_s, cur_e))
            cur_s, cur_e = si, ei
    merged.append((cur_s, cur_e))
    return merged


def busy_ns(merged: List[Tuple[int, int]]) -> int:
    return int(sum(e - s for s, e in merged))


# ---------------------------------------------------------------------------
# workload work window (trim leading/trailing delay-kernel padding)
# ---------------------------------------------------------------------------

# The workload testbench surrounds the workload pipeline with spin "delay" kernels:
# the inter-iteration ``gpu_us_delay`` (CUDA kernel ``delay_kernel_us``), the
# per-channel start-delay kernels, the PUSCH ``delayKernel``, the trailing
# per-slot slot-boundary padding delay, plus ``sleep_kernel`` /
# ``delay_ns_wait_until``. These hold the timeline but do no workload compute, so
# when they *lead* or *trail* the pipeline they must not widen the analysis
# window (they would dilute duty cycle / SOL with idle-like padding). Interior
# delay kernels that overlap real workload work are left untouched (unavoidable).
#
# The list itself lives in ``slot_grid``, which is also where the dashboard
# gets its fence/wait/work classification from. Two copies of "what counts as
# a pacing kernel" is one copy too many: a name added here and not there would
# be trimmed from the analysis window and still drawn as compute.
_DELAY_KERNEL_PATTERNS: Tuple[str, ...] = sg.DELAY_KERNELS
_DELAY_RX = re.compile("|".join(_DELAY_KERNEL_PATTERNS), re.IGNORECASE)


# A pattern that matches nothing, for a workload with no named pacing kernel.
# Returned instead of None so the result is safe to hand to every delay_rx
# consumer here (``work_intervals`` / ``compute_duty_cycle`` dereference it).
NO_DELAY_RX = re.compile(r"(?!)")


def compile_delay_rx(patterns: Optional[Tuple[str, ...]]) -> re.Pattern:
    """Compile a workload's pacing-kernel pattern set for ``delay_rx``.

    The pattern set is per-workload (a CUDA-graph-paced workload has no named
    spin kernel), so it is supplied by the workload adapter rather than being a
    module constant. ``None``/empty yields :data:`NO_DELAY_RX`, i.e. every
    kernel counts as work and nothing is trimmed.
    """
    if not patterns:
        return NO_DELAY_RX
    return re.compile("|".join(patterns), re.IGNORECASE)


def is_delay_kernel(
    name: Optional[str],
    delay_rx: Optional[re.Pattern] = _DELAY_RX,
) -> bool:
    """True if *name* is one of the workload's timeline-padding delay kernels."""
    if delay_rx is None:
        return False
    return bool(name) and bool(delay_rx.search(name))


def work_window(
    kern: KernelIntervals,
    delay_rx: Optional[re.Pattern] = _DELAY_RX,
) -> Optional[Tuple[int, int]]:
    """Return ``(start, end)`` ns spanning the first..last *workload* kernel.

    A "workload" kernel is any kernel whose resolved name is **not** a delay /
    padding kernel (see ``_DELAY_KERNEL_PATTERNS``). The returned window starts
    at the first non-delay kernel and ends at the last non-delay kernel, so any
    leading or trailing delay-kernel padding falls outside it. Interior delay
    kernels stay inside the window and are intentionally kept (they overlap
    real workload work and are unavoidable).

    Returns ``None`` when names are unavailable (cannot classify) or every
    kernel is a delay kernel (nothing to anchor on) -- callers should then fall
    back to the full capture span.

    ``delay_rx=None`` classifies every kernel as work, i.e. no trimming, which
    is what a workload with no named pacing kernel needs.
    """
    if kern.n == 0 or not kern.names or len(kern.names) != kern.n:
        return None
    # Unnamed kernels are treated as work (conservative: do not trim what we
    # cannot positively identify as padding).
    is_work = np.array([not is_delay_kernel(n, delay_rx) for n in kern.names], dtype=bool)
    if not is_work.any():
        return None
    starts = kern.starts[is_work]
    ends = kern.ends[is_work]
    return int(starts.min()), int(ends.max())


def work_intervals(
    kern: KernelIntervals,
    delay_rx: re.Pattern = _DELAY_RX,
) -> Tuple[np.ndarray, np.ndarray]:
    """``(starts, ends)`` of the non-pacing (real compute) kernels.

    Falls back to every kernel when names are unavailable, so a nameless
    capture keeps its pre-existing behavior rather than reporting no work.
    When names are present and every kernel is a pacing kernel, the result is
    empty: that capture did no work, and counting the spinners would report
    their duty cycle as compute.
    """
    if kern.n == 0 or not kern.names or len(kern.names) != kern.n:
        return kern.starts, kern.ends
    wk = np.array([not bool(n) or not delay_rx.search(n)
                   for n in kern.names], dtype=bool)
    return kern.starts[wk], kern.ends[wk]


def clip_kernels(
    kern: KernelIntervals,
    window: Optional[Tuple[int, int]],
) -> KernelIntervals:
    """Drop kernels that fall entirely outside *window*.

    Kernels overlapping the window (including interior delay kernels) are kept
    as-is; only the leading/trailing padding that does not intersect
    ``[start, end)`` is removed. ``window=None`` returns *kern* unchanged.
    """
    if window is None or kern.n == 0:
        return kern
    w0, w1 = window
    keep = (kern.ends > w0) & (kern.starts < w1)

    def _kept(seq):
        # An absent column stays absent rather than becoming a list of Nones:
        # every consumer tests the list for emptiness to mean "not read".
        return [v for v, k in zip(seq, keep) if k] if seq else []

    return KernelIntervals(kern.starts[keep], kern.ends[keep],
                           _kept(kern.names), _kept(kern.ctas),
                           _kept(kern.threads), _kept(kern.regs),
                           _kept(kern.shmem))


# ---------------------------------------------------------------------------
# NVTX ranges (slot boundaries)
# ---------------------------------------------------------------------------

def get_nvtx_ranges(
    conn: sqlite3.Connection, name_pattern: str
) -> List[Tuple[int, int]]:
    """Return (start, end) of NVTX ranges whose text matches *name_pattern*.

    Matching is a case-insensitive substring/regex on the resolved NVTX text.
    """
    if not _has_table(conn, "NVTX_EVENTS"):
        return []
    # NVTX text can be inline (text column) or interned (textId -> StringIds).
    has_si = _has_table(conn, "StringIds")
    text_expr = "n.text"
    join = ""
    if has_si:
        text_expr = "COALESCE(n.text, si.value)"
        join = "LEFT JOIN StringIds si ON n.textId = si.id"
    q = (f"SELECT n.start AS s, n.end AS e, {text_expr} AS txt "
         f"FROM NVTX_EVENTS n {join} "
         f"WHERE n.end IS NOT NULL AND n.start IS NOT NULL")
    try:
        rows = conn.execute(q).fetchall()
    except sqlite3.Error:
        return []
    rx = re.compile(name_pattern, re.IGNORECASE)
    out: List[Tuple[int, int]] = []
    for r in rows:
        txt = r["txt"] or ""
        if rx.search(str(txt)):
            out.append((int(r["s"]), int(r["e"])))
    out.sort(key=lambda t: t[0])
    return out


# ---------------------------------------------------------------------------
# Slot windows within a pattern-wide NVTX range
# ---------------------------------------------------------------------------

# The workload NVTX scope emits ONE ``CUPHY_PHY_CHANNELS`` range per pattern, not one
# per slot, so treating each NVTX range as a slot yields n_slots=1 and a
# pattern-wide average that hides the per-slot structure entirely (and leaves
# slot_budget_us inert, since a 10-slot range is never shorter than one slot
# budget). When the range is long enough to hold several slots, split it.
_SLOT_SEGMENT_MIN_RATIO = 1.5


_SLOT_PHASE_STEPS = 200


def _best_slot_phase(
    merged: List[Tuple[int, int]],
    win_s: int,
    win_e: int,
    budget: int,
) -> int:
    """Offset into ``[win_s, win_e)`` that best aligns slot boundaries to gaps.

    The NVTX range does not open on a slot boundary -- the host pushes it
    before the first kernel lands -- so tiling naively from ``win_s`` shears
    every slot by that lead-in and smears one slot's work across two windows.
    Rather than hard-coding a workload's pacing structure, pick the phase that
    minimizes the amount of work time straddling a boundary: real slot
    boundaries fall in the quiet gaps between slots, so the true phase is the
    one that cuts through the least work.
    """
    if not merged or budget <= 0:
        return 0
    best_phase = 0
    best_cut = None
    step = max(1, budget // _SLOT_PHASE_STEPS)
    for phase in range(0, budget, step):
        cut = 0
        for s, e in merged:
            if e <= win_s or s >= win_e:
                continue
            # work time lost to boundaries strictly inside this interval
            first = ((s - win_s - phase) // budget) + 1
            last = (e - win_s - phase - 1) // budget
            for k in range(int(first), int(last) + 1):
                b = win_s + phase + k * budget
                if s < b < e:
                    cut += min(b - s, e - b)
        if best_cut is None or cut < best_cut:
            best_cut = cut
            best_phase = phase
        if cut == 0:
            break
    return int(best_phase)


def segment_slot_windows(
    nvtx_ranges: List[Tuple[int, int]],
    slot_budget_ns: Optional[int],
    pattern_len: Optional[int] = None,
    merged: Optional[List[Tuple[int, int]]] = None,
) -> Tuple[List[Tuple[int, int]], bool]:
    """Split pattern-wide NVTX ranges into per-slot windows.

    Returns ``(windows, segmented)``. A range is segmented only when a slot
    budget is known and the range is at least
    ``_SLOT_SEGMENT_MIN_RATIO * slot_budget`` long -- i.e. it demonstrably
    spans more than one slot. Otherwise the range is returned as-is, so a
    per-slot NVTX scope (one range per slot) is left untouched.

    Slot count comes from the range span, capped at ``pattern_len`` when that
    is known, so a capture holding fewer slots than a full pattern does not
    get padded with phantom empty slots. ``merged`` (work intervals) is used
    to phase-align the tiling; without it the tiling starts at the range start.

    The inferred alignment is a fallback. Emitting one NVTX range per slot in
    the workload's scope build removes the guesswork entirely.
    """
    if not nvtx_ranges:
        return [], False
    if not slot_budget_ns or slot_budget_ns <= 0:
        return list(nvtx_ranges), False

    budget = int(slot_budget_ns)
    out: List[Tuple[int, int]] = []
    segmented = False
    for s, e in nvtx_ranges:
        span = e - s
        if span < _SLOT_SEGMENT_MIN_RATIO * budget:
            out.append((s, max(e, s + budget)))
            continue
        phase = _best_slot_phase(merged or [], s, e, budget)
        n = max(1, int((span - phase) // budget))
        if pattern_len and int(pattern_len) > 1:
            n = min(n, int(pattern_len))
        segmented = True
        for i in range(n):
            ws = s + phase + i * budget
            out.append((ws, ws + budget))
    return out, segmented


#: Per-slot 'D'/'S'/'U' roles from a TDD pattern string.
#:
#: Re-exported rather than defined here. The dashboard labels the slot band
#: under its kernel timeline with the same roles this labels ``per_slot``
#: duty with, and the two have to be the same labelling -- including its
#: refusal to label a slot count that does not match the pattern length.
tdd_slot_roles = sg.tdd_slot_roles


# ---------------------------------------------------------------------------
# Duty cycle + gap classification
# ---------------------------------------------------------------------------

@dataclass
class SlotDuty:
    """One slot window's busy/idle decomposition (work kernels only)."""
    index: int
    role: Optional[str]                # 'D' | 'S' | 'U' | None
    busy_ns: int                       # workload work, pacing kernels excluded
    busy_incl_pacing_ns: int           # busy including pacing/delay kernels
    leading_ns: int                    # window start -> first work kernel
    trailing_ns: int                   # last work kernel -> window end
    interior_ns: int                   # gaps between work kernels
    span_ns: int

    @property
    def duty_cycle(self) -> float:
        return (self.busy_ns / self.span_ns) if self.span_ns > 0 else 0.0

    def to_dict(self) -> Dict[str, Any]:
        d = self.__dict__.copy()
        d["duty_cycle"] = self.duty_cycle
        return d


@dataclass
class DutyCycleResult:
    """The D axis: how much of each slot the GPU was busy, and where the idle went.

    Busy time is a union of kernel intervals, so overlapping kernels are not
    double-counted. The idle decomposition splits the remainder into
    lead-in, gaps between kernels, and end slack.
    """
    duty_cycle: float                 # mean busy / slot_budget across slots
    busy_ns: int                      # total busy union over all slots
    span_ns: int                      # total analyzed span (slots * budget, or capture span)
    n_slots: int
    slot_budget_ns: Optional[int]
    # idle decomposition (fractions of total idle)
    end_slack_fraction: float         # structural (leading+trailing) idle
    inter_kernel_fraction: float      # idle between kernels within active span
    total_idle_ns: int
    end_slack_ns: int
    inter_kernel_ns: int
    # per-slot busy time distribution (ns)
    slot_busy_ns: List[float] = field(default_factory=list)
    method: str = "window"            # 'nvtx' | 'period' | 'window'
    largest_gap_ns: float = 0.0
    # --- pacing-kernel accounting -----------------------------------------
    # The testbench holds the slot timeline with single-warp spin kernels
    # (delay_kernel_us, delay_ns_wait_until, ...). Counting those as "busy"
    # overstates the duty cycle several-fold at high load -- they are grid
    # 1x1x1 / block 32x1x1, i.e. one warp on one SM, doing no PHY compute.
    # ``duty_cycle`` above therefore covers WORK kernels only; the pre-existing
    # all-kernel figure is kept here so a run can be compared against reports
    # produced before the split.
    duty_cycle_incl_pacing: float = 0.0
    busy_incl_pacing_ns: int = 0
    pacing_exclusive_ns: int = 0      # pacing time overlapping no work kernel
    # leading/trailing split of end_slack_ns (end_slack_fraction keeps their sum)
    leading_ns: int = 0
    trailing_ns: int = 0
    leading_fraction: float = 0.0     # of total idle
    trailing_fraction: float = 0.0    # of total idle
    # per-slot decomposition, present only when slot windows are resolvable
    per_slot: List[SlotDuty] = field(default_factory=list)
    slots_segmented: bool = False     # a pattern-wide NVTX range was split
    slot_roles_reason: Optional[str] = None   # why roles are unlabelled, if so
    # The resolved windows and their D/S/U roles, for callers that re-slice
    # the trace per slot. Not serialised: per_slot already carries each span.
    windows: List[Tuple[int, int]] = field(default_factory=list)
    roles: List[Optional[str]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        d = self.__dict__.copy()
        # keep slot_busy_ns out of the flat summary; expose count only
        d["slot_busy_samples"] = len(self.slot_busy_ns)
        d.pop("slot_busy_ns", None)
        d.pop("windows", None)
        d.pop("roles", None)
        d["per_slot"] = [s.to_dict() for s in self.per_slot]
        return d


def _slot_decompose(
    merged: List[Tuple[int, int]],
    win_s: int,
    win_e: int,
) -> Tuple[int, int, int, int]:
    """For one slot window, return (busy, leading, trailing, interior_idle).

    leading = window start -> first kernel; trailing = last kernel -> window
    end; interior_idle = gaps between kernels. Leading and trailing are kept
    apart because they mean different things: leading is control-plane launch
    latency ahead of the first kernel, trailing is unused slot budget. Callers
    that want the pre-existing "structural slack" figure add the two.
    """
    parts = [(max(s, win_s), min(e, win_e)) for s, e in merged
             if e > win_s and s < win_e]
    parts = [(s, e) for s, e in parts if e > s]
    if not parts:
        return 0, 0, max(0, win_e - win_s), 0
    parts.sort()
    busy = sum(e - s for s, e in parts)
    first_s = parts[0][0]
    last_e = parts[-1][1]
    leading = max(0, first_s - win_s)
    trailing = max(0, win_e - last_e)
    active_span = last_e - first_s
    interior = max(0, active_span - busy)
    return int(busy), int(leading), int(trailing), int(interior)


def compute_duty_cycle(
    kern: KernelIntervals,
    slot_budget_ns: Optional[int] = None,
    nvtx_ranges: Optional[List[Tuple[int, int]]] = None,
    slot_period_ns: Optional[int] = None,
    pattern_len: Optional[int] = None,
    tdd_pattern: Optional[str] = None,
    delay_rx: re.Pattern = _DELAY_RX,
) -> DutyCycleResult:
    """Compute duty cycle and classify idle time.

    The duty cycle covers **work** kernels only: the testbench's timeline
    pacing kernels (see ``_DELAY_KERNEL_PATTERNS``) are single-warp spinners
    that hold the slot boundary without doing PHY compute, and including them
    overstates the duty cycle by 2-6x at high load. The all-kernel figure is
    still reported as ``duty_cycle_incl_pacing``.

    Resolution order for slot windows:
      1. *nvtx_ranges* (preferred). A range longer than one slot budget is
         split into per-slot windows (``segment_slot_windows``), since the
         workload NVTX scope wraps the whole pattern in a single range; a per-slot
         scope is used as-is. Window end is extended to
         ``range_start + slot_budget_ns`` when a budget is given and the range
         is shorter, so trailing slack is measured against the deadline.
      2. *slot_period_ns* or *slot_budget_ns* -- bin kernels into fixed-width
         windows starting at the first kernel.
      3. neither -- a single window over the whole capture span; idle is
         reported but cannot be split into end-slack vs inter-kernel.

    ``tdd_pattern`` (e.g. ``dddsuudddd``) labels each resolved slot D/S/U.
    """
    if kern.n == 0:
        return DutyCycleResult(0.0, 0, 0, 0, slot_budget_ns,
                               float("nan"), float("nan"), 0, 0, 0,
                               method="empty")
    merged_all = merge_intervals(kern.starts, kern.ends)
    # Work-only intervals. Without names every kernel counts as work, which
    # keeps a nameless capture behaving exactly as it did before this split.
    merged = merge_intervals(*work_intervals(kern, delay_rx))
    # Slots are placed on work kernels; a capture with none still has its
    # pacing timeline, so slots follow that and only the work figures are zero.
    placed = merged or merged_all
    t0, t1 = kern.span

    windows: List[Tuple[int, int]] = []
    method = "window"
    segmented = False
    if nvtx_ranges:
        method = "nvtx"
        windows, segmented = segment_slot_windows(
            nvtx_ranges, slot_budget_ns, pattern_len, placed)
    elif slot_period_ns or slot_budget_ns:
        method = "period"
        period = int(slot_period_ns or slot_budget_ns)
        if period <= 0:
            period = max(1, t1 - t0)
        n = int((t1 - t0) // period) + 1
        for i in range(n):
            ws = t0 + i * period
            we = ws + (int(slot_budget_ns) if slot_budget_ns else period)
            # only keep windows that contain kernels
            if any(e > ws and s < we for s, e in placed):
                windows.append((ws, we))
    else:
        windows.append((t0, t1))

    tot_busy = 0
    tot_lead = 0
    tot_trail = 0
    tot_inter = 0
    tot_span = 0
    tot_busy_all = 0
    slot_busy: List[float] = []
    duty_vals: List[float] = []
    duty_all_vals: List[float] = []
    roles, roles_reason = tdd_slot_roles(tdd_pattern, len(windows))
    per_slot: List[SlotDuty] = []
    for i, (ws, we) in enumerate(windows):
        b, ld, tr, it = _slot_decompose(merged, ws, we)
        b_all, _, _, _ = _slot_decompose(merged_all, ws, we)
        win_span = we - ws
        tot_busy += b
        tot_lead += ld
        tot_trail += tr
        tot_inter += it
        tot_span += win_span
        tot_busy_all += b_all
        slot_busy.append(float(b))
        if win_span > 0:
            duty_vals.append(b / win_span)
            duty_all_vals.append(b_all / win_span)
        per_slot.append(SlotDuty(
            index=i, role=roles[i] if i < len(roles) else None,
            busy_ns=b, busy_incl_pacing_ns=b_all, leading_ns=ld,
            trailing_ns=tr, interior_ns=it, span_ns=int(win_span)))

    tot_struct = tot_lead + tot_trail
    total_idle = tot_struct + tot_inter
    if method == "window":
        # A single window spanning first->last kernel has no slot boundary, so
        # leading/trailing slack is trivially ~0 and idle cannot be honestly
        # split into end-slack vs inter-kernel. Report as unknown (NaN).
        end_frac = float("nan")
        inter_frac = float("nan")
        lead_frac = float("nan")
        trail_frac = float("nan")
    elif total_idle > 0:
        end_frac = tot_struct / total_idle
        inter_frac = tot_inter / total_idle
        lead_frac = tot_lead / total_idle
        trail_frac = tot_trail / total_idle
    else:
        end_frac = 0.0
        inter_frac = 0.0
        lead_frac = 0.0
        trail_frac = 0.0

    duty = float(np.mean(duty_vals)) if duty_vals else 0.0
    duty_all = float(np.mean(duty_all_vals)) if duty_all_vals else 0.0
    # Pacing time that overlaps no work kernel: the part of the all-kernel
    # busy union that the work-only union does not cover.
    pacing_excl = max(0, tot_busy_all - tot_busy)

    # largest single inter-kernel gap (diagnostic)
    largest_gap = 0.0
    for i in range(1, len(merged)):
        g = merged[i][0] - merged[i - 1][1]
        if g > largest_gap:
            largest_gap = float(g)

    return DutyCycleResult(
        duty_cycle=duty,
        busy_ns=tot_busy,
        span_ns=tot_span,
        n_slots=len(windows),
        slot_budget_ns=int(slot_budget_ns) if slot_budget_ns else None,
        end_slack_fraction=end_frac,
        inter_kernel_fraction=inter_frac,
        total_idle_ns=int(total_idle),
        end_slack_ns=int(tot_struct),
        inter_kernel_ns=int(tot_inter),
        slot_busy_ns=slot_busy,
        method=method,
        largest_gap_ns=largest_gap,
        duty_cycle_incl_pacing=duty_all,
        busy_incl_pacing_ns=int(tot_busy_all),
        pacing_exclusive_ns=int(pacing_excl),
        leading_ns=int(tot_lead),
        trailing_ns=int(tot_trail),
        leading_fraction=lead_frac,
        trailing_fraction=trail_frac,
        per_slot=per_slot,
        slots_segmented=segmented,
        slot_roles_reason=roles_reason,
        windows=list(windows),
        roles=list(roles),
    )


# ---------------------------------------------------------------------------
# GPU metric time series
# ---------------------------------------------------------------------------

# Logical metric -> (regex patterns over TARGET_INFO_GPU_METRICS.metricName,
#                    kind). Patterns are tried in order; first match wins.
# kind: 'pct'  -> value already 0..100, used directly as SOL.
#       'gbps' -> bandwidth; scaled to GB/s (x32 sectors on GB chips, x1e-9).
#       'count'-> dimensionless average (e.g. warps in flight).
_METRIC_CATALOG: List[Tuple[str, List[str], str]] = [
    ("sm_active_pct",   [r"^sms?\s*active", r"sm__cycles_active"], "pct"),
    ("sm_issue_pct",    [r"^sm\s*issue", r"sm__inst_executed"], "pct"),
    ("tensor_pct",      [r"tensor.*active", r"pipe_tensor"], "pct"),
    # Composite speed-of-light rollups (pass-3/4 sol-rollup configs). These are
    # nsys customMetricDefinitions that mirror NCU's roofline SOL counters
    # exactly (sm__throughput / l1tex__throughput / lts__throughput /
    # gpu__compute_memory_throughput .avg.pct_of_peak_sustained_elapsed).
    ("sm_sol_pct",      [r"^sm\s*throughput", r"sm__throughput"], "pct"),
    ("l1tex_pct",       [r"l1tex\s*throughput", r"l1tex__throughput",
                         r"^l1\s*throughput"], "pct"),
    ("l2_agg_pct",      [r"^l2\s*throughput", r"lts__throughput",
                         r"vidl2\s*throughput"], "pct"),
    ("mem_sol_pct",     [r"compute[\s_-]*memory\s*throughput",
                         r"^memory\s*throughput",
                         r"compute_memory_throughput"], "pct"),
    ("gr_active_pct",   [r"^gr\s*(engine\s*)?active", r"gr__cycles_active"], "pct"),
    ("compute_warps",   [r"compute warps in flight",
                         r"warps_active_shader_cs"], "count"),
    # Per-functional-unit compute % (for the utilization time-series tab; the
    # summary axes above use a subset). compute_warps_pct is the % view of the
    # warps-in-flight counter (the 'count' entry above keeps the Avg view).
    ("compute_warps_pct", [r"compute warps in flight.*throughput\s*%"], "pct"),
    ("sm_warp_slot_pct",  [r"sm\s*warp\s*slot.*throughput\s*%",
                           r"warp\s*slot\s*utilization.*throughput\s*%"], "pct"),
    # SM Issue IPC (active): instructions issued per *active* SMSP cycle
    # (peak = 1). The memory-contention discriminator -- when DRAM/L2 is busy
    # but IPC(active) is low, warps are resident yet stalled on memory rather
    # than issuing. Distinct from "SM Issue [Throughput %]" (per *elapsed*
    # cycle): IPC(active) isolates "are resident warps actually issuing".
    ("sm_ipc_active",     [r"sm\s*issue.*ipc\s*\(active\)",
                           r"inst\s*executed.*ipc\s*\(active\)",
                           r"ipc\s*\(active\)"], "ipc"),
    ("dram_read_gbps",  [r"dram.*read.*gb/s"], "gbps"),
    ("dram_write_gbps", [r"dram.*write.*gb/s"], "gbps"),
    ("dram_read_pct",   [r"dram.*read.*(throughput\s*%|\[%\])"], "pct"),
    ("dram_write_pct",  [r"dram.*write.*(throughput\s*%|\[%\])"], "pct"),
    # L2 lookup-miss sectors: the second, independent DRAM-traffic estimate.
    # lts__t_sectors_lookup_miss_realtime x 32 B is the L2 -> memory demand,
    # and unlike the C2C rows it is available on GB20B *and* on discrete GB
    # parts, so it cross-checks whichever DRAM source the platform exposes.
    # Aggregate only -- the direction split lts__t_sectors_op_{read,write}_
    # realtime is NCU-only on GB10 (see docs/nsys_gb10x_metric_set.md), so
    # there is no R/W breakdown to be had here.
    ("l2_miss_gbps",    [r"^l2\s*miss\s*sectors.*gb/s"], "gbps"),
    ("l2_miss_pct",     [r"^l2\s*miss\s*sectors.*(throughput\s*%|\[%\])"], "pct"),
    ("l2_read_pct",     [r"l2.*read.*(throughput\s*%|\[%\])",
                         r"lts.*read.*(throughput\s*%|\[%\])"], "pct"),
    ("l2_write_pct",    [r"l2.*write.*(throughput\s*%|\[%\])",
                         r"lts.*write.*(throughput\s*%|\[%\])"], "pct"),
    # Additional per-functional-unit memory % (cross-pass: L1 miss + L1 sectors
    # in pass1/2, L2-from-L1TEX + SysL2 in pass2/4, L2 hit rate, PCIe %).
    ("l1_miss_pct",       [r"l1.*lookup\s*miss.*(throughput\s*%|\[%\])"], "pct"),
    ("l1_sectors_pct",    [r"^l1\s*sectors.*(throughput\s*%|\[%\])"], "pct"),
    ("l2_from_l1tex_pct", [r"l2\s*sectors\s*from\s*l1tex.*(throughput\s*%|\[%\])"], "pct"),
    ("sysl2_pct",         [r"sysl2.*throughput.*(%|\[%\])",
                           r"sys\s*l2.*throughput.*(%|\[%\])"], "pct"),
    ("l2_hit_pct",        [r"l2\s*hit\s*rate(?!\s*from).*(ratio\s*%|\[%\])"], "pct"),
    ("pcie_rx_pct",       [r"pcie.*(rx|read).*(throughput\s*%|\[%\])"], "pct"),
    ("pcie_tx_pct",       [r"pcie.*(tx|write).*(throughput\s*%|\[%\])"], "pct"),
    ("pcie_rx_gbps",    [r"pcie.*(rx|read).*gb/s"], "gbps"),
    ("pcie_tx_gbps",    [r"pcie.*(tx|write).*gb/s"], "gbps"),
    # SM execution-pipe instruction-issue % (pass-5/6 sm-pipes configs). Each
    # is one SM datapath's realtime instruction throughput sampled as its own
    # timeline -- the per-pipe breakdown NCU only exposes per-kernel. Names
    # mirror the pass-5/6 config metric names ("FMA Pipe [Throughput %]" ...).
    ("pipe_fma_pct",            [r"^fma\s*pipe.*(throughput\s*%|\[%\])"], "pct"),
    ("pipe_fmaheavy_pct",       [r"fma[\s-]*heavy\s*pipe.*(throughput\s*%|\[%\])"], "pct"),
    ("pipe_fmaheavy_active_pct",[r"fma[\s-]*heavy\s*active.*(throughput\s*%|\[%\])"], "pct"),
    ("pipe_aluheavy_pct",       [r"alu[\s-]*heavy\s*pipe.*(throughput\s*%|\[%\])"], "pct"),
    ("pipe_alu64b_pct",         [r"alu\s*64b\s*pipe.*(throughput\s*%|\[%\])"], "pct"),
    ("pipe_xu_pct",             [r"^xu\s*pipe.*(throughput\s*%|\[%\])"], "pct"),
    ("pipe_uniform_pct",        [r"uniform\s*pipe.*(throughput\s*%|\[%\])"], "pct"),
    ("pipe_tensor_pct",         [r"tensor\s*pipe.*(throughput\s*%|\[%\])"], "pct"),
    # Tensor FP/int subpipe split (gb20y pass-6 only; GB20x does not expose
    # these counters). "Tensor HMMA Pipe" cannot be claimed by
    # pipe_tensor_pct above because \s* spans whitespace, not "HMMA".
    ("pipe_tensor_hmma_pct",    [r"tensor\s*hmma\s*pipe.*(throughput\s*%|\[%\])"], "pct"),
    ("pipe_tensor_imma_pct",    [r"tensor\s*imma\s*pipe.*(throughput\s*%|\[%\])"], "pct"),
    ("pipe_inst_all_pct",       [r"sm\s*inst\s*executed.*(throughput\s*%|\[%\])"], "pct"),
    # CONCURRENT warp-stall reasons (pass-7..11 gb20x-wsr-*.config). nsys
    # GPU-metric sampling of smsp__average_warps_issue_stalled_<reason>_per_
    # issue_active across the real, all-channels-concurrent run -- the live
    # counterpart to NCU's isolated-replay stall_breakdown. The metricNames
    # are the wsr config's display names + the "[Warps]" subMetric. kind
    # "stall" = a dimensionless per-issue-active warps-stalled ratio (raw
    # passthrough); the analyzer normalises across reasons to a % breakdown.
    # Memory-LATENCY: long_scoreboard. Memory-BANDWIDTH: mio/lg/tex throttle.
    ("stall_long_scoreboard",   [r"long\s*scoreboard"], "stall"),
    ("stall_short_scoreboard",  [r"short\s*scoreboard"], "stall"),
    ("stall_lg_throttle",       [r"\blg\s*throttle"], "stall"),
    ("stall_mio_throttle",      [r"\bmio\s*throttle"], "stall"),
    ("stall_tex_throttle",      [r"\btex\s*throttle"], "stall"),
    ("stall_math_pipe_throttle",[r"math\s*pipe\s*throttle"], "stall"),
    ("stall_membar",            [r"memory\s*barrier", r"\bmembar"], "stall"),
    ("stall_barrier",           [r"^barrier\b", r"(?<!memory )\bbarrier\s*\[warps\]"], "stall"),
    ("stall_drain",             [r"^drain\b", r"\bdrain\s*\[warps\]"], "stall"),
    ("stall_no_instruction",    [r"no\s*instruction"], "stall"),
    ("stall_dispatch_stall",    [r"dispatch\s*stall"], "stall"),
    ("stall_branch_resolving",  [r"branch\s*resolving"], "stall"),
    ("stall_sleeping",          [r"^sleeping\b", r"\bsleeping\s*\[warps\]"], "stall"),
    ("stall_misc",              [r"^misc\b", r"\bmisc\s*\[warps\]"], "stall"),
    ("stall_wait",              [r"^wait\b", r"\bwait\s*\[warps\]"], "stall"),
    ("stall_not_selected",      [r"not\s*selected"], "stall"),
    ("stall_selected",          [r"(?<!not )\bselected\s*\[warps\]", r"^selected\b"], "stall"),
]


def _list_metric_ids(conn: sqlite3.Connection) -> Dict[int, str]:
    if not _has_table(conn, "TARGET_INFO_GPU_METRICS"):
        return {}
    out: Dict[int, str] = {}
    for row in conn.execute(
            "SELECT metricId, metricName FROM TARGET_INFO_GPU_METRICS"):
        out[int(row[0])] = str(row[1])
    return out


# Submetric tokens that disqualify a candidate from being read as a percent
# (these are alternate views of the *same* counter exposed as extra subMetrics,
# e.g. SM Issue exposes "Throughput %", "IPC (active)", "IPC (elapsed)").
_NON_PCT_TOKENS = ("ipc", "per cycle", "per second", "gb/s", "bytes",
                   "sector", "mhz", "warps per", "avg warps", "cycles",
                   "requests", "prim", "pixels")


def _filter_submetric(cands: List[Tuple[int, str]],
                      kind: str) -> List[Tuple[int, str]]:
    """Pick the candidate(s) whose subMetric matches the requested ``kind``.

    A single base counter can appear under several metricIds, one per subMetric
    (Throughput %, GB/s, Bytes, IPC ...). The shortest-name heuristic alone is
    not enough to disambiguate (e.g. "SM Issue [IPC (active)]" can be shorter
    than "SM Issue [Throughput %]"), so filter by subMetric semantics first.
    """
    low = [(m, n, n.lower()) for m, n in cands]
    if kind == "pct":
        pref = [(m, n) for m, n, l in low
                if "throughput %" in l or "[%]" in l or "ratio %" in l
                or "occupancy %" in l or l.rstrip().endswith("%")]
        if pref:
            return pref
        keep = [(m, n) for m, n, l in low
                if not any(tok in l for tok in _NON_PCT_TOKENS)]
        return keep or [(m, n) for m, n, _ in low]
    if kind == "gbps":
        pref = [(m, n) for m, n, l in low if "gb/s" in l]
        return pref or [(m, n) for m, n, _ in low]
    if kind == "count":
        keep = [(m, n) for m, n, l in low
                if "throughput %" not in l and "gb/s" not in l
                and "[%]" not in l and "bytes" not in l]
        return keep or [(m, n) for m, n, _ in low]
    if kind == "ipc":
        pref = [(m, n) for m, n, l in low if "ipc (active)" in l]
        return pref or [(m, n) for m, n, l in low if "ipc" in l] \
            or [(m, n) for m, n, _ in low]
    if kind == "stall":
        # Prefer the "[Warps]" subMetric; exclude any throughput-%/byte views.
        pref = [(m, n) for m, n, l in low if "[warps]" in l or "warps" in l]
        keep = pref or [(m, n) for m, n, l in low
                        if "throughput %" not in l and "gb/s" not in l
                        and "[%]" not in l and "bytes" not in l]
        return keep or [(m, n) for m, n, _ in low]
    return [(m, n) for m, n, _ in low]


def _resolve_metric_ids(
    id_to_name: Dict[int, str]
) -> Dict[str, Tuple[int, str, str]]:
    """Map logical name -> (metricId, metricName, kind)."""
    resolved: Dict[str, Tuple[int, str, str]] = {}
    for logical, patterns, kind in _METRIC_CATALOG:
        cands: List[Tuple[int, str]] = []
        for pat in patterns:
            rx = re.compile(pat, re.IGNORECASE)
            cands = [(mid, nm) for mid, nm in id_to_name.items()
                     if rx.search(nm)]
            if cands:
                break
        cands = _filter_submetric(cands, kind)
        if not cands:
            continue
        # among the right-kind candidates, prefer the shortest (base) name
        best = min(cands, key=lambda t: len(t[1]))
        resolved[logical] = (best[0], best[1], kind)
    return resolved


def _scale_value(values: np.ndarray, metric_name: str, kind: str,
                 sector_based: bool) -> np.ndarray:
    """Scale raw GPU_METRICS values to display units.

    Mirrors nsys_parser._scale_metric_value: sector counters on GB chips are
    x32 (sector -> bytes); '[GB/s]' submetrics are then x1e-9.
    """
    v = values.astype(float)
    if kind == "pct":
        return v
    if kind == "stall":
        # Raw per-issue-active warps-stalled ratio. No sector/byte scaling --
        # the metricName ("Long Scoreboard (L1TEX) [Warps]") contains "l1",
        # which must NOT trigger the sector x32 path below.
        return np.clip(v, 0.0, None)
    lname = metric_name.lower()
    is_percent = ("throughput %" in lname or "[%]" in lname
                  or metric_name.endswith(" %"))
    is_sector = ("sector" in lname or "dram" in lname or "lts" in lname
                 or "l2" in lname or "l1" in lname)
    # The C2C proxy rows are named "DRAM ..." on purpose so the DRAM logical
    # metrics resolve, but ctc__*_bytes_data_user counts bytes, not sectors.
    if sector_based and is_sector and not is_percent and not is_c2c_proxy(lname):
        v = v * 32.0
    if "gb/s" in lname:
        v = v * 1e-9
    return np.clip(v, 0.0, None)


@dataclass
class MetricSeries:
    """One nsys GPU-metric counter over time, scaled to its unit.

    ``logical`` is this tool's name for the counter, ``metric_name`` the one
    nsys used, and ``kind`` says whether values are percentages or GB/s.
    """
    logical: str
    metric_name: str
    kind: str
    timestamps: np.ndarray
    values: np.ndarray            # scaled
    busy_mask: np.ndarray         # bool, True where sample falls in a kernel


def _busy_mask(timestamps: np.ndarray,
               merged: List[Tuple[int, int]]) -> np.ndarray:
    if not merged or timestamps.size == 0:
        return np.zeros(timestamps.size, dtype=bool)
    starts = np.array([s for s, _ in merged], dtype=np.int64)
    ends = np.array([e for _, e in merged], dtype=np.int64)
    idx = np.searchsorted(starts, timestamps, side="right") - 1
    mask = np.zeros(timestamps.size, dtype=bool)
    valid = idx >= 0
    mask[valid] = timestamps[valid] < ends[idx[valid]]
    return mask


def get_metric_series(
    conn: sqlite3.Connection,
    merged_intervals: Optional[List[Tuple[int, int]]] = None,
    start_ns: Optional[int] = None,
    end_ns: Optional[int] = None,
) -> Dict[str, MetricSeries]:
    """Extract resource SOL time series, scaled, with a busy-only mask."""
    if not _has_table(conn, "GPU_METRICS"):
        return {}
    id_to_name = _list_metric_ids(conn)
    resolved = _resolve_metric_ids(id_to_name)
    if not resolved:
        return {}
    sector_based = is_sector_based(conn)
    where_time = ""
    if start_ns is not None:
        where_time += f" AND timestamp >= {int(start_ns)}"
    if end_ns is not None:
        where_time += f" AND timestamp <= {int(end_ns)}"

    out: Dict[str, MetricSeries] = {}
    for logical, (mid, mname, kind) in resolved.items():
        q = (f"SELECT timestamp, CAST(value AS REAL) FROM GPU_METRICS "
             f"WHERE metricId = {int(mid)}{where_time} ORDER BY timestamp")
        rows = conn.execute(q).fetchall()
        if not rows:
            continue
        ts = np.array([r[0] for r in rows], dtype=np.int64)
        vals = np.array([r[1] for r in rows], dtype=float)
        vals = _scale_value(vals, mname, kind, sector_based)
        # None means "no busy filter"; an empty list means no busy time, so
        # every sample is idle.
        mask = (_busy_mask(ts, merged_intervals)
                if merged_intervals is not None else np.ones(ts.size, dtype=bool))
        out[logical] = MetricSeries(logical, mname, kind, ts, vals, mask)
    return out


def combine_total_gbps(series: Dict[str, MetricSeries],
                       read_key: str, write_key: str) -> Optional[MetricSeries]:
    """Sum aligned read+write GB/s series into a 'total' series.

    Read/write are sampled on the same metric clock so timestamps align; we
    intersect on timestamp to be safe.
    """
    r = series.get(read_key)
    w = series.get(write_key)
    if r is None and w is None:
        return None
    if r is None:
        return MetricSeries("total_gbps", "DRAM Total [GB/s]", "gbps",
                            w.timestamps, w.values, w.busy_mask)
    if w is None:
        return MetricSeries("total_gbps", "DRAM Total [GB/s]", "gbps",
                            r.timestamps, r.values, r.busy_mask)
    common, ir, iw = np.intersect1d(r.timestamps, w.timestamps,
                                    return_indices=True)
    if common.size == 0:
        return None
    total = r.values[ir] + w.values[iw]
    mask = r.busy_mask[ir]
    return MetricSeries("total_gbps", "DRAM Total [GB/s]", "gbps",
                        common, total, mask)


if __name__ == "__main__":
    import argparse
    import json

    ap = argparse.ArgumentParser(
        description="Quick dump of duty cycle + GPU metric SOL for one nsys "
                    "capture (debug helper).")
    ap.add_argument("nsys", help=".sqlite or .nsys-rep")
    ap.add_argument("--slot-budget-us", type=float, default=None)
    ap.add_argument("--nvtx", default=None,
                    help="NVTX range name pattern for slot boundaries")
    ap.add_argument("--peak-dram-bw", type=float, default=None,
                    help="GB/s, for DRAM SOL")
    ap.add_argument("--no-trim-to-work-window", "--no-trim-to-cuphy",
                    dest="no_trim_to_work_window", action="store_true",
                    help="do not narrow the window to the first..last workload "
                         "kernel (keep leading/trailing delay-kernel padding)")
    args = ap.parse_args()

    conn = open_db(args.nsys)
    kern_raw = get_kernel_intervals(conn, with_names=True)
    window = None if args.no_trim_to_work_window else work_window(kern_raw)
    kern = clip_kernels(kern_raw, window)
    merged = merge_intervals(kern.starts, kern.ends)
    budget_ns = int(args.slot_budget_us * 1000) if args.slot_budget_us else None
    nvtx = get_nvtx_ranges(conn, args.nvtx) if args.nvtx else None
    duty = compute_duty_cycle(kern, slot_budget_ns=budget_ns, nvtx_ranges=nvtx)
    w0, w1 = window if window else (None, None)
    series = get_metric_series(conn, merged_intervals=merged,
                               start_ns=w0, end_ns=w1)
    total = combine_total_gbps(series, "dram_read_gbps", "dram_write_gbps")

    print("chip:", get_chip_name(conn), "sector_based:", is_sector_based(conn))
    if window is not None:
        print(f"work window: [{w0}, {w1}] ns "
              f"(trimmed {kern_raw.n - kern.n} leading/trailing delay kernels)")
    print("kernels:", kern.n)
    print(json.dumps(duty.to_dict(), indent=2, default=float))
    print("metrics found:", sorted(series.keys()))
    for key in ("sm_active_pct", "sm_issue_pct"):
        ms = series.get(key)
        if ms is not None and ms.values.size:
            busy = ms.values[ms.busy_mask]
            arr = busy if busy.size else ms.values
            print(f"  {key}: mean={arr.mean():.1f}% p99={np.percentile(arr, 99):.1f}%")
    if total is not None and total.values.size:
        busy = total.values[total.busy_mask]
        arr = busy if busy.size else total.values
        line = f"  dram_total: mean={arr.mean():.1f} GB/s p99={np.percentile(arr, 99):.1f} GB/s"
        if args.peak_dram_bw:
            line += f"  (p99 SOL={np.percentile(arr, 99) / args.peak_dram_bw * 100:.1f}%)"
        print(line)
