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

"""The NCU report reader: an ``.ncu-rep``/CSV on disk into a tidy frame.

Why the code is here and not imported
-------------------------------------
It came from ``tools/batchProcessNcuCaptures/ncu_parser.py``, which
``utilization_analyzer`` imported directly. That import was invisible until the
measurement half was copied into a tree on its own, where it failed -- and
failed quietly, because the import is guarded: a release read every nsys
capture correctly and reported ``ncu.available = False`` for every NCU report
it was handed, which looks exactly like a run that was given no NCU data.

What is vendored is only the reading layer ``utilization_analyzer`` calls -- six
entry points and the three helpers and two tables behind them. The rest of
that module is batch orchestration and its own bokeh panels, which this tool
never calls, and none of the closure touches ``viz_common``. So the copy costs
a few hundred lines and removes the last sibling-tool dependency that changed
what a release could measure.

Copying is how two implementations of a thing start, so the copy does not
stand alone: ``tests/test_ncu_reader.py`` compares every function here against
``ncu_parser``'s whenever that module is importable, which in the development
tree is always and in a release is never. Drift is a test failure there rather
than a discrepancy someone eventually notices in a customer's numbers.
"""
from __future__ import annotations

import io
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

__all__ = ['load_report', 'detect_kernel_col', 'pivot_ncu_long_to_wide',
           'resolve_metric_columns', 'normalize_ncu_df', 'get_duration_ns']

# ---- metric name patterns --------------------------------------------------- #
_METRIC_PATTERNS: Dict[str, List[str]] = {
    "duration_ns": [
        r"gpu__time_duration\.sum",
    ],
    "duration_ui": [
        r"^Duration\s*\[?[nu]?s\]?",
        r"^Duration$",
    ],
    # DRAM byte counters. NCU exposes two flavours:
    #   - Pre-Blackwell: ``dram__bytes_*.sum`` (already in bytes — unit
    #     row will read ``byte`` / ``mbyte`` / ``gbyte`` so multiplier
    #     = 1.0 / 1e6 / 1e9 picks the right scale).
    #   - Blackwell-canonical (GB10 / GB203 / GH200):
    #     ``dram__sectors_op_*.sum`` (raw 32 B sector counts — unit row
    #     reads ``sector`` so the ``sector: 32`` entry in
    #     ``_UNIT_MULTIPLIERS`` converts to bytes automatically).
    # We list the sector counters first so the resolver prefers them
    # on Blackwell captures (where both may be present, the byte alias
    # is sometimes ill-defined for unified-memory parts).
    # Total DRAM bytes counter. Only ``dram__bytes.sum`` is a true
    # total; the sector counters are split read/write and are picked
    # up via the dedicated ``dram_read_bytes`` / ``dram_write_bytes``
    # entries below. Matching the sector counter here would cause
    # ``_compute_dram_bw`` to pick a single direction and report it
    # as total — so we keep this entry strict.
    "dram_bytes": [r"^dram__bytes\.sum$"],
    "dram_read_bytes": [
        r"^dram__sectors_op_read\.sum$",
        r"dram__sectors_op_read\.sum",
        r"^dram__bytes_read\.sum$",
        r"dram__bytes_read\.sum",
    ],
    "dram_write_bytes": [
        r"^dram__sectors_op_write\.sum$",
        r"dram__sectors_op_write\.sum",
        r"^dram__bytes_write\.sum$",
        r"dram__bytes_write\.sum",
    ],
    "dram_throughput_pct": [
        r"dram__throughput\.avg\.pct_of_peak_sustained_elapsed",
        r"gpu__compute_memory_throughput\.avg\.pct_of_peak_sustained_elapsed",
        r"Memory Throughput",
    ],
    "sm_throughput_pct": [
        r"sm__throughput\.avg\.pct_of_peak_sustained_elapsed",
        r"Compute Throughput",
    ],
    "l2_throughput_pct": [
        r"lts__throughput\.avg\.pct_of_peak_sustained_elapsed",
    ],
    "flop_count_dp": [
        r"^derived__sm(?:sp)?__sass_thread_inst_executed_op_dfma_pred_on_x2$",
        r"^smsp__sass_thread_inst_executed_op_dfma_pred_on\.sum$",
        r"^smsp__sass_thread_inst_executed_op_dadd_pred_on\.sum$",
    ],
    "flop_count_sp": [
        r"^derived__sm(?:sp)?__sass_thread_inst_executed_op_ffma_pred_on_x2$",
        r"^smsp__sass_thread_inst_executed_op_ffma_pred_on\.sum$",
        r"^smsp__sass_thread_inst_executed_op_fadd_pred_on\.sum$",
    ],
    "flop_count_hp": [
        r"^smsp__sass_thread_inst_executed_op_hfma_pred_on\.sum$",
        r"^smsp__sass_thread_inst_executed_op_hadd_pred_on\.sum$",
    ],
}

# ---- unit scaling ----------------------------------------------------------- #
_UNIT_MULTIPLIERS = {
    "ns": 1.0,
    "nsecond": 1.0,
    "us": 1_000.0,
    "\u00b5s": 1_000.0,
    "usecond": 1_000.0,
    "ms": 1_000_000.0,
    "msecond": 1_000_000.0,
    "s": 1_000_000_000.0,
    "second": 1_000_000_000.0,
    "byte": 1.0,
    "bytes": 1.0,
    "kbyte": 1_000.0,
    "kb": 1_000.0,
    "mbyte": 1_000_000.0,
    "mb": 1_000_000.0,
    "gbyte": 1_000_000_000.0,
    "gb": 1_000_000_000.0,
    # Blackwell-canonical DRAM/L2/L1 counters expose values as "sector"
    # in the NCU CSV unit row. Each sector is 32 B; without this entry
    # the byte conversion silently runs at ×1, producing 32× under-
    # reports of DRAM/L2/L1 traffic on GB10/GB203/GH200 captures.
    # Companion pattern entries for `dram__sectors_op_{read,write}.sum`
    # (and friends) live in ``_METRIC_PATTERNS`` below; the unit row
    # multiplier is what actually scales the raw integer counts here.
    "sector": 32.0,
    "sectors": 32.0,
}

# ---- report loading --------------------------------------------------------- #
def _read_csv_text(text: str) -> pd.DataFrame:
    lines = [ln for ln in text.splitlines() if ln.strip()
             and not ln.lstrip().startswith("#")]
    if not lines:
        return pd.DataFrame()
    csv_text = "\n".join(lines)
    try:
        df = pd.read_csv(io.StringIO(csv_text))
    except Exception:
        df = pd.read_csv(io.StringIO(csv_text), sep=";")
    df = df.loc[:, ~df.columns.astype(str).str.match(r"^Unnamed")]
    df.columns = [str(c).strip() for c in df.columns]
    # An NCU raw page is 900-1100 metric columns wide, and pandas hands it back
    # from read_csv with one block per column -- 1060 columns, 1060 blocks. Any
    # later ``df[col] = ...`` then crosses pandas' 100-block threshold and warns
    # about fragmentation, once per report and so ~100 times per capture, and
    # the per-column passes below (the unit-row scan walks every column) all
    # walk an unconsolidated frame. Copying collapses it -- 1060 blocks to 13 --
    # once, here, at the only point both ``_load_report`` entry paths share.
    df = df.copy()
    return df


#: Bound on one ``ncu --import``. Longer than device_info's 60 s because this
#: imports the full raw page rather than two metrics.
_IMPORT_TIMEOUT_S = 600


def _import_ncu_rep(ncu_path: str, rep_path: Path) -> Tuple[pd.DataFrame, Optional[str]]:
    cmd = [ncu_path, "--import", str(rep_path), "--csv", "--page", "raw"]
    try:
        proc = subprocess.run(
            cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            timeout=_IMPORT_TIMEOUT_S)
    except subprocess.CalledProcessError as e:
        return pd.DataFrame(), f"Nsight import error: {e.stderr.strip() or 'non-zero exit'}"
    except subprocess.TimeoutExpired:
        return pd.DataFrame(), f"Nsight import timed out after {_IMPORT_TIMEOUT_S} s"
    except OSError as e:
        return pd.DataFrame(), f"Nsight import error: cannot run {ncu_path}: {e}"
    df = _read_csv_text(proc.stdout)
    if not df.empty:
        df["Source"] = rep_path.name
        return df, None
    return pd.DataFrame(), "Empty after import"


def _load_report(path: Path, ncu_path: str) -> Tuple[pd.DataFrame, Optional[str]]:
    suf = path.suffix.lower()
    if suf == ".csv":
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except Exception as e:
            return pd.DataFrame(), f"Read error: {e}"
        df = _read_csv_text(text)
        if not df.empty:
            df["Source"] = path.name
            return df, None
        return pd.DataFrame(), "Empty after parsing"
    if suf == ".ncu-rep":
        return _import_ncu_rep(ncu_path, path)
    return pd.DataFrame(), "Unsupported extension"

# ---- frame shaping ---------------------------------------------------------- #
def _detect_kernel_col(df: pd.DataFrame) -> Optional[str]:
    candidates = ["Kernel Name", "Name", "Kernel Name: Demangled", "Kernel",
                  "Function Name", "Demangled Name"]
    for c in candidates:
        if c in df.columns:
            return c
    for c in df.columns:
        cl = c.lower()
        if ("kernel" in cl or "function" in cl) and "name" in cl:
            return c
    return None

def _pivot_ncu_long_to_wide(df: pd.DataFrame) -> pd.DataFrame:
    """Convert long-format NCU CSV (Metric Name / Metric Value) to wide."""
    mn_col = mv_col = None
    for c in df.columns:
        cl = c.strip().lower()
        if cl in ("metric name", "metric_name"):
            mn_col = c
        elif cl in ("metric value", "metric_value"):
            mv_col = c
    if mn_col is None or mv_col is None:
        return df

    kernel_col = _detect_kernel_col(df)
    id_cols = [c for c in df.columns if c not in (mn_col, mv_col)]
    try:
        wide = df.pivot_table(
            index=id_cols, columns=mn_col, values=mv_col,
            aggfunc="first").reset_index()
        wide.columns = [str(c) for c in wide.columns]
        wide.columns.name = None
        return wide
    except Exception:
        return df


def _resolve_metric_columns(df: pd.DataFrame) -> Dict[str, Optional[str]]:
    """Map logical metric names to actual DataFrame column names.
    When multiple columns match, prefer the shortest name (closest to
    the base metric, avoiding .peak_sustained / .per_cycle variants)."""
    col_map: Dict[str, Optional[str]] = {}
    for key, patterns in _METRIC_PATTERNS.items():
        matched = None
        for pat in patterns:
            rx = re.compile(pat, re.IGNORECASE)
            candidates = [c for c in df.columns if rx.search(c)]
            if candidates:
                matched = min(candidates, key=len)
                break
        col_map[key] = matched

    if col_map.get("duration_ns") is None and col_map.get("duration_ui"):
        col_map["duration_ns"] = col_map["duration_ui"]
        col_map["_duration_unit"] = "ui"
    else:
        col_map["_duration_unit"] = "ns"

    return col_map

def _normalize_ncu_df(df: pd.DataFrame) -> pd.DataFrame:
    """Strip unit row from NCU raw CSV and store unit multipliers.
    The unit row (if present) is the first data row containing strings
    like 'us', 'Mbyte', 'Kbyte' for each metric column."""
    if df.empty or len(df) < 2:
        return df
    first_row_is_units = False
    unit_map: Dict[str, float] = {}
    for c in df.columns:
        val = str(df[c].iloc[0]).strip().lower()
        if val in _UNIT_MULTIPLIERS:
            first_row_is_units = True
            unit_map[c] = _UNIT_MULTIPLIERS[val]
    if not first_row_is_units:
        df.attrs["_ncu_units"] = {}
        return df
    df = df.iloc[1:].reset_index(drop=True)
    df.attrs["_ncu_units"] = unit_map
    return df


def _get_ncu_multiplier(df: pd.DataFrame, col: str) -> float:
    """Return the unit multiplier for a column (stored by _normalize_ncu_df)."""
    return df.attrs.get("_ncu_units", {}).get(col, 1.0)


def _get_duration_ns(df: pd.DataFrame, col_map: Dict[str, Optional[str]]) -> Optional[pd.Series]:
    """Return duration in nanoseconds, handling unit conversion."""
    dur_col = col_map.get("duration_ns")
    if dur_col is None or dur_col not in df.columns:
        return None
    s = pd.to_numeric(df[dur_col], errors="coerce")
    mult = _get_ncu_multiplier(df, dur_col)
    if mult != 1.0:
        s = s * mult
    elif col_map.get("_duration_unit") == "ui":
        col_lower = dur_col.lower()
        if "us" in col_lower or "\u00b5s" in col_lower:
            s = s * 1000.0
        elif "ms" in col_lower:
            s = s * 1_000_000.0
        elif "s" in col_lower and "ns" not in col_lower and "us" not in col_lower:
            s = s * 1_000_000_000.0
    return s

# The public names. utilization_analyzer calls the underscored ones because that
# is what ncu_parser exposed; the aliases give this module an interface that
# does not advertise everything as private.
load_report = _load_report
detect_kernel_col = _detect_kernel_col
pivot_ncu_long_to_wide = _pivot_ncu_long_to_wide
resolve_metric_columns = _resolve_metric_columns
normalize_ncu_df = _normalize_ncu_df
get_duration_ns = _get_duration_ns
