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

"""Generate a self-contained HTML report for an Aerial GPU Benchmark run."""

from __future__ import annotations

import argparse
import bisect
import html
import json
import math
import platform
import re
import sqlite3
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


LATENCY_JSON_GLOB = "*_sweep_graphs_avg_*.json"
POWER_JSON_GLOB = "*_power_graphs_avg_*.json"
CHANNEL_ORDER = (
    "PDSCH",
    "PDCCH+CSI-RS",
    "PUSCH1",
    "PUSCH2",
    "PUCCH1",
    "PUCCH2",
    "PRACH",
)
CDF_COLORS = (
    "#1f6feb",
    "#8250df",
    "#b8860b",
    "#cf222e",
    "#1a7f37",
    "#0969da",
    "#bf3989",
    "#9a6700",
)
FUNCTION_CHANNELS = ("PDSCH", "PUSCH", "PRACH", "PDCCH", "CSIRS", "PUCCH")
MEMORY_CHANNELS = ("PDSCH", "PUSCH", "PDCCH", "PUCCH", "PRACH", "CSIRS", "BFW", "SRS", "SSB")
MEMORY_COLORS = {
    "PDSCH": "#4e79a7",
    "PUSCH": "#59a14f",
    "PDCCH": "#f28e2b",
    "PUCCH": "#e15759",
    "PRACH": "#b07aa1",
    "CSIRS": "#76b7b2",
    "BFW": "#edc949",
    "SRS": "#ff9da7",
    "SSB": "#9c755f",
}
DU_MEMORY_PROFILE = "du_memory_lifetimes.json"
SLOT_METRICS = {
    "SM throughput": "SMs Active [Throughput %]",
    "SM issue": "SM Issue [Throughput %]",
    "Tensor active": "Tensor Active [Throughput %]",
}
SLOT_METRIC_COLORS = {
    "SM throughput": "#1f77b4",
    "SM issue": "#ff7f0e",
    "Tensor active": "#2ca02c",
}
# Slot-kind colours stay clear of the SM metric line colours (blue/orange/green).
SLOT_KIND_COLORS = {"D": "#0f766e", "U": "#6a3d9a", "S": "#6b7280"}
LAUNCH_COLORS = {
    "PDSCH": "#c6d9ef",
    "PDCCH / CSI-RS": "#b7c9d6",
    "PUCCH": "#f4c7c3",
    "PUSCH": "#e0006d",
    "PRACH": "#d9c9e3",
}
MEASURED_COLORS = {
    "PDSCH": "#4e79a7",
    "PDCCH / CSI-RS": "#76b7b2",
    "PUCCH": "#e15759",
    "PUSCH": "#b07aa1",
    "PRACH": "#9c755f",
}
# Deadline = YAML start_delay + latency_budget for the channel.
DEADLINE_COLOR = "#d40000"
KERNEL_LANE_RULES = (
    ("PRACH", ("prach",)),
    ("PUCCH", ("pucch", "polar_decoder", "rm_decoder", "polseg", "derm_deitl", "comp_tree")),
    ("PDCCH / CSI-RS", ("pdcch", "csirstf")),
    # The DL encoder and UL decoder both use LDPC in their kernel names. Keep
    # the specific spellings separate so PDSCH encoding does not appear as
    # extra PUSCH work in the timeline or the SM attribution.
    ("PUSCH", ("pusch", "ldpc2", "ldpc_decode", "mmse", "equaliz")),
    (
        "PDSCH",
        (
            "pdsch",
            "ldpc_encode",
            "fused_dl_rm",
            "fused_dmrs",
            "gencsirsremap",
            "postprocesscsirs",
            "zero_memset",
        ),
    ),
)
PACING_KERNELS = ("delay_ns_wait_until", "get_ptimer_kernel")
WAIT_KERNELS = ("delay_kernel_us", "graphs_empty_kernel")
SPAN_MERGE_GAP_US = 8.0
# A PUSCH phase can briefly yield to another lane's work without starting a
# second PUSCH operation. Use a slightly wider gap only while coalescing a
# single PUSCH stage.
PUSCH_STAGE_MERGE_GAP_US = 16.0
# A frontend span followed by a FEC span within this gap is one cascaded PUSCH
# operation. The envelope is a display-only representation; raw CUPTI spans
# remain available for the metric calculations and trace ledger.
PUSCH_PHASE_PAIR_GAP_US = 300.0
PUSCH_FEC_TOKENS = (
    "ucionpuschcsi2ctrl",
    "ucionpuschsegllrs2",
    "de_rate_matching",
    "ldpc2",
    "ldpc_decode",
    "crcuplinkpusch",
)
# TS 38.101-1 Table 5.3.2-1, FR1 30 kHz SCS (µ=1).
FR1_MU1_PRB_TO_MHZ = {
    11: 5,
    24: 10,
    38: 15,
    51: 20,
    65: 25,
    78: 30,
    106: 40,
    133: 50,
    162: 60,
    189: 70,
    217: 80,
    245: 90,
    273: 100,
}
# Pattern 103 (F08 4TR, 273 PRB): 4 DL / 2 UL layers per cell.
PATTERN_103_DLMIX = range(7520, 7640)
PATTERN_103_ULMIX = range(8712, 8872)


@dataclass(frozen=True)
class LatencyRow:
    """Confirmed-cell latency statistics."""

    channel: str
    samples: int
    median_us: float
    p99_us: float
    max_us: float
    budget_us: float | None
    on_time: float | None


@dataclass(frozen=True)
class PowerRow:
    """Per-cell power and temperature statistics."""

    cells: int
    samples: int
    median_power_w: float
    max_power_w: float
    max_temperature_c: float | None


@dataclass(frozen=True)
class FunctionalityResult:
    """Reference-check results."""

    overall: str
    channels: Mapping[str, str]


@dataclass(frozen=True)
class SmUsage:
    """Nsight SM-throughput statistics."""

    samples: int
    active_samples: int
    capture_mean: float
    active_mean: float
    active_p99: float
    active_max: float
    sm_count: int | None


@dataclass(frozen=True)
class ChannelSmRow:
    """SM usage attributed to one channel lane."""

    lane: str
    kernels: int
    kernel_us: float
    # Kernel time scaled by the fraction of physical SMs the launch geometry can cover.
    sm_equivalent_us: float
    breadth_mean: float | None
    exclusive_samples: int
    exclusive_mean: float | None
    exclusive_p99: float | None
    exclusive_max: float | None
    shared_samples: int


@dataclass(frozen=True)
class ChannelSmProfile:
    """Per-channel SM breakdown over the CUPTI kernel window."""

    rows: Sequence[ChannelSmRow]
    sm_count: int | None
    sample_us: float
    window_us: float
    shared_samples: int
    idle_samples: int
    # Most frequent concurrent-lane combinations: (label, samples, mean SM active %).
    overlaps: Sequence[tuple[str, int, float]]
    silent_lanes: Sequence[str]


@dataclass(frozen=True)
class SlotProfile:
    """GPU metric samples aligned to the TDD slot grid.

    Slot boundaries come from the testbench pacing kernels
    (``delay_ns_wait_until``), which wait until each slot deadline.
    """

    slot_us: float
    slot_kinds: Sequence[str]
    # Per-slot DL enable from YAML tdd_slot_config; False = bench schedules no DL work.
    dl_enabled: Sequence[bool]
    slot_masks_source: str
    series: Mapping[str, Sequence[tuple[float, float]]]
    sample_khz: float
    clock_mhz: float | None
    launch_windows: Sequence[LaunchWindow]
    measured_spans: Sequence[MeasuredSpan]
    # Per-channel share of measured SMs Active, aligned to the same slot clock.
    channel_series: Mapping[str, Sequence[tuple[float, float]]]
    boundary_error_us: float


@dataclass(frozen=True)
class LaunchWindow:
    """Intended channel launch window relative to the scheduler slot grid."""

    lane: str
    label: str
    start_us: float
    end_us: float


@dataclass(frozen=True)
class MeasuredSpan:
    """CUPTI kernel occupancy on one channel lane and CUDA context."""

    lane: str
    start_us: float
    end_us: float
    kind: str
    # PUSCH work is split into frontend and decode/FEC to make one envelope per
    # cascaded PUSCH operation in the slot timeline. Other lanes leave this unset.
    stage: str | None = None
    context_id: int | None = None


@dataclass(frozen=True)
class CellLoad:
    """Per-direction cell bandwidth and MIMO-layer load."""

    direction: str
    cells: int
    bandwidth_mhz: int
    layers: int
    prb: int
    source: str

    @property
    def mhz_layers(self) -> int:
        return self.cells * self.bandwidth_mhz * self.layers


@dataclass(frozen=True)
class DuMemoryProfile:
    """Modeled DU live-memory series."""

    model: str
    l2_capacity_mib: float
    coverage_percent: float | None
    series: Sequence[Mapping[str, float]]


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_key_values(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key, separator, value = line.partition(":")
        if separator:
            values[key.strip()] = value.strip()
    return values


def _cell_number(key: object) -> int | None:
    match = re.fullmatch(r"(\d+)\+\d+", str(key))
    return int(match.group(1)) if match else None


def _percentile(values: Sequence[float], percentile: float) -> float:
    ordered = sorted(values)
    index = max(0, math.ceil(percentile * len(ordered)) - 1)
    return ordered[index]


def _numbers(values: object) -> list[float]:
    if not isinstance(values, list):
        return []
    result: list[float] = []
    for value in values:
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            result.append(float(value))
    return result


def _combined_channel_samples(cell: Mapping[str, Any], channel: str) -> list[float]:
    if channel == "PDCCH+CSI-RS":
        pdcch = _numbers(cell.get("PDCCH"))
        csirs = _numbers(cell.get("CSI-RS"))
        return [left + right for left, right in zip(pdcch, csirs)]
    return _numbers(cell.get(channel))


def _constraints(cell: Mapping[str, Any]) -> Mapping[str, Any]:
    for key in ("cell constraints", "constraints"):
        value = cell.get(key)
        if isinstance(value, dict):
            return value
    return {}


def _empirical_cdf(samples: Sequence[float]) -> tuple[list[float], list[float]]:
    ordered = sorted(samples)
    count = len(ordered)
    return ordered, [(index + 1) / count for index in range(count)]


def _downsample(xs: Sequence[float], ys: Sequence[float], limit: int = 240) -> tuple[list[float], list[float]]:
    if len(xs) <= limit:
        return list(xs), list(ys)
    step = math.ceil(len(xs) / limit)
    keep_x = list(xs[::step])
    keep_y = list(ys[::step])
    if keep_x[-1] != xs[-1]:
        keep_x.append(xs[-1])
        keep_y.append(ys[-1])
    return keep_x, keep_y


def _latency_rows(cell: Mapping[str, Any]) -> list[LatencyRow]:
    constraints = _constraints(cell)
    on_time = cell.get("ontimePercent", {})
    rows: list[LatencyRow] = []
    for channel in CHANNEL_ORDER:
        samples = _combined_channel_samples(cell, channel)
        if not samples:
            continue
        budget = constraints.get(channel) if isinstance(constraints, dict) else None
        percentage = on_time.get(channel) if isinstance(on_time, dict) else None
        rows.append(
            LatencyRow(
                channel=channel,
                samples=len(samples),
                median_us=_percentile(samples, 0.5),
                p99_us=_percentile(samples, 0.99),
                max_us=max(samples),
                budget_us=float(budget) if isinstance(budget, (int, float)) else None,
                on_time=float(percentage) if isinstance(percentage, (int, float)) else None,
            )
        )
    return rows


def _power_rows(data: Mapping[str, Any]) -> list[PowerRow]:
    rows: list[PowerRow] = []
    for key, raw_samples in data.items():
        cells = _cell_number(key)
        if cells is None or not isinstance(raw_samples, list):
            continue
        power_values: list[float] = []
        temperatures: list[float] = []
        for sample in raw_samples:
            if not isinstance(sample, list):
                continue
            if len(sample) > 2 and isinstance(sample[2], (int, float, str)):
                try:
                    power_values.append(float(sample[2]))
                except ValueError:
                    pass
            if len(sample) > 6 and isinstance(sample[6], (int, float, str)):
                try:
                    temperatures.append(float(sample[6]))
                except ValueError:
                    pass
        if not power_values:
            continue
        rows.append(
            PowerRow(
                cells=cells,
                samples=len(power_values),
                median_power_w=_percentile(power_values, 0.5),
                max_power_w=max(power_values),
                max_temperature_c=max(temperatures) if temperatures else None,
            )
        )
    return sorted(rows, key=lambda row: row.cells)


def _cell_entries(data: Mapping[str, Any]) -> list[tuple[int, Mapping[str, Any]]]:
    entries = [
        (cells, value)
        for key, value in data.items()
        if (cells := _cell_number(key)) is not None and isinstance(value, dict)
    ]
    return sorted(entries)


def _functional_results(log_path: Path) -> FunctionalityResult:
    if not log_path.exists():
        return FunctionalityResult("NOT CAPTURED", {})
    text = log_path.read_text(encoding="utf-8", errors="replace")
    match = re.search(r"\[ref_check [^\]]+\]\s+(PASS|FAIL)(?:\s+\(([^)]*)\))?", text)
    if not match:
        return FunctionalityResult("UNKNOWN", {})
    details = match.group(2) or ""
    channels = dict(re.findall(r"([\w-]+):\s*(PASS|FAIL)", details))
    return FunctionalityResult(match.group(1), channels)


def _status_span(status: str) -> str:
    css_class = "pass" if status == "PASS" else "fail" if status == "FAIL" else "warn"
    return f'<span class="status {css_class}">{html.escape(status)}</span>'


def _functionality_table(result: FunctionalityResult) -> str:
    headers = ("Functionality", *FUNCTION_CHANNELS)
    values = (result.overall, *(result.channels.get(channel, "—") for channel in FUNCTION_CHANNELS))
    head = "".join(f"<th>{html.escape(label)}</th>" for label in headers)
    body = "".join(f"<td>{_status_span(status)}</td>" for status in values)
    return f'<div class="function-strip"><table><thead><tr>{head}</tr></thead><tbody><tr>{body}</tr></tbody></table></div>'


def _metric_samples(database: sqlite3.Connection, metric_name: str) -> dict[int, float]:
    query = """
        SELECT samples.timestamp, samples.value
        FROM GPU_METRICS AS samples
        JOIN TARGET_INFO_GPU_METRICS AS metrics
          ON metrics.typeId = samples.typeId AND metrics.metricId = samples.metricId
        WHERE metrics.metricName = ?
    """
    return {int(timestamp): float(value) for timestamp, value in database.execute(query, (metric_name,))}


def _trace_sqlite(run_dir: Path) -> Path | None:
    return next(iter(sorted((run_dir / "nsys").glob("*.sqlite"))), None)


def _sm_usage(run_dir: Path) -> SmUsage | None:
    trace_path = _trace_sqlite(run_dir)
    if trace_path is None:
        return None
    try:
        with sqlite3.connect(trace_path) as database:
            sm_active = _metric_samples(database, "SMs Active [Throughput %]")
            gr_active = _metric_samples(database, "GR Active [Throughput %]")
            gpu_row = database.execute("SELECT smCount FROM TARGET_INFO_GPU LIMIT 1").fetchone()
    except sqlite3.Error:
        return None
    if not sm_active:
        return None
    active_timestamps = [
        timestamp
        for timestamp, value in sm_active.items()
        if gr_active.get(timestamp, value) > 1.0
    ]
    if not active_timestamps:
        active_timestamps = [timestamp for timestamp, value in sm_active.items() if value > 0.0]
    if not active_timestamps:
        return None
    active_values = [sm_active[timestamp] for timestamp in active_timestamps]
    return SmUsage(
        samples=len(sm_active),
        active_samples=len(active_values),
        capture_mean=sum(sm_active.values()) / len(sm_active),
        active_mean=sum(active_values) / len(active_values),
        active_p99=_percentile(active_values, 0.99),
        active_max=max(active_values),
        sm_count=int(gpu_row[0]) if gpu_row and gpu_row[0] is not None else None,
    )


def _slot_deadlines(database: sqlite3.Connection) -> list[int]:
    query = """
        SELECT kernels.end
        FROM CUPTI_ACTIVITY_KIND_KERNEL AS kernels
        JOIN StringIds AS names ON names.id = kernels.demangledName
        WHERE names.value LIKE '%delay_ns_wait_until%'
        ORDER BY kernels.end
    """
    return [int(row[0]) for row in database.execute(query)]


def _gpu_timer_origins(database: sqlite3.Connection) -> list[float]:
    query = """
        SELECT kernels.start, kernels.end
        FROM CUPTI_ACTIVITY_KIND_KERNEL AS kernels
        JOIN StringIds AS names ON names.id = kernels.demangledName
        WHERE names.value LIKE '%get_ptimer_kernel%'
        ORDER BY kernels.start
    """
    return [(float(start) + float(end)) / 2 for start, end in database.execute(query)]


def _kernel_kind(name: str) -> str:
    lowered = name.lower()
    if any(token in lowered for token in PACING_KERNELS):
        return "pacing"
    if any(token in lowered for token in WAIT_KERNELS):
        return "wait"
    return "work"


def _kernel_lane(name: str) -> str | None:
    lowered = name.lower()
    for lane, tokens in KERNEL_LANE_RULES:
        if any(token in lowered for token in tokens):
            return lane
    return None


def _kernel_stage(lane: str, name: str) -> str | None:
    """Return the rendering stage for channel work that needs phase grouping."""
    if lane != "PUSCH":
        return None
    lowered = name.lower()
    if any(token in lowered for token in PUSCH_FEC_TOKENS):
        return "fec"
    return "frontend"


def _context_lanes(pairs: Iterable[tuple[int, str]]) -> dict[int, str]:
    """Majority lane per CUDA context, from work kernels whose names identify a channel."""
    by_context: dict[int, list[str]] = {}
    for context_id, name in pairs:
        lane = _kernel_lane(name)
        if lane:
            by_context.setdefault(int(context_id), []).append(lane)
    return {
        context_id: max(set(lanes), key=lanes.count) for context_id, lanes in by_context.items()
    }


def _merge_intervals(
    spans: list[tuple[float, float]], gap_us: float = SPAN_MERGE_GAP_US
) -> list[tuple[float, float]]:
    if not spans:
        return []
    ordered = sorted(spans)
    merged = [[ordered[0][0], ordered[0][1]]]
    for start, end in ordered[1:]:
        if start <= merged[-1][1] + gap_us:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(start, end) for start, end in merged]


def _measured_spans(
    database: sqlite3.Connection,
    origin: float,
    window_end: float,
    launch_windows: Sequence[LaunchWindow],
) -> list[MeasuredSpan]:
    """Map CUPTI kernels onto channel lanes using names, then context majority."""
    query = """
        SELECT kernels.start, kernels.end, kernels.contextId, names.value
        FROM CUPTI_ACTIVITY_KIND_KERNEL AS kernels
        JOIN StringIds AS names ON names.id = kernels.demangledName
        ORDER BY kernels.start
    """
    work_pairs: list[tuple[int, str]] = []
    pending: list[tuple[float, float, int, str, str | None, str]] = []
    horizon_us = (window_end - origin) / 1e3
    for start, end, context_id, name in database.execute(query):
        kind = _kernel_kind(name)
        if kind == "pacing":
            continue
        start_us = (float(start) - origin) / 1e3
        end_us = (float(end) - origin) / 1e3
        if end_us <= 0 or start_us >= horizon_us:
            continue
        explicit_lane = _kernel_lane(name) if kind == "work" else None
        pending.append((start_us, end_us, int(context_id), kind, explicit_lane, str(name)))
        if explicit_lane:
            work_pairs.append((int(context_id), name))

    context_lane = _context_lanes(work_pairs)

    def _window_lane(start_us: float, end_us: float) -> str | None:
        best: tuple[float, str] | None = None
        for window in launch_windows:
            overlap = min(end_us, window.end_us) - max(start_us, window.start_us)
            if overlap <= 0:
                continue
            if best is None or overlap > best[0]:
                best = (overlap, window.lane)
        return None if best is None else best[1]

    grouped: dict[
        tuple[str, str, str | None, int], list[tuple[float, float]]
    ] = {}
    for start_us, end_us, context_id, kind, explicit_lane, name in pending:
        lane = explicit_lane or context_lane.get(context_id) or _window_lane(start_us, end_us)
        if lane is None:
            continue
        stage = _kernel_stage(lane, name) if kind == "work" else None
        grouped.setdefault((lane, kind, stage, context_id), []).append(
            (start_us, end_us)
        )

    spans: list[MeasuredSpan] = []
    for (lane, kind, stage, context_id), intervals in grouped.items():
        gap_us = (
            PUSCH_STAGE_MERGE_GAP_US
            if lane == "PUSCH" and kind == "work"
            else SPAN_MERGE_GAP_US
        )
        for start_us, end_us in _merge_intervals(intervals, gap_us):
            spans.append(MeasuredSpan(lane, start_us, end_us, kind, stage, context_id))
    return spans


def _timeline_spans(spans: Sequence[MeasuredSpan]) -> list[MeasuredSpan]:
    """Collapse a frontend/FEC PUSCH pair into one display-only envelope.

    The two CUPTI phases are legitimate work from one cascaded PUSCH operation,
    not duplicate scheduling. Pairing is constrained to one CUDA context. A
    wait between spans intentionally prevents the collapse: it is how offloaded
    FEC remains visible in the timeline.
    """
    display: list[MeasuredSpan] = [
        span
        for span in spans
        if not (span.lane == "PUSCH" and span.kind == "work")
    ]
    work_by_context: dict[int | None, list[MeasuredSpan]] = {}
    waits_by_context: dict[int | None, list[MeasuredSpan]] = {}
    for span in spans:
        if span.lane != "PUSCH":
            continue
        if span.kind == "work":
            work_by_context.setdefault(span.context_id, []).append(span)
        elif span.kind == "wait":
            waits_by_context.setdefault(span.context_id, []).append(span)

    for context_id, context_work in work_by_context.items():
        pusch_work = sorted(context_work, key=lambda span: (span.start_us, span.end_us))
        pusch_waits = waits_by_context.get(context_id, [])
        last_envelope_end = -math.inf
        index = 0
        while index < len(pusch_work):
            span = pusch_work[index]
            if span.end_us <= last_envelope_end:
                index += 1
                continue
            has_wait_before_fec = (
                index + 1 < len(pusch_work)
                and any(
                    span.end_us <= wait.start_us
                    and wait.end_us <= pusch_work[index + 1].start_us
                    for wait in pusch_waits
                )
            )
            if (
                span.stage == "frontend"
                and index + 1 < len(pusch_work)
                and pusch_work[index + 1].stage == "fec"
                and pusch_work[index + 1].start_us - span.end_us
                <= PUSCH_PHASE_PAIR_GAP_US
                and not has_wait_before_fec
            ):
                fec = pusch_work[index + 1]
                envelope_end = max(span.end_us, fec.end_us)
                display.append(
                    MeasuredSpan(
                        "PUSCH",
                        span.start_us,
                        envelope_end,
                        "work",
                        context_id=span.context_id,
                    )
                )
                last_envelope_end = envelope_end
                index += 2
                continue
            display.append(span)
            last_envelope_end = span.end_us
            index += 1
    return sorted(display, key=lambda span: (span.start_us, span.end_us, span.kind))


def _laned_work_kernels(
    database: sqlite3.Connection,
) -> list[tuple[float, float, str, int]]:
    """Work kernels tagged with a channel lane and CTA count."""
    query = """
        SELECT kernels.start, kernels.end, kernels.contextId,
               kernels.gridX * kernels.gridY * kernels.gridZ, names.value
        FROM CUPTI_ACTIVITY_KIND_KERNEL AS kernels
        JOIN StringIds AS names ON names.id = kernels.demangledName
        ORDER BY kernels.start
    """
    work = [
        (float(start), float(end), int(context_id), int(ctas or 0), str(name))
        for start, end, context_id, ctas, name in database.execute(query)
        if _kernel_kind(str(name)) == "work"
    ]
    context_lane = _context_lanes((context_id, name) for _, _, context_id, _, name in work)
    laned: list[tuple[float, float, str, int]] = []
    for start, end, context_id, ctas, name in work:
        lane = _kernel_lane(name) or context_lane.get(context_id)
        if lane:
            laned.append((start, end, lane, ctas))
    return laned


def _channel_sm_series(
    kernels: Sequence[tuple[float, float, str, int]],
    sm_active: Mapping[int, float],
    origin: float,
    window_end: float,
) -> dict[str, list[tuple[float, float]]]:
    """Split each SMs-Active sample across overlapping channel kernels by CTA share.

    Exclusive samples go entirely to that channel. Concurrent samples split the
    device-wide counter in proportion to launched CTAs, so the stacked series
    still sums to the measured occupancy.
    """
    stamps = [stamp for stamp in sorted(sm_active) if origin <= stamp <= window_end]
    if not stamps or not kernels:
        return {}
    period_ns = (stamps[-1] - stamps[0]) / (len(stamps) - 1) if len(stamps) > 1 else 0.0
    series: dict[str, list[tuple[float, float]]] = {lane: [] for lane, _ in KERNEL_LANE_RULES}
    for stamp in stamps:
        sample_end = stamp + period_ns if period_ns else stamp
        ctas: dict[str, int] = {}
        for start, end, lane, count in kernels:
            if start < sample_end and end > stamp:
                ctas[lane] = ctas.get(lane, 0) + count
        measured = sm_active[stamp]
        total = sum(ctas.values())
        time_ms = (stamp - origin) / 1e6
        for lane in series:
            share = measured * ctas[lane] / total if total and lane in ctas else 0.0
            series[lane].append((time_ms, share))
    return {lane: points for lane, points in series.items() if any(value > 0 for _, value in points)}


def _channel_sm_usage(run_dir: Path) -> ChannelSmProfile | None:
    """Attribute SM usage to channel lanes from CUPTI kernels and GPU metric samples.

    Two independent views: kernel geometry gives the share of the SM array each
    launch can cover, and the ``SMs Active`` samples give measured occupancy,
    credited to a channel only while no other channel overlaps it.
    """
    trace_path = _trace_sqlite(run_dir)
    if trace_path is None:
        return None
    try:
        with sqlite3.connect(trace_path) as database:
            laned = _laned_work_kernels(database)
            sm_active = _metric_samples(database, "SMs Active [Throughput %]")
            gpu_row = database.execute("SELECT smCount FROM TARGET_INFO_GPU LIMIT 1").fetchone()
    except sqlite3.Error:
        return None

    if not laned:
        return None
    sm_count = int(gpu_row[0]) if gpu_row and gpu_row[0] is not None else None

    totals: dict[str, list[float]] = {}
    for start, end, lane, ctas in laned:
        duration_us = (end - start) / 1e3
        breadth = min(1.0, ctas / sm_count) if sm_count else 1.0
        bucket = totals.setdefault(lane, [0.0, 0.0, 0.0])
        bucket[0] += 1
        bucket[1] += duration_us
        bucket[2] += duration_us * breadth

    window_start = min(start for start, _, _, _ in laned)
    window_end = max(end for _, end, _, _ in laned)
    stamps = sorted(sm_active)
    period_ns = (stamps[-1] - stamps[0]) / (len(stamps) - 1) if len(stamps) > 1 else 0.0
    timestamps = [
        stamp for stamp in stamps if window_start - period_ns <= stamp <= window_end
    ]

    sample_lanes: dict[int, set[str]] = {}
    for start, end, lane, _ in laned:
        first = bisect.bisect_right(timestamps, start - period_ns)
        last = bisect.bisect_left(timestamps, end)
        for index in range(first, last):
            if timestamps[index] + period_ns > start:
                sample_lanes.setdefault(index, set()).add(lane)

    exclusive: dict[str, list[float]] = {}
    shared_counts: dict[str, int] = {}
    overlap_values: dict[tuple[str, ...], list[float]] = {}
    for index, lanes in sample_lanes.items():
        value = sm_active[timestamps[index]]
        if len(lanes) == 1:
            exclusive.setdefault(next(iter(lanes)), []).append(value)
            continue
        overlap_values.setdefault(tuple(sorted(lanes)), []).append(value)
        for lane in lanes:
            shared_counts[lane] = shared_counts.get(lane, 0) + 1

    channel_rows = [
        ChannelSmRow(
            lane=lane,
            kernels=int(bucket[0]),
            kernel_us=bucket[1],
            sm_equivalent_us=bucket[2],
            breadth_mean=(bucket[2] / bucket[1] if sm_count and bucket[1] > 0 else None),
            exclusive_samples=len(exclusive.get(lane, [])),
            exclusive_mean=(
                sum(exclusive[lane]) / len(exclusive[lane]) if exclusive.get(lane) else None
            ),
            exclusive_p99=(_percentile(exclusive[lane], 0.99) if exclusive.get(lane) else None),
            exclusive_max=(max(exclusive[lane]) if exclusive.get(lane) else None),
            shared_samples=shared_counts.get(lane, 0),
        )
        for lane, bucket in totals.items()
    ]
    channel_rows.sort(key=lambda row: row.sm_equivalent_us, reverse=True)
    overlaps = sorted(
        (
            (" + ".join(lanes), len(values), sum(values) / len(values))
            for lanes, values in overlap_values.items()
        ),
        key=lambda item: item[1],
        reverse=True,
    )
    return ChannelSmProfile(
        rows=channel_rows,
        sm_count=sm_count,
        sample_us=period_ns / 1e3,
        window_us=(window_end - window_start) / 1e3,
        shared_samples=sum(len(values) for values in overlap_values.values()),
        idle_samples=len(timestamps) - len(sample_lanes),
        overlaps=overlaps[:4],
        silent_lanes=[lane for lane, _ in KERNEL_LANE_RULES if lane not in totals],
    )


def _channel_sm_table(profile: ChannelSmProfile) -> str:
    """Render the per-channel SM breakdown table."""
    total_sm_us = sum(row.sm_equivalent_us for row in profile.rows)
    table_rows = []
    for row in profile.rows:
        measured = (
            f"{row.exclusive_mean:.0f} / {row.exclusive_p99:.0f} / {row.exclusive_max:.0f}"
            if row.exclusive_mean is not None
            else "—"
        )
        table_rows.append(
            (
                html.escape(row.lane),
                f"{row.kernels}",
                f"{row.kernel_us:.1f}",
                f"{row.sm_equivalent_us:.1f}",
                f"{100 * row.sm_equivalent_us / total_sm_us:.1f}%" if total_sm_us > 0 else "—",
                f"{100 * row.breadth_mean:.0f}%" if row.breadth_mean is not None else "—",
                measured,
                f"{row.exclusive_samples} / {row.shared_samples}",
            )
        )
    return _table(
        (
            "Channel",
            "Kernels",
            "Kernel time (µs)",
            "Full-GPU equivalent (µs)",
            "Share",
            "SM breadth",
            "SM active % mean / P99 / max",
            "Samples exclusive / shared",
        ),
        table_rows,
    )


def _yaml_section(path: Path, section: str) -> dict[str, str]:
    """Read scalar values from one top-level YAML mapping without PyYAML."""
    if not path.is_file():
        return {}
    values: dict[str, str] = {}
    active = False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line == f"{section}:":
            active = True
            continue
        if active and line and not line.startswith((" ", "#")):
            break
        if not active:
            continue
        match = re.match(r"^  ([A-Z][A-Z0-9_]*):\s*([^#]+?)\s*(?:#.*)?$", line)
        if match:
            values[match.group(1)] = match.group(2).strip().strip("'\"")
    return values


def _timing_value(values: Mapping[str, str], key: str, default: int) -> int:
    try:
        return int(values.get(key, default))
    except ValueError:
        return default


def _slot_letters(pattern: str) -> str:
    """Leading D/U/S run from a named TDD pattern (``dddsuudddd_8slot`` -> ``DDDSUUDDDD``)."""
    match = re.match(r"[dDuUsS]+", pattern.strip())
    return match.group(0).upper() if match else ""


def _slot_run_masks(path: Path, pattern: str) -> dict[str, list[int]]:
    """Read ``tdd_slot_config[pattern]`` per-slot enable masks for the DL channels.

    The bench gates DL work by slot index, not by the D/U letter of the pattern,
    so these masks are what actually decides which slots run PDSCH/PDCCH/CSI-RS.
    """
    if not path.is_file():
        return {}
    masks: dict[str, list[int]] = {}
    section_indent: int | None = None
    pattern_indent: int | None = None
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(line) - len(line.lstrip(" "))
        if section_indent is None:
            if stripped.split("#")[0].strip() == "tdd_slot_config:":
                section_indent = indent
            continue
        if indent <= section_indent:
            break
        if pattern_indent is None:
            if stripped.split("#")[0].strip() == f"{pattern}:":
                pattern_indent = indent
            continue
        if indent <= pattern_indent:
            break
        match = re.match(r"^([A-Z][A-Z0-9_]*):\s*\[([^\]]*)\]", stripped)
        if match:
            masks[match.group(1)] = [
                int(value.strip()) for value in match.group(2).split(",") if value.strip()
            ]
    return masks


def _enabled_slots(masks: Mapping[str, Sequence[int]], channels: Sequence[str], pattern_len: int) -> list[int]:
    """Slot indices where any of ``channels`` is enabled; all slots when unmasked."""
    available = [masks[channel] for channel in channels if masks.get(channel)]
    if not available:
        return list(range(pattern_len))
    length = min(len(mask) for mask in available)
    return [slot for slot in range(length) if any(mask[slot] for mask in available)]


def _repeat_windows(
    windows: Sequence[LaunchWindow],
    pattern_len: int,
    slot_us: float,
    captured_slots: int,
) -> list[LaunchWindow]:
    """Copy one-cycle windows across every captured pattern period."""
    if not windows or pattern_len <= 0 or captured_slots <= pattern_len:
        return list(windows)
    period_us = pattern_len * slot_us
    cycles = (captured_slots + pattern_len - 1) // pattern_len
    repeated: list[LaunchWindow] = []
    for cycle in range(cycles):
        offset = cycle * period_us
        for window in windows:
            repeated.append(
                LaunchWindow(
                    window.lane,
                    window.label,
                    window.start_us + offset,
                    window.end_us + offset,
                )
            )
    return repeated


def _launch_windows(
    run_dir: Path,
    slot_letters: str,
    slot_us: float,
    captured_slots: int,
    masks: Mapping[str, Sequence[int]],
) -> list[LaunchWindow]:
    """Build the intended phase-3 launch timeline from YAML start delays."""
    configs = sorted(run_dir.glob("cubb_gpu_test_config_*.yaml"))
    if not configs:
        return []
    delays = _yaml_section(configs[0], "start_delay")
    budgets = _yaml_section(configs[0], "latency_budget")
    if not delays:
        return []

    windows: list[LaunchWindow] = []
    pdsch_delay = _timing_value(delays, "PDSCH", 0)
    pdsch_budget = _timing_value(budgets, "PDSCH", 300)
    control_budget = _timing_value(budgets, "PDCCH_CSIRS", 300)
    pdsch_slots = _enabled_slots(masks, ("PDSCH",), len(slot_letters))
    control_slots = _enabled_slots(masks, ("PDCCH", "CSIRS"), len(slot_letters))
    for slot in pdsch_slots:
        boundary = slot * slot_us
        windows.append(
            LaunchWindow(
                "PDSCH",
                "PDSCH",
                boundary + pdsch_delay,
                boundary + pdsch_delay + pdsch_budget,
            )
        )
    for slot in control_slots:
        boundary = slot * slot_us
        windows.append(
            LaunchWindow(
                "PDCCH / CSI-RS",
                "PDCCH / CSI-RS",
                boundary + pdsch_delay,
                boundary + pdsch_delay + control_budget,
            )
        )

    ul_anchor = delays.get("UL_ANCHOR", "PUSCH").upper()
    anchor_us = _timing_value(delays, f"{ul_anchor}1", 0)
    pucch1_us = (
        anchor_us
        if ul_anchor == "PUCCH"
        else _timing_value(delays, "PUCCH1", 0)
    )
    pucch_budget = _timing_value(budgets, "PUCCH1", 650)
    windows.extend(
        (
            LaunchWindow("PUCCH", "PUCCH1", pucch1_us, pucch1_us + pucch_budget),
            LaunchWindow(
                "PUCCH",
                "PUCCH2",
                pucch1_us + pucch_budget,
                pucch1_us + 2 * pucch_budget,
            ),
        )
    )

    pusch1_us = (
        anchor_us
        if ul_anchor == "PUSCH"
        else anchor_us + _timing_value(delays, "PUSCH1", 0)
    )
    pusch1_budget = _timing_value(budgets, "PUSCH1", 1200)
    pusch2_budget = _timing_value(budgets, "PUSCH2", 1219)
    windows.extend(
        (
            LaunchWindow(
                "PUSCH",
                "PUSCH1 + UCI",
                pusch1_us,
                pusch1_us + pusch1_budget,
            ),
            LaunchWindow(
                "PUSCH",
                "PUSCH2 + UCI",
                pusch1_us + pusch1_budget,
                pusch1_us + pusch1_budget + pusch2_budget,
            ),
            LaunchWindow(
                "PRACH",
                "PRACH",
                anchor_us + _timing_value(delays, "PRACH", 0),
                anchor_us
                + _timing_value(delays, "PRACH", 0)
                + _timing_value(budgets, "PRACH", 1196),
            ),
        )
    )
    return _repeat_windows(windows, len(slot_letters), slot_us, captured_slots)


def _slot_profile(run_dir: Path, pattern: str) -> SlotProfile | None:
    trace_path = _trace_sqlite(run_dir)
    slot_letters = _slot_letters(pattern)
    if trace_path is None or not slot_letters:
        return None
    try:
        with sqlite3.connect(trace_path) as database:
            deadlines = _slot_deadlines(database)
            timer_origins = _gpu_timer_origins(database)
            metrics = {
                label: _metric_samples(database, name)
                for label, name in SLOT_METRICS.items()
            }
            clocks = _metric_samples(database, "GPC Clock Frequency [MHz]")
            if len(deadlines) < 2 or not metrics.get("SM throughput"):
                return None
            periods = sorted(
                later - earlier for earlier, later in zip(deadlines, deadlines[1:])
            )
            slot_ns = periods[len(periods) // 2]
            if slot_ns <= 0:
                return None
            extrapolated_origin = deadlines[0] - slot_ns
            origin = (
                min(
                    timer_origins,
                    key=lambda timestamp: abs(timestamp - extrapolated_origin),
                )
                if timer_origins
                else extrapolated_origin
            )
            window_end = origin + len(deadlines) * slot_ns
            configs = sorted(run_dir.glob("cubb_gpu_test_config_*.yaml"))
            slot_masks = _slot_run_masks(configs[0], pattern) if configs else {}
            launch_windows = _launch_windows(
                run_dir, slot_letters, slot_ns / 1e3, len(deadlines), slot_masks
            )
            measured = _measured_spans(database, origin, window_end, launch_windows)
            laned = _laned_work_kernels(database)
            channel_series = _channel_sm_series(
                laned, metrics["SM throughput"], origin, window_end
            )
    except sqlite3.Error:
        return None

    boundary_error_us = abs(origin - extrapolated_origin) / 1e3
    series: dict[str, list[tuple[float, float]]] = {}
    for label, samples in metrics.items():
        points = [
            ((timestamp - origin) / 1e6, value)
            for timestamp, value in sorted(samples.items())
            if origin <= timestamp <= window_end
        ]
        if points:
            series[label] = points
    if not series:
        return None

    timestamps = [
        timestamp
        for timestamp in sorted(metrics["SM throughput"])
        if origin <= timestamp <= window_end
    ]
    deltas = sorted(later - earlier for earlier, later in zip(timestamps, timestamps[1:]))
    sample_ns = deltas[len(deltas) // 2] if deltas else 0
    window_clocks = [
        value for timestamp, value in clocks.items() if origin <= timestamp <= window_end
    ]
    dl_mask = _enabled_slots(slot_masks, ("PDSCH", "PDCCH", "CSIRS"), len(slot_letters))
    enabled = set(dl_mask)
    return SlotProfile(
        slot_us=slot_ns / 1e3,
        slot_kinds=[
            slot_letters[index % len(slot_letters)] for index in range(len(deadlines))
        ],
        dl_enabled=[
            index % len(slot_letters) in enabled for index in range(len(deadlines))
        ],
        slot_masks_source=(
            "tdd_slot_config" if slot_masks else "no tdd_slot_config (all slots assumed enabled)"
        ),
        series=series,
        sample_khz=1e6 / sample_ns if sample_ns else 0.0,
        # Nsight reports the clock in Hz.
        clock_mhz=max(window_clocks) / 1e6 if window_clocks else None,
        launch_windows=launch_windows,
        measured_spans=measured,
        channel_series=channel_series,
        boundary_error_us=boundary_error_us,
    )


def _slot_usage_svg(profile: SlotProfile) -> str:
    """Draw SM metrics, intended budgets, and measured CUPTI occupancy."""
    width, height = 1100, 668
    left, right = 58, 106  # right margin holds the channel/slot row labels
    plot_top, plot_bottom = 34, 300
    lane_top = 410
    launch_lanes = ("PDSCH", "PDCCH / CSI-RS", "PUCCH", "PUSCH", "PRACH")
    lane_height = 34
    slot_lane_top = lane_top + len(launch_lanes) * lane_height + 8
    lane_bottom = slot_lane_top + lane_height
    chart_width = width - left - right
    plot_height = plot_bottom - plot_top
    slot_count = len(profile.slot_kinds)
    span_ms = slot_count * profile.slot_us / 1e3

    def x_of(time_ms: float) -> float:
        return left + chart_width * (time_ms / span_ms if span_ms else 0)

    def y_of(percent: float) -> float:
        return plot_bottom - plot_height * min(max(percent, 0.0), 100.0) / 100.0

    parts = [
        f'<svg class="slots" viewBox="0 0 {width} {height}" role="img" '
        'aria-label="SM usage across TDD slots">'
        '<defs><pattern id="wait-hatch" width="4" height="4" patternUnits="userSpaceOnUse">'
        '<path d="M0 4 L4 0" stroke="#6b7280" stroke-width="0.8"/></pattern>'
        '<pattern id="dl-off-hatch" width="5" height="5" patternUnits="userSpaceOnUse">'
        '<path d="M0 5 L5 0" stroke="#ffffff" stroke-width="1.4" opacity="0.85"/></pattern></defs>'
    ]
    for tick in range(6):
        percent = 20 * tick
        y = y_of(percent)
        parts.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" stroke="#e5e7eb"/>'
            f'<text x="{left-8}" y="{y+4:.1f}" text-anchor="end">{percent}</text>'
        )
    for index in range(slot_count + 1):
        x = x_of(index * profile.slot_us / 1e3)
        parts.append(
            f'<line x1="{x:.1f}" y1="{plot_top}" x2="{x:.1f}" y2="{lane_bottom}" '
            'stroke="#d1436a" stroke-dasharray="3 3" stroke-width="0.9"/>'
        )
        if index < slot_count:
            parts.append(
                f'<text x="{x+4:.1f}" y="{plot_top+12}" fill="#b4234d">'
                f"{index * profile.slot_us:.0f} µs</text>"
            )
    for tick in range(int(span_ms) + 1):
        x = x_of(tick)
        parts.append(
            f'<text x="{x:.1f}" y="{plot_bottom+18}" text-anchor="middle">{tick}</text>'
        )

    stacked = [profile.channel_series[lane] for lane in launch_lanes if lane in profile.channel_series]
    if stacked:
        sample_count = len(stacked[0])
        floor = [0.0] * sample_count
        for lane in launch_lanes:
            points = profile.channel_series.get(lane)
            if not points or len(points) != sample_count:
                continue
            top = [base + value for base, (_, value) in zip(floor, points)]
            polygon = " ".join(
                f"{x_of(time_ms):.1f},{y_of(percent):.1f}"
                for (time_ms, _), percent in zip(points, top)
            )
            polygon += " " + " ".join(
                f"{x_of(time_ms):.1f},{y_of(percent):.1f}"
                for (time_ms, _), percent in zip(reversed(points), reversed(floor))
            )
            color = MEASURED_COLORS.get(lane, "#4b5563")
            parts.append(
                f'<polygon fill="{color}" fill-opacity="0.72" stroke="{color}" '
                f'stroke-width="0.4" points="{polygon}"/>'
            )
            floor = top

    for label, points in profile.series.items():
        color = SLOT_METRIC_COLORS.get(label, "#4b5563")
        dash = ' stroke-dasharray="4 3"' if label == "SM throughput" and stacked else ""
        width_px = "1.2" if label == "SM throughput" and stacked else "1.6"
        polyline = " ".join(f"{x_of(time_ms):.1f},{y_of(value):.1f}" for time_ms, value in points)
        parts.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="{width_px}"{dash} '
            f'points="{polyline}"/>'
        )
        if label != "SM throughput" or not stacked:
            parts.extend(
                f'<circle cx="{x_of(time_ms):.1f}" cy="{y_of(value):.1f}" r="2" fill="{color}"/>'
                for time_ms, value in points
            )

    for lane_index, lane in enumerate(launch_lanes):
        y = lane_top + lane_index * lane_height
        parts.append(
            f'<rect x="{left}" y="{y}" width="{chart_width}" height="{lane_height-4}" '
            'fill="#fafbfc" stroke="#e5e7eb"/>'
            f'<text x="{width-right+8}" y="{y+lane_height/2+2:.1f}" '
            f'font-weight="700">{html.escape(lane)}</text>'
        )
    lane_indices = {lane: index for index, lane in enumerate(launch_lanes)}
    for window in profile.launch_windows:
        if window.lane not in lane_indices:
            continue
        start_ms = max(window.start_us / 1e3, 0.0)
        end_ms = min(window.end_us / 1e3, span_ms)
        if end_ms <= start_ms:
            continue
        start = x_of(start_ms)
        end = x_of(end_ms)
        y = lane_top + lane_indices[window.lane] * lane_height
        parts.append(
            f'<rect x="{start+1:.1f}" y="{y+2}" width="{max(end-start-2, 1):.1f}" '
            f'height="{lane_height-8}" rx="2" fill="none" stroke="#9aa3ad" '
            'stroke-dasharray="3 2" stroke-width="1"/>'
        )
    for span in _timeline_spans(profile.measured_spans):
        if span.lane not in lane_indices:
            continue
        start_ms = max(span.start_us / 1e3, 0.0)
        end_ms = min(span.end_us / 1e3, span_ms)
        if end_ms <= start_ms:
            continue
        start = x_of(start_ms)
        end = x_of(end_ms)
        y = lane_top + lane_indices[span.lane] * lane_height
        width_px = max(end - start - 2, 1)
        if span.kind == "wait":
            parts.append(
                f'<rect x="{start+1:.1f}" y="{y+2}" width="{width_px:.1f}" '
                f'height="{lane_height-8}" rx="2" fill="url(#wait-hatch)" '
                'stroke="#9aa3ad" stroke-width="0.6"/>'
            )
            continue
        color = MEASURED_COLORS.get(span.lane, "#4b5563")
        parts.append(
            f'<rect x="{start+1:.1f}" y="{y+2}" width="{width_px:.1f}" '
            f'height="{lane_height-8}" rx="2" fill="{color}" opacity="0.92"/>'
        )
        if width_px >= 36:
            parts.append(
                f'<text class="on-fill" x="{(start+end)/2:.1f}" y="{y+lane_height/2+2:.1f}" '
                f'text-anchor="middle" font-size="8.5">'
                f"{html.escape(span.lane.split(' / ')[0])}</text>"
            )

    for window in profile.launch_windows:
        if window.lane not in lane_indices:
            continue
        deadline_ms = window.end_us / 1e3
        if not 0.0 <= deadline_ms <= span_ms:
            continue
        x = x_of(deadline_ms)
        y = lane_top + lane_indices[window.lane] * lane_height
        parts.append(
            f'<line x1="{x:.1f}" y1="{y-1}" x2="{x:.1f}" y2="{y+lane_height-3}" '
            f'stroke="{DEADLINE_COLOR}" stroke-width="1.6"/>'
        )

    for index, kind in enumerate(profile.slot_kinds):
        start = x_of(index * profile.slot_us / 1e3)
        end = x_of((index + 1) * profile.slot_us / 1e3)
        box_width = max(end - start - 3, 1)
        parts.append(
            f'<rect x="{start+1.5:.1f}" y="{slot_lane_top:.1f}" '
            f'width="{box_width:.1f}" height="{lane_height-6:.1f}" '
            f'rx="3" fill="{SLOT_KIND_COLORS.get(kind, "#6b7280")}" opacity="0.85"/>'
        )
        dl_enabled = (
            profile.dl_enabled[index] if index < len(profile.dl_enabled) else True
        )
        if not dl_enabled:
            parts.append(
                f'<rect x="{start+1.5:.1f}" y="{slot_lane_top:.1f}" '
                f'width="{box_width:.1f}" height="{lane_height-6:.1f}" '
                'rx="3" fill="url(#dl-off-hatch)" stroke="#fff" stroke-width="0.6"/>'
            )
        parts.append(
            f'<text class="on-fill" x="{(start+end)/2:.1f}" '
            f'y="{slot_lane_top+lane_height/2-1:.1f}" text-anchor="middle" '
            f'font-weight="700">Slot {index} ({kind})</text>'
        )
    parts.append(
        f'<text x="{width-right+8}" y="{slot_lane_top+lane_height/2-1:.1f}" '
        'font-weight="700">Scheduler slot</text>'
        f'<text x="{left}" y="{lane_top-9}" font-weight="700">'
        "Measured CUPTI kernels (solid) and start-delay/offload waits (hatch); "
        "dashed boxes are YAML start_delay + latency_budget on tdd_slot_config slots</text>"
    )

    # Channel areas and metric traces sit in the plot's top-right corner.
    swatches = [
        (lane, MEASURED_COLORS.get(lane, "#4b5563"), False)
        for lane in launch_lanes
        if lane in profile.channel_series
    ]
    traces = [
        (label, SLOT_METRIC_COLORS.get(label, "#4b5563"), True) for label in profile.series
    ]
    box_width, row_height = 132, 15
    box_x = width - right - 8 - box_width
    box_y = plot_top + 16
    parts.append(
        f'<rect x="{box_x:.1f}" y="{box_y}" width="{box_width}" '
        f'height="{(len(swatches) + len(traces)) * row_height + 10}" rx="4" '
        'fill="#fff" fill-opacity="0.88" stroke="#e5e7eb"/>'
    )
    for row, (label, color, is_trace) in enumerate(swatches + traces):
        text_y = box_y + 15 + row * row_height
        if is_trace:
            dash = ' stroke-dasharray="4 3"' if label == "SM throughput" and stacked else ""
            parts.append(
                f'<line x1="{box_x+8:.1f}" y1="{text_y-4}" x2="{box_x+22:.1f}" '
                f'y2="{text_y-4}" stroke="{color}" stroke-width="1.8"{dash}/>'
            )
        else:
            parts.append(
                f'<rect x="{box_x+8:.1f}" y="{text_y-8}" width="12" height="9" rx="1" '
                f'fill="{color}" fill-opacity="0.72"/>'
            )
        parts.append(f'<text x="{box_x+28:.1f}" y="{text_y}">{html.escape(label)}</text>')
    legend_y = height - 20
    legend_x = left
    for kind, caption in (("D", "Nominal D"), ("S", "Nominal S"), ("U", "Nominal U")):
        if kind not in profile.slot_kinds:
            continue
        parts.append(
            f'<rect x="{legend_x:.1f}" y="{legend_y-9}" width="12" height="9" rx="2" '
            f'fill="{SLOT_KIND_COLORS.get(kind, "#6b7280")}"/>'
            f'<text x="{legend_x+16:.1f}" y="{legend_y}">{html.escape(caption)}</text>'
        )
        legend_x += 84
    parts.append(
        f'<rect x="{legend_x:.1f}" y="{legend_y-9}" width="12" height="9" rx="2" fill="#4e79a7"/>'
        f'<text x="{legend_x+16:.1f}" y="{legend_y}">Measured kernel</text>'
    )
    legend_x += 118
    parts.append(
        f'<rect x="{legend_x:.1f}" y="{legend_y-9}" width="12" height="9" fill="url(#wait-hatch)" '
        'stroke="#9aa3ad"/>'
        f'<text x="{legend_x+16:.1f}" y="{legend_y}">Delay/wait</text>'
    )
    legend_x += 92
    parts.append(
        f'<rect x="{legend_x:.1f}" y="{legend_y-9}" width="12" height="9" fill="none" '
        'stroke="#9aa3ad" stroke-dasharray="3 2"/>'
        f'<text x="{legend_x+16:.1f}" y="{legend_y}">Intended budget</text>'
    )
    legend_x += 116
    parts.append(
        f'<line x1="{legend_x+6:.1f}" y1="{legend_y-10}" x2="{legend_x+6:.1f}" '
        f'y2="{legend_y+1}" stroke="{DEADLINE_COLOR}" stroke-width="1.8"/>'
        f'<text x="{legend_x+16:.1f}" y="{legend_y}">Channel deadline</text>'
    )
    if not all(profile.dl_enabled):
        legend_x += 122
        parts.append(
            f'<rect x="{legend_x:.1f}" y="{legend_y-9}" width="12" height="9" rx="2" '
            f'fill="{SLOT_KIND_COLORS["D"]}" opacity="0.85"/>'
            f'<rect x="{legend_x:.1f}" y="{legend_y-9}" width="12" height="9" rx="2" '
            'fill="url(#dl-off-hatch)"/>'
            f'<text x="{legend_x+16:.1f}" y="{legend_y}">DL disabled in slot config</text>'
        )
    parts.append(
        f'<text x="{left+chart_width/2:.1f}" y="{plot_bottom+34}" text-anchor="middle">'
        "Time from GPU-anchored scheduler slot 0 boundary (ms)</text>"
        f'<text x="14" y="{plot_top+plot_height/2:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 14 {plot_top+plot_height/2:.1f})">% of peak</text></svg>'
    )
    return "".join(parts)


def _nvidia_smi() -> dict[str, str]:
    query = "name,driver_version,compute_cap,multiprocessor_count"
    try:
        result = subprocess.run(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return {}
    fields = [field.strip() for field in result.stdout.splitlines()[0].split(",")]
    if len(fields) != 4:
        return {}
    return dict(zip(("GPU", "Driver", "Compute capability", "SM count"), fields))


def _metric_card(label: str, value: object, detail: str = "", css_class: str = "") -> str:
    return (
        f'<div class="metric {html.escape(css_class)}"><span>{html.escape(label)}</span>'
        f"<strong>{html.escape(str(value))}</strong><small>{html.escape(detail)}</small></div>"
    )


def _bar_svg(rows: Sequence[PowerRow]) -> str:
    if not rows:
        return '<p class="missing">No power samples were captured.</p>'
    width, height = 900, 260
    left, right, top, bottom = 58, 20, 24, 46
    chart_width = width - left - right
    chart_height = height - top - bottom
    max_power = max(row.max_power_w for row in rows) * 1.1
    bar_width = chart_width / max(len(rows), 1) * 0.62
    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" '
        'aria-label="Maximum power by cell count">'
    ]
    for tick in range(5):
        value = max_power * tick / 4
        y = top + chart_height - chart_height * tick / 4
        parts.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" '
            'stroke="#e5e7eb"/>'
            f'<text x="{left-8}" y="{y+4:.1f}" text-anchor="end">{value:.1f}</text>'
        )
    step = chart_width / len(rows)
    for index, row in enumerate(rows):
        x = left + index * step + (step - bar_width) / 2
        bar_height = chart_height * row.max_power_w / max_power
        y = top + chart_height - bar_height
        parts.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width:.1f}" '
            f'height="{bar_height:.1f}" rx="3"/>'
            f'<text x="{x+bar_width/2:.1f}" y="{y-6:.1f}" text-anchor="middle">'
            f"{row.max_power_w:.2f}</text>"
            f'<text x="{x+bar_width/2:.1f}" y="{height-bottom+20}" text-anchor="middle">'
            f"{row.cells}C</text>"
        )
    parts.append(
        f'<text x="15" y="{top+chart_height/2:.1f}" transform="rotate(-90 15 '
        f'{top+chart_height/2:.1f})" text-anchor="middle">Power (W)</text></svg>'
    )
    return "".join(parts)


def _memory_rows(
    entries: Sequence[tuple[int, Mapping[str, Any]]],
) -> list[tuple[int, Mapping[str, float]]]:
    rows: list[tuple[int, Mapping[str, float]]] = []
    for cells, entry in entries:
        raw = entry.get("memoryUseMB")
        if not isinstance(raw, dict):
            continue
        values = {
            channel: float(raw.get(channel, 0.0))
            for channel in MEMORY_CHANNELS
            if isinstance(raw.get(channel, 0.0), (int, float))
        }
        values["total"] = float(raw.get("total", sum(values.values())))
        if values["total"] <= 0:
            continue
        rows.append((cells, values))
    return rows


def _memory_footprint_svg(rows: Sequence[tuple[int, Mapping[str, float]]]) -> str:
    """Draw allocated device memory by channel and cell count."""
    if not rows:
        return '<p class="missing">No device-memory footprint data was captured.</p>'
    width, height = 1000, 390
    left, right, top, bottom = 70, 20, 28, 82
    chart_width = width - left - right
    chart_height = height - top - bottom
    maximum = max(values["total"] for _, values in rows) * 1.08
    step = chart_width / len(rows)
    bar_width = step * 0.68
    parts = [
        f'<svg class="memory" viewBox="0 0 {width} {height}" role="img" '
        'aria-label="Allocated device memory by channel and cell count">'
    ]
    for tick in range(6):
        value = maximum * tick / 5
        y = top + chart_height * (1 - tick / 5)
        parts.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" '
            'stroke="#e5e7eb"/>'
            f'<text x="{left-8}" y="{y+4:.1f}" text-anchor="end">{value:.0f}</text>'
        )
    active_channels = [
        channel
        for channel in MEMORY_CHANNELS
        if any(values.get(channel, 0.0) > 0 for _, values in rows)
    ]
    for index, (cells, values) in enumerate(rows):
        x = left + index * step + (step - bar_width) / 2
        accumulated = 0.0
        for channel in active_channels:
            value = values.get(channel, 0.0)
            band_height = chart_height * value / maximum
            y = top + chart_height - chart_height * (accumulated + value) / maximum
            parts.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width:.1f}" '
                f'height="{band_height:.1f}" fill="{MEMORY_COLORS[channel]}"/>'
            )
            accumulated += value
        total_y = top + chart_height - chart_height * values["total"] / maximum
        parts.append(
            f'<text x="{x+bar_width/2:.1f}" y="{total_y-6:.1f}" text-anchor="middle">'
            f'{values["total"]:.1f}</text>'
            f'<text x="{x+bar_width/2:.1f}" y="{height-bottom+20}" text-anchor="middle">'
            f"{cells}C</text>"
        )
    legend_x, legend_y = left, height - 18
    for channel in active_channels:
        parts.append(
            f'<rect x="{legend_x}" y="{legend_y-9}" width="12" height="8" '
            f'fill="{MEMORY_COLORS[channel]}"/>'
            f'<text x="{legend_x+16}" y="{legend_y-1}">{channel}</text>'
        )
        legend_x += 74
    parts.append(
        f'<text x="16" y="{top+chart_height/2:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 16 {top+chart_height/2:.1f})">Allocated memory (MiB)</text>'
        "</svg>"
    )
    return "".join(parts)


def _du_memory_profile(run_dir: Path) -> DuMemoryProfile | None:
    path = run_dir / DU_MEMORY_PROFILE
    if not path.is_file():
        return None
    try:
        raw = _read_json(path)
        if raw.get("schema_version") != 1 or not isinstance(raw.get("series"), list):
            return None
        series: list[Mapping[str, float]] = []
        for sample in raw["series"]:
            if not isinstance(sample, dict) or not isinstance(sample.get("time_us"), (int, float)):
                continue
            values = {
                str(key): float(value)
                for key, value in sample.items()
                if isinstance(value, (int, float))
            }
            series.append(values)
        capacity = raw.get("l2_capacity_mib")
        coverage = raw.get("coverage_percent")
        if not series or not isinstance(capacity, (int, float)) or float(capacity) <= 0:
            return None
        return DuMemoryProfile(
            model=str(raw.get("model", "unspecified")),
            l2_capacity_mib=float(capacity),
            coverage_percent=float(coverage) if isinstance(coverage, (int, float)) else None,
            series=series,
        )
    except (OSError, ValueError, json.JSONDecodeError):
        return None


def _du_working_set_svg(profile: DuMemoryProfile) -> str:
    """Draw a modeled live working set against physical L2 capacity."""
    width, height = 1000, 350
    left, right, top, bottom = 70, 20, 28, 62
    chart_width = width - left - right
    chart_height = height - top - bottom
    times = [sample["time_us"] for sample in profile.series]
    totals = [
        sample.get("total_mib", sum(sample.get(channel, 0.0) for channel in MEMORY_CHANNELS))
        for sample in profile.series
    ]
    minimum_time, maximum_time = min(times), max(times)
    maximum_value = max(max(totals), profile.l2_capacity_mib) * 1.12

    def x_of(value: float) -> float:
        span = maximum_time - minimum_time
        return left + chart_width * ((value - minimum_time) / span if span else 0.0)

    def y_of(value: float) -> float:
        return top + chart_height * (1 - value / maximum_value)

    parts = [
        f'<svg class="memory" viewBox="0 0 {width} {height}" role="img" '
        'aria-label="Modeled DU live working set compared with L2 capacity">'
    ]
    for tick in range(6):
        value = maximum_value * tick / 5
        y = y_of(value)
        parts.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" '
            'stroke="#e5e7eb"/>'
            f'<text x="{left-8}" y="{y+4:.1f}" text-anchor="end">{value:.1f}</text>'
        )
    for channel in MEMORY_CHANNELS:
        points = [
            f"{x_of(sample['time_us']):.1f},{y_of(sample.get(channel, 0.0)):.1f}"
            for sample in profile.series
        ]
        if any(sample.get(channel, 0.0) > 0 for sample in profile.series):
            parts.append(
                f'<polyline fill="none" stroke="{MEMORY_COLORS[channel]}" '
                f'stroke-width="1.2" opacity="0.75" points="{" ".join(points)}"/>'
            )
    total_points = " ".join(
        f"{x_of(time):.1f},{y_of(total):.1f}" for time, total in zip(times, totals)
    )
    capacity_y = y_of(profile.l2_capacity_mib)
    parts.append(
        f'<line x1="{left}" y1="{capacity_y:.1f}" x2="{width-right}" y2="{capacity_y:.1f}" '
        'stroke="#c62828" stroke-width="1.5" stroke-dasharray="6 4"/>'
        f'<text x="{width-right-4}" y="{capacity_y-6:.1f}" text-anchor="end" fill="#c62828">'
        f"L2 capacity {profile.l2_capacity_mib:.1f} MiB</text>"
        f'<polyline fill="none" stroke="#111" stroke-width="2.2" points="{total_points}"/>'
        f'<text x="{left+chart_width/2:.1f}" y="{height-18}" text-anchor="middle">'
        "Pattern-relative time (µs)</text>"
        f'<text x="16" y="{top+chart_height/2:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 16 {top+chart_height/2:.1f})">Live set (MiB)</text></svg>'
    )
    return "".join(parts)


def _cdf_svg(
    channel: str,
    series: Sequence[tuple[str, Sequence[float], str, bool]],
    budget_us: float | None,
) -> str:
    """Draw one empirical CDF: latency (µs) vs cumulative probability."""
    valid = [(label, samples, color, confirmed) for label, samples, color, confirmed in series if samples]
    if not valid:
        return f'<p class="missing">No {html.escape(channel)} samples.</p>'
    xmax = max(max(samples) for _, samples, _, _ in valid)
    if budget_us is not None and budget_us > 0:
        xmax = max(xmax, budget_us)
    xmax *= 1.05 if xmax > 0 else 1.0
    width, height = 420, 292
    left, right, top, bottom = 46, 16, 28, 56
    chart_w = width - left - right
    chart_h = height - top - bottom

    def px(x: float, y: float) -> tuple[float, float]:
        return left + chart_w * (x / xmax if xmax else 0), top + chart_h * (1 - y)

    parts = [
        f'<svg class="cdf" viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="{html.escape(channel)} latency CDF">'
        f'<text x="{width/2:.0f}" y="16" text-anchor="middle" class="cdf-title">'
        f"{html.escape(channel)}</text>"
    ]
    for tick in range(5):
        y_val = tick / 4
        _, y = px(0, y_val)
        parts.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" stroke="#e5e7eb"/>'
            f'<text x="{left-6}" y="{y+3.5:.1f}" text-anchor="end">{y_val:.2f}</text>'
        )
    for tick in range(5):
        x_val = xmax * tick / 4
        x, _ = px(x_val, 0)
        parts.append(
            f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top+chart_h}" stroke="#eef1f4"/>'
            f'<text x="{x:.1f}" y="{height-bottom+16}" text-anchor="middle">{x_val:.0f}</text>'
        )
    _, p99_y = px(0, 0.99)
    parts.append(
        f'<line x1="{left}" y1="{p99_y:.1f}" x2="{width-right}" y2="{p99_y:.1f}" '
        'stroke="#9aa4b2" stroke-dasharray="3 3"/>'
    )
    if budget_us is not None and budget_us > 0:
        bx, _ = px(budget_us, 0)
        parts.append(
            f'<line x1="{bx:.1f}" y1="{top}" x2="{bx:.1f}" y2="{top+chart_h}" '
            'stroke="#c62828" stroke-dasharray="5 4"/>'
            f'<text x="{min(bx+4, width-right-4):.1f}" y="{top+12}" fill="#c62828">'
            f"{budget_us:.0f} µs</text>"
        )
    for label, samples, color, confirmed in valid:
        xs, ys = _downsample(*_empirical_cdf(samples))
        points = " ".join(f"{px(x, y)[0]:.1f},{px(x, y)[1]:.1f}" for x, y in zip(xs, ys))
        width_attr = "2.4" if confirmed else "1.5"
        parts.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="{width_attr}" points="{points}"/>'
        )
    legend_x = left
    legend_y = height - 10
    for label, _, color, confirmed in valid:
        weight = "700" if confirmed else "400"
        parts.append(
            f'<rect x="{legend_x:.1f}" y="{legend_y-8}" width="12" height="3" fill="{color}"/>'
            f'<text x="{legend_x+16:.1f}" y="{legend_y-1}" font-weight="{weight}">'
            f"{html.escape(label)}</text>"
        )
        legend_x += 42
    parts.append(
        f'<text x="{left+chart_w/2:.1f}" y="{height-bottom+16}" text-anchor="middle">Latency (µs)</text>'
        f'<text x="12" y="{top+chart_h/2:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 12 {top+chart_h/2:.1f})">CDF</text></svg>'
    )
    return "".join(parts)


def _cdf_grid(
    entries: Sequence[tuple[int, Mapping[str, Any]]],
    constraints: Mapping[str, Any],
    confirmed: int,
) -> str:
    """One CDF per channel, overlaying every swept cell count."""
    cards: list[str] = []
    for channel in CHANNEL_ORDER:
        series: list[tuple[str, list[float], str, bool]] = []
        for index, (cells, entry) in enumerate(entries):
            samples = _combined_channel_samples(entry, channel)
            if not samples:
                continue
            color = CDF_COLORS[index % len(CDF_COLORS)]
            series.append((f"{cells}C", samples, color, cells == confirmed))
        if not series:
            continue
        budget = constraints.get(channel)
        budget_us = float(budget) if isinstance(budget, (int, float)) else None
        cards.append(f'<div class="cdf-card">{_cdf_svg(channel, series, budget_us)}</div>')
    if not cards:
        return '<p class="missing">No latency samples available for CDFs.</p>'
    return '<div class="cdf-grid">' + "".join(cards) + "</div>"


def _tv_id(filename: object) -> int | None:
    match = re.search(r"TVnr_(?:DLMIX_|ULMIX_)?(\d+)_", str(filename))
    return int(match.group(1)) if match else None


def _vector_ids(test_config: Mapping[str, Any], channel: str) -> list[int]:
    files = test_config.get("vector_files", {})
    if not isinstance(files, dict):
        return []
    names = files.get(channel, [])
    if not isinstance(names, list):
        return []
    return [tv_id for name in names if (tv_id := _tv_id(name)) is not None]


def _cell_load(test_config: Mapping[str, Any], confirmed: int) -> list[CellLoad] | None:
    """Derive DL/UL MHz-Layers from the pattern-103 TVs used by this case."""
    dl_ids = _vector_ids(test_config, "PDSCH")
    ul_ids = _vector_ids(test_config, "PUSCH")
    if not dl_ids or not ul_ids:
        return None
    if not all(tv_id in PATTERN_103_DLMIX for tv_id in dl_ids):
        return None
    if not all(tv_id in PATTERN_103_ULMIX for tv_id in ul_ids):
        return None
    prb = 273
    bandwidth_mhz = FR1_MU1_PRB_TO_MHZ[prb]
    source = "pattern 103, 4TR, 273 PRB @ 30 kHz SCS"
    return [
        CellLoad("Downlink", confirmed, bandwidth_mhz, 4, prb, source),
        CellLoad("Uplink", confirmed, bandwidth_mhz, 2, prb, source),
    ]


def _cell_load_table(loads: Sequence[CellLoad] | None) -> str:
    if not loads:
        return (
            '<p class="missing">Cell bandwidth configuration is unavailable. '
            "The report currently maps pattern-103 (F08 4TR) PDSCH/PUSCH TVs only.</p>"
        )
    rows = [
        (
            html.escape(load.direction),
            str(load.cells),
            str(load.bandwidth_mhz),
            str(load.layers),
            f"{load.mhz_layers:,}",
        )
        for load in loads
    ]
    formula = (
        f"{loads[0].cells} × {loads[0].bandwidth_mhz} MHz × "
        f"{loads[0].layers} DL / {loads[1].layers} UL layers"
        if len(loads) == 2
        else ""
    )
    return (
        f'<p class="subtitle">{html.escape(loads[0].source)}. '
        f"MHz-Layers = cells × bandwidth × layers/cell"
        f"{f' ({formula})' if formula else ''}.</p>"
        + _table(
            ("Direction", "Cells", "Bandwidth (MHz)", "Layers / cell", "Total (MHz-Layers)"),
            rows,
        )
    )


def _table(headers: Sequence[str], rows: Iterable[Sequence[str]]) -> str:
    head = "".join(f"<th>{html.escape(header)}</th>" for header in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{value}</td>" for value in row) + "</tr>" for row in rows
    )
    return f'<div class="table-scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def generate_report(run_dir: Path, output_path: Path) -> None:
    """Generate the run report.

    Args:
        run_dir: Directory containing one completed CICD run.
        output_path: HTML file to create.

    Raises:
        FileNotFoundError: If required run artifacts are missing.
        ValueError: If the run artifacts do not contain the confirmed cell.
    """
    results_path = run_dir / "results.log"
    if not results_path.is_file():
        raise FileNotFoundError(f"missing required artifact: {results_path}")
    results = _read_key_values(results_path)
    confirmed = int(results["confirmed_capacity"])

    latency_paths = [
        path for path in run_dir.glob(LATENCY_JSON_GLOB) if "_power_" not in path.name
    ]
    combined_paths = [
        path for path in latency_paths if not re.search(r"_\d+cells\.json$", path.name)
    ]
    if not combined_paths:
        raise FileNotFoundError(f"no combined latency JSON in {run_dir}")
    latency_data = _read_json(combined_paths[0])
    entries = _cell_entries(latency_data)
    confirmed_entry = next((entry for cells, entry in entries if cells == confirmed), None)
    if confirmed_entry is None:
        raise ValueError(f"confirmed cell {confirmed} not found in {combined_paths[0]}")
    confirmed_paths = [
        path for path in latency_paths if path.name.endswith(f"_{confirmed}cells.json")
    ]
    if confirmed_paths:
        confirmed_data = _read_json(confirmed_paths[0])
        confirmed_entries = _cell_entries(confirmed_data)
        if confirmed_entries:
            confirmed_entry = dict(confirmed_entries[0][1])
            constraints = confirmed_data.get("constraints")
            if isinstance(constraints, dict):
                confirmed_entry["cell constraints"] = constraints

    power_paths = list(run_dir.glob(POWER_JSON_GLOB))
    power_rows = _power_rows(_read_json(power_paths[0])) if power_paths else []
    latency_rows = _latency_rows(confirmed_entry)
    memory_rows = _memory_rows(entries)
    test_config = latency_data.get("testConfig", {})
    cell_load = _cell_load(test_config, confirmed)
    function_logs = sorted(run_dir.glob("function_*c.log"))
    functionality = (
        _functional_results(function_logs[0])
        if function_logs
        else FunctionalityResult("NOT CAPTURED", {})
    )
    sm_usage = _sm_usage(run_dir)
    channel_sm = _channel_sm_usage(run_dir)
    slot_profile = _slot_profile(run_dir, str(test_config.get("pattern", "")))
    du_memory_profile = _du_memory_profile(run_dir)

    capacity_rows = []
    for cells, entry in entries:
        percentages = entry.get("ontimePercent", {})
        passed = bool(percentages) and all(
            isinstance(value, (int, float)) and float(value) >= 1.0
            for value in percentages.values()
        )
        capacity_rows.append(
            (
                f"{cells}C",
                f'<span class="status {"pass" if passed else "fail"}">'
                f'{"PASS" if passed else "FAIL"}</span>',
                str(len(next((value for value in entry.values() if isinstance(value, list)), []))),
            )
        )

    latency_table_rows = []
    for row in latency_rows:
        budget = f"{row.budget_us:.0f}" if row.budget_us is not None else "—"
        on_time = f"{100 * row.on_time:.1f}%" if row.on_time is not None else "—"
        status = "pass" if row.on_time is not None and row.on_time >= 1.0 else "fail"
        latency_table_rows.append(
            (
                html.escape(row.channel),
                str(row.samples),
                f"{row.median_us:.2f}",
                f"{row.p99_us:.2f}",
                f"{row.max_us:.2f}",
                budget,
                f'<span class="status {status}">{on_time}</span>',
            )
        )

    power_table_rows = [
        (
            f"{row.cells}C",
            str(row.samples),
            f"{row.median_power_w:.2f}",
            f"{row.max_power_w:.2f}",
            f"{row.max_temperature_c:.0f}" if row.max_temperature_c is not None else "—",
        )
        for row in power_rows
    ]

    peak_power = max((row.max_power_w for row in power_rows), default=None)
    peak_temperature = max(
        (row.max_temperature_c for row in power_rows if row.max_temperature_c is not None),
        default=None,
    )
    memory = confirmed_entry.get("memoryUseMB", {})
    memory_total = memory.get("total") if isinstance(memory, dict) else None
    confirmed_memory = next(
        (values for cells, values in memory_rows if cells == confirmed),
        {},
    )
    memory_breakdown_rows = [
        (
            channel,
            f"{confirmed_memory.get(channel, 0.0):.3f}",
            f"{100 * confirmed_memory.get(channel, 0.0) / confirmed_memory['total']:.1f}%"
            if confirmed_memory.get("total", 0.0) > 0
            else "—",
        )
        for channel in MEMORY_CHANNELS
        if confirmed_memory.get(channel, 0.0) > 0
    ]
    if du_memory_profile is None:
        du_memory_html = (
            f'<p class="missing">No <code>{DU_MEMORY_PROFILE}</code> artifact was captured. '
            "L2 occupancy cannot be inferred from device allocations or Nsight Systems GPU "
            "metrics. The chart above is allocated device memory, not instantaneous L2 usage.</p>"
        )
    else:
        total_values = [
            sample.get(
                "total_mib",
                sum(sample.get(channel, 0.0) for channel in MEMORY_CHANNELS),
            )
            for sample in du_memory_profile.series
        ]
        coverage_note = (
            f" | mapped-buffer coverage {du_memory_profile.coverage_percent:.1f}%"
            if du_memory_profile.coverage_percent is not None
            else ""
        )
        du_memory_html = (
            '<div class="metrics">'
            f'{_metric_card("Live-set peak", f"{max(total_values):.2f} MiB", "Modeled simultaneous demand")}'
            f'{_metric_card("Physical L2", f"{du_memory_profile.l2_capacity_mib:.1f} MiB", "Capacity reference")}'
            "</div>"
            f'<p class="subtitle">Model: {html.escape(du_memory_profile.model)}'
            f"{coverage_note}. This is modeled demand, not measured cache occupancy.</p>"
            f"{_du_working_set_svg(du_memory_profile)}"
        )
    nsys_reports = list((run_dir / "nsys").glob("*.nsys-rep"))
    nsys_message = (
        f'{len(nsys_reports)} trace(s) captured'
        if nsys_reports
        else "No .nsys-rep was preserved; only the capture log is available."
    )
    if sm_usage is None:
        sm_usage_html = (
            '<p class="missing">SM utilization is unavailable. Enable SQLite export for the '
            "Nsight Systems capture.</p>"
        )
    else:
        sm_usage_html = (
            '<div class="metrics sm-metrics">'
            f'{_metric_card("Active-window mean", f"{sm_usage.active_mean:.1f}%", "SMs Active throughput")}'
            f'{_metric_card("Active-window P99", f"{sm_usage.active_p99:.1f}%", "SMs Active throughput")}'
            f'{_metric_card("Peak", f"{sm_usage.active_max:.1f}%", "SMs Active throughput")}'
            f'{_metric_card("Physical SMs", sm_usage.sm_count if sm_usage.sm_count is not None else "N/A", "GPU total")}'
            "</div>"
            '<p class="subtitle">'
            f"{sm_usage.active_samples} active GPU samples out of {sm_usage.samples}; "
            f"whole-capture mean {sm_usage.capture_mean:.1f}%. Active windows are samples "
            "with GR Active above 1%.</p>"
        )
    sm_count_label = (
        str(channel_sm.sm_count)
        if channel_sm is not None and channel_sm.sm_count is not None
        else "device"
    )
    if channel_sm is None:
        channel_sm_html = (
            '<p class="missing">No per-channel SM breakdown. The capture needs SQLite export '
            "with CUPTI kernel records and GPU metric sampling.</p>"
        )
    else:
        overlap_note = (
            " Concurrent lanes: "
            + "; ".join(
                f"{html.escape(label)} ({count} samples, {mean:.0f}% mean)"
                for label, count, mean in channel_sm.overlaps
            )
            + "."
            if channel_sm.overlaps
            else ""
        )
        silent_note = (
            " No compute kernels were captured for "
            + ", ".join(html.escape(lane) for lane in channel_sm.silent_lanes)
            + ", so those channels contribute no measured SM time. Check the case YAML before "
            "reading that as a gap: an offload path (<code>kernel_sel_option: 3</code>) replaces "
            "a channel's kernels with a per-cell delay proxy."
            if channel_sm.silent_lanes
            else ""
        )
        channel_sm_html = (
            f"{_channel_sm_table(channel_sm)}"
            '<p class="subtitle">'
            f"CUPTI kernel window {channel_sm.window_us:.0f} µs | sampling "
            f"{channel_sm.sample_us:.0f} µs | {channel_sm.shared_samples} samples had two or more "
            f"channels running, {channel_sm.idle_samples} had none."
            f"{overlap_note}{silent_note}</p>"
        )
    if slot_profile is None:
        slot_usage_html = (
            '<p class="missing">No slot-aligned GPU metrics. The capture needs SQLite export '
            "and the pacing kernels that mark slot deadlines.</p>"
        )
    else:
        clock_note = (
            f"GPU clock {slot_profile.clock_mhz:.0f} MHz | "
            if slot_profile.clock_mhz is not None
            else ""
        )
        slot_usage_html = (
            f'<p class="subtitle">Pattern <code>{html.escape(str(test_config.get("pattern", "")))}</code> | '
            f"{len(slot_profile.slot_kinds)} slots x {slot_profile.slot_us:.0f} us | "
            f"{clock_note}sampling {slot_profile.sample_khz:.0f} kHz | "
            f"GPU timer anchor agrees with pacing-grid extrapolation within "
            f"{slot_profile.boundary_error_us:.2f} µs. The upper plot stacks each channel's "
            "share of measured SMs Active; concurrent kernels split the device-wide counter "
            "by launched CTAs so the stack still sums to the dashed SM-throughput envelope. "
            "Solid channel bars below are measured CUPTI "
            "kernel occupancy. A PUSCH frontend followed by its decode/FEC phase is rendered "
            "as one solid PUSCH envelope, so it is not mistaken for two PUSCH schedules; "
            "hatched bars are delay_kernel_us / empty-graph waits; dashed "
            "boxes remain the intended start-delay/budget windows. Pacing kernels "
            "(delay_ns_wait_until) mark slot boundaries and are omitted from the lanes. "
            "The bottom row is the test-bench scheduler slot index; its D/S/U letter is the "
            "nominal direction from the TDD pattern, and cross-hatched cells are slots where "
            f"{html.escape(slot_profile.slot_masks_source)} disables DL processing.</p>"
            f"{_slot_usage_svg(slot_profile)}"
        )

    environment = {
        "Host": platform.node() or "unknown",
        "OS": platform.platform(),
        "Python": platform.python_version(),
        "GPU": str(test_config.get("gpuName", "unknown")),
        **_nvidia_smi(),
        "Git commit": str(test_config.get("git_commit", "unknown")),
        "Effective SM allocation": str(test_config.get("smAllocation", "unknown")),
        "Report generated": datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z"),
    }
    environment_rows = "".join(
        f"<tr><th>{html.escape(key)}</th><td>{html.escape(value)}</td></tr>"
        for key, value in environment.items()
    )
    dl_load = next((load for load in cell_load or [] if load.direction == "Downlink"), None)
    ul_load = next((load for load in cell_load or [] if load.direction == "Uplink"), None)
    report_title = f"Case {results.get('case', 'unknown')} — {results.get('name', '')}"

    document = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(report_title)}</title>
<style>
:root{{--accent:#2e8b57;--blue:#1f6feb;--purple:#8250df;--gold:#b8860b}}
*{{box-sizing:border-box}}body{{margin:0;padding:30px;background:#f4f7f6;color:#1c1e21;
font:14px Arial,Helvetica,sans-serif}}.wrap{{max-width:1200px;margin:auto}}
.report{{background:#fff;padding:30px;border-radius:8px;box-shadow:0 4px 6px #0000001a;
margin-bottom:26px;border-top:4px solid var(--accent)}}.report.latency{{--accent:var(--blue)}}
.report.power{{--accent:var(--gold)}}.report.profiler{{--accent:var(--purple)}}
.report.memory{{--accent:#287271}}
.function-strip{{background:#fff;border:1px solid #d8dee4;border-top:4px solid var(--accent);
border-radius:8px;box-shadow:0 4px 6px #0000001a;margin:16px 0 8px;overflow-x:auto}}
.report .function-strip{{box-shadow:none;margin:16px 0 4px}}
.function-strip table{{min-width:760px}}.function-strip th,.function-strip td{{text-align:center}}
.function-strip th:first-child,.function-strip td:first-child{{text-align:left}}
.function-strip td{{font-size:15px;padding:11px 14px}}
h1{{margin:0 0 4px;color:var(--accent);font-size:24px}}h2{{font-size:17px;margin:28px 0 10px;
border-bottom:2px solid #eee;padding-bottom:5px}}p.subtitle{{margin:0;color:#606770}}
.metrics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin:20px 0}}
.metric{{padding:15px;border:1px solid #e5e7eb;border-radius:7px;background:#fafbfc}}
.metric span,.metric small{{display:block;color:#606770}}.metric strong{{display:block;font-size:24px;
margin:5px 0}}.metric.pass strong{{color:#16813b}}.metric.fail strong{{color:#c62828}}
table{{width:100%;border-collapse:collapse}}th{{background:var(--accent);color:#fff;text-align:left}}
th,td{{padding:7px 9px;border-bottom:1px solid #eee}}tr:nth-child(even) td{{background:#fafbfc}}
table.meta th{{background:none;color:#606770;width:220px}}.table-scroll{{overflow-x:auto}}
.status{{font-weight:700}}.status.pass{{color:#16813b}}.status.fail{{color:#c62828}}
.note{{padding:11px 13px;background:#fff4e5;border-left:3px solid #b54708;color:#713b00}}
.missing{{color:#777;font-style:italic}}svg{{width:100%;height:auto;margin-top:12px}}
.report.power svg rect{{fill:var(--accent)}}svg text{{font-size:11px;fill:#4b5563}}
svg.cdf text.cdf-title{{font-size:13px;fill:#1c1e21;font-weight:700}}
.cdf-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:14px;margin-top:12px}}
.cdf-card{{border:1px solid #e5e7eb;border-radius:7px;padding:6px 8px 2px;background:#fafbfc}}
svg.slots{{border:1px solid #e5e7eb;border-radius:7px;background:#fff}}
svg.slots text{{font-size:10.5px}}svg.slots text.on-fill{{fill:#fff}}svg.memory{{border:1px solid #e5e7eb;border-radius:7px;background:#fff}}
a{{color:#0969da}}code{{background:#f3f4f6;padding:2px 4px;border-radius:3px}}
@media print{{body{{padding:0;background:#fff}}.report{{box-shadow:none;break-inside:avoid}}}}
</style>
</head>
<body><div class="wrap">
<section class="report">
<h1>Aerial GPU Benchmark Results</h1><p class="subtitle">{html.escape(report_title)}</p>
<h2>Cell bandwidth configuration</h2>
{_cell_load_table(cell_load)}
<div class="metrics">
{_metric_card("Confirmed capacity", f"{confirmed}C", f"Expected {results.get('expected_capacity', '?')}C", "pass")}
{_metric_card("DL MHz-Layers", f"{dl_load.mhz_layers:,}" if dl_load else "N/A", f"{dl_load.cells} × {dl_load.bandwidth_mhz} MHz × {dl_load.layers}L" if dl_load else "")}
{_metric_card("UL MHz-Layers", f"{ul_load.mhz_layers:,}" if ul_load else "N/A", f"{ul_load.cells} × {ul_load.bandwidth_mhz} MHz × {ul_load.layers}L" if ul_load else "")}
{_metric_card("Peak measured power", f"{peak_power:.2f} W" if peak_power is not None else "N/A", "1C through confirmed capacity")}
{_metric_card("Peak temperature", f"{peak_temperature:.0f} °C" if peak_temperature is not None else "N/A")}
{_metric_card("Device memory at capacity", f"{float(memory_total):.1f} MiB" if isinstance(memory_total, (int, float)) else "N/A")}
</div>
{_functionality_table(functionality)}
<h2>Run environment</h2><table class="meta"><tbody>{environment_rows}</tbody></table>
</section>
<section class="report latency">
<h1>Latency and Capacity</h1>
<p class="subtitle">300-slot latency characterization against case-specific channel budgets.</p>
<h2>Capacity search</h2>
{_table(("Cell count", "Result", "Representative samples"), capacity_rows)}
<h2>Confirmed {confirmed}C latency</h2>
{_table(("Channel", "Samples", "Median (µs)", "P99 (µs)", "Max (µs)", "Budget (µs)", "On time"), latency_table_rows)}
<h2>Latency CDFs</h2>
<p class="subtitle">Empirical CDFs from the same slot samples as the table. Thick line is confirmed capacity.
 Red dashed line is the channel budget; grey dashed line is P99.</p>
{_cdf_grid(entries, _constraints(confirmed_entry), confirmed)}
</section>
<section class="report power">
<h1>Power and Thermal</h1><p class="subtitle">Maximum power by cell count from the 2000-iteration power sweep.</p>
{_bar_svg(power_rows)}
<h2>Power samples</h2>
{_table(("Cell count", "Samples", "Median power (W)", "Max power (W)", "Max temperature (°C)"), power_table_rows)}
</section>
<section class="report memory">
<h1>Memory Footprint</h1>
<p class="subtitle">Tracked persistent GPU allocations by cuPHY channel. Values scale with the
 configured cell count and are not a live working-set or cache-residency measurement.</p>
{_memory_footprint_svg(memory_rows)}
<h2>Confirmed {confirmed}C allocation breakdown</h2>
{_table(("Channel", "Allocated (MiB)", "Share of total"), memory_breakdown_rows)}
<h2>DU live working set and L2 capacity</h2>
{du_memory_html}
</section>
<section class="report profiler">
<h1>Profiler</h1><p class="subtitle">Nsight Systems and CUPTI report integration.</p>
<h2>SM usage at confirmed maximum capacity ({confirmed}C)</h2>
{sm_usage_html}
<h2>SM usage by channel</h2>
{channel_sm_html}
<p class="note"><strong>How the per-channel split is derived:</strong> kernels are mapped to a
 channel by name, falling back to the majority channel of their CUDA context.
 <em>Kernel time</em> sums each launch's GPU duration, so overlapping channels can exceed the
 wall-clock window. <em>Full-GPU equivalent</em> scales that time by <em>SM breadth</em>, the
 fraction of the {sm_count_label} physical SMs the launch geometry can cover
 (CTAs ÷ SMs, capped at 1), giving the share of the machine each channel asks for.
 <em>SM active %</em> is measured: the Nsight <code>SMs Active</code> samples taken while that
 channel alone was running. Samples with two or more channels in flight are excluded from every
 channel's measured figure and counted under <em>shared</em>, because the counter is device-wide
 and cannot be split between concurrent channels.</p>
<h2>SM usage across scheduler slots</h2>
{slot_usage_html}
<p class="note"><strong>How the dashed windows and deadlines are derived:</strong> they come from the
 run's own <code>cubb_gpu_test_config_*.yaml</code>, not from the trace. The generator reads the
 <code>start_delay</code> and <code>latency_budget</code> sections and, for each channel, opens the
 window at its reference boundary plus <code>start_delay[channel]</code> and closes it one
 <code>latency_budget[channel]</code> later. The reference boundary is the scheduler slot boundary for the
 downlink channels and the uplink
 anchor slot for PUCCH, PUSCH, and PRACH; the second occurrence of a paired channel
 (PUCCH2, PUSCH2) starts where the first one's budget ends. The dashed box is therefore the
 <em>intended</em> window the test bench allows for that channel, and the red vertical line marks its
 closing edge — the per-channel deadline (<code>start_delay + latency_budget</code>) that measured work
 must finish before. Solid bars are measured CUPTI kernel occupancy, so a solid bar ending left of the
 red line is on time with margin, and one crossing it is a late channel.</p>
<p class="note"><strong>PUSCH phase grouping:</strong> a full-GPU cascaded PUSCH commonly has a
 frontend phase followed by decode/FEC. The slot timeline renders that adjacent pair as one solid
 PUSCH envelope to represent one PUSCH operation, while retaining the raw CUPTI spans for SM
 attribution. A delay/offload wait is never folded into the envelope, so an offloaded FEC phase
 remains a distinct hatched segment.</p>
<p class="note"><strong>Scheduler slots versus the TDD pattern:</strong> the bench does not gate work on the
 D/S/U letters of <code>tdd_pattern</code>. It walks the pattern-length list of 500 µs scheduler slots and
 runs a downlink channel in slot <em>i</em> only when <code>tdd_slot_config[tdd_pattern][CHANNEL][i]</code>
 is 1, so a run can legitimately process PDSCH in a slot whose nominal letter is U and leave a
 D-labelled slot empty. On the disabled slots the worker still executes its slot pacing and
 <code>start_delay</code>, which is why those lanes show hatched wait bars and no kernels. This plot places
 the dashed windows on exactly the slots that <code>tdd_slot_config</code> enables, labels the bottom row by
 scheduler slot index, and cross-hatches the slots where DL processing is switched off, so the drawing
 follows the configuration the bench actually executed rather than the air-interface pattern.</p>
<p class="note"><strong>Metric definitions:</strong>
 <strong>SM throughput</strong> is SMs Active as a percentage of peak sustained activity;
 <strong>SM issue</strong> is warp-instruction issue rate as a percentage of peak sustained rate;
 <strong>Tensor active</strong> is Tensor Core pipeline activity as a percentage of peak sustained
 activity. The stacked channel areas on the same axes are the SMs Active samples attributed
 to each CUPTI lane: a sample with one channel running is credited in full; a sample with two
 or more splits in proportion to launched CTAs. Delay and pacing kernels are omitted, so an
 offload path that launches no compute (PUSCH on 80033) contributes no area.
 <strong>GR Active</strong> indicates graphics/compute engine activity and is used only to
 identify active samples; <strong>Active window</strong> includes samples where GR Active exceeds 1%;
 <strong>Physical SMs</strong> is the GPU's total SM count, not the number allocated to this run.</p>
<p class="note"><strong>Nsight Systems:</strong> {html.escape(nsys_message)}
 Channel timing is taken from CUPTI kernel activity already present in the nsys
 sqlite export. This plot does not add capture overhead. CUPTI PM sampling is
 not captured by this test workflow yet.</p>
</section>
</div></body></html>
"""
    output_path.write_text(document, encoding="utf-8")


def main() -> int:
    """Run the report generator."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Completed CICD run directory")
    parser.add_argument("-o", "--output", type=Path, help="Output HTML path")
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    output = args.output.resolve() if args.output else run_dir / "report.html"
    generate_report(run_dir, output)
    print(f"HTML report: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
