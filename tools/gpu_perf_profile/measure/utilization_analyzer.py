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

"""GPU utilization: the measurement layer.

Implements the measurement half of the methodology in ``docs/methodology_measurement.md``: it
decomposes "utilization" into two orthogonal axes (duty cycle ``D`` and
throughput speed-of-light ``S``, with effective utilization ``U ~ D x S``) plus
occupancy ``O`` as the diagnostic that explains a low ``S``, and it publishes
the quantities that describe how the workload used the GPU -- engine and pipe SOL,
latency tails and violation rates, FLOP/s, power, memory, clocks, and the
provenance of every counter behind them.

It concludes nothing. Every field it writes is a quantity read off the
hardware or computed from ones that were, and ``common/layers.py`` is the
manifest that says so field by field. The test suite fails on any field this
module emits that the manifest does not classify, which is what makes the
output objective in a checkable sense rather than an asserted one: not that it
avoids judgement by taste, but that it could not express one without failing a
test.

Inputs per load point (typically one cell count in a sweep):
  * an Nsight Systems capture (.sqlite or .nsys-rep) -- duty cycle + resource
    SOL time series (read via ``nsys_slot_metrics``);
  * optional Nsight Compute reports (.ncu-rep / .csv) -- per-kernel SOL,
    occupancy, and the peak-engine histogram the regime split is applied to
    (read via ``ncu_parser``);
  * optional testbench sweep JSON -- per-channel per-slot latency tails and
    the ``constraints`` deadlines (read with the same schema as
    ``plot_cell_sweep_percentile``).

This module is a library. The CLI lives in ``run_measure.py``, which writes the
document, the CSV and the summary:

  python3 -m gpu_perf_profile.measure.run_measure --manifest sweep_manifest.json \
      --out-csv utilization.csv --out-json utilization.json
  python3 -m gpu_perf_profile.measure.run_measure --nsys cap.sqlite --cells 20 \
      --slot-budget-us 500 --peak-dram-bw 896 --print
"""
from __future__ import annotations
import json
import math
import os
import re
import shutil
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import numpy as np
_HERE = Path(__file__).resolve().parent
from . import clock_metrics as ckm
from ..common import layers as L
from ..common import infra_kernels as ik
from . import compute_metrics as cm
from . import latency_metrics as lm
from . import memory_metrics as mm
from . import nsys_slot_metrics as nsm
from . import occupancy_model as om
from ..common import slot_grid as sg
from ..common.stats_ladder import stats as _stats
try:
    import pandas as pd
    # The vendored reader, not the sibling tool's. Reaching out of the tree
    # for it left a release able to read every nsys capture and no NCU report
    # at all, which the guard below reported as "no NCU data supplied".
    from . import ncu_reader as ncu
    _HAVE_NCU = True
except Exception:
    _HAVE_NCU = False
@dataclass
class Config:
    """Everything the analysis needs that is not in the captures.

    Device peaks, the deadline and its percentile, the operator's budgets,
    and the tuned ``thresholds`` -- which are carried through to the report
    untouched and never read here. Populated from the manifest.
    """
    peak_dram_bw_gbps: Optional[float] = None
    deadline_percentile: str = 'p99.9'
    slot_budget_us: Optional[float] = None
    nvtx_range: Optional[str] = None
    sweep_json: Optional[str] = None
    nsys_bin: str = 'nsys'
    ncu_bin: str = 'ncu'
    label: str = 'sweep'
    gpu_name: Optional[str] = None
    sm_count: Optional[int] = None
    peak_dram_bw_source: Optional[str] = None
    #: Set by the capture when it left the C2C DRAM rows out of the pass
    #: configs on purpose. Absent on a part whose configs never asked for
    #: them, and on a capture that got them.
    dram_c2c: Optional[Dict[str, Any]] = None
    auto_device_info: bool = True
    trim_to_work_window: bool = True
    tdd_pattern: Optional[str] = None
    pattern_len: Optional[int] = None
    delay_kernel_patterns: Optional[List[str]] = None
    #: The workload's scaffolding kernels, left out of every NCU aggregate.
    #: Written by the adapter for a non-default workload; absent, the default
    #: workload's set (``infra_kernels.DEFAULT_INFRA_KERNELS``) applies.
    infra_kernel_patterns: Optional[List[str]] = None
    total_memory_bytes: Optional[int] = None
    l2_cache_bytes: Optional[int] = None
    #: What the load-point integers mean -- see ``WorkloadAdapter.load_axis``.
    #: Absent on documents written before workloads declared it, which
    #: ``layers.load_axis`` reads as the historical cell ramp.
    load_axis: Optional[Dict[str, Any]] = None
    #: Which workload produced the captures, and what it is in one clause.
    #: Both absent for the default workload, which is what every document
    #: written before adapters existed also looks like. Carried so
    #: prose downstream can name the workload without importing the
    #: adapters, which this layer does not.
    workload: Optional[str] = None
    workload_description: Optional[str] = None
    max_clock_mhz: Optional[float] = None
    # Set by resolve_device_constants alongside the three above. Undeclared
    # until now, so it existed only when device_info could supply it and
    # build_report raised AttributeError on every capture where it could not.
    max_warps_per_sm: Optional[int] = None
    # The rest of the per-SM budgets a CTA competes for, from the same
    # TARGET_INFO_GPU row. They turn a launch's register and shared-memory
    # request into a CTAs-per-SM ceiling, which is what says whether a kernel
    # left the machine idle because its grid was small or because each of its
    # CTAs was expensive. Queried rather than tabulated per architecture, for
    # the reason occupancy_model gives.
    max_registers_per_sm: Optional[int] = None
    max_shmem_per_sm: Optional[int] = None
    max_blocks_per_sm: Optional[int] = None
    threads_per_warp: Optional[int] = None
    requested_clock_mhz: Optional[float] = None
    sm_allocation: Optional[Dict[str, Any]] = None
    power_budget_w: Optional[float] = None
    power_freq_exponent: float = 1.0
    # What the parity check was asked for versus what could be captured. Only
    # isolable channels reach lp.parity_passes, so this is the only record that
    # a requested channel was never attempted (docs/methodology_measurement.md sec 3.4).
    stall_parity_coverage: Optional[Dict[str, Any]] = None
    # Tuned cut points, carried verbatim from the manifest and never read
    # here. They are policy rather than measurement: this module passes them
    # through so that whatever applies them does not have to re-read the
    # manifest to find them.
    thresholds: Dict[str, Any] = field(default_factory=dict)
    # Operator-supplied annotation values -- their deadline, their power
    # envelope, the SOL they consider full. Measurement, not policy: the tuned
    # constants above are a judgement this project made, whereas these are an
    # input, the same way deadline_us and power_budget_w already are. The
    # measurement dashboard draws these and nothing else, which is what lets it
    # ship without carrying our thresholds. See layers.REFERENCE_LINE_KEYS.
    reference_lines: Dict[str, Any] = field(default_factory=dict)
    #: What NCU was told to do with the caches between replays. Its default
    #: (``all``) flushes them, so every isolated duration and hit rate is a
    #: cold-cache figure; recorded so a reader comparing them against the live
    #: run knows which one it has. None when the capture did not record it.
    ncu_cache_control: Optional[str] = None
    ncu_replay_mode: Optional[str] = None


def _delay_rx(cfg: 'Config') -> 're.Pattern':
    """The pacing-kernel matcher for this workload.

    ``delay_kernel_patterns`` is written into the manifest by the workload
    adapter; an explicitly empty list means the workload has no named pacing
    kernel, so nothing is trimmed and every kernel counts as work. Absent the
    key, fall back to the legacy set so existing manifests are unaffected.
    """
    pats = cfg.delay_kernel_patterns
    if pats is None:
        return nsm._DELAY_RX
    return nsm.compile_delay_rx(tuple(pats))


@dataclass
class LoadPoint:
    """One operating point's inputs: its identity and the files captured at it.

    The unit of work. ``analyze_cell`` turns one of these into a
    ``LoadPointResult``, and a sweep is a list of them. ``cells`` is the
    integer identity the report is indexed by; it is a cell count only when
    the workload's axis says so (``Config.load_axis``), and ``name`` is what
    it should be called in prose.
    """
    cells: int
    #: Which pattern this point ran. The other half of its identity: a cell
    #: count alone stopped naming a point once one run could cover two
    #: patterns. None on every run with a single implicit pattern, which
    #: ``layers.load_point_key`` reduces back to the bare cell count.
    pattern: Optional[str] = None
    nsys: Optional[str] = None
    nsys_passes: List[str] = field(default_factory=list)
    ncu: List[str] = field(default_factory=list)
    channel: Optional[str] = None
    label: Optional[str] = None
    name: Optional[str] = None
    slot_budget_us: Optional[float] = None
    power_csv: Optional[str] = None
    pcsampling_csv: Optional[str] = None
    parity_passes: Dict[str, List[str]] = field(default_factory=dict)
    def nsys_list(self) -> List[str]:
        """Ordered list of nsys captures to merge for this load point.

        ``nsys_passes`` (the ordered pass set) takes precedence; otherwise the single
        ``nsys`` field is used. The first entry is the timeline reference for
        duty cycle; later passes only contribute additional metric series.
        """
        if self.nsys_passes:
            return [p for p in self.nsys_passes if p]
        return [self.nsys] if self.nsys else []
_PCT_RE = re.compile('^[Pp]?\\s*([0-9]+(?:\\.[0-9]+)?)\\s*$')
def parse_pct(spec: str) -> Tuple[float, str]:
    """A percentile spec like 'p99.9' as a (fraction, label) pair.

    The fraction is clamped just below 1.0 so that 'p100' stays a valid
    index into a sorted array rather than running off the end.
    """
    m = _PCT_RE.match(str(spec))
    if not m:
        raise ValueError(f'bad percentile spec: {spec!r}')
    pct = float(m.group(1))
    frac = min(pct / 100.0, 0.999999999999)
    return (frac, f'P{pct:g}')
def pct_of(values: Sequence[float], frac: float) -> Optional[float]:
    """The *frac* percentile of *values*, or None if none are finite."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return
    s = np.sort(arr)
    return float(s[min(int(frac * arr.size), arr.size - 1)])
@dataclass
class EngineSOL:
    """One resource engine's speed-of-light summary.

    Two views are kept because they answer different questions:

    * **busy-only** (``*_busy``): the engine's load *while kernels run*. This is
      the efficiency axis ``S`` -- "when the code runs, does it push the
      engine near its speed-of-light?".
    * **overall / aggregate** (``*_overall``): the engine's load averaged over
      the whole slot window (idle included). This is the capacity axis --
      "averaged across the slot, how much room is left for more work?".
    """
    name: str
    unit: str
    mean_busy: float
    p99_busy: float
    cv_busy: float
    sol_p99_busy: float
    sol_mean_busy: float
    mean_overall: float
    p99_overall: float
    sol_p99_overall: float
    sol_mean_overall: float
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
def _to_sol(value: float, kind: str, peak: Optional[float]) -> float:
    if kind == 'pct':
        return min(max(value / 100.0, 0.0), 1.0)
    if peak and peak > 0:
        return min(max(value / peak, 0.0), 1.0)
    return float('nan')
def _engine_from_series(ms: Optional['nsm.MetricSeries'], peak: Optional[float]) -> Optional[EngineSOL]:
    if ms is None or ms.values.size == 0:
        return None
    overall = _stats(ms.values)
    if not overall:
        return
    busy_vals = ms.values[ms.busy_mask] if ms.busy_mask.any() else ms.values
    busy = _stats(busy_vals) or overall
    kind = ms.kind
    return EngineSOL(name=ms.metric_name, unit='pct' if kind == 'pct' else 'gbps', mean_busy=busy['mean'], p99_busy=busy['p99'], cv_busy=busy['cv'], sol_p99_busy=_to_sol(busy['p99'], kind, peak), sol_mean_busy=_to_sol(busy['mean'], kind, peak), mean_overall=overall['mean'], p99_overall=overall['p99'], sol_p99_overall=_to_sol(overall['p99'], kind, peak), sol_mean_overall=_to_sol(overall['mean'], kind, peak))
def analyze_nsys(lp: LoadPoint, cfg: Config) -> Dict[str, Any]:
    # irreducible cflow, using cdg fallback
    """Return duty cycle + per-engine SOL for one load point's nsys capture(s).

    Accepts one *or several* nsys captures (the 4-pass GPU-util/headroom set).
    All passes profile the same deterministic workload, so the first usable
    pass is taken as the timeline reference for duty cycle / kernel intervals,
    and every pass contributes its resolved metric series. When the same
    logical metric appears in more than one pass (e.g. DRAM is in all of
    them), the earliest pass wins -- so put the headline pass (pass 1) first.
    Composite SOL metrics from passes 3/4 (sm_sol / l1tex / l2_agg) are merged
    in and then flow into the S axis and resource headroom automatically.
    """
    out = {'available': False}
    passes = lp.nsys_list()
    if not passes:
        return out
    budget_us = lp.slot_budget_us or cfg.slot_budget_us
    budget_ns = int(budget_us * 1000) if budget_us else None
    series = {}
    duty = None
    kern_n = 0
    kern_n_raw = 0
    work_window_ns = None
    chip = None
    sector_based = None
    pass_files = []
    metric_source = {}
    warnings = []
    drx = _delay_rx(cfg)
    lp_windows: Dict[str, Tuple[int, int]] = {}
    for path in passes:
        try:
            conn = nsm.open_db(path, nsys_bin=cfg.nsys_bin)
        except Exception as e:
            warnings.append(f'open failed for {path}: {e}')
            continue
        kern_raw = nsm.get_kernel_intervals(conn, with_names=True)
        window = nsm.work_window(kern_raw, drx) if cfg.trim_to_work_window else None
        kern = nsm.clip_kernels(kern_raw, window)
        if window:
            lp_windows[path] = (int(window[0]), int(window[1]))
        elif kern.n:
            lp_windows[path] = tuple(int(v) for v in kern.span)
        # Busy-only SOL must be masked by WORK kernels: the testbench's
        # single-warp pacing kernels register as busy while every engine
        # sits idle, so masking on all kernels dilutes the S axis by the
        # same pacing time that used to inflate D.
        merged = nsm.merge_intervals(*nsm.work_intervals(kern, drx))
        if kern.n and not merged:
            # Every sample would be idle, and the busy-only reducers fall back
            # to all samples, so keeping this pass would report pacing as load.
            warnings.append(f'{Path(path).name}: all {kern.n} kernels match the pacing pattern -- '
                            'no workload kernel ran, so this pass is skipped; check the run log')
            lp_windows.pop(path, None)
            conn.close()
            continue
        w0, w1 = window if window else (None, None)
        s = nsm.get_metric_series(conn, merged_intervals=merged, start_ns=w0, end_ns=w1)
        if duty is None:
            nvtx = nsm.get_nvtx_ranges(conn, cfg.nvtx_range) if cfg.nvtx_range else None
            duty = nsm.compute_duty_cycle(kern, slot_budget_ns=budget_ns, nvtx_ranges=nvtx,
                                          pattern_len=cfg.pattern_len,
                                          tdd_pattern=cfg.tdd_pattern,
                                          delay_rx=drx)
            kern_n = kern.n
            kern_n_raw = kern_raw.n
            work_window_ns = list(window) if window else None
            if window and kern_raw.n > kern.n:
                warnings.append(f'{Path(path).name}: trimmed {kern_raw.n - kern.n} leading/trailing delay kernels (workload work window only)')
            chip = nsm.get_chip_name(conn)
            sector_based = nsm.is_sector_based(conn)
        for k, v in s.items():
            if k not in series:
                series[k] = v
                metric_source[k] = Path(path).name
        pass_files.append(path)
        conn.close()
    if duty is None:
        out['warnings'] = warnings
        return out
    # On GB20B (DGX Spark GB10) there is no dram__ counter, so the DRAM rows
    # are the C2C link proxy. Everything downstream keeps calling it "DRAM",
    # so record it here and warn -- this is the one place that knows.
    dram_is_proxy = any(nsm.is_c2c_proxy(series[k].metric_name)
                        for k in ('dram_read_gbps', 'dram_write_gbps',
                                  'dram_read_pct', 'dram_write_pct')
                        if k in series)
    if dram_is_proxy:
        warnings.append(
            'DRAM bandwidth is the C2C PROXY: this chip exposes no dram__ '
            'counter, so the DRAM rows are ctc__{rx,tx}_bytes_data_user '
            '(chip-to-chip link traffic), not true LPDDR traffic. It counts '
            'only traffic crossing C2C, misses anything served from cache or '
            'by the CPU side, and resolves in 4 KB steps. Treat DRAM numbers '
            'as a lower bound on memory traffic and a C2C-link utilization '
            'figure, not a DRAM speed-of-light.')
    total_dram = nsm.combine_total_gbps(series, 'dram_read_gbps', 'dram_write_gbps')
    engines = {}
    def _add(key: str, ms, peak=None):
        e = _engine_from_series(ms, peak)
        if e is not None:
            engines[key] = e
    _add('sm_active', series.get('sm_active_pct'))
    _add('sm_issue', series.get('sm_issue_pct'))
    _add('tensor', series.get('tensor_pct'))
    _add('sm_sol', series.get('sm_sol_pct'))
    _add('l1tex', series.get('l1tex_pct'))
    _add('l2_agg', series.get('l2_agg_pct'))
    _add('mem_sol', series.get('mem_sol_pct'))
    _add('dram', total_dram, peak=cfg.peak_dram_bw_gbps)
    # Second, independent DRAM-traffic estimate from L2 lookup-miss sectors,
    # reported alongside 'dram' rather than instead of it: the two have
    # different blind spots (C2C misses CPU-side traffic and anything served
    # from L2; L2-miss misses nothing cache-resident but counts write-allocate
    # and atomic traffic that may not reach memory). Aggregate only -- no R/W
    # split exists on GB10. Also the only DRAM signal that survives when the
    # C2C rows are unavailable, which is why it is not gated on dram_is_proxy.
    _add('dram_l2miss', series.get('l2_miss_gbps'), peak=cfg.peak_dram_bw_gbps)
    if 'dram' not in engines:
        skipped = cfg.dram_c2c or {}
        if 'dram_l2miss' in engines and skipped:
            # The capture said why, so say it rather than listing suspects.
            warnings.append(
                'DRAM bandwidth comes only from L2 lookup-miss sectors '
                "(engines['dram_l2miss'], sectors x 32 B) in this capture. "
                'The C2C proxy rows '
                f"({', '.join(skipped.get('metrics') or ['ctc__*'])}) were "
                'NOT collected: this part has no dram__ counter, and the '
                f"capturing nsys was {skipped.get('nsys_version', 'unknown')}, "
                f"below the {skipped.get('nsys_required', '2026.7')} those "
                'counters need. They were dropped from the pass configs rather '
                'than requested and returned empty. Install nsys '
                f"{skipped.get('nsys_required', '2026.7')} or newer and "
                're-capture to get the direct read/write split.')
        elif 'dram_l2miss' in engines:
            warnings.append(
                'DRAM bandwidth has NO direct counter in this capture: the '
                'C2C proxy rows (ctc__{rx,tx}_bytes_data_user) resolved to '
                'nothing, so the only memory-traffic estimate is '
                "engines['dram_l2miss'] (L2 lookup-miss sectors x 32 B). "
                'Check that the capturing nsys actually supports ctc__ '
                'counters -- they collect silently-empty on older builds.')
        else:
            warnings.append(
                'DRAM bandwidth is entirely absent from this capture: neither '
                'the C2C proxy rows nor L2 lookup-miss sectors resolved. The '
                'memory axis is blind; anything said about memory rests '
                'only on L2/L1TEX throughput percentages.')
    er = _engine_from_series(series.get('l2_read_pct'), None)
    ew = _engine_from_series(series.get('l2_write_pct'), None)
    ref = er or ew
    if ref is not None:
        cand = [x for x in [er, ew] if x]
        engines['l2'] = EngineSOL('L2 (max R/W)', 'pct', mean_busy=max((x.mean_busy for x in cand)), p99_busy=max((x.p99_busy for x in cand)), cv_busy=ref.cv_busy, sol_p99_busy=max((x.sol_p99_busy for x in cand)), sol_mean_busy=max((x.sol_mean_busy for x in cand)), mean_overall=max((x.mean_overall for x in cand)), p99_overall=max((x.p99_overall for x in cand)), sol_p99_overall=max((x.sol_p99_overall for x in cand)), sol_mean_overall=max((x.sol_mean_overall for x in cand)))
    pipes = {}
    for mkey in _TS_PIPE_KEYS:
        e = _engine_from_series(series.get(mkey), None)
        if e is not None:
            pkey = mkey[:(-4)] if mkey.endswith('_pct') else mkey
            pipes[pkey] = e
    warp_slot = _engine_from_series(series.get('sm_warp_slot_pct'), None)
    comp_warps = _engine_from_series(series.get('compute_warps_pct'), None)
    if warp_slot is not None:
        out['live_occupancy'] = warp_slot.sol_mean_busy
        out['live_occupancy_p99'] = warp_slot.sol_p99_busy
        out['live_occupancy_source'] = warp_slot.name
    if comp_warps is not None:
        out['live_compute_warps'] = comp_warps.sol_mean_busy
    out['concurrent_stalls'] = _concurrent_stall_breakdown(series)
    out['provenance'] = _nsys_provenance(series, metric_source, engines, pass_files,
                                         len(lp.nsys_list()))
    out.update({'available': True, 'chip': chip, 'sector_based': sector_based, 'dram_is_c2c_proxy': dram_is_proxy, 'n_kernels': kern_n, 'n_kernels_raw': kern_n_raw, 'trim_to_work_window': bool(cfg.trim_to_work_window), 'work_window_ns': work_window_ns, 'n_delay_trimmed': max(0, kern_n_raw - kern_n), 'n_passes': len(pass_files), 'pass_files': pass_files, 'engines': {k: v.to_dict() for k, v in engines.items()}, 'duty': duty.to_dict(), 'metric_source': metric_source, 'pipes': {k: v.to_dict() for k, v in pipes.items()}})
    out['pass_stretch'] = _stretched_passes(lp_windows)
    if warnings:
        out['warnings'] = warnings
    return out
#: nsys metric series each engine is built from, so an engine that never
#: appeared can name the counter that was missing rather than just vanishing
#: from ``engines{}``.
_ENGINE_SERIES: Dict[str, Tuple[str, ...]] = {
    'sm_active': ('sm_active_pct',),
    'sm_issue': ('sm_issue_pct',),
    'tensor': ('tensor_pct',),
    'sm_sol': ('sm_sol_pct',),
    'l1tex': ('l1tex_pct',),
    'l2_agg': ('l2_agg_pct',),
    'mem_sol': ('mem_sol_pct',),
    'l2': ('l2_read_pct', 'l2_write_pct'),
    'dram': ('dram_read_gbps', 'dram_write_gbps'),
    'dram_l2miss': ('l2_miss_gbps',),
}


def _nsys_provenance(series: Dict[str, Any], metric_source: Dict[str, str],
                     engines: Dict[str, Any], pass_files: List[str],
                     n_passes_expected: int) -> Dict[str, Any]:
    """Per-engine collection status for the nsys side.

    ``metric_source`` already says which pass file each series came from, but
    absence was previously silent: an engine whose counter never arrived simply
    did not appear in ``engines{}``, and a reader could not tell that from a
    counter that arrived reading zero. This states it.

    Engine status is the weakest of its underlying series, so an engine built
    from a read and a write counter is only ``collected`` when both are.
    """
    per_engine: Dict[str, Any] = {}
    for eng, keys in _ENGINE_SERIES.items():
        entries = {}
        for k in keys:
            vals = series.get(k)
            if vals is None:
                entries[k] = {'status': cm.Status.ABSENT, 'pass': None}
                continue
            arr = np.asarray(getattr(vals, 'values', vals), dtype=float).ravel()
            arr = arr[np.isfinite(arr)]
            if arr.size == 0:
                st = cm.Status.NON_NUMERIC
            elif float(np.nanmax(np.abs(arr))) == 0.0:
                st = cm.Status.ZERO
            else:
                st = cm.Status.COLLECTED
            entries[k] = {'status': st, 'pass': metric_source.get(k)}
        order = (cm.Status.ABSENT, cm.Status.NON_NUMERIC, cm.Status.ZERO,
                 cm.Status.COLLECTED)
        worst = min((e['status'] for e in entries.values()),
                    key=lambda s: order.index(s) if s in order else 0)
        per_engine[eng] = {
            'status': worst,
            'in_report': eng in engines,
            'series': entries,
        }
    counts: Dict[str, int] = {}
    for e in per_engine.values():
        counts[e['status']] = counts.get(e['status'], 0) + 1
    missing_passes = max(0, int(n_passes_expected) - len(pass_files))
    return {
        'per_engine': per_engine,
        'counts': counts,
        'n_passes_expected': int(n_passes_expected),
        'n_passes_read': len(pass_files),
        'n_passes_missing': missing_passes,
        'degraded': bool(missing_passes) or bool(
            counts.get(cm.Status.ABSENT) or counts.get(cm.Status.NON_NUMERIC)),
    }


#: A pass whose work window is this much longer than the median pass of its
#: load point, and at least one slot longer, ran a different schedule: on
#: DGX Spark some captures run the uplink channels milliseconds late, one
#: after another, while the other passes of the same load point do not.
STRETCH_RATIO = 1.25
STRETCH_MIN_US = 500.0
def _stretched_passes(windows_ns: Mapping[str, Tuple[int, int]]) -> Dict[str, Any]:
    """``{'spans_us', 'median_us', 'stretched'}`` over one load point's
    passes (keyed by file name). Needs three passes for the median to say
    which ones are out of line; with fewer nothing is marked."""
    spans = {Path(k).stem: (w1 - w0) / 1000.0 for k, (w0, w1) in windows_ns.items()}
    if len(spans) < 3:
        return {'spans_us': spans, 'median_us': None, 'stretched': []}
    med = float(np.median(list(spans.values())))
    bad = sorted((n for n, v in spans.items()
                  if v > STRETCH_RATIO * med and v - med >= STRETCH_MIN_US),
                 key=lambda n: (len(n), n))
    return {'spans_us': spans, 'median_us': med, 'stretched': bad}
def _find_col(df, patterns: List[str]) -> Optional[str]:
    for pat in patterns:
        rx = re.compile(pat, re.IGNORECASE)
        for c in df.columns:
            if rx.search(str(c)):
                return c
    return None
def _ncu_skip(names: 'pd.Series', cfg: 'Config') -> 'pd.Series':
    """Which rows of an NCU kernel-name column are the workload's scaffolding."""
    rx = ik.compile_infra_rx(cfg.infra_kernel_patterns)
    return names.astype(str).apply(lambda s: ik.is_infra_kernel(s, rx))
_CHANNEL_KERNEL_PATTERNS: List[Tuple[str, str]] = [('PDSCH', 'pdsch'), ('PUSCH', 'pusch'), ('PDCCH', 'pdcch'), ('PUCCH', 'pucch'), ('PRACH', 'prach'), ('CSIRS', 'csi[\\s_]*rs|csirs'), ('SRS', '(?<![a-z])srs(?![a-z])'), ('SSB', '(?<![a-z])ssb(?![a-z])|pbch')]
_CHANNEL_KERNEL_RX: List[Tuple[str, 're.Pattern[str]']] = [(ch, re.compile(pat, re.IGNORECASE)) for ch, pat in _CHANNEL_KERNEL_PATTERNS]
def _classify_channel(name: str) -> Optional[str]:
    for ch, rx in _CHANNEL_KERNEL_RX:
        if rx.search(name):
            return ch
    return None
def _detect_context_col(df) -> Optional[str]:
    """NCU CUDA-context column. Each isolated MPS sub-context (one per workload
    channel / per-channel CUDA graph) is a distinct context, so this is the
    robust attribution key -- a channel's whole graph, including its unnamed
    FEC/UCI decoder kernels, shares one context."""
    for c in df.columns:
        if str(c).strip().lower() == 'context':
            return c
    return None
def _vote_context_channels(ctx_iter, name_iter, alloc_channels: Dict[str, float],
                           nvtx_iter=None) -> Dict[Any, str]:
    """Vote a single channel per CUDA context from the kernel-name fingerprints
    seen in that context, preferring a channel that owns an SM-allocation cap
    (so a shared ``PDCCH+CSIRS`` context resolves to PDCCH and its 8-SM cap).

    *nvtx_iter*, aligned with the kernels, is the channel the bench's NVTX
    range named at each kernel's launch (None outside any). A context with any
    such vote is decided by those votes alone: they say what the bench
    launched, where names only hint at it, and a context of unnamed kernels
    (ULPIA's offloaded PUSCH) has no name vote to give."""
    from collections import defaultdict, Counter
    from itertools import repeat
    votes = defaultdict(Counter)
    nvotes = defaultdict(Counter)
    for ctx, nm, nv in zip(ctx_iter, name_iter, nvtx_iter if nvtx_iter is not None else repeat(None)):
        if nv:
            nvotes[ctx][nv] += 1
        ch = _classify_channel(str(nm))
        if ch:
            votes[ctx][ch] += 1
    alloc_set = {str(k).upper() for k in alloc_channels or {}}

    def pick(cnt) -> str:
        return max(cnt.items(), key=lambda kv: (kv[0].upper() in alloc_set, kv[1]))[0]
    out = {ctx: pick(cnt) for ctx, cnt in votes.items()}
    out.update({ctx: pick(cnt) for ctx, cnt in nvotes.items()})
    return out
# The bench's per-channel NVTX ranges (cuphy_testWrkr.cpp, compiled in with
# USE_NVTX or USE_CUPHY_PHY_SCOPE). Instance digits fold into the channel;
# ranges that name no channel of ours (DLBFW, ULBFW) cast no vote.
_NVTX_CHANNEL_RX = re.compile(r'^(PDSCH|PDCCH|PUSCH|PUCCH|PRACH|SSB|SRS|CSI-?RS)[0-9]*$', re.IGNORECASE)
def _nvtx_channel_of(conn) -> Dict[int, str]:
    """``correlationId -> channel`` from the bench's per-channel NVTX ranges.

    A kernel's correlationId is that of the runtime (or driver) call that
    launched it, graph launches included; the call ran on one CPU thread, and
    the innermost channel range open on that thread at the call's start names
    the channel. Empty when the capture has no such ranges, so a build without
    them attributes exactly as before."""
    if not nsm._has_table(conn, 'NVTX_EVENTS'):
        return {}
    text_expr, join = 'n.text', ''
    if nsm._has_table(conn, 'StringIds'):
        text_expr, join = 'COALESCE(n.text, si.value)', 'LEFT JOIN StringIds si ON n.textId = si.id'
    try:
        rows = conn.execute(f'SELECT n.start, n.end, n.globalTid, {text_expr} FROM NVTX_EVENTS n {join} '
                            'WHERE n.start IS NOT NULL AND n.end IS NOT NULL AND n.globalTid IS NOT NULL').fetchall()
    except Exception:
        return {}
    ranges: Dict[int, List[Tuple[int, int, str]]] = {}
    for s, e, tid, txt in rows:
        m = _NVTX_CHANNEL_RX.match(str(txt or '').strip())
        if m:
            ch = m.group(1).upper().replace('-', '')
            ranges.setdefault(int(tid), []).append((int(s), int(e), ch))
    if not ranges:
        return {}
    import bisect
    starts, parent = {}, {}
    for tid, rs in ranges.items():
        rs.sort()
        starts[tid] = [r[0] for r in rs]
        # Push/pop ranges on one thread nest, so a range open at t that was
        # opened before the latest-opened one must enclose it: walking from
        # there to enclosing ranges finds the innermost open one.
        par, stack = [], []
        for i, (s, e, _c) in enumerate(rs):
            while stack and rs[stack[-1]][1] < s:
                stack.pop()
            par.append(stack[-1] if stack else -1)
            stack.append(i)
        parent[tid] = par
    out: Dict[int, str] = {}
    for table in ('CUPTI_ACTIVITY_KIND_RUNTIME', 'CUPTI_ACTIVITY_KIND_DRIVER'):
        if not nsm._has_table(conn, table):
            continue
        try:
            calls = conn.execute(f'SELECT correlationId, globalTid, start FROM {table}').fetchall()
        except Exception:
            continue
        for corr, tid, t in calls:
            rs = ranges.get(int(tid)) if tid is not None else None
            if not rs or corr is None:
                continue
            t, par = int(t), parent[int(tid)]
            i = bisect.bisect_right(starts[int(tid)], t) - 1
            while i >= 0 and rs[i][1] < t:
                i = par[i]
            if i >= 0:
                out.setdefault(int(corr), rs[i][2])
    return out
def _attribute_channels(df, kcol: str, alloc_channels: Dict[str, float]) -> Tuple[List[Optional[str]], str, Dict[Any, str]]:
    """Per-kernel channel attribution. Preferred: group by CUDA context and
    vote the channel from the kernel-name fingerprints in that context, then
    assign *every* kernel in the context (named or not) that channel -- this
    captures the shared FEC/UCI decoders that carry no channel token in their
    name. Falls back to per-kernel name tokens when the report has no context
    column. Returns ``(channels, method, context_map)``.
    """
    names = df[kcol].astype(str)
    n = len(df)
    base = [_classify_channel(names.iloc[i]) for i in range(n)]
    ctxcol = _detect_context_col(df)
    if ctxcol is None:
        return (base, 'name', {})
    ctx_label = _vote_context_channels((df[ctxcol].iloc[i] for i in range(n)), (names.iloc[i] for i in range(n)), alloc_channels)
    out = [ctx_label.get(df[ctxcol].iloc[i]) or base[i] for i in range(n)]
    return (out, 'context', ctx_label)
def _nsys_context_channel_map(passes: List[str], cfg: 'Config', alloc_channels: Dict[str, float]) -> Dict[Any, str]:
    # irreducible cflow, using cdg fallback
    """Authoritative context->channel map from the concurrent nsys trace
    (CUPTI kernel records carry ``contextId`` for every kernel in the real
    run). Used to cross-check the NCU-derived attribution. Returns {} if no
    nsys pass exposes the kernel table.

    Votes on ``demangledName``, not ``shortName``: for many workload kernels the
    channel token appears only in the namespace or parameter types that
    ``shortName`` strips (``genCsirsReMap(pdschCsirsPrepDescr *)`` reads as
    CSI-RS by short name but is a PDSCH kernel), and the PUSCH receiver
    kernels (``eqMmseCoefCompLowMimoKernel`` etc.) carry no channel token in
    their short name at all, which dropped the whole PUSCH context."""
    for path in passes or []:
        try:
            conn = nsm.open_db(path, nsys_bin=cfg.nsys_bin)
        except Exception:
            continue
        try:
            rows = [(r['ctx'], r['dnm'], r['corr']) for r in _kernel_channel_rows(conn)]
            nv = _nvtx_channel_of(conn)
        except Exception:
            rows, nv = None, {}
        try:
            conn.close()
        except Exception:
            pass
        if rows:
            m = _vote_context_channels((r[0] for r in rows), (r[1] for r in rows), alloc_channels,
                                       (nv.get(r[2]) for r in rows))
            if m:
                return m
    return {}
def _ncu_sm_allocation(df, kcol: Optional[str], sm, dur_w, cfg: Config) -> Optional[Dict[str, Any]]:
    """Allocation-aware compute (SM) speed-of-light from the per-kernel NCU
    ``sm__throughput`` percentages and the MPS/green-context SM caps.

    Each kernel is attributed to its channel (sub-context) by name; its
    device-wide SM SOL is rescaled to a fraction of that channel's ALLOCATED
    SMs (``min(100, sm_pct * total/alloc)``). A context capped at ``alloc <
    total`` therefore reads up to ``total/alloc`` higher than the GPU-wide
    metric, recovering the real "how full are this channel's SMs" signal.

    Returns a block with per-channel utilization + headroom and the binding
    (least-headroom) channel, plus the instantaneous (max-kernel) and
    time-averaged (duration-weighted) allocation-aware SM SOL fractions used
    to replace the device-wide SM term in resource / co-tenant headroom.
    Returns ``None`` when no allocation map / SM data / SM count is available.
    """
    alloc_cfg = cfg.sm_allocation or {}
    chan_caps = {str(k).upper(): float(v) for k, v in (alloc_cfg.get('channels') or {}).items() if v}
    total_sms = alloc_cfg.get('total_sms') or cfg.sm_count
    if not chan_caps or not total_sms or sm is None or (not kcol) or (kcol not in df.columns):
        return None
    total_sms = float(total_sms)
    channels, method, ctx_map = _attribute_channels(df, kcol, chan_caps)
    agg = {}
    n = len(df)
    for i in range(n):
        d = float(dur_w.iloc[i]) if i < len(dur_w) else 0.0
        if d <= 0:
            continue
        sv = float(sm.iloc[i]) if i < len(sm) and pd.notna(sm.iloc[i]) else 0.0
        ch = (channels[i] if i < len(channels) else None) or 'other'
        ch = ch.upper() if ch!= 'other' else ch
        alloc = chan_caps.get(ch, total_sms)
        factor = total_sms / alloc if alloc else 1.0
        resc = min(100.0, sv * factor)
        e = agg.setdefault(ch, {'alloc': alloc, 'dur': 0.0, 'wsum': 0.0, 'max': 0.0, 'devsum': 0.0})
        e['dur'] += d
        e['wsum'] += resc * d
        e['max'] = max(e['max'], resc)
        e['devsum'] += sv * d
    if not agg:
        return
    per_channel = {}
    for ch, e in agg.items():
        dur = e['dur'] or 1.0
        wmean = e['wsum'] / dur
        per_channel[ch] = {'alloc_sms': int(e['alloc']), 'cap_frac': e['alloc'] / total_sms, 'sm_sol_devicewide_wmean': e['devsum'] / dur, 'sm_sol_alloc_wmean': wmean, 'sm_sol_alloc_max': e['max']}
    # The channel that attained the most of its own allocation. The ranking
    # is measured; what the remainder is worth is not decided here. Clamped
    # at 100% so channels over SOL cannot reorder.
    binding = max(per_channel, key=lambda c: min(100.0, per_channel[c]['sm_sol_alloc_wmean']))
    inst = max((c['sm_sol_alloc_max'] for c in per_channel.values())) / 100.0
    wmean_max = max((c['sm_sol_alloc_wmean'] for c in per_channel.values())) / 100.0
    return {'available': True, 'total_sms': int(total_sms), 'attribution': method, 'ncu_context_map': {str(k): v for k, v in ctx_map.items()}, 'per_channel': per_channel, 'binding_channel': binding, 'sm_sol_alloc_max_frac': min(1.0, inst), 'sm_sol_alloc_wmean_frac': min(1.0, wmean_max)}
_NCU_STALL_REASONS: Tuple[str, ...] = ('long_scoreboard', 'short_scoreboard', 'mio_throttle', 'lg_throttle', 'tex_throttle', 'math_pipe_throttle', 'barrier', 'membar', 'drain', 'no_instruction', 'dispatch_stall', 'branch_resolving', 'sleeping', 'misc', 'wait', 'not_selected', 'selected')
_NCU_STALL_MEMORY: Tuple[str, ...] = ('long_scoreboard', 'mio_throttle', 'lg_throttle', 'tex_throttle')
# Within the memory-side stalls, long_scoreboard is the memory-LATENCY signal
# (waiting on an L1TEX/global load to return); mio/lg/tex throttle are the
# memory-BANDWIDTH/issue-contention signal (the LSU/TEX pipes are saturated).
_STALL_LATENCY: Tuple[str, ...] = ('long_scoreboard',)
_STALL_BANDWIDTH: Tuple[str, ...] = ('mio_throttle', 'lg_throttle', 'tex_throttle')
# selected/not_selected are scheduler issue-accounting, not stall reasons, so
# they are excluded from the normalisation base (mirrors analyze_pcsampling).
_STALL_NON_REASONS: Tuple[str, ...] = ('selected', 'not_selected')
# A normalised stall mix carries no reason-discrimination once its top share
# falls below this multiple of the flat-distribution share (100/n_reasons).
# The nsys wsr GPU-metric counters saturate: every nonzero sample reads full
# scale, so each reason's mean degrades to "how often was this counter
# non-idle" and all reasons normalise toward the flat share -- device-wide at
# 18 cells lg_throttle read equal to long_scoreboard while NCU measured them
# 0.04% vs 89%. Mixes under this ratio must not drive the latency-vs-bandwidth
# call; the caller falls back to the next evidence source.
_STALL_DEGENERATE_RATIO: float = 2.0
def _ncu_stall_col(reason: str) -> str:
    return f'smsp__average_warps_issue_stalled_{reason}_per_issue_active.ratio'
def _concurrent_stall_breakdown(series: Dict[str, Any]) -> Dict[str, Any]:
    """CONCURRENT warp-stall reason breakdown from the nsys wsr passes.

    ``series`` is the merged logical-name -> MetricSeries map from
    ``analyze_nsys`` (it carries the ``stall_<reason>`` series sampled live by
    the gb20x-wsr-*.config passes across the real, all-channels-concurrent
    run). For each reason we take the mean of its per-issue-active
    warps-stalled ratio over the busy (in-kernel) samples, then normalise
    across reasons to a % breakdown -- the LIVE, ground-truth counterpart to
    NCU's isolated-replay ``stall_breakdown``. ``long_scoreboard`` is the
    memory-LATENCY share; ``mio/lg/tex_throttle`` is the memory-BANDWIDTH
    share. Returns ``{'available': False}`` when no wsr passes were captured,
    so the feature is fully optional and never perturbs a 6-pass run.
    """
    vals: Dict[str, float] = {}
    for r in _NCU_STALL_REASONS:
        ms = series.get(f'stall_{r}')
        if ms is None or getattr(ms, 'values', None) is None or ms.values.size == 0:
            continue
        v = ms.values
        m = getattr(ms, 'busy_mask', None)
        busy = v[m] if m is not None and bool(m.any()) else v
        vals[r] = float(busy.mean()) if busy.size else 0.0
    if not vals:
        return {'available': False}
    base_keys = [r for r in vals if r not in _STALL_NON_REASONS]
    tot = sum(vals[r] for r in base_keys)
    if tot <= 0:
        return {'available': False, 'error': 'concurrent stall means all zero',
                'reasons_present': sorted(vals)}
    breakdown = {r: 100.0 * vals[r] / tot for r in base_keys}
    mem_pct = sum(breakdown.get(r, 0.0) for r in _NCU_STALL_MEMORY)
    lat_pct = sum(breakdown.get(r, 0.0) for r in _STALL_LATENCY)
    bw_pct = sum(breakdown.get(r, 0.0) for r in _STALL_BANDWIDTH)
    top = max(breakdown, key=breakdown.get)
    uniform_pct = 100.0 / len(breakdown) if breakdown else 0.0
    discrimination = (breakdown[top] / uniform_pct) if uniform_pct > 0 else 0.0
    return {'available': True, 'source': 'nsys_gpu_metrics_concurrent',
            'stall_breakdown': breakdown, 'stall_memory_pct': mem_pct,
            'stall_latency_pct': lat_pct, 'stall_bandwidth_pct': bw_pct,
            'top_reason': top, 'n_reasons': len(vals),
            'uniform_share_pct': uniform_pct, 'discrimination': discrimination,
            'degenerate': discrimination < _STALL_DEGENERATE_RATIO,
            'reasons_present': sorted(vals)}
def analyze_pcsampling(lp: 'LoadPoint') -> Dict[str, Any]:
    """Parse the optional LIVE CUPTI PC-sampling stall histogram.

    ``pc_sampling_pass.py`` writes ``pcsampling_stalls.csv`` (``reason,samples``)
    aggregated over the real concurrent run. We normalise it the same way as the
    NCU ``stall_breakdown`` (% of total samples) and sum the four memory-side
    reasons into ``live_stall_memory_pct`` -- the LIVE counterpart to the NCU
    (isolated) numbers, so the dashboard can show both. Excludes
    selected/not_selected from the normalisation base (they are issue accounting,
    not stalls), matching the NCU breakdown's intent.

    Returns ``{}`` when no CSV is attached or it is empty/unreadable, so the
    feature is fully optional and never perturbs existing reports.
    """
    path = getattr(lp, 'pcsampling_csv', None)
    if not path or not os.path.exists(path):
        return {}
    counts = {}
    try:
        import csv as _csv
        with open(path, newline='') as f:
            for row in _csv.DictReader(f):
                r = (row.get('reason') or '').strip()
                try:
                    n = float(row.get('samples') or 0)
                except (TypeError, ValueError):
                    n = 0.0
                if r:
                    counts[r] = counts.get(r, 0.0) + n
    except Exception as e:
        return {'available': False, 'error': str(e)}
    base = sum((v for k, v in counts.items() if k not in ['selected', 'not_selected']))
    if base <= 0:
        return {'available': False, 'error': 'no stall samples'}
    breakdown = {k: 100.0 * v / base for k, v in counts.items() if k not in ['selected', 'not_selected']}
    mem_pct = sum((breakdown.get(r, 0.0) for r in _NCU_STALL_MEMORY))
    return {'available': True, 'source': 'cupti_pc_sampling_live', 'csv': path, 'total_samples': int(sum(counts.values())), 'stall_breakdown': breakdown, 'stall_memory_pct': mem_pct}


#: Width, in percentage points of peak, of one peak-engine histogram bin. 60 --
#: the regime threshold this tool has always used -- has to stay on a bin edge,
#: or the histogram cannot reproduce the classification it replaces.
PEAK_ENGINE_BIN_PCT: float = 5.0


def _peak_engine_histogram(sm, dram, l2, dur_w) -> Dict[str, Any]:
    """Duration-weighted distribution of each kernel's peak engine utilization.

    The compute/memory/latency split is a *judgement* -- it asks whether a
    kernel's busiest engine cleared some percentage of peak, and the answer
    moves with the threshold. The aggregate weighted means cannot re-derive it,
    because they have already averaged away the per-kernel spread, so publishing
    only ``bottleneck_breakdown`` forces the threshold into the measurement.

    This is the measurement that underlies it: how much GPU time was spent at
    each level of peak-engine utilization, split by whether SM or memory was the
    busier engine. Any threshold on a bin edge reconstructs the classification
    exactly -- latency is the time below it, and the time above it splits
    into compute and memory by which side it fell on -- so a consumer can
    apply its own threshold and the measurement carries no policy.

    Bins are ``[edge, edge + PEAK_ENGINE_BIN_PCT)`` on 0..100, with the busier
    engine decided exactly as the classifier decides it: ``max(dram, l2)``
    versus SM, missing counters read as zero.
    """
    import numpy as _np
    n = len(dur_w)
    if not n:
        return {'available': False, 'reason': 'no kernels'}
    z = pd.Series(0.0, index=dur_w.index)
    s_v = (sm if sm is not None else z).fillna(0.0)
    m_v = pd.concat([(dram if dram is not None else z).fillna(0.0),
                     (l2 if l2 is not None else z).fillna(0.0)], axis=1).max(axis=1)
    peak = pd.concat([s_v, m_v], axis=1).max(axis=1)
    edges = _np.arange(0.0, 100.0 + PEAK_ENGINE_BIN_PCT, PEAK_ENGINE_BIN_PCT)
    # Everything at or above the last edge belongs to the final bin; clip rather
    # than drop, so the durations still sum to the total.
    idx = _np.clip((peak.to_numpy() / PEAK_ENGINE_BIN_PCT).astype(int), 0, len(edges) - 2)
    sm_side = (s_v.to_numpy() >= m_v.to_numpy())
    w = dur_w.to_numpy(dtype=float)
    sm_ns = _np.zeros(len(edges) - 1)
    mem_ns = _np.zeros(len(edges) - 1)
    _np.add.at(sm_ns, idx[sm_side], w[sm_side])
    _np.add.at(mem_ns, idx[~sm_side], w[~sm_side])
    return {
        'available': True,
        'bin_width_pct': PEAK_ENGINE_BIN_PCT,
        'bin_edges_pct': [float(e) for e in edges[:-1]],
        'sm_dominant_ns': [float(x) for x in sm_ns],
        'mem_dominant_ns': [float(x) for x in mem_ns],
        'total_ns': float(w.sum()),
        'n_kernels': int(n),
    }


def analyze_ncu(lp: LoadPoint, cfg: Config,
                ) -> Dict[str, Any]:
    out = {'available': False}
    if not lp.ncu:
        return out
    if not _HAVE_NCU:
        out['error'] = 'pandas/ncu_parser unavailable'
        return out
    frames = []
    for p in lp.ncu:
        df, reason = ncu._load_report(Path(p), cfg.ncu_bin)
        if df is None or df.empty:
            continue
        df = ncu._pivot_ncu_long_to_wide(df)
        df = ncu._normalize_ncu_df(df)
        frames.append(df)
    if not frames:
        out['error'] = 'no usable ncu reports'
        return out
    df = pd.concat(frames, ignore_index=True, sort=False)
    kcol = ncu._detect_kernel_col(df)
    n_delay_skipped = 0
    if kcol and kcol in df.columns:
            skip = _ncu_skip(df[kcol], cfg)
            n_delay_skipped = int(skip.sum())
            if n_delay_skipped and (~skip).any():
                    df = df[~skip].reset_index(drop=True)
    out['n_delay_skipped'] = n_delay_skipped
    col_map = ncu._resolve_metric_columns(df)
    dur = ncu._get_duration_ns(df, col_map)
    if dur is None:
        out['error'] = 'no duration column'
        return out
    def _num(col):
        if col and col in df.columns:
            return pd.to_numeric(df[col], errors='coerce')
        return None
    sm = _num(col_map.get('sm_throughput_pct'))
    dram = _num(col_map.get('dram_throughput_pct'))
    l2 = _num(col_map.get('l2_throughput_pct'))
    waves_col = _find_col(df, ['waves\\s*per\\s*sm', 'launch__waves_per_mult'])
    occ_col = _find_col(df, ['achieved occupancy', 'sm__warps_active.*pct_of_peak'])
    waves = _num(waves_col)
    occ = _num(occ_col)
    dur_w = dur.fillna(0)
    tot_dur = float(dur_w.sum()) or 1.0
    def _wmean(s):
        if s is None:
            return
        s = s.fillna(0)
        return float((s * dur_w).sum() / tot_dur)
    sm_m = _wmean(sm)
    dram_m = _wmean(dram)
    l2_m = _wmean(l2)
    mem_m = max([x for x in [dram_m, l2_m] if x is not None], default=None)
    classes = {'compute': 0.0, 'memory': 0.0, 'latency': 0.0}
    n = len(df)
    for i in range(n):
        d = float(dur_w.iloc[i]) if i < len(dur_w) else 0.0
        s_v = float(sm.iloc[i]) if sm is not None and i < len(sm) and pd.notna(sm.iloc[i]) else 0.0
        dr = float(dram.iloc[i]) if dram is not None and i < len(dram) and pd.notna(dram.iloc[i]) else 0.0
        l2v = float(l2.iloc[i]) if l2 is not None and i < len(l2) and pd.notna(l2.iloc[i]) else 0.0
        m_v = max(dr, l2v)
        peak_eng = max(s_v, m_v)
        if peak_eng < 60.0:
            classes['latency'] += d
        else:
            if s_v >= m_v:
                classes['compute'] += d
            else:
                classes['memory'] += d
    dom = max(classes, key=classes.get) if any(classes.values()) else None
    peak_hist = _peak_engine_histogram(sm, dram, l2, dur_w)
    stall_series = {r: _num(_ncu_stall_col(r)) for r in _NCU_STALL_REASONS}
    stall_wmean = {r: _wmean(s) for r, s in stall_series.items() if s is not None}
    stall_breakdown = {}
    stall_memory_pct = None
    stall_worst = []
    tot_stall = sum((v for v in stall_wmean.values() if v)) or 0.0
    if tot_stall > 0:
        stall_breakdown = {r: 100.0 * v / tot_stall for r, v in stall_wmean.items()}
        stall_memory_pct = sum((stall_breakdown.get(r, 0.0) for r in _NCU_STALL_MEMORY))
        mem_cols = [_ncu_stall_col(r) for r in _NCU_STALL_MEMORY if _ncu_stall_col(r) in df.columns]
        all_cols = [_ncu_stall_col(r) for r in _NCU_STALL_REASONS if _ncu_stall_col(r) in df.columns]
        if mem_cols and all_cols and kcol and (kcol in df.columns):
                        mem_sum = sum((pd.to_numeric(df[c], errors='coerce').fillna(0.0) for c in mem_cols))
                        all_sum = sum((pd.to_numeric(df[c], errors='coerce').fillna(0.0) for c in all_cols))
                        mem_ratio = (mem_sum / all_sum.where(all_sum > 0)).fillna(0.0)
                        score = mem_ratio * dur_w
                        names = df[kcol].astype(str)
                        order = score.sort_values(ascending=False).index[:5]
                        for i in order:
                            if float(score.loc[i]) <= 0:
                                break
                            rvals = {r: float(pd.to_numeric(df[_ncu_stall_col(r)], errors='coerce').fillna(0.0).loc[i]) for r in _NCU_STALL_REASONS if _ncu_stall_col(r) in df.columns and r not in _STALL_NON_REASONS}
                            top_reason = max(rvals, key=rvals.get) if rvals else None
                            stall_worst.append({'kernel': names.loc[i][:60], 'dur_us': float(dur_w.loc[i]) / 1000.0, 'memory_stall_pct': float(mem_ratio.loc[i]) * 100.0, 'top_reason': top_reason})
    waves_mean = _wmean(waves)
    occ_mean = _wmean(occ)
    # Waves per SM is not occupancy -- a one-wave launch of expensive CTAs can
    # sit at 20% occupancy -- so without the achieved-occupancy counter the
    # fraction is unknown rather than read off the wave count.
    occ_frac = occ_mean / 100.0 if occ_mean is not None else None
    _mvals, _mpresent = _ncu_metric_totals(df, dur_w, tot_dur)
    out.update({'available': True, 'n_kernels': int(n), 'sm_pct_wmean': sm_m, 'dram_pct_wmean': dram_m, 'l2_pct_wmean': l2_m, 'mem_pct_wmean': mem_m, 'waves_per_sm_wmean': waves_mean, 'achieved_occupancy_wmean': occ_mean, 'occupancy_fraction': occ_frac, 'peak_engine_histogram': peak_hist, 'stall_breakdown': stall_breakdown, 'stall_memory_pct': stall_memory_pct, 'stall_worst_kernels': stall_worst, 'sol_tree': cm.sol_rollup(_mvals), 'flops': cm.flop_rates(_mvals, duration_ns=float(dur_w.sum()) or None), 'provenance': cm.provenance(_mvals, cm.REQUIRED_METRICS, present_names=_mpresent)})
    out['cache_control'] = cfg.ncu_cache_control
    if kcol and (kcol in df.columns):
        chan_stalls = _ncu_channel_stalls_from_df(df, kcol, dur_w, cfg)
        if chan_stalls:
            out['channel_stall_breakdowns'] = chan_stalls
    sm_alloc = _ncu_sm_allocation(df, kcol, sm, dur_w, cfg)
    if sm_alloc is not None:
        out['sm_allocation'] = sm_alloc
    return out
def _ncu_metric_totals(df, dur_w, tot_dur: float) -> Tuple[Dict[str, float], List[str]]:
    """Aggregate the SOL/FLOP metrics across kernels, each by its right mode.

    Counters (``.sum``) are summed: total operations over the profiled kernels.
    Percentages (``pct_of_peak_*``) are duration-weighted means, matching how
    every other percentage in this module is rolled up -- a 2 us kernel at 90%
    must not outweigh a 200 us kernel at 40%.

    Returns the values keyed by bare metric name, plus the names that were
    actually found, so provenance can tell absent from unparseable.
    """
    wanted = list(cm.COLLECT_METRICS)
    # Every denominator variant a report might carry is collected here; the
    # preference between them is applied once, by sol_rollup, when it resolves
    # the tree. Collecting only the first match would let column order decide.
    for _label, patterns in cm.SOL_LEAVES.values():
        wanted.extend(patterns)
    for spec in cm.SOL_TREE.values():
        wanted.extend(spec['metric'])
    values: Dict[str, float] = {}
    present: List[str] = []
    for want in wanted:
        is_rx = want.startswith('^')
        # A report column is the metric name, optionally with a ' [unit]' tail.
        pattern = want if is_rx else re.escape(want) + r'(?:\s*\[.*\])?$'
        col = _find_col(df, [pattern])
        if not col:
            continue
        name = str(col).split(' [')[0].strip()
        present.append(name)
        s = pd.to_numeric(df[col], errors='coerce')
        if s.isna().all():
            continue
        if name.endswith('.sum') and 'pct_of_peak' not in name:
            values[name] = float(s.fillna(0).sum())
        else:
            values[name] = float((s.fillna(0) * dur_w).sum() / tot_dur)
    return (values, present)


def _ncu_stall_breakdown(df, dur_w, mask=None, exclude_non_reasons: bool=True) -> Dict[str, Any]:
    """Duration-weighted warp-stall reason % breakdown over a (subset of) NCU
    kernel rows -- the reusable per-subset core of analyze_ncu's stall math.

    ``mask`` (a boolean Series aligned with ``df``) selects the rows; the
    selected/not_selected scheduler accounting is excluded from the
    normalisation base by default so the result is directly comparable with the
    nsys side (_concurrent_stall_breakdown) for parity. Returns {} when there is
    no usable stall data.
    """
    if mask is not None:
        sub = df[mask]
        dw = dur_w[mask]
    else:
        sub = df
        dw = dur_w
    tot_dur = float(dw.sum()) or 1.0
    wmean: Dict[str, float] = {}
    for r in _NCU_STALL_REASONS:
        col = _ncu_stall_col(r)
        if col in sub.columns:
            s = pd.to_numeric(sub[col], errors='coerce').fillna(0.0)
            wmean[r] = float((s * dw).sum() / tot_dur)
    base_keys = [r for r in wmean if not (exclude_non_reasons and r in _STALL_NON_REASONS)]
    tot = sum((wmean[r] for r in base_keys))
    if tot <= 0:
        return {}
    breakdown = {r: 100.0 * wmean[r] / tot for r in base_keys}
    mem = sum((breakdown.get(r, 0.0) for r in _NCU_STALL_MEMORY))
    lat = sum((breakdown.get(r, 0.0) for r in _STALL_LATENCY))
    bw = sum((breakdown.get(r, 0.0) for r in _STALL_BANDWIDTH))
    top = max(breakdown, key=breakdown.get)
    return {'available': True, 'source': 'ncu_isolated_per_kernel', 'stall_breakdown': breakdown, 'stall_memory_pct': mem, 'stall_latency_pct': lat, 'stall_bandwidth_pct': bw, 'top_reason': top, 'n_kernels': int(len(sub))}
def _metric_sample_period_ns(conn) -> Optional[float]:
    """Sampling period of the nsys GPU-metric sampler, in ns.

    One metricId's row spacing: the sampler emits every metric on a common
    fixed period, so the lowest id is representative. None when the table is
    absent or too short to measure."""
    try:
        if not nsm._has_table(conn, 'GPU_METRICS'):
            return None
        row = conn.execute('SELECT COUNT(*), MIN(timestamp), MAX(timestamp) FROM GPU_METRICS '
                           'WHERE metricId = (SELECT MIN(metricId) FROM GPU_METRICS)').fetchone()
    except Exception:
        return None
    if not row or not row[0] or row[0] < 2 or row[1] is None or row[2] is None:
        return None
    span = float(row[2]) - float(row[1])
    # N samples span N-1 intervals.
    return span / float(row[0] - 1) if span > 0 else None
def _parity_resolution(kern, merged, channel: Optional[str],
                       period_ns: Optional[float]) -> Dict[str, float]:
    """How much of one isolated wsr capture is actually *channel*'s own work.

    The standalone parity runs still load and convert their test vectors and
    still pace themselves with delay kernels, so the channel under test can own
    a tiny slice of the window that _concurrent_stall_breakdown averages over --
    and the nsys GPU-metric sampler runs on a fixed device-wide period, so a
    slice that small may not even be sampled. Attribution is by kernel name,
    the same basis _ncu_channel_stall_breakdowns uses on the NCU side, so the
    two are comparable -- which is why *kern* must carry demangled names.
    These are counts only; deciding when a share is too small to trust is
    not done here (methodology sec 3.4).
    """
    out: Dict[str, float] = {}
    busy_ns = float(sum(int(b) - int(a) for a, b in merged)) if merged is not None else 0.0
    if busy_ns > 0:
        out['window_busy_ns'] = busy_ns
    if not channel or not kern.names or len(kern.names) != kern.n:
        return out
    chu = channel.upper()
    chan_ns = 0.0
    launches = 0
    for nm, s, e in zip(kern.names, kern.starts, kern.ends):
        if _classify_channel(str(nm or '')) == chu:
            chan_ns += float(int(e) - int(s))
            launches += 1
    out['channel_kernel_ns'] = chan_ns
    out['n_channel_launches'] = float(launches)
    if launches:
        out['channel_kernel_mean_ns'] = chan_ns / launches
    if busy_ns > 0:
        out['channel_time_frac'] = chan_ns / busy_ns
    if period_ns and period_ns > 0:
        out['metric_sample_period_ns'] = period_ns
    return out
def _nsys_stall_breakdown_from_passes(passes: List[str], cfg: 'Config',
                                      channel: Optional[str] = None) -> Dict[str, Any]:
    """Single-channel nsys warp-stall breakdown from a set of isolated wsr
    captures (one channel's standalone run). Mirrors analyze_nsys' series build
    but only collects the ``stall_<reason>`` series that
    _concurrent_stall_breakdown consumes. Also totals how much of the sampled
    window was the channel's own work, so a real disagreement between the
    two sides can be told from an unresolvable one."""
    series: Dict[str, Any] = {}
    res_tot: Dict[str, float] = {}
    periods: List[float] = []
    for path in passes or []:
        if not path or not os.path.exists(path):
            continue
        try:
            conn = nsm.open_db(path, nsys_bin=cfg.nsys_bin)
        except Exception:
            continue
        try:
            kern_raw = nsm.get_kernel_intervals(conn, with_names=True)
            window = nsm.work_window(kern_raw, _delay_rx(cfg)) if cfg.trim_to_work_window else None
            kern = nsm.clip_kernels(kern_raw, window)
            merged = nsm.merge_intervals(kern.starts, kern.ends)
            w0, w1 = window if window else (None, None)
            s = nsm.get_metric_series(conn, merged_intervals=merged, start_ns=w0, end_ns=w1)
            for k, v in s.items():
                if str(k).startswith('stall_') and k not in series:
                    series[k] = v
            period = _metric_sample_period_ns(conn)
            if period:
                periods.append(period)
            # Re-read with demangled names: the window and the delay-kernel
            # trim above need shortName, channel attribution needs the long one.
            kern_ch = nsm.clip_kernels(
                nsm.get_kernel_intervals(conn, with_names=True, demangled=True), window)
            for k, v in _parity_resolution(kern_ch, merged, channel, period).items():
                if k in ('window_busy_ns', 'channel_kernel_ns', 'n_channel_launches'):
                    res_tot[k] = res_tot.get(k, 0.0) + v
        except Exception:
            pass
        finally:
            try:
                conn.close()
            except Exception:
                pass
    out = _concurrent_stall_breakdown(series)
    if res_tot:
        # Summed over the passes: every pass replays the same workload, so the
        # ratio is what matters and the totals make it robust to a short one.
        res = dict(res_tot)
        if res_tot.get('window_busy_ns'):
            res['channel_time_frac'] = (res_tot.get('channel_kernel_ns', 0.0)
                                        / res_tot['window_busy_ns'])
        if res_tot.get('n_channel_launches'):
            res['channel_kernel_mean_ns'] = (res_tot.get('channel_kernel_ns', 0.0)
                                             / res_tot['n_channel_launches'])
        n_passes = float(len(periods) or len([p for p in (passes or []) if p]))
        res['n_passes'] = n_passes
        if periods:
            period = sorted(periods)[len(periods) // 2]
            res['metric_sample_period_ns'] = period
            # Each reason is collected in exactly one pass, so the samples
            # backing any single reason are one pass' worth -- not the sum.
            if n_passes and period > 0:
                res['est_samples_per_reason'] = (res_tot.get('channel_kernel_ns', 0.0)
                                                 / n_passes) / period
        out['resolution'] = res
    return out
def _stall_parity_metrics(nsys_bd: Dict[str, Any], ncu_bd: Dict[str, Any]) -> Dict[str, Any]:
    """Compare two reason->% breakdowns: cosine similarity, L1 distance (in
    percentage points), top-reason agreement, and the memory latency/bandwidth
    share deltas. ``pass`` is cosine >= 0.9 AND top-reason match."""
    a = (nsys_bd or {}).get('stall_breakdown') or {}
    b = (ncu_bd or {}).get('stall_breakdown') or {}
    if not a or not b:
        return {}
    keys = sorted(set(a) | set(b))
    va = [float(a.get(k, 0.0)) for k in keys]
    vb = [float(b.get(k, 0.0)) for k in keys]
    dot = sum((x * y for x, y in zip(va, vb)))
    na = math.sqrt(sum((x * x for x in va)))
    nb = math.sqrt(sum((y * y for y in vb)))
    cosine = dot / (na * nb) if na > 0 and nb > 0 else None
    l1 = sum((abs(x - y) for x, y in zip(va, vb)))
    top_match = nsys_bd.get('top_reason') == ncu_bd.get('top_reason')
    def _delta(x, y):
        return x - y if x is not None and y is not None else None
    mlat_n, mlat_c = (nsys_bd.get('stall_latency_pct'), ncu_bd.get('stall_latency_pct'))
    mbw_n, mbw_c = (nsys_bd.get('stall_bandwidth_pct'), ncu_bd.get('stall_bandwidth_pct'))
    return {'cosine': cosine, 'l1_distance_pct': l1, 'top_reason_match': bool(top_match), 'nsys_top_reason': nsys_bd.get('top_reason'), 'ncu_top_reason': ncu_bd.get('top_reason'), 'mem_latency_pct': {'nsys': mlat_n, 'ncu': mlat_c, 'delta': _delta(mlat_n, mlat_c)}, 'mem_bandwidth_pct': {'nsys': mbw_n, 'ncu': mbw_c, 'delta': _delta(mbw_n, mbw_c)}}
def _ncu_channel_stall_breakdowns(lp: 'LoadPoint', cfg: 'Config') -> Dict[str, Any]:
    """NCU per-kernel warp-stall breakdown grouped per channel (the isolated
    NCU side of the parity check). Reuses the kernel->channel attribution and
    the per-subset stall helper. Returns {channel: breakdown} (best-effort)."""
    out: Dict[str, Any] = {}
    if not lp.ncu or not _HAVE_NCU:
        return out
    frames = []
    for p in lp.ncu:
        try:
            df0, _reason = ncu._load_report(Path(p), cfg.ncu_bin)
        except Exception:
            continue
        if df0 is None or df0.empty:
            continue
        df0 = ncu._pivot_ncu_long_to_wide(df0)
        df0 = ncu._normalize_ncu_df(df0)
        frames.append(df0)
    if not frames:
        return out
    df = pd.concat(frames, ignore_index=True, sort=False)
    kcol = ncu._detect_kernel_col(df)
    if not kcol or kcol not in df.columns:
        return out
    skip = _ncu_skip(df[kcol], cfg)
    if skip.any() and (~skip).any():
        df = df[~skip].reset_index(drop=True)
    col_map = ncu._resolve_metric_columns(df)
    dur = ncu._get_duration_ns(df, col_map)
    if dur is None:
        return out
    dur_w = dur.fillna(0)
    return _ncu_channel_stalls_from_df(df, kcol, dur_w, cfg)


def _ncu_channel_stalls_from_df(df, kcol: str, dur_w, cfg: 'Config') -> Dict[str, Any]:
    """Per-channel NCU warp-stall breakdown, keyed by every channel in the report.

    Split out of ``_ncu_channel_stall_breakdowns`` so ``analyze_ncu`` can publish
    this from the frame it already holds instead of re-reading the ncu report.

    Note what this is NOT keyed on: the parity channel list. NCU attributes per
    kernel, so it needs no channel isolation, which is why it can describe PDCCH
    and PUCCH -- channels the workload refuses to run standalone and which therefore have
    no nsys capture at all. Keying this off ``parity_passes`` (as the parity path
    does, correctly, since it needs both sides) silently discarded them.
    """
    out: Dict[str, Any] = {}
    chan_caps = {str(k).upper(): float(v) for k, v in ((cfg.sm_allocation or {}).get('channels') or {}).items() if v}
    channels, _method, _ctx = _attribute_channels(df, kcol, chan_caps)
    # Only str labels are sortable channel keys: a truthy non-str (e.g. NaN, which
    # survives a plain truthiness filter) reaching sorted() aborts the whole
    # analysis with "'<' not supported between instances of 'float' and 'str'".
    chan_series = pd.Series([c.upper() if isinstance(c, str) and c else None for c in channels],
                            index=df.index, dtype=object)
    for ch in sorted({c for c in chan_series if isinstance(c, str) and c}):
        bd = _ncu_stall_breakdown(df, dur_w, mask=chan_series == ch)
        if bd:
            out[ch] = bd
    return out
#: What a reader should do when the parity comparison could not be made, and
#: what is genuinely missing. Per-channel attribution itself is NOT missing --
#: ncu.channel_stall_breakdowns covers every channel, including the ones with no
#: nsys capture. What parity was for is corroborating that under live
#: concurrency, and nothing in this pipeline can do that. See docs/methodology_measurement.md
#: sec 3.4.
PARITY_REMEDY: str = (
    'per-channel warp-stall attribution is available from '
    'ncu.channel_stall_breakdowns, which covers every channel because NCU groups '
    'by kernel and needs no isolation. What remains unmeasured is the same '
    'attribution under live concurrency: NCU serializes kernels to profile them, '
    'and nsys GPU metrics are device-wide at a 5 us floor, so neither can do it. '
    'CUPTI PC sampling is the only instrument that could, and it collects zero '
    'samples on this workload (methodology sec 3.2)')


def _parity_coverage(cfg: 'Config', channels_out: Dict[str, Any]) -> Dict[str, Any]:
    """What the parity check was asked for, and what it could actually do.

    Three ways a requested channel ends up absent from the comparison, and
    they mean different things: never captured because the driver will not
    run it alone,
    captured but with only one side available, and captured on both sides. Only
    the last is a comparison. Recording the first is the point -- those channels
    leave no trace anywhere else in the report, so their absence from the chart
    is indistinguishable from agreement.
    """
    cov: Dict[str, Any] = {}
    src = cfg.stall_parity_coverage or {}
    requested = [str(c).upper() for c in (src.get('requested_channels') or [])]
    skipped = [str(c).upper() for c in (src.get('skipped_channels') or [])]
    if requested:
        cov['requested_channels'] = requested
    if skipped:
        cov['not_captured_channels'] = skipped
        if src.get('skip_reason'):
            cov['not_captured_reason'] = src['skip_reason']
    one_sided = sorted(ch for ch, e in channels_out.items() if not (e or {}).get('metrics'))
    if one_sided:
        cov['one_sided_channels'] = one_sided
    cov['compared_channels'] = sorted(ch for ch, e in channels_out.items()
                                      if (e or {}).get('metrics'))
    if cov.get('not_captured_channels') or cov.get('one_sided_channels'):
        cov['remedy'] = PARITY_REMEDY
    return cov


def analyze_stall_parity(lp: 'LoadPoint', cfg: 'Config') -> Dict[str, Any]:
    """Per-channel NSYS<->NCU warp-stall parity for one load point.

    For each channel with standalone (isolated) nsys wsr captures
    (``lp.parity_passes``), compute that channel's single-channel nsys stall
    breakdown and compare it against NCU's per-kernel breakdown grouped to that
    channel -- an apples-to-apples validation (both isolated) underwriting the
    device-wide CONCURRENT nsys numbers. Returns {} when no parity captures are
    attached, so existing reports are unaffected (see docs/methodology_measurement.md sec 3.4).
    """
    if not getattr(lp, 'parity_passes', None):
        return {}
    ncu_by_channel = _ncu_channel_stall_breakdowns(lp, cfg)
    channels_out: Dict[str, Any] = {}
    for ch, passes in lp.parity_passes.items():
        chu = ch.upper()
        nsys_bd = _nsys_stall_breakdown_from_passes(passes, cfg, channel=chu)
        ncu_bd = ncu_by_channel.get(chu)
        entry = {'channel': chu, 'nsys': nsys_bd if nsys_bd.get('available') else {'available': False, 'error': nsys_bd.get('error'), 'resolution': nsys_bd.get('resolution')}, 'ncu': ncu_bd or {'available': False}}
        if nsys_bd.get('available') and ncu_bd:
            entry['metrics'] = _stall_parity_metrics(nsys_bd, ncu_bd)
        channels_out[chu] = entry
    if not channels_out:
        return {}
    metric_entries = [c['metrics'] for c in channels_out.values() if c.get('metrics')]
    out = {'available': True, 'cells': lp.cells, 'channels': channels_out, 'n_channels_compared': len(metric_entries)}
    cov = _parity_coverage(cfg, channels_out)
    if cov:
        out['coverage'] = cov
    return out
_CHANNEL_TO_CONSTRAINT: Dict[str, str] = {'PDSCH': 'PDSCH', 'PDCCH': 'PDCCH+CSI-RS', 'CSI-RS': 'PDCCH+CSI-RS', 'CSIRS': 'PDCCH+CSI-RS', 'SSB': 'SSB', 'PUSCH': 'PUSCH1', 'PUSCH1': 'PUSCH1', 'PUSCH2': 'PUSCH2', 'PUCCH': 'PUCCH1', 'PUCCH1': 'PUCCH1', 'PUCCH2': 'PUCCH2', 'PRACH': 'PRACH', 'SRS': 'SRS'}
_NON_CHANNEL_KEYS = {'memoryUseMB', 'Mode', 'Structure', 'ontimePercent'}
def load_sweep_json(path: str) -> Dict[str, Any]:
    with open(path) as f:
        return json.load(f)
def _cell_payload(raw: Dict[str, Any], cells: int,
                  pattern: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """The sweep entry for one load point, by pattern first and cells second.

    A sweep of a multi-pattern run is keyed by pattern, because the cell count
    does not identify a point there -- an RU sweep holds one cell at every
    point, so a cells-only lookup hands every pattern the first one's
    latencies. The cell-count form is still read, and is the only form a
    single-pattern sweep has ever been written in.
    """
    keys = []
    if pattern not in (None, ''):
        keys.append(re.compile(f'^{re.escape(L.pattern_slug(pattern))}\\+\\d+$'))
    keys.append(re.compile(f'^0*{cells}\\+\\d+$'))
    for rx in keys:
        for key, payload in raw.items():
            if rx.match(key) and isinstance(payload, dict):
                return payload
    return None
def latency_for(raw: Dict[str, Any], cells: int, channel: Optional[str],
                frac: float, pattern: Optional[str] = None) -> Dict[str, Any]:
    """Return {pq_us, deadline_us, n, channel} for the given cells/channel.

    If *channel* is None, uses the worst (max Pq) channel in the payload as the
    integrated slot latency proxy.
    """
    out = {'pq_us': None, 'deadline_us': None, 'n': 0, 'channel': channel}
    payload = _cell_payload(raw, cells, pattern)
    if payload is None:
        return out
    constraints = raw.get('constraints', {}) or {}
    def _pq(vals):
        return pct_of(vals, frac)
    if channel:
        vals = payload.get(channel)
        # An exact key miss falls back to a prefix match, so "PUSCH" finds
        # "PUSCH1" in a payload that numbers its channels.
        if not isinstance(vals, list):
            for k, v in payload.items():
                if k in _NON_CHANNEL_KEYS or not isinstance(v, list):
                    continue
                if k.upper().startswith(channel.upper()):
                    vals = v
                    channel = k
                    break
        if isinstance(vals, list) and vals:
            out['pq_us'] = _pq(vals)
            out['n'] = len(vals)
            out['channel'] = channel
        ckey = (_CHANNEL_TO_CONSTRAINT.get((channel or '').upper())
                or _CHANNEL_TO_CONSTRAINT.get(channel or ''))
        if ckey and ckey in constraints:
            try:
                out['deadline_us'] = float(constraints[ckey])
            except (TypeError, ValueError):
                # No deadline for this channel; the caller reports headroom
                # against the resource ceiling alone.
                pass
        return out
    best = None
    for k, v in payload.items():
        if k in _NON_CHANNEL_KEYS or not isinstance(v, list) or (not v):
            continue
        pq = _pq(v)
        if pq is None:
            continue
        ckey = _CHANNEL_TO_CONSTRAINT.get(k.upper()) or _CHANNEL_TO_CONSTRAINT.get(k)
        dl = float(constraints[ckey]) if ckey and ckey in constraints and _is_num(constraints[ckey]) else None
        if dl:
            sort_key = (0, (dl - pq) / dl)
        else:
            sort_key = (1, -pq)
        if best is None or sort_key < best[0]:
            best = (sort_key, pq, k, dl)
    if best is not None:
        out['pq_us'] = best[1]
        out['channel'] = best[2]
        out['deadline_us'] = best[3]
    out['ontime_percent'] = payload.get('ontimePercent')
    return out
def per_channel_latency_tails(raw: Dict[str, Any], cells: int, frac: float,
                              pattern: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """Every channel's latency tail + deadline at the given cell count.

    Unlike ``latency_for`` (which returns only the binding/worst channel), this
    returns one entry per channel present in the sweep payload -- the view a QoS
    sweep needs, because re-prioritising one channel trades its tail against the
    others'. Keyed by the sweep's channel name -> ``{pq_us, deadline_us,
    headroom, n}``.
    """
    out: Dict[str, Dict[str, Any]] = {}
    payload = _cell_payload(raw, cells, pattern)
    if payload is None:
        return out
    constraints = raw.get('constraints', {}) or {}
    for k, v in payload.items():
        if k in _NON_CHANNEL_KEYS or not isinstance(v, list) or not v:
            continue
        pq = pct_of(v, frac)
        if pq is None:
            continue
        ckey = _CHANNEL_TO_CONSTRAINT.get(k.upper()) or _CHANNEL_TO_CONSTRAINT.get(k)
        dl = float(constraints[ckey]) if ckey and ckey in constraints and _is_num(constraints[ckey]) else None
        out[k] = {
            'pq_us': pq,
            'deadline_us': dl,
            'headroom': ((dl - pq) / dl) if dl else None,
            'n': len(v),
        }
    return out
def _is_num(x) -> bool:
    try:
        float(x)
        return True
    except (TypeError, ValueError):
        return False


def deadline_detail(raw: Dict[str, Any], cells: int, frac: float, pattern: Optional[str] = None,
                    tdd_pattern: Optional[str] = None) -> Dict[str, Any]:
    """Deadline-miss rate per channel and per slot at one load point.

    The tail percentile says how close the worst iterations came; the miss rate
    says how many of them missed. Both are needed: with only 30 samples on the
    uplink channels a p99.9 is numerically the maximum, so the tail alone
    cannot distinguish one miss in thirty from thirty.

    Computed from the same raw sample arrays the percentile comes from, so this
    needs no additional capture. Where the sweep also reports its own
    ``ontimePercent`` the two are placed side by side with their difference, as
    an independent check on this derivation.
    """
    payload = _cell_payload(raw, cells, pattern)
    if payload is None:
        return {}
    constraints = raw.get('constraints', {}) or {}
    reported = payload.get('ontimePercent') or {}
    channels: Dict[str, Any] = {}
    for k, v in payload.items():
        if k in _NON_CHANNEL_KEYS or not isinstance(v, list) or not v:
            continue
        ckey = _CHANNEL_TO_CONSTRAINT.get(k.upper()) or _CHANNEL_TO_CONSTRAINT.get(k)
        dl = float(constraints[ckey]) if ckey and ckey in constraints and _is_num(constraints[ckey]) else None
        viol = lm.violation_stats(v, dl)
        entry: Dict[str, Any] = {
            'pq_us': lm.percentile(v, frac),
            'deadline_us': dl,
            'constraint_key': ckey,
            'violations': viol,
        }
        if k in reported and _is_num(reported[k]):
            entry['ontime_percent_reported'] = float(reported[k])
            if viol.get('rate') is not None:
                entry['ontime_percent_derived'] = 1.0 - viol['rate']
                entry['ontime_percent_delta'] = float(reported[k]) - (1.0 - viol['rate'])
        slots = lm.per_slot_stats(payload, k, frac, dl, tdd_pattern)
        if (slots.get('occurrences') or 0) > 1:
            entry['per_slot'] = slots
        channels[k] = entry
    rates = [c['violations']['rate'] for c in channels.values()
             if c.get('violations', {}).get('rate') is not None]
    return {
        'channels': channels,
        'pattern_reps': lm.infer_pattern_reps(payload),
        'worst_violation_rate': max(rates) if rates else None,
        'any_violation': (max(rates) > 0) if rates else None,
        'n_channels_with_deadline': len(rates),
    }
@dataclass
class LoadPointResult:
    """One operating point's measurements: duty cycle, % of peak, occupancy,
    and their evidence.

    What ``analyze_cell`` returns and what the reduce half fits its scaling
    exponents across.
    """
    cells: int
    #: See ``LoadPoint.pattern`` -- carried through so the reduce half can fit
    #: its scaling within a pattern rather than across unrelated ones.
    pattern: Optional[str]
    label: str
    name: Optional[str]
    channel: Optional[str]
    D: Optional[float]
    S: Optional[float]
    S_engine: Optional[str]
    O: Optional[float]
    end_slack_fraction: Optional[float]
    inter_kernel_fraction: Optional[float]
    U_eff: Optional[float]
    latency_pq_us: Optional[float]
    deadline_us: Optional[float]
    latency_channel: Optional[str]
    engines: Dict[str, Any] = field(default_factory=dict)
    pipes: Dict[str, Any] = field(default_factory=dict)
    duty: Dict[str, Any] = field(default_factory=dict)
    ncu: Dict[str, Any] = field(default_factory=dict)
    live_stalls: Dict[str, Any] = field(default_factory=dict)
    concurrent_stalls: Dict[str, Any] = field(default_factory=dict)
    stall_parity: Dict[str, Any] = field(default_factory=dict)
    sm_allocation: Dict[str, Any] = field(default_factory=dict)
    nsys_passes: List[str] = field(default_factory=list)
    metric_source: Dict[str, str] = field(default_factory=dict)
    work_window_ns: Optional[List[int]] = None
    n_kernels: Optional[int] = None
    n_delay_trimmed: Optional[int] = None
    S_compute: Optional[float] = None
    S_compute_engine: Optional[str] = None
    S_memory: Optional[float] = None
    S_memory_engine: Optional[str] = None
    live_occupancy: Optional[float] = None
    live_occupancy_p99: Optional[float] = None
    sm_cap_channel: Optional[str] = None
    power_mean_w: Optional[float] = None
    power_p99_w: Optional[float] = None
    power_max_w: Optional[float] = None
    sm_clock_mhz: Optional[float] = None
    power_budget_w: Optional[float] = None
    load_factors: Dict[str, Any] = field(default_factory=dict)
    deadline_violation_rate: Optional[float] = None   # worst channel at this load point
    deadline_detail: Dict[str, Any] = field(default_factory=dict)
    memory_mb: Optional[float] = None                 # workload-reported device allocation
    memory_fraction: Optional[float] = None           # of device total, when known
    memory_detail: Dict[str, Any] = field(default_factory=dict)
    sm_clock_requested_mhz: Optional[float] = None
    clock_verify: Dict[str, Any] = field(default_factory=dict)
    nsys_provenance: Dict[str, Any] = field(default_factory=dict)
    # True when the DRAM engine is the C2C proxy rather than a dram__ counter
    # (DGX Spark / N1X). Every bandwidth claim derived from it needs the
    # caveat -- see docs/methodology_measurement.md 4.1.
    dram_is_c2c_proxy: bool = False
    nsys_warnings: List[str] = field(default_factory=list)
    # Each nsys pass's work-window span and the passes well past the median:
    # those ran a different schedule, so their metrics are not comparable
    # with the other passes of this load point.
    pass_stretch: Dict[str, Any] = field(default_factory=dict)
    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        # Omitted rather than null when the run has one implicit pattern, so a
        # document from such a run is the document it has always been. Readers
        # get the pattern through layers.load_point_key/_name, which treat
        # absent as "the one unnamed pattern" -- so nothing has to handle a
        # null, and no stored report or golden has to grow a slot for one.
        if d.get('pattern') in (None, ''):
            d.pop('pattern', None)
        return d
def _pattern_field(pattern: Optional[str]) -> Dict[str, Any]:
    """``{'pattern': ...}`` when there is one, and nothing when there is not.

    Spliced into a derived block for the same reason
    :meth:`LoadPointResult.to_dict` drops the field: a run with one implicit
    pattern keeps the document it has always had, instead of every block
    growing a slot that is always null.
    """
    return {'pattern': pattern} if pattern else {}
_SM_ENGINE_KEYS = ('sm_active', 'sm_issue', 'sm_sol', 'tensor')
_S_AXIS_EXCLUDE = frozenset({'sm_active'})
_COMPUTE_ENGINE_KEYS = ('sm_sol', 'sm_issue', 'tensor')
# 'dram' (C2C proxy) and 'dram_l2miss' (L2 lookup-miss sectors) are two
# estimates of the same axis, so the domain max takes whichever reads higher
# and the memory axis stays populated when only one of them is available.
_MEMORY_ENGINE_KEYS = ('dram', 'dram_l2miss', 'l2', 'l2_agg', 'l1tex')
def _sol_map(engines: Dict[str, Any], field: str) -> Dict[str, float]:
    out = {}
    for k, e in engines.items():
        v = e.get(field)
        if v is not None and (not (isinstance(v, float) and math.isnan(v))):
                out[k] = v
    return out
def _xcheck_sm_attribution(lp: 'LoadPoint', cfg: 'Config', sm_alloc: Dict[str, Any]) -> None:
    """Validate the NCU context->channel attribution against the authoritative
    nsys trace and record the result on ``sm_alloc['attribution_xcheck']``.
    Disagreements are printed to stderr (loud) and flagged ``ok=False`` so
    that anything reading the result carries an ATTRIB-MISMATCH caveat."""
    alloc_cfg = cfg.sm_allocation or {}
    chan_caps = {str(k).upper(): float(v) for k, v in (alloc_cfg.get('channels') or {}).items() if v}
    nsys_raw = _nsys_context_channel_map(lp.nsys_list(), cfg, chan_caps)
    if not nsys_raw:
        sm_alloc['attribution_xcheck'] = {'ok': None, 'reason': 'no nsys contextId data to verify against'}
        return
    def _canon(k):
        try:
            return str(int(float(k)))
        except (TypeError, ValueError):
            return str(k)
    ncu_map = {_canon(k): v for k, v in (sm_alloc.get('ncu_context_map') or {}).items()}
    nsys_map = {_canon(k): v for k, v in nsys_raw.items()}
    shared = set(nsys_map) & set(ncu_map)
    # NCU's `Context` column is an NCU-assigned ordinal, not the CUPTI
    # contextId nsys reports, so the same context can carry a different
    # number on each side (verified: identical per-context kernel
    # populations under permuted ids). Only the channel sets and the
    # one-context-per-channel property are comparable across the two.
    mism = []
    set_ncu, set_nsys = (set(ncu_map.values()), set(nsys_map.values()))
    if set_ncu!= set_nsys:
        mism.append(f'channel set ncu={sorted(set_ncu)} vs nsys={sorted(set_nsys)}')
    collapsed = sorted({c for c in set_ncu if list(ncu_map.values()).count(c) > 1})
    if collapsed:
        mism.append(f'NCU charges more than one context to channel(s) {collapsed}')
    if mism:
        summary = '; '.join(mism)
        print(f'[ATTRIB-MISMATCH] cells={lp.cells}: NCU and nsys context->channel maps disagree: {summary}', file=sys.stderr)
        sm_alloc['attribution_xcheck'] = {'ok': False, 'summary': summary, 'ncu_context_map': ncu_map, 'nsys_context_map': nsys_map}
    else:
        sm_alloc['attribution_xcheck'] = {'ok': True, 'n_contexts': len(ncu_map), 'nsys_context_map': nsys_map}
def analyze_power(lp: LoadPoint, cfg: Config, engines: Dict[str, Any]) -> Dict[str, Any]:
    """Per-load-point power stats + power-budget headroom from a sampler CSV.

    Returns an empty dict when no usable power CSV is attached. Power factors
    (compute / DRAM / Tensor SOL) are pulled from the same nsys composites that
    drive the rest of the analysis, so the power model and the utilization
    figures share one definition of "load".
    """
    path = lp.power_csv
    if not path or not os.path.exists(path):
        return {}
    try:
        from ..capture import power_sampler
        from . import power_model
    except Exception:
        return {}
    try:
        cols = power_sampler.load_csv(path)
    except Exception:
        return {}
    frac, _ = parse_pct(cfg.deadline_percentile)
    stats = power_sampler.summarize(cols, tail_frac=frac)
    if not stats.get('n_samples'):
        return {}
    factors = power_model.extract_factors({'engines': engines})
    out = {'available': True, 'power_mean_w': stats.get('power_mean_w'), 'power_p99_w': stats.get('power_p99_w'), 'power_max_w': stats.get('power_max_w'), 'sm_clock_mhz': stats.get('sm_clock_mhz_mean'), 'mem_clock_mhz': stats.get('mem_clock_mhz_mean'), 'temp_c': stats.get('temp_c_mean'), 'temp_c_max': stats.get('temp_c_max'), 'n_samples': stats.get('n_samples'), 'load_factors': factors, 'csv': path}
    # Verify the pinned clock actually held. Every cross-load-point
    # comparison assumes it did, and nothing checked before now.
    out['clock'] = ckm.verify(cfg.requested_clock_mhz, stats, cfg.max_clock_mhz)
    budget = cfg.power_budget_w
    tail = stats.get('power_p99_w')
    if budget and budget > 0 and (tail is not None):
                out['power_budget_w'] = float(budget)
    return out
def analyze_cell(lp: LoadPoint, cfg: Config,
                 sweep: Optional[Dict[str, Any]] = None) -> LoadPointResult:
    """Analyze one cell count. The unit of work.

    Independent of every other cell: nothing here reads another load
    point, which is why a sweep is a map over this function and why a
    single-cell run is not a degenerate sweep but the ordinary case with
    one element. What needs more than one cell -- the scaling exponents,
    the cliff, the power model -- lives in :func:`compose` instead.

    *cfg* must already carry its device constants; see
    :func:`resolve_device_constants`, which compose calls once for the
    whole run because the device is shared.
    """
    frac, _ = parse_pct(cfg.deadline_percentile)
    nsys = analyze_nsys(lp, cfg)
    ncu_res = analyze_ncu(lp, cfg,
                          )
    live_stalls = analyze_pcsampling(lp)
    stall_parity = analyze_stall_parity(lp, cfg)
    D = None
    end_slack = None
    inter_frac = None
    engines = {}
    pipes = {}
    duty = {}
    if nsys.get('available'):
        duty = nsys['duty']
        D = duty.get('duty_cycle')
        end_slack = duty.get('end_slack_fraction')
        inter_frac = duty.get('inter_kernel_fraction')
        engines = nsys.get('engines', {})
        pipes = nsys.get('pipes', {})
    sol_busy = {k: v for k, v in _sol_map(engines, 'sol_p99_busy').items() if k not in _S_AXIS_EXCLUDE}
    def _domain_max(keys: Tuple[str, ...]) -> Tuple[Optional[float], Optional[str]]:
        dom = {k: sol_busy[k] for k in keys if k in sol_busy}
        if not dom:
            return (None, None)
        eng = max(dom, key=dom.get)
        return (dom[eng], eng)
    S = None
    S_engine = None
    if sol_busy:
        S_engine = max(sol_busy, key=sol_busy.get)
        S = sol_busy[S_engine]
    S_compute, S_compute_engine = _domain_max(_COMPUTE_ENGINE_KEYS)
    S_memory, S_memory_engine = _domain_max(_MEMORY_ENGINE_KEYS)
    O = ncu_res.get('occupancy_fraction') if ncu_res.get('available') else None
    live_occupancy = nsys.get('live_occupancy') if nsys.get('available') else None
    live_occupancy_p99 = nsys.get('live_occupancy_p99') if nsys.get('available') else None
    lat = {'pq_us': None, 'deadline_us': None}
    dl_detail: Dict[str, Any] = {}
    mem_detail: Dict[str, Any] = {}
    if sweep is not None:
        lat = latency_for(sweep, lp.cells, lp.channel, frac, lp.pattern)
        dl_detail = deadline_detail(sweep, lp.cells, frac, lp.pattern,
                                    cfg.tdd_pattern)
        _payload = _cell_payload(sweep, lp.cells, lp.pattern)
        if _payload:
            mem_detail = mm.allocation_detail(_payload, cfg.total_memory_bytes)
    latency_pq = lat.get('pq_us')
    deadline = lat.get('deadline_us')
    sm_alloc = ncu_res.get('sm_allocation') if ncu_res.get('available') else None
    sm_cap_channel = None
    if sm_alloc and sm_alloc.get('available'):
            if sm_alloc.get('attribution') == 'context':
                _xcheck_sm_attribution(lp, cfg, sm_alloc)
            if sm_alloc.get('sm_sol_alloc_wmean_frac') is not None:
                sm_cap_channel = sm_alloc.get('binding_channel')
    U_eff = D * S if D is not None and S is not None else None
    power = analyze_power(lp, cfg, engines)
    concurrent_stalls = nsys.get('concurrent_stalls', {}) if nsys.get('available') else {}
    return LoadPointResult(
        cells=lp.cells, pattern=lp.pattern, label=lp.label or cfg.label, name=lp.name, channel=lp.channel or lat.get('channel'), D=D, S=S, S_engine=S_engine, O=O, end_slack_fraction=end_slack, inter_kernel_fraction=inter_frac, U_eff=U_eff, latency_pq_us=latency_pq, deadline_us=deadline, latency_channel=lat.get('channel'), engines=engines, pipes=pipes, duty=duty, ncu=ncu_res, live_stalls=live_stalls, concurrent_stalls=concurrent_stalls, stall_parity=stall_parity, sm_allocation=sm_alloc, nsys_passes=lp.nsys_passes, metric_source=nsys.get('metric_source', {}), work_window_ns=nsys.get('work_window_ns'), n_kernels=nsys.get('n_kernels'), n_delay_trimmed=nsys.get('n_delay_trimmed'), S_compute=S_compute, S_compute_engine=S_compute_engine, S_memory=S_memory, S_memory_engine=S_memory_engine, live_occupancy=live_occupancy, live_occupancy_p99=live_occupancy_p99, sm_cap_channel=sm_cap_channel, power_mean_w=power.get('power_mean_w'), power_p99_w=power.get('power_p99_w'), power_max_w=power.get('power_max_w'), sm_clock_mhz=power.get('sm_clock_mhz'), power_budget_w=power.get('power_budget_w'), load_factors=power.get('load_factors', {}), deadline_violation_rate=dl_detail.get('worst_violation_rate'), deadline_detail=dl_detail, memory_mb=mem_detail.get('total_mb'), memory_fraction=mem_detail.get('fraction_used'), memory_detail=mem_detail, sm_clock_requested_mhz=cfg.requested_clock_mhz, clock_verify=power.get('clock', {}), nsys_provenance=nsys.get('provenance', {}), dram_is_c2c_proxy=bool(nsys.get('dram_is_c2c_proxy')), nsys_warnings=list(nsys.get('warnings') or []), pass_stretch=nsys.get('pass_stretch') or {})
def _loglog_slope(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
    xs = np.asarray(x, dtype=float)
    ys = np.asarray(y, dtype=float)
    m = (xs > 0) & (ys > 0) & np.isfinite(xs) & np.isfinite(ys)
    if m.sum() < 2:
        return
    lx = np.log(xs[m])
    ly = np.log(ys[m])
    A = np.vstack([lx, np.ones_like(lx)]).T
    slope, _ = np.linalg.lstsq(A, ly, rcond=None)[0]
    return float(slope)
def compute_scaling(results: List[LoadPointResult], cfg: Config) -> Dict[str, Any]:
    """Per-engine log-log scaling exponent and the binding cliff cell count.

    Engine scaling and the cliff use the *aggregate* (overall time-averaged)
    SOL, since "how much more of the same workload fits" is governed by the
    slot-averaged engine load, the duty cycle filling the slot, and the
    latency tail crossing the deadline -- not by the busy-only burst SOL.

    An exponent in the load-point integer only means something when that
    integer *is* the load. On a categorical axis it is a name, so ``SOL ~
    cells^0.18`` would be a fit against the listing order -- reorder the
    experiment's load points and the exponent changes. The fits are left
    absent there rather than computed and disclaimed, because ``alpha`` is
    read by consumers that cannot tell a meaningless fit from a real one.
    """
    ordinal = (cfg.load_axis or {}).get('kind') != 'categorical'
    if not ordinal:
        return {'engines': {}, 'latency_alpha': None,
                'latency_cells': [r.cells for r in results
                                  if r.latency_pq_us is not None],
                'latency_pq_us': [r.latency_pq_us for r in results
                                  if r.latency_pq_us is not None],
                'not_applicable': 'the load points are configurations, not a '
                                  'load ramp: a log-log exponent in the load '
                                  'point index would measure the listing order'}
    groups: Dict[Optional[str], List[LoadPointResult]] = {}
    for r in results:
        groups.setdefault(getattr(r, 'pattern', None) or None, []).append(r)
    if len(groups) < 2:
        return _fit_ordinal(results)
    # One exponent across two patterns would be a fit through two different
    # workloads' ramps at once -- a curve whose shape depends on which cell
    # counts each pattern happened to cover. Each pattern is fitted on its own
    # and the aggregate left absent, the same way a categorical axis is.
    out: Dict[str, Any] = {
        'engines': {}, 'latency_alpha': None, 'latency_cells': [],
        'latency_pq_us': [],
        'not_applicable': 'this run covers more than one pattern, and each '
                          'pattern is its own load ramp: a single exponent '
                          'across them would fit through unrelated curves. '
                          'See scaling.per_pattern.',
        'per_pattern': {str(p): _fit_ordinal(rs)
                        for p, rs in groups.items() if p is not None}}
    return out


def _fit_ordinal(results: List[LoadPointResult]) -> Dict[str, Any]:
    """The log-log fits for one load ramp: one pattern's points, in cell order."""
    out: Dict[str, Any] = {'engines': {}}
    engine_keys = set()
    for r in results:
        engine_keys.update(_sol_map(r.engines, 'sol_mean_overall').keys())
    for ek in sorted(engine_keys):
        xs, ys = ([], [])
        for r in results:
            sol = _sol_map(r.engines, 'sol_mean_overall').get(ek)
            if sol is not None:
                xs.append(r.cells)
                ys.append(sol)
        out['engines'][ek] = {'alpha': _loglog_slope(xs, ys), 'cells': xs, 'sol_mean_overall': ys}
    lat_x = [r.cells for r in results if r.latency_pq_us is not None]
    lat_y = [r.latency_pq_us for r in results if r.latency_pq_us is not None]
    out['latency_alpha'] = _loglog_slope(lat_x, lat_y)
    out['latency_cells'] = lat_x
    out['latency_pq_us'] = lat_y
    return out
def _linear_slope(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
    """Ordinary least-squares slope dy/dx (no log transform).

    Used for knob sensitivities where the knob or the metric can be zero or the
    relationship is naturally linear (e.g. latency-vs-frequency), so the
    log-log elasticity ``_loglog_slope`` is not always defined.
    """
    xs = np.asarray(x, dtype=float)
    ys = np.asarray(y, dtype=float)
    m = np.isfinite(xs) & np.isfinite(ys)
    if m.sum() < 2 or np.ptp(xs[m]) == 0:
        return None
    A = np.vstack([xs[m], np.ones_like(xs[m])]).T
    slope, _ = np.linalg.lstsq(A, ys[m], rcond=None)[0]
    return float(slope)
def _pick_load_point(report: Dict[str, Any], cell: Optional[int]) -> Optional[Dict[str, Any]]:
    """Pick one load point from a headroom report for a per-knob comparison.

    ``cell`` selects an exact cell count; ``None`` falls back to the largest
    (peak-load) point, which is the deadline-binding one for a real-time PHY.
    """
    lps = report.get('load_points') or []
    if not lps:
        return None
    if cell is not None:
        for lp in lps:
            if int(lp.get('cells', -1)) == int(cell):
                return lp
    return max(lps, key=lambda lp: lp.get('cells', 0))
# Metrics tracked across a sweep: (report-load-point key, human label,
# "higher is better?"). ``higher_better`` affects wording only.
_SENSITIVITY_METRICS: List[Tuple[str, str, bool]] = [
    ('latency_pq_us', 'latency tail (deadline percentile) [us]', False),
    ('deadline_headroom', 'deadline headroom [frac]', True),
    ('D', 'duty cycle', False),
    ('S', 'binding-engine SOL while busy [frac]', False),
    ('U_eff', 'effective utilization U=DxS', False),
    ('cotenant_headroom', 'idealized co-tenant headroom [frac]', True),
    ('power_p99_w', 'power tail [W]', False),
]
#: Knobs that are a clock, for which ``t = c + a/f`` is the natural model.
_CLOCK_KNOBS = frozenset({'freq', 'memclock', 'sm_clock', 'mem_clock'})
def sensitivity_across_runs(points: List[Dict[str, Any]], knob: str, *, cell: Optional[int]=None) -> Dict[str, Any]:
    """Per-knob sensitivity across N independent headroom runs (one per knob value).

    This is the cross-run analogue of ``compute_scaling`` (which fits engine SOL
    vs *cells* within one run): here each ``point`` is a full headroom report
    captured at a different value of one architectural knob (frequency, SM
    count, power cap, memory clock, ...), and we fit how the deadline-binding
    metrics move as that knob changes.

    ``points`` is a list of ``{'value': <float knob value>, 'report': <headroom
    report dict>, 'label': <optional str>}``. For each metric in
    ``_SENSITIVITY_METRICS`` we record the per-value series and fit two numbers:

      * ``slope``      -- dMetric/dKnob (ordinary least squares), in the metric's
                          own units per knob unit (e.g. us per MHz);
      * ``elasticity`` -- the log-log slope (constant-elasticity: a +1% in the
                          knob changes the metric by elasticity%), defined only
                          when both series are strictly positive.

    The binding engine's *aggregate* SOL P99 (``sol_p99_overall`` on the binding
    engine of each run) is tracked separately under ``binding_engine_sol`` so the
    resource axis is comparable across knob values even when the binding engine
    itself changes.
    """
    def _num(v: Any) -> Optional[float]:
        try:
            return float(v)
        except (TypeError, ValueError):
            return None
    pts = [p for p in (points or []) if p.get('report')]
    # Sort numerically when every value is numeric (freq/SM/power/memclock);
    # preserve the caller's order for categorical knobs (partition/priority).
    if pts and all(_num(p.get('value')) is not None for p in pts):
        pts = sorted(pts, key=lambda p: _num(p.get('value')))
    values = [p.get('value') for p in pts]
    num_values = [_num(v) for v in values]
    chosen = [_pick_load_point(p['report'], cell) for p in pts]
    out: Dict[str, Any] = {
        'knob': knob,
        'cell': cell,
        'values': values,
        'run_labels': [p.get('label') for p in pts],
        'n_points': len(pts),
        'metrics': {},
    }
    for key, label, higher_better in _SENSITIVITY_METRICS:
        series: List[Optional[float]] = []
        for lp in chosen:
            v = lp.get(key) if lp else None
            series.append(float(v) if isinstance(v, (int, float)) else None)
        xs = [num_values[i] for i, v in enumerate(series) if v is not None and num_values[i] is not None]
        ys = [v for i, v in enumerate(series) if v is not None and num_values[i] is not None]
        out['metrics'][key] = {
            'label': label,
            'higher_better': higher_better,
            'series': series,
            'slope': _linear_slope(xs, ys),
            'elasticity': _loglog_slope(xs, ys),
        }
        # t = c + a/f is a model of a time; power or a headroom fraction has
        # no such shape and a fit to it would read as one.
        if knob in _CLOCK_KNOBS and key.endswith('_us'):
            out['metrics'][key]['inverse_fit'] = ckm.inverse_clock_fit(xs, ys)
    # The SM clock each run actually held, for pairing this sweep with the
    # other clock's in a joint fit: the sampler's reading, else the request.
    out['sm_clock_mhz'] = [(_num((lp or {}).get('sm_clock_mhz')) or _num((lp or {}).get('sm_clock_requested_mhz')))
                           for lp in chosen]
    binding_engines = [lp.get('binding_engine') if lp else None for lp in chosen]
    be_sol: List[Optional[float]] = []
    for lp in chosen:
        be = (lp or {}).get('binding_engine')
        eng = ((lp or {}).get('engines') or {}).get(be) if be else None
        v = eng.get('sol_p99_overall') if isinstance(eng, dict) else None
        be_sol.append(float(v) if isinstance(v, (int, float)) else None)
    xs = [num_values[i] for i, v in enumerate(be_sol) if v is not None and num_values[i] is not None]
    ys = [v for i, v in enumerate(be_sol) if v is not None and num_values[i] is not None]
    out['binding_engine'] = binding_engines
    out['deadline_us'] = [
        float(lp.get('deadline_us')) if lp and isinstance(lp.get('deadline_us'), (int, float)) else None
        for lp in chosen
    ]
    out['binding_engine_sol'] = {
        'label': 'binding-engine aggregate SOL P99 [frac]',
        'series': be_sol,
        'slope': _linear_slope(xs, ys),
        'elasticity': _loglog_slope(xs, ys),
    }
    # Per-channel latency tails across knob values (cross-channel interference /
    # QoS view): only present when the picked load points expose a channel + a
    # latency tail. Keyed by channel -> per-value latency list.
    per_ch: Dict[str, List[Optional[float]]] = {}
    for lp in chosen:
        ch = (lp or {}).get('latency_channel') or (lp or {}).get('channel')
        lat = (lp or {}).get('latency_pq_us') if lp else None
        if ch:
            per_ch.setdefault(str(ch), []).append(float(lat) if isinstance(lat, (int, float)) else None)
    if per_ch:
        out['per_channel_latency_us'] = per_ch
    return out
def load_manifest(path: str) -> Tuple[Config, List[LoadPoint]]:
    """Read a sweep manifest (JSON or YAML) into a Config and its LoadPoints."""
    with open(path) as f:
        if path.endswith(('.yaml', '.yml')):
            try:
                import yaml
            except Exception as e:
                raise RuntimeError('PyYAML required for YAML manifests') from e
            raw = yaml.safe_load(f)
        else:
            raw = json.load(f)
    cfg_raw = dict(raw.get('config', {}))
    thr = dict(cfg_raw.pop('thresholds', None) or {})
    # Manifests written before the work window was named for the work rather
    # than for one workload. Aliased, not ignored: unknown keys are dropped
    # silently, so a manifest that said "trim_to_cuphy": false would have come
    # back with trimming switched *on* -- a different measurement, reported
    # without a warning. The new name wins if a manifest somehow has both.
    if 'trim_to_cuphy' in cfg_raw:
        cfg_raw.setdefault('trim_to_work_window', cfg_raw.pop('trim_to_cuphy'))
    cfg = Config(thresholds=thr, **{k: v for k, v in cfg_raw.items() if k in Config.__dataclass_fields__})
    base = Path(path).resolve().parent
    # The capture sweep writes paths inside the run directory relative to the
    # manifest, so a run reads the same wherever it is mounted.
    def _resolve(p: Optional[str]) -> Optional[str]:
        if not p:
            return p
        pp = Path(p)
        return str(pp if pp.is_absolute() else base / pp)
    if cfg.sweep_json:
        cfg.sweep_json = _resolve(cfg.sweep_json)
    def _nsys_passes(item: Dict[str, Any]) -> List[str]:
        """Accept ``nsys`` as str|list and/or ``nsys_passes`` as dict|list|str.

        Dict form is ordered by key (pass1, pass2, ...) so the headline pass
        leads. Returns a resolved, ordered list of capture paths.
        """
        raw_passes = item.get('nsys_passes')
        out = []
        if raw_passes:
            if isinstance(raw_passes, dict):
                out = [raw_passes[k] for k in sorted(raw_passes)]
            elif isinstance(raw_passes, (list, tuple)):
                out = list(raw_passes)
            else:
                out = [raw_passes]
        else:
            n = item.get('nsys')
            if isinstance(n, (list, tuple)):
                out = list(n)
            elif n:
                out = [n]
        return [r for r in (_resolve(p) for p in out if p) if r]
    lps = []
    def _parity(item) -> Dict[str, List[str]]:
        raw_par = item.get('stall_parity') or {}
        out_par: Dict[str, List[str]] = {}
        if isinstance(raw_par, dict):
            for ch, pmap in raw_par.items():
                if isinstance(pmap, dict):
                    paths = [r for r in (_resolve(p) for p in pmap.values()) if r]
                elif isinstance(pmap, (list, tuple)):
                    paths = [r for r in (_resolve(p) for p in pmap) if r]
                else:
                    paths = []
                if paths:
                    out_par[str(ch).upper()] = paths
        return out_par
    for item in raw.get('load_points', []):
        passes = _nsys_passes(item)
        lp = LoadPoint(cells=int(item['cells']), pattern=item.get('pattern'), nsys=passes[0] if passes else None, nsys_passes=passes, ncu=[_resolve(x) for x in item.get('ncu', [])], channel=item.get('channel'), label=item.get('label'), name=item.get('name'), slot_budget_us=item.get('slot_budget_us'), power_csv=_resolve(item.get('power_csv')), pcsampling_csv=_resolve(item.get('pcsampling_csv')), parity_passes=_parity(item))
        lps.append(lp)
    lps.sort(key=lambda x: x.cells)
    return (cfg, lps)
# 'name' sits beside 'cells' rather than replacing it: 'cells' is the integer
# the whole report is indexed by, and a spreadsheet that shows only 1..4 for a
# configuration sweep is the mislabelling this column exists to fix.
_CSV_COLS = ['pattern', 'cells', 'name', 'label', 'channel', 'D', 'S', 'S_engine', 'O', 'live_occupancy', 'U_eff', 'end_slack_fraction', 'inter_kernel_fraction', 'latency_pq_us', 'deadline_us', 'power_mean_w', 'power_p99_w']

def csv_columns(report: Dict[str, Any]) -> List[str]:
    """The header for *report*: the measured columns, then whatever else its
    load points carry, in the order the document lists them.

    The trailing columns are read off the document rather than named here,
    which is what lets the same writer serve a document with more in it than
    this module computes. Writing a fixed header instead meant a column that
    was present and always empty -- and an empty cell reads as "measured,
    came out blank", which is the one thing it does not mean.
    """
    cols, seen = list(_CSV_COLS), set(_CSV_COLS)
    for d in report.get('load_points') or []:
        for key, val in (d or {}).items():
            if key in seen or isinstance(val, (dict, list)):
                continue
            seen.add(key)
            cols.append(key)
    return cols


def write_csv(report: Dict[str, Any], path: str) -> None:
    """Write the flat per-load-point CSV for *report*.

    This is the spreadsheet people paste into slides, so it carries whatever
    the document has: the measured levels always, and anything concluded from
    them when the document was assembled with both halves.
    """
    import csv
    cols = csv_columns(report)
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(cols)
        for d in report.get('load_points') or []:
            row = dict(d)
            # Documents from before workloads named their load points still get
            # a filled column, from the axis default.
            row.setdefault('name', None)
            if row['name'] is None:
                row['name'] = L.load_point_name(report, d)
            # Blank rather than missing on a run with one implicit pattern, so
            # the column count is the same for every run and two CSVs still
            # concatenate.
            row.setdefault('pattern', None)
            w.writerow([_fmt(row.get(c)) for c in cols])
def _fmt(v) -> str:
    if v is None:
        return ''
    if isinstance(v, float):
        if math.isnan(v):
            return ''
        return f'{v:.4g}'
    return str(v)
_TS_COMPUTE_KEYS: List[str] = ['sm_active_pct', 'sm_issue_pct', 'sm_sol_pct', 'tensor_pct', 'gr_active_pct', 'compute_warps_pct', 'sm_warp_slot_pct']
_TS_MEMORY_KEYS: List[str] = ['dram_read_pct', 'dram_write_pct', 'l2_miss_pct', 'l2_read_pct', 'l2_write_pct', 'l2_agg_pct', 'l2_from_l1tex_pct', 'l1_miss_pct', 'l1_sectors_pct', 'l1tex_pct', 'sysl2_pct', 'mem_sol_pct', 'l2_hit_pct', 'pcie_rx_pct', 'pcie_tx_pct']
_TS_PIPE_KEYS: List[str] = ['pipe_inst_all_pct', 'pipe_fma_pct', 'pipe_fmaheavy_pct', 'pipe_fmaheavy_active_pct', 'pipe_aluheavy_pct', 'pipe_alu64b_pct', 'pipe_xu_pct', 'pipe_uniform_pct', 'pipe_tensor_pct', 'pipe_tensor_hmma_pct', 'pipe_tensor_imma_pct']
_NCU_PIPE_FLOPS = ['sm__inst_executed_pipe_fma\\.avg\\.pct_of_peak_sustained_active']
_NCU_PIPE_ALU = ['sm__inst_executed_pipe_alu\\.avg\\.pct_of_peak_sustained_active']
_NCU_PIPE_OTHER = ['sm__inst_executed_pipe_fp64\\.avg\\.pct_of_peak_sustained_active', 'sm__inst_executed_pipe_xu\\.avg\\.pct_of_peak_sustained_active', 'sm__inst_executed_pipe_lsu\\.avg\\.pct_of_peak_sustained_active', 'sm__inst_executed_pipe_adu\\.avg\\.pct_of_peak_sustained_active', 'sm__inst_executed_pipe_cbu\\.avg\\.pct_of_peak_sustained_active', 'sm__inst_executed_pipe_tex\\.avg\\.pct_of_peak_sustained_active', 'sm__inst_executed_pipe_uniform\\.avg\\.pct_of_peak_sustained_active', 'sm__inst_executed_pipe_ipa\\.avg\\.pct_of_peak_sustained_active']
def _ncu_pipe_breakdown(lp: LoadPoint, cfg: Config) -> List[Dict[str, Any]]:
    """Duration-weighted compute functional-unit usage (FLOPs / ALU / Other)
    from the load point's NCU report(s).

    nsys does not sample per-pipe instruction throughput, so this is the only
    source for the FMA (FP "FLOPs"), ALU, and "other-pipe" utilization the
    Compute Workload Analysis exposes. Values are NCU per-kernel
    ``.avg.pct_of_peak_sustained_active`` percentages, weighted by each
    kernel's duration over the slot (workload kernels only -- the same skip set
    as :func:`analyze_ncu`). Returns ``[]`` when no NCU data is available.
    """
    if not lp.ncu or not _HAVE_NCU:
        return []
    frames = []
    for p in lp.ncu:
        try:
            df, _ = ncu._load_report(Path(p), cfg.ncu_bin)
        except Exception:
            continue
        if df is None or df.empty:
            continue
        df = ncu._normalize_ncu_df(ncu._pivot_ncu_long_to_wide(df))
        frames.append(df)
    if not frames:
        return []
    df = pd.concat(frames, ignore_index=True, sort=False)
    kcol = ncu._detect_kernel_col(df)
    if kcol and kcol in df.columns:
            skip = _ncu_skip(df[kcol], cfg)
            if skip.any() and (~skip).any():
                    df = df[~skip].reset_index(drop=True)
    col_map = ncu._resolve_metric_columns(df)
    dur = ncu._get_duration_ns(df, col_map)
    if dur is None:
        return []
    dur_w = dur.fillna(0)
    tot = float(dur_w.sum()) or 1.0
    def _col(patterns: List[str]) -> Optional[str]:
        return _find_col(df, patterns)
    def _wmean_col(col: Optional[str]) -> Optional[float]:
        if not col or col not in df.columns:
            return None
        s = pd.to_numeric(df[col], errors='coerce').fillna(0)
        return float((s * dur_w).sum() / tot)
    units = []
    flops = _wmean_col(_col(_NCU_PIPE_FLOPS))
    alu = _wmean_col(_col(_NCU_PIPE_ALU))
    other_cols = [c for c in (_col([p]) for p in _NCU_PIPE_OTHER) if c]
    other = None
    if other_cols:
        sub = df[other_cols].apply(pd.to_numeric, errors='coerce').fillna(0)
        per_kernel_max = sub.max(axis=1)
        other = float((per_kernel_max * dur_w).sum() / tot)
    for label, val in [('FLOPs (FMA pipe)', flops), ('ALU pipe', alu), ('Other pipes (max)', other)]:
        if val is not None:
            units.append({'name': label, 'pct': val})
    return units
def _downsample(ts: np.ndarray, vals: np.ndarray, max_points: int) -> Tuple[np.ndarray, np.ndarray]:
    """Uniform-stride downsample to at most *max_points* samples."""
    n = ts.size
    if n <= max_points or max_points <= 0:
        return (ts, vals)
    stride = int(math.ceil(n / max_points))
    return (ts[::stride], vals[::stride])
_NSYS_BYTES_PER_SECTOR = 32
_DRAM_CHANNEL_ORDER = ['PRACH', 'PDCCH', 'PUCCH', 'PDSCH', 'PUSCH', 'CSIRS', 'SSB', 'SRS', 'MAC', 'other']
def _stride_lists(cols: List[List[float]], max_points: int) -> List[List[float]]:
    """Uniform-stride downsample several equal-length lists in lockstep."""
    if not cols or not cols[0]:
        return cols
    n = len(cols[0])
    if n <= max_points or max_points <= 0:
        return cols
    stride = int(math.ceil(n / max_points))
    return [c[::stride] for c in cols]
# Both names are selected on purpose. Channel votes read the demangled name
# for the reason given in _nsys_context_channel_map: shortName strips the
# namespace and parameter types that carry the only channel token for the
# PUSCH receiver kernels, and makes the PDSCH graph read as CSI-RS. shortName
# (``nm``) is still what is_delay_kernel matches on.
_KERNEL_CHANNEL_Q = ('SELECT k.start AS s, k.end AS e, k.contextId AS ctx, si.value AS nm, '
                     'COALESCE(dn.value, si.value) AS dnm, {corr} AS corr '
                     'FROM CUPTI_ACTIVITY_KIND_KERNEL k '
                     'LEFT JOIN StringIds si ON k.shortName = si.id '
                     'LEFT JOIN StringIds dn ON k.demangledName = dn.id ORDER BY k.start')
def _kernel_channel_rows(conn):
    """The kernel rows :func:`_kernel_channel_fn` votes on. A table without
    ``correlationId`` (never an nsys export) reads ``corr`` as NULL, which
    leaves only the name vote."""
    cols = {r[1] for r in conn.execute('PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)')}
    corr = 'k.correlationId' if 'correlationId' in cols else 'NULL'
    return conn.execute(_KERNEL_CHANNEL_Q.format(corr=corr)).fetchall()
def _kernel_channel_fn(krows, chan_caps: Dict[str, float], nvtx_of: Optional[Dict[int, str]] = None):
    """``(contextId, demangled name) -> channel`` for one nsys pass.

    Context vote first (a channel's whole graph shares one CUDA sub-context,
    which catches its unnamed FEC/UCI decoder kernels too), name fingerprint
    as the fallback for kernels in a context that voted for nothing.
    *nvtx_of* (:func:`_nvtx_channel_of`) adds the bench's channel ranges to
    the vote; *krows* then need the ``corr`` column.
    """
    nvtx = ((nvtx_of.get(r['corr']) for r in krows) if nvtx_of else None)
    ctx_map = _vote_context_channels((r['ctx'] for r in krows), (r['dnm'] for r in krows), chan_caps, nvtx)
    def _chan(ctx: Any, nm: Any) -> str:
        return ctx_map.get(ctx) or _classify_channel(str(nm or '')) or 'other'
    return _chan
def _nsys_kernel_channels(path: str, w0: int, w1: int, cfg: 'Config', chan_caps: Dict[str, float], n_expected: int) -> Optional[List[str]]:
    """Channel per kernel on the timeline, in ``ORDER BY k.start`` order.

    Deliberately reads nothing but ``CUPTI_ACTIVITY_KIND_KERNEL``, which every
    pass has. This used to be a byproduct of the DRAM byte-share attribution,
    which meant a part with no DRAM ``[Bytes]`` counter (GB20B sources its
    DRAM rows from C2C, and nsys 2025.3.2 drops even those) lost the kernel
    timeline's channel colouring as well -- two unrelated capabilities failing
    together. ``None`` if the pass has no kernel table or the count disagrees
    with the timeline the caller already built.
    """
    try:
        conn = nsm.open_db(path, nsys_bin=cfg.nsys_bin)
    except Exception:
        return None
    nv: Dict[int, str] = {}
    try:
        krows = _kernel_channel_rows(conn)
        nv = _nvtx_channel_of(conn)
    except Exception:
        krows = None
    finally:
        try:
            conn.close()
        except Exception:
            pass
    if not krows:
        return None
    _chan = _kernel_channel_fn(krows, chan_caps, nv)
    out = [_chan(r['ctx'], r['dnm']) for r in krows
           if int(r['e']) > w0 and int(r['s']) < w1]
    return out if len(out) == n_expected else None
def _split_confidence(single: float, total: float) -> Dict[str, Any]:
    return {'single_channel_share': single / total if total > 0 else None}


def _extract_dram_traffic(path: str, w0: int, w1: int, cfg: 'Config', chan_caps: Dict[str, float], max_points: int=2000) -> Optional[Dict[str, Any]]:
    # irreducible cflow, using cdg fallback
    """Raw nsys DRAM R/W bandwidth time-series + per-channel R/W share
    attribution for one reference pass, over the workload work window ``[w0, w1]``.

    Mirrors ``plot_nsys_bottlenecks.py``: the raw panel divides each
    ``GPU_METRICS`` ``DRAM Read/Write Bandwidth [Bytes]`` window (sectors x 32
    on Blackwell) by its duration to get GB/s; the per-channel panel splits
    each window's measured bytes among the kernels overlapping it in proportion
    to overlap duration (conservation-respecting), turns each launch's
    attributed bytes into a flat GB/s plateau over ``[start, end]``, and stacks
    them per channel (read and write kept as separate bands).

    ``split_confidence`` gives, per direction, the share of the attributed
    bytes that fell in windows where every overlapping kernel belongs to one
    channel, so needed no split (docs/methodology_measurement.md sec 4.3).

    Returns ``None`` when the pass exposes no DRAM ``[Bytes]`` metrics.
    """
    try:
        conn = nsm.open_db(path, nsys_bin=cfg.nsys_bin)
    except Exception:
        return None
    mid_r, mid_w, scale, _proxy = nsm.dram_bytes_metric_ids(conn)
    if mid_r is None or mid_w is None:
        conn.close()
        return None
    samples = conn.execute(f'SELECT timestamp, metricId, value FROM GPU_METRICS WHERE metricId IN ({mid_r}, {mid_w}) ORDER BY timestamp').fetchall()
    if not samples:
        conn.close()
        return None
    krows = _kernel_channel_rows(conn)
    nv = _nvtx_channel_of(conn)
    conn.close()
    _chan = _kernel_channel_fn(krows, chan_caps, nv)
    drx = _delay_rx(cfg)
    launches = []
    for r in krows:
        s, e = (int(r['s']), int(r['e']))
        if e <= w0 or s >= w1 or nsm.is_delay_kernel(str(r['nm'] or ''), drx):
            continue
        launches.append((s, e, _chan(r['ctx'], r['dnm'])))
    launches.sort(key=lambda x: x[0])
    from collections import defaultdict
    per_t = defaultdict(dict)
    for t, mid, v in samples:
        per_t[int(t)][int(mid)] = int(v or 0)
    sorted_ts = sorted(per_t.keys())
    if len(sorted_ts) < 2:
        return None
    diffs = [sorted_ts[i] - sorted_ts[i - 1] for i in range(1, len(sorted_ts))]
    dt_ns = int(np.median(diffs)) if diffs else 5000
    if dt_ns <= 0:
        return None
    dt_s = dt_ns / 1000000000.0
    raw_t = []
    raw_r = []
    raw_w = []
    raw_R_bytes = raw_W_bytes = 0.0
    windows = []
    for t in sorted_ts:
        Rb = per_t[t].get(mid_r, 0) * scale
        Wb = per_t[t].get(mid_w, 0) * scale
        windows.append((t - dt_ns, t, Rb, Wb))
        if w0 <= t <= w1:
            raw_t.append((t - w0) / 1000.0)
            raw_r.append(Rb / dt_s / 1000000000.0)
            raw_w.append(Wb / dt_s / 1000000000.0)
            raw_R_bytes += Rb
            raw_W_bytes += Wb
    nL = len(launches)
    plR = [0.0] * nL
    plW = [0.0] * nL
    one_R = one_W = split_R = split_W = 0.0
    first = 0
    for ws, we, Rb, Wb in windows:
        if we <= w0 or ws >= w1 or (Rb == 0 and Wb == 0):
            continue
        while first < nL and launches[first][1] <= ws:
            first += 1
        if first >= nL:
            break
        ovs = []
        for li in range(first, nL):
            s, e, _ch = launches[li]
            if s >= we:
                break
            ov = min(we, e) - max(ws, s)
            if ov > 0:
                ovs.append((li, ov))
        tot = sum((o for _, o in ovs))
        if tot <= 0:
            continue
        for li, ov in ovs:
            f = ov / tot
            plR[li] += Rb * f
            plW[li] += Wb * f
        split_R += Rb
        split_W += Wb
        if len({launches[li][2] for li, _ in ovs}) == 1:
            one_R += Rb
            one_W += Wb
    seen = []
    for _s, _e, ch in launches:
        if ch not in seen:
            seen.append(ch)
    chan_list = [c for c in _DRAM_CHANNEL_ORDER if c in seen] + [c for c in seen if c not in _DRAM_CHANNEL_ORDER]
    events = []
    attr_R = attr_W = 0.0
    for li, (s, e, ch) in enumerate(launches):
        dur = e - s
        if dur <= 0:
            continue
        events.append((s, plR[li] / dur, plW[li] / dur, ch))
        events.append((e, -plR[li] / dur, -plW[li] / dur, ch))
        attr_R += plR[li]
        attr_W += plW[li]
    pc_t = []
    pc_in = {c: [] for c in chan_list}
    pc_out = {c: [] for c in chan_list}
    if events:
        events.sort(key=lambda ev: (ev[0], -(ev[1] + ev[2])))
        cur_in = {c: 0.0 for c in chan_list}
        cur_out = {c: 0.0 for c in chan_list}
        step = 10000
        nextt = events[0][0]
        i = 0
        n = len(events)
        while i < n:
            t = events[i][0]
            while nextt <= t:
                pc_t.append((nextt - w0) / 1000.0)
                for c in chan_list:
                    pc_in[c].append(cur_in[c])
                    pc_out[c].append(cur_out[c])
                nextt += step
            while i < n and events[i][0] == t:
                _, din, dout, ch = events[i]
                if ch in cur_in:
                    cur_in[ch] += din
                    cur_out[ch] += dout
                i += 1
    raw_t, raw_r, raw_w = _stride_lists([raw_t, raw_r, raw_w], max_points)
    pc_cols = [pc_t] + [pc_in[c] for c in chan_list] + [pc_out[c] for c in chan_list]
    pc_cols = _stride_lists(pc_cols, max_points)
    pc_t = pc_cols[0]
    for j, c in enumerate(chan_list):
        pc_in[c] = pc_cols[1 + j]
        pc_out[c] = pc_cols[1 + len(chan_list) + j]
    return {'dt_us': dt_ns / 1000.0, 'raw': {'t_us': raw_t, 'r_gbs': raw_r, 'w_gbs': raw_w}, 'per_channel': {'t_us': pc_t, 'channels': chan_list, 'in_gbs': pc_in, 'out_gbs': pc_out}, 'conservation': {'raw_read_mb': raw_R_bytes / 1000000.0, 'raw_write_mb': raw_W_bytes / 1000000.0, 'attr_read_mb': attr_R / 1000000.0, 'attr_write_mb': attr_W / 1000000.0}, 'split_confidence': {'read': _split_confidence(one_R, split_R), 'write': _split_confidence(one_W, split_W)}}
def _extract_pct_attribution(path: str, w0: int, w1: int, cfg: 'Config', chan_caps: Dict[str, float], metric_names: List[str], max_points: int=2000) -> Dict[str, Dict[str, Any]]:
    # irreducible cflow, using cdg fallback
    """Per-channel share attribution for one or more **intensive** GPU_METRICS
    ``[Throughput %]`` metrics over the workload work window ``[w0, w1]`` of one pass.

    A throughput % is not additive the way bytes are, so it is first turned
    into the *extensive, conserved* quantity it integrates to -- "engine-active
    time" = (pct/100) x window_duration -- which splits among the kernels
    overlapping each sample window by overlap fraction (exactly like DRAM
    bytes). Each launch's attributed active-time is then re-expressed as a flat
    % plateau over its lifetime (attributed_active_ns / duration_ns x 100) and
    stacked per channel, so the stack sums back to the device-wide % line.

    Returns ``{metric_name: {"raw": {...}, "per_channel": {...},
    "conservation": {...}}}`` for every requested metric present in the pass
    (silently skips metrics/passes it cannot read)."""
    out = {}
    if not metric_names:
        return out
    try:
        conn = nsm.open_db(path, nsys_bin=cfg.nsys_bin)
    except Exception:
        return out
    try:
        mrows = conn.execute('SELECT metricId, metricName FROM TARGET_INFO_GPU_METRICS').fetchall()
    except Exception:
        conn.close()
        return out
    name_to_id = {}
    for mid, mname in mrows:
        if mname in metric_names:
            name_to_id[str(mname)] = int(mid)
    if not name_to_id:
        conn.close()
        return out
    ids = sorted(set(name_to_id.values()))
    idlist = ','.join((str(i) for i in ids))
    samples = conn.execute(f'SELECT timestamp, metricId, value FROM GPU_METRICS WHERE metricId IN ({idlist}) ORDER BY timestamp').fetchall()
    if not samples:
        conn.close()
        return out
    # Same demangled-name vote as the DRAM attribution above.
    krows = _kernel_channel_rows(conn)
    nv = _nvtx_channel_of(conn)
    conn.close()
    _chan = _kernel_channel_fn(krows, chan_caps, nv)
    drx = _delay_rx(cfg)
    launches = []
    for r in krows:
        s, e = (int(r['s']), int(r['e']))
        if e <= w0 or s >= w1 or nsm.is_delay_kernel(str(r['nm'] or ''), drx):
            continue
        launches.append((s, e, _chan(r['ctx'], r['dnm'])))
    launches.sort(key=lambda x: x[0])
    nL = len(launches)
    if nL == 0:
        return out
    seen = []
    for _s, _e, ch in launches:
        if ch not in seen:
            seen.append(ch)
    chan_list = [c for c in _DRAM_CHANNEL_ORDER if c in seen] + [c for c in seen if c not in _DRAM_CHANNEL_ORDER]
    from collections import defaultdict
    per_t = defaultdict(dict)
    for t, mid, v in samples:
        per_t[int(t)][int(mid)] = float(v or 0.0)
    sorted_ts = sorted(per_t.keys())
    if len(sorted_ts) < 2:
        return out
    diffs = [sorted_ts[i] - sorted_ts[i - 1] for i in range(1, len(sorted_ts))]
    dt_ns = int(np.median(diffs)) if diffs else 5000
    if dt_ns <= 0:
        return out
    win_overlaps = []
    first = 0
    for t in sorted_ts:
        ws, we = (t - dt_ns, t)
        if we <= w0 or ws >= w1:
            continue
        while first < nL and launches[first][1] <= ws:
            first += 1
        if first >= nL:
            break
        ovs = []
        for li in range(first, nL):
            s, e, _ch = launches[li]
            if s >= we:
                break
            ov = min(we, e) - max(ws, s)
            if ov > 0:
                ovs.append((li, ov))
        tot = sum((o for _, o in ovs))
        if tot <= 0:
            continue
        win_overlaps.append((t, [(li, o / tot) for li, o in ovs]))
    dt_us = dt_ns / 1000.0
    for mname, mid in name_to_id.items():
        raw_t = []
        raw_pct = []
        raw_active_ns = 0.0
        for t in sorted_ts:
            if w0 <= t <= w1:
                pct = per_t[t].get(mid, 0.0)
                raw_t.append((t - w0) / 1000.0)
                raw_pct.append(pct)
                raw_active_ns += pct / 100.0 * dt_ns
        pl_active = [0.0] * nL
        for t, fracs in win_overlaps:
            active_ns = per_t[t].get(mid, 0.0) / 100.0 * dt_ns
            if active_ns <= 0:
                continue
            for li, f in fracs:
                pl_active[li] += active_ns * f
        events = []
        attr_active_ns = 0.0
        for li, (s, e, ch) in enumerate(launches):
            dur = e - s
            if dur <= 0:
                continue
            pct_plateau = 100.0 * pl_active[li] / dur
            events.append((s, pct_plateau, ch))
            events.append((e, -pct_plateau, ch))
            attr_active_ns += pl_active[li]
        pc_t = []
        pc_pct = {c: [] for c in chan_list}
        if events:
            events.sort(key=lambda ev: (ev[0], -ev[1]))
            cur = {c: 0.0 for c in chan_list}
            step = 10000
            nextt = events[0][0]
            i = 0
            n = len(events)
            while i < n:
                t = events[i][0]
                while nextt <= t:
                    pc_t.append((nextt - w0) / 1000.0)
                    for c in chan_list:
                        pc_pct[c].append(cur[c])
                    nextt += step
                while i < n and events[i][0] == t:
                    _, dpct, ch = events[i]
                    if ch in cur:
                        cur[ch] += dpct
                    i += 1
        raw_t, raw_pct = _stride_lists([raw_t, raw_pct], max_points)
        cols = [pc_t] + [pc_pct[c] for c in chan_list]
        cols = _stride_lists(cols, max_points)
        pc_t = cols[0]
        for j, c in enumerate(chan_list):
            pc_pct[c] = cols[1 + j]
        out[mname] = {'dt_us': dt_us, 'raw': {'t_us': raw_t, 'pct': raw_pct}, 'per_channel': {'t_us': pc_t, 'channels': chan_list, 'pct': pc_pct}, 'conservation': {'raw_active_us': raw_active_ns / 1000.0, 'attr_active_us': attr_active_ns / 1000.0}}
    return out
# The contention index used to be computed here, with its cut points inline.
# It thresholds a measurement into regimes, which is a policy rather than a
# reading, so it is no longer computed in this module -- which had left three
# tuned constants in a file that is supposed to contain none. The release
# screens for those values now, not just for their names.
def extract_timeseries(cfg: Config, load_points: List[LoadPoint], results: Optional[List['LoadPointResult']]=None, max_points: int=2500) -> Optional[Dict[str, Any]]:
    # irreducible cflow, using cdg fallback
    """Build a compact per-functional-unit utilization time-series for the
    **max sustainable** load point, for the dashboard's time-series tab.

    The selected load point is the highest cell count that still **meets its
    latency deadline** (``deadline_headroom >= 0``) -- i.e. the largest
    capacity one would actually operate at -- not merely the largest cell count
    captured. A cell count whose latency Pq exceeds the budget, or that has no
    latency-sweep coverage at all, is not a valid operating point to
    characterise here, so it is excluded. Falls back to the highest captured
    cell count when no deadline data is available (``results`` omitted or no
    load point has a known-passing deadline).

    Merges the [Throughput %] channels across all configured nsys passes
    (the 4 core passes + the optional pass5/pass6 SM-pipe passes; earliest
    pass wins on duplicates, exactly like :func:`analyze_nsys`), each rebased
    to *its own* workload work-window t=0. The kernel timeline (labeled) comes
    from the first usable pass. Because every pass is a deterministic re-run
    of the same NVTX-scoped workload slot, rebasing each pass to its own window
    start aligns them to within kernel-launch jitter -- the same assumption
    the analyzer already relies on when merging per-pass engine summaries.

    Returns ``None`` if no load point has a usable nsys capture.
    """
    lps = [lp for lp in load_points if lp.nsys_list()]
    if not lps:
        return
    def _cells(x: LoadPoint) -> int:
        return x.cells if x.cells is not None else (-1)
    eligible = lps
    if results:
        # "Meets its deadline" stated in measured terms: the tail is known,
        # a budget exists, and the tail fits inside it. Three measurements
        # and a comparison, with no derived margin in between.
        # Keyed by the whole load point: at one cell per point a cells-only
        # key marks every pattern sustainable as soon as any one of them is.
        ok = {L.load_point_key(r.cells, r.pattern) for r in results
              if r.latency_pq_us is not None and r.deadline_us
              and r.latency_pq_us <= r.deadline_us}
        sustainable = [lp for lp in lps
                       if L.load_point_key(_cells(lp), lp.pattern) in ok]
        if sustainable:
            eligible = sustainable
    lp = max(eligible, key=_cells)
    passes = lp.nsys_list()
    merged = {}
    kernels = []
    window_us = None
    chip = None
    n_kernels = 0
    ref_path = None
    ref_w0 = None
    ref_w1 = None
    dram_l2miss = None
    pass_windows = {}
    pacing = None
    for path in passes:
        try:
            conn = nsm.open_db(path, nsys_bin=cfg.nsys_bin)
        except Exception:
            continue
        kern_raw = nsm.get_kernel_intervals(conn, with_names=True,
                                            with_geometry=True)
        window = nsm.work_window(kern_raw, _delay_rx(cfg)) if cfg.trim_to_work_window else None
        kern = nsm.clip_kernels(kern_raw, window)
        merged_iv = nsm.merge_intervals(kern.starts, kern.ends)
        if window:
            w0, w1 = window
        elif kern.n:
            w0, w1 = kern.span
        else:
            conn.close()
            continue
        pass_windows[path] = (int(w0), int(w1))
        series = nsm.get_metric_series(conn, merged_intervals=merged_iv, start_ns=w0, end_ns=w1)
        if not kernels and kern.n:
            chip = nsm.get_chip_name(conn)
            window_us = (w1 - w0) / 1000.0
            n_kernels = kern.n
            ref_path, ref_w0, ref_w1 = (path, int(w0), int(w1))
            pacing = sg.pacing_marks(kern_raw.names, kern_raw.starts,
                                     kern_raw.ends, w0)
            names = kern.names if kern.names else [''] * kern.n
            ctas = kern.ctas if kern.ctas else [None] * kern.n
            thr = kern.threads if kern.threads else [None] * kern.n
            rpt = kern.regs if kern.regs else [None] * kern.n
            smem = kern.shmem if kern.shmem else [None] * kern.n
            n_sms = float(cfg.sm_count) if cfg.sm_count else None
            dev_limits = om.limits_from_config(cfg)
            role_rx = _delay_rx(cfg)
            for i in range(kern.n):
                k = {'name': names[i] or 'kernel',
                     't0_us': (int(kern.starts[i]) - w0) / 1000.0,
                     't1_us': (int(kern.ends[i]) - w0) / 1000.0,
                     'role': sg.kernel_role(names[i], role_rx)}
                # SM breadth: how much of the device this launch's grid can
                # cover at once, capped at the whole of it. A launch with more
                # CTAs than SMs still only reaches every SM once, so above 1
                # the figure stops being about breadth and starts being about
                # how many waves it takes -- which is a different question and
                # is not what the timeline is weighting bars by.
                if ctas[i]:
                    k['ctas'] = int(ctas[i])
                    if n_sms:
                        k['breadth'] = min(1.0, float(ctas[i]) / n_sms)
                # The other half of the same question. Breadth says the
                # launch reached every SM; this says how full each of those
                # SMs got and which budget stopped it getting fuller. The
                # shape fields are carried alongside the derived ones so a
                # reader can check the arithmetic without the capture.
                for key, val in (('threads', thr[i]), ('regs_per_thread', rpt[i]),
                                 ('shmem_bytes', smem[i])):
                    if val is not None:
                        k[key] = int(val)
                occ = om.occupancy(ctas[i], thr[i], rpt[i], smem[i], dev_limits)
                if occ:
                    k['occupancy'] = occ
                kernels.append(k)
        for logical, ms in series.items():
            if logical == 'l2_miss_gbps' and dram_l2miss is None and ms.values.size:
                # The second, independent DRAM estimate. Kept as its own block
                # rather than folded into `merged` (which is pct/ipc only) and
                # rather than into `dram_raw`: it is aggregate R+W with no
                # direction split to be had on this part, and it rides its own
                # pass's sample cadence, so it cannot share those time bases.
                l2_t, l2_v = _downsample(ms.timestamps, ms.values, max_points)
                dram_l2miss = {'name': ms.metric_name, 'pass': Path(path).name,
                               't_us': [(int(t) - w0) / 1000.0 for t in l2_t],
                               'gbs': [float(v) for v in l2_v]}
            if ms.kind not in ['pct', 'ipc']:
                continue
            if logical in merged:
                continue
            ts, vals = _downsample(ms.timestamps, ms.values, max_points)
            merged[logical] = {'name': ms.metric_name, 'pass': Path(path).name, 'kind': ms.kind, 't_us': [(int(t) - w0) / 1000.0 for t in ts], 'val': [float(v) for v in vals]}
        conn.close()
    if not merged and (not kernels):
        return None
    def _group(keys: List[str]) -> List[Dict[str, Any]]:
        out = []
        for k in keys:
            if k in merged:
                d = merged[k]
                out.append({'key': k, 'name': d['name'], 'pass': d['pass'], 't_us': d['t_us'], 'val': d['val']})
        return out
    compute = _group(_TS_COMPUTE_KEYS)
    memory = _group(_TS_MEMORY_KEYS)
    pipes = _group(_TS_PIPE_KEYS)
    ipc_blk = merged.get('sm_ipc_active')
    if ipc_blk and ipc_blk.get('t_us'):
        compute.append({'key': 'sm_ipc_active', 'name': 'SM Issue \u2014 IPC (active) [% of issue peak]', 'pass': ipc_blk['pass'], 't_us': ipc_blk['t_us'], 'val': [min(100.0, max(0.0, v) * 100.0) for v in ipc_blk['val']]})
    dr = merged.get('dram_read_pct')
    dw = merged.get('dram_write_pct')
    if dr and dw and (dr['pass'] == dw['pass']) and (len(dr['t_us']) == len(dw['t_us'])):
        total = [min(100.0, a + b) for a, b in zip(dr['val'], dw['val'])]
        memory.insert(0, {'key': 'dram_total_pct', 'name': 'DRAM R+W [Throughput %]', 'pass': dr['pass'], 't_us': dr['t_us'], 'val': total, 'emphasis': True})
    compute_units = _ncu_pipe_breakdown(lp, cfg)
    sm_caps = []
    alloc_cfg = cfg.sm_allocation or {}
    total_sms = alloc_cfg.get('total_sms') or cfg.sm_count
    if alloc_cfg.get('channels') and total_sms:
        for ch, a in alloc_cfg['channels'].items():
            if a:
                sm_caps.append({'channel': str(ch), 'alloc_sms': int(a), 'total_sms': int(total_sms), 'cap_pct': 100.0 * float(a) / float(total_sms)})
    chan_caps = {str(k).upper(): float(v) for k, v in (alloc_cfg.get('channels') or {}).items() if v}
    dram_raw = None
    dram_per_channel = None
    dram_conservation = None
    dram_split_confidence = None
    if ref_path is not None and ref_w0 is not None and (ref_w1 is not None):
        kch = _nsys_kernel_channels(ref_path, ref_w0, ref_w1, cfg, chan_caps, len(kernels))
        if kch:
            for i, k in enumerate(kernels):
                k['channel'] = kch[i]
        dram = _extract_dram_traffic(ref_path, ref_w0, ref_w1, cfg, chan_caps)
        if dram:
            if dram['raw']['t_us']:
                dram_raw = dram['raw']
            if dram['per_channel']['t_us'] and dram['per_channel']['channels']:
                dram_per_channel = dram['per_channel']
                dram_split_confidence = dram['split_confidence']
            dram_conservation = dram['conservation']
    path_by_name = {Path(p).name: p for p in passes}
    by_path = {}
    for grp in [compute, pipes]:
        for s in grp:
            if s.get('key') == 'sm_ipc_active':
                continue
            src = path_by_name.get(s.get('pass'))
            if src and src in pass_windows:
                by_path.setdefault(src, []).append((s['key'], s['name']))
    attr_by_key = {}
    for src, items in by_path.items():
        pw0, pw1 = pass_windows[src]
        res = _extract_pct_attribution(src, pw0, pw1, cfg, chan_caps, [nm for _k, nm in items])
        for key, nm in items:
            r = res.get(nm)
            if r and r['per_channel']['t_us'] and r['per_channel']['channels']:
                attr_by_key[key] = {'key': key, 'name': nm, **r}
    compute_attr = []
    for key in _TS_COMPUTE_KEYS + _TS_PIPE_KEYS:
        if key in attr_by_key:
            e = attr_by_key[key]
            e['group'] = 'pipe' if key in _TS_PIPE_KEYS else 'compute'
            compute_attr.append(e)
    # The grid is resolved here, on the same kernel list the dashboard draws,
    # so the boundaries a panel puts on its axis and the boundaries a
    # per-slot number was binned on are the same boundaries by construction.
    slot_grid = sg.resolve(kernels, lp.slot_budget_us or cfg.slot_budget_us,
                           window_us, cfg.tdd_pattern, marks=pacing)
    deadlines = _timeseries_deadlines(lp, results, kernels)
    return {'cells': lp.cells, **_pattern_field(lp.pattern), 'label': lp.label or cfg.label, 'channel': lp.channel, 'chip': chip, 'window_us': window_us, 'n_kernels': n_kernels, 'n_passes': len(passes), 'kernels': kernels, 'slot_grid': slot_grid, 'deadlines': deadlines, 'compute': compute, 'compute_units': compute_units, 'compute_attr': compute_attr, 'pipes': pipes, 'memory': memory, 'sm_caps': sm_caps, 'dram_raw': dram_raw, 'dram_l2miss_raw': dram_l2miss, 'dram_per_channel': dram_per_channel, 'dram_conservation': dram_conservation, 'dram_split_confidence': dram_split_confidence, 'pass_stretch': _stretched_passes(pass_windows)}


def _timeseries_deadlines(lp: 'LoadPoint',
                          results: Optional[List['LoadPointResult']],
                          kernels: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Each kernel channel's latency budget, from this load point's own sweep.

    Selecting the sweep row is the part that belongs here -- it needs the
    load-point identity and the in-memory results -- and the name matching is
    :func:`slot_grid.map_deadlines`, shared so a renderer rebuilding this from
    a stored report applies the same rule rather than a second copy of it.
    """
    if not results:
        return {}
    want = L.load_point_key(lp.cells if lp.cells is not None else -1,
                            lp.pattern)
    detail = {}
    for r in results:
        if L.load_point_key(r.cells, r.pattern) == want:
            detail = (r.deadline_detail or {}).get('channels') or {}
            break
    tokens = {str(k.get('channel')) for k in kernels if k.get('channel')}
    return sg.map_deadlines(tokens, detail)
def _power_timeseries(path: str, max_points: int=2000) -> Dict[str, Any]:
    """Compact power-vs-time series (rebased to t=0) for the slide/dashboard."""
    try:
        from ..capture import power_sampler
    except Exception:
        return {}
    try:
        cols = power_sampler.load_csv(path)
    except Exception:
        return {}
    t = cols.get('t_s') or []
    pw = cols.get('power_w') or []
    if not t or not pw:
        return {}
    t0 = t[0]
    t_us = [(x - t0) * 1000000.0 for x in t]
    clk = cols.get('sm_clock_mhz') or []
    if len(t_us) > max_points:
        ts_arr = np.asarray(t_us)
        pw_arr = np.asarray(pw)
        idx = np.linspace(0, len(t_us) - 1, max_points).astype(int)
        t_us = [float(ts_arr[i]) for i in idx]
        pw = [float(pw_arr[i]) for i in idx]
        if clk:
            clk_arr = np.asarray(clk)
            clk = [float(clk_arr[i]) for i in idx]
    out = {'t_us': t_us, 'power_w': [float(x) for x in pw]}
    if clk:
        out['sm_clock_mhz'] = [float(x) for x in clk]
    return out
def build_power_report(cfg: Config, results: List[LoadPointResult], load_points: List[LoadPoint]) -> Dict[str, Any]:
    """Top-level ``power`` block: per-cell stats, power-budget headroom, the
    fitted load-factor power model, and a power-vs-time series for the top
    sustainable load point. ``available`` is False when no load point carries
    power data (the deck then renders clearly-marked placeholders)."""
    per_cell = []
    points = []
    for r in results:
        if r.power_mean_w is None and r.power_p99_w is None:
                continue
        lf = r.load_factors or {}
        entry = {'cells': r.cells, **_pattern_field(r.pattern), 'label': r.label, 'channel': r.channel, 'power_mean_w': r.power_mean_w, 'power_p99_w': r.power_p99_w, 'power_max_w': r.power_max_w, 'sm_clock_mhz': r.sm_clock_mhz, 'load_factors': lf}
        per_cell.append(entry)
        points.append({'cells': r.cells, 'freq_mhz': r.sm_clock_mhz, 'power_mean_w': r.power_mean_w, 'power_p99_w': r.power_p99_w, 'compute': lf.get('compute'), 'dram': lf.get('dram'), 'tensor': lf.get('tensor')})
    if not per_cell:
        return {'available': False}
    block = {'available': True, 'budget_w': cfg.power_budget_w, 'sample_source': 'nvidia-smi/NVML', 'per_cell': per_cell}
    try:
        from . import power_model
        _, pq_label = parse_pct(cfg.deadline_percentile)
        model = power_model.build_model_block(points, freq_exponent=cfg.power_freq_exponent, tail_pq_label=pq_label)
        if model:
            block['model'] = model
    except Exception as e:
        block['model_error'] = str(e)
    ok = [r for r in results if r.power_mean_w is not None]
    # Load points whose latency tail is not known to miss its deadline: an
    # unmeasured tail is not evidence of a miss, so it stays in the pool.
    sustainable = [r for r in ok
                   if r.latency_pq_us is None or not r.deadline_us
                   or r.latency_pq_us <= r.deadline_us]
    pool = sustainable or ok
    if pool:
        top = max(pool, key=lambda r: r.cells or 0)
        key = L.load_point_key(top.cells, top.pattern)
        lp = next((p for p in load_points
                   if L.load_point_key(p.cells, p.pattern) == key and p.power_csv), None)
        if lp and lp.power_csv and os.path.exists(lp.power_csv):
                    ts = _power_timeseries(lp.power_csv)
                    if ts:
                        ts['cells'] = top.cells
                        ts.update(_pattern_field(top.pattern))
                        block['timeseries'] = ts
    return block
def build_report(cfg: Config, results: List[LoadPointResult], scaling: Dict[str, Any], timeseries: Optional[Dict[str, Any]]=None, power: Optional[Dict[str, Any]]=None) -> Dict[str, Any]:
    """Assemble the measurement document from one run's results.

    ``config.cardinality`` records how many cells the document covers, so a
    reader does not have to infer it from the length of ``load_points`` and can
    tell a genuine single-cell analysis from a sweep that lost its other
    points. It is what ``layers.SWEEP_ONLY`` is checked against: at cardinality
    1 those fields are legitimately absent rather than missing.
    """
    report = {'config': {'label': cfg.label, 'peak_dram_bw_gbps': cfg.peak_dram_bw_gbps, 'peak_dram_bw_source': cfg.peak_dram_bw_source, 'gpu_name': cfg.gpu_name, 'sm_count': cfg.sm_count, 'deadline_percentile': cfg.deadline_percentile, 'slot_budget_us': cfg.slot_budget_us, 'nvtx_range': cfg.nvtx_range, 'trim_to_work_window': cfg.trim_to_work_window, 'sm_allocation': cfg.sm_allocation, 'power_budget_w': cfg.power_budget_w, 'total_memory_bytes': cfg.total_memory_bytes, 'l2_cache_bytes': cfg.l2_cache_bytes, 'max_clock_mhz': cfg.max_clock_mhz, 'max_warps_per_sm': cfg.max_warps_per_sm, 'max_registers_per_sm': cfg.max_registers_per_sm, 'max_shmem_per_sm': cfg.max_shmem_per_sm, 'max_blocks_per_sm': cfg.max_blocks_per_sm, 'threads_per_warp': cfg.threads_per_warp, 'requested_clock_mhz': cfg.requested_clock_mhz, 'reference_lines': cfg.reference_lines or {}, 'cardinality': len(results), 'load_axis': cfg.load_axis, 'workload': cfg.workload, 'workload_description': cfg.workload_description}, 'load_points': [r.to_dict() for r in results], 'scaling': scaling}
    # Only off the default, like the workload fields' values: the dashboards
    # fade these kernels, and read the default set when the key is absent.
    if cfg.infra_kernel_patterns is not None:
        report['config']['infra_kernel_patterns'] = list(cfg.infra_kernel_patterns)
    if timeseries is not None:
        report['timeseries'] = timeseries
    if power is not None:
        report['power'] = power
    parity_cells = [{'cells': r.cells, **_pattern_field(r.pattern), 'channel': r.channel, **r.stall_parity} for r in results if getattr(r, 'stall_parity', None) and r.stall_parity.get('available')]
    if parity_cells:
        report['stall_parity'] = {'available': True, 'per_cell': parity_cells}
    # Read on every run, so the prose a dashboard prints tracks the profiler
    # instead of tracking whoever last edited the chart module. Unconditional
    # rather than gated on there being stall data to describe: a document
    # that records which toolkit analyzed it is worth having either way, and
    # the block states its own absence when the host has no NCU to ask.
    from . import stall_reference
    report['stall_reference'] = stall_reference.extract()
    return report
def write_json(report: Dict[str, Any], path: str) -> None:
    with open(path, 'w') as f:
        json.dump(report, f, indent=2, default=_json_default)
def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)
#: Columns a caller with a richer document can add to the summary table, as
#: ``(head, field, width, scale)``. Empty here: this module computes the
#: decomposition and prints it, and a document may carry more than it
#: computes.
#:
#: A registry rather than a fixed list with blanks in it, because a column
#: printed as '-' on every row says "measured, came out empty" -- which is
#: the one thing an absent field does not mean -- and a registry rather than
#: an import, because whoever has the extra fields is by definition on the
#: other side of a boundary this module may not cross. Append at import time;
#: the entries appear in the order they were registered.
SUMMARY_EXTRA_COLS: List[Tuple[str, str, int, float]] = []

#: Callables run after the table, as ``fn(report, load_points)``. Same
#: arrangement and the same reason: a per-load-point line that only a richer
#: document can fill is registered by whoever can fill it.
SUMMARY_EPILOGUE: List[Any] = []


def print_summary(report: Dict[str, Any]) -> None:
    """Print the human summary for a document.

    Shows what the document has: the measured decomposition always, and any
    further per-load-point column when one is there.
    """
    cfg = report.get('config') or {}
    results = report.get('load_points') or []
    scaling = report.get('scaling') or {}
    print(f"\n=== GPU Utilization: {cfg.get('label')} ===")
    # Column head follows the axis: "cells" is a claim about the workload, and
    # a config sweep would be asserting cell counts it never varied.
    _axis = L.load_axis(report)
    _col = _axis.get('unit') or 'config'
    if L.is_multi_pattern(report):
        # The pattern leads the column head because it now leads every tag in
        # it: on a multi-pattern run the cell count alone names no row.
        _col = f"{_axis.get('pattern_unit') or 'pattern'}/{_col}"
    # Wide enough for the widest tag: an RU tag is a pattern name, not a
    # two-digit cell count, and a table whose first column overflows its head
    # is unreadable in exactly the runs this axis exists to describe.
    _tags = [L.load_point_tag(report, r) for r in results]
    _w = max([5, len(_col)] + [len(t) for t in _tags])
    hdr = (f"{_col:>{_w}} {'chan':>8} {'D':>6} {'S':>6} {'O':>6} {'U=DxS':>6}"
           + ''.join(f' {head:>{width}}'
                     for head, _f, width, _s in SUMMARY_EXTRA_COLS))
    print(hdr)
    print('-' * len(hdr))

    def p(x, scale=1.0):
        if isinstance(x, (int, float)) and not isinstance(x, bool) and not (
                isinstance(x, float) and math.isnan(x)):
            return f'{x * scale:.1f}'
        return '-'

    def cell(r, field, width, scale):
        val = r.get(field)
        text = (p(val, scale) if scale
                else str(val if val is not None else '-'))
        return f' {text:>{width}}'

    for r in results:
        print(f"{L.load_point_tag(report, r):>{_w}} "
              f"{str(r.get('channel') or '-')[:8]:>8} "
              f"{p(r.get('D'), 100):>6} {p(r.get('S'), 100):>6} "
              f"{p(r.get('O'), 100):>6} {p(r.get('U_eff'), 100):>6}"
              + ''.join(cell(r, f, w, s) for _h, f, w, s in SUMMARY_EXTRA_COLS))
    print()
    cliff = scaling.get('cliff_cells')
    if cliff is not None:
        _name = L.load_point_name(report, cliff)
        _lead = (f'Cliff at ~{_name}' if L.is_ordinal_axis(report)
                 else f'Least deadline margin at {_name}')
        print(f"{_lead}: {scaling.get('cliff_reason')}")
    if scaling.get('not_applicable'):
        print(f"  no load scaling fitted: {scaling['not_applicable']}")
    for ek, ed in (scaling.get('engines') or {}).items():
        a = ed.get('alpha')
        if a is not None:
            print(f'  scaling {ek}: SOL ~ {_col}^{a:.2f}')
    la = scaling.get('latency_alpha')
    if la is not None:
        print(f'  scaling latency: Pq ~ {_col}^{la:.2f}')
    if any(r.get('power_mean_w') is not None for r in results):
        print('  power (mean / P-tail W):')
        for r in results:
            if r.get('power_mean_w') is None:
                continue
            print(f"    {L.load_point_tag(report, r):>4}: "
                  f"mean {r['power_mean_w']:.0f} W  "
                  f"tail {r.get('power_p99_w') or float('nan'):.0f} W  "
                  f"clock {r.get('sm_clock_mhz') or float('nan'):.0f} MHz")
    print()
    for line in SUMMARY_EPILOGUE:
        line(report, results)
def resolve_device_constants(cfg: Config, load_points: List[LoadPoint]) -> None:
    """Fill GPU constants (peak DRAM BW, SM count, name) from the captures.

    An explicit ``cfg.peak_dram_bw_gbps`` / ``cfg.sm_count`` / ``cfg.gpu_name``
    is treated as an override and kept. Everything else is read from the nsys
    SQLite (``TARGET_INFO_GPU``) and ncu reports (details page) so we don't rely
    on a hard-coded value. Safe to call even if device_info is unavailable.
    """
    if not cfg.auto_device_info:
        return
    try:
        from . import device_info as di
    except Exception:
        return None
    nsys_paths = []
    ncu_paths = []
    for lp in load_points:
        nsys_paths.extend((p for p in lp.nsys_list() if p))
        ncu_paths.extend((p for p in lp.ncu or [] if p))
    if not nsys_paths and (not ncu_paths):
            return
    overrides = {'peak_dram_bw_gbps': cfg.peak_dram_bw_gbps, 'sm_count': cfg.sm_count, 'gpu_name': cfg.gpu_name}
    try:
        dev = di.resolve_device_info(nsys_paths, ncu_paths, ncu_bin=cfg.ncu_bin, overrides=overrides)
    except Exception:
        return None
    src = dev.get('_source', {})
    if cfg.peak_dram_bw_gbps is None and dev.get('peak_dram_bw_gbps'):
            cfg.peak_dram_bw_gbps = float(dev['peak_dram_bw_gbps'])
    cfg.peak_dram_bw_source = src.get('peak_dram_bw_gbps', 'config' if overrides['peak_dram_bw_gbps'] else None)
    if cfg.sm_count is None and dev.get('sm_count'):
            cfg.sm_count = int(dev['sm_count'])
    if cfg.gpu_name is None and dev.get('gpu_name'):
            cfg.gpu_name = str(dev['gpu_name'])
    for _key in ('total_memory_bytes', 'l2_cache_bytes', 'max_clock_mhz',
                 'max_warps_per_sm', 'max_registers_per_sm',
                 'max_shmem_per_sm', 'max_blocks_per_sm', 'threads_per_warp'):
        if getattr(cfg, _key, None) is None and dev.get(_key):
            setattr(cfg, _key, dev[_key])
    print(f'[device] gpu={cfg.gpu_name} sm_count={cfg.sm_count} peak_dram_bw_gbps={cfg.peak_dram_bw_gbps} (peak source: {cfg.peak_dram_bw_source})', flush=True)
class NcuUnavailable(RuntimeError):
    """The load points name Nsight Compute reports and no ``ncu`` can open them."""


def require_ncu(cfg: Config, load_points: List[LoadPoint]) -> None:
    """Raise :class:`NcuUnavailable` before any work if a ``.ncu-rep`` cannot be read.

    A ``.ncu-rep`` is opened by running ``ncu --import``. Without the binary
    that fails as a bare FileNotFoundError, several minutes into the analysis
    and after the nsys passes are already read. CSV exports need no binary.
    """
    reps = [p for lp in load_points for p in (lp.ncu or [])
            if p and str(p).lower().endswith('.ncu-rep')]
    if not reps or shutil.which(cfg.ncu_bin) or Path(cfg.ncu_bin).is_file():
        return
    raise NcuUnavailable(
        f'{len(reps)} Nsight Compute report(s) to read (e.g. {reps[0]}), but '
        f'{cfg.ncu_bin!r} is not on PATH. Put Nsight Compute on PATH (it is '
        f'usually /usr/local/cuda/bin/ncu), or set ncu_bin in the manifest to '
        f'its full path.')


def compose(cfg: Config, load_points: List[LoadPoint]) -> Dict[str, Any]:
    """Analyze every cell and assemble one measurement document.

    A map and a reduce, in that order. The map is :func:`analyze_cell` over the
    load points, each independent of the others. The reduce is everything that
    can only be said about a *set* of cells:

    * :func:`compute_scaling` -- the per-engine exponents and the cliff, from
      how the measurements move with cell count.
    * :func:`extract_timeseries` -- a timeline for one chosen load point, and
      the choice ("the largest that still meets its deadline") is a comparison
      across cells.
    * :func:`build_power_report` -- the per-cell table and the fitted power
      model, which needs several operating points to fit.

    :func:`resolve_device_constants` is here too, not in the map. The device is
    shared by every cell, so resolving it once is a property of the run rather
    than of any one cell, and resolving it per cell would re-read the same
    captures N times and print the banner N times.

    With one load point this is not a special case: the map runs once and the
    reduce degrades on its own terms -- no exponent can be fitted from one
    point, so ``scaling.engines[].alpha`` is absent, while the timeline and the
    power table are simply about that cell. ``layers.SWEEP_ONLY`` and
    ``layers.SWEEP_DEGRADED`` name which fields those are.
    """
    require_ncu(cfg, load_points)
    resolve_device_constants(cfg, load_points)
    sweep = load_sweep_json(cfg.sweep_json) if cfg.sweep_json else None
    results = [analyze_cell(lp, cfg, sweep) for lp in load_points]
    return build_report(cfg, results,
                        compute_scaling(results, cfg),
                        extract_timeseries(cfg, load_points, results),
                        build_power_report(cfg, results, load_points))


def run(cfg: Config, load_points: List[LoadPoint]) -> Tuple[List[LoadPointResult], Dict[str, Any]]:
    """The map and the scaling fit, without assembling a document.

    Retained for callers that want the ``LoadPointResult`` objects rather than
    the JSON. :func:`compose` is the entry point for everything else.
    """
    require_ncu(cfg, load_points)
    resolve_device_constants(cfg, load_points)
    sweep = load_sweep_json(cfg.sweep_json) if cfg.sweep_json else None
    results = [analyze_cell(lp, cfg, sweep) for lp in load_points]
    scaling = compute_scaling(results, cfg)
    return (results, scaling)
# The analysis CLI lives in run_measure.py. Running an analysis and writing
# its output is orchestration, not measurement, and keeping it out of here is
# what lets this module stay a library with no entry point of its own. Run
# `python3 -m gpu_perf_profile.measure.run_measure --help` for what used to be `main()` here; every
# flag carried over.