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

"""Validate the metric-dependent measurement code against a real GPU.

Everything the FLOP-rate, SOL-hierarchy and clock-verification code does was
developed against on-disk captures and synthetic metric mappings, on a host with
no GPU and no ncu. Three things therefore cannot have been checked, and all
three are load-bearing:

  1. The 17 metric names now requested on *every* ncu driver have never been
     resolved against a chip. ncu turns out to warn and skip a counter the
     device does not implement rather than failing the launch (checked on the
     wrap path against ncu 2026.2.0: an unimplemented name was dropped and the
     capture exited 0), so a wrong name costs one silently absent metric rather
     than the whole sweep -- but silently absent is precisely what phase 1
     exists to prevent.

  2. Counter *units*. The analyzer reads raw report columns and treats the SASS
     op counters as bare instruction counts. If ncu reports them scaled --
     "Kinst", "Minst" -- every derived FLOP/s is wrong by 10^3 or 10^6, and no
     amount of offline testing can reveal it. Phase 2 settles this by dumping
     the unit row.

  3. Whether the curated SOL child list is complete for this chip. A parent
     well above every child means a missing sub-throughput, which is a silent
     hole in the hierarchy.

Phases are ordered by cost. Phase 1 needs no workload and takes seconds; run it
first, because if it fails there is no point capturing anything. Phase 2 needs
one trivial kernel. Phase 3 needs a real sweep.

Read-only with respect to the repository: results go to --out-dir (default
/tmp/hw_validation). Nothing here changes a clock, and the nvidia-smi calls are
all queries.

Usage
-----
    python3 -m gpu_perf_profile.capture.validate_on_hardware --phase 1
    python3 -m gpu_perf_profile.capture.validate_on_hardware --phase 2
    python3 -m gpu_perf_profile.capture.validate_on_hardware --phase 3 --report <measurement_LABEL.json>
    python3 -m gpu_perf_profile.capture.validate_on_hardware --phase all
"""
from __future__ import annotations
if not __package__:
    raise SystemExit('run this as a module, from the tool directory: '
                     'PYTHONPATH=.. python3 -m gpu_perf_profile.capture.validate_on_hardware')

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .. import _layout  # noqa: E402
from ..measure import compute_metrics as cm  # noqa: E402

OUT_DIR = Path('/tmp/hw_validation')


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _run(cmd: List[str], timeout: int = 180) -> Tuple[int, str, str]:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout, p.stderr
    except FileNotFoundError:
        return 127, '', f'{cmd[0]}: not found'
    except subprocess.TimeoutExpired:
        return 124, '', f'{cmd[0]}: timed out after {timeout}s'


def _hdr(title: str) -> None:
    print()
    print('=' * 74)
    print(title)
    print('=' * 74)


def _status(ok: Optional[bool], msg: str) -> None:
    tag = 'OK     ' if ok else ('FAIL   ' if ok is False else 'UNKNOWN')
    print(f'  {tag} {msg}')


# ---------------------------------------------------------------------------
# phase 1: metric-name resolution and device constants (no workload)
# ---------------------------------------------------------------------------

def query_metrics(ncu_bin: str) -> Tuple[Optional[set], str]:
    """Every metric name this ncu/chip pair implements."""
    rc, out, err = _run([ncu_bin, '--query-metrics'], timeout=300)
    if rc != 0:
        return None, err.strip() or out.strip() or f'exit {rc}'
    names = set()
    for line in out.splitlines():
        line = line.strip()
        if not line or line.startswith('---') or line.lower().startswith('metric name'):
            continue
        # Format is "<name>   <description>"; the name is the first token.
        names.add(line.split()[0])
    if not names:
        return None, 'query-metrics returned no parseable names'
    return names, ''


def _base(name: str) -> str:
    """Counter name without its rollup/suffix, e.g. foo.avg.pct... -> foo."""
    return str(name).split('.')[0]


def check_metric_names(available: set) -> Dict[str, Any]:
    """Resolve each requested metric against what the chip implements.

    Two questions, and they have different consequences:

    *exact*  -- is the string we put on the ncu command line implemented? A no
                here fails the launch, so this gates whether captures can run
                at all.
    *variant* -- if not exact, does a name the *parser* would still accept
                exist? The analyzer tolerates ``sm__``/``smsp__`` on the SASS
                counters and ``elapsed``/``active`` on the throughputs, so a
                near-miss is a one-line fix to the request list rather than a
                lost metric.
    """
    # ncu --query-metrics lists base counter names; submetrics like `.sum` are
    # rollups of them and are not listed separately. Compare on the base.
    avail_base = {_base(n) for n in available}
    rows = []
    for m in cm.REQUIRED_METRICS:
        b = _base(m)
        exact = b in avail_base
        variant = None
        if not exact:
            if b.startswith('smsp__sass_thread_inst_executed_op_'):
                alt = b.replace('smsp__', 'sm__', 1)
                if alt in avail_base:
                    variant = alt
            elif b.startswith('sm__sass_thread_inst_executed_op_'):
                alt = b.replace('sm__', 'smsp__', 1)
                if alt in avail_base:
                    variant = alt
            if variant is None:
                # last resort: any implemented counter sharing the tail
                tail = b.split('__', 1)[-1]
                cands = sorted(n for n in avail_base if n.split('__', 1)[-1] == tail)
                variant = cands[0] if cands else None
        rows.append({'requested': m, 'base': b, 'exact': exact,
                     'variant': variant})
    missing = [r for r in rows if not r['exact']]
    fixable = [r for r in missing if r['variant']]
    unavailable = [r for r in missing if not r['variant']]
    return {'rows': rows, 'n': len(rows), 'n_exact': len(rows) - len(missing),
            'missing': missing, 'fixable': fixable, 'unavailable': unavailable,
            'launch_safe': not missing}


def check_sol_children(available: set) -> Dict[str, Any]:
    """Which curated SOL nodes/children this chip actually implements.

    A child the chip does not have is not an error -- the rollup already treats
    an absent child as absent. It is reported so a large
    parent_minus_children_max in phase 3 can be attributed to a chip that lacks
    the pipe rather than to a gap in the curated list.

    Note the question this answers: whether the *chip implements* the counter.
    That is necessary but not sufficient for the child to appear in a report --
    the SOL percentages come from ``--set full`` rather than from the requested
    metric list, so a counter the chip has can still be missing from the export.
    Only phase 3, reading a real report, can settle that.
    """
    avail_base = {_base(n) for n in available}

    def counters(patterns: Tuple[str, ...]) -> List[str]:
        """Literal counter name(s) a SOL entry can match.

        The patterns are regexes, one per rollup denominator, and the counter
        names in each are an alternation because a pipe is spelled differently
        across architectures (the fp16 leaf is a dedicated pipe on some chips
        and an FMA subtype on others). Every alternative is recovered, not just
        the first, or a chip that implements only the second spelling reads as
        unimplemented. The denominator does not affect which counters exist, so
        only the first pattern needs to be read.
        """
        if not patterns:
            return []
        lit = re.sub(r'\\(.)', r'\1', patterns[0])
        m = re.match(r'\^\(\?:([a-z0-9_|]+)\)', lit)
        if m:
            return m.group(1).split('|')
        m = re.match(r'\^([a-z0-9_]+)', lit)
        return [m.group(1)] if m else []

    def entry(patterns: Tuple[str, ...]) -> Dict[str, Any]:
        names = counters(patterns)
        hit = next((n for n in names if n in avail_base), None)
        return {'counter': hit or (names[0] if names else None),
                'alternatives': names,
                'implemented': bool(hit) if names else None}

    out: Dict[str, Any] = {'nodes': {}, 'leaves': {}}
    for key, spec in cm.SOL_TREE.items():
        out['nodes'][key] = entry(spec['metric'])
    for key, (label, patterns) in cm.SOL_LEAVES.items():
        out['leaves'][key] = dict(entry(patterns), label=label)
    out['n_leaves_implemented'] = sum(1 for v in out['leaves'].values() if v['implemented'])
    out['n_leaves'] = len(out['leaves'])
    return out


def check_clocks(requested_mhz: float = 1610.0) -> Dict[str, Any]:
    """Supported SM clock points, to settle the 1610 -> 1605 snap diagnosis.

    The 22-cell capture asked for 1610 MHz and never exceeded 1605. The
    clock_metrics reading is that the requested point was not selectable and the
    clock settled on a neighbour. That is inferred from the shape of the
    distribution; the supported-clock list proves or refutes it outright.
    """
    rc, out, err = _run(['nvidia-smi', '--query-supported-clocks=gr',
                         '--format=csv,noheader,nounits'])
    res: Dict[str, Any] = {'available': rc == 0, 'error': None if rc == 0 else (err.strip() or f'exit {rc}'),
                           'requested_mhz': requested_mhz}
    if rc != 0:
        return res
    pts = sorted({int(v) for v in re.findall(r'\d+', out)})
    res['n_points'] = len(pts)
    res['requested_is_selectable'] = int(requested_mhz) in pts
    below = [p for p in pts if p <= requested_mhz]
    above = [p for p in pts if p >= requested_mhz]
    res['nearest_below'] = below[-1] if below else None
    res['nearest_above'] = above[0] if above else None
    res['observed_max_mhz'] = 1605
    res['snap_confirmed'] = (not res['requested_is_selectable']
                             and res['nearest_below'] == 1605)
    return res


def check_device_constants() -> Dict[str, Any]:
    """nvidia-smi's view of the constants device_info derives from captures."""
    rc, out, err = _run(['nvidia-smi',
                         '--query-gpu=name,memory.total,clocks.max.sm,clocks.max.mem',
                         '--format=csv,noheader,nounits'])
    if rc != 0:
        return {'available': False, 'error': err.strip() or f'exit {rc}'}
    parts = [p.strip() for p in out.strip().splitlines()[0].split(',')]
    res: Dict[str, Any] = {'available': True, 'name': parts[0]}
    for key, idx in (('memory_total_mib', 1), ('max_sm_clock_mhz', 2), ('max_mem_clock_mhz', 3)):
        try:
            res[key] = float(parts[idx])
        except (IndexError, ValueError):
            res[key] = None
    if res.get('memory_total_mib'):
        res['memory_total_bytes'] = int(res['memory_total_mib'] * 1024 * 1024)
    return res


def phase1(ncu_bin: str, out_dir: Path, report: Optional[Path] = None) -> Dict[str, Any]:
    _hdr('PHASE 1  metric-name resolution and device constants (no workload)')
    res: Dict[str, Any] = {}

    print('\n[1.1] ncu --query-metrics: are the requested names implemented?')
    available, err = query_metrics(ncu_bin)
    if available is None:
        _status(None, f'could not query metrics: {err}')
        res['metric_names'] = {'available': False, 'error': err}
    else:
        print(f'         chip implements {len(available)} metric names')
        chk = check_metric_names(available)
        res['metric_names'] = chk
        _status(chk['launch_safe'],
                f"{chk['n_exact']}/{chk['n']} requested metrics implemented"
                + ('' if chk['launch_safe'] else '  <-- ncu WILL FAIL THE LAUNCH'))
        for r in chk['missing']:
            fix = f"use {r['variant']}" if r['variant'] else 'NOT IMPLEMENTED on this chip'
            print(f"           - {r['requested']}\n               -> {fix}")
        if chk['missing']:
            print('\n         Remedy: set ncu.extra_metrics in the experiment JSON to the')
            print('         corrected list, or [] to disable, then re-run phase 1.')
            corrected = [(r['variant'] + m[len(r['base']):]) if r['variant'] else None
                         for r, m in ((r, r['requested']) for r in chk['rows'])]
            res['metric_names']['corrected_list'] = [c for c in corrected if c]

        print('\n[1.2] SOL hierarchy: which curated children exist on this chip?')
        sol = check_sol_children(available)
        res['sol'] = sol
        _status(True, f"{sol['n_leaves_implemented']}/{sol['n_leaves']} curated SOL children implemented")
        absent = [f"{k} ({v['counter']})" for k, v in sol['leaves'].items() if not v['implemented']]
        if absent:
            print(f"           not on this chip: {', '.join(absent)}")
            print('           (expected for some pipes; explains an absent child in phase 3)')

    print('\n[1.3] supported SM clocks: is 1610 MHz actually selectable?')
    clk = check_clocks()
    res['clocks'] = clk
    if not clk['available']:
        _status(None, f"could not query supported clocks: {clk['error']}")
    else:
        print(f"         {clk['n_points']} selectable points; "
              f"nearest to 1610: below={clk['nearest_below']} above={clk['nearest_above']}")
        if clk['snap_confirmed']:
            _status(True, 'snap diagnosis CONFIRMED: 1610 is not selectable and the '
                          'nearest point below is 1605, the observed ceiling')
        elif clk['requested_is_selectable']:
            _status(False, '1610 IS selectable, so the run was capped below an '
                           'available point -- re-read as capping, not snapping')
        else:
            _status(None, f"1610 not selectable but nearest below is "
                          f"{clk['nearest_below']}, not the observed 1605")

    print('\n[1.4] device constants vs what device_info derives from captures')
    dev = check_device_constants()
    res['device'] = dev
    if not dev.get('available'):
        _status(None, f"nvidia-smi unavailable: {dev.get('error')}")
    else:
        print(f"         {dev['name']}  vram={dev.get('memory_total_mib')} MiB  "
              f"max_sm_clock={dev.get('max_sm_clock_mhz')} MHz")
    if report is not None and report.exists():
        res['device_crosscheck'] = crosscheck_device(dev, report)
    else:
        print('         (pass --report to cross-check against a measurement)')
    return res


#: Device constants device_info resolves from captures, with the report field
#: and the nvidia-smi field to compare it against. sm_count has no direct
#: nvidia-smi query, so it is checked for plausibility instead.
_DEV_FIELDS = (
    ('total_memory_bytes', 'memory_total_bytes', 1 << 20, 'MiB'),
    ('max_clock_mhz', 'max_sm_clock_mhz', 1, 'MHz'),
)


def crosscheck_device(dev: Dict[str, Any], report: Path) -> Dict[str, Any]:
    """Compare capture-derived device constants against nvidia-smi.

    Motivated by a real gap: on a 22-load-point report every one of
    ``total_memory_bytes``, ``l2_cache_bytes``, ``max_clock_mhz`` and
    ``max_warps_per_sm`` came back ``None``, because the nsys ``TARGET_INFO_GPU``
    extraction that fills them does not fire on every capture shape. Nothing
    downstream fails loudly when they are missing -- the memory axis just
    degrades to megabytes with no device fraction, and the clock check loses its
    ``fraction_of_device_max`` -- so the absence has to be checked for
    explicitly.
    """
    cfg = json.loads(report.read_text()).get('config') or {}
    out: Dict[str, Any] = {'report': str(report), 'fields': {}, 'missing': [],
                           'mismatched': []}
    print(f'\n         report: {report.name}')
    for rk, dk, scale, unit in _DEV_FIELDS:
        rv, dv = cfg.get(rk), dev.get(dk)
        entry = {'report': rv, 'nvidia_smi': dv}
        if rv is None:
            out['missing'].append(rk)
            entry['status'] = 'missing_from_report'
            print(f'         {rk:<22} report=None  nvidia-smi={dv}  <-- NOT DERIVED')
        elif dv is None:
            entry['status'] = 'no_reference'
            print(f'         {rk:<22} report={rv}  (no nvidia-smi reference)')
        else:
            rel = abs(float(rv) - float(dv)) / float(dv) if float(dv) else None
            entry['rel_error'] = rel
            ok = rel is not None and rel < 0.02
            if not ok:
                out['mismatched'].append(rk)
            entry['status'] = 'ok' if ok else 'mismatch'
            print(f'         {rk:<22} report={rv} vs nvidia-smi={dv} '
                  f'({"ok" if ok else "MISMATCH"})')
        out['fields'][rk] = entry

    for rk in ('l2_cache_bytes', 'max_warps_per_sm'):
        if cfg.get(rk) is None:
            out['missing'].append(rk)
            print(f'         {rk:<22} report=None  <-- NOT DERIVED')

    # sm_count deliberately gets no spec-sheet comparison. nsys reports the SM
    # count the *captured process* saw, and under MPS with an active-thread
    # percentage that is legitimately below the physical count -- the ULPIA run
    # reports 48 on an RTX 5080 whose sm_allocation caps PDSCH at 48. Comparing
    # against 84 would flag a correct partitioned run as broken, so only the
    # internal consistency between sm_count and sm_allocation is checked.
    smc = cfg.get('sm_count')
    alloc = cfg.get('sm_allocation') or {}
    chans = (alloc.get('channels') or {}) if isinstance(alloc, dict) else {}
    out['sm_count'] = smc
    out['sm_alloc_max'] = max(chans.values()) if chans else None
    if smc:
        note = ''
        if out['sm_alloc_max']:
            note = (f"; largest sm_allocation channel asks for "
                    f"{out['sm_alloc_max']}")
        print(f'         sm_count               report={smc}  (as seen by the '
              f'captured process{note})')
        if out['sm_alloc_max'] and out['sm_alloc_max'] > smc:
            out['mismatched'].append('sm_count')
            _status(False, f"sm_allocation asks for {out['sm_alloc_max']} SMs but "
                           f"the process only sees {smc} -- the allocation cannot "
                           f"be honoured and occupancy is computed against a "
                           f"denominator the run never had")
        else:
            print(f'         (no spec-sheet check: under MPS a partitioned run '
                  f'legitimately sees fewer SMs than the SKU has)')
    if out['missing']:
        _status(False, f"{len(out['missing'])} device constant(s) not derived from "
                       f"the captures: {', '.join(out['missing'])}")
    elif not out['mismatched']:
        _status(True, 'device constants present and consistent with nvidia-smi')
    return out


# ---------------------------------------------------------------------------
# phase 2: units and non-zero-ness on one trivial kernel
# ---------------------------------------------------------------------------

_PROBE_CU = r'''
#include <cuda_fp16.h>
extern "C" __global__ void probe(float* fo, double* dof, __half* ho, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float f = fo[i]; double d = dof[i]; __half2 h = __halves2half2(ho[i], ho[i]);
  #pragma unroll 1
  for (int k = 0; k < 64; ++k) {
    f = fmaf(f, 1.000001f, 0.5f);          // ffma
    f = f * 1.0001f + 0.25f;               // fmul + fadd
    d = fma(d, 1.000001, 0.5);             // dfma
    h = __hfma2(h, h, h);                  // hfma2 (packed)
  }
  if (i < n) { fo[i] = f; dof[i] = d; ho[i] = __low2half(h); }
}
'''

_PROBE_MAIN = r'''
#include <cuda_fp16.h>
#include <cstdio>
extern "C" __global__ void probe(float*, double*, __half*, int);
int main() {
  int n = 1 << 16; float* f; double* d; __half* h;
  cudaMalloc(&f, n * sizeof(float)); cudaMalloc(&d, n * sizeof(double));
  cudaMalloc(&h, n * sizeof(__half));
  cudaMemset(f, 0, n * sizeof(float)); cudaMemset(d, 0, n * sizeof(double));
  cudaMemset(h, 0, n * sizeof(__half));
  probe<<<n / 256, 256>>>(f, d, h, n);
  cudaDeviceSynchronize();
  printf("probe done: %s\n", cudaGetErrorString(cudaGetLastError()));
  return 0;
}
'''


def build_probe(out_dir: Path) -> Tuple[Optional[Path], str]:
    """Compile a kernel with known FP32/FP64/FP16 instruction mix.

    A purpose-built kernel is used rather than the real workload because the
    point is to read the *units* off the report and confirm each counter moves.
    A kernel whose instruction mix is known by construction also gives a weak
    check on the weighting: it issues ffma, fmul, fadd, dfma and hfma2 in a
    fixed ratio per loop iteration, so fp32 flops should exceed fp64, and the
    packed fp16 figure should be exactly twice the unpacked one.
    """
    nvcc = shutil.which('nvcc')
    if not nvcc:
        return None, 'nvcc not found; skip phase 2 or point --nvcc at it'
    src = out_dir / 'probe.cu'
    src.write_text(_PROBE_CU + _PROBE_MAIN)
    exe = out_dir / 'probe'
    rc, out, err = _run([nvcc, '-O2', '-arch=native', '-o', str(exe), str(src)], timeout=300)
    if rc != 0:
        rc, out, err = _run([nvcc, '-O2', '-o', str(exe), str(src)], timeout=300)
    if rc != 0:
        return None, f'nvcc failed: {err.strip()[:400]}'
    return exe, ''


def _parse_raw_metric_csv(text: str) -> Dict[str, Dict[str, Any]]:
    """Metric name -> value and unit, from an ``ncu --csv --page raw`` dump.

    The raw page is *wide*: one column per metric, an optional unit row beneath
    the header, then one row per profiled launch. The long
    ``Metric Name``/``Metric Value``/``Metric Unit`` shape belongs to ``--page
    details``, which is deliberately not what this phase asks for -- details
    applies display scaling, and the raw page is the format the analyzer itself
    reads through ``ncu_parser._import_ncu_rep``, so it is the one whose units
    have to be checked.

    Counters are summed over launches and everything else averaged, matching
    how ``_ncu_metric_totals`` aggregates. ``unit`` is taken verbatim from the
    unit row, because that string is the whole point of the phase.
    """
    import csv as _csv
    rows = list(_csv.reader([l for l in text.splitlines() if l.strip()]))
    hdr_i = next((i for i, r in enumerate(rows) if r and r[0].strip() == 'ID'), None)
    if hdr_i is None:
        return {}
    head = [c.strip() for c in rows[hdr_i]]
    body = rows[hdr_i + 1:]
    units: Dict[str, str] = {}
    if body and body[0] and not body[0][0].strip():
        # A row whose ID cell is empty is the unit row, not a launch.
        units = {head[i]: c.strip()
                 for i, c in enumerate(body[0]) if i < len(head)}
        body = body[1:]
    out: Dict[str, Dict[str, Any]] = {}
    for r in body:
        if len(r) != len(head):
            continue
        for i, name in enumerate(head):
            raw = r[i].strip().replace(',', '')
            e = out.setdefault(name, {'unit': units.get(name, ''), 'total': 0.0,
                                      'n': 0, 'nonnumeric': 0})
            try:
                e['total'] += float(raw)
            except ValueError:
                if raw:
                    e['nonnumeric'] += 1
                continue
            e['n'] += 1
    for name, e in out.items():
        e['mean'] = (e['total'] / e['n']) if e['n'] else None
        if not e['n']:
            e['total'] = None
        elif not name.endswith('.sum') or 'pct_of_peak' in name:
            # Percentages and per-launch values do not add up across launches.
            e['total'] = e['mean']
    return out


def phase2(ncu_bin: str, out_dir: Path, probe: Optional[Path]) -> Dict[str, Any]:
    _hdr('PHASE 2  counter units and non-zero-ness on a known kernel')
    res: Dict[str, Any] = {}
    if probe is None:
        probe, err = build_probe(out_dir)
        if probe is None:
            _status(None, err)
            return {'available': False, 'error': err}
    metrics = ','.join(cm.REQUIRED_METRICS)
    csv_path = out_dir / 'probe_metrics.csv'
    cmd = [ncu_bin, '--metrics', metrics, '--csv', '--page', 'raw',
           '--clock-control', 'none', '-f', str(probe)]
    print(f'         {ncu_bin} --metrics <17 metrics> {probe.name}')
    rc, out, err = _run(cmd, timeout=900)
    res['returncode'] = rc
    if rc != 0:
        _status(False, f'ncu failed: {(err or out).strip()[:500]}')
        print('\n         If this is "Failed to find metric", phase 1.1 names the culprit.')
        return dict(res, available=False)
    csv_path.write_text(out)
    _status(True, f'capture succeeded; raw csv at {csv_path}')

    seen = _parse_raw_metric_csv(out)
    if not seen:
        _status(None, 'could not locate the metric table in the csv')
        return dict(res, available=False)
    res['metrics'] = seen

    print('\n         counter                                              unit        total')
    scaled = []
    dur_unit = None
    for m in cm.REQUIRED_METRICS:
        e = seen.get(m) or seen.get(_base(m)) or next(
            (v for k, v in seen.items() if _base(k) == _base(m)), None)
        if e is None:
            print(f'         {m[:52]:<52} {"ABSENT":<11} -')
            continue
        unit = e['unit'] or '-'
        val = e['total']
        shown = f'{val:.6g}' if val is not None else '-'
        print(f'         {m[:52]:<52} {unit:<11} {shown}')
        if m == cm.DURATION_METRIC:
            dur_unit = e['unit']
        elif re.match(r'^[KMG]', e['unit'] or ''):
            scaled.append((m, e['unit']))

    print()
    if scaled:
        _status(False, f'{len(scaled)} counter(s) reported SCALED, not bare counts:')
        for m, u in scaled:
            print(f'           {m}  ->  {u}')
        print('           The analyzer treats these as bare counts, so derived')
        print('           FLOP/s is wrong by that factor. _ncu_metric_totals must')
        print('           apply the unit multiplier before summing.')
    else:
        _status(True, 'no counter reported with a K/M/G unit prefix; treating '
                      'them as bare counts is correct')
    # The duration is the denominator of every rate, so a scaled one is just as
    # fatal as a scaled counter -- and it would not carry a K/M/G prefix, it
    # would simply say usecond.
    if dur_unit and dur_unit.lower() not in ('ns', 'nsecond'):
        _status(False, f'{cm.DURATION_METRIC} is reported in {dur_unit!r}, not ns; '
                       f'flop_rates divides by 1e9 assuming ns')
    elif dur_unit:
        _status(True, f'{cm.DURATION_METRIC} is in {dur_unit}, as assumed')

    # weighting cross-check the kernel's construction makes predictable
    vals = {m: (seen.get(m, {}) or {}).get('total') for m in cm.REQUIRED_METRICS}
    got = {k: v for k, v in vals.items() if v}
    if got:
        rates = cm.flop_rates({k: v for k, v in vals.items() if v is not None})
        res['flop_rates'] = rates
        t = rates.get('tflops') or {}
        print('\n         derived from these counters:')
        for k in ('fp32', 'fp64', 'fp16', 'fp16_packed', 'tensor', 'cuda_core_total'):
            if t.get(k) is not None:
                print(f'           {k:<16} {t[k]:.3f} TFLOP/s')
        f16, f16p = (rates['counts'].get('fp16') or {}).get('flops'), (rates['counts'].get('fp16_packed') or {}).get('flops')
        if f16 and f16p:
            ratio = f16p / f16
            _status(abs(ratio - 2.0) < 1e-9,
                    f'packed fp16 is {ratio:.4f}x the NVIDIA-convention figure '
                    f'(must be exactly 2.0 by construction)')
    return dict(res, available=True)


# ---------------------------------------------------------------------------
# phase 3: real sweep -- plausibility, hierarchy gap, provenance
# ---------------------------------------------------------------------------

def _sol_gaps(node: Dict[str, Any]) -> List[Tuple[str, float]]:
    """``(label, parent_minus_children_max)`` for every composite in the tree.

    Every level is walked, not just the root. The root can agree with its own
    children while an intermediate composite is wildly out of line -- which is
    exactly what a mixed-denominator lookup produces, since only the leaves
    have two spellings to choose between. Checking the root alone reported a
    0.4-point gap on a capture whose sm__memory_throughput node was out by 21.
    """
    out: List[Tuple[str, float]] = []
    if not isinstance(node, dict):
        return out
    gap = node.get('parent_minus_children_max')
    if gap is not None:
        out.append((str(node.get('label') or node.get('kind') or '?'), float(gap)))
    for child in (node.get('children') or {}).values():
        out.extend(_sol_gaps(child))
    return out


def phase3(report: Path) -> Dict[str, Any]:
    _hdr('PHASE 3  real-sweep plausibility, hierarchy gap, provenance')
    if not report.exists():
        _status(None, f'no report at {report}; run a sweep first')
        return {'available': False}
    d = json.loads(report.read_text())
    cfg = d.get('config') or {}
    lps = d.get('load_points') or []
    res: Dict[str, Any] = {'report': str(report), 'n_load_points': len(lps)}

    sm_count = cfg.get('sm_count')
    print(f"         gpu={cfg.get('gpu_name')} sm_count={sm_count} "
          f"load_points={len(lps)}")

    # An upper bound derived from the machine, not a spec sheet: every SM can
    # retire at most 128 FP32 FMA/clk = 256 FLOP/clk. Exceeding it means a unit
    # error, which is exactly the phase-2 failure mode showing up downstream.
    # Per load point, from the clock that point ran at: one clock for the
    # sweep would hold a slower point to a faster point's ceiling.
    def _ceiling(lp: Dict[str, Any]) -> Optional[float]:
        clk = (lp.get('clock_verify') or {}).get('achieved_mean_mhz')
        return sm_count * 128 * 2 * (clk * 1e6) / 1e12 if sm_count and clk else None

    bounds = {i: _ceiling(lp) for i, lp in enumerate(lps)}
    for i, lp in enumerate(lps):
        if bounds[i] is not None:
            clk = lp['clock_verify']['achieved_mean_mhz']
            print(f'         FP32 ceiling @ {lp.get("cells")} from {sm_count} SM x '
                  f'128 lanes x 2 x {clk:.0f} MHz = {bounds[i]:.1f} TFLOP/s')
    known = [b for b in bounds.values() if b is not None]
    res['fp32_ceiling_tflops'] = max(known) if known else None
    res['fp32_ceiling_tflops_per_load_point'] = [bounds[i] for i in range(len(lps))]

    worst = {'over': 0.0, 'lp': None}
    gaps: List[Tuple[Any, str, float]] = []
    prov_degraded = []
    n_with_ncu = n_with_flops = n_with_sol = n_with_prov = 0
    for i, lp in enumerate(lps):
        cells = lp.get('cells')
        bound = bounds[i]
        # All three ncu-derived blocks live inside the load point's `ncu` dict,
        # which is where analyze_ncu writes them (`flops`, `sol_tree`,
        # `provenance`). Reading them off the load point itself finds nothing
        # and reports NO DATA against a report that carries the data.
        ncu_blk = lp.get('ncu') or {}
        if ncu_blk.get('available'):
            n_with_ncu += 1
        t = (ncu_blk.get('flops') or {}).get('tflops') or {}
        if any(v is not None for v in t.values()):
            n_with_flops += 1
        for k, v in t.items():
            # fp16 may legitimately exceed the FP32 bound (it is packed two-wide),
            # so only fp32 is a hard violation of this particular ceiling.
            if k == 'fp32' and v and bound and v > bound:
                over = v / bound
                if over > worst['over']:
                    worst = {'over': over, 'lp': cells, 'value': v, 'key': k,
                             'bound': bound}
        sol = (ncu_blk.get('sol_tree') or {}).get('root') or {}
        if sol.get('value') is not None:
            n_with_sol += 1
        gaps.extend((cells, label, g) for label, g in _sol_gaps(sol))
        pr = ncu_blk.get('provenance') or {}
        if pr.get('complete') is not None:
            n_with_prov += 1
        if pr.get('degraded'):
            prov_degraded.append((cells, pr.get('counts')))

    res.update({'n_with_ncu': n_with_ncu, 'n_with_flop_rates': n_with_flops,
                'n_with_sol': n_with_sol, 'n_with_provenance': n_with_prov})
    print(f'         load points with: ncu={n_with_ncu} flop_rates={n_with_flops} '
          f'sol={n_with_sol} provenance={n_with_prov}')
    print()

    # Absence is reported as absence. A check that "passes" over no data is
    # indistinguishable from a check that passed over good data, which is the
    # one thing a validator must never do.
    if n_with_ncu == 0:
        _status(None, 'NO DATA: no load point has an ncu block, so none of the '
                      'ncu-derived checks below can run. Capture with ncu '
                      'enabled and the new metrics, then re-run phase 3.')
        res['outcome'] = 'no_ncu_data'
        return res

    if n_with_flops == 0:
        _status(None, 'NO DATA: ncu blocks exist but carry no flop_rates -- the '
                      'captures predate ncu.extra_metrics. Re-capture.')
    elif not known:
        _status(None, f'{n_with_flops} load point(s) have flop_rates but no '
                      f'sm_count/clock to form a ceiling against')
    elif worst['lp'] is not None:
        _status(False, f"fp32 rate at {worst['lp']} cells is {worst['value']:.1f} "
                       f"TFLOP/s = {worst['over']:.1f}x the {worst['bound']:.1f} ceiling -- "
                       f"unit error, see phase 2")
    else:
        _status(True, f'fp32 rate within the hardware ceiling at all '
                      f'{n_with_flops} load point(s) that report one')

    if not gaps:
        _status(None, 'NO DATA: no SOL rollup carries parent_minus_children_max')
    else:
        wg = max(gaps, key=lambda x: abs(x[2]))
        print(f'         SOL parent-minus-children gap: worst {wg[2]:+.2f} points '
              f'on {wg[1]!r} at {wg[0]} cells (over {len(gaps)} node(s))')
        ok = abs(wg[2]) < 5.0
        _status(ok,
                'every composite agrees with its curated children (gap < 5 points)'
                if ok else
                f'{wg[1]!r} disagrees with every curated child by more than 5 '
                f'points -- either a sub-throughput is missing from the child '
                f'list, or parent and children were read under different '
                f'rollup denominators (a negative gap means the latter)')
        res['worst_sol_gap'] = {'cells': wg[0], 'node': wg[1], 'gap': wg[2]}

    if n_with_prov == 0:
        _status(None, 'NO DATA: no load point carries an ncu provenance record')
    elif prov_degraded:
        _status(None, f'{len(prov_degraded)}/{n_with_prov} load point(s) report '
                      f'degraded ncu provenance; first: {prov_degraded[0]}')
    else:
        _status(True, f'all {n_with_prov} load point(s) report complete ncu '
                      f'metric provenance')
    res['provenance_degraded'] = prov_degraded
    return res


# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--phase', default='1', choices=['1', '2', '3', 'all'])
    ap.add_argument('--ncu', default=os.environ.get('NCU_BIN', 'ncu'))
    ap.add_argument('--probe', type=Path, default=None,
                    help='prebuilt phase-2 binary (default: compile one with nvcc)')
    ap.add_argument('--report', type=Path, default=None,
                    help='measurement JSON for phase 3')
    ap.add_argument('--out-dir', type=Path, default=OUT_DIR)
    a = ap.parse_args()

    a.out_dir.mkdir(parents=True, exist_ok=True)
    results: Dict[str, Any] = {'ncu_bin': a.ncu}

    print(f'ncu binary : {shutil.which(a.ncu) or a.ncu + "  (NOT FOUND)"}')
    print(f'out dir    : {a.out_dir}')
    print(f'requested  : {len(cm.REQUIRED_METRICS)} metrics from compute_metrics.REQUIRED_METRICS')

    if a.phase in ('1', 'all'):
        results['phase1'] = phase1(a.ncu, a.out_dir, a.report)
    if a.phase in ('2', 'all'):
        p1 = results.get('phase1', {}).get('metric_names') or {}
        if p1 and p1.get('launch_safe') is False:
            _hdr('PHASE 2  skipped')
            _status(None, 'phase 1 found unimplemented metric names; fix those '
                          'first or ncu will just fail again')
        else:
            results['phase2'] = phase2(a.ncu, a.out_dir, a.probe)
    if a.phase in ('3', 'all'):
        rep = a.report
        if rep is None:
            found = list(Path(_layout.runs_dir()).glob('*/measurement_*.json'))
            # measurement_<label>_<load point>.json sits beside the sweep's
            # measurement_<label>.json; only the sweep document has every point.
            sweeps = [p for p in found
                      if not any(q.parent == p.parent and p.stem.startswith(q.stem + '_')
                                 for q in found)]
            cands = sorted(sweeps, key=lambda p: p.stat().st_mtime, reverse=True)
            rep = cands[0] if cands else Path('nonexistent.json')
        results['phase3'] = phase3(rep)

    dest = a.out_dir / 'validation.json'
    dest.write_text(json.dumps(results, indent=1, default=str))
    _hdr('SUMMARY')
    p1 = (results.get('phase1') or {}).get('metric_names') or {}
    if p1.get('launch_safe') is True:
        print('  metric names   OK -- captures are safe to run')
    elif p1.get('launch_safe') is False:
        print(f"  metric names   FAIL -- {len(p1.get('missing', []))} unimplemented; "
              f"ncu will fail the launch until ncu.extra_metrics is corrected")
    p2 = results.get('phase2') or {}
    if p2.get('available'):
        print('  counter units  see the unit column above')
    print(f'\n  full results written to {dest}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
