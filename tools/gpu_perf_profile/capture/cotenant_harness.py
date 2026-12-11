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

"""Measured co-tenant sweep: RAN latency tails with a second workload on the GPU.

The idle time in a capture says how much spare resource a perfect gap-filler
could absorb. A real co-tenant cannot gap-fill perfectly (scheduling
granularity, launch latency, and -- crucially for a memory-latency-bound RAN
workload -- cache/DRAM interference), so that figure is a ceiling, not a
capacity.

This harness measures what a real co-tenant does instead. For each point in an
SM-partition sweep it:

  1. (optionally) launches a co-tenant workload concurrently on the same GPU
     (an MPS client given a slice of the SMs via
     ``CUDA_MPS_ACTIVE_THREAD_PERCENTAGE``, or its own ``{cotenant_sms}`` arg);
  2. runs the RAN per-slot latency sweep (cuBB ``measure.py``) at a fixed load;
  3. stops the co-tenant and parses its throughput;
  4. records every RAN channel's latency tail and deadline, and the co-tenant
     throughput.

The output is those measurements and nothing concluded from them. Which
channel binds, and how large a slice keeps every channel inside its deadline,
are read off the curve rather than written into it.

The co-tenant is described by a ``cotenant`` block in the experiment JSON (or
via CLI overrides):

  "cotenant": {
    "enabled": true,
    "cmd": "/path/to/workload --sms {cotenant_sms} --seconds {duration_s}",
    "throughput_regex": "throughput[=:]\\s*([0-9.]+)",
    "sm_values": [0, 8, 16, 24, 40],   # SMs handed to the co-tenant (0 = baseline)
    "duration_s": 30,
    "use_mps_thread_pct": true,        # set CUDA_MPS_ACTIVE_THREAD_PERCENTAGE
    "env": {"OMP_NUM_THREADS": "1"}
  }

``{cotenant_sms}`` / ``{cotenant_pct}`` / ``{duration_s}`` / ``{total_sms}`` are
substituted into ``cmd``. ``sm_values`` of 0 is the RAN-alone baseline.

Usage:
  ./cotenant_harness.py --experiment experiments/experiment.du.gb203-rtxpro4500.72a.json --fix-cells 8
  ./cotenant_harness.py --experiment experiments/experiment.du.gb203-rtxpro4500.72a.json --fix-cells 8 --dry-run
  ./cotenant_harness.py --experiment experiments/experiment.du.gb203-rtxpro4500.72a.json --fix-cells 8 \
      --cotenant-cmd "gpu_burn {duration_s}" --sm-values 0 16 32 --duration-s 20
"""
from __future__ import annotations
if not __package__:
    raise SystemExit('run this as a module, from the tool directory: '
                     'PYTHONPATH=.. python3 -m gpu_perf_profile.capture.cotenant_harness')
import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_HERE = Path(__file__).resolve().parent
from .. import _layout
from . import run_all as ra
from ..measure import utilization_analyzer as ha


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] [cotenant] {msg}", flush=True)


def _resolve_cotenant(exp: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    blk = dict(exp.get('cotenant') or {})
    if args.cotenant_cmd:
        blk['cmd'] = args.cotenant_cmd
        blk['enabled'] = True
    if args.sm_values:
        blk['sm_values'] = [int(v) for v in args.sm_values]
    if args.duration_s is not None:
        blk['duration_s'] = int(args.duration_s)
    if args.throughput_regex:
        blk['throughput_regex'] = args.throughput_regex
    blk.setdefault('enabled', bool(blk.get('cmd')))
    blk.setdefault('sm_values', [0, 16, 32])
    blk.setdefault('duration_s', 30)
    blk.setdefault('use_mps_thread_pct', True)
    blk.setdefault('throughput_regex', r'throughput[=:]\s*([0-9.]+)')
    blk.setdefault('env', {})
    return blk


def _detected_sm_count() -> Optional[int]:
    """SM count straight from the driver, for when the experiment omits it.

    ctypes against libcuda rather than a report, because this runs before any
    capture exists, and nvidia-smi has no SM-count field to query.
    """
    import ctypes
    CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16
    for soname in ('libcuda.so.1', 'libcuda.so'):
        try:
            lib = ctypes.CDLL(soname)
        except OSError:
            continue
        try:
            if lib.cuInit(0) != 0:
                continue
            dev = ctypes.c_int()
            if lib.cuDeviceGet(ctypes.byref(dev), 0) != 0:
                continue
            val = ctypes.c_int()
            if lib.cuDeviceGetAttribute(
                    ctypes.byref(val),
                    CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev) != 0:
                continue
            return int(val.value) or None
        except (AttributeError, OSError):
            continue
    return None


def _total_sms(exp: Dict[str, Any]) -> Optional[int]:
    """Total device SMs, the denominator for the MPS thread-percentage split.

    Without it ``CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`` cannot be computed and the
    co-tenant silently gets no SM limit at all, so fall back to the driver and
    say so rather than quietly carrying on with nothing.
    """
    alloc = exp.get('sm_allocation') or {}
    if alloc.get('total_sms'):
        return int(alloc['total_sms'])
    detected = _detected_sm_count()
    if detected:
        _log(f'sm_allocation.total_sms unset -> using {detected} SMs detected '
             f'from the driver for the MPS thread-% split')
        return detected
    _log('WARNING: sm_allocation.total_sms unset and the SM count could not be '
         'detected -> CUDA_MPS_ACTIVE_THREAD_PERCENTAGE will not be set and the '
         'co-tenant will run unconstrained; set total_sms in the experiment')
    return None


def _cotenant_cmd(cot: Dict[str, Any], cotenant_sms: int, total_sms: Optional[int],
                  duration_s: int) -> str:
    pct = int(round(100.0 * cotenant_sms / total_sms)) if total_sms else 0
    return str(cot['cmd']).format(cotenant_sms=cotenant_sms, cotenant_pct=pct,
                                  duration_s=duration_s, total_sms=total_sms or 0)


def _cotenant_env(cot: Dict[str, Any], cotenant_sms: int, total_sms: Optional[int]) -> Dict[str, str]:
    env = dict(os.environ)
    env.update({str(k): str(v) for k, v in (cot.get('env') or {}).items()})
    if cot.get('use_mps_thread_pct') and total_sms:
        pct = max(1, min(100, int(round(100.0 * cotenant_sms / total_sms))))
        env['CUDA_MPS_ACTIVE_THREAD_PERCENTAGE'] = str(pct)
    return env


def _ran_sweep_cmd(exp: Dict[str, Any], cells: int, run_dir: Path) -> Tuple[str, str, str]:
    """RAN latency sweep command at a single fixed cell count (reuses run_all)."""
    e = dict(exp)
    e['cells'] = [int(cells)]
    ra.apply_sm_allocation_target(e)
    return ra._latency_cmd(e, run_dir)


def _newest_sweep(search_dir: str, result_glob: str, t0: float) -> Optional[Path]:
    sdir = Path(search_dir)
    if not sdir.is_dir():
        return None
    # Nothing newer than t0 means this split produced no result; an older file
    # is a previous split's, and reporting it would attribute that split's
    # latency to this one.
    cands = [p for p in sdir.glob(result_glob) if p.stat().st_mtime >= t0 - 1]
    return max(cands, key=lambda p: p.stat().st_mtime) if cands else None


def _parse_throughput(text: str, regex: str) -> Optional[float]:
    vals = [float(m) for m in re.findall(regex, text or '')]
    if not vals:
        return None
    # report the mean of the matched throughput samples (steady-state proxy)
    return sum(vals) / len(vals)


def _run_split(exp: Dict[str, Any], cot: Dict[str, Any], cotenant_sms: int,
               total_sms: Optional[int], cells: int, run_dir: Path,
               deadline_pct: str, dry_run: bool) -> Dict[str, Any]:
    """One partition point: (optional) co-tenant + RAN sweep -> tails + throughput."""
    run_dir.mkdir(parents=True, exist_ok=True)
    duration_s = int(cot['duration_s'])
    ran_cmd, search_dir, result_glob = _ran_sweep_cmd(exp, cells, run_dir)
    has_cot = cotenant_sms > 0 and bool(cot.get('cmd'))
    cot_cmd = _cotenant_cmd(cot, cotenant_sms, total_sms, duration_s) if has_cot else None
    point: Dict[str, Any] = {
        'cotenant_sms': cotenant_sms,
        'baseline': not has_cot,
        'ran_sweep_cmd': ran_cmd,
        'cotenant_cmd': cot_cmd,
    }
    _log(f"split: cotenant_sms={cotenant_sms} {'(baseline, RAN alone)' if not has_cot else ''}")
    if cot_cmd:
        _log(f'  cotenant $ {cot_cmd}')
    _log(f'  RAN     $ {ran_cmd}')
    if dry_run:
        return point

    cot_log = run_dir / f'cotenant_{cotenant_sms}sm.log'
    proc = None
    if has_cot:
        cenv = _cotenant_env(cot, cotenant_sms, total_sms)
        lf = open(cot_log, 'wb')
        proc = subprocess.Popen(cot_cmd, shell=True, executable='/bin/bash',
                                stdout=lf, stderr=subprocess.STDOUT, env=cenv)
        time.sleep(float(cot.get('warmup_s', 3)))  # let the co-tenant ramp before measuring RAN
    t0 = time.time()
    rc = subprocess.run(ran_cmd, shell=True, executable='/bin/bash').returncode
    if rc != 0:
        _log(f'  WARNING: RAN sweep failed (rc={rc}) for cotenant_sms={cotenant_sms}')
    if proc is not None:
        # stop the co-tenant; prefer a clean term, then kill
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        try:
            lf.close()
        except Exception:
            pass
        text = cot_log.read_text(errors='replace') if cot_log.exists() else ''
        point['cotenant_throughput'] = _parse_throughput(text, cot['throughput_regex'])
        point['cotenant_log'] = str(cot_log)
    sweep = _newest_sweep(search_dir, result_glob, t0)
    if sweep is not None:
        dest = run_dir / 'latency_sweep.json'
        try:
            if sweep.resolve() != dest.resolve():
                dest.write_bytes(sweep.read_bytes())
        except OSError:
            dest = sweep
        frac, _ = ha.parse_pct(deadline_pct)
        raw = ha.load_sweep_json(str(dest))
        point['ran_per_channel'] = _measured_tails(
            ha.per_channel_latency_tails(raw, int(cells), frac))
        point['ran_sweep_json'] = str(dest)
    else:
        _log(f'  WARNING: no {result_glob} produced under {search_dir}')
    return point


def _summarize(points: List[Dict[str, Any]], deadline_pct: str) -> Dict[str, Any]:
    """The measured co-tenant curve, one row per split in SM order.

    Each row pairs the co-tenant's throughput with every RAN channel's latency
    tail and deadline at that split. Nothing is concluded from them here.
    """
    curve = [{
        'cotenant_sms': p.get('cotenant_sms'),
        'baseline': p.get('baseline', False),
        'cotenant_throughput': p.get('cotenant_throughput'),
        'ran_per_channel': p.get('ran_per_channel') or {},
    } for p in sorted(points, key=lambda x: x.get('cotenant_sms', 0))]
    return {'deadline_percentile': deadline_pct, 'curve': curve}


#: What the harness keeps of each channel's tail: the measured values, not the
#: ratio between them.
_TAIL_FIELDS = ('pq_us', 'deadline_us', 'n')


def _measured_tails(per_channel: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {ch: {k: d.get(k) for k in _TAIL_FIELDS}
            for ch, d in (per_channel or {}).items()}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--experiment', required=True, help='experiment JSON (RAN measure/latency_sweep + cotenant block)')
    ap.add_argument('--fix-cells', type=int, required=True, help='RAN load (cell count) held fixed across the partition sweep')
    ap.add_argument('--out-dir', default=_layout.runs_dir(), help='root for the co-tenant run dir (default: runs/ in the tool directory, or in the working directory for an installed copy)')
    ap.add_argument('--cotenant-cmd', default=None, help='co-tenant command template (overrides cotenant.cmd)')
    ap.add_argument('--sm-values', nargs='+', default=None, help='SMs handed to the co-tenant per split (0 = baseline)')
    ap.add_argument('--duration-s', type=int, default=None, help='co-tenant run duration per split (s)')
    ap.add_argument('--throughput-regex', default=None, help='regex with one group capturing co-tenant throughput')
    ap.add_argument('--total-sms', type=int, default=None, help='total GPU SMs (for MPS thread-%% split); else from sm_allocation.total_sms')
    ap.add_argument('--dry-run', action='store_true', help='print the per-split plan; run nothing')
    args = ap.parse_args(argv)

    exp = ra.rcs._load_experiment(args.experiment) if hasattr(ra, 'rcs') else json.loads(Path(args.experiment).read_text())
    cot = _resolve_cotenant(exp, args)
    if not cot.get('enabled') or not cot.get('cmd'):
        _log('NOTE: no co-tenant command configured; running RAN-alone baseline points only '
             '(set cotenant.cmd or --cotenant-cmd to measure a real co-tenant)')
    label = exp.get('label', 'sweep')
    total_sms = args.total_sms or _total_sms(exp)
    deadline_pct = exp.get('deadline_percentile', 'p99.9')
    out_root = Path(args.out_dir).resolve()
    base_dir = out_root / f'{label}__cotenant'
    base_dir.mkdir(parents=True, exist_ok=True)

    points = []
    for sms in cot['sm_values']:
        run_dir = base_dir / f'cotenant_{int(sms)}sm'
        points.append(_run_split(exp, cot, int(sms), total_sms, args.fix_cells,
                                 run_dir, deadline_pct, args.dry_run))
    if args.dry_run:
        _log('dry-run complete (no captures)')
        return 0

    summary = _summarize(points, deadline_pct)
    report = {
        'config': {'label': label, 'fix_cells': args.fix_cells, 'total_sms': total_sms,
                   'cotenant_cmd': cot.get('cmd'), 'deadline_percentile': deadline_pct},
        'points': points,
        'summary': summary,
    }
    out_json = base_dir / f'cotenant_{label}.json'
    out_json.write_text(json.dumps(report, indent=2))
    _log(f'wrote {out_json}')
    print('\n=== measured co-tenant curve ===')
    print(f"  total_sms={total_sms}  fix_cells={args.fix_cells}  tail={deadline_pct}")
    for row in summary['curve']:
        tag = 'baseline' if row['baseline'] else f"cot={row['cotenant_sms']}SM"
        tails = '  '.join(f"{ch}={t['pq_us']}/{t['deadline_us']}us"
                          for ch, t in sorted(row['ran_per_channel'].items()))
        print(f"  {tag:<14} thr={row['cotenant_throughput']}  tail/deadline: {tails}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
