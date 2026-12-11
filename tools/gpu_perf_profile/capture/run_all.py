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

"""Single-command, end-to-end GPU-utilization study.

One executable that generates ALL data afresh: it drives the workload,
captures it under the profilers, and measures what the GPU actually did --
how much of the wall clock it was busy, how hard it drove each engine while
busy, how many warps were resident, and how all of that moves with load.

Which workload it drives is the experiment's ``workload`` field, resolved to a
``WorkloadAdapter`` -- ``cubb``, the default, is the DU testbench. The step
sequence is a property of the orchestrator, not of the workload; what each step
actually executes comes from the adapter. The step notes name the DU commands.

It runs, in order:

  0. preflight        verify nsys/ncu, python deps, GPU, NCU perms, NVTX build
  1. latency sweep    drive the workload's sweep (DU: cuBB measure.py) to
                      (re)generate a FRESH *_sweep_graphs_avg_*.json (the
                      deadline data). The stale processGpuTestBenchResults
                      JSON is never reused.
  1b. latency CDF     render a CDF png from the sweep json via perf/compare.py
  2. captures         4 nsys passes (+ sqlite export) and one ncu report per cell
  3. manifest         assembled from what was produced
  4. analysis         turn the captures into the measurement document -> CSV/JSON
  5. dashboard        interactive HTML

Everything lands in a fresh, timestamped run dir: <out-dir>/<label>_<UTC>/.

Usage:
  python3 -m gpu_perf_profile.capture.run_all --experiment experiment.json
  python3 -m gpu_perf_profile.capture.run_all --experiment experiment.json --passes 1 2     # mandatory passes only
  python3 -m gpu_perf_profile.capture.run_all --experiment experiment.json --reuse-latency latency.json
  python3 -m gpu_perf_profile.capture.run_all --experiment experiment.json --reuse-latency-run <prior_label_or_run_dir>
  python3 -m gpu_perf_profile.capture.run_all --experiment experiment.json --skip-latency    # no deadline axis
  python3 -m gpu_perf_profile.capture.run_all --experiment experiment.json --rerun-cells 5 7 # re-collect nsys+ncu for cells 5,7
  python3 -m gpu_perf_profile.capture.run_all --experiment experiment.json --rerun-cells 5 --rerun ncu  # re-collect only ncu for cell 5
  python3 -m gpu_perf_profile.capture.run_all --experiment experiment.json --rerun-cells 5 --rerun pc_sampling  # re-run only the CUPTI live warp-stall pass for cell 5
  python3 -m gpu_perf_profile.capture.run_all --experiment experiment.json --rerun-cells 5 --rerun latency nsys ncu
  python3 -m gpu_perf_profile.capture.run_all --experiment experiment.json --force-build       # also force a fresh CUPTI sampler rebuild in preflight
  python3 -m gpu_perf_profile.capture.run_all --experiment experiment.json --resume         # skip completed steps
  python3 -m gpu_perf_profile.capture.run_all --experiment experiment.json --dry-run        # print the plan, run nothing

``--resume`` re-enters the latest run dir for the label (or ``--run-dir``) and
skips any step whose output already exists -- the latency sweep, individual
per-pass captures, and per-cell ncu reports -- so a re-run after a late-stage
failure only redoes the missing work.

``--reuse-latency`` accepts a sweep JSON, a run directory, or a bare label
(reusing the newest matching run's sweep); ``--reuse-latency-run`` is the
run-dir/label form. ``--rerun-cells N [N ...]`` (paired with ``--rerun
{latency,nsys,ncu,all}``) re-collects ONLY those cell counts in the existing run
dir -- forcing a fresh capture for them -- while leaving every other cell's
artifacts in place; the manifest/analysis are then rebuilt across all cells. A
``latency`` re-run sweeps just those cells and merges the result into the
existing sweep JSON.

The experiment schema is run_capture_sweep.py's schema plus an optional
``latency_sweep`` block (see experiments/experiment.du.gb203-rtxpro4500.72a.json).
"""
from __future__ import annotations
if not __package__:
    raise SystemExit('run this as a module, from the tool directory: '
                     'PYTHONPATH=.. python3 -m gpu_perf_profile.capture.run_all')
import argparse
import atexit
import importlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple
_HERE = Path(__file__).resolve().parent
from .. import _layout
from ..common import experiment_overlay as eo
from . import run_capture_sweep as rcs
from .adapters import workload_adapters as wa
from .preflight import preflight, recap as preflight_recap
from .run_common import (
    ADVISORY,
    GATE,
    REQUIRED,
    Step,
    StepCtx,
    binary_dir,
    set_binary_dir,
    _fmt_dur,
    _log,
    _print_timing_summary,
    _read_yaml_cfg,
    _run_step,
    _section,
    _sm_allocation_target,
    _timed,
)

#: Optional extra pipeline steps, when they are installed. The flags, the
#: usage text and the steps themselves are all contributed by the module, so
#: a tree without it has nothing extra to explain rather than something to
#: announce and then skip.
_ext = _layout.optional('pipeline_ext')


def apply_sm_allocation_target(exp: Dict[str, Any]) -> None:
    """Inject a --target built from ``sm_allocation`` into the measure +
    latency_sweep blocks (overriding the YAML), so the SM caps have a single
    source of truth. An explicit ``target`` already in a block wins.

    How SM partitioning is *expressed* is per-workload (cuBB: a positional
    measure.py --target; RU: pdsch_sm_count/pusch_sm_count config fields), so
    the work is the adapter's.
    """
    wa.get_adapter(exp).apply_sm_allocation(exp)
_PATTERN_LEN = {'dddsu': 4, 'dddsuudddd': 10, 'dddsuudddd_8slot': 8, 'dddsuudddd_mMIMO': 15}
def _pattern_len(exp: Dict[str, Any]) -> int:
    """Slots in one pattern -- the capture length for nsys/ncu metric collection.

    cuBB reads it from ``tdd_pattern`` in the measure/latency YAML; other
    workloads express the pattern differently, so the adapter answers. FDD or
    unknown -> 1 (a single slot/iteration).
    """
    return wa.get_adapter(exp).pattern_len(exp)
def build_testbench(exp: Dict[str, Any], scope_on: bool, dry_run: bool, force: bool=False) -> Optional[str]:
    """Recompile the testbench with the scope ON (captures) or OFF (latency).

    The scope ON / OFF builds live in separate build dirs (scope_on_build_dir /
    scope_off_build_dir), so they never clobber each other. A build is skipped
    entirely when no source file is newer than that scope's existing binary
    (unless ``force`` is set).

    Returns the resulting testBenches folder (for --cuphy), or None if no build
    is configured (then the experiment's existing cuphy paths are used as-is).
    """
    adapter = wa.get_adapter(exp)
    cmd, workdir = adapter.build_cmd(exp, scope_on)
    label = 'ON (nsight metric collection)' if scope_on else 'OFF (latency/other)'
    tb = adapter.binary_folder(exp, scope_on)
    if not cmd:
        _log(f'build: no build command configured; skipping recompile (scope {label})')
        return tb
    if not force and (not dry_run):
            ok, reason = _build_up_to_date(exp, scope_on)
            if ok:
                _log(f'build scope {label}: up to date -> skipping ({reason})')
                return tb
            _log(f'build scope {label}: rebuild needed ({reason})')
    _log(f'build scope {label}')
    _log(f'$ {cmd}' + (f'   (cwd={workdir})' if workdir else ''))
    if not dry_run:
        rc = subprocess.run(cmd, shell=True, executable='/bin/bash', cwd=workdir or None).returncode
        if rc!= 0:
            raise SystemExit(f"testbench build (scope {('ON' if scope_on else 'OFF')}) failed (rc={rc})")
    return tb
_SOURCE_EXTS = {'.inl', '.cuh', '.hpp', '.cu', '.hxx', '.cpp', '.cc', '.h', '.cxx', '.c', '.cmake'}
_SOURCE_NAMES = {'CMakeLists.txt'}
_SOURCE_SKIP_DIRS = {'__pycache__', '.cache', '.git', '.mypy_cache', '.ccache', 'node_modules'}
def _newest_source_mtime(roots: List[str], skip_dirs: set) -> Tuple[float, Optional[str]]:
    """Return (newest_mtime, path) over source files under ``roots``."""
    newest = 0.0
    newest_path = None
    for root in roots:
        rp = Path(root).expanduser()
        if not rp.exists():
            continue
        for dirpath, dirnames, filenames in os.walk(rp):
            dirnames[:] = [d for d in dirnames if d not in skip_dirs]
            for fn in filenames:
                if fn in _SOURCE_NAMES or Path(fn).suffix.lower() in _SOURCE_EXTS:
                    fp = os.path.join(dirpath, fn)
                    try:
                        m = os.stat(fp).st_mtime
                    except OSError:
                        continue
                    if m > newest:
                        newest, newest_path = (m, fp)
    return (newest, newest_path)
def _build_source_roots(exp: Dict[str, Any]) -> List[str]:
    """Source trees to scan for change detection (build.source_dirs or
    build.workdir)."""
    b = exp.get('build') or {}
    roots = b.get('source_dirs')
    if roots:
        return [str(r) for r in roots]
    if b.get('workdir'):
        return [str(b['workdir'])]
    return []
def _build_up_to_date(exp: Dict[str, Any], scope_on: bool) -> Tuple[bool, str]:
    """Is the scope's testbench binary newer than every source file?

    Returns (up_to_date, human-readable reason).
    """
    adapter = wa.get_adapter(exp)
    tb = adapter.binary_folder(exp, scope_on)
    exe = adapter.find_binary(exp, tb)
    if exe is None:
        return (False, 'no existing testbench binary -> build required')
    ref = exe.stat().st_mtime
    roots = _build_source_roots(exp)
    if not roots:
        return (False, 'no build.source_dirs/workdir to compare -> build')
    skip = set(_SOURCE_SKIP_DIRS)
    b = exp.get('build') or {}
    for k in ['scope_on_build_dir', 'scope_off_build_dir', 'build_dir']:
        if b.get(k):
            skip.add(Path(str(b[k])).name)
    newest, npath = _newest_source_mtime(roots, skip)
    if not newest:
        return (False, f'no source files found under {roots} -> build')
    if newest <= ref:
        built = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(ref))
        return (True, f'{exe} (built {built}) newer than all sources')
    changed = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(newest))
    return (False, f'source changed ({changed}): {npath}')
def _cells_range(cells: List[int]) -> Tuple[int, int, int]:
    cs = sorted((int(c) for c in cells))
    start, cap = (cs[0], cs[(-1)])
    step = 1
    if len(cs) > 1:
        diffs = {cs[i + 1] - cs[i] for i in range(len(cs) - 1)}
        if len(diffs) == 1:
            step = diffs.pop()
    return (start, cap, step)
def _latency_cmd(exp: Dict[str, Any], run_dir: Path) -> Tuple[str, str, str]:
    """Return (shell_cmd, search_dir, result_glob) for the latency sweep."""
    ls = exp.get('latency_sweep') or {}
    # Over the resolved cell counts, not the load-point tokens: on a run
    # covering more than one pattern the token is a grid index, so sweeping its
    # range would sweep 1..(number of load points) instead of the cell counts
    # actually being captured.
    adapter = wa.get_adapter(exp)
    start, cap, step = _cells_range(
        [adapter.load_point_cells(exp, tok) for tok in exp['cells']])
    result_glob = ls.get('result_glob', '*_sweep_graphs_avg_*.json')
    drv = ls.get('driver', 'measure')
    if drv == 'cmd':
        cmd = ls['cmd'].format(start=start, cap=cap, step=step, run_dir=str(run_dir))
        search_dir = ls.get('search_dir') or '.'
        return (cmd, search_dir, result_glob)
    perf_dir = ls.get('perf_dir', '.')
    measure_py = ls.get('measure_py') or str(Path(perf_dir) / 'measure.py')
    parts = [sys.executable, measure_py]
    if ls.get('yaml'):
        parts += ['--yaml', str(ls['yaml'])]
    if binary_dir(ls):
        parts += ['--cuphy', binary_dir(ls)]
    if ls.get('vectors'):
        parts += ['--vectors', str(ls['vectors'])]
    if ls.get('target'):
        parts += ['--target', *str(ls['target']).split()]
    if ls.get('freq') is not None:
        parts += ['--freq', str(ls['freq'])]
    if ls.get('power') is not None:
        parts += ['--power', str(ls['power'])]
    parts += ['--start', str(start), '--cap', str(cap), '--step_size', str(ls.get('step_size', step)), '--slots', str(ls.get('slots', 10000)), '--iterations', str(ls.get('iterations', 1))]
    parts += list(ls.get('extra_args') or [])
    inner = ' '.join((shlex.quote(str(x)) for x in parts))
    cmd = '( cd ' + shlex.quote(perf_dir) + ' && ' + inner + ' )'
    search_dir = ls.get('search_dir') or perf_dir
    return (cmd, search_dir, result_glob)
_CELL_KEY_RX = re.compile(r'^\d+\+\d+$')


def _sweep_empty_cells(path: Path) -> Optional[List[str]]:
    """Cell keys in a measure.py sweep JSON that carry no latency samples.

    A testbench that dies (e.g. SIGILL, or cuCtxCreate failing with
    CUDA_ERROR_MPS_MAX_CONNECTIONS_REACHED) still leaves measure.py exiting 0
    and writing a fully-formed result whose per-channel lists are empty, which
    would otherwise reach the analyzer as if it were real data. Every swept
    cell must carry samples: a partially-populated sweep is just as wrong,
    because measure.py derives the cell capacity from the first cell that
    missed its deadline and cannot tell a crash from a genuine breach.

    Returns ``None`` when the file cannot be read or holds no cell entries (so
    the caller leaves such files alone), else the sorted list of empty cells.
    """
    try:
        data = json.loads(path.read_text())
    except Exception:
        return None
    chans = ('PDSCH', 'PUSCH1', 'PUSCH2', 'PDCCH', 'PUCCH1', 'PUCCH2', 'PRACH', 'CSI-RS')
    cells = {k: v for k, v in data.items()
             if isinstance(v, dict) and _CELL_KEY_RX.match(str(k))}
    if not cells:
        return None
    return sorted(k for k, c in cells.items()
                  if not any(isinstance(c.get(ch), list) and c.get(ch) for ch in chans))
def run_latency_sweep(exp: Dict[str, Any], run_dir: Path, dry_run: bool) -> Optional[Path]:
    """Step 1: drive the workload's own latency sweep. Returns its JSON, or None.

    None when the step is disabled, which is not a failure -- the deadline
    analysis then falls back to latencies taken from the captures.
    """
    _section('Step 1: latency sweep (fresh deadline data)')
    ls = exp.get('latency_sweep') or {}
    if not ls.get('enabled', False):
        _log('latency_sweep disabled -> skipping (the deadline axis will be unavailable unless --reuse-latency was given)')
        return
    adapter = wa.get_adapter(exp)
    if len(adapter.patterns(exp)) > 1 and not ls.get('per_pattern'):
        # The sweep is driven by one test config and keys its results by cell
        # count, so on a multi-pattern run every pattern's 8-cell point would
        # read the same deadline -- one pattern's latency reported as all of
        # them. Said out loud here because the number itself looks fine
        # downstream, which is what makes it worth refusing to imply.
        _log('WARNING: this run covers patterns '
             f"{', '.join(adapter.patterns(exp))} but the latency sweep runs one "
             'test config and keys its results by cell count alone -- one '
             "pattern's deadline axis would be applied to all of them")
        _log('latency sweep SKIPPED: sweep each pattern separately '
             '(--patterns <one>) and reuse those sweeps, or set '
             'latency_sweep.per_pattern once the driver keys results by pattern')
        return
    cmd, search_dir, result_glob = adapter.latency_cmd(exp, run_dir)
    dest = run_dir / 'latency_sweep.json'
    _log(f'$ {cmd}')
    if dry_run:
        _log(f'(dry-run) would collect newest {result_glob} from {search_dir} -> {dest}')
        return dest
    sdir = Path(search_dir)
    before = {p: p.stat().st_mtime for p in sdir.glob(result_glob)} if sdir.is_dir() else {}
    t0 = time.time()
    # Keep the sweep console in the run dir: measure.py can exit 0 while every
    # testbench invocation died, and this is the only record of why.
    swlog = run_dir / 'latency_sweep.console.log'
    cmd = f'set -o pipefail; {{ {cmd} ; }} 2>&1 | tee {shlex.quote(str(swlog))}'
    rc = subprocess.run(cmd, shell=True, executable='/bin/bash').returncode
    if rc!= 0:
        raise SystemExit(f'latency sweep failed (rc={rc})')
    cands = [p for p in sdir.glob(result_glob) if p.stat().st_mtime >= t0 - 1 or p not in before]
    if not cands:
        cands = list(sdir.glob(result_glob))
    if not cands:
        raise SystemExit(f'latency sweep produced no {result_glob} under {sdir}; set latency_sweep.search_dir / result_glob')
    newest = max(cands, key=lambda p: p.stat().st_mtime)
    empty = adapter.sweep_empty_points(exp, newest)
    if empty:
        raise SystemExit(f'latency sweep reported success but {newest.name} has no latency samples for {len(empty)} cell(s): {", ".join(empty)} -- the testbench failed on those cells; check {swlog.name} for e.g. "Illegal instruction", "CUDA_ERROR_MPS_MAX_CONNECTIONS_REACHED" or "no successful run is done"')
    if adapter.emits_analyzer_sweep(exp):
        shutil.copy2(newest, dest)
    else:
        # The driver's native result is not the analyzer's sweep
        # schema, so it is translated rather than copied.
        adapter.write_analyzer_sweep(exp, adapter.parse_latency_sweep(exp, newest), dest)
    _log(f'fresh latency sweep: {newest} -> {dest}')
    orig = run_dir / newest.name
    try:
        if orig.resolve()!= dest.resolve():
            shutil.copy2(newest, orig)
        exp['_sweep_original'] = str(orig)
    except OSError:
        exp['_sweep_original'] = str(newest)
        return dest
    return dest
def _sweep_for_cdf(exp: Dict[str, Any], run_dir: Path) -> Optional[str]:
    """A use-case-tagged sweep json for compare.py (it reads F01/F08/... from
    the filename, so the renamed latency_sweep.json won't do).

    None when the workload has no such tagged sweep (then there is no CDF).
    """
    glob = wa.get_adapter(exp).tagged_sweep_glob(exp)
    if not glob:
        return None
    src = exp.get('_sweep_original')
    if src and Path(src).exists():
        return src
    cands = sorted(run_dir.glob(glob), key=lambda p: p.stat().st_mtime)
    return str(cands[(-1)]) if cands else None
def run_latency_cdf(exp: Dict[str, Any], run_dir: Path, dry_run: bool) -> Optional[Path]:
    """Render a latency CDF png from the sweep json via perf/compare.py.

    compare.py infers the use case from the sweep filename and writes
    ``compare-<date>.png`` into its cwd (no -o), so we run it in the run dir and
    rename the result to ``latency_cdf_<label>.png``.
    """
    _section('Step 1b: latency CDF (compare.py)')
    ls = exp.get('latency_sweep') or {}
    meas = exp.get('measure') or {}
    perf_dir = ls.get('perf_dir') or meas.get('perf_dir') or '.'
    compare_py = ls.get('compare_py') or str(Path(perf_dir) / 'compare.py')
    if not Path(compare_py).expanduser().exists():
        _log(f'compare.py not found ({compare_py}) -> skipping latency CDF')
        return
    src = _sweep_for_cdf(exp, run_dir)
    if not src:
        _log(f'no use-case-tagged sweep json ({wa.get_adapter(exp).tagged_sweep_glob(exp) or "n/a for this workload"}) in {run_dir} -> skipping latency CDF')
        return
    out_png = run_dir / f"latency_cdf_{exp['label']}.png"
    parts = [sys.executable, str(compare_py), '--filename', str(src)]
    cdf_cells = ls.get('cdf_cells')
    if cdf_cells:
        cells_list = cdf_cells if isinstance(cdf_cells, list) else [str(cdf_cells)]
        parts += ['--cells', *[str(c) for c in cells_list]]
    parts += [str(a) for a in ls.get('cdf_extra_args') or []]
    _log('$ ' + ' '.join((shlex.quote(p) for p in parts)) + f'   (cwd={run_dir})')
    if dry_run:
        _log(f'(dry-run) would write CDF -> {out_png}')
        return out_png
    before = {p: p.stat().st_mtime for p in run_dir.glob('compare-*.png')}
    t0 = time.time()
    rc = subprocess.run(parts, cwd=str(run_dir)).returncode
    if rc!= 0:
        _log(f'WARNING: latency CDF generation failed (rc={rc}); is matplotlib installed?')
        return
    pngs = [p for p in run_dir.glob('compare-*.png') if p.stat().st_mtime >= t0 - 1 or p not in before]
    if not pngs:
        pngs = list(run_dir.glob('compare-*.png'))
    if not pngs:
        _log('compare.py produced no png -> skipping')
        return
    newest = max(pngs, key=lambda p: p.stat().st_mtime)
    if newest.resolve()!= out_png.resolve():
        shutil.move(str(newest), str(out_png))
    _log(f'latency CDF: {out_png}')
    return out_png
def _acquire_study_lock(out_root: Path, label: str) -> None:
    """Refuse to start when another study for this label is already running.

    Two concurrent studies drive the same testbench and share one
    ``testBenches/perf`` sweep JSON, so they both corrupt that file AND exhaust
    the GPU's device-connection pool -- cuCtxCreate then fails with
    CUDA_ERROR_MPS_MAX_CONNECTIONS_REACHED and the testbench aborts per cell,
    which looks like a workload failure rather than a collision.
    """
    lock = out_root / f'{label}.lock'
    try:
        prev = int(lock.read_text().split()[0])
    except Exception:
        prev = None
    if prev is not None and prev != os.getpid() and Path(f'/proc/{prev}').exists():
        raise SystemExit(f'another run_all study for label {label!r} is already running (pid {prev}, lock {lock}); wait for it or kill it first -- two concurrent studies corrupt the shared sweep JSON and exhaust the GPU device-connection pool (CUDA_ERROR_MPS_MAX_CONNECTIONS_REACHED)')
    lock.write_text(f'{os.getpid()} {time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}\n')
    atexit.register(lambda: lock.unlink(missing_ok=True))


def _latency_cache_path(out_root: Path, label: str) -> Path:
    """Stable, run-dir-independent cache for a label\'s latency sweep."""
    return out_root / f'{label}_latency_sweep.json'
def _sweep_is_usable(path: Path) -> bool:
    """Whether a sweep JSON may be reused as the deadline axis.

    Guards resume/--reuse-latency the same way the fresh-sweep path is guarded:
    a sweep whose cells are empty shells (testbench aborted per cell) is worse
    than no sweep at all, because reusing it silently hands empty latency data
    to the analyzer. So is one that cannot be read or holds no cells at all.
    """
    return _sweep_empty_cells(path) == []


def _find_prior_latency(out_root: Path, label: str, run_dir: Path) -> Optional[Path]:
    """Newest reusable latency_sweep.json for resume.

    Looks in (1) the chosen run dir, (2) the label cache, and (3) every sibling
    ``<label>_*`` run dir, so resume reuses a completed sweep even when it lands
    in a different (e.g. newer but latency-less) run dir than the one that
    produced it. Sweeps with empty cells are ignored so resume re-runs them
    rather than inheriting garbage.
    """
    cur = run_dir / 'latency_sweep.json'
    if cur.exists() and _sweep_is_usable(cur):
        return cur
    cands = []
    cache = _latency_cache_path(out_root, label)
    if cache.exists():
        cands.append(cache)
    for d in out_root.glob(f'{label}_*'):
        f = d / 'latency_sweep.json'
        if f.exists():
            cands.append(f)
    cands = [p for p in cands if _sweep_is_usable(p)]
    if not cands:
        return
    return max(cands, key=lambda p: p.stat().st_mtime)
def _resolve_latency_source(arg: str, out_root: Path, label: str) -> Tuple[Path, Optional[Path]]:
    """Resolve a --reuse-latency / --reuse-latency-run argument to a usable
    latency sweep.

    ``arg`` may be:
      * a latency-sweep JSON file (``latency_sweep.json`` or a use-case-tagged
        ``*_sweep_graphs_avg_*.json``),
      * a run directory (uses its ``latency_sweep.json``), or
      * a bare label (the newest ``<label>_*`` run dir under ``out_root`` that
        holds a latency sweep).

    Returns ``(latency_json, tagged_json | None)`` where ``tagged_json`` is the
    use-case-tagged sweep (needed by compare.py for the CDF) when discoverable.
    """
    p = Path(arg).expanduser()
    if p.is_file():
        if '_sweep_graphs_avg_' in p.name:
            return (p, p)
        sibs = sorted(p.parent.glob('*_sweep_graphs_avg_*.json'), key=lambda x: x.stat().st_mtime)
        return (p, sibs[(-1)] if sibs else None)
    cand_dir: Optional[Path] = None
    if p.is_dir():
        cand_dir = p
    else:
        matches = [d for d in out_root.glob(f'{arg}_*') if d.is_dir() and (d / 'latency_sweep.json').exists()]
        if not matches:
            matches = [d for d in out_root.glob(f'{arg}_*') if d.is_dir()]
        if matches:
            cand_dir = max(matches, key=lambda d: d.stat().st_mtime)
    if cand_dir is None:
        raise SystemExit(f'--reuse-latency: could not resolve {arg!r} to a JSON file, run dir, or label under {out_root}')
    tagged_list = sorted(cand_dir.glob('*_sweep_graphs_avg_*.json'), key=lambda x: x.stat().st_mtime)
    tagged = tagged_list[(-1)] if tagged_list else None
    lj = cand_dir / 'latency_sweep.json'
    if not lj.exists():
        if tagged:
            lj = tagged
        else:
            raise SystemExit(f'--reuse-latency: no latency_sweep.json or *_sweep_graphs_avg_*.json under {cand_dir}')
    empty = _sweep_empty_cells(lj)
    if empty is None:
        raise SystemExit(f'--reuse-latency: {lj} could not be read or holds no cell entries -- re-run the sweep instead of reusing it')
    if empty:
        raise SystemExit(f'--reuse-latency: {lj} has no latency samples for {len(empty)} cell(s): {", ".join(empty)} -- that sweep\'s testbench failed, re-run the sweep instead of reusing it')
    return (lj, tagged)
def _sweep_cell_key(cells: int) -> str:
    """The per-load-point key used inside a *_sweep_graphs_avg_* JSON (e.g. 5 ->
    '05+00')."""
    return f'{int(cells):02d}+00'
def _merge_sweep_file(base: Path, new: Path, cells: List[int]) -> int:
    """Merge the per-cell entries for ``cells`` from ``new`` into ``base``.

    Returns the number of cell entries merged, or -1 if a parse error forced a
    whole-file copy instead. The sweep JSON is keyed per load point (e.g.
    ``05+00``) plus ``testConfig`` / ``constraints`` metadata, so re-running a
    subset and merging keeps the untouched cells intact.
    """
    try:
        bj = json.loads(base.read_text())
        nj = json.loads(new.read_text())
    except Exception as e:
        _log(f'WARNING: could not merge sweep ({e}); copying {new} over {base}')
        shutil.copy2(new, base)
        return (-1)
    n = 0
    for c in cells:
        k = _sweep_cell_key(c)
        if k in nj:
            bj[k] = nj[k]
            n += 1
        else:
            _log(f'WARNING: rerun sweep has no entry {k} (cell {c}); leaving prior value')
    base.write_text(json.dumps(bj))
    return n
def rerun_latency_sweep(exp: Dict[str, Any], run_dir: Path, out_root: Path, dry_run: bool, cells: List[int]) -> Optional[Path]:
    """Re-run the latency sweep for ``cells`` only and merge the result into the
    existing latency_sweep.json (and the use-case-tagged sweep for the CDF)."""
    _section(f'Step 1: latency sweep RE-RUN (cells {cells})')
    ls = exp.get('latency_sweep') or {}
    if not ls.get('enabled', False):
        _log('latency_sweep.enabled=false -> cannot re-run latency')
        return
    adapter = wa.get_adapter(exp)
    cmd, search_dir, result_glob = adapter.latency_cmd(exp, run_dir)
    dest = run_dir / 'latency_sweep.json'
    _log(f'$ {cmd}')
    if dry_run:
        _log(f'(dry-run) would re-run latency for cells {cells} and merge into {dest}')
        return dest
    sdir = Path(search_dir)
    before = {p: p.stat().st_mtime for p in sdir.glob(result_glob)} if sdir.is_dir() else {}
    t0 = time.time()
    rc = subprocess.run(cmd, shell=True, executable='/bin/bash').returncode
    if rc != 0:
        raise SystemExit(f'latency re-run failed (rc={rc})')
    cands = [p for p in sdir.glob(result_glob) if p.stat().st_mtime >= t0 - 1 or p not in before]
    if not cands:
        cands = list(sdir.glob(result_glob))
    if not cands:
        raise SystemExit(f'latency re-run produced no {result_glob} under {sdir}')
    newest = max(cands, key=lambda p: p.stat().st_mtime)
    if not dest.exists():
        prior = _find_prior_latency(out_root, exp['label'], run_dir)
        if prior and prior.resolve() != dest.resolve():
            shutil.copy2(prior, dest)
    if dest.exists():
        merged = adapter.merge_sweep_file(exp, dest, newest, cells)
        if merged >= 0:
            _log(f'merged {merged} cell(s) from {newest} -> {dest}')
    else:
        shutil.copy2(newest, dest)
        _log(f'no prior latency sweep; using re-run output {newest} -> {dest}')
    tagged = run_dir / newest.name
    if tagged.exists() and tagged.resolve() != newest.resolve():
        adapter.merge_sweep_file(exp, tagged, newest, cells)
    else:
        shutil.copy2(newest, tagged)
    exp['_sweep_original'] = str(tagged)
    try:
        shutil.copy2(dest, _latency_cache_path(out_root, exp['label']))
    except OSError:
        pass
    return dest
def _purge_rerun_artifacts(exp: Dict[str, Any], run_dir: Path, cells: List[int], what: set, passes: List[str], dry_run: bool) -> None:
    """Remove the targeted capture artifacts for ``cells`` so a resume-style
    re-run regenerates exactly the requested data (nsys and/or ncu).

    Only the selected artifacts are deleted; everything else in the cell dir is
    left in place and skipped by the resume logic, so e.g. ``--rerun ncu`` keeps
    the existing nsys passes.
    """
    label = exp['label']
    for c in cells:
        cdir = rcs._cell_dir(run_dir, label, c, exp)
        if not cdir.exists():
            _log(f'rerun: {cdir} does not exist yet -> will be collected fresh')
            continue
        victims: List[Path] = []
        if 'nsys' in what:
            for p in passes:
                victims += [cdir / f'{p}.sqlite', cdir / f'{p}.nsys-rep']
            if (exp.get('_power') or {}).get('enabled'):
                victims.append(cdir / 'power.csv')
        if 'ncu' in what:
            victims.append(cdir / 'ncu.ncu-rep')
            victims += list(cdir.glob('*.ncu-rep'))
            victims += list(cdir.glob('*ncu*.csv'))
        if 'pc_sampling' in what:
            victims.append(cdir / 'pcsampling_stalls.csv')
            victims += list(cdir.glob('*pcsampling.dat'))
        if 'parity' in what:
            pdir = cdir / 'parity'
            if pdir.is_dir():
                victims += [p for p in pdir.rglob('*') if p.is_file()]
        for v in sorted(set(victims)):
            if v.exists():
                _log(f'rerun: removing {v}')
                if not dry_run:
                    try:
                        v.unlink()
                    except OSError as e:
                        _log(f'  could not remove {v}: {e}')
def _captures_complete(exp: Dict[str, Any], run_dir: Path, passes: List[str]) -> bool:
    """True if every selected pass .sqlite and each cell's ncu report already
    exist under run_dir (so captures can be skipped entirely on resume)."""
    label = exp['label']
    for cells in exp['cells']:
        cdir = rcs._cell_dir(run_dir, label, cells, exp)
        for p in passes:
            if not (cdir / f'{p}.sqlite').exists():
                return False
        if not rcs._ncu_outputs_exist(exp, cdir):
            return False
    return True
# ---------------------------------------------------------------------------
# post-analysis steps
# ---------------------------------------------------------------------------
#
# Declared as data and run by run_common._run_step; see there for what the
# policies mean.

#: The dashboard, drawn from the measurement document alone.
STEP_DASHBOARD = Step(
    tag='5', title='dashboard', timing='dashboard',
    script='plot_measurement.py',
    argv=lambda c: [str(c.measurement_json), '-o',
                    str(c.run_dir / f'dashboard_{c.label}.html')],
    policy=REQUIRED,
    on_ok=lambda c: _log(f'dashboard: {c.run_dir / f"dashboard_{c.label}.html"}'),
    on_fail=lambda c, rc: _log(
        f'ERROR: dashboard failed (rc={rc}); is bokeh installed?'),
)


def main(argv: Optional[List[str]]=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__ + (_ext.PIPELINE_DOC if _ext else ''),
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--experiment', required=True, help='experiment JSON (see experiments/experiment.du.gb203-rtxpro4500.72a.json)')
    ap.add_argument('--overlay', action='append', default=[], metavar='FILE',
                    help='JSON deep-merged over the experiment, for one arm of a '
                         'comparison (a build, a platform, a pattern); repeatable, '
                         'applied in order. Renames the label unless the overlay '
                         'sets one. See common/experiment_overlay.py')
    ap.add_argument('--set', action='append', default=[], dest='sets', metavar='KEY=VALUE',
                    help='set one experiment field, e.g. --set build.build_dir=/x; '
                         'VALUE is JSON when it parses. Needs an overlay or '
                         '--set label=NAME so the arm gets its own run dirs')
    ap.add_argument('--sdk-root', default=None, help='override experiment sdk_root (expands {sdk_root} in all string fields: measure/latency/build paths). Example: --sdk-root /path/to/sdk')
    ap.add_argument('--out-dir', default=_layout.runs_dir(), help='root for run dirs (default: runs/ in the tool directory, or in the working directory for an installed copy)')
    ap.add_argument('--cells', nargs='+', default=None, metavar='N',
                    help='cell counts to run, overriding the experiment; '
                         '--cells 8 runs the single-cell case, --cells 4 8 12 '
                         '(or --cells 4,8,12) a sweep')
    ap.add_argument('--patterns', nargs='+', default=None, metavar='NAME',
                    help='patterns to run, by name or by the slug used for the '
                         'capture dir; combines with --cells to pick one cell '
                         'count of one pattern')
    ap.add_argument('--run-dir', default=None, help='explicit run dir (default: <out-dir>/<label>_<UTC>)')
    ap.add_argument('--resume', action='store_true', help='reuse the latest existing run dir for this label (or --run-dir) and SKIP steps whose outputs already exist (latency sweep, per-pass captures, ncu). Saves time when re-running after a late-stage failure.')
    ap.add_argument('--passes', nargs='+', default=None, help='subset of nsys passes, e.g. --passes 1 2')
    ap.add_argument('--gpu-metrics-frequency', type=int, default=None, metavar='HZ',
                    help=f'nsys GPU-metrics sampling rate for every pass, in Hz '
                         f'(default: the experiment\'s gpu_metrics_frequency, else '
                         f'{rcs.GPU_METRICS_FREQUENCY_HZ}); a pass in the experiment\'s '
                         f'pass_frequency keeps its own rate')
    ap.add_argument('--reuse-latency', default=None, help='reuse a latency sweep instead of regenerating. Accepts a JSON file (latency_sweep.json or *_sweep_graphs_avg_*.json), a run directory, or a bare label (newest <label>_* run dir under --out-dir).')
    ap.add_argument('--reuse-latency-run', default=None, help='reuse the latency sweep from another run dir or label under --out-dir (same as passing that run dir to --reuse-latency)')
    ap.add_argument('--skip-latency', action='store_true', help='skip Step 1 entirely (deadline axis unavailable)')
    ap.add_argument('--rerun-cells', nargs='+', type=int, default=None, help='re-collect data for ONLY these cell counts, forcing a re-run even when outputs already exist. Operates on the existing run dir (--run-dir or the latest <label>_* under --out-dir). Use --rerun to choose what to re-collect.')
    ap.add_argument('--rerun', nargs='+', choices=['latency', 'nsys', 'ncu', 'pc_sampling', 'pcsampling', 'parity', 'all'], default=None, help="what to re-collect for --rerun-cells (default: nsys ncu). 'latency' re-runs the sweep over those cells and merges the result into the existing latency JSON; 'nsys'/'ncu' re-capture just those passes for the selected cells; 'pc_sampling' re-runs ONLY the CUPTI live warp-stall pass (deletes pcsampling_stalls.csv + dumps and re-collects), leaving nsys/ncu in place; 'parity' re-runs ONLY the standalone per-channel NSYS<->NCU warp-stall parity captures (deletes the cell's parity/ subtree and re-collects), leaving nsys/ncu in place; 'all' = latency+nsys+ncu+pc_sampling+parity.")
    ap.add_argument('--skip-preflight', action='store_true')
    ap.add_argument('--no-install-deps', action='store_true', help='don\'t auto-install missing python deps (numpy/pandas/bokeh/pyyaml); only warn')
    ap.add_argument('--skip-captures', action='store_true', help='skip Step 2 (e.g. captures already in --run-dir)')
    ap.add_argument('--skip-ncu', action='store_true', help='skip Nsight Compute capture for this run (the nsys passes still carry the utilization decomposition; loses per-kernel occupancy / roofline). Overrides ncu.enabled in the experiment.')
    ap.add_argument('--skip-parity', action='store_true', help='skip the standalone per-channel NSYS<->NCU warp-stall parity captures for this run. Overrides stall_parity.enabled in the experiment.')
    ap.add_argument('--skip-cdf', action='store_true', help='skip the latency CDF png (perf/compare.py)')
    ap.add_argument('--no-dashboard', action='store_true')
    ap.add_argument('--skip-build', action='store_true', help='don\'t auto-recompile; use the experiment\'s cuphy paths as-is')
    ap.add_argument('--force-build', action='store_true', help='always recompile, even if no source files changed since the last build')
    ap.add_argument('--capture-slots', type=int, default=None, help='slots for nsys/ncu metric collection (default: one TDD pattern)')
    ap.add_argument('--keep-going', action='store_true', help='continue past a failed capture step')
    ap.add_argument('--dry-run', action='store_true', help='print every command, execute nothing')
    if _ext:
        _ext.add_arguments(ap)
    args = ap.parse_args(argv)
    if _ext and args.clock_sweep and not _ext.in_clock_sweep():
        return _ext.delegate_clock_sweep(args, argv)
    exp = rcs._load_experiment(args.experiment, sdk_root=args.sdk_root,
                               cells=rcs._parse_cells(args.cells),
                               patterns=args.patterns,
                               overlays=args.overlay, sets=args.sets,
                               gpu_metrics_frequency=args.gpu_metrics_frequency)
    adapter = wa.get_adapter(exp)
    if args.skip_ncu:
        exp['_ncu']['enabled'] = False
        if isinstance(exp.get('ncu'), dict):
            exp['ncu']['enabled'] = False
        _log('--skip-ncu: Nsight Compute disabled for this run')
    if args.skip_parity and exp.get('_parity'):
        exp['_parity']['enabled'] = False
        _log('--skip-parity: per-channel NSYS<->NCU warp-stall parity captures disabled for this run')
    apply_sm_allocation_target(exp)
    label = exp['label']
    out_root = Path(args.out_dir).resolve()
    if args.rerun and not args.rerun_cells:
        ap.error('--rerun requires --rerun-cells (which cell counts to re-collect)')
    reuse_arg = args.reuse_latency or args.reuse_latency_run
    rerun_cells = sorted(set((int(c) for c in args.rerun_cells))) if args.rerun_cells else None
    rerun_mode = rerun_cells is not None
    rerun_what: set = set()
    if rerun_mode:
        rerun_what = set(args.rerun or ['nsys', 'ncu'])
        if 'pcsampling' in rerun_what:
            rerun_what.discard('pcsampling')
            rerun_what.add('pc_sampling')
        if 'all' in rerun_what:
            rerun_what = {'latency', 'nsys', 'ncu', 'pc_sampling', 'parity'}
        orig_cells = list(exp['cells'])
        unknown = [c for c in rerun_cells if c not in orig_cells]
        if unknown:
            _log(f'rerun: cells {unknown} are not in the experiment cells {orig_cells}; they will be collected fresh')
        exp['cells'] = rerun_cells
    reuse_existing = args.resume or rerun_mode
    if args.run_dir:
        run_dir = Path(args.run_dir).resolve()
    else:
        if reuse_existing:
            prior = [p for p in out_root.glob(f'{label}_*') if p.is_dir()]
            def _progress(d: Path) -> int:
                """How much completed work a run dir holds (captures + latency)."""
                n = 1 if (d / 'latency_sweep.json').exists() else 0
                base = d / label
                if base.is_dir():
                    n += sum((1 for _ in base.glob('*/*.sqlite')))
                return n
            _tag = 'rerun' if rerun_mode else 'resume'
            with_progress = [p for p in prior if _progress(p) > 0]
            if with_progress:
                run_dir = max(with_progress, key=lambda p: (_progress(p), p.stat().st_mtime))
                _log(f'{_tag}: reusing run dir {run_dir} (progress={_progress(run_dir)} artifacts)')
            else:
                if prior:
                    run_dir = max(prior, key=lambda p: p.stat().st_mtime)
                    _log(f'{_tag}: reusing latest run dir {run_dir} (no artifacts yet)')
                else:
                    stamp = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
                    run_dir = out_root / f'{label}_{stamp}'
                    _log(f'{_tag}: no prior run dir found -> starting fresh')
        else:
            stamp = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
            run_dir = out_root / f'{label}_{stamp}'
    run_dir.mkdir(parents=True, exist_ok=True)
    _acquire_study_lock(out_root, label)
    (run_dir / eo.snapshot_name(label)).write_text(json.dumps(exp, indent=1, default=str) + '\n')
    passes = rcs._selected_passes(exp, args.passes)
    if not passes:
        ap.error('no passes selected')
    _section('run_all: GPU utilization')
    _log(f'experiment : {Path(args.experiment).resolve()}')
    _log(f'label      : {label}')
    _log(f'run dir    : {run_dir}')
    # Only announced off the default so every pre-adapter experiment's transcript
    # is unchanged.
    if wa.workload_name(exp) != wa.DEFAULT_WORKLOAD:
        _log(f'workload   : {wa.workload_name(exp)} -- {adapter.describe(exp)}')
    _log(f"cells      : {exp['cells']}")
    _log(f"passes     : {','.join(passes)}")
    _log(f"ncu        : {('on' if exp['_ncu']['enabled'] else 'off')}")
    _log(f"pcsampling : {('on (CUPTI live warp-stall)' if (exp.get('_pcsampling') or {}).get('enabled') else 'off')}")
    _parity = exp.get('_parity') or {}
    if _parity.get('enabled'):
        _pcells = _parity.get('cells') or ([max(exp['cells'])] if exp.get('cells') else [])
        _nextra = len(_parity.get('channels') or []) * len(_parity.get('wsr_passes') or []) * len(_pcells)
        _log(f"parity     : on (NSYS<->NCU per-channel: {','.join(_parity.get('channels') or [])} @ cells {_pcells}; ~{_nextra} extra nsys captures)")
    else:
        _log('parity     : off')
    if rerun_mode:
        need_latency = 'latency' in rerun_what
        need_captures = bool(rerun_what & {'nsys', 'ncu', 'pc_sampling', 'parity'})
        _log(f"rerun       : cells {rerun_cells} -> {'+'.join(sorted(rerun_what))}")
    else:
        need_latency = not (args.skip_latency or reuse_arg)
        need_captures = not args.skip_captures
    skip_existing = args.resume or rerun_mode
    build_auto = bool((exp.get('build') or {}).get('enabled')) and (not args.skip_build)
    plen = _pattern_len(exp)
    cap_slots = args.capture_slots if args.capture_slots else plen
    if exp.get('measure') is not None:
        exp['measure']['slots'] = cap_slots
        exp['measure']['ncu_slots'] = cap_slots
        _log(f'capture slots : {cap_slots} (single pattern; tdd pattern_len={plen}) for nsys+ncu')
    else:
        _log(f'capture slots : controlled by workload_cmd (wrap driver); single pattern would be {cap_slots} slots')
    _log(f"auto-build    : {('on' if build_auto else 'off')}")
    t_start = time.time()
    preflight_ok = True
    if not args.skip_preflight:
        with _timed('preflight'):
            preflight_ok = preflight(exp, need_captures=need_captures, need_latency=need_latency, build_auto=build_auto, install_deps=not args.no_install_deps and (not args.dry_run), pcs_build=True, force_build=args.force_build, dry_run=args.dry_run)
        if not preflight_ok and (not args.dry_run):
            _print_timing_summary(time.time() - t_start)
            return 2
    if rerun_mode and 'latency' in rerun_what:
        if build_auto:
            _section('Step 1a: recompile scope OFF (clean latency)')
            with _timed('build scope OFF'):
                tb = build_testbench(exp, scope_on=False, dry_run=args.dry_run, force=args.force_build)
            if tb:
                set_binary_dir(exp.setdefault('latency_sweep', {}), tb)
        with _timed('latency rerun'):
            lat = rerun_latency_sweep(exp, run_dir, out_root, args.dry_run, exp['cells'])
        exp['sweep_json'] = str(lat) if lat else None
    elif rerun_mode:
        _section('Step 1: latency sweep (reuse existing for re-run)')
        existing = _find_prior_latency(out_root, label, run_dir)
        if existing:
            dest = run_dir / 'latency_sweep.json'
            if not args.dry_run and existing.resolve() != dest.resolve():
                shutil.copy2(existing, dest)
            exp['sweep_json'] = str(dest)
            _log(f'rerun: keeping existing latency sweep {existing} (not in --rerun)')
        else:
            exp['sweep_json'] = None
            _log('rerun: no existing latency sweep found; deadline axis unavailable')
    elif reuse_arg:
        _section('Step 1: latency sweep (reused)')
        lat, tagged = _resolve_latency_source(reuse_arg, out_root, label)
        dest = run_dir / 'latency_sweep.json'
        if not args.dry_run and lat.resolve() != dest.resolve():
            shutil.copy2(lat, dest)
        _log(f'reusing latency sweep: {lat} -> {dest}')
        exp['sweep_json'] = str(dest)
        exp['_sweep_original'] = str(tagged) if tagged else str(lat)
        if tagged and (not args.dry_run):
            t_dest = run_dir / Path(tagged).name
            try:
                if Path(tagged).resolve() != t_dest.resolve():
                    shutil.copy2(tagged, t_dest)
                exp['_sweep_original'] = str(t_dest)
            except OSError:
                pass
    else:
        if args.skip_latency:
            _section('Step 1: latency sweep (fresh deadline data)')
            _log('Step 1 skipped (--skip-latency); deadline axis unavailable')
            exp['sweep_json'] = None
        else:
            if args.resume and _find_prior_latency(out_root, label, run_dir) is not None:
                _section('Step 1: latency sweep (fresh deadline data)')
                prior = _find_prior_latency(out_root, label, run_dir)
                dest = run_dir / 'latency_sweep.json'
                _log(f'resume: reusing prior latency sweep {prior} (skipping sweep + scope-OFF build)')
                if not args.dry_run and prior.resolve()!= dest.resolve():
                        shutil.copy2(prior, dest)
                exp['sweep_json'] = str(dest)
            else:
                if build_auto:
                    _section('Step 1a: recompile scope OFF (clean latency)')
                    with _timed('build scope OFF'):
                        tb = build_testbench(exp, scope_on=False, dry_run=args.dry_run, force=args.force_build)
                    if tb:
                        set_binary_dir(exp.setdefault('latency_sweep', {}), tb)
                with _timed('latency sweep'):
                    lat = run_latency_sweep(exp, run_dir, args.dry_run)
                exp['sweep_json'] = str(lat) if lat else None
                if lat and (not args.dry_run):
                        try:
                            shutil.copy2(lat, _latency_cache_path(out_root, label))
                        except OSError:
                            pass
    if exp.get('sweep_json') and (not args.skip_cdf):
            with _timed('latency CDF'):
                run_latency_cdf(exp, run_dir, args.dry_run)
    manifest_path = run_dir / f'manifest_{label}.json'
    if need_captures:
        if rerun_mode:
            _section(f'rerun: purge {"+".join(sorted(rerun_what & {"nsys", "ncu", "pc_sampling", "parity"}))} artifacts for cells {exp["cells"]}')
            _purge_rerun_artifacts(exp, run_dir, exp['cells'], rerun_what, passes, args.dry_run)
        captures_done = skip_existing and (not args.dry_run) and _captures_complete(exp, run_dir, passes)
        if build_auto:
            _section('Step 2a: recompile scope ON (nsight metric collection)')
            if captures_done:
                _log('resume: all capture artifacts present -> skipping scope-ON build')
            else:
                with _timed('build scope ON'):
                    tb = build_testbench(exp, scope_on=True, dry_run=args.dry_run, force=args.force_build)
                if tb and exp.get('measure') is not None:
                        set_binary_dir(exp['measure'], tb)
                # Post-build guard: a build can report success yet produce a scope-OFF
                # binary when the (deployed) source tree predates the CUPHY_PHY_CHANNELS
                # scope -- e.g. a stale testBenches/CMakeLists.txt without the
                # ENABLE_CUPHY_PHY_SCOPE option, so -DENABLE_CUPHY_PHY_SCOPE=ON lands as an
                # inert UNINITIALIZED cache var and USE_CUPHY_PHY_SCOPE is never defined.
                # nsys --capture-range=nvtx then silently records nothing ("No reports were
                # generated"). Verify the actual binary and fail fast with the fix rather
                # than discovering it only after a full (report-less) capture sweep.
                if (not args.dry_run) and exp.get('nvtx_range') and (not exp.get('capture_range')):
                    scoped = adapter.verify_scope(exp, tb)
                    if scoped is False:
                        raise SystemExit(adapter.scope_failure_message(exp, tb))
                    elif scoped is None:
                        _log(f"WARN: could not locate the scope-ON testbench binary under {tb} to verify the {exp.get('nvtx_range')} NVTX scope")
        _section('Step 2-3: captures + manifest')
        if args.dry_run and rerun_mode:
            _log(f'(dry-run) rerun: the {"+".join(sorted(rerun_what & {"nsys", "ncu", "pc_sampling", "parity"}))} artifacts listed under "purge" above would be removed first, so the plan below would RE-COLLECT them (the SKIP lines reflect the pre-purge state).')
        if args.dry_run:
            for desc, cmd in rcs.build_plan(exp, run_dir, passes, skip_existing=skip_existing, dry_run=True):
                if desc.startswith('---'):
                    print(f'  {desc}')
                else:
                    print(f"    [{desc}] {cmd or '(skip: exists)'}")
            _log('(dry-run) would assemble manifest from produced files')
        else:
            with _timed('captures + manifest'):
                rcs.run_live(exp, run_dir, passes, manifest_path, args.keep_going, skip_existing=skip_existing)
    else:
        _section('Step 2-3: manifest (captures skipped)')
        if not args.dry_run:
            with _timed('manifest'):
                rcs.run_assemble(exp, run_dir, manifest_path)
    if args.dry_run:
        _log('dry-run complete (no analysis without captures)')
        preflight_recap()
        _print_timing_summary(time.time() - t_start)
        # A dry run is the validation mode, so its exit code answers the
        # question it was asked: the plan printed, but preflight said this
        # host cannot execute it.
        return 0 if preflight_ok else 2
    _section('Step 4: analysis')
    with _timed('analysis'):
        rcs.run_analysis(manifest_path, run_dir, label)
    measurement_json = run_dir / f'measurement_{label}.json'
    sctx = StepCtx(measurement_json=measurement_json,
                   run_dir=run_dir, label=label, dry_run=args.dry_run)
    ok = _ext.run(args, sctx) if _ext else True
    dashboard_ok = args.no_dashboard or _run_step(
        _ext.STEP_DASHBOARD if _ext else STEP_DASHBOARD, sctx)
    _section('done')
    _log(f'all outputs in: {run_dir}')
    preflight_recap()
    _print_timing_summary(time.time() - t_start)
    # The extension sets the exit code first: whether a run that produced
    # artifacts nevertheless failed is a question only the steps it
    # contributed can answer. A failed audit (3) outranks a missing dashboard.
    rc = _ext.finish(args, sctx, ok) if _ext else 0
    if rc == 0 and not dashboard_ok:
        _log('RUN COMPLETED WITHOUT A DASHBOARD -- the documents above were '
             'written, but the dashboard step failed.')
        return 4
    return rc
if __name__ == '__main__':
    raise SystemExit(main())
