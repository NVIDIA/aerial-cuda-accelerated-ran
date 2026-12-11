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

"""Orchestrate the 6-pass GPU-utilization capture sweep + analysis.

For each experiment and each workload size (cell count) this drives the six
Nsight Systems passes from ``nsys_config/`` (core,
L1/L2, SOL-compute, SOL-memory, and the two SM-execution-pipe passes pass5/pass6
that feed the per-pipe instruction-throughput panels) (plus an optional Nsight
Compute capture), lays the results out in a predictable directory tree,
assembles the analyzer manifest, and (optionally) runs ``utilization_analyzer.py``
to produce the measurement document.

Three modes:

  stage     Emit a self-contained ``capture_plan.sh`` with the exact per-cell x
            per-pass commands AND the matching analyzer manifest (predicted
            paths). Nothing is executed -- copy the script to the GPU host and
            run it there. Best when capture happens on a different machine/time.

  live      Execute every capture command on THIS host (must have the GPU,
            nsys/ncu and the workload installed), export each pass to SQLite,
            assemble the manifest from what was produced, and optionally
            analyze. One command, capture -> answer.

  assemble  Don't capture; just scan an existing capture directory and build
            the analyzer manifest from the pass*.sqlite / ncu*.ncu-rep files it
            finds. Pair with a prior ``stage`` + manual run, then ``--analyze``.

Two nsys capture drivers (how the workload is profiled):

  wrap      (default) This script runs ``nsys profile ... -o <out> <workload>``
            itself, so output paths are deterministic. Needs ``workload_cmd``
            in the experiment (``{cells}`` is substituted per load point).

  measure   Replicate the existing cuBB flow: run ``measure.py`` (which invokes
            nsys internally) once per pass, then move the newest produced
            ``profiler-*.nsys-rep`` into place. Needs a ``measure`` block.

Nsight Compute is captured per cell count too (when ``ncu.enabled``), via one
of two ncu drivers:

  wrap                 (default) build ``ncu <args> -o <celldir>/ncu <workload>``
                       with the proven arg shape (mirrors run_ncu_profiling:
                       --set full, --graph-profiling node, kernel-regex filter,
                       --clock-control none), plus an optional explicit
                       ``--metrics`` union (e.g. the L2 R/W direction split that
                       --set full omits on GB203).
  run_ncu_profiling    delegate to tools/ncuChannelProfiling/run_ncu_profiling.py
                       (per-channel / per-TV) and copy the reports into the
                       cell dir. The cell dimension lives in the TV/config.

The resulting ``.ncu-rep`` files in each ``<cells>C/`` dir are added to the
manifest's per-load-point ``ncu`` list, so the analyzer's per-kernel SOL /
roofline / occupancy / bottleneck classification is populated automatically.

Usage:
  python3 -m gpu_perf_profile.capture.run_capture_sweep stage    --experiment exp.json --out-dir runs
  python3 -m gpu_perf_profile.capture.run_capture_sweep live     --experiment exp.json --out-dir runs --analyze
  python3 -m gpu_perf_profile.capture.run_capture_sweep assemble --experiment exp.json --out-dir runs --analyze

See ``experiments/experiment.du.gb203-rtxpro4500.72a.json`` for the experiment schema.
"""
from __future__ import annotations
if not __package__:
    raise SystemExit('run this as a module, from the tool directory: '
                     'PYTHONPATH=.. python3 -m gpu_perf_profile.capture.run_capture_sweep')
import argparse
import json
import os
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
_HERE = Path(__file__).resolve().parent
from .. import _layout
from ..common.infra_kernels import ncu_kernel_filter
from ..measure import compute_metrics as cm
from ..common import experiment_overlay as eo
from . import nsys_caps as nc
from .adapters import workload_adapters as wa
def _default_cfg_dir() -> Path:
    """Where the nsys pass configs live, always inside the tree.

    Two layouts, because the release is flattened: the checkout keeps them
    per family under ``nsys_config/<family>/``, while ``make_release``
    flattens every family into one ``nsys_config/``. Both are in-tree; nothing
    reaches for a sibling of the tool directory any more, which only ever
    resolved in the checkout this was written in.
    """
    root = Path(_layout.ROOT) / 'nsys_config'
    nested = root / 'gb20x'
    if nested.is_dir():
        return nested
    return root


def resolve_cfg(path: str) -> str:
    """Resolve one ``passes`` entry, taking a relative path as tree-relative.

    Experiment files name their configs relative to the tool root so they
    survive being copied to another machine. An absolute path is still
    honoured for a config kept outside the tree on purpose.
    """
    p = Path(path).expanduser()
    return str(p if p.is_absolute() else Path(_layout.ROOT) / p)


_DEFAULT_CFG_DIR = _default_cfg_dir()
#: nsys GPU-metrics sampling rate for every pass, in Hz: nsys's maximum.
GPU_METRICS_FREQUENCY_HZ = 200000
GPU_METRICS_MIN_HZ, GPU_METRICS_MAX_HZ = 10, 200000
_DEFAULT_PASSES: Dict[str, Tuple[str, int]] = {
    'pass1': ('gb20x-pass1-core.config', GPU_METRICS_FREQUENCY_HZ),
    'pass2': ('gb20x-pass2-l1l2.config', GPU_METRICS_FREQUENCY_HZ),
    'pass3': ('gb20x-pass3-sol-compute.config', GPU_METRICS_FREQUENCY_HZ),
    'pass4': ('gb20x-pass4-sol-memory.config', GPU_METRICS_FREQUENCY_HZ),
    'pass5': ('gb20x-pass5-sm-pipes-fma-alu.config', GPU_METRICS_FREQUENCY_HZ),
    'pass6': ('gb20x-pass6-sm-pipes-xu-tensor.config', GPU_METRICS_FREQUENCY_HZ),
}
_NCU_DEFAULT_ARGS = ['--import-source=true', '--target-processes', 'all', '--set', 'full', '--clock-control', 'none', '--graph-profiling', 'node', '-f']
_NCU_MEASURE_METRICS = ['lts__t_sectors.sum', 'lts__t_sectors_op_read.sum', 'lts__t_sectors_op_write.sum', 'dram__sectors_op_read.sum', 'dram__sectors_op_write.sum', 'l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum', 'l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum', 'l1tex__t_sectors_pipe_lsu_mem_global_op_atom.sum', 'l1tex__t_sectors_pipe_lsu_mem_global_op_red.sum', 'l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_miss.sum', 'l1tex__t_sectors_pipe_lsu_mem_global_op_st_lookup_miss.sum', 'smsp__sass_data_bytes_mem_global_op_ld.sum', 'smsp__sass_data_bytes_mem_global_op_st.sum', 'smsp__sass_data_bytes_mem_global_op_atom.sum', 'smsp__sass_data_bytes_mem_global_op_red.sum', 'smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.ratio', 'smsp__sass_average_data_bytes_per_sector_mem_global_op_st.ratio', 'smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio', 'smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio', 'smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio', 'smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio', 'smsp__average_warps_issue_stalled_tex_throttle_per_issue_active.ratio', 'smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio', 'smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio', 'smsp__average_warps_issue_stalled_membar_per_issue_active.ratio', 'smsp__average_warps_issue_stalled_drain_per_issue_active.ratio', 'smsp__average_warps_issue_stalled_no_instruction_per_issue_active.ratio', 'smsp__average_warps_issue_stalled_dispatch_stall_per_issue_active.ratio', 'smsp__average_warps_issue_stalled_branch_resolving_per_issue_active.ratio', 'smsp__average_warps_issue_stalled_sleeping_per_issue_active.ratio', 'smsp__average_warps_issue_stalled_misc_per_issue_active.ratio', 'smsp__average_warps_issue_stalled_wait_per_issue_active.ratio', 'smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio', 'smsp__average_warps_issue_stalled_selected_per_issue_active.ratio', 'l1tex__average_t_sectors_per_request_pipe_lsu.ratio', 'lts__throughput.avg.pct_of_peak_sustained_elapsed', 'dram__throughput.avg.pct_of_peak_sustained_elapsed', 'sm__throughput.avg.pct_of_peak_sustained_elapsed', 'l1tex__throughput.avg.pct_of_peak_sustained_active', 'gpc__cycles_active.avg.pct_of_peak_sustained_elapsed', 'sm__cycles_active.avg.pct_of_peak_sustained_elapsed', 'lts__t_sector_hit_rate.pct', 'l1tex__t_sector_hit_rate.pct', 'sm__inst_executed_pipe_fma.sum', 'sm__inst_executed_pipe_alu.sum', 'sm__inst_executed_pipe_xu.sum', 'sm__inst_executed_pipe_lsu.sum', 'sm__inst_executed_pipe_tensor.sum', 'sm__inst_executed_pipe_fp64.sum', 'sm__inst_executed_pipe_fp16.sum', 'sm__inst_executed_pipe_cbu.sum', 'sm__inst_executed_pipe_adu.sum']
# The SASS op counters, tensor op paths, kernel duration and the two SM
# sub-composites that absolute FLOP/s and the curated SOL hierarchy need are
# NOT added here. They come from ``ncu.extra_metrics`` in _resolve_ncu, which
# unions them onto every driver -- ``--set full`` does not guarantee them, and
# the wrap driver otherwise passes no ``--metrics`` at all.
def _resolve_ncu(exp: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize the experiment's ncu settings into one dict.

    Accepts a rich ``ncu`` block (preferred) and also the legacy top-level
    ``with_ncu`` / ``ncu_set`` / ``ncu_cmd`` keys for back-compat.

    driver:
      wrap                 this script builds ``ncu <args> -o <out> <workload>``
                           with the proven arg shape (default).
      measure              run measure.py --debug_mode ncu (TDD use cases) and
                           harvest the ncu-*.ncu-rep it writes; reuses the
                           experiment's ``measure`` block (yaml/target/freq/...).
      run_ncu_profiling    delegate to tools/ncuChannelProfiling/
                           run_ncu_profiling.py -c <config> --copy-to <celldir>/
                           (the established per-channel / per-TV driver).
    """
    blk = dict(exp.get('ncu') or {})
    enabled = blk.get('enabled', exp.get('with_ncu', False))
    skip_filter = ncu_kernel_filter(wa.get_adapter(exp).infra_kernel_patterns(exp))
    out = {'enabled': bool(enabled), 'driver': blk.get('driver', 'wrap'), 'ncu_bin': blk.get('ncu_bin', exp.get('ncu_bin', 'ncu')), 'sudo': bool(blk.get('sudo', False)), 'kernel_regex': blk.get('kernel_regex', skip_filter), 'extra_args': blk.get('extra_args'), 'extra_runner_args': blk.get('extra_runner_args'), 'mps': blk.get('mps', 'control'), 'metrics': blk.get('metrics'), 'workload_cmd': blk.get('workload_cmd'), 'cmd': blk.get('cmd', exp.get('ncu_cmd')), 'config': blk.get('config'), 'channels': blk.get('channels'), 'runner': blk.get('runner') or []}
    if out['extra_args'] is None:
        args = list(_NCU_DEFAULT_ARGS)
        if skip_filter:
            args[-1:-1] = ['-k', skip_filter]
        s = exp.get('ncu_set', 'full')
        if s and s!= 'full':
                i = args.index('--set')
                args[i + 1] = s
        out['extra_args'] = args
    else:
        if isinstance(out['extra_args'], str):
            out['extra_args'] = shlex.split(out['extra_args'])
    # ``ncu.cache_control: none`` skips NCU's flush before each replay pass.
    # The live run never flushes, so with the flush the isolated durations and
    # hit rates are cold-cache figures and the live-over-isolated slowdown
    # mixes warm-cache gain into contention. Without it, under the default
    # kernel replay, every pass after the first runs on the cache the same
    # kernel's previous pass left -- warmer than live, not equal to it; only
    # ``--replay-mode application`` replays on the cache the preceding kernels
    # left.
    cc = blk.get('cache_control')
    if cc and not any(str(a).startswith('--cache-control') for a in out['extra_args']):
        out['extra_args'] = list(out['extra_args']) + ['--cache-control', str(cc)]
    if isinstance(out['extra_runner_args'], str):
        out['extra_runner_args'] = shlex.split(out['extra_runner_args'])
    if isinstance(out['metrics'], str):
        out['metrics'] = [m.strip() for m in out['metrics'].replace('\n', ',').split(',') if m.strip()]
    # Metrics the FLOP-rate and SOL-hierarchy analysis needs, unioned onto
    # whatever the driver would otherwise request. Set ``ncu.extra_metrics: []``
    # to drop them: ncu fails the whole launch if asked for a counter the chip
    # does not implement, so a SKU that rejects one needs an escape hatch that
    # does not mean hand-listing the other sixty.
    #
    # ``ncu.narrow_precision_tensor: true`` adds the FP8/FP4 tensor op paths.
    # Opt-in, and default off, for exactly the reason above: they exist on
    # GB20B (verified with ``ncu --query-metrics --chip gb20b``) but not on
    # older parts, where requesting one would fail the launch rather than
    # come back empty. Turn it on for a Blackwell target whose workload may
    # issue narrow-precision tensor math -- a quantized TensorRT engine, say.
    default_extra = list(cm.REQUIRED_METRICS)
    if blk.get('narrow_precision_tensor', False):
        default_extra += [m for m in cm.TENSOR_OP_METRICS_OPTIONAL
                          if m not in default_extra]
    extra = blk.get('extra_metrics', default_extra)
    if isinstance(extra, str):
        extra = [m.strip() for m in extra.replace('\n', ',').split(',') if m.strip()]
    out['extra_metrics'] = list(extra or [])
    return out
def _resolve_power(exp: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize the experiment's power-sampling settings into one dict.

    A ``power`` block enables concurrent board-power + clock sampling during the
    nsys passes (via power_sampler.py), feeding power-budget headroom and the
    load-factor power model. Fields:

      enabled        sample power around each cell's nsys passes (default False)
      interval_ms    sampler poll interval (default 50)
      budget_w       board power budget for power-budget headroom (-> manifest)
      freq_exponent  frequency-scaling assumption for single-clock curve
                     extrapolation (1=linear, ~3=DVFS; -> manifest)
      gpu_index      device to sample (default = gpu_metrics_device)
      lock_sm_clock_mhz  optional: lock the SM clock for the whole run so the
                     sweep can be repeated per clock to trace the customer's
                     power-frequency curves apples-to-apples (curve alignment).
    """
    blk = dict(exp.get('power') or {})
    return {'enabled': bool(blk.get('enabled', False)), 'interval_ms': int(blk.get('interval_ms', 50)), 'budget_w': blk.get('budget_w'), 'freq_exponent': float(blk.get('freq_exponent', 1.0)), 'gpu_index': int(blk.get('gpu_index', exp.get('gpu_metrics_device', 0))), 'lock_sm_clock_mhz': blk.get('lock_sm_clock_mhz')}
def _resolve_pcsampling(exp: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize the optional LIVE warp-stall PC-sampling settings.

    A ``pc_sampling`` block adds a CUPTI continuous PC-sampling pass per cell
    (pc_sampling_pass.py): the live workload is run under an injected sampler
    that captures warp-stall reasons across the real concurrent run (no NCU
    replay/serialization), then decoded into ``pcsampling_stalls.csv`` which the
    analyzer folds in as ``live_stall_breakdown``. Fields:

      enabled          run the PC-sampling pass per cell (default False)
      build            build the CUPTI sampler/decoder once before the sweep
                       (default True when enabled)
      sampling_period  CUPTI period exponent 5..31 (higher = sparser; optional)
      collection_mode  1=continuous (default), 2=kernel-serialized
      hw_buf_size      HW buffer size in bytes (raise if the sampler reports
                       "hardware buffer is full" on a dense workload)
      circular_buf_count        number of circular buffers (default 20)
      circular_buf_record_count PC records per circular buffer (default 1000)
      scratch_buf_size scratch buffer size in bytes (optional)
      extra_args       extra options appended to the sampler INJECTION_PARAM
      workload         explicit shell command for the live run (overrides the
                       measure-driver default). {cells} is substituted.
      slots            slots for the measure-driver live run (default = measure.slots)
    """
    blk = dict(exp.get('pc_sampling') or {})
    enabled = bool(blk.get('enabled', False))
    return {'enabled': enabled, 'build': bool(blk.get('build', enabled)), 'sampling_period': blk.get('sampling_period'), 'collection_mode': blk.get('collection_mode'), 'hw_buf_size': blk.get('hw_buf_size'), 'circular_buf_count': blk.get('circular_buf_count'), 'circular_buf_record_count': blk.get('circular_buf_record_count'), 'scratch_buf_size': blk.get('scratch_buf_size'), 'extra_args': blk.get('extra_args'), 'workload': blk.get('workload'), 'slots': blk.get('slots')}
_DEFAULT_PARITY_CHANNELS = ['PDSCH', 'PUSCH', 'PDCCH', 'PUCCH', 'PRACH']
# Channels that measure.py refuses to run standalone (measure/cli.py): PDCCH
# requires PDSCH present, PUCCH requires PUSCH present, and CSIRS rides the PDCCH
# sub-context (so it inherits PDCCH's PDSCH requirement). They therefore cannot be
# isolated for a device-wide nsys warp-stall capture (the gpu-metric samples are
# device-wide and could not be attributed to the single channel anyway), so they
# are dropped from the parity set with a warning instead of failing every pass.
_NON_ISOLABLE_PARITY_CHANNELS = {'PDCCH', 'PUCCH', 'CSIRS'}
def _resolve_parity(exp: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize the optional ``stall_parity`` block.

    Drives standalone, single-channel NSYS warp-stall captures so the per-reason
    breakdown can be validated against NCU's per-kernel (also isolated) breakdown
    grouped per channel -- an apples-to-apples NSYS<->NCU parity check that
    underwrites the trust in the device-wide CONCURRENT nsys numbers (see
    docs/methodology_measurement.md sec 3.4). Each channel is isolated by GENERATING a
    per-channel measure YAML (the channel toggles are store_true on the CLI, so
    YAML is the only way to turn the other channels OFF). Fields:

      enabled            run the per-channel parity captures (default False)
      channels           channels to isolate (default PDSCH/PUSCH/PDCCH/PUCCH/PRACH)
      cells              cell counts at which to run parity (default: peak cell)
      wsr_passes         which passes to capture per channel (default: every
                         configured pass whose config filename contains 'wsr')
      channel_overrides  per-channel measure-toggle / target overrides
    """
    blk = dict(exp.get('stall_parity') or {})
    enabled = bool(blk.get('enabled', False))
    channels = blk.get('channels') or list(_DEFAULT_PARITY_CHANNELS)
    channels = [str(c).upper() for c in channels]
    requested = list(channels)
    _adapter = wa.get_adapter(exp)
    channels, _skipped = _adapter.isolable_channels(exp, channels)
    _skip_reason = _adapter.isolation_reject_reason(exp) if _skipped else None
    if enabled and _skipped:
        _log('WARNING: stall_parity: skipping non-isolable channel(s) '
             + ', '.join(_skipped)
             + ' -- ' + _skip_reason)
    cells = blk.get('cells')
    if cells is not None:
        if not isinstance(cells, (list, tuple)):
            cells = [cells]
        cells = [int(c) for c in cells]
    wsr = blk.get('wsr_passes')
    if not wsr:
        wsr = []
        for name, cfgpath in (exp.get('passes') or {}).items():
            if 'wsr' in Path(str(cfgpath)).name.lower():
                wsr.append(name)
        def _pnum(n: str) -> int:
            tail = n[4:] if str(n).startswith('pass') else str(n)
            return int(tail) if tail.isdigit() else 1073741824
        wsr = sorted(wsr, key=_pnum)
    else:
        wsr = [str(p) for p in wsr]
    return {'enabled': enabled, 'channels': channels, 'requested_channels': requested, 'skipped_channels': list(_skipped), 'skip_reason': _skip_reason, 'cells': cells, 'wsr_passes': wsr, 'channel_overrides': {str(k).upper(): v for k, v in (blk.get('channel_overrides') or {}).items()}}
def _expand_sdk_root(obj: Any, root: str) -> Any:
    """Replace ``{sdk_root}`` in every string in the experiment dict/list tree."""
    if isinstance(obj, str):
        return obj.replace('{sdk_root}', root)
    if isinstance(obj, list):
        return [_expand_sdk_root(x, root) for x in obj]
    if isinstance(obj, dict):
        # Keep sdk_root as the literal root path; do not substitute the token into itself.
        return {k: (v if k in ('sdk_root', 'aerial_sdk') else _expand_sdk_root(v, root)) for k, v in obj.items()}
    return obj
def _parse_cells(spec: Optional[List[str]]) -> Optional[List[int]]:
    """``--cells`` values into the integer list the experiment carries.

    Accepts ``--cells 8``, ``--cells 4 8 12`` and ``--cells 4,8,12``, because
    all three get typed and there is no reason to reject two of them.
    """
    if not spec:
        return None
    out: List[int] = []
    for item in spec:
        for part in str(item).replace(',', ' ').split():
            try:
                n = int(part)
            except ValueError:
                raise SystemExit(f'--cells wants integers, got {part!r}')
            if n not in out:
                out.append(n)
    if not out:
        raise SystemExit('--cells was given no values')
    return sorted(out)


def _select_cells(exp: Dict[str, Any], adapter: Any,
                  cells: List[int]) -> List[int]:
    """``--cells`` narrowed against the declared load points.

    The user types cell counts, and the run carries the adapter's tokens --
    the same integers for a plain cuBB sweep, a grid index once a run covers
    more than one pattern. Translating here is what keeps ``--cells 8`` meaning
    "eight cells" on every workload instead of "the eighth load point" on some
    of them. A count the run does not cover is an error rather than an empty
    sweep, because the latter looks like a successful run that measured
    nothing.
    """
    want = list(cells)
    by_count: Dict[int, List[int]] = {}
    # Against what the run currently covers, not what the experiment declares,
    # so ``--patterns 104 --cells 8`` is the one point in their intersection
    # rather than every pattern's 8-cell point.
    for tok in (exp.get('cells') or adapter.load_points(exp)):
        by_count.setdefault(adapter.load_point_cells(exp, tok), []).append(tok)
    if set(want) <= set(by_count):
        out: List[int] = []
        for c in want:
            out.extend(by_count[c])
        return out
    # Not cell counts the run declares. A bare token list is still accepted so
    # a caller that already knows the tokens (run_all re-invoking this script)
    # keeps working.
    declared = set(adapter.load_points(exp))
    if set(want) <= declared:
        return want
    missing = sorted(set(want) - set(by_count))
    raise SystemExit(
        f'--cells {missing} not in this run: it covers cell counts '
        f'{sorted(by_count)}')


def _select_patterns(exp: Dict[str, Any], adapter: Any,
                     patterns: List[str]) -> List[int]:
    """``--patterns`` narrowed to the load points running those patterns.

    Matched on the pattern's slug as well as its name, so the directory name a
    reader sees in a capture tree can be pasted straight back in.
    """
    want = [str(p) for p in patterns]
    slugs = {wa.pattern_slug(p) for p in want}
    out = [tok for tok in adapter.load_points(exp)
           if str(adapter.load_point_pattern(exp, tok) or '') in want
           or wa.pattern_slug(adapter.load_point_pattern(exp, tok)) in slugs]
    if not out:
        raise SystemExit(
            f'--patterns {want} matched nothing; this run covers '
            f'{adapter.patterns(exp) or ["(one unnamed pattern)"]}')
    return out


#: What an Aerial SDK checkout has at its top level. Three, because any one
#: of them is a plausible directory name on its own.
_SDK_MARKERS = ('cuPHY', 'cuPHY-CP', 'testBenches')


def _enclosing_sdk_root() -> Optional[str]:
    """The SDK checkout this tool is installed in, or None if it is not.

    When the tool lives inside the SDK it profiles, the one path the examples
    are built around is already known -- so asking the reader to paste it in
    before a dry run is asking for something the tool can see. An answer it
    infers is still overridable: an explicit ``sdk_root`` or ``--sdk-root``
    is consulted first, and a tool checked out on its own gets None here and
    the same "set sdk_root" error as before.
    """
    for parent in Path(_layout.ROOT).resolve().parents:
        if all((parent / m).is_dir() for m in _SDK_MARKERS):
            return str(parent)
    return None


def _load_experiment(path: Optional[str], sdk_root: Optional[str] = None,
                     cells: Optional[List[int]] = None,
                     patterns: Optional[List[str]] = None,
                     overlays: Optional[List[str]] = None,
                     sets: Optional[List[str]] = None,
                     gpu_metrics_frequency: Optional[int] = None) -> Dict[str, Any]:
    """Load and normalise the experiment.

    *cells* overrides the load points the experiment declares, so capturing a
    single cell -- the common case when reproducing one point, or when a
    customer has one configuration and no sweep to run -- does not mean
    editing a file to change one list. A cell is the unit of work, so it
    belongs on the command line.

    *overlays* and *sets* vary the experiment for one arm of a comparison;
    see ``experiment_overlay``.

    *gpu_metrics_frequency* is the nsys GPU-metrics sampling rate, in Hz, for
    every pass, replacing the experiment's own ``gpu_metrics_frequency``. A
    pass named in the experiment's ``pass_frequency`` keeps the rate given
    there.
    """
    exp: Dict[str, Any] = {}
    if path:
        try:
            exp = eo.load(path, overlays or (), sets or ())
        except ValueError as e:
            raise SystemExit(str(e))
    root = sdk_root or exp.get('sdk_root') or exp.get('aerial_sdk')
    if isinstance(root, str) and (root.strip() in ('', '{sdk_root}')
                                  or root.strip().startswith('<set me')):
        root = None
    root = root or _enclosing_sdk_root()
    if root:
        root = str(Path(str(root)).expanduser())
        if root.endswith('/') and root != '/':
            root = root[:-1]
        exp['sdk_root'] = root
        exp = _expand_sdk_root(exp, root)
        leftover = json.dumps(exp)
        if '{sdk_root}' in leftover:
            raise SystemExit("unexpanded '{sdk_root}' remains in the experiment JSON after substituting sdk_root=" + root)
    exp.setdefault('channel', None)
    # The adapter is resolved before any workload-specific default so those
    # defaults come from it. Absent 'workload' this is the cuBB adapter, whose
    # defaults are the literals that used to be inlined here.
    exp.setdefault('workload', wa.DEFAULT_WORKLOAD)
    adapter = wa.get_adapter(exp)
    exp.setdefault('cells', [4, 8, 12, 16, 20, 24])
    exp.setdefault('gpu_metrics_device', 0)
    exp.setdefault('capture_range', None)
    exp.setdefault('nvtx_range', adapter.default_nvtx_range())
    exp.setdefault('slot_budget_us', None)
    exp.setdefault('peak_dram_bw_gbps', None)
    exp.setdefault('deadline_percentile', 'p99.9')
    exp.setdefault('sweep_json', None)
    exp.setdefault('nsys_bin', 'nsys')
    exp.setdefault('ncu_bin', 'ncu')
    exp.setdefault('with_ncu', False)
    exp.setdefault('ncu_set', 'full')
    exp.setdefault('ncu_cmd', None)
    exp.setdefault('workload_cmd', None)
    exp.setdefault('driver', 'wrap')
    exp.setdefault('nsys_stats', False)
    exp.setdefault('thresholds', None)
    exp.setdefault('sm_allocation', None)
    exp.setdefault('measure', None)
    exp.setdefault('power', None)
    exp.setdefault('pc_sampling', None)
    exp.setdefault('stall_parity', None)
    # The adapter owns what the load points are, so ask it rather than reading
    # 'cells' directly. For a plain cuBB sweep the answer *is* the cells list;
    # for a workload whose load is a configuration, or a cuBB run covering more
    # than one pattern, it is a token list the adapter resolves back to a
    # (pattern, cells) pair. Either way the run carries the integer list every
    # downstream consumer already indexes by.
    exp['cells'] = adapter.load_points(exp)
    # After the adapter, so --cells overrides a workload-derived load axis too
    # rather than being silently replaced by it.
    if patterns:
        exp['cells'] = _select_patterns(exp, adapter, patterns)
    if cells:
        exp['cells'] = _select_cells(exp, adapter, cells)
    # After the narrowing, so a run scoped to one pattern is named for that
    # pattern rather than for every pattern the experiment declares -- the name
    # describes the run, not the file it came from. An experiment that pins
    # 'label' keeps it; everything downstream of here reads exp['label'] and
    # cannot tell the difference.
    if not exp.get('label'):
        exp['label'] = adapter.run_label(exp) or 'sweep'
    eo.finish_label(exp)
    exp['_ncu'] = _resolve_ncu(exp)
    exp['_power'] = _resolve_power(exp)
    exp['_pcsampling'] = _resolve_pcsampling(exp)
    exp['_parity'] = _resolve_parity(exp)
    if gpu_metrics_frequency is not None:
        exp['gpu_metrics_frequency'] = gpu_metrics_frequency
    user_passes = exp.get('passes') or {}
    user_freq = exp.get('pass_frequency') or {}
    every = exp.get('gpu_metrics_frequency')
    resolved = {}
    for name, (fname, freq) in _DEFAULT_PASSES.items():
        cfg = user_passes.get(name, str(_DEFAULT_CFG_DIR / fname))
        resolved[name] = {'config': str(Path(resolve_cfg(cfg)).resolve()),
                          'freq': _metrics_hz(user_freq.get(name, every if every is not None else freq), name)}
    extra = sorted((k for k in user_passes if k not in _DEFAULT_PASSES))
    for name in extra:
        resolved[name] = {'config': str(Path(resolve_cfg(user_passes[name])).resolve()),
                          'freq': _metrics_hz(user_freq.get(name, every if every is not None
                                                            else GPU_METRICS_FREQUENCY_HZ), name)}
    exp['_passes'] = resolved
    return exp


def _metrics_hz(value: Any, name: str) -> int:
    """*value* as an nsys GPU-metrics sampling rate, or exit naming the pass."""
    try:
        hz = int(value)
    except (TypeError, ValueError):
        raise SystemExit(f'{name}: GPU-metrics frequency {value!r} is not an integer (Hz)')
    if not GPU_METRICS_MIN_HZ <= hz <= GPU_METRICS_MAX_HZ:
        raise SystemExit(f'{name}: GPU-metrics frequency {hz} Hz is outside nsys\'s '
                         f'{GPU_METRICS_MIN_HZ}-{GPU_METRICS_MAX_HZ} Hz range')
    return hz
def _selected_passes(exp: Dict[str, Any], only: Optional[List[str]]) -> List[str]:
    names = list(exp['_passes'].keys())
    if only:
        want = {f'pass{n}' if not str(n).startswith('pass') else str(n) for n in only}
        names = [n for n in names if n in want]
    return names
def _q(p: Any) -> str:
    return shlex.quote(str(p))
def _power_csv_path(cdir: Path) -> Path:
    return cdir / 'power.csv'
def _power_pid_path(cdir: Path) -> Path:
    return cdir / 'power_sampler.pid'
def _power_start_cmd(exp: Dict[str, Any], cdir: Path) -> str:
    """Launch power_sampler.py in the background; record its PID for the stop
    step. Survives across run_live's per-step shells (nohup detaches)."""
    pw = exp['_power']
    sampler = _layout.shell_command('power_sampler', python='python3')
    csv = _power_csv_path(cdir)
    pid = _power_pid_path(cdir)
    return f"nohup {sampler} --out {_q(str(csv))} --interval-ms {pw['interval_ms']} --gpu-index {pw['gpu_index']} >/dev/null 2>&1 & echo $! > {_q(str(pid))}"
def _power_stop_cmd(cdir: Path) -> str:
    """Signal the background sampler to flush + exit, then drop its PID file."""
    pid = _power_pid_path(cdir)
    return f'if [ -f {_q(str(pid))} ]; then kill -INT \"$(cat {_q(str(pid))})\" 2>/dev/null || true; sleep 0.6; rm -f {_q(str(pid))}; fi'
def _clock_lock_cmd(exp: Dict[str, Any]) -> Optional[str]:
    mhz = exp['_power'].get('lock_sm_clock_mhz')
    if not mhz:
        return
    g = exp['_power']['gpu_index']
    return f'nvidia-smi -i {g} -lgc {int(mhz)} || true'
def _clock_reset_cmd(exp: Dict[str, Any]) -> Optional[str]:
    if not exp['_power'].get('lock_sm_clock_mhz'):
        return
    g = exp['_power']['gpu_index']
    return f'nvidia-smi -i {g} -rgc || true'
def _nsys_capture_cmd(exp: Dict[str, Any], pass_cfg: Dict[str, Any], stem: Path, cells: int) -> List[str]:
    """Driver=wrap: this script owns ``nsys profile -o <stem> <workload>``."""
    wl = exp.get('workload_cmd')
    if not wl:
        raise SystemExit('driver=wrap requires \'workload_cmd\' in the experiment')
    workload = wl.format(cells=cells)
    parts = [exp['nsys_bin'], 'profile', '--trace', 'cuda', '--cuda-graph-trace', 'node', '--gpu-metrics-devices', str(exp['gpu_metrics_device']), f"--gpu-metrics-frequency={pass_cfg['freq']}", f"--gpu-metrics-set=file:{pass_cfg['config']}"]
    if exp.get('capture_range'):
        parts += [f"--capture-range={exp['capture_range']}", '--capture-range-end=stop']
    parts += ['--stats', 'true' if exp['nsys_stats'] else 'false', '-w', 'true', '-f', 'true', '-o', str(stem)]
    return [' '.join((_q(x) for x in parts)) + ' ' + workload]
def _measure_common_args(m: Dict[str, Any], cells: int,
                         exp: Optional[Dict[str, Any]] = None) -> List[str]:
    """Args shared by the measure-driven nsys and ncu captures.

    When ``m['yaml']`` is given it already carries cuphy/vectors/target/freq/
    power/channels (testbench_folder->--cuphy, testvectors_folder->--vectors,
    etc.), so those are only added explicitly when present in the block.

    A pattern *is* a test config for this workload, so on a run covering more
    than one the YAML has to be chosen per load point rather than once for the
    experiment -- and *cells* arrives as the adapter's opaque token, which on
    such a run is a grid index rather than a cell count, so the count handed to
    ``--start/--cap`` is resolved rather than assumed.
    """
    parts = []
    yaml_path = m.get('yaml')
    if exp is not None:
        adapter = wa.get_adapter(exp)
        per_point = getattr(adapter, 'pattern_yaml', None)
        if per_point is not None:
            yaml_path = per_point(exp, cells) or yaml_path
        cells = adapter.load_point_cells(exp, cells)
    if yaml_path:
        parts += ['--yaml', str(yaml_path)]
    if _binary_dir(m):
        parts += ['--cuphy', _binary_dir(m)]
    if m.get('vectors'):
        parts += ['--vectors', str(m['vectors'])]
    tgt = m.get('target', m.get('sm_target'))
    if tgt:
        parts += ['--target', *str(tgt).split()]
    if m.get('freq') is not None:
        parts += ['--freq', str(m['freq'])]
    if m.get('power') is not None:
        parts += ['--power', str(m['power'])]
    parts += ['--start', str(cells), '--cap', str(cells), '--step_size', '1']
    return parts
def _profiler_bin_args(flag: str, binary: Optional[str], default: str) -> List[str]:
    """``[flag, binary]`` for measure.py, or nothing when *binary* is the default.

    Only a non-default binary is passed, so a ``perf_dir`` whose measure.py
    predates the flag keeps working for every experiment that never set one.
    """
    if binary and str(binary) != default:
        return [flag, str(binary)]
    return []
def _sudo_measure_nsys_cmd(perf_dir: str, inner: str, dst_path: str,
                           runner_log: Optional[str] = None) -> str:
    """Wrap an nsys measure.py capture in sudo so the profiler runs with root GPU
    perf-counter access (needed when the host driver has RmProfilingAdminOnly=1,
    which makes non-root nsys --gpu-metrics-devices fail with ERR_NVGPUCTRPERM)
    WITHOUT elevating the surrounding pipeline -- so NFS (root_squash) output
    writes still happen as the invoking user. Mirrors the ncu.sudo path: run in a
    private temp workdir with a symlink to the measure package, then chmod a+r +
    mv the root-owned profiler-*.nsys-rep into the (user-owned) destination. The
    /tmp bench-log is dropped before/after the root run for the same cross-owner
    O_CREAT reason documented in the ncu.sudo branch."""
    measure_pkg = _q(str(Path(perf_dir) / 'measure'))
    dst = _q(dst_path)
    # Clear SUDO_UID/USER/GID: nsys de-escalates the profiled application to
    # $SUDO_USER when it sees these, so the MPS-client testbench would launch as
    # the invoking (non-root) user while measure.py starts the MPS control/server
    # as root -- an MPS UID mismatch that deadlocks the testbench in CUDA init.
    # Unsetting them makes nsys launch the testbench as root, matching the MPS
    # server (verified: with SUDO_* set the target runs as the login uid, cleared
    # it runs as uid 0). GPU perf-counter access still works because nsys itself
    # runs as root (container grants root CAP_SYS_ADMIN).
    sudo_inner = 'sudo env -u SUDO_UID -u SUDO_USER -u SUDO_GID PATH=\"$PATH\" LD_LIBRARY_PATH=\"$LD_LIBRARY_PATH\" ' + inner
    rm_log = 'sudo rm -f ' + _q(runner_log or _DEFAULT_RUNNER_LOG) + '; '
    return '( WORK=\"$(mktemp -d /tmp/nsyswork.XXXXXX)\"; ln -s ' + measure_pkg + ' \"$WORK/measure\"; ' + rm_log + '( cd \"$WORK\" && ' + sudo_inner + ' ); rc=$?; ' + rm_log + 'rep=\"$(ls -t \"$WORK\"/profiler-*.nsys-rep 2>/dev/null | head -1)\"; if [ -n \"$rep\" ]; then sudo chmod a+r \"$rep\" && mv \"$rep\" ' + dst + '; else echo \"no profiler-*.nsys-rep produced in $WORK\" >&2; rc=1; fi; sudo rm -rf \"$WORK\"; exit $rc )'

#: The measure driver's runner log. cuBB's testbench writes here, and the sudo
#: capture paths have to remove it before and after a root run: a stale file
#: owned by the invoking user makes the root O_CREAT fail under
#: fs.protected_regular, and the driver reports a bare "Permission denied".
#: Overridable per experiment because the path is the workload's, not ours.
_DEFAULT_RUNNER_LOG = '/tmp/cubb_gpu_test_bench.log'


def _runner_log(exp: Dict[str, Any]) -> str:
    """Where the measure driver writes its log for this experiment."""
    return str((exp.get('measure') or {}).get('runner_log')
               or _DEFAULT_RUNNER_LOG)


def _binary_dir(block: Optional[Dict[str, Any]]) -> Optional[str]:
    """The workload build directory an experiment block names.

    Re-exported from run_common so the two modules agree on which keys count;
    imported lazily because run_common is not a dependency of this module's
    import-time surface.
    """
    from . import run_common as rc
    return rc.binary_dir(block)


def _measure_capture_cmds(exp: Dict[str, Any], pass_cfg: Dict[str, Any], stem: Path, cells: int) -> List[str]:
    """Driver=measure: run measure.py per pass, then move the newest report.

    Scopes collection via NVTX (``--capture_via_nvtx``) when the experiment
    declares an ``nvtx_range`` and no explicit ``capture_range`` (the testbench
    must be built with -DENABLE_CUPHY_PHY_SCOPE=ON); otherwise falls back to the
    cudaProfilerApi range (``--enable_nvprof``).
    """
    m = exp.get('measure') or {}
    perf_dir = m.get('perf_dir', '.')
    measure_py = m.get('measure_py') or str(Path(perf_dir) / 'measure.py')
    parts = [sys.executable, measure_py]
    parts += _measure_common_args(m, cells, exp)
    parts += ['--slots', str(m.get('slots', 100)), '--delay', str(m.get('delay', 10000)), '--iterations', str(m.get('iterations', 1)), '--debug', '--debug_mode', 'nsys', '--enable_gpu_metric', f"--gpu_metric_set={pass_cfg['config']}", '--gpu_metrics_frequency', str(pass_cfg['freq'])]
    parts += _profiler_bin_args('--nsys_bin', exp.get('nsys_bin'), 'nsys')
    if exp.get('nvtx_range') and (not exp.get('capture_range')):
        parts += ['--capture_via_nvtx']
    else:
        if exp.get('capture_range'):
            parts += ['--enable_nvprof']
    parts += list(m.get('extra_args') or [])
    inner = ' '.join((_q(x) for x in parts))
    if m.get('sudo'):
        return [_sudo_measure_nsys_cmd(perf_dir, inner, str(stem) + '.nsys-rep', _runner_log(exp))]
    run_cmd = '( cd ' + _q(perf_dir) + ' && ' + inner + ' )'
    mv_cmd = 'mv \"$(ls -t ' + _q(perf_dir) + '/profiler-*.nsys-rep 2>/dev/null | head -1)\" ' + _q(str(stem) + '.nsys-rep')
    return [run_cmd, mv_cmd]
def _parity_cells(exp: Dict[str, Any]) -> List[int]:
    """Cell counts at which the per-channel parity captures run (default: the
    peak/largest cell count, to bound the extra capture cost)."""
    parity = exp.get('_parity') or {}
    cells = parity.get('cells')
    if cells:
        return [int(c) for c in cells]
    toks = [int(c) for c in (exp.get('cells') or [])]
    if not toks:
        return []
    # The tokens are the adapter's; on a grid run they are indices, not counts.
    adapter = wa.get_adapter(exp)
    return [max(toks, key=lambda t: adapter.load_point_cells(exp, t))]
def _channel_isolation_toggles(channel: str) -> Dict[str, bool]:
    """measure channel toggles that isolate a single physical-layer channel.

    Every other channel is turned OFF; the requested one is left on (and given
    its own sub-context). PDSCH/PUSCH are on unless ``no_pdsch``/``no_pusch``;
    the others are opt-in (``prach``/``pdcch``/``pucch``/``ssb``/``csirs`` +
    their ``*_isolate`` flags). CSI-RS rides the PDCCH sub-context.
    """
    ch = channel.upper()
    t = {'no_pdsch': True, 'no_pusch': True, 'prach': False, 'prach_isolate': False, 'pdcch': False, 'pdcch_isolate': False, 'pucch': False, 'pucch_isolate': False, 'ssb': False, 'ssb_isolate': False, 'csirs': False, 'srs_isolate': False, 'mac': False, 'mac2': False}
    if ch == 'PDSCH':
        t['no_pdsch'] = False
    elif ch == 'PUSCH':
        t['no_pusch'] = False
    elif ch == 'PRACH':
        t['prach'] = True
        t['prach_isolate'] = True
    elif ch == 'PDCCH':
        t['pdcch'] = True
        t['pdcch_isolate'] = True
    elif ch == 'CSIRS':
        t['csirs'] = True
        t['pdcch'] = True
        t['pdcch_isolate'] = True
    elif ch == 'PUCCH':
        t['pucch'] = True
        t['pucch_isolate'] = True
    elif ch == 'SSB':
        t['ssb'] = True
        t['ssb_isolate'] = True
    elif ch == 'SRS':
        t['srs_isolate'] = True
    return t
def _isolation_order(t: Dict[str, Any]) -> List[str]:
    """Isolated sub-contexts implied by the toggles, in measure's --target
    order (mirrors run_all._sm_context_order)."""
    order = []
    if t.get('prach') and t.get('prach_isolate'):
        order.append('PRACH')
    if t.get('pdcch') and t.get('pdcch_isolate'):
        order.append('PDCCH')
    if t.get('pucch') and t.get('pucch_isolate'):
        order.append('PUCCH')
    if not t.get('no_pdsch'):
        order.append('PDSCH')
    if not t.get('no_pusch'):
        order.append('PUSCH')
    if t.get('ssb') and t.get('ssb_isolate'):
        order.append('SSB')
    if t.get('srs_isolate'):
        order.append('SRS')
    if t.get('mac'):
        order.append('MAC')
    return order
def _isolation_target(exp: Dict[str, Any], toggles: Dict[str, Any]) -> Optional[List[str]]:
    """Per-context SM caps (from ``sm_allocation``) for the isolated contexts,
    in --target order; None when a context has no cap to draw on."""
    caps = {str(k).upper(): v for k, v in ((exp.get('sm_allocation') or {}).get('channels') or {}).items() if v}
    order = _isolation_order(toggles)
    out = []
    for ch in order:
        if ch in caps:
            out.append(str(int(caps[ch])))
        else:
            return None
    return out or None
def _isolation_yaml_path(cdir: Path, channel: str) -> Path:
    return cdir / 'parity' / channel.upper() / 'isolate.yaml'
def _write_isolation_yaml(exp: Dict[str, Any], channel: str, dest: Path) -> Path:
    """Generate a single-channel measure YAML by copying the base measure YAML
    and overriding the channel toggles + --target so only ``channel`` runs.

    The channel toggles are store_true on the CLI (a YAML ``true`` injects the
    flag, ``false`` injects nothing, and the CLI cannot turn a YAML-enabled
    channel OFF), so generating a YAML is the only robust way to isolate one
    channel from a config that enables several.
    """
    import yaml
    m = exp.get('measure') or {}
    base = m.get('yaml')
    raw: Dict[str, Any] = {}
    if base and Path(base).expanduser().exists():
        raw = yaml.safe_load(Path(base).expanduser().read_text()) or {}
    if not isinstance(raw, dict):
        raw = {}
    root = raw.get('measure') if isinstance(raw.get('measure'), dict) else raw
    if not isinstance(root, dict):
        root = {}
        raw = root
    cfg = root.get('config') if isinstance(root.get('config'), dict) else root
    overrides = dict(_channel_isolation_toggles(channel))
    ov = (exp.get('_parity') or {}).get('channel_overrides', {}).get(channel.upper()) or {}
    tgt_override = ov.get('target')
    for k, v in ov.items():
        if k != 'target':
            overrides[k] = v
    for k, v in overrides.items():
        cfg[k] = v
    if tgt_override is not None:
        cfg['target'] = list(tgt_override) if isinstance(tgt_override, (list, tuple)) else str(tgt_override).split()
    else:
        tgt = _isolation_target(exp, overrides)
        if tgt is not None:
            cfg['target'] = tgt
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(yaml.safe_dump(raw, sort_keys=False))
    return dest
def _measure_parity_cmds(exp: Dict[str, Any], iso_yaml: Path, pass_cfg: Dict[str, Any], stem: Path, cells: int) -> List[str]:
    """Driver=measure single-channel warp-stall capture: run measure.py with the
    generated isolation YAML, then move the newest report into place. Mirrors
    _measure_capture_cmds but --target/channel toggles come from ``iso_yaml``."""
    m = exp.get('measure') or {}
    perf_dir = m.get('perf_dir', '.')
    measure_py = m.get('measure_py') or str(Path(perf_dir) / 'measure.py')
    parts = [sys.executable, measure_py, '--yaml', str(iso_yaml)]
    if _binary_dir(m):
        parts += ['--cuphy', _binary_dir(m)]
    if m.get('vectors'):
        parts += ['--vectors', str(m['vectors'])]
    if m.get('freq') is not None:
        parts += ['--freq', str(m['freq'])]
    if m.get('power') is not None:
        parts += ['--power', str(m['power'])]
    parts += ['--start', str(cells), '--cap', str(cells), '--step_size', '1']
    # PARITY CAPTURE = unscoped, zero inter-slot delay.
    #  * Unscoped (no --capture_via_nvtx / --enable_nvprof): the capture-range
    #    triggers (nvtx CUPHY_PHY_CHANNELS *and* cudaProfilerApi) are unreliable
    #    for these short, single-channel isolated runs -- nsys arms GPU-metric
    #    sampling after the brief range has already passed and reports
    #    "No reports were generated" (confirmed via buffer-NN.txt). The heavy,
    #    all-channels concurrent run is long enough to trigger, but the isolated
    #    run is not. An unscoped capture *always* produces a report.
    #  * --delay 0: the only reason scoping was wanted was to drop the inter-slot
    #    pacing idle (a busy-wait that otherwise dominates the warp-stall
    #    breakdown with wait/no_instruction/branch_resolving and buries the real
    #    bottleneck). Removing the delay makes the captured run pure back-to-back
    #    cuPHY compute -- no idle to exclude -- which is also the closest analogue
    #    to NCU's isolated-replay semantics, restoring NSYS<->NCU parity.
    parts += ['--slots', str(m.get('slots', 100)), '--delay', '0', '--iterations', str(m.get('iterations', 1)), '--debug', '--debug_mode', 'nsys', '--enable_gpu_metric', f"--gpu_metric_set={pass_cfg['config']}", '--gpu_metrics_frequency', str(pass_cfg['freq'])]
    parts += _profiler_bin_args('--nsys_bin', exp.get('nsys_bin'), 'nsys')
    parts += list(m.get('extra_args') or [])
    inner = ' '.join((_q(x) for x in parts))
    if m.get('sudo'):
        return [_sudo_measure_nsys_cmd(perf_dir, inner, str(stem) + '.nsys-rep', _runner_log(exp))]
    run_cmd = '( cd ' + _q(perf_dir) + ' && ' + inner + ' )'
    mv_cmd = 'mv \"$(ls -t ' + _q(perf_dir) + '/profiler-*.nsys-rep 2>/dev/null | head -1)\" ' + _q(str(stem) + '.nsys-rep')
    return [run_cmd, mv_cmd]
def _prepare_parity(exp: Dict[str, Any], out_dir: Path) -> None:
    """Pre-generate every per-channel isolation YAML so the capture commands
    (and a staged capture_plan.sh) can reference deterministic paths."""
    parity = exp.get('_parity') or {}
    if not parity.get('enabled'):
        return
    if exp.get('driver') != 'measure':
        _log('WARNING: stall_parity requires driver=measure; skipping per-channel parity captures')
        return
    label = exp['label']
    adapter = wa.get_adapter(exp)
    for cells in _parity_cells(exp):
        cdir = _cell_dir(out_dir, label, cells, exp)
        for ch in parity['channels']:
            try:
                adapter.write_isolation_config(exp, ch, _isolation_yaml_path(cdir, ch))
            except Exception as e:
                _log(f'WARNING: could not write isolation YAML for {ch} {adapter.load_point_dir(exp, cells)}: {e}')
def _discover_parity(cdir: Path) -> Dict[str, Dict[str, str]]:
    """Per-channel parity nsys passes found under ``<cells>C/parity/<CH>/``."""
    pdir = cdir / 'parity'
    out: Dict[str, Dict[str, str]] = {}
    if not pdir.is_dir():
        return out
    def _pnum(name: str) -> int:
        tail = name[4:] if name.startswith('pass') else name
        return int(tail) if tail.isdigit() else 1073741824
    for chdir in sorted(d for d in pdir.iterdir() if d.is_dir()):
        pm: Dict[str, str] = {}
        for sq in sorted(chdir.glob('pass*.sqlite'), key=lambda f: _pnum(f.stem)):
            pm[sq.stem] = str(sq.resolve())
        if not pm:
            for rep in sorted(chdir.glob('pass*.nsys-rep'), key=lambda f: _pnum(f.stem)):
                pm[rep.stem] = str(rep.resolve())
        if pm:
            out[chdir.name] = pm
    return out
def _export_cmd(exp: Dict[str, Any], stem: Path) -> str:
    return f"{_q(exp['nsys_bin'])} export --type sqlite --force-overwrite true -o {_q(str(stem) + '.sqlite')} {_q(str(stem) + '.nsys-rep')}"
def _ncu_cmds(exp: Dict[str, Any], cdir: Path, cells: int) -> List[str]:
    """Return ncu capture command(s) for one cell count (may be empty)."""
    ncu = exp['_ncu']
    if not ncu['enabled']:
        return []
    if ncu['driver'] == 'measure':
        m = exp.get('measure') or {}
        perf_dir = m.get('perf_dir', '.')
        measure_py = ncu.get('runner') or m.get('measure_py') or str(Path(perf_dir) / 'measure.py')
        parts = [sys.executable, measure_py]
        parts += _measure_common_args(m, cells, exp)
        parts += ['--slots', str(m.get('ncu_slots', 10)), '--iterations', '1', '--debug', '--debug_mode', 'ncu']
        parts += _profiler_bin_args('--ncu_bin', ncu.get('ncu_bin'), 'ncu')
        metrics = list(ncu.get('metrics') or _NCU_MEASURE_METRICS)
        metrics += [m for m in ncu.get('extra_metrics') or []
                    if m not in metrics]
        if metrics:
            parts += ['--ncu_metrics', ','.join(metrics)]
        mps = ncu.get('mps', 'control')
        if mps and mps!= 'none':
                parts += ['--ncu_mps', str(mps)]
        krgx = ncu.get('kernel_regex')
        if krgx:
            parts += ['--ncu_kernel_regex', str(krgx)]
        parts += list(ncu.get('extra_runner_args') or [])
        inner = ' '.join((_q(x) for x in parts))
        if ncu.get('sudo'):
            measure_pkg = _q(str(Path(perf_dir) / 'measure'))
            dst = _q(str(cdir / 'ncu.ncu-rep'))
            # Clear SUDO_UID/USER/GID so the profiler does not de-escalate the
            # MPS-client testbench to $SUDO_USER (which would mismatch the
            # root MPS server measure.py starts and deadlock CUDA init). See
            # the nsys _sudo_measure_nsys_cmd note for the confirmed mechanism.
            sudo_inner = 'sudo env -u SUDO_UID -u SUDO_USER -u SUDO_GID PATH=\"$PATH\" LD_LIBRARY_PATH=\"$LD_LIBRARY_PATH\" ' + inner
            # The testbench opens its log (see _runner_log) with O_CREAT.
            # Non-sudo pipeline steps create it owned by the
            # invoking user; with fs.protected_regular>=1 the kernel refuses a root
            # O_CREAT open of that cross-owned file in the sticky, world-writable
            # /tmp (not bypassed by root) -> fmt 'Permission denied'. Drop the stale
            # log before the root run (root then creates a fresh root-owned file)
            # and after it (so the next non-sudo cell's passes can recreate it).
            rm_log = 'sudo rm -f ' + _q(_runner_log(exp)) + '; '
            combined = '( WORK=\"$(mktemp -d /tmp/ncuwork.XXXXXX)\"; ln -s ' + measure_pkg + ' \"$WORK/measure\"; ' + rm_log + '( cd \"$WORK\" && ' + sudo_inner + ' ); rc=$?; ' + rm_log + 'rep=\"$(ls -t \"$WORK\"/ncu-*.ncu-rep 2>/dev/null | head -1)\"; if [ -n \"$rep\" ]; then sudo chmod a+r \"$rep\" && mv \"$rep\" ' + dst + '; else echo \"no ncu-*.ncu-rep produced in $WORK\" >&2; rc=1; fi; sudo rm -rf \"$WORK\"; exit $rc )'
            return [combined]
        run_cmd = '( cd ' + _q(perf_dir) + ' && ' + inner + ' )'
        mv_cmd = 'mv \"$(ls -t ' + _q(perf_dir) + '/ncu-*.ncu-rep 2>/dev/null | head -1)\" ' + _q(str(cdir / 'ncu.ncu-rep'))
        return [run_cmd, mv_cmd]
    if ncu['driver'] == 'run_ncu_profiling':
        runner = ncu.get('runner')
        if not runner:
            raise SystemExit(
                'ncu.driver=run_ncu_profiling requires ncu.runner (the path to '
                'run_ncu_profiling.py). This driver hands the capture to a '
                'separate tool that is not part of this one, so there is no '
                'in-tree default to fall back on; say where it is.')
        config = ncu.get('config')
        if not config:
            raise SystemExit('ncu.driver=run_ncu_profiling requires ncu.config (the YAML config path; may contain {cells})')
        config = str(config).format(cells=cells)
        parts = [sys.executable, runner, '-c', config, '--copy-to', str(cdir) + '/']
        if ncu.get('channels'):
            parts += ['--include-channels', str(ncu['channels'])]
        if not ncu.get('sudo'):
            parts += ['--no-sudo']
        parts += list(ncu.get('extra_runner_args') or [])
        return [' '.join((_q(x) for x in parts))]
    stem = cdir / 'ncu'
    if ncu.get('cmd'):
        return [ncu['cmd'].format(cells=cells, out=str(stem))]
    wl = ncu.get('workload_cmd') or exp.get('workload_cmd')
    if wl:
        workload = wl.format(cells=cells)
    else:
        # A workload whose invocation is per-load-point rather than a {cells}
        # template supplies it from its adapter instead (RU selects a config by
        # BENCHMARK_FILTER, which no cell count can express).
        workload = wa.get_adapter(exp).ncu_workload_cmd(exp, cells)
    if not workload:
        raise SystemExit('ncu.driver=wrap requires a workload_cmd (top-level or ncu.workload_cmd)')
    parts = []
    if ncu.get('sudo'):
        parts.append('sudo')
    parts.append(ncu['ncu_bin'])
    parts += list(ncu['extra_args'])
    # ``--set full`` does not guarantee the SASS op counters,
    # the tensor op paths or the two SM sub-composites, so the
    # FLOP-rate and SOL-hierarchy metrics are requested
    # explicitly here as well as on the measure path.
    # Otherwise they are silently absent under this driver and
    # only the provenance block would show it.
    wrap_metrics = list(ncu.get('metrics') or [])
    wrap_metrics += [m for m in ncu.get('extra_metrics') or []
                     if m not in wrap_metrics]
    if wrap_metrics:
        parts += ['--metrics', ','.join(wrap_metrics)]
    parts += ['-o', str(stem)]
    return [' '.join((_q(x) for x in parts)) + ' ' + workload]
def _pcsampling_csv_path(cdir: Path) -> Path:
    return cdir / 'pcsampling_stalls.csv'
def _pcsampling_build_cmd() -> str:
    """One-time build of the CUPTI sampler + decoder (idempotent)."""
    return f"{_layout.shell_command('pc_sampling_pass')} --build"
def _pcsampling_workload(exp: Dict[str, Any], cells: int) -> Optional[str]:
    """The live workload command the sampler injects into (no nsys/ncu).

    Prefers an explicit ``pc_sampling.workload`` override, else the experiment's
    ``workload_cmd`` (wrap driver), else a plain measure.py run built from the
    measure block (driver=measure). Returns None when nothing is runnable.
    """
    ps = exp['_pcsampling']
    if ps.get('workload'):
        return str(ps['workload']).format(cells=cells)
    if exp.get('workload_cmd'):
        return str(exp['workload_cmd']).format(cells=cells)
    m = exp.get('measure') or {}
    if not m:
        return
    perf_dir = m.get('perf_dir', '.')
    measure_py = m.get('measure_py') or str(Path(perf_dir) / 'measure.py')
    parts = [sys.executable, measure_py]
    parts += _measure_common_args(m, cells, exp)
    parts += ['--slots', str(ps.get('slots') or m.get('slots', 100)), '--delay', str(m.get('delay', 10000)), '--iterations', str(m.get('iterations', 1))]
    parts += list(m.get('extra_args') or [])
    inner = ' '.join((_q(x) for x in parts))
    return '( cd ' + _q(perf_dir) + ' && ' + inner + ' )'
def _pcsampling_cmds(exp: Dict[str, Any], cdir: Path, cells: int) -> List[str]:
    """Per-cell PC-sampling pass: run the live workload under the injected
    sampler and decode into pcsampling_stalls.csv (via pc_sampling_pass.py)."""
    ps = exp['_pcsampling']
    if not ps['enabled']:
        return []
    wl = _pcsampling_workload(exp, cells)
    if not wl:
        raise SystemExit('pc_sampling.enabled but no workload: set pc_sampling.workload, workload_cmd, or a measure block')
    parts = (['env', f"PYTHONPATH={_layout.env()['PYTHONPATH']}"] + _layout.command('pc_sampling_pass')
             + ['run', '--workload', wl, '--out-dir', str(cdir)])
    for key, flag in [('sampling_period', '--sampling-period'), ('collection_mode', '--collection-mode'), ('hw_buf_size', '--hw-buf-size'), ('circular_buf_count', '--circular-buf-count'), ('circular_buf_record_count', '--circular-buf-record-count'), ('scratch_buf_size', '--scratch-buf-size')]:
        if ps.get(key) is not None:
            parts += [flag, str(int(ps[key]))]
    if ps.get('extra_args'):
        parts += ['--extra-args', str(ps['extra_args'])]
    return [' '.join((_q(x) for x in parts))]
def _cell_dir(out_dir: Path, label: str, cells: int, exp: Optional[Dict[str, Any]]=None) -> Path:
    """Per-load-point capture dir. The leaf name is the workload\'s (cuBB: ``<N>C``)."""
    if exp is None:
        return out_dir / label / f'{cells}C'
    return out_dir / label / wa.get_adapter(exp).load_point_dir(exp, cells)
def _ncu_outputs_exist(exp: Dict[str, Any], cdir: Path) -> bool:
    """True if this cell\'s ncu report(s) are already present (resume check)."""
    ncu = exp['_ncu']
    if not ncu['enabled']:
        return True
    if ncu['driver'] in ['measure', 'wrap']:
        return (cdir / 'ncu.ncu-rep').exists()
    return any(cdir.glob('*.ncu-rep'))
def build_plan(exp: Dict[str, Any], out_dir: Path, passes: List[str], skip_existing: bool=False, dry_run: bool=False) -> List[Tuple[str, str]]:
    """Return an ordered list of (description, shell_command).

    When ``skip_existing`` is set (resume), per-pass capture/export and per-cell
    ncu steps whose output artifacts already exist are replaced by no-op
    placeholder steps (empty command) so a re-run after a late failure does not
    redo completed work. A step with an empty command is logged and skipped by
    ``run_live``.

    ``dry_run`` keeps the rewritten pass configs out of *out_dir*; see
    :func:`_apply_nsys_caps`.
    """
    # Here rather than in the run entry points: --dry-run builds the plan and
    # prints it without going through either, and a dry run that showed the
    # unfiltered configs would be describing commands the real run will not
    # issue. The plan is the one thing all three paths share.
    _apply_nsys_caps(exp, out_dir, dry_run=dry_run)
    steps = []
    label = exp['label']
    driver = exp['driver']
    adapter = wa.get_adapter(exp)
    power = exp['_power']
    lock = _clock_lock_cmd(exp)
    if lock:
        steps.append(('lock SM clock', lock))
    if exp['_pcsampling']['enabled'] and exp['_pcsampling']['build']:
            steps.append(('build CUPTI PC sampler (once)', _pcsampling_build_cmd()))
    for cells in exp['cells']:
        cdir = _cell_dir(out_dir, label, cells, exp)
        lp_tag = adapter.load_point_dir(exp, cells)
        steps.append((f'--- {label} {lp_tag} ---', f'mkdir -p {_q(str(cdir))}'))
        power_here = power['enabled'] and (not (skip_existing and _power_csv_path(cdir).exists()))
        if power['enabled'] and skip_existing and _power_csv_path(cdir).exists():
                    steps.append((f'power SKIP exists ({lp_tag})', ''))
        if power_here:
            steps.append((f'power start ({lp_tag})', _power_start_cmd(exp, cdir)))
        for pname in passes:
            pcfg = exp['_passes'][pname]
            stem = cdir / pname
            sqlite = Path(str(stem) + '.sqlite')
            nsysrep = Path(str(stem) + '.nsys-rep')
            if skip_existing and sqlite.exists():
                steps.append((f'{pname} SKIP exists ({lp_tag})', ''))
            else:
                if skip_existing and nsysrep.exists():
                    steps.append((f'{pname} capture SKIP exists ({lp_tag})', ''))
                else:
                    for c in adapter.capture_cmds(exp, pcfg, stem, cells):
                        steps.append((f'{pname} capture ({lp_tag})', c))
                steps.append((f'{pname} export sqlite ({lp_tag})', _export_cmd(exp, stem)))
        if power_here:
            steps.append((f'power stop ({lp_tag})', _power_stop_cmd(cdir)))
        if exp['_pcsampling']['enabled']:
            if skip_existing and _pcsampling_csv_path(cdir).exists():
                steps.append((f'pcsampling SKIP exists ({lp_tag})', ''))
            else:
                for c in _pcsampling_cmds(exp, cdir, cells):
                    steps.append((f'pcsampling pass ({lp_tag})', c))
        if skip_existing and _ncu_outputs_exist(exp, cdir) and exp['_ncu']['enabled']:
            steps.append((f'ncu SKIP exists ({lp_tag})', ''))
        else:
            for c in _ncu_cmds(exp, cdir, cells):
                steps.append((f'ncu capture ({lp_tag})', c))
        parity = exp.get('_parity') or {}
        if parity.get('enabled') and driver == 'measure' and (cells in _parity_cells(exp)):
            for ch in parity['channels']:
                iso_yaml = _isolation_yaml_path(cdir, ch)
                for pname in parity['wsr_passes']:
                    pcfg = exp['_passes'].get(pname)
                    if not pcfg:
                        steps.append((f'parity {ch} {pname} MISSING config -> skip ({lp_tag})', ''))
                        continue
                    stem = cdir / 'parity' / ch / pname
                    sqlite = Path(str(stem) + '.sqlite')
                    nsysrep = Path(str(stem) + '.nsys-rep')
                    if skip_existing and sqlite.exists():
                        steps.append((f'parity {ch} {pname} SKIP exists ({lp_tag})', ''))
                    else:
                        if skip_existing and nsysrep.exists():
                            steps.append((f'parity {ch} {pname} capture SKIP exists ({lp_tag})', ''))
                        else:
                            steps.append((f'parity {ch} mkdir ({lp_tag})', f'mkdir -p {_q(str(stem.parent))}'))
                            for c in adapter.parity_capture_cmds(exp, iso_yaml, pcfg, stem, cells):
                                steps.append((f'parity {ch} {pname} capture ({lp_tag})', c))
                        steps.append((f'parity {ch} {pname} export sqlite ({lp_tag})', _export_cmd(exp, stem)))
    reset = _clock_reset_cmd(exp)
    if reset:
        steps.append(('reset SM clock', reset))
    return steps
def _ncu_arg(ncu: Dict[str, Any], flag: str, default: str) -> str:
    """The value NCU will run with for *flag*: *default* (NCU's own) unless told.

    Only the wrap driver's arguments are ours to read; the other drivers pass
    their own, which is recorded as unknown rather than guessed.
    """
    if ncu.get('driver', 'wrap') != 'wrap':
        return 'unknown'
    args = [str(a) for a in ncu.get('extra_args') or []]
    for i, a in enumerate(args):
        if a == flag and i + 1 < len(args):
            return args[i + 1]
        if a.startswith(flag + '='):
            return a.split('=', 1)[1]
    return default
def _ncu_cache_control(ncu: Dict[str, Any]) -> str:
    return _ncu_arg(ncu, '--cache-control', 'all')
def _config_block(exp: Dict[str, Any]) -> Dict[str, Any]:
    block = {'label': exp['label'], 'peak_dram_bw_gbps': exp['peak_dram_bw_gbps'], 'deadline_percentile': exp['deadline_percentile'], 'slot_budget_us': exp['slot_budget_us'], 'nvtx_range': exp['nvtx_range'], 'nsys_bin': exp['nsys_bin'], 'ncu_bin': exp['ncu_bin']}
    # Slot labelling: the adapter owns both, so a non-cuBB workload states its
    # pattern directly instead of going through a measure YAML.
    adapter = wa.get_adapter(exp)
    tdd_pat = adapter.slot_roles(exp)
    tdd_n = adapter.pattern_len(exp)
    if tdd_pat:
        block['tdd_pattern'] = tdd_pat
    if tdd_n and int(tdd_n) > 1:
        block['pattern_len'] = int(tdd_n)
    if exp.get('sweep_json'):
        block['sweep_json'] = str(Path(exp['sweep_json']).resolve())
    if exp.get('thresholds'):
        block['thresholds'] = exp['thresholds']
    # Present only when a signal was deliberately not collected. The analyzer
    # reads it to say which signal and why, instead of reporting an absence it
    # would otherwise have to guess the cause of.
    if exp.get('_dram_c2c'):
        block['dram_c2c'] = exp['_dram_c2c']
    if exp.get('sm_allocation'):
        block['sm_allocation'] = exp['sm_allocation']
    ncu = exp.get('_ncu') or {}
    if ncu.get('enabled'):
        block['ncu_cache_control'] = _ncu_cache_control(ncu)
        block['ncu_replay_mode'] = _ncu_arg(ncu, '--replay-mode', 'kernel')
    # The clock the run asked for, so the analyzer can check it against what
    # the power sampler observed instead of assuming the pin took effect.
    # power.lock_sm_clock_mhz wins when set: it is an orchestrator-level
    # nvidia-smi lock applied around the captures, so it is what the GPU was
    # actually told, whereas measure.freq is what measure.py was told.
    _freq = (exp.get('_power') or {}).get('lock_sm_clock_mhz')
    if _freq is None:
        _freq = (exp.get('measure') or {}).get('freq')
    if _freq is not None:
        try:
            block['requested_clock_mhz'] = float(_freq)
        except (TypeError, ValueError):
            pass
    # Provenance only, and only off the default, so cuBB manifests are byte
    # identical. The analyzer ignores config keys it does not declare.
    if wa.workload_name(exp) != wa.DEFAULT_WORKLOAD:
        adapter = wa.get_adapter(exp)
        block['workload'] = wa.workload_name(exp)
        block['workload_description'] = adapter.describe_workload(exp)
        block['delay_kernel_patterns'] = list(adapter.delay_kernel_patterns(exp))
        block['infra_kernel_patterns'] = list(adapter.infra_kernel_patterns(exp))
        block['slot_roles'] = adapter.slot_roles(exp)
        # What the load-point integers mean. Without it a consumer reads
        # them as a cell ramp -- lowest that binds is the cliff, highest that
        # passes is the ceiling -- which is wrong for a workload whose load
        # points are an unordered set of configurations. Absent (the cuBB
        # case) layers.load_axis supplies exactly that cell-ramp reading.
        block['load_axis'] = adapter.load_axis(exp)
    pw = exp.get('_power') or {}
    if pw.get('budget_w') is not None:
        block['power_budget_w'] = pw['budget_w']
    if pw.get('freq_exponent') is not None:
        block['power_freq_exponent'] = pw['freq_exponent']
    # What the parity check was asked for versus what it could capture. Only
    # the surviving channels reach the manifest's load points, so without this
    # the report cannot tell "agreed" from "never attempted" -- the warning
    # about non-isolable channels would live only in the run log.
    _par = exp.get('_parity') or {}
    if _par.get('enabled') and (_par.get('skipped_channels') or _par.get('requested_channels')):
        cov = {'requested_channels': list(_par.get('requested_channels') or []),
               'isolable_channels': list(_par.get('channels') or []),
               'skipped_channels': list(_par.get('skipped_channels') or [])}
        if _par.get('skip_reason'):
            cov['skip_reason'] = _par['skip_reason']
        block['stall_parity_coverage'] = cov
    return block
def _set_pattern(lp: Dict[str, Any], adapter: Any,
                 exp: Dict[str, Any], tok: int) -> None:
    """Record which pattern a load point ran, when the workload has one.

    Written only when there is a pattern to write. A workload with a single
    implicit pattern -- every cuBB run to date -- produces the manifest it
    always did, rather than one carrying a null that every downstream document,
    fixture and golden would then have to grow a slot for.
    """
    pat = adapter.load_point_pattern(exp, tok)
    if pat not in (None, ''):
        lp['pattern'] = str(pat)


def build_manifest_predicted(exp: Dict[str, Any], out_dir: Path, passes: List[str]) -> Dict[str, Any]:
    """Manifest pointing at the paths the plan WILL produce (for stage mode)."""
    label = exp['label']
    lps = []
    adapter = wa.get_adapter(exp)
    for tok in exp['cells']:
        cells = tok
        cdir = _cell_dir(out_dir, label, cells, exp)
        np_map = {p: str((cdir / f'{p}.sqlite').resolve()) for p in passes}
        lp = {'cells': adapter.load_point_cells(exp, tok),
              'channel': exp['channel'], 'nsys_passes': np_map,
              'name': adapter.load_point_name(exp, cells)}
        _set_pattern(lp, adapter, exp, tok)
        # run_ncu_profiling names its own reports, so only wrap and measure,
        # which both land ncu.ncu-rep, have a path to predict.
        if exp['_ncu']['enabled'] and exp['_ncu']['driver'] in ('wrap', 'measure'):
                lp['ncu'] = [str((cdir / 'ncu.ncu-rep').resolve())]
        if exp['_power']['enabled']:
            lp['power_csv'] = str(_power_csv_path(cdir).resolve())
        if exp['_pcsampling']['enabled']:
            lp['pcsampling_csv'] = str(_pcsampling_csv_path(cdir).resolve())
        parity = exp.get('_parity') or {}
        if parity.get('enabled') and exp['driver'] == 'measure' and (cells in _parity_cells(exp)):
            pm = {}
            for ch in parity['channels']:
                chmap = {p: str((cdir / 'parity' / ch / f'{p}.sqlite').resolve()) for p in parity['wsr_passes']}
                if chmap:
                    pm[ch] = chmap
            if pm:
                lp['stall_parity'] = pm
        lps.append(lp)
    return {'config': _config_block(exp), 'load_points': lps}
def build_manifest_discovered(exp: Dict[str, Any], out_dir: Path) -> Dict[str, Any]:
    """Manifest from whatever capture files actually exist (assemble mode)."""
    label = exp['label']
    base = out_dir / label
    lps = []
    if not base.is_dir():
        raise SystemExit(f'no capture dir found: {base}')
        # Load-point dir naming is the workload's (cuBB: '<N>C'), so the scan
        # asks the adapter both which dirs are load points and what integer
        # each one carries.
    adapter = wa.get_adapter(exp)
    cell_dirs = sorted((d for d in base.iterdir() if d.is_dir() and adapter.parse_load_point_dir(exp, d.name) is not None), key=lambda d: adapter.parse_load_point_dir(exp, d.name))
    for cdir in cell_dirs:
        cells = adapter.parse_load_point_dir(exp, cdir.name)
        if cells is None:
            continue
        def _pnum(name: str) -> int:
            tail = name[4:] if name.startswith('pass') else name
            return int(tail) if tail.isdigit() else 1073741824
        pass_names = sorted({f.stem for f in cdir.glob('pass*.sqlite')} | {f.stem for f in cdir.glob('pass*.nsys-rep')}, key=_pnum)
        np_map = {}
        for p in pass_names:
            sq = cdir / f'{p}.sqlite'
            rep = cdir / f'{p}.nsys-rep'
            if sq.exists():
                np_map[p] = str(sq.resolve())
            else:
                if rep.exists():
                    np_map[p] = str(rep.resolve())
        if not np_map:
            continue
        lp = {'cells': adapter.load_point_cells(exp, cells),
              'channel': exp['channel'], 'nsys_passes': np_map,
              'name': adapter.load_point_name(exp, cells)}
        _set_pattern(lp, adapter, exp, cells)
        ncu_files = sorted((str(x.resolve()) for x in cdir.glob('*.ncu-rep')))
        ncu_files += sorted((str(x.resolve()) for x in cdir.glob('*ncu*.csv')))
        if ncu_files:
            lp['ncu'] = ncu_files
        pcsv = cdir / 'power.csv'
        if pcsv.exists():
            lp['power_csv'] = str(pcsv.resolve())
        stalls = cdir / 'pcsampling_stalls.csv'
        if stalls.exists():
            lp['pcsampling_csv'] = str(stalls.resolve())
        parity = _discover_parity(cdir)
        if parity:
            lp['stall_parity'] = parity
        lps.append(lp)
    if not lps:
        raise SystemExit(f'no pass captures found under {base}')
    return {'config': _config_block(exp), 'load_points': lps}
def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)
def _apply_nsys_caps(exp: Dict[str, Any], out_dir: Path, dry_run: bool=False) -> None:
    """Ask this nsys only for counters it can actually return.

    The C2C rows are the case that matters: below nsys 2026.7 they are
    accepted and come back empty, so a run that asked for them looks
    successful and has no DRAM data, with nothing anywhere saying why. Here
    the configs are rewritten without those two metrics into the run
    directory, and the substitution is recorded on the experiment so it
    reaches the manifest, the analyzer's warnings and the dashboard -- the
    reader is told the axis is missing and told what to install to get it.

    Nothing happens on a part whose configs never named a ``ctc__`` counter,
    which is every discrete board: they have a DRAM controller to meter.

    Under ``dry_run`` the rewrite still happens, because performing it is what
    proves it can be performed -- a config that will not round-trip should say
    so while validating the plan rather than at capture time. The result goes
    to a temporary directory that is discarded, and the plan quotes the path a
    real run would write, so validating a plan leaves nothing behind in the
    run directory.
    """
    per_pass = {name: nc.ctc_metric_ids(p['config'])
                for name, p in exp['_passes'].items()}
    per_pass = {k: v for k, v in per_pass.items() if v}
    if not per_pass:
        return
    v = nc.version(exp.get('nsys_bin', 'nsys'))
    if nc.supports_ctc(v):
        return
    need = '.'.join(str(n) for n in nc.CTC_MIN_NSYS)
    have = nc.version_str(v)
    dest_dir = out_dir / 'nsys_config'
    if dry_run:
        with tempfile.TemporaryDirectory(prefix='nsys-caps-') as tmp:
            for name in per_pass:
                src = exp['_passes'][name]['config']
                nc.without_ctc(src, Path(tmp) / Path(src).name)
                exp['_passes'][name]['config'] = str(dest_dir / Path(src).name)
    else:
        for name in per_pass:
            src = exp['_passes'][name]['config']
            exp['_passes'][name]['config'] = str(
                nc.without_ctc(src, dest_dir / Path(src).name))
    exp['_dram_c2c'] = {
        'collected': False,
        'nsys_version': have,
        'nsys_required': need,
        'metrics': sorted({m for ms in per_pass.values() for m in ms}),
        'passes': sorted(per_pass),
        'fallback': 'dram_l2miss',
    }
    _log(f'nsys {have} < {need}: dropping C2C DRAM counters from '
         f'{len(per_pass)} pass config(s) -- they collect nothing on this '
         f'build. Memory traffic will come from L2 lookup-miss sectors.')


def _write_manifest(manifest: Dict[str, Any], manifest_path: Path) -> None:
    """Write *manifest* with every path inside its own directory made relative.

    Paths outside it -- the nsys and ncu binaries, a latency file kept
    elsewhere -- stay absolute.
    """
    base = manifest_path.resolve().parent

    def rel(node: Any) -> Any:
        if isinstance(node, dict):
            return {k: rel(v) for k, v in node.items()}
        if isinstance(node, list):
            return [rel(v) for v in node]
        if isinstance(node, str) and os.path.isabs(node):
            try:
                return str(Path(node).relative_to(base))
            except ValueError:
                return node
        return node
    manifest_path.write_text(json.dumps(rel(manifest), indent=2))


def run_stage(exp: Dict[str, Any], out_dir: Path, passes: List[str], manifest_path: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    _prepare_parity(exp, out_dir)
    steps = build_plan(exp, out_dir, passes)
    plan_path = out_dir / f"capture_plan_{exp['label']}.sh"
    lines = ['#!/usr/bin/env bash', '# Auto-generated by run_capture_sweep.py (stage mode). Run on the GPU host.', f"# experiment: {exp['label']}   driver: {exp['driver']}   passes: {','.join(passes)}", 'set -uo pipefail', '']
    for desc, cmd in steps:
        if desc.startswith('---'):
            lines += ['', f'echo {_q(desc)}']
        lines.append(f"echo {_q('  > ' + desc)}")
        lines.append(cmd)
    plan_path.write_text('\n'.join(lines) + '\n')
    plan_path.chmod(493)
    manifest = build_manifest_predicted(exp, out_dir, passes)
    _write_manifest(manifest, manifest_path)
    _log(f'wrote capture plan : {plan_path}')
    _log(f'wrote manifest     : {manifest_path}')
    _log('next: copy the plan to the GPU host, run it, then run utilization_analyzer.py with the manifest (or this tool in assemble/--analyze mode).')
    return plan_path
def _capture_env() -> Dict[str, str]:
    """Environment for capture steps with any ambient CUPTI injector scrubbed.

    nsys/ncu captures must NEVER run under the PC-sampling injector: an exported
    CUDA_INJECTION64_PATH would load libpc_sampling_continuous.so into nsys (and
    its CudaGpuInfoDump helper), perturbing the gpu-metrics capture that is the
    primary evidence. The PC-sampling pass (pc_sampling_pass.py) re-adds the var
    for its own workload subprocess, so removing it here is safe for that step too.
    """
    env = dict(os.environ)
    env.pop('CUDA_INJECTION64_PATH', None)
    env.pop('INJECTION_PARAM', None)
    return env

def _abort_power_samplers(exp: Dict[str, Any], out_dir: Path, env: Dict[str, str]) -> None:
    """Stop every sampler a failed run left behind, and set its CSV aside.

    A sampler is started with no duration and stopped by a later plan step, so
    a step that fails in between leaves it writing. Its PID file is the mark
    of a sampler that was started and never stopped. The CSV it wrote covers a
    load point whose captures did not finish, so it is renamed rather than
    left where a resumed run would take it as that load point's power data.
    """
    base = out_dir / exp['label']
    if not base.is_dir():
        return
    for pid in sorted(base.glob(f'*/{_power_pid_path(Path()).name}')):
        cdir = pid.parent
        subprocess.run(_power_stop_cmd(cdir), shell=True, executable='/bin/bash', env=env)
        csv = _power_csv_path(cdir)
        if csv.exists():
            aside = csv.with_name(csv.name + '.incomplete')
            csv.replace(aside)
            _log(f'stopped power sampler for {cdir.name}; its partial CSV is {aside.name}')
def run_live(exp: Dict[str, Any], out_dir: Path, passes: List[str], manifest_path: Path, keep_going: bool, skip_existing: bool=False) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    _prepare_parity(exp, out_dir)
    steps = build_plan(exp, out_dir, passes, skip_existing=skip_existing)
    cap_env = _capture_env()
    try:
        _run_steps(steps, cap_env, keep_going)
    except BaseException:
        _abort_power_samplers(exp, out_dir, cap_env)
        raise
    manifest = build_manifest_discovered(exp, out_dir)
    _write_manifest(manifest, manifest_path)
    _log(f'wrote manifest     : {manifest_path}')
    return manifest
def _run_steps(steps: List[Tuple[str, str]], cap_env: Dict[str, str], keep_going: bool) -> None:
    for desc, cmd in steps:
        if desc.startswith('---'):
            _log(desc)
            rc = subprocess.run(cmd, shell=True, executable='/bin/bash', env=cap_env).returncode
            if rc!= 0 and (not keep_going):
                raise SystemExit(f'step failed (rc={rc}): {desc} (use --keep-going to continue)')
        else:
            if not cmd:
                _log(f'  > {desc} -- skipping (resume)')
                continue
            _log(f'  > {desc}')
            _log(f'    $ {cmd}')
            rc = subprocess.run(cmd, shell=True, executable='/bin/bash', env=cap_env).returncode
            if rc!= 0:
                msg = f'step failed (rc={rc}): {desc}'
                if keep_going:
                    _log('WARNING: ' + msg + ' -- continuing')
                else:
                    raise SystemExit(msg + ' (use --keep-going to continue)')
#: Where ``run_all.py`` lands the latency sweep in a run directory. Every one
#: of its branches -- fresh, reused, resumed, re-run -- writes or copies the
#: sweep to this name, so it is a convention assemble mode can rely on.
LATENCY_SWEEP_NAME = 'latency_sweep.json'


def _discover_latency_sweep(exp: Dict[str, Any], out_dir: Path) -> Optional[Path]:
    """The latency sweep sitting in *out_dir*, unless the experiment named one.

    Assemble mode reconstructs a run from the files on disk, and the latency
    sweep is one of those files. It used to be the one input assemble did not
    look for: ``sweep_json`` is set by ``run_all.py`` at runtime and is absent
    from the experiment JSON, so assembling a completed run dropped every
    latency-derived field -- ``latency_pq_us``, ``deadline_us``,
    ``deadline_headroom`` -- and anything derived from them, silently.
    The run still succeeded and the summary printed '-' for deadline headroom,
    which reads like "not measured" rather than "thrown away".
    """
    if exp.get('sweep_json'):
        return None
    cand = out_dir / LATENCY_SWEEP_NAME
    return cand if cand.is_file() else None


def run_assemble(exp: Dict[str, Any], out_dir: Path, manifest_path: Path) -> Dict[str, Any]:
    found = _discover_latency_sweep(exp, out_dir)
    if found is not None:
        exp['sweep_json'] = str(found)
        _log(f'found latency sweep: {found.name} (deadline axis available)')
    elif not exp.get('sweep_json'):
        _log(f'no {LATENCY_SWEEP_NAME} in {out_dir}: no deadline axis -- '
             'latency_pq_us, deadline_us and deadline_headroom will be absent')
    manifest = build_manifest_discovered(exp, out_dir)
    _write_manifest(manifest, manifest_path)
    n = len(manifest['load_points'])
    _log(f'assembled manifest : {manifest_path}  ({n} load points)')
    return manifest
def run_analysis(manifest_path: Path, out_dir: Path, label: str,
                 per_cell: bool = True) -> None:
    """Run the analysis and write the documents the rest of the run reads.

    ``measurement_<label>.json`` is the one this always writes; a tree that
    derives anything further from it writes that beside it and the two are
    joined back in memory by whichever step needs both. The CSV is written
    from the joined view because it is a human-facing summary, not a pipeline
    input.

    With *per_cell*, each load point is also analyzed on its own into
    ``measurement_<label>_<load point>.json``, named the way its workload names
    capture dirs (``8C`` for cuBB, ``cfg02`` for a workload whose load is a
    configuration). A load point is the unit of work and a sweep is a
    composition of them (``test_golden`` pins that the two agree value for
    value), so putting each on disk costs one more pass over captures already
    read and makes a single one something that can be re-analyzed, compared
    across runs, or handed over without the rest of the sweep.
    """
    from ..measure import utilization_analyzer as ha
    from ..common import layers
    from ..measure import run_measure as rm
    cfg, lps = ha.load_manifest(str(manifest_path))
    measurement, extra = rm.analyze(cfg, lps)
    out_csv = out_dir / f'measurement_{label}.csv'
    meas_json = out_dir / f'measurement_{label}.json'
    joined = rm.joined(measurement, extra)
    ha.write_csv(joined, str(out_csv))
    ha.write_json(measurement, str(meas_json))
    _log(f'wrote analysis CSV : {out_csv}')
    _log(f'wrote measurement  : {meas_json}')
    second = rm.write_extra(str(out_dir), label, extra, default=ha._json_default)
    if second:
        _log(f'wrote              : {second}')
    if per_cell and len(lps) > 1:
        # Named from the document's own axis rather than by asking an adapter:
        # config.load_axis already carries the tag the workload chose for each
        # load point (that is what it is for), and rebuilding a stub experiment
        # to ask again needs the workload's whole config block -- which a
        # manifest does not carry, so the ask failed for exactly the workloads
        # whose names are not '<N>C'. Naming these files <N>C unconditionally
        # would say "cells" about a load point that is a configuration.
        for lp in lps:
            name = rm.file_token(layers.load_point_tag(
                measurement, {'cells': lp.cells, 'pattern': lp.pattern}))
            # Non-fatal: one load point that cannot be re-analyzed on its own
            # should not fail a sweep whose own document is already written.
            try:
                path = out_dir / f'measurement_{label}_{name}.json'
                ha.write_json(rm.measure_cell(cfg, lp), str(path))
                _log(f'wrote load point   : {path.name}')
            except Exception as e:
                _log(f'WARNING: could not analyze {name} on its own ({e})')
    ha.print_summary(joined)
    # Whichever dashboard this tree has: the one that reads both documents
    # when there are two, and the measurement renderer otherwise.
    html = out_dir / ('dashboard_' + label + '.html')
    both = _layout.find('plot_utilization_headroom') if second else None
    if both:
        _log(f"dashboard: python3 -m {_layout.module('plot_utilization_headroom')} {meas_json} "
             f'--second {second} -o {html}')
    else:
        _log(f"dashboard: python3 -m {_layout.module('plot_measurement')} "
             f'{meas_json} -o {html}')
def main(argv: Optional[List[str]]=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('mode', choices=['stage', 'live', 'assemble'])
    ap.add_argument('--experiment', help='experiment JSON (see experiments/experiment.du.gb203-rtxpro4500.72a.json)')
    ap.add_argument('--sdk-root', default=None, help='override experiment sdk_root (expands {sdk_root} in all string fields)')
    ap.add_argument('--out-dir', default=_layout.runs_dir(), help='root dir for captures + outputs (default: runs/ in the tool directory, or in the working directory for an installed copy)')
    ap.add_argument('--cells', nargs='+', default=None, metavar='N',
                    help='cell counts to capture, overriding the experiment; '
                         'e.g. --cells 8 for one point, --cells 4 8 12 or '
                         '--cells 4,8,12 for a sweep')
    ap.add_argument('--patterns', nargs='+', default=None, metavar='NAME',
                    help='patterns to capture, by name or by the slug used for '
                         'the capture dir; combines with --cells to pick one '
                         'cell count of one pattern')
    ap.add_argument('--passes', nargs='+', default=None, help='subset of passes, e.g. --passes 1 3 (default: all 6)')
    ap.add_argument('--gpu-metrics-frequency', type=int, default=None, metavar='HZ',
                    help=f'nsys GPU-metrics sampling rate for every pass, in Hz '
                         f'(default: the experiment\'s gpu_metrics_frequency, else '
                         f'{GPU_METRICS_FREQUENCY_HZ}); a pass in the experiment\'s '
                         f'pass_frequency keeps its own rate')
    ap.add_argument('--manifest', default=None, help='manifest path to write/read (default: <out-dir>/manifest_<label>.json)')
    ap.add_argument('--analyze', action='store_true', help='after live/assemble, run utilization_analyzer + emit CSV/JSON')
    ap.add_argument('--keep-going', action='store_true', help='live: continue after a failed step')
    args = ap.parse_args(argv)
    exp = _load_experiment(args.experiment, sdk_root=args.sdk_root,
                           cells=_parse_cells(args.cells),
                           patterns=args.patterns,
                           gpu_metrics_frequency=args.gpu_metrics_frequency)
    out_dir = Path(args.out_dir).resolve()
    passes = _selected_passes(exp, args.passes)
    if not passes:
        ap.error('no passes selected')
    manifest_path = Path(args.manifest).resolve() if args.manifest else out_dir / f"manifest_{exp['label']}.json"
    if args.mode == 'stage':
        run_stage(exp, out_dir, passes, manifest_path)
        if args.analyze:
            _log('note: --analyze ignored in stage mode (no captures yet)')
        return 0
    if args.mode == 'live':
        run_live(exp, out_dir, passes, manifest_path, args.keep_going)
        if args.analyze:
            run_analysis(manifest_path, out_dir, exp['label'])
        return 0
    run_assemble(exp, out_dir, manifest_path)
    if args.analyze:
        run_analysis(manifest_path, out_dir, exp['label'])
    return 0
if __name__ == '__main__':
    raise SystemExit(main())