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

"""Measurement entry point: captures in, objective quantities out.

Produces ``measurement_<label>.json``, which carries what was measured --
duty cycle, saturation, occupancy, latency tails and violation rates, FLOP/s,
SOL, power, memory, clocks, and the provenance of every counter behind them.
Every field in it is a quantity read off the hardware or computed from ones
that were; ``layers.py`` is the manifest that says so field by field.

Way in: ``--manifest`` runs the analysis from captures, the same path
``run_all.py`` takes. ``--nsys`` / ``--nsys-passes`` do the same for a single
load point without a manifest.

This module is also where the analysis CLI lives -- it moved off
``utilization_analyzer.py`` so that module could become a pure measurement
library. Running an analysis and writing its documents is an orchestration
job, not a measurement one.
"""
from __future__ import annotations
if not __package__:
    raise SystemExit('run this as a module, from the tool directory: '
                     'PYTHONPATH=.. python3 -m gpu_perf_profile.measure.run_measure')

import argparse
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional

_HERE = os.path.dirname(os.path.abspath(__file__))

from .. import _layout
from ..common import layers as L

#: Whatever this tree derives from a measurement beyond the measurement
#: itself. Absent in a release, and nothing below names what it would be --
#: the extension owns the second document's name, its content and the flag
#: that reads one back in, so a tree without it has one document and no
#: account of a second.
_ext = _layout.optional('analysis_ext')


def analyze(cfg, load_points) -> tuple:
    """The measurement document, and whatever else this tree derives from it.

    The second value is ``None`` unless an extension is installed. Callers
    write whichever documents they get back; none of them has to know which
    tree it is running in, and a released tree cannot lose a completed
    analysis to an ImportError raised after the captures are already spent.
    """
    measurement = measure(cfg, load_points)
    if _ext is None:
        return measurement, None
    return measurement, _ext.derive(measurement, cfg.thresholds)


def joined(measurement: Dict[str, Any],
           extra: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """The documents as one, for the CSV and the stdout summary.

    Those two are for a person reading the run rather than inputs to
    anything, which is the only reason a joined view exists at all.
    """
    if _ext is None or extra is None:
        return measurement
    return _ext.merge(measurement, extra)


_UNSAFE_FILENAME_RX = re.compile(r'[^A-Za-z0-9._+-]')


def file_token(value: Any) -> str:
    """*value* as a single path component, safe to put in an output filename.

    Labels come from the manifest or ``--label`` and load-point tags can be
    ``'103/8C'``, so a separator or ``..`` in either would otherwise place the
    file outside the output directory. Every character outside
    ``[A-Za-z0-9._+-]`` becomes ``_`` and leading dots are dropped; an
    ordinary label comes back unchanged.

    Args:
        value: A label or load-point tag; converted with ``str()``.

    Returns:
        A non-empty string with no path separator and no leading dot.

    Examples:
        >>> file_token('du_gb203_72a')
        'du_gb203_72a'
        >>> file_token('103/8C')
        '103_8C'
        >>> file_token('../x')
        '_x'
    """
    tok = _UNSAFE_FILENAME_RX.sub('_', str(value)).lstrip('.')
    return tok or '_'


def write_extra(out_dir: str, label: str, extra: Optional[Dict[str, Any]],
                default=None) -> Optional[str]:
    """Write the second document, if this tree produced one. Returns its path."""
    if _ext is None or extra is None:
        return None
    path = os.path.join(out_dir, _ext.filename(file_token(label)))
    with open(path, 'w') as fh:
        json.dump(extra, fh, indent=1, default=default)
    return path


def measure(cfg, load_points) -> Dict[str, Any]:
    """Run the analysis and return the measurement document."""
    from . import utilization_analyzer as ha
    return ha.compose(cfg, load_points)  # resolves device constants first


def measure_cell(cfg, load_point) -> Dict[str, Any]:
    """The measurement document for one cell count.

    A composition of exactly one load point, not a different code path: the
    same ``compose``, so a single-cell document differs from a sweep document
    only in what one cell can support. ``layers.SWEEP_ONLY`` names the fields
    that are consequently null.

    The point of emitting these separately is that a cell is the unit of work.
    A sweep is N of them, and having each on disk means one cell can be
    re-analyzed, compared across runs, or handed to a customer without the
    others.
    """
    import copy
    # A copy because compose resolves device constants onto cfg and would
    # otherwise let one cell's capture decide the constants for the next.
    return measure(copy.copy(cfg), [load_point])


def _label(report: Dict[str, Any], fallback: str = 'report') -> str:
    return (report.get('config') or {}).get('label') or fallback


def parse_reference_lines(pairs: List[str]) -> Dict[str, Any]:
    """``KEY=VALUE`` strings into the ``reference_lines`` mapping.

    An unrecognised key is an error rather than a warning. A mistyped reference
    line would otherwise be silently dropped and the chart would come out with
    no annotation, which looks exactly like the default.
    """
    out: Dict[str, Any] = {}
    for pair in pairs or []:
        key, sep, raw = pair.partition('=')
        key = key.strip()
        if not sep:
            raise ValueError(f'--reference-line needs KEY=VALUE, got {pair!r}')
        if key not in L.REFERENCE_LINE_KEYS:
            raise ValueError(
                f'unknown reference line {key!r}; accepted keys are '
                f'{", ".join(sorted(L.REFERENCE_LINE_KEYS))}')
        try:
            out[key] = float(raw)
        except ValueError:
            raise ValueError(f'--reference-line {key} needs a number, got {raw!r}')
    return out


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description='GPU utilization analysis (see docs/methodology_measurement.md, layers.py)')
    ap.add_argument('--manifest', help='sweep manifest JSON/YAML; runs the analysis')
    if _ext:
        _ext.add_arguments(ap)
    ap.add_argument('--nsys', help='single nsys .sqlite/.nsys-rep (= pass 1)')
    ap.add_argument('--nsys-passes', nargs='+', default=None,
                    help='ordered nsys captures of the 4-pass set (pass1 first); '
                         'merged into one load point')
    ap.add_argument('--ncu', nargs='*', default=[], help='ncu reports')
    ap.add_argument('--cells', type=int, default=1)
    ap.add_argument('--pattern', default=None,
                    help='which pattern this capture ran; the other half of a '
                         'load point identity on a run covering more than one '
                         '(omit for a single-pattern run)')
    ap.add_argument('--channel', default=None)
    ap.add_argument('--peak-dram-bw', type=float, default=None)
    ap.add_argument('--deadline-percentile', default=None)
    ap.add_argument('--slot-budget-us', type=float, default=None)
    ap.add_argument('--nvtx-range', default=None)
    ap.add_argument('--sweep-json', default=None)
    ap.add_argument('--label', default=None)
    ap.add_argument('--power-budget-w', type=float, default=None,
                    help='board power budget (W) for power-budget headroom')
    ap.add_argument('--power-freq-exponent', type=float, default=None,
                    help='frequency-scaling exponent for the power-frequency curves '
                         'when the sweep is single-clock (1=linear, ~3=DVFS '
                         'envelope; default 1)')
    ap.add_argument('--power-csv', default=None,
                    help='power_sampler CSV for the single-capture mode')
    ap.add_argument('--reference-line', action='append', default=[],
                    metavar='KEY=VALUE',
                    help='annotation value for the measurement dashboard, e.g. '
                         '--reference-line resource_knee=0.7. Repeatable. These '
                         'are your budgets, not our tuned thresholds, which is '
                         'why they are measurement and ship with it; see '
                         f'layers.REFERENCE_LINE_KEYS for the accepted keys '
                         f'({", ".join(sorted(L.REFERENCE_LINE_KEYS))})')
    ap.add_argument('--no-trim-to-work-window', '--no-trim-to-cuphy',
                    dest='no_trim_to_work_window', action='store_true',
                    help='analyze the full capture span instead of narrowing to the '
                         'first..last workload kernel (keeps leading/trailing '
                         'delay-kernel padding in metrics + duty)')
    ap.add_argument('--out-dir', help='directory for the two documents '
                                      '(default: alongside the input)')
    ap.add_argument('--out-csv', default=None)
    ap.add_argument('--per-cell', action='store_true',
                    help='also write measurement_<label>_<tag>.json for each '
                         'load point (tag as in the dashboard, e.g. 8C; a '
                         '/ becomes _), each analyzed on its own. A cell is the '
                         'unit of work; this puts that on disk so one can be '
                         're-analyzed or shipped without the rest of the sweep')
    ap.add_argument('--print', action='store_true', dest='do_print',
                    help='summarise to stdout')
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    from . import utilization_analyzer as ha
    ap = _build_parser()
    args = ap.parse_args(argv)

    from_report = _ext and getattr(args, 'report', None)
    if from_report:
        measurement, thresholds, default_dir = _ext.load_report(args.report)
    else:
        if args.manifest:
            cfg, lps = ha.load_manifest(args.manifest)
            default_dir = os.path.dirname(os.path.abspath(args.manifest))
        else:
            if not args.nsys and not args.nsys_passes:
                ap.error('either --manifest, --report, --nsys, or --nsys-passes '
                         'is required')
            cfg = ha.Config()
            passes = args.nsys_passes or ([args.nsys] if args.nsys else [])
            lps = [ha.LoadPoint(cells=args.cells, pattern=args.pattern,
                                nsys=passes[0] if passes else None,
                                nsys_passes=passes, ncu=args.ncu,
                                channel=args.channel, power_csv=args.power_csv)]
            default_dir = os.getcwd()
        for attr, val in (('peak_dram_bw_gbps', args.peak_dram_bw),
                          ('power_budget_w', args.power_budget_w),
                          ('power_freq_exponent', args.power_freq_exponent),
                          ('deadline_percentile', args.deadline_percentile),
                          ('slot_budget_us', args.slot_budget_us),
                          ('nvtx_range', args.nvtx_range),
                          ('sweep_json', args.sweep_json),
                          ('label', args.label)):
            if val is not None:
                setattr(cfg, attr, val)
        if args.no_trim_to_work_window:
            cfg.trim_to_work_window = False
        try:
            explicit = parse_reference_lines(args.reference_line)
        except ValueError as exc:
            ap.error(str(exc))
        if explicit:
            cfg.reference_lines = {**(cfg.reference_lines or {}), **explicit}
        thresholds = cfg.thresholds
        try:
            measurement = measure(cfg, lps)
        except ha.NcuUnavailable as exc:
            print(f'[error] {exc}', file=sys.stderr)
            return 2

    extra = _ext.derive(measurement, thresholds) if _ext else None

    out_dir = args.out_dir or default_dir
    os.makedirs(out_dir, exist_ok=True)
    label = file_token(_label(measurement))

    path = os.path.join(out_dir, f'measurement_{label}.json')
    with open(path, 'w') as fh:
        json.dump(measurement, fh, indent=1, default=ha._json_default)
    print(f'[ok] wrote {path}')
    second = write_extra(out_dir, label, extra, default=ha._json_default)
    if second:
        print(f'[ok] wrote {second}')

    if args.per_cell:
        if from_report:
            # Splitting an existing document cannot produce these: a per-cell
            # document is the output of analyzing that cell, and the captures
            # it came from are not here. Say so rather than writing a slice of
            # the sweep and calling it a single-cell analysis.
            print('[warn] --per-cell needs captures; ignored with --report',
                  file=sys.stderr)
        else:
            for lp in lps:
                doc = measure_cell(cfg, lp)
                # The tag, not the cell count: two patterns can share a count.
                name = file_token(L.load_point_tag(
                    measurement, {'cells': lp.cells, 'pattern': lp.pattern}))
                path = os.path.join(out_dir, f'measurement_{label}_{name}.json')
                with open(path, 'w') as fh:
                    json.dump(doc, fh, indent=1, default=ha._json_default)
                print(f'[ok] wrote {path}')

    if args.out_csv or args.do_print:
        view = joined(measurement, extra)
        if args.out_csv:
            ha.write_csv(view, args.out_csv)
            print(f'[ok] wrote {args.out_csv}')
        if args.do_print:
            ha.print_summary(view)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
