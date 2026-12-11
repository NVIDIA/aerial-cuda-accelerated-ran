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

"""SM speed-of-light hierarchy, absolute FLOP rates, and metric provenance.

Pure measurement layer, and deliberately free of pandas and of the analyzer:
every function here takes a plain ``{metric_name: value}`` mapping that the
caller has already aggregated across kernels, so the arithmetic is unit
testable without a capture.

Three concerns live here.

**The SOL hierarchy** (:data:`SOL_TREE`). ``sm__throughput`` is a composite --
the max over the SM's sub-throughputs -- so on its own a high value cannot say
whether the SM is limited by instruction issue or by its own memory pipes.
Nsight Compute exposes the two intermediate composites,
``sm__instruction_throughput`` and ``sm__memory_throughput``, and each has its
own curated children. Rolling those up lets the reported bottleneck name a
driver instead of just a number.

**Absolute FLOP rates** (:func:`flop_counts`, :func:`flop_rates`). Percent of
peak is unitless and not comparable across SKUs; a roofline built on it cannot
be checked against a spec sheet. The counts come from SASS thread-level
instruction counters, which is what NVIDIA's own roofline sections use.

**Provenance** (:func:`classify`). A metric that never arrived and a metric
that genuinely measured zero are different facts, and the report has to be able
to tell a reader which one it is holding.

FLOP weighting conventions
--------------------------
Two are reported because the two references disagree, and the disagreement is
real rather than a mistake in either.

``fp32`` and ``fp64`` are unambiguous: add and mul are one FLOP per thread
instruction, fma is two. NVIDIA's roofline section files apply the same 1/1/2
weighting to FP16.

But the FP16 SASS instructions are packed two-wide: one ``HADD2`` thread
instruction performs two half-precision additions, and ``HFMA2`` performs four
FLOPs. So the packed-aware count is exactly twice NVIDIA's. The RU PHY
benchmarking activity uses the packed-aware form.

Both are emitted: ``fp16`` follows the NVIDIA roofline convention so numbers
are comparable with ncu's own charts, and ``fp16_packed`` is the packed-aware
figure. Neither is more correct; they answer "what would ncu's roofline show"
and "how many half-precision operations did the hardware actually perform".

Tensor cores are counted separately and are **not** included in any of the
above. The SASS thread-instruction counters do not observe HMMA/IMMA/BMMA at
all, so a kernel doing nothing but tensor work reports near-zero SASS FLOPs.
Tensor throughput comes from the ``sm__ops_path_tensor_*`` op counters instead.
"""
from __future__ import annotations

import re
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple, Union

__all__ = [
    'SOL_TREE', 'SOL_LEAVES', 'SOL_DENOMINATORS', 'FLOP_WEIGHTS',
    'TENSOR_OP_METRICS', 'TENSOR_OP_METRICS_BASELINE',
    'TENSOR_OP_METRICS_OPTIONAL', 'SASS_OP_METRICS', 'REQUIRED_METRICS',
    'COLLECT_METRICS',
    'Status', 'classify', 'provenance',
    'flop_counts', 'flop_rates', 'sol_rollup',
]


# --------------------------------------------------------------------------
# 1. Curated SOL parent/child hierarchy
# --------------------------------------------------------------------------

#: Rollup denominators, in the order they are tried.
#:
#: ``elapsed`` is this tool's convention and the RU activity's, and it is the
#: only spelling the three SM composites are exported in at all. It has to be
#: *preferred* rather than treated as interchangeable with ``active``: a
#: ``--set full`` report carries both spellings for most pipe leaves, and the
#: two are not comparable, because one divides by elapsed cycles and the other
#: by active cycles. On a real 11-cell capture the ``active`` value ran
#: 4.5x-12.5x the ``elapsed`` one, which put the LSU pipe at 25.2 under a
#: measured ``sm__memory_throughput`` of 3.7 -- a 21-point parent-minus-child
#: gap that is an artifact of the denominator, not a property of the workload.
SOL_DENOMINATORS: Tuple[str, ...] = ('elapsed', 'active')


def _sol_one(names: Tuple[str, ...], denom: str) -> str:
    """Regex for a throughput metric under one rollup denominator.

    The trailing group tolerates the ``' [%]'`` unit tail that ncu puts on
    exported column headers, so the same pattern works against a report
    dataframe and against a bare metric mapping.
    """
    alt = '|'.join(re.escape(n) for n in names)
    return (rf'^(?:{alt})\.avg\.pct_of_peak_sustained_{denom}'
            r'(?:\s*\[.*\])?$')


def _sol(*names: str) -> Tuple[str, ...]:
    """Patterns for one throughput counter, in denominator preference order.

    Several *names* are alternative spellings of the same pipe, for chips that
    name it differently -- see the fp16 leaf, a dedicated pipe on some
    architectures and an FMA subtype on others.
    """
    return tuple(_sol_one(names, d) for d in SOL_DENOMINATORS)


# parent -> (label, metric regex, children). Children are keys in this same
# tree or in SOL_LEAVES.
SOL_TREE: Dict[str, Dict[str, Any]] = {
    'sm': {
        'label': 'SM throughput',
        'metric': _sol('sm__throughput'),
        'children': ('sm_instruction', 'sm_memory'),
        'composite': 'max',
    },
    'sm_instruction': {
        'label': 'SM instruction throughput',
        'metric': _sol('sm__instruction_throughput'),
        'children': ('issue', 'tensor', 'fma', 'alu', 'xu', 'fp64', 'fp16',
                     'uniform', 'cbu', 'adu'),
        'composite': 'max',
    },
    'sm_memory': {
        'label': 'SM memory throughput',
        'metric': _sol('sm__memory_throughput'),
        'children': ('lsu', 'tex', 'idc', 'mio'),
        'composite': 'max',
    },
}

# leaf key -> (label, metric regexes in denominator preference order)
SOL_LEAVES: Dict[str, Tuple[str, Tuple[str, ...]]] = {
    'issue':   ('SM issue',        _sol('sm__inst_executed')),
    'tensor':  ('Tensor pipe',     _sol('sm__inst_executed_pipe_tensor')),
    'fma':     ('FMA pipe',        _sol('sm__inst_executed_pipe_fma')),
    'alu':     ('ALU pipe',        _sol('sm__inst_executed_pipe_alu')),
    'xu':      ('XU pipe',         _sol('sm__inst_executed_pipe_xu')),
    'fp64':    ('FP64 pipe',       _sol('sm__inst_executed_pipe_fp64')),
    # GB203 (and consumer Blackwell generally) has no dedicated FP16 pipe:
    # half-precision issues on the FMA pipe and is counted by
    # sm__inst_executed_pipe_fma_type_fp16 instead. Accept either, or the child
    # is permanently absent on those chips and the hierarchy is silently
    # incomplete. Verified against `ncu --query-metrics --chips gb203`, where
    # sm__inst_executed_pipe_fp16 does not appear at all.
    'fp16':    ('FP16 (FMA pipe)', _sol('sm__inst_executed_pipe_fp16',
                                        'sm__inst_executed_pipe_fma_type_fp16')),
    'uniform': ('Uniform pipe',    _sol('sm__inst_executed_pipe_uniform')),
    'cbu':     ('CBU pipe',        _sol('sm__inst_executed_pipe_cbu')),
    'adu':     ('ADU pipe',        _sol('sm__inst_executed_pipe_adu')),
    'lsu':     ('LSU pipe',        _sol('sm__inst_executed_pipe_lsu')),
    'tex':     ('TEX pipe',        _sol('sm__inst_executed_pipe_tex')),
    'idc':     ('IDC',             _sol('idc__request_cycles_active')),
    'mio':     ('MIO throttle',    _sol('sm__mio_inst_issued')),
}


# --------------------------------------------------------------------------
# 2. FLOP counting
# --------------------------------------------------------------------------

def _sass(op: str) -> str:
    """SASS thread-instruction counter for one op, predicated-on only.

    ``_pred_on`` matters: it counts instructions that actually executed rather
    than every issued slot, so a divergent warp is not credited with work it
    predicated off. Accepts the ``sm__`` prefix as well as ``smsp__`` because
    older reports and some documentation use it.
    """
    return (rf'^s(?:m|msp)__sass_thread_inst_executed_op_{re.escape(op)}_pred_on\.sum'
            r'(?:\s*\[.*\])?$')


SASS_OP_METRICS: Tuple[str, ...] = tuple(
    f'smsp__sass_thread_inst_executed_op_{op}_pred_on.sum'
    for op in ('fadd', 'fmul', 'ffma', 'dadd', 'dmul', 'dfma',
               'hadd', 'hmul', 'hfma')
)

# precision -> ((op, flops per thread instruction), ...)
FLOP_WEIGHTS: Dict[str, Tuple[Tuple[str, int], ...]] = {
    'fp32': (('fadd', 1), ('fmul', 1), ('ffma', 2)),
    'fp64': (('dadd', 1), ('dmul', 1), ('dfma', 2)),
    # NVIDIA roofline-section convention.
    'fp16': (('hadd', 1), ('hmul', 1), ('hfma', 2)),
    # Packed-aware: HADD2/HMUL2 do two halves, HFMA2 does four FLOPs.
    'fp16_packed': (('hadd', 2), ('hmul', 2), ('hfma', 4)),
}

# Tensor math ops already counted as ops, not instructions, so no weighting.
# These five exist on every part the tool targets, so they are part of the
# completeness accounting -- an absent one is a real gap worth flagging.
TENSOR_OP_METRICS_BASELINE: Tuple[str, ...] = (
    'sm__ops_path_tensor_src_fp16_dst_fp16.sum',
    'sm__ops_path_tensor_src_fp16_dst_fp32.sum',
    'sm__ops_path_tensor_src_bf16_dst_fp32.sum',
    'sm__ops_path_tensor_src_tf32_dst_fp32.sum',
    'sm__ops_path_tensor_src_int8.sum',
)

#: Narrow-precision tensor paths that only some architectures implement.
#:
#: Collected where the hardware has them, but deliberately kept OUT of
#: :data:`REQUIRED_METRICS`: provenance derives ``n_expected`` from that
#: tuple and marks a report ``degraded`` when an expected counter is missing,
#: so listing an architecture-conditional counter as required would brand
#: every pre-Blackwell run degraded for a counter its silicon never had.
#:
#: Names verified against ``ncu --query-metrics --chip gb20b``, which resolves
#: offline without a device or counter permissions. Note there is no
#: ``fp4_dst_fp16``: the hardware pairs FP4 with FP6 on the dst_fp16 path and
#: exposes a separate ``fp4_dst_fp32``, so the fp8 naming does not generalize.
#:
#: CAUTION: ``fp4_dst_fp32`` and ``fp4_fp6_dst_fp32`` may both count the same
#: FP4 ops. Confirm on a workload that actually issues FP4 before summing.
TENSOR_OP_METRICS_OPTIONAL: Tuple[str, ...] = (
    'sm__ops_path_tensor_src_fp8_dst_fp16.sum',
    'sm__ops_path_tensor_src_fp8_dst_fp32.sum',
    'sm__ops_path_tensor_src_fp4_dst_fp32.sum',
    'sm__ops_path_tensor_src_fp4_fp6_dst_fp16.sum',
    'sm__ops_path_tensor_src_fp4_fp6_dst_fp32.sum',
)

#: Every tensor op path, for summing total tensor work. flop_counts skips the
#: ones a report does not carry, so the optional half costs nothing elsewhere.
TENSOR_OP_METRICS: Tuple[str, ...] = (
    TENSOR_OP_METRICS_BASELINE + TENSOR_OP_METRICS_OPTIONAL
)

DURATION_METRIC = 'gpu__time_duration.sum'

#: Everything this module needs, and expects every target to have. Doubles as
#: the completeness baseline: ``provenance`` counts a report degraded when one
#: of these is missing, so an architecture-conditional counter does not belong
#: here -- put it in :data:`TENSOR_OP_METRICS_OPTIONAL` instead.
REQUIRED_METRICS: Tuple[str, ...] = SASS_OP_METRICS + TENSOR_OP_METRICS_BASELINE + (
    DURATION_METRIC,
    'sm__instruction_throughput.avg.pct_of_peak_sustained_elapsed',
    'sm__memory_throughput.avg.pct_of_peak_sustained_elapsed',
)

#: What to actually ask ncu for, and to read back out of a report: everything
#: required, plus the optional paths on parts that implement them. Absent
#: names are reported as such rather than counted against the run.
COLLECT_METRICS: Tuple[str, ...] = REQUIRED_METRICS + TENSOR_OP_METRICS_OPTIONAL


def _lookup(metrics: Mapping[str, Any],
            patterns: Union[str, Sequence[str]]) -> Tuple[Optional[float], Optional[str]]:
    """First metric matching *patterns*, with the name that matched.

    *patterns* may be a single regex or several tried in order. Trying them in
    order rather than as one alternation is what enforces the denominator
    preference in :data:`SOL_DENOMINATORS`: the whole mapping is searched under
    the first denominator before the second is considered at all, so a report
    carrying both spellings resolves to ``elapsed`` regardless of the order the
    mapping happens to be in.
    """
    if isinstance(patterns, str):
        patterns = (patterns,)
    for pattern in patterns:
        rx = re.compile(pattern)
        for name, val in metrics.items():
            if not rx.match(str(name)):
                continue
            try:
                f = float(val)
            except (TypeError, ValueError):
                continue
            if f != f:  # NaN
                continue
            return (f, str(name))
    return (None, None)


def flop_counts(metrics: Mapping[str, Any]) -> Dict[str, Any]:
    """Floating-point operation counts by precision, from SASS op counters.

    Returns one entry per precision in :data:`FLOP_WEIGHTS` plus ``tensor_ops``.
    A precision whose counters are entirely absent yields ``None`` rather than
    0, so "not collected" stays distinguishable from "no such instructions
    ran". A precision with some counters present treats the missing ones as
    zero and lists them under ``missing``.
    """
    out: Dict[str, Any] = {}
    for prec, terms in FLOP_WEIGHTS.items():
        total = 0.0
        present: Dict[str, float] = {}
        missing = []
        for op, weight in terms:
            val, _name = _lookup(metrics, _sass(op))
            if val is None:
                missing.append(op)
                continue
            present[op] = val
            total += weight * val
        if not present:
            out[prec] = {'flops': None, 'ops': {}, 'missing': list(missing)}
        else:
            out[prec] = {'flops': total, 'ops': present, 'missing': missing}
    tensor = 0.0
    t_present = {}
    for name in TENSOR_OP_METRICS:
        val, matched = _lookup(metrics, f'^{re.escape(name)}' + r'(?:\s*\[.*\])?$')
        if val is None:
            continue
        t_present[name] = val
        tensor += val
    out['tensor'] = {
        'flops': tensor if t_present else None,
        'ops': t_present,
        # Only the baseline paths can be "missing". An optional narrow-precision
        # path the silicon never implemented is not a gap in the capture, and
        # listing it as one would put a permanent complaint in every report
        # from a part that predates FP8/FP4. Optional paths that ARE present
        # still show up in 'ops' and in the summed total above.
        'missing': [n for n in TENSOR_OP_METRICS_BASELINE if n not in t_present],
    }
    return out


def flop_rates(metrics: Mapping[str, Any],
               duration_ns: Optional[float] = None) -> Dict[str, Any]:
    """Absolute TFLOP/s by precision.

    ``duration_ns`` is the summed active GPU time over the kernels the counts
    were aggregated across; when omitted it is read from
    ``gpu__time_duration.sum``. Note this is a *kernel-active* denominator, so
    the result is the rate while the GPU was running those kernels, not a rate
    averaged over the slot -- the same busy-only convention the S axis uses.
    """
    counts = flop_counts(metrics)
    dur = duration_ns
    dur_metric = None
    if dur is None:
        dur, dur_metric = _lookup(metrics, f'^{re.escape(DURATION_METRIC)}' + r'(?:\s*\[.*\])?$')
    out: Dict[str, Any] = {
        'duration_ns': dur,
        'duration_source': dur_metric or ('caller' if duration_ns is not None else None),
        'counts': counts,
        'tflops': {},
    }
    if not dur or dur <= 0:
        out['tflops'] = {k: None for k in counts}
        out['reason'] = 'no positive kernel duration; cannot form a rate'
        return out
    secs = float(dur) / 1e9
    for key, entry in counts.items():
        f = entry.get('flops')
        out['tflops'][key] = (f / secs / 1e12) if f is not None else None
    # fp16 and fp16_packed describe the same instructions, so a combined
    # "all precisions" total picks one convention: the NVIDIA one.
    parts = [counts[k].get('flops') for k in ('fp32', 'fp64', 'fp16')]
    if any(p is not None for p in parts):
        out['tflops']['cuda_core_total'] = sum(p for p in parts if p) / secs / 1e12
    return out


# --------------------------------------------------------------------------
# 3. SOL rollup
# --------------------------------------------------------------------------

def sol_rollup(metrics: Mapping[str, Any]) -> Dict[str, Any]:
    """Resolve :data:`SOL_TREE` against a metric mapping.

    Each node reports its own measured value, the child that drives it, and
    whether the measured parent agrees with the max over its children. The
    agreement check is worth keeping: a parent well above every child means a
    sub-throughput is being missed from the curated child list, which is a
    silent gap in the hierarchy rather than a property of the workload. It only
    means that if parent and children share a denominator, which is why the
    lookup order in :data:`SOL_DENOMINATORS` matters here and not just to the
    absolute numbers. Each node records the metric name it resolved to, so the
    denominator actually used is visible in the report.
    """
    leaves: Dict[str, Any] = {}
    for key, (label, patterns) in SOL_LEAVES.items():
        val, name = _lookup(metrics, patterns)
        leaves[key] = {'label': label, 'value': val, 'metric': name}

    nodes: Dict[str, Any] = {}

    def resolve(key: str) -> Dict[str, Any]:
        """The SOL tree node for *key*, computing and memoising it if needed."""
        if key in nodes:
            return nodes[key]
        if key in SOL_LEAVES:
            nodes[key] = dict(leaves[key], kind='leaf')
            return nodes[key]
        spec = SOL_TREE[key]
        val, name = _lookup(metrics, spec['metric'])
        kids = {k: resolve(k) for k in spec['children']}
        rated = {k: v['value'] for k, v in kids.items() if v.get('value') is not None}
        top = max(rated, key=rated.get) if rated else None
        node = {
            'kind': 'node',
            'label': spec['label'],
            'value': val,
            'metric': name,
            'children': kids,
            'driver': top,
            'driver_label': kids[top]['label'] if top else None,
            'driver_value': rated.get(top) if top else None,
            'children_max': rated.get(top) if top else None,
        }
        if val is not None and top is not None:
            node['parent_minus_children_max'] = val - rated[top]
        nodes[key] = node
        return node

    root = resolve('sm')
    return {
        'root': root,
        'available': root.get('value') is not None or bool(
            [c for c in root.get('children', {}).values() if c.get('value') is not None]),
    }


# --------------------------------------------------------------------------
# 4. Provenance
# --------------------------------------------------------------------------

class Status:
    """Why a metric holds the value it holds."""
    COLLECTED = 'collected'         # present and non-zero
    ZERO = 'measured_zero'          # present, genuinely zero
    ABSENT = 'not_collected'        # metric never appeared in the report
    NON_NUMERIC = 'non_numeric'     # present but unparseable (ncu 'n/a')
    NO_REPORT = 'no_report'         # the whole capture is missing
    REPLAY_FAILED = 'replay_failed' # ncu ran but could not replay the kernel


def classify(value: Any, present: bool = True) -> str:
    """Status for one metric value.

    ``present=False`` means the column was not in the report at all, which is a
    different fact from a column holding ``n/a``: the first says the counter was
    never requested or the chip does not have it, the second says collection
    was attempted and failed.
    """
    if not present:
        return Status.ABSENT
    if value is None:
        return Status.NON_NUMERIC
    try:
        f = float(value)
    except (TypeError, ValueError):
        return Status.NON_NUMERIC
    if f != f:
        return Status.NON_NUMERIC
    return Status.ZERO if f == 0.0 else Status.COLLECTED


_SOL_DENOM_RX = re.compile(r'pct_of_peak_sustained_([a-z]+)')


def _sol_denominator(name: str) -> Optional[str]:
    """``'elapsed'`` / ``'active'`` for a SOL percentage, else None."""
    m = _SOL_DENOM_RX.search(str(name))
    return m.group(1) if m else None


def provenance(metrics: Mapping[str, Any],
               expected: Iterable[str],
               present_names: Optional[Iterable[str]] = None) -> Dict[str, Any]:
    """Per-metric status plus a roll-up, over an expected metric set.

    ``present_names`` is the set of metric names the report actually carried;
    without it, presence is inferred from ``metrics`` alone and nothing can be
    reported as ``non_numeric``.
    """
    have = set(str(n) for n in (present_names if present_names is not None else metrics.keys()))
    per: Dict[str, str] = {}
    for name in expected:
        rx = re.compile(f'^{re.escape(name)}$')
        matched = next((n for n in have if rx.match(n)), None)
        if matched is None:
            # Accept a prefix/rollup variant of the same base counter, but not
            # one over the other SOL denominator: elapsed and active are not
            # comparable (see SOL_DENOMINATORS), so one does not stand in for
            # the other.
            base, denom = name.split('.')[0], _sol_denominator(name)
            matched = next((n for n in have if n.split('.')[0] == base
                            and (denom is None or _sol_denominator(n) == denom)), None)
        per[name] = classify(metrics.get(matched) if matched else None,
                             present=matched is not None)
    counts: Dict[str, int] = {}
    for st in per.values():
        counts[st] = counts.get(st, 0) + 1
    n = len(per)
    ok = counts.get(Status.COLLECTED, 0) + counts.get(Status.ZERO, 0)
    return {
        'per_metric': per,
        'counts': counts,
        'n_expected': n,
        'n_usable': ok,
        'complete': (ok == n) if n else None,
        'degraded': (ok < n) if n else None,
    }
