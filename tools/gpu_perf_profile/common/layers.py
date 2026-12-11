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

"""What the measurement document contains, declared rather than implied.

Every field this tool writes is listed here, with what it is. Nothing in the
document is an opinion: each field is a quantity read off the hardware, or
computed from ones that were, and this file is where that is stated field by
field rather than asserted in a README.

``FIELD_LAYERS`` and its companions are the manifest, and they are enforced:
the test suite fails on any field a document contains that is not listed. A
new field therefore cannot enter the document without someone writing down
what it is -- which is the property that makes "every number in here was
measured" checkable instead of a claim.

A field's meaning is not guessable from its name, which is why the tables
exist at all rather than a naming convention: ``deadline_us`` is a budget the
operator supplied, ``latency_pq_us`` is a percentile that was measured, and
telling them apart matters to anyone building on the document.

The rest of the file is the load-point vocabulary -- how a run's operating
points are identified, named, ordered and labelled. A load point is a cell
count for one workload and a named configuration for another, so every
consumer that draws or tabulates one goes through :func:`load_point_key`,
:func:`load_point_name` and :func:`load_axis` rather than assuming either.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

__all__ = [
    'MEASUREMENT', 'FIELD_LAYERS', 'NCU_FIELD_LAYERS',
    'SCALING_FIELD_LAYERS', 'REFERENCE_LINE_KEYS',
    'SWEEP_ONLY', 'cardinality', 'resolve_field',
    'load_axis', 'is_ordinal_axis', 'is_paced', 'load_point_name',
    'load_point_tag', 'load_point_key', 'load_point_coords', 'load_point_id',
    'load_point_ticklabel', 'pattern_slug',
    'load_axis_patterns', 'is_multi_pattern',
]

#: What every field in this manifest is. One value, because in this document
#: there is only one kind of field.
MEASUREMENT = 'measurement'


# --------------------------------------------------------------------------
# 2. Report field layers
# --------------------------------------------------------------------------

#: Reference lines a measurement consumer may set, with what each annotates.
#: Named so an unknown key is a typo rather than a silently ignored setting.
REFERENCE_LINE_KEYS: Dict[str, str] = {
    'resource_knee':  'engine SOL fraction to mark on the saturation and '
                      'avg-vs-peak curves',
    'deadline_us':    'latency budget to mark on the tail charts',
    'power_budget_w': 'board power envelope to mark on the power charts',
    'duty_target':    'duty-cycle fraction to mark on the decomposition chart',
    'split_share_ok': 'single-channel share of the DRAM split at or above '
                      'which the caption calls it unflagged',
    'split_share_low': 'single-channel share below which the caption calls '
                       'the DRAM split dominated by concurrency',
}

FIELD_LAYERS: Dict[str, str] = {
    # -- identity -----------------------------------------------------------
    'cells':                    MEASUREMENT,
    'label':                    MEASUREMENT,
    'channel':                  MEASUREMENT,

    # -- the three axes and their decomposition -----------------------------
    'D':                        MEASUREMENT,
    'S':                        MEASUREMENT,
    'O':                        MEASUREMENT,
    'U_eff':                    MEASUREMENT,
    'S_compute':                MEASUREMENT,
    'S_memory':                 MEASUREMENT,
    # Which engine attained S is a read-off of the measured maximum, not a
    # choice: it names the argmax rather than electing a winner.
    'S_engine':                 MEASUREMENT,
    'S_compute_engine':         MEASUREMENT,
    'S_memory_engine':          MEASUREMENT,
    'end_slack_fraction':       MEASUREMENT,
    'inter_kernel_fraction':    MEASUREMENT,
    'duty':                     MEASUREMENT,
    'engines':                  MEASUREMENT,
    'pipes':                    MEASUREMENT,
    'load_factors':             MEASUREMENT,

    # -- latency and deadlines ----------------------------------------------
    # The budget is an input and the tail is measured, so the rate of missing it
    # is measured too. What that rate *implies* is not decided here.
    'latency_pq_us':            MEASUREMENT,
    'deadline_us':              MEASUREMENT,
    'deadline_violation_rate':  MEASUREMENT,
    'deadline_detail':          MEASUREMENT,
    # Which channel is "the" binding one ranks the measured tails against the
    # budget -- worst relative slack, then worst absolute. That ranking rule is
    # a declared definition, not a tunable, and it names an argmax the same way
    # S_engine and sm_cap_channel do, so it sits with them on the measured side.
    # The headroom computed from it is what carries the judgement.
    'latency_channel':          MEASUREMENT,

    # -- occupancy and stalls ------------------------------------------------
    'live_occupancy':           MEASUREMENT,
    'live_occupancy_p99':       MEASUREMENT,
    'live_stalls':              MEASUREMENT,
    'concurrent_stalls':        MEASUREMENT,

    # -- clocks, power, memory ----------------------------------------------
    'sm_clock_mhz':             MEASUREMENT,
    'sm_clock_requested_mhz':   MEASUREMENT,
    'clock_verify':             MEASUREMENT,
    'power_mean_w':             MEASUREMENT,
    'power_p99_w':              MEASUREMENT,
    'power_max_w':              MEASUREMENT,
    'power_budget_w':           MEASUREMENT,
    'memory_mb':                MEASUREMENT,
    'memory_fraction':          MEASUREMENT,
    'memory_detail':            MEASUREMENT,

    # -- provenance ----------------------------------------------------------
    'metric_source':            MEASUREMENT,
    'nsys_passes':              MEASUREMENT,
    'nsys_provenance':          MEASUREMENT,
    'work_window_ns':           MEASUREMENT,
    # The same field under the name it carried when the window was named for
    # one workload rather than for the work. Kept so a stored report from
    # before the rename still splits instead of failing as unclassified.
    'cuphy_window_ns':          MEASUREMENT,
    'n_kernels':                MEASUREMENT,
    'n_delay_trimmed':          MEASUREMENT,
    # What the reader had to say about the capture it read -- a missing counter
    # group, a trimmed kernel run. A statement about the evidence, made before
    # any threshold touches it.
    'nsys_warnings':            MEASUREMENT,
    # Whether this platform's "DRAM" counter is really the C2C proxy. A fact
    # about which counter the hardware exposes, so it travels with the number
    # it qualifies rather than with the judgement drawn from it.
    'dram_is_c2c_proxy':        MEASUREMENT,
    # What the workload calls this load point. Its own declared identity, not
    # a conclusion about it -- see WorkloadAdapter.load_axis.
    'name':                     MEASUREMENT,
    # Which pattern this load point ran. Half of the load point's identity
    # (LOAD_POINT_JOIN_FIELDS), and an input the operator chose rather than
    # anything concluded from the capture.
    'pattern':                  MEASUREMENT,

    # Which channel is hardest against its SM cap, like S_engine, names the
    # argmax of a measured quantity rather than electing a winner -- so the name
    # is measurement even though the headroom computed from it is not.
    'sm_cap_channel':           MEASUREMENT,

    # -- nested, split per-field below --------------------------------------
    'ncu':                      MEASUREMENT,
    'sm_allocation':            MEASUREMENT,


    # Split per-field below. The comparison itself -- cosine similarity and L1
    # distance between two measured stall mixes, and whether they agree on the
    # top reason -- is a measurement of how far apart two distributions are.
    # Only calling that agreement good enough is a judgement.
    'stall_parity':             MEASUREMENT,

    # NVIDIA's own sentence for each warp-stall counter, read off the
    # installed Nsight Compute when the analysis ran, with the version it was
    # read from. Measurement in the same sense as the device constants: it
    # describes the toolchain that produced this document, and it is read
    # rather than written -- the mitigation advice in it is the profiler's,
    # not a judgement this tool is entitled to make. Carried in the document
    # so a dashboard quotes the NCU that took the capture instead of whatever
    # NCU happens to be on the machine drawing the chart.
    'stall_reference':          MEASUREMENT,

}

#: load_points[].ncu. The weighted means and the SOL tree are measurements; the
#: regime label and its breakdown are a peak-of-engine threshold applied per
#: kernel, which is a judgement. peak_engine_histogram is the measurement that
#: underlies them -- duration against peak-engine utilization -- from which the
#: a consumer reconstructs the split at whatever threshold it wants.
NCU_FIELD_LAYERS: Dict[str, str] = {
    'available':                MEASUREMENT,
    'n_kernels':                MEASUREMENT,
    'n_delay_skipped':          MEASUREMENT,
    'sm_pct_wmean':             MEASUREMENT,
    'dram_pct_wmean':           MEASUREMENT,
    'l2_pct_wmean':             MEASUREMENT,
    'mem_pct_wmean':            MEASUREMENT,
    'waves_per_sm_wmean':       MEASUREMENT,
    'achieved_occupancy_wmean': MEASUREMENT,
    'occupancy_fraction':       MEASUREMENT,
    'peak_engine_histogram':    MEASUREMENT,
    'stall_breakdown':          MEASUREMENT,
    'stall_memory_pct':         MEASUREMENT,
    'stall_worst_kernels':      MEASUREMENT,
    # Per-channel warp-stall shares from the integrated ncu report. Measurement:
    # NCU attributes per kernel, so this is observation with no threshold in it.
    # Covers every channel present, including the ones the parity check cannot
    # reach because they have no standalone nsys capture.
    'channel_stall_breakdowns': MEASUREMENT,
    'sol_tree':                 MEASUREMENT,
    'flops':                    MEASUREMENT,
    'provenance':               MEASUREMENT,
    'sm_allocation':            MEASUREMENT,
    # What NCU was told to do with the caches between replays. A fact about the
    # capture that qualifies every isolated duration and hit rate beside it.
    'cache_control':            MEASUREMENT,
}

#: scaling. Fitted exponents are measurements; where the cliff is, and why, is
#: this document -- it is decided by the resource_knee threshold.
SCALING_FIELD_LAYERS: Dict[str, str] = {
    'engines':          MEASUREMENT,
    'latency_alpha':    MEASUREMENT,
    'latency_cells':    MEASUREMENT,
    'latency_pq_us':    MEASUREMENT,
    # Why no exponents were fitted. A statement about what the captures can
    # support, decided before any threshold is applied, so measurement.
    'not_applicable':   MEASUREMENT,
}


# --------------------------------------------------------------------------
# 2b. Cardinality: what one cell cannot tell you
# --------------------------------------------------------------------------
#
# Not about what a field is, but about whether it can exist at all, and it
# turns on ``config.cardinality``.
#
# Single-cell is the ordinary case, not a broken sweep. Without this
# manifest, a null alpha reads as a bug; with it, a null alpha at
# cardinality 1 is the defined answer and at cardinality 5 it is a fault.

#: Cannot be derived from one operating point at all, and are null or absent in
#: a single-cell document by definition. Every one of them is a *rate of
#: change*: an exponent needs two points to have a slope, and the power model
#: fits a surface through the operating points it is given.
SWEEP_ONLY: Tuple[str, ...] = (
    'scaling.engines[].alpha',
    'scaling.latency_alpha',
    'power.model',
)

def cardinality(doc: Dict[str, Any]) -> int:
    """How many cells *doc* covers.

    Prefers ``config.cardinality``, which the analyzer records, and falls back
    to counting load points for documents written before it did.
    """
    n = (doc.get('config') or {}).get('cardinality')
    if isinstance(n, int):
        return n
    return len(doc.get('load_points') or [])


#: What a load axis looks like when the document does not say. Every report
#: written before workloads declared an axis is a cell ramp, so that is
#: the only safe default -- and it keeps those documents reading exactly as
#: they did.
#: Separator between a load point's two coordinates in its key. Last-wins on
#: parse (rpartition), so a pattern name containing it still round-trips.
_KEY_SEP = '@'

#: Everything a slug drops: see :func:`pattern_slug`.
_SLUG_RX = re.compile(r'[^A-Za-z0-9]+')

_DEFAULT_LOAD_AXIS: Dict[str, Any] = {
    'kind': 'ordinal', 'unit': 'cells', 'paced': False, 'points': {},
    'tags': {}, 'patterns': [], 'pattern_unit': 'pattern'}


def pattern_slug(name: Any) -> str:
    """A pattern name reduced to something safe in a path or a sweep key.

    Lives here rather than with the adapters because both halves of the
    pipeline need it and neither may import the other: the capture layer names
    directories and sweep keys with it, and the measurement layer has to
    resolve those same keys back when it reads a sweep.

    Lowercased with every run of non-alphanumerics dropped, so the separators
    around it stay distinguishable from the name's own punctuation.
    """
    s = _SLUG_RX.sub('', str(name or '')).lower()
    return s or 'unnamed'


def load_point_key(cells: Any, pattern: Any = None) -> str:
    """The identity of one load point, as a string usable as a dict/JSON key.

    A run is a grid of (pattern, cells): a DU sweep may hold two patterns at
    nineteen cell counts each, and an RU sweep holds one cell at four patterns.
    Neither coordinate identifies a point on its own.

    When no pattern is declared the key is exactly ``str(cells)``, which is
    what it has always been. That is deliberate and load-bearing: every stored
    document, frozen fixture and axis map written before patterns existed keys
    on the bare cell count, and they all keep resolving unchanged rather than
    needing a migration.
    """
    if pattern in (None, ''):
        return str(cells)
    return f'{pattern}{_KEY_SEP}{cells}'


def load_point_coords(lp: Any, cells: Any = None) -> Tuple[Any, Any]:
    """``(cells, pattern)`` from a load-point dict, a key, or a bare cell count.

    Callers hold one of the three depending on how deep in the pipeline they
    are: a renderer has the whole load point, a scaling fit has only the
    coordinate it is iterating, and a consumer that has picked one point out
    of a map holds that map's key. Accepting all three keeps every call site
    able to pass what it actually has, and is what lets a derived identity
    (``scaling.cliff_cells``) stay a plain cell count on a single-pattern run
    while carrying both coordinates on a run that needs them.
    """
    if isinstance(lp, dict):
        return lp.get('cells'), lp.get('pattern')
    if cells is None and isinstance(lp, str) and _KEY_SEP in lp:
        pat, _, c = lp.rpartition(_KEY_SEP)
        try:
            return int(c), pat
        except (TypeError, ValueError):
            return c, pat
    return (lp if cells is None else cells), None


def load_point_id(lp: Any, cells: Any = None) -> Any:
    """The identity to *store* for one load point, in a derived document.

    The bare cell count when that names the point, and the composite key when
    it does not. Distinct from :func:`load_point_key`, which always returns a
    string because it keys a JSON object: a stored *value* like
    ``scaling.cliff_cells`` has been an integer in every document ever written,
    and consumers compare it against cell counts, so it stays one wherever it
    still can.
    """
    c, pat = load_point_coords(lp, cells)
    return c if pat in (None, '') else load_point_key(c, pat)


def load_axis(doc: Dict[str, Any]) -> Dict[str, Any]:
    """The axis descriptor for *doc*, defaulted for documents without one."""
    ax = (doc.get('config') or {}).get('load_axis')
    if not isinstance(ax, dict):
        return dict(_DEFAULT_LOAD_AXIS)
    out = dict(_DEFAULT_LOAD_AXIS)
    out.update({k: v for k, v in ax.items() if v is not None or k == 'unit'})
    return out


def is_ordinal_axis(doc: Dict[str, Any]) -> bool:
    """Whether a larger load-point integer means strictly more load.

    Gate every order-dependent conclusion on this: a cliff ("lowest that
    binds"), a ceiling ("highest that passes"), a lightest-to-heaviest
    transition, and any load-scaling fit all require it. On a categorical axis
    the integers are names, and those conclusions do not exist to be drawn.
    """
    return load_axis(doc).get('kind') != 'categorical'


def is_paced(doc: Dict[str, Any]) -> bool:
    """Whether the workload paces itself to the slot clock.

    A paced workload holds a high duty cycle by construction, so a full slot
    is not evidence that it has run out of room.
    """
    return bool(load_axis(doc).get('paced'))


def _axis_lookup(doc: Dict[str, Any], which: str,
                 cells: Any, pattern: Any) -> Optional[str]:
    """One entry of the axis's ``points``/``tags`` map, by composite key.

    Falls back to the bare cell count so a map written before patterns existed
    still answers.
    """
    m = (load_axis(doc).get(which) or {})
    for k in (load_point_key(cells, pattern), str(cells)):
        if k in m and m[k]:
            return str(m[k])
    return None


def load_point_name(doc: Dict[str, Any], lp: Any, pattern: Any = None) -> str:
    """What to call one load point in prose and on an axis tick.

    Uses the name the workload recorded, then the pattern and cell count
    together, then the axis unit (``'8 cells'``), then the bare integer -- so a
    document from before names or patterns existed still reads the way it did.

    *lp* may be a whole load point or just its cell count; see
    :func:`load_point_coords`.
    """
    cells, pat = load_point_coords(lp, None)
    pat = pattern if pattern is not None else pat
    if cells is None and pat in (None, ''):
        return 'unknown'
    named = _axis_lookup(doc, 'points', cells, pat)
    if named:
        return str(named)
    for other in (doc.get('load_points') or []):
        if (isinstance(other, dict) and other.get('cells') == cells
                and other.get('pattern') == pat and other.get('name')):
            return str(other['name'])
    ax = load_axis(doc)
    unit = ax.get('unit')
    base = f'{cells} {unit}' if unit else str(cells)
    if pat in (None, ''):
        return base
    # Both coordinates, because on a multi-pattern run neither alone says
    # which point this is -- and "8 cells" repeated per pattern is the
    # mislabelling the pattern axis exists to fix.
    return base if cells is None else f'{pat} / {base}'


def load_point_tag(doc: Dict[str, Any], lp: Any, pattern: Any = None) -> str:
    """Compact identifier for one load point: ``'8C'``, ``'cfg02'``, ``'103/8C'``.

    For scope labels and table cells, where the full name is too long. Falls
    back to the historical ``'<N>C'`` so documents written before workloads
    declared an axis render exactly as they always did.
    """
    cells, pat = load_point_coords(lp, None)
    pat = pattern if pattern is not None else pat
    if cells is None and pat in (None, ''):
        return 'unknown'
    tag = _axis_lookup(doc, 'tags', cells, pat)
    if tag:
        return tag
    if pat in (None, ''):
        return f'{cells}C'
    return f'{pat}/{cells}C'


def load_point_ticklabel(doc: Dict[str, Any], lp: Any) -> str:
    """The shortest label that still identifies *lp*, for an axis tick or a
    table cell sitting under a heading that already names the unit.

    On the historical single-pattern cell ramp that is the bare count: the
    heading says "cells", so a unit on every tick is noise. It becomes the full
    tag as soon as the count alone does not identify the point -- an unordered
    set of configurations, or a ramp run at more than one pattern -- because
    there a bare count is not just redundant but wrong.
    """
    cells, _pat = load_point_coords(lp, None)
    if (cells is not None and is_ordinal_axis(doc)
            and not is_multi_pattern(doc)):
        return str(cells)
    return load_point_tag(doc, lp)


def load_axis_patterns(doc: Dict[str, Any]) -> List[str]:
    """Every pattern the run covered, in the order the workload declared them.

    Empty for a run that declares none, which reads as "one unnamed pattern" --
    the shape of every document written before a run could hold more than one.
    """
    ax = load_axis(doc)
    pats = [str(p) for p in (ax.get('patterns') or []) if p not in (None, '')]
    if pats:
        return pats
    seen = []
    for lp in (doc.get('load_points') or []):
        p = lp.get('pattern') if isinstance(lp, dict) else None
        if p not in (None, '') and str(p) not in seen:
            seen.append(str(p))
    return seen


def is_multi_pattern(doc: Dict[str, Any]) -> bool:
    """Whether the run covered more than one pattern.

    The thing that decides whether a cell count identifies a load point, and
    so whether a chart may be drawn against cells alone.
    """
    return len(load_axis_patterns(doc)) > 1


def resolve_field(doc: Dict[str, Any], path: str) -> List[Any]:
    """Every value a SWEEP_ONLY / SWEEP_DEGRADED path names, as a list.

    A list because ``[]`` in a path means "each entry of this mapping" --
    ``scaling.engines[].alpha`` is one value per engine, and they either are
    all fittable or all are not. An absent path yields an empty list, which is
    how absence is distinguished from a present null.
    """
    nodes: List[Any] = [doc]
    for part in path.split('.'):
        expand = part.endswith('[]')
        key = part[:-2] if expand else part
        nxt: List[Any] = []
        for node in nodes:
            if not isinstance(node, dict) or key not in node:
                continue
            val = node[key]
            if not expand:
                nxt.append(val)
            elif isinstance(val, dict):
                nxt.extend(val.values())
            elif isinstance(val, list):
                nxt.extend(val)
        nodes = nxt
    return nodes
