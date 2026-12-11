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

"""Latency-sweep measurement: percentiles, deadline violations, per-slot split.

Pure measurement layer. Every quantity here is a count, a percentile, or a
ratio of one of those against a budget that the caller supplies. Nothing in
this module compares a result to a policy threshold or draws a conclusion
from one.

The tail percentile alone cannot describe a deadline. A p99.9 that sits 3 us
inside the budget and one that sits 300 us inside it are both "passing", and a
p99.9 just outside it says nothing about whether one iteration in a thousand
missed or one in three. :func:`violation_stats` reports the miss *rate* and the
shape of the misses alongside the tail, which is what a real-time budget is
actually specified against.

Per-slot resolution comes for free from the sweep's own sample layout -- see
:func:`infer_occurrences`.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    'percentile',
    'violation_stats',
    'role_slots',
    'infer_pattern_reps',
    'infer_occurrences',
    'per_slot_stats',
]

# Channels whose processing lands on downlink vs uplink slots. Used only to
# check an inferred occurrence count against the TDD pattern, never to gate a
# computation -- an unrecognised channel simply goes unlabelled.
_DL_CHANNELS = ('PDSCH', 'PDCCH', 'CSI-RS', 'CSIRS', 'SSB')
_UL_CHANNELS = ('PUSCH', 'PUCCH', 'PRACH', 'SRS', 'ULBFW')


def percentile(values: Sequence[float], frac: float) -> Optional[float]:
    """Nearest-rank percentile, matching ``utilization_analyzer.pct_of`` exactly.

    Deliberately duplicated rather than imported: this module must not depend
    on the analyzer. The two are pinned together by ``tests/test_layering.py``,
    which compares them value-for-value over fixed samples -- including the
    short unsorted ones where the rank choice is visible, and the empty one
    where both must decline to answer.
    """
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None
    s = np.sort(arr)
    return float(s[min(int(frac * arr.size), arr.size - 1)])


def violation_stats(values: Sequence[float],
                    deadline_us: Optional[float]) -> Dict[str, Any]:
    """How often, and by how much, a deadline was missed.

    Returns ``rate`` as a fraction of samples strictly exceeding
    ``deadline_us``, plus the shape of the overshoot over the violating samples
    only. ``resolution`` is ``1/n`` -- the smallest non-zero rate the sample
    count can express, which matters because the uplink channels carry only 30
    samples per load point, so their finest resolvable miss rate is 3.3%.

    With no deadline supplied every field except ``n`` is ``None``: a miss rate
    is undefined without a budget to miss.
    """
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    out: Dict[str, Any] = {
        'n': n,
        'n_over': None,
        'rate': None,
        'resolution': (1.0 / n) if n else None,
        'worst_us': float(arr.max()) if n else None,
        'worst_overshoot_us': None,
        'mean_overshoot_us': None,
    }
    if not n or deadline_us is None or not np.isfinite(float(deadline_us)):
        return out
    dl = float(deadline_us)
    over = arr[arr > dl]
    out['n_over'] = int(over.size)
    out['rate'] = float(over.size) / float(n)
    if over.size:
        out['worst_overshoot_us'] = float(over.max() - dl)
        out['mean_overshoot_us'] = float((over - dl).mean())
    else:
        # No miss: report the margin to the budget as a negative overshoot so
        # the field is monotone in load and plottable through the crossing.
        out['worst_overshoot_us'] = float(arr.max() - dl)
        out['mean_overshoot_us'] = float(arr.mean() - dl)
    return out


def role_slots(tdd_pattern: Optional[str], role: str) -> List[int]:
    """Slot ordinals in the pattern carrying the given role ('D', 'S' or 'U')."""
    if not tdd_pattern:
        return []
    head = str(tdd_pattern).split('_')[0].upper()
    if not set(head) <= set('DSU'):
        return []
    return [i for i, c in enumerate(head) if c == role.upper()]


def infer_pattern_reps(payload: Dict[str, Any]) -> Optional[int]:
    """How many pattern repetitions the sweep ran at this load point.

    Every channel's sample array is ``reps x occurrences-per-pattern`` long, and
    at least one channel fires exactly once per pattern, so the smallest array
    in the payload gives the repetition count. Returns ``None`` if no array
    length divides all the others, which would mean the layout is not the
    assumed one.
    """
    lens = sorted({len(v) for v in payload.values()
                   if isinstance(v, list) and v})
    if not lens:
        return None
    reps = lens[0]
    if any(n % reps for n in lens):
        return None
    return reps


def infer_occurrences(payload: Dict[str, Any], channel: str,
                      tdd_pattern: Optional[str] = None
                      ) -> Tuple[Optional[int], Optional[List[int]], Optional[str]]:
    """Split a channel's flat sample array into per-slot groups.

    The sweep concatenates samples slot-major within each pattern repetition,
    so element ``i`` of the array belongs to occurrence ``i % occ``. Verified
    empirically on the ULPIA capture set: grouping PDSCH's 210 samples by
    ``v[i::7]`` yields per-group means spanning 13 us with slot 1 consistently
    heaviest, while grouping the same array pattern-major collapses every group
    to within 0.7 us of the mean -- the signature of an axis carrying no signal.

    Returns ``(occurrences, slot_ordinals, reason)``. ``slot_ordinals`` maps
    occurrence index to slot ordinal in the pattern, and is ``None`` when the
    occurrence count does not match the count of D or U slots -- in which case
    the groups are still recoverable but cannot be named, and ``reason`` says
    why.
    """
    vals = payload.get(channel)
    if not isinstance(vals, list) or not vals:
        return (None, None, f'{channel}: no samples')
    reps = infer_pattern_reps(payload)
    if not reps:
        return (None, None, 'sample array lengths do not share a common repetition count')
    if len(vals) % reps:
        return (None, None, f'{channel}: {len(vals)} samples is not a multiple of {reps} repetitions')
    occ = len(vals) // reps
    if occ <= 1:
        return (1, None, None)
    up = channel.upper()
    role = 'D' if any(up.startswith(c) for c in _DL_CHANNELS) else (
        'U' if any(up.startswith(c) for c in _UL_CHANNELS) else None)
    if role is None:
        return (occ, None, f'{channel}: direction unknown, cannot map {occ} occurrences to slots')
    slots = role_slots(tdd_pattern, role)
    if not slots:
        return (occ, None, 'no tdd_pattern available to map occurrences to slot ordinals')
    if len(slots) != occ:
        return (occ, None,
                f'{channel}: {occ} occurrences per pattern but the pattern has '
                f'{len(slots)} {role} slot(s); cannot map occurrences to ordinals')
    return (occ, slots, None)


def per_slot_stats(payload: Dict[str, Any], channel: str, frac: float,
                   deadline_us: Optional[float] = None,
                   tdd_pattern: Optional[str] = None) -> Dict[str, Any]:
    """Per-slot latency tail and deadline-miss rate for one channel.

    A channel that runs on several slots of the pattern is not one population:
    the ULPIA run at 12 cells puts slot 1 at a 158.5 us mean against slot 9's
    145.2 us, so a single pattern-wide percentile averages over slots that are
    not alike. Returns one entry per occurrence, tagged with its slot ordinal
    when that can be established.
    """
    occ, slots, reason = infer_occurrences(payload, channel, tdd_pattern)
    out: Dict[str, Any] = {
        'channel': channel,
        'occurrences': occ,
        'slots_labelled': bool(slots),
        'reason': reason,
        'per_slot': [],
    }
    vals = payload.get(channel)
    if not occ or not isinstance(vals, list) or not vals:
        return out
    for i in range(occ):
        group = vals[i::occ]
        entry: Dict[str, Any] = {
            'occurrence': i,
            'slot': slots[i] if slots else None,
            'pq_us': percentile(group, frac),
            'median_us': percentile(group, 0.5),
            'deadline_us': float(deadline_us) if deadline_us is not None else None,
        }
        entry.update({f'viol_{k}': v for k, v in
                      violation_stats(group, deadline_us).items()})
        out['per_slot'].append(entry)
    return out
