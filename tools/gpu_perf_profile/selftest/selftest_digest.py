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

"""A compact digest of a measurement document, and a tolerant comparison of two.

A measurement document of the synthetic capture is ~55 000 leaves, almost all
of them time series samples, which is too much to ship as a reference and too
much to read when it moves. The digest keeps every number outside
``timeseries`` as it is, and reduces each time series to its sample count and
its sum and absolute sum. A changed scalar is named by its path; a changed
series by the series.

Standard library only.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, Iterator, List, Tuple

#: Relative tolerance on each number, the same one the full golden check uses.
REL_TOL = 1e-9

#: Subtrees that describe the host rather than the capture.
HOST_DEPENDENT = ('stall_reference',)

SERIES_ROOT = 'timeseries'


def _leaves(obj: Any, prefix: str = '') -> Iterator[Tuple[str, Any]]:
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _leaves(v, f'{prefix}.{k}' if prefix else str(k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _leaves(v, f'{prefix}[{i}]')
    else:
        yield prefix, obj


def _number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _top(path: str) -> str:
    return re.split(r'[.\[]', path, maxsplit=1)[0]


def digest(doc: Dict[str, Any]) -> Dict[str, Any]:
    """``{'scalars': {path: number}, 'series': {pattern: [n, sum, abs_sum]}}``.

    NaN, which the analyzer writes for a ratio with no denominator, is kept as
    the string ``'nan'`` so the digest is plain JSON.
    """
    scalars: Dict[str, Any] = {}
    samples: Dict[str, List[float]] = {}
    for path, v in _leaves(doc):
        if _top(path) in HOST_DEPENDENT or not _number(v):
            continue
        if _top(path) == SERIES_ROOT:
            if not math.isnan(v):
                samples.setdefault(re.sub(r'\[\d+\]', '[*]', path), []).append(float(v))
        else:
            scalars[path] = 'nan' if isinstance(v, float) and math.isnan(v) else v
    series = {k: [len(xs), math.fsum(xs), math.fsum(abs(x) for x in xs)]
              for k, xs in sorted(samples.items())}
    return {'scalars': dict(sorted(scalars.items())), 'series': series}


def _close(a: Any, b: Any) -> bool:
    if a == 'nan' or b == 'nan':
        return a == b
    return abs(a - b) <= REL_TOL * max(1.0, abs(a), abs(b))


def compare(got: Dict[str, Any], want: Dict[str, Any], limit: int = 8) -> List[str]:
    """Where *got* departs from *want*, one line each; empty when they agree."""
    out: List[str] = []
    gs, ws = got['scalars'], want['scalars']
    out += [f'missing {p} (was {ws[p]!r})' for p in sorted(set(ws) - set(gs))]
    out += [f'added   {p} (now {gs[p]!r})' for p in sorted(set(gs) - set(ws))]
    out += [f'changed {p}: {ws[p]!r} -> {gs[p]!r}'
            for p in sorted(set(gs) & set(ws)) if not _close(gs[p], ws[p])]
    gt, wt = got['series'], want['series']
    out += [f'missing series {p}' for p in sorted(set(wt) - set(gt))]
    out += [f'added   series {p}' for p in sorted(set(gt) - set(wt))]
    for p in sorted(set(gt) & set(wt)):
        (gn, gsum, gabs), (wn, wsum, wabs) = gt[p], wt[p]
        # Each sample may move by REL_TOL of itself (or of 1, below 1), so the
        # sum may move by REL_TOL of the absolute sum plus the count. So may
        # the absolute sum, which catches sign flips that leave the sum put.
        if gn != wn:
            out.append(f'changed series {p}: {wn} samples -> {gn}')
        elif abs(gsum - wsum) > REL_TOL * (wabs + wn):
            out.append(f'changed series {p}: sum {wsum!r} -> {gsum!r}')
        elif abs(gabs - wabs) > REL_TOL * (wabs + wn):
            out.append(f'changed series {p}: abs sum {wabs!r} -> {gabs!r}')
    return out[:limit] + ([f'... and {len(out) - limit} more'] if len(out) > limit else [])
