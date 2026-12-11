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

"""The percentile ladder every number in this tool is reduced with.

Every distribution the analyzer reports -- per-slot latency, engine SOL over
the sampled timeline, power -- is summarized through :func:`stats` and only
through it. Having one ladder is what makes "P99.9" mean the same thing in the
report, the dashboard and the deck, and it is why the tool can say a tail
percentile is comparable across engines at all.

Why the code is here and not imported
-------------------------------------
It came from ``tools/viz_common.py``, which the nsys and ncu parsers also use,
and ``utilization_analyzer`` imported it from there. That import was invisible
until the measurement half was copied into a tree on its own, where it failed
at line one: a release cannot reach a sibling tool that is not in it.

Copying a shared function is how two implementations of it start. So the copy
does not stand alone: the test suite compares this ladder against
``viz_common.stats`` value for value on a fixed sample whenever viz_common is
present, which in the development tree is always and in a release is never. A
divergence is a test failure there, not a discrepancy someone eventually
notices between a dashboard and a deck.

The interpolation is deliberate and worth not "fixing": ``_pct`` indexes the
sorted array directly rather than interpolating between neighbours the way
``numpy.percentile`` does. For a P99.9 over a few thousand slots the two
differ, and every frozen number in the corpus was produced by this one.
"""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np

__all__ = ['STAT_KEYS', 'stats']

#: The keys :func:`stats` returns, in report order.
STAT_KEYS = [
    'samples', 'min', 'p25', 'mean', 'median', 'p75', 'iqr',
    'p90', 'p95', 'p99', 'p99.9', 'p99.99', 'p99.999',
    'max', 'std', 'cv', 'skew',
]


def stats(values: Sequence[float]) -> Dict[str, float]:
    """Summary statistics for a sequence of values.

    Returns a dict keyed by :data:`STAT_KEYS`. Empty or all-NaN input returns
    ``{}`` rather than a dict of NaNs, so a caller can tell "nothing was
    sampled" from "the samples were bad" with a truth test.
    """
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n == 0:
        return {}
    s = np.sort(arr)

    def _pct(p: float) -> float:
        return float(s[min(int(p * n), n - 1)])

    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0

    return {
        'samples': n,
        'min': float(s[0]),
        'p25': _pct(0.25),
        'mean': mean,
        'median': _pct(0.5),
        'p75': _pct(0.75),
        'iqr': _pct(0.75) - _pct(0.25),
        'p90': _pct(0.90),
        'p95': _pct(0.95),
        'p99': _pct(0.99),
        'p99.9': _pct(0.999),
        'p99.99': _pct(0.9999),
        'p99.999': _pct(0.99999),
        'max': float(s[-1]),
        'std': std,
        'cv': float(std / mean) if n > 1 and mean != 0 else 0.0,
        'skew': (float(((arr - mean) ** 3).mean() / (np.std(arr) ** 3))
                 if n > 2 and np.std(arr) > 0 else 0.0),
    }
