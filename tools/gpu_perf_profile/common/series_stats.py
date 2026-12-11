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

"""Peak / P99 / average of a plotted series, and how the panels label them.

Four renderers draw time series -- the measurement dashboard, the combined
dashboard, the matplotlib attribution figure and the deck -- and each marks
the same three statistics on each series. The numbers come from the shared
ladder (``stats_ladder``), so a P99 drawn on a plot is the P99 the report
quotes rather than a second opinion computed in a renderer. The labels,
colours and dash patterns are fixed here so the reader learns the three marks
once.

This module draws nothing. It holds the vocabulary and the arithmetic; each
renderer adapts it to its own backend, which is why it carries no plotting
dependency and can sit in the shared layer.
"""
from __future__ import annotations

import os
import sys
from typing import Any, Dict, List, Optional


from .stats_ladder import stats as _stats

__all__ = ['STAT_MARKS', 'series_stats', 'stat_fmt', 'stats_tag',
           'STAT_LEGEND_HTML', 'STAT_LEGEND_TEXT']

#: ``(label, ladder key, colour, dash)`` in the order the marks are drawn and
#: named.
#:
#: The labels are the ladder's own words. They used to read "peak" and "avg",
#: which collided with two other things: "peak" is the hardware ceiling in the
#: axis label of nearly every panel these rules are drawn on -- "utilization
#: [% of peak]", 133 occurrences in one dashboard -- so a rule reading
#: "peak 87%" parsed as "peak 87% of peak"; and the average-vs-peak tab uses
#: "peak" for the P99, which is a different reduction from this one and drawn
#: two tabs away. Naming the reduction after itself costs nothing and leaves
#: "peak" meaning only the ceiling.
#:
#: All three rules are dark neutrals, distinguished by dash and by their own
#: label. They were the first three Category10 hues, which are also PDSCH,
#: PDCCH and PRACH in the channel map -- so on the per-channel panels where the
#: rules are actually drawn, each rule was byte-identical to a band underneath
#: it and pointed at the wrong series, since the rules describe the black
#: measured line. Nearest channel colour is now dE 14 away rather than 0.
STAT_MARKS = (
    ('max',  'max',  '#1A1A1A', 'dotted'),
    ('P99',  'p99',  '#3D3D3D', 'dashed'),
    ('mean', 'mean', '#5A5A5A', 'dotdash'),
)

#: Caption sentence for a panel that draws the three marks as rules. Names the
#: dash rather than the colour: the three are deliberately the same hue, and a
#: dash name survives greyscale and colour-vision deficiency.
STAT_LEGEND_HTML = (
    " <b>Marks on the measured series:</b> max (dotted), P99 (dashed) and "
    "mean (dot-dash) over the plotted window, on the shared percentile "
    "ladder. These describe the series they are drawn on, not the stack "
    "beneath it."
)

#: Caption sentence for a panel that reports the three per series in its
#: legend instead of drawing them -- stacked bands, or too many lines for
#: rules to stay readable.
STAT_LEGEND_TEXT = (
    " Each legend entry carries that series' max / P99 / mean over the "
    "plotted window."
)


def series_stats(values: Optional[List[Any]]) -> Optional[Dict[str, float]]:
    """Peak, P99 and mean of one series, keyed by :data:`STAT_MARKS` label.

    None when nothing finite was sampled, which a caller should treat as
    "no marks to draw" rather than as three zeros.
    """
    # Explicit None check, not ``values or []``: callers pass numpy arrays as
    # well as lists, and an array's truth value is ambiguous.
    seq = [] if values is None else list(values)
    st = _stats([v for v in seq if v is not None])
    if not st:
        return None
    return {label: st[key] for label, key, _c, _d in STAT_MARKS}


def stat_fmt(st: Dict[str, float]) -> str:
    """Number format for a stat set: enough decimals to tell the marks apart.

    A whole-number format turns a series peaking at 0.4% into three marks all
    reading 0%, which says the opposite of what the numbers are.
    """
    return '.1f' if st['max'] < 10.0 else '.0f'


def stats_tag(values: Optional[List[Any]], unit: str = '%') -> str:
    """Compact ``[max x · P99 y · mean z]`` suffix for a legend label.

    Empty string when unsampled, so it can be concatenated unconditionally.
    """
    st = series_stats(values)
    if st is None:
        return ''
    f = stat_fmt(st)
    return ('  [max ' + format(st['max'], f) + unit
            + ' · P99 ' + format(st['P99'], f) + unit
            + ' · mean ' + format(st['mean'], f) + unit + ']')
