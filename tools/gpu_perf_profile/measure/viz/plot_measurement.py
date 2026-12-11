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

"""Bokeh dashboard for the measurement document. Ships with the measurement half.

This is the renderer a customer gets. It consumes ``measurement_<label>.json``
and draws what was measured: the utilization decomposition, where the idle time
goes, the stall and throughput evidence, the load-sweep curves, the average-
versus-tail gap, the fitted scaling exponents, and the timeline.

Every chart is drawn from the document and nothing else. It carries no
tuned threshold of this project's: such constants are policy rather than
measurement, and drawing one would put an opinion on a chart of data. What it
*will* draw is ``config.reference_lines`` -- the operator's own deadline,
power envelope or saturation point, supplied via ``run_measure.py
--reference-line``. Their budget is an input, exactly as ``deadline_us`` and
``power_budget_w`` already are.

A richer document can put more on these charts than the document alone
supports -- a label above each cell in the decomposition tab, a "why" hover,
a note under the saturation curves. Those arrive through the ``Annotations``
hook below rather than being read out of the document here. The default draws
nothing, so a plain measurement renders a clean chart, and a caller with more
to say passes a subclass that fills the hooks in.

Usage:
    python3 -m gpu_perf_profile.measure.viz.plot_measurement measurement_LABEL.json -o dashboard.html
"""
from __future__ import annotations
if not __package__:
    raise SystemExit('run this as a module, from the tool directory: '
                     'PYTHONPATH=.. python3 -m gpu_perf_profile.measure.viz.plot_measurement')
import argparse
import json
import math
import re
import sys
import zlib
# Aliased: the reference-table builder binds a local named `html` for the
# markup it is assembling, and an `import html` here would be the module a
# reader expects that name to mean.
from html import escape as _esc
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
_HERE = Path(__file__).resolve().parent
import os
from ...common import layers as L
from ...common import infra_kernels as ik
from ...common import slot_grid as SG
from ...common.series_stats import (STAT_MARKS as _STAT_MARKS, series_stats as _series_stats,
                          stat_fmt as _stat_fmt, stats_tag as _stats_tag,
                          STAT_LEGEND_HTML as _STAT_LEGEND)
from ...common.viz_palette import (CHANNEL_COLORS as _CHANNEL_COLORS,
                         CURSOR as _CURSOR,
                         ENGINE_COLORS as _ENGINE_COLORS,
                         NEUTRAL_SERIES as _NEUTRAL,
                         REGIME_COLORS as _REGIME, REGIME_ORDER as _REGIME_ORDER,
                         SHADE_STEPS as _SHADE_STEPS,
                         engine_color as _engine_color, shade as _shade)
try:
    from bokeh.plotting import figure
    from bokeh.models import ColumnDataSource, Div, HoverTool, Span, Label, LabelSet, FactorRange, TabPanel, Tabs, Legend, LegendItem, BoxAnnotation, RadioButtonGroup, CustomJS, Select, InlineStyleSheet, CrosshairTool
    from bokeh.layouts import column, row
    from bokeh.io import output_file, save
    from bokeh.resources import INLINE
    from bokeh.palettes import Category10
    _HAVE_BOKEH = True
except ImportError:
    _HAVE_BOKEH = False
try:
    from viz_common import TABLE_STYLE, TH_STYLE, TD_STYLE, TD_LABEL
except ImportError:
    TABLE_STYLE = 'style=\'border-collapse:collapse;font-family:monospace;font-size:12px;\''
    TH_STYLE = 'style=\'border:1px solid #999;padding:4px 8px;background:#e8e8e8;\''
    TD_STYLE = 'style=\'border:1px solid #ccc;padding:4px 8px;text-align:right;\''
    TD_LABEL = 'style=\'border:1px solid #ccc;padding:4px 8px;font-weight:bold;\''


class Annotations:
    """What a caller can add to these charts beyond the document itself.

    The default returns nothing from every hook, so the charts render on the
    document alone. A caller holding more than this module is given passes a
    subclass, and the charts pick the additions up without this module naming
    any field it does not draw.
    """

    #: Whether to emit the overlay columns at all. Bokeh hover tooltips are
    #: declared alongside the data, so an empty column still renders as a
    #: blank labelled row -- a column head with no value under it, which
    #: reads as a missing measurement rather than an absent annotation.
    enabled = False

    def label(self, lp: Dict[str, Any]) -> str:
        """Short text to place above one load point, or '' to draw none.

        Args:
            lp: one entry of the report's ``load_points``.

        Returns:
            The label text; the default is ''.
        """
        return ''

    def label_color(self, lp: Dict[str, Any]) -> str:
        """Bar colour for *lp*. The default grey encodes nothing.

        Args:
            lp: one entry of the report's ``load_points``.

        Returns:
            A CSS colour string; the default is ``'#777'``.
        """
        return '#777'

    def why_s_busy(self, lp: Dict[str, Any]) -> str:
        """Hover text explaining *lp*'s speed-of-light figure.

        Args:
            lp: one entry of the report's ``load_points``.

        Returns:
            Plain text; the default is ``'-'``.
        """
        return '-'

    def why_deadline(self, lp: Dict[str, Any]) -> str:
        """Hover text explaining *lp*'s latency against the deadline.

        Args:
            lp: one entry of the report's ``load_points``.

        Returns:
            Plain text; the default is ``'-'``.
        """
        return '-'

    def why_resource(self, lp: Dict[str, Any]) -> str:
        """Hover text explaining which resource bounds *lp*.

        Args:
            lp: one entry of the report's ``load_points``.

        Returns:
            Plain text; the default is ``'-'``.
        """
        return '-'

    def deadline_note(self, report: Dict[str, Any]) -> Optional[str]:
        """A caption for the deadline chart, or None for no caption.

        Args:
            report: the measurement document being drawn.

        Returns:
            HTML text, or None; the default is None.
        """
        return None

    def banner(self, report: Dict[str, Any]) -> Optional[str]:
        """HTML to place above the tabs, or None for none.

        Deliberately outside :attr:`enabled`, which the panels use and which
        means "the caller holds more than this module". A banner needs no
        such claim: it is text the caller already has, and gating it on
        ``enabled`` would also switch on the per-kernel panels, so a caller
        with one sentence to add would have to assert it could fill two
        charts it knows nothing about.

        The reason it exists is that this dashboard is the one people open.
        A second HTML file beside it, however well drawn, is a file nobody
        has a habit of looking at -- so a comparison that wants to be read
        says the short version here and keeps the detail in its own document.

        Args:
            report: the measurement document being drawn.

        Returns:
            HTML text, or None; the default is None.
        """
        return None

    def dram_timeseries_panels(self, report: Dict[str, Any], frame_width: int,
                               x_range: Any) -> List[Any]:
        """Extra bokeh panels for the DRAM sub-tab, or [] for none.

        Outside :attr:`enabled` for the same reason ``banner`` is: a caller
        with a DRAM figure to contribute should not have to claim it can
        also fill the per-kernel panels.

        Charts rather than text, which makes this the one hook that hands
        this module a rendered object instead of a string, and the contract
        is correspondingly narrow: whatever comes back is appended to the
        DRAM sub-tab in order, and nothing here inspects it. That is what
        keeps the dependency pointing the right way. The DRAM time series
        is drawn from one measurement document and has no second arm in it;
        rather than teach this module to read a comparison document, the
        comparison builds its own figures and passes them in, so the
        dashboard still does not know what an A/B is.

        A panel from here is showing numbers that are *not* in the document
        this dashboard was built from, which every other panel in the tab
        is. The implementor owns saying so on the panel -- see
        ``compare_annotations.ComparisonAnnotations``.

        *frame_width* and *x_range* are this tab's geometry, handed over so
        a contributed figure can adopt it. Every panel in this tab is drawn
        on one frame width and one time axis, which is what lets a reader
        drop a vertical line through the kernel timeline, the utilization
        lines and the DRAM traces and have it mean the same microsecond in
        all of them. A figure that arrives at its own width and its own
        range breaks that for the whole tab, not just for itself. Adopting
        them is the implementor's choice -- a categorical chart has no time
        axis to share -- but they should not have to guess the numbers.

        Args:
            report: the measurement document being drawn.
            frame_width: the tab's figure frame width, in pixels.
            x_range: the tab's shared time axis (a bokeh range).

        Returns:
            Bokeh layout objects to append in order; the default is [].
        """
        return []


#: The shipping default.
NO_ANNOTATIONS = Annotations()


def reference_line(report: Dict[str, Any], key: str) -> Optional[float]:
    """One operator-supplied annotation value, or None to draw no line.

    Deliberately reads only ``config.reference_lines``. It does *not* fall back
    to ``config.thresholds``: a fallback would mean this module renders our
    tuned policy whenever a document happens to carry it, which is the exact
    coupling the split exists to remove. The internal dashboard instead
    populates reference_lines from thresholds before it calls these builders.
    """
    lines = (report.get('config') or {}).get('reference_lines') or {}
    v = lines.get(key)
    try:
        return float(v) if v is not None else None
    except (TypeError, ValueError):
        return None


_PLOT_W = 980
_PLOT_H = 380

#: Sticky header, banded rows and a row-hover highlight, for an HTML table
#: rendered inside a Div. Prepend it to the Div's own text.
#:
#: Scoped by construction: Bokeh renders each Div into its own shadow root, so
#: these bare element selectors cannot reach a table in any other panel and do
#: not need a class to hang off. Cell styling stays inline (``TH_STYLE`` and
#: friends) because an inline style beats a stylesheet -- these rules only add
#: properties those do not set, so the two do not fight.
TABLE_CSS = (
    "<style>"
    "table{border-collapse:collapse}"
    # The summary table runs one row per load point, nineteen on a cell sweep.
    # Past about a dozen the header has scrolled off and the reader is looking
    # at unlabelled numbers.
    "th{position:sticky;top:0;z-index:2;background:#e8e8e8}"
    "tr:nth-child(even) td{background:#fafafa}"
    # Fifteen columns is more than the eye tracks across unaided.
    "tr:hover td{background:#eef5ff}"
    "abbr[title]{text-decoration:none;border-bottom:1px dotted #666;"
    "cursor:help}"
    "</style>")


#: Marker class on every collapsible description, so the show-all control can
#: find them by rewriting the model's text. Bokeh renders a Div into a shadow
#: root, so a document-wide ``querySelectorAll`` does not reach these -- going
#: through the model is what makes one control able to open all of them.
_DESC_CLASS = 'gh-desc'

_DESC_SUMMARY_STYLE = (
    "cursor:pointer;color:#0969da;font-size:12px;padding:2px 0;"
    "list-style:revert")
_DESC_BODY_STYLE = "margin:4px 0 0;color:#444;font-size:12px"


def describe(summary: str, body: str, width: Optional[int] = None) -> 'Div':
    """A panel description, collapsed until the reader asks for it.

    The dashboard carried about 4,800 words of caption, 73% of it on the
    time-series tab, all of it open -- so every panel arrived behind a
    paragraph and the charts were pushed off the first screen. Collapsing is
    not a judgement that the prose is unimportant: the derivations are how
    anyone checks a number, and they are one click away rather than gone.

    *summary* is the clickable line and should be a short claim, not the word
    "description" -- a collapsed caption still has to say what the panel is.
    """
    return Div(text=(f"<details class='{_DESC_CLASS}' style='margin:4px 0'>"
                     f"<summary style='{_DESC_SUMMARY_STYLE}'>{summary}</summary>"
                     f"<div style='{_DESC_BODY_STYLE}'>{body}</div></details>"),
               width=width or _PLOT_W)


def describe_toggle(divs: List[Any], width: int = 200):
    """One control that opens or closes every description in *divs*.

    Twenty-eight captions is too many to open one at a time when what you
    actually want is to read the tab end to end, so the per-caption click has
    to have a bulk counterpart. It rewrites the model text rather than touching
    the DOM, because each Div is inside its own shadow root.
    """
    from bokeh.models import Toggle
    btn = Toggle(label='Show all descriptions', active=False, width=width)
    btn.js_on_change('active', CustomJS(args=dict(divs=divs), code=f"""
        const open = cb_obj.active;
        cb_obj.label = open ? 'Hide all descriptions' : 'Show all descriptions';
        const tag = "<details class='{_DESC_CLASS}'";
        for (const d of divs) {{
            d.text = open ? d.text.split(tag).join(tag + " open")
                          : d.text.split(tag + " open").join(tag);
        }}
    """))
    return btn


def caption(lead: str, detail: str = '', *, summary: str = 'How this is measured',
            width: Optional[int] = None) -> 'Div':
    """A panel caption: the claim always visible, the derivation on request.

    *lead* is what the reader has to see to read the chart. *detail* is how the
    numbers were obtained -- necessary for anyone checking the work, and noise
    for everyone else, so it is collapsed once the two together run long.
    """
    body = lead
    if detail:
        # Collapsed regardless of length. The old threshold left short
        # derivations inline, which meant the reader could not predict whether
        # a given panel would arrive with a paragraph attached.
        body = (lead
                + f"<details class='{_DESC_CLASS}' style='margin:4px 0 0'>"
                + f"<summary style='{_DESC_SUMMARY_STYLE}'>" + summary
                + f"</summary><div style='{_DESC_BODY_STYLE}'>" + detail
                + '</div></details>')
    return Div(text="<p style='margin:6px 0;color:#444'>" + body + '</p>',
               width=width or _PLOT_W)
# Legend-length glosses. These stay ours: a legend entry has room for about
# forty characters and NVIDIA's shortest form for a reason runs past a
# hundred, so the choice is between writing a short one and not labelling
# the series at all. What they are not free to do is disagree with the text
# the reference table quotes, and four of them did: lg_throttle
# was called a TEX-pipe stall when LG is the local/global queue and TEX is
# the separate one below it, mio_throttle blamed the L1<->L2 pipe when MIO
# also carries special-math and dynamic-branch traffic, short_scoreboard
# named immediate constants that NVIDIA does not mention, and tex_throttle
# carried a claim about this workload inside what is meant to be a metric
# label. The trailing parentheticals -- memory-bound signature, bandwidth
# contention, compute-bound -- are still this tool's reading, and match the
# category column of the reference table rather than anything NVIDIA says.
_STALL_INFO: Dict[str, tuple] = {'long_scoreboard': ('wait on L1TEX local/global/surface/texture access (memory-bound signature)', '#cf222e'), 'mio_throttle': ('MIO instruction queue full — shared-memory / special-math / dynamic-branch pipe (bandwidth contention)', '#fb6c1d'), 'lg_throttle': ('LG queue full — local/global memory instructions issued too frequently', '#e8a13c'), 'tex_throttle': ('TEX queue full — L1TEX pipe over-utilized', '#d4a017'), 'short_scoreboard': ('wait on an MIO op other than L1TEX (usually shared memory)', '#f5cb47'), 'math_pipe_throttle': ('FP/INT math pipe throttled (compute-bound)', '#7d4f86'), 'barrier': ('wait at __syncthreads', '#9067a8'), 'membar': ('wait at memory fence', '#a86fb0'), 'drain': ('kernel-exit drain (warps quiescing on stores)', '#bbb9b9'), 'no_instruction': ('instruction-cache miss / fetch (launch/i-cache)', '#8a8a8a'), 'dispatch_stall': ('dispatcher stall', '#6e6e6e'), 'branch_resolving': ('wait for branch-target resolution', '#5e90c0'), 'sleeping': ('all threads blocked, yielded or sleeping', '#9aa0a6'), 'misc': ('miscellaneous hardware reason', '#b0b0b0'), 'wait': ('fixed-latency dependency (execution-pipe wait)', '#c0c0c0'), 'not_selected': ('eligible but not picked by scheduler (queued = useful)', '#74c476'), 'selected': ('issued — useful work', '#2da44e')}
_STALL_ORDER = ('long_scoreboard', 'mio_throttle', 'lg_throttle', 'tex_throttle', 'short_scoreboard', 'math_pipe_throttle', 'barrier', 'membar', 'branch_resolving', 'wait', 'no_instruction', 'dispatch_stall', 'drain', 'sleeping', 'misc', 'not_selected', 'selected')
_C10 = Category10[10] if _HAVE_BOKEH else '#1f77b4 #ff7f0e #2ca02c #d62728 #9467bd #8c564b #e377c2 #7f7f7f #bcbd22 #17becf'.split()
_INFRA_KERNEL_ALPHA = 0.18
_FUNC_KERNEL_ALPHA = 0.85
_DEFAULT_INFRA_RX = ik.compile_infra_rx(None)
def _infra_rx(report: Dict[str, Any]) -> 're.Pattern[str]':
    """The scaffolding matcher for the workload *report* was captured from."""
    pats = (report.get('config') or {}).get('infra_kernel_patterns')
    return _DEFAULT_INFRA_RX if pats is None else ik.compile_infra_rx(pats)
def _is_infra_kernel(name: Any, rx: Optional['re.Pattern[str]'] = None) -> bool:
    """True for timing/delay/setup scaffolding kernels (see above)."""
    return ik.is_infra_kernel(name, rx or _DEFAULT_INFRA_RX)
def _num(x: Any) -> Optional[float]:
    if x is None:
        return None
    try:
        f = float(x)
        return None if math.isnan(f) else f
    except (TypeError, ValueError):
        return None
def _pct(x: Any, dec: int = 1) -> str:
    f = _num(x)
    if f is not None:
        return f'{f * 100:.{dec}f}%'
    return '-'
def _cell_labels(lps: List[Dict[str, Any]],
                 doc: Optional[Dict[str, Any]] = None) -> List[str]:
    """One tick label per load point, unique within the run.

    These are categorical axis factors, so two load points sharing a label do
    not merely read badly -- bokeh rejects the range. A cell count alone is not
    unique once a run varies the pattern (the RU benchmark runs one cell at
    every point), so the label comes from the axis, which falls back to exactly
    the historical ``<N>C`` when no pattern is declared.
    """
    return [L.load_point_tag(doc or {}, lp) for lp in lps]
def _load_axis_label(doc: Optional[Dict[str, Any]]) -> str:
    """What to call the sweep axis in an axis title.

    ``cells`` for the historical cell ramp, and the pattern unit when the
    points are configurations rather than a count of anything, so a run whose
    load points are patterns does not get an axis labelled "cells" under ticks
    that are pattern names.
    """
    ax = L.load_axis(doc or {})
    return ax.get('unit') or ax.get('pattern_unit') or 'load point'
def _p0(x) -> str:
    """Percent, no decimals (for compact \'why\' strings)."""
    f = _num(x)
    if f is not None:
        return f'{f * 100:.0f}%'
    return '-'
def _mag_order(stable: List[str], vals: Dict[str, List[float]]) -> List[str]:
    """Strict descending order by *this panel's own* aggregate magnitude
    (sum across bars), tie-broken by the stable order for determinism."""
    return sorted(stable, key=lambda r: (-sum(vals[r]), stable.index(r)))
def _reason_stack_panel(title: str, ylabel: str, x_values: List[Any],
                        stable: List[str], vals: Dict[str, List[float]], *,
                        x_field: str = 'cells', x_range: Any = None,
                        x_hover_label: str = 'cells',
                        mem_pct: Optional[List[float]] = None,
                        share_unit: str = '%', bar_width: float = 0.7,
                        height: int = 340,
                        x_label_orientation: Optional[float] = None):
    """A per-reason stacked-bar panel with a client-side toggle between the
    *stable* (fixed semantic) segment order and the *magnitude-sorted* order.
    One vbar per reason (color stays tied to the reason); both stacking
    layouts are precomputed and a RadioButtonGroup swaps which one is live.
    The magnitude order is strict by this panel's own aggregate totals."""
    n = len(x_values)
    srt = _mag_order(stable, vals)
    data: Dict[str, Any] = {x_field: x_values}
    if mem_pct is not None:
        data['mem_pct'] = mem_pct
    for r in stable:
        data['val_' + r] = vals[r]

    def _cumulative(order: List[str], tag: str) -> None:
        bottom = [0.0] * n
        for r in order:
            top = [bottom[i] + vals[r][i] for i in range(n)]
            data['bot%s_%s' % (tag, r)] = bottom[:]
            data['top%s_%s' % (tag, r)] = top[:]
            bottom = top

    _cumulative(stable, 'S')
    _cumulative(srt, 'M')
    for r in stable:
        data['bot_' + r] = data['botS_' + r][:]
        data['top_' + r] = data['topS_' + r][:]
    src = ColumnDataSource(data)
    p = figure(x_range=x_range if x_range is not None else x_values,
               height=height, frame_width=_PLOT_W, title=title,
               toolbar_location='above', tools='save,reset')
    rends = []
    for r in stable:
        color = _STALL_INFO.get(r, ('', '#888'))[1]
        gr = p.vbar(x=x_field, top='top_' + r, bottom='bot_' + r,
                    width=bar_width, source=src, color=color)
        rends.append((r, gr))
        tips = [(x_hover_label, '@' + x_field), ('reason', r),
                ('share', '@{val_' + r + '}{0.0}' + share_unit)]
        if mem_pct is not None:
            tips.append(('memory-side total', '@mem_pct{0.0}%'))
        p.add_tools(HoverTool(renderers=[gr], tooltips=tips))
    p.add_layout(Legend(items=[LegendItem(
        label=f"{r} — {_STALL_INFO.get(r, ('', ''))[0]}", renderers=[gr])
        for r, gr in rends], label_text_font_size='8pt'), 'right')
    p.y_range.start = 0
    p.yaxis.axis_label = ylabel
    p.xgrid.grid_line_color = None
    if x_label_orientation is not None:
        p.xaxis.major_label_orientation = x_label_orientation
    radio = RadioButtonGroup(labels=['stable order', 'magnitude-sorted'],
                             active=0, width=240)
    radio.js_on_change('active', CustomJS(
        args=dict(src=src, reasons=stable), code="""
        const d = src.data;
        const pre = (cb_obj.active === 0) ? 'S' : 'M';
        for (let k = 0; k < reasons.length; k++) {
            const r = reasons[k];
            d['bot_' + r] = d['bot' + pre + '_' + r].slice();
            d['top_' + r] = d['top' + pre + '_' + r].slice();
        }
        src.change.emit();
    """))
    ctl = Div(text="<b style='font-size:12px'>Segment order:</b>",
              styles={'margin': '8px 8px 0 0'})
    return column(row(ctl, radio), p)
#: How this tool groups the reasons -- the one part of the reference table
#: that is ours rather than NVIDIA's, and the grouping the latency-vs-
#: bandwidth split in methodology sec 3 is built on. The prose that used to
#: sit beside it here does not any more: it is read off the installed Nsight
#: Compute by measure/stall_reference.py when the analysis runs and carried
#: in the document, so it tracks the profiler rather than tracking whoever
#: last edited this module. The header of the rendered table marks which
#: column is which, because a reader cannot tell quoted text from ours by
#: looking and the two do not carry the same authority.
_STALL_CATEGORY: Dict[str, str] = {
    'long_scoreboard': 'memory latency',
    'mio_throttle': 'memory pipe / bandwidth',
    'lg_throttle': 'memory pipe / bandwidth',
    'tex_throttle': 'memory pipe / bandwidth',
    'short_scoreboard': 'execution dependency',
    'math_pipe_throttle': 'compute pipe',
    'barrier': 'synchronization',
    'membar': 'synchronization',
    'branch_resolving': 'front-end',
    'wait': 'execution dependency',
    'no_instruction': 'front-end',
    'dispatch_stall': 'scheduler',
    'drain': 'kernel exit',
    'sleeping': 'other',
    'misc': 'other',
    'not_selected': 'issued / queued (not a stall)',
    'selected': 'issued (not a stall)',
}
#: How to name a stall-reference block's origin in a sentence a panel can
#: print. Mirrors measure/stall_reference._SOURCE_NAMES; kept here rather
#: than imported because a renderer may not reach into the measurement
#: package, and the document is the interface between them.
_STALL_SOURCE_NAMES = {
    'kernel_profiling_guide': 'the <i>Kernel Profiling Guide</i> — '
                              '“Warp Stall Reasons” table, keyed by '
                              '<code>smsp__pcsamp_warps_issue_stalled_*</code>',
    'ncu_query_metrics': '<code>ncu --query-metrics</code>',
}


def _stall_doc_source(ref: Dict[str, Any]) -> str:
    """The toolchain sentence, from what the analysis recorded about itself."""
    bits = ['NVIDIA Nsight Compute']
    if ref.get('nsight_compute'):
        bits.append(str(ref['nsight_compute']))
    if ref.get('cuda'):
        bits.append('(CUDA %s)' % ref['cuda'])
    origin = _STALL_SOURCE_NAMES.get(str(ref.get('source')),
                                     str(ref.get('source')))
    return '%s, %s' % (' '.join(bits), origin)


def _stall_reason_reference(report: Dict[str, Any]):
    """A collapsible reference for each warp issue-stall reason the run saw.

    The meaning-and-mitigation column is NVIDIA's text, and it arrives in the
    document: ``measure/stall_reference.py`` reads it off the installed
    Nsight Compute when the analysis runs, so the prose is pinned to the
    toolkit that produced the numbers rather than to a constant in this file.
    Only the category and the colour swatch are this tool's, and the header
    marks them, because a reader cannot tell quoted text from ours by looking
    and the two do not carry the same authority.

    A document whose analysis host had no NCU to ask says so in one line.
    There is deliberately no copy here to fall back to -- a copy is what this
    replaced, and it had drifted from the profiler in four separate places
    before anyone noticed.
    """
    ref = (report.get('stall_reference') or {}) if report else {}
    reasons = ref.get('reasons') or {}
    if not ref.get('available') or not reasons:
        why = ref.get('note') or ('this document predates the stall-reason '
                                  'reference being read from the toolchain')
        return Div(text="<div style='font-size:12px;color:#666;margin:6px 0'>"
                        "<b>Warp stall-reason reference</b> — not available: "
                        + str(why) + ". The reasons plotted above are named by "
                        "their counter; run the measure step on a host with "
                        "Nsight Compute installed to carry NVIDIA's "
                        "description of each one into the document.</div>",
                   width=_PLOT_W)
    rows = []
    # Only the reasons the toolkit documented, so a row is never an empty
    # cell under a heading promising prose.
    shown = [r for r in _STALL_ORDER if reasons.get(r)]
    for r in shown:
        desc = reasons[r]
        cat = _STALL_CATEGORY.get(r, '')
        color = _STALL_INFO.get(r, ('', '#888'))[1]
        if r in ('selected', 'not_selected'):
            counter = '<span style="color:#595959">warp-scheduler state (not an issue-stalled counter)</span>'
        else:
            counter = ('<code>smsp__average_warps_issue_stalled_%s_per_issue_active.ratio</code>'
                       '<br><span style="color:#595959">live: <code>smsp__pcsamp_warps_issue_stalled_%s</code></span>' % (r, r))
        rows.append(
            "<tr style='border-top:1px solid #eee'>"
            "<td style='padding:5px 8px;white-space:nowrap'>"
            "<span style='display:inline-block;width:11px;height:11px;border-radius:2px;"
            "background:%s;margin-right:6px;vertical-align:middle'></span>"
            "<code>%s</code></td>"
            "<td style='padding:5px 8px;color:#555'>%s</td>"
            "<td style='padding:5px 8px;line-height:1.45'>%s</td>"
            "<td style='padding:5px 8px;font-size:11px;word-break:break-all'>%s</td></tr>"
            % (color, r, cat, _esc(desc), counter))
    partial = ('' if len(shown) == len(_STALL_ORDER) else
               " This toolkit documented %d of the %d reasons this tool plots; "
               "the rest are omitted rather than shown blank." % (len(shown), len(_STALL_ORDER)))
    html = (
        "<details style='margin:6px 0 4px'>"
        "<summary style='cursor:pointer;font-weight:bold;font-size:13px;padding:4px 0'>"
        "Warp stall-reason reference — what each of the %d reasons means &amp; how to reduce it (click to expand)</summary>" % len(shown)
        + "<div style='font-size:12px;color:#666;margin:4px 0 6px'>The same reasons appear in the "
        "concurrent (nsys), NCU, and live (CUPTI) breakdowns above. <b>long_scoreboard</b> is the memory-"
        "<i>latency</i> signature; <b>mio/lg/tex_throttle</b> is memory-<i>bandwidth</i> / pipe contention; "
        "<b>selected/not_selected</b> are not stalls (issued / queued useful work).</div>"
        "<table style='border-collapse:collapse;font-family:monospace;font-size:12px;width:100%;table-layout:fixed'>"
        # Without fixed widths the browser sizes each column to its content,
        # which gave the two short columns as much room as the paragraph and
        # left the prose in a ribbon. The text column is the reason the table
        # exists, so it gets half; the rest are sized to their own longest
        # string at _PLOT_W and no wider. Only `reason` keeps nowrap -- the
        # names are identifiers and breaking one mid-word makes it unsearch-
        # able -- so it is the one column that has to fit outright, at 18%
        # for `math_pipe_throttle` plus its swatch. `category` wraps, so it
        # need only clear its longest single word, and `counter` breaks
        # anywhere, the metric names being longer than any sane column.
        "<colgroup><col style='width:18%'><col style='width:13%'>"
        "<col style='width:49%'><col style='width:20%'></colgroup>"
        "<tr style='text-align:left;background:#f5f5f5'>"
        "<th style='padding:6px 8px'>reason</th>"
        "<th style='padding:6px 8px'>category <span style='font-weight:normal;color:#888'>(this tool)</span></th>"
        "<th style='padding:6px 8px'>what it means &amp; how to reduce it "
        "<span style='font-weight:normal;color:#888'>(quoted from NCU)</span></th>"
        "<th style='padding:6px 8px'>counter</th></tr>"
        + ''.join(rows) + "</table>"
        "<div style='font-size:11px;color:#666;margin:6px 0 2px;font-family:sans-serif'>"
        "<b>Source:</b> the “what it means &amp; how to reduce it” column is quoted "
        "verbatim from " + _stall_doc_source(ref) + ", read from "
        "<code>" + _esc(str(ref.get('install', 'the installed toolkit'))) + "</code> "
        "by the measure step that produced this document — not copied into this "
        "tool, so it tracks the profiler across toolkit versions." + partial +
        " The <i>category</i> column and the colour "
        "swatches are this tool's own grouping, not NVIDIA's — they are what the "
        "latency-vs-bandwidth split above is built on.</div>"
        "</details>")
    return Div(text=html, width=_PLOT_W)
def _build_concurrent_stall_panels(lps: List[Dict[str, Any]], cells: List[str]) -> list:
    """Build the CONCURRENT nsys warp-stall panel (and the LIVE CUPTI panel
    when present). Returned as a flat [note, fig, ...] list so it can be
    embedded whether or not NCU data exists. Empty list when neither source
    produced a breakdown."""
    out: list = []
    have_conc = any(((lp.get('concurrent_stalls') or {}).get('stall_breakdown') for lp in lps))
    if have_conc:
        cvals = {r: [_num((lp.get('concurrent_stalls') or {}).get('stall_breakdown', {}).get(r)) or 0.0 for lp in lps] for r in _STALL_ORDER}
        cpres = lambda r: any(v >= 0.5 for v in cvals[r])
        cstable = [r for r in _STALL_ORDER if cpres(r)]
        cmem = [_num((lp.get('concurrent_stalls') or {}).get('stall_memory_pct')) or 0.0 for lp in lps]
        p_conc = _reason_stack_panel(
            'Warp stall-reason breakdown (CONCURRENT, nsys warp-stall sampling, % of warps-stalled)',
            '% of warps-stalled (per-issue-active)', cells, cstable,
            {r: cvals[r] for r in cstable}, mem_pct=cmem)
        conc_note = describe(
            'Concurrent warp stalls (nsys): the ground-truth '
            'memory-latency-vs-bandwidth discriminator',
            'The same 17 reasons sampled device-wide on the <i>real '
            'all-channels run</i> via nsys GPU-metric sampling of '
            '<code>smsp__average_warps_issue_stalled_&lt;reason&gt;'
            '_per_issue_active</code>, normalized across reasons over the '
            'in-kernel (busy) samples. Unlike the NCU bars above, which replay '
            'each kernel <i>alone</i>, this is measured with all channels '
            'concurrent, which is what makes it the discriminator: '
            "<span style='color:#cf222e'><b>long_scoreboard</b></span> = memory "
            "<i>latency</i> (waiting on L1TEX/global loads); "
            "<span style='color:#fb6c1d'><b>mio/lg/tex_throttle</b></span> = "
            'memory <i>bandwidth</i> / LSU-pipe contention. Values are a '
            'per-issue-active warps-stalled ratio (relative shares), not '
            'PC-sample counts, so compare shapes against the NCU bars rather '
            'than percentages.', width=_PLOT_W)
        out += [conc_note, p_conc]
    have_live = any(((lp.get('live_stalls') or {}).get('stall_breakdown') for lp in lps))
    if have_live:
        lvals = {r: [_num((lp.get('live_stalls') or {}).get('stall_breakdown', {}).get(r)) or 0.0 for lp in lps] for r in _STALL_ORDER}
        lpres = lambda r: any(v >= 0.5 for v in lvals[r])
        lstable = [r for r in _STALL_ORDER if lpres(r)]
        lmem = [_num((lp.get('live_stalls') or {}).get('stall_memory_pct')) or 0.0 for lp in lps]
        p_live = _reason_stack_panel(
            'Warp stall-reason breakdown (LIVE, CUPTI PC sampling, % of stall samples)',
            '% of stall samples', cells, lstable,
            {r: lvals[r] for r in lstable}, mem_pct=lmem)
        live_note = describe('Live warp stalls (CUPTI PC sampling), no kernel replay', 'The same reasons sampled on the <i>real concurrent run</i> via CUPTI continuous PC sampling (no kernel replay/serialization), the live per-reason counterpart to the NCU bars above. This panel renders only when the optional PC-sampling pass produced samples; it is <b>off by default</b> for the workload testbench, where the sampler collects zero samples (kernel launches are invisible to the CUPTI Callback API and the work runs on green/MPS-server contexts the injector never sees). For that workload the concurrent signal is the nsys warp-stall panel above. PC sampling is statistical; compare shapes, not exact percentages.', width=_PLOT_W)  # noqa: E501
        out += [live_note, p_live]
    return out
def _build_channel_stall_panels(report: Dict[str, Any]) -> list:
    """Per-channel NCU warp-stall mix, for every channel NCU could attribute.

    This is the panel the parity chart above cannot be: NCU groups by kernel, so
    it needs no channel isolation and can therefore describe PDCCH and PUCCH,
    which the workload will not run standalone and which consequently have no nsys
    capture. Charted from the integrated report, so all channels shown were
    running together -- but NCU serializes kernels to profile them, so these are
    per-channel stall *shapes*, not the contended live mix.
    """
    out: list = []
    lps = [lp for lp in (report.get('load_points') or [])
           if ((lp.get('ncu') or {}).get('channel_stall_breakdowns'))]
    if not lps:
        return out
    lp = lps[-1]
    lp_name = L.load_point_name(report, lp)
    blocks = lp['ncu']['channel_stall_breakdowns']
    names = sorted(blocks)
    out.append(Div(text="<h3 style='margin:18px 0 2px'>Per-channel warp stalls "
                        f"(NCU, integrated @ {lp_name})</h3>", width=_PLOT_W))
    out.append(Div(text="<p style='margin:0 0 6px;color:#555;font-size:12px'>"
                        "Every channel NCU could attribute, including those absent from the "
                        "parity chart above. NCU groups by kernel, so it needs no channel "
                        "isolation \u2014 that is why <b>PDCCH</b> and <b>PUCCH</b> appear here but "
                        "cannot appear there. <b>Caveat:</b> NCU serializes kernels during "
                        "replay, so these are per-channel stall shapes, not the contended "
                        "live mix; and channels with few kernels are correspondingly noisy "
                        "(see the kernel counts below)."
                        "</p>", width=_PLOT_W))
    factors = list(names)
    pvals: Dict[str, List[float]] = {}
    for r in _STALL_ORDER:
        pvals[r] = [float(((blocks[c] or {}).get('stall_breakdown') or {}).get(r) or 0.0)
                    for c in names]
    present = [r for r in _STALL_ORDER if sum(pvals[r]) >= 0.5]
    if present:
        out.append(_reason_stack_panel(
            f'Warp stall-reason mix per channel @ {lp_name} (NCU, duration-weighted)',
            '% of warps-stalled (normalized across reasons)', factors, present,
            {r: pvals[r] for r in present}, x_field='x',
            x_range=FactorRange(*factors), x_hover_label='channel',
            bar_width=0.7, height=340, x_label_orientation=0.6))
    rows = []
    for c in names:
        b = blocks[c] or {}
        sb = b.get('stall_breakdown') or {}
        top = max(sb.items(), key=lambda kv: kv[1])[0] if sb else '\u2014'
        nk = b.get('n_kernels')
        warn = " <span style='color:#a00'>(few kernels \u2014 noisy)</span>" if (nk or 0) < 20 else ''
        mem = b.get('stall_memory_pct')
        rows.append(f"<tr><td><b>{c}</b></td><td>{nk}{warn}</td>"
                    f"<td>{'' if mem is None else format(mem, '.1f') + '%'}</td>"
                    f"<td>{top}</td></tr>")
    out.append(Div(text=TABLE_CSS
                        + "<table style='border-collapse:collapse;font-size:12px' border=1 "
                        "cellpadding=4><tr><th>channel</th><th>kernels</th>"
                        "<th>memory-side stalls</th><th>top reason</th></tr>"
                        + ''.join(rows) + "</table>", width=_PLOT_W))
    return out
def _build_parity_panels(report: Dict[str, Any]) -> list:
    """NSYS<->NCU warp-stall parity (standalone per channel, isolated): grouped
    nsys-vs-NCU stacked bars per channel + a parity summary table. Empty list
    when no parity block is present, so the tab is unchanged for older reports."""
    parity = report.get('stall_parity') or {}
    if not parity.get('available'):
        return []
    out: list = []
    out.append(Div(text="<h3 style='margin:16px 0 2px;border-top:2px solid #ddd;padding-top:10px'>Parity check — NSYS vs NCU, standalone per channel (both isolated)</h3><p style='margin:0 0 4px;color:#666;font-size:12px'>Apples-to-apples validation: each channel is run <i>alone</i> under the nsys warp-stall passes and compared against NCU's per-kernel (also isolated) breakdown grouped to that channel. Close agreement here underwrites trust in the device-wide CONCURRENT nsys numbers above. (docs/methodology_measurement.md sec 3.4)</p>", width=_PLOT_W))
    for cell_blk in parity.get('per_cell', []):
        lp_name = L.load_point_name(report, cell_blk)
        chans = cell_blk.get('channels') or {}
        all_names = list(chans.keys())
        if not all_names:
            continue
        # Only chart channels where both sides exist. A channel with one side
        # missing has nothing to compare, and drawing it puts a real bar next to
        # an empty one -- which reads as "this channel has no stalls" rather
        # than "this channel was not measured". The table below still lists it
        # and says which side was missing.
        def _comparable(entry: Dict[str, Any]) -> bool:
            return bool((entry.get('nsys') or {}).get('available')
                        and (entry.get('ncu') or {}).get('available'))
        ch_names = [c for c in all_names if _comparable(chans[c] or {})]
        not_compared = [c for c in all_names if c not in ch_names]
        if not ch_names:
            continue
        factors = [(ch, src) for ch in ch_names for src in ('nsys', 'ncu')]
        pvals: Dict[str, List[float]] = {}
        for r in _STALL_ORDER:
            vals = []
            for ch in ch_names:
                for srckey in ('nsys', 'ncu'):
                    bd = (chans[ch].get(srckey) or {}).get('stall_breakdown') or {}
                    vals.append(_num(bd.get(r)) or 0.0)
            pvals[r] = vals
        present = [r for r in _STALL_ORDER if sum(pvals[r]) >= 0.5]
        pp = _reason_stack_panel(
            f'Per-channel warp stall-reason parity @ {lp_name} (each channel: left=nsys isolated, right=NCU isolated)',
            '% of warps-stalled (normalized across reasons)', factors, present,
            {r: pvals[r] for r in present}, x_field='x',
            x_range=FactorRange(*factors), x_hover_label='channel / source',
            bar_width=0.85, height=360, x_label_orientation=0.8)
        out.append(pp)
        if not_compared:
            out.append(Div(text="<p style='margin:0 0 4px;color:#8a6d00;font-size:12px'>"
                                f"Not charted @ {lp_name}: <b>{', '.join(not_compared)}</b> "
                                "— only one of the two sources produced a breakdown, so there is "
                                "no parity to plot. See the table below for which side was missing."
                                "</p>", width=_PLOT_W))
        cov = cell_blk.get('coverage') or {}
        if cov.get('not_captured_channels'):
            out.append(Div(text="<p style='margin:0 0 4px;color:#8a6d00;font-size:12px'>"
                                f"Never captured @ {lp_name}: "
                                f"<b>{', '.join(cov['not_captured_channels'])}</b> — "
                                f"{cov.get('not_captured_reason') or 'not isolable'}. "
                                "These channels are <i>unvalidated</i>, not in agreement: "
                                "they are absent from the chart because no capture exists, "
                                "so nothing here speaks to them either way."
                                + (f" Remedy: {cov['remedy']}." if cov.get('remedy') else '')
                                + "</p>", width=_PLOT_W))
        rows = []
        for ch in all_names:
            m = chans[ch].get('metrics') or {}
            if not m:
                why = []
                if not ((chans[ch].get('nsys') or {}).get('available')):
                    why.append('no nsys isolated breakdown')
                if not ((chans[ch].get('ncu') or {}).get('available')):
                    why.append('no NCU breakdown for channel')
                rows.append(f"<tr><td><b>{ch}</b></td><td colspan='5' style='color:#595959'>{'; '.join(why) or 'insufficient data'}</td></tr>")
                continue
            cos = m.get('cosine')
            l1 = m.get('l1_distance_pct')
            ml = m.get('mem_latency_pct') or {}
            passed = m.get('pass')
            if m.get('status') == 'not_measurable':
                # Withheld, not failed: the nsys side did not measure this
                # channel, so the distances below describe something else and
                # the disagreement is not evidence.
                chip = "<span style='color:#8a6d00;font-weight:bold'>WITHHELD</span>"
            elif passed:
                chip = "<span style='color:#2da44e;font-weight:bold'>PASS</span>"
            else:
                chip = "<span style='color:#cf222e;font-weight:bold'>FAIL</span>"
            cos_s = f'{cos:.3f}' if cos is not None else 'n/a'
            l1_s = f'{l1:.1f}' if l1 is not None else 'n/a'
            tmtxt = 'match' if m.get('top_reason_match') else 'differ'
            top_s = f"{m.get('nsys_top_reason')} / {m.get('ncu_top_reason')} ({tmtxt})"
            ml_n, ml_c = (ml.get('nsys'), ml.get('ncu'))
            ml_s = f'{ml_n:.0f}% / {ml_c:.0f}%' if ml_n is not None and ml_c is not None else 'n/a'
            rows.append(f"<tr><td><b>{ch}</b></td><td style='text-align:right'>{cos_s}</td><td style='text-align:right'>{l1_s}</td><td>{top_s}</td><td style='text-align:right'>{ml_s}</td><td style='text-align:center'>{chip}</td></tr>")
            if m.get('not_measurable_reason'):
                rows.append(f"<tr><td></td><td colspan='5' style='color:#8a6d00;font-size:11px'>"
                            f"{m['not_measurable_reason']}</td></tr>")
        table_html = "<table style='border-collapse:collapse;font-size:12px;width:100%' border='1' cellpadding='5'><tr style='background:#f3f3f3'><th>Channel</th><th>cosine</th><th>L1 (pp)</th><th>top reason nsys / NCU</th><th>mem-latency share nsys / NCU</th><th>parity</th></tr>" + ''.join(rows) + '</table>'
        out.append(Div(text=f"{TABLE_CSS}<b>Parity metrics @ {lp_name}</b>{table_html}",
                       width=_PLOT_W))
    out.append(Div(text="<b>How to read parity:</b> <b>cosine</b> = shape similarity of the per-reason breakdowns (1.0 = identical shape); <b>L1</b> = sum of absolute per-reason differences in percentage points (0 = identical); <b>top reason</b> shows the dominant stall on each side and whether they agree; <b>mem-latency share</b> compares <code>long_scoreboard</code> (the memory-latency signal) on each side. <b>PASS</b> = cosine &ge; 0.90 AND the top reason matches. Both sides are isolated (nsys single-channel run vs NCU per-kernel replay), so they SHOULD agree; a FAIL flags a methodology discrepancy to investigate before trusting the concurrent panel. <b>WITHHELD</b> means the nsys side did not measure that channel at all -- either the channel owns too little of its isolated capture (which is dominated by test-vector conversion and delay kernels) or its kernels are too short for the fixed-period GPU-metric sampler to land enough samples in. The distances are still shown, but they compare the channel's NCU mix against something that is not the channel, so they are not evidence either way. (docs/methodology_measurement.md sec 3.4)", width=_PLOT_W))
    return out
def _tab_bottleneck(report: Dict[str, Any],
                    ann: 'Annotations' = NO_ANNOTATIONS) -> 'TabPanel':
    lps = report['load_points']
    cells = _cell_labels(lps, report)
    comp, mem, lat = ([], [], [])
    sm_w, dram_w, l2_w = ([], [], [])
    have_ncu = False
    for lp in lps:
        ncu = lp.get('ncu', {}) or {}
        bd = ncu.get('bottleneck_breakdown') or {}
        if ncu.get('available'):
            have_ncu = True
        comp.append((bd.get('compute') or 0.0) * 100)
        mem.append((bd.get('memory') or 0.0) * 100)
        lat.append((bd.get('latency') or 0.0) * 100)
        sm_w.append(_num(ncu.get('sm_pct_wmean')) or 0.0)
        dram_w.append(_num(ncu.get('dram_pct_wmean')) or 0.0)
        l2_w.append(_num(ncu.get('l2_pct_wmean')) or 0.0)
    if not have_ncu:
        # No NCU, but the CONCURRENT nsys warp-stall passes (or live PC
        # sampling) may still be present -- surface those panels rather than a
        # bare "no data" message, since they are the ground-truth concurrent
        # stall evidence and do not depend on NCU.
        extra = _build_concurrent_stall_panels(lps, cells)
        parity_panels = _build_parity_panels(report)
        if extra or parity_panels:
            head = Div(text='<p style=\'padding:8px\'>No Nsight Compute data in this report (per-kernel roofline / bottleneck / occupancy unavailable). Showing the CONCURRENT nsys warp-stall reasons captured by the gb20x-wsr-*.config passes.</p>', width=_PLOT_W)
            ref = [_stall_reason_reference(report)] if extra else []
            return TabPanel(child=column(head, *extra, *ref, *parity_panels), title='Bottleneck (nsys + ncu)')
        return TabPanel(child=Div(text='<p style=\'padding:20px\'>No Nsight Compute data in this report. Add per-load-point <code>ncu</code> reports to the manifest to get per-kernel roofline / bottleneck / occupancy.</p>', width=_PLOT_W), title='Bottleneck (nsys + ncu)')
    # The class is a judgement -- compute- / memory- / latency-bound is a
    # conclusion about a kernel rather than a measurement of one, and
    # bottleneck_breakdown is not a field these documents carry. Annotations
    # mark the caller that has it. Built unconditionally, these bars
    # were empty in every released dashboard that has ever been produced, and
    # empty in a way no capture could fix: three stacked series, a legend, an
    # axis and a paragraph explaining a classification with nothing in it. So
    # the panel exists only where the data does.
    p1 = None
    if ann.enabled:
        src = ColumnDataSource(dict(cells=cells, compute=comp, memory=mem, latency=lat))
        p1 = figure(x_range=cells, height=320, frame_width=_PLOT_W, title='Per-kernel bottleneck class (duration-weighted)', toolbar_location='above', tools='save,reset')
        r = p1.vbar_stack(['compute', 'memory', 'latency'], x='cells', width=0.7, source=src, color=['#1f77b4', '#d62728', '#ff7f0e'])
        p1.add_layout(Legend(items=[LegendItem(label=l, renderers=[rr]) for l, rr in zip(['compute-bound', 'memory-bound', 'latency-bound'], r)]), 'right')
        p1.y_range.start = 0
        p1.yaxis.axis_label = '% of kernel time'
        p1.xgrid.grid_line_color = None
        p1.add_tools(HoverTool(renderers=r, tooltips=[('cells', '@cells'), ('compute-bound', '@compute{0.0}%'), ('memory-bound', '@memory{0.0}%'), ('latency-bound', '@latency{0.0}%')]))
    # The cut point comes from the document when something put it
    # there. Without it there is no class in the report to explain, so the
    # rule is not described rather than being described with a number
    # this half is not supposed to hold.
    _bn_pct = next((_num((lp.get('ncu') or {}).get('bottleneck_peak_pct'))
                    for lp in lps
                    if (lp.get('ncu') or {}).get('bottleneck_peak_pct') is not None), None)
    _bn_rule = ('' if _bn_pct is None else
                f'<span style=\'color:#ff7f0e\'><b>latency-bound</b></span> if <code>peak &lt; {_bn_pct:.0f}%</code> \u2014 no engine is near its roofline, so the kernel is stalled (dependencies, launch/sync overhead, small grids), not bandwidth- or math-limited. Otherwise <span style=\'color:#1f77b4\'><b>compute-bound</b></span> when <code>SM \u2265 memory</code>, else <span style=\'color:#d62728\'><b>memory-bound</b></span>. ')
    bn_note = (Div(text='<b>How the class is assigned per kernel</b> (NCU, then tallied duration-weighted across all kernels in the load point): for each kernel take its Compute (SM) Throughput SOL and its Memory SOL (= max of DRAM and L2 throughput), and let <code>peak = max(SM, memory)</code>. '
                   + _bn_rule
                   + 'Each bar is the % of total kernel time (\u03a3 duration) spent in each class.', width=_PLOT_W)
               if p1 is not None else None)
    p_stall = None
    have_stall = any(((lp.get('ncu') or {}).get('stall_breakdown') for lp in lps))
    if have_stall:
        nvals = {r: [_num((lp.get('ncu') or {}).get('stall_breakdown', {}).get(r)) or 0.0 for lp in lps] for r in _STALL_ORDER}
        npres = lambda r: any(v >= 0.5 for v in nvals[r])
        nstable = [r for r in _STALL_ORDER if npres(r)]
        nmem = [_num((lp.get('ncu') or {}).get('stall_memory_pct')) or 0.0 for lp in lps]
        p_stall = _reason_stack_panel(
            'Warp stall-reason breakdown (NCU, duration-weighted % of issue-cycles)',
            '% of warp issue-cycles', cells, nstable,
            {r: nvals[r] for r in nstable}, mem_pct=nmem)
    stall_note = describe('Where the stalls come from, and what each reason means', 'NCU Warp State Statistics: the 17 issue-stall reasons, duration-weighted across kernels and normalized to 100% of warp issue-cycles. Read it together with the per-kernel bottleneck-class bars below: <span style=\'color:#cf222e\'><b>long_scoreboard</b></span> = waiting on global/L2 memory (the memory-<i>latency</i> signature; counter <code>smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio</code>, live <code>smsp__pcsamp_warps_issue_stalled_long_scoreboard</code>); <span style=\'color:#fb6c1d\'><b>mio_throttle</b></span> = L1↔L2 pipe saturated (memory-<i>bandwidth</i> contention — coalescing helps; <code>smsp__average_warps_issue_stalled_{mio_throttle,lg_throttle,tex_throttle}_per_issue_active.ratio</code>); <span style=\'color:#9067a8\'><b>barrier/membar</b></span> = synchronization; <b>no_instruction/dispatch_stall</b> = launch / i-cache / occupancy; <span style=\'color:#2da44e\'><b>selected/not_selected</b></span> = issued or queued useful work (wide green = the SM is actually executing). The orange-to-red mass is the memory-contention total shown in the hover.', width=_PLOT_W)  # noqa: E501
    stall_panels = _build_concurrent_stall_panels(lps, cells)
    # The rest of the isolated section goes the same way as the class bars
    # above it. What these three lines measure is real -- the weighted means
    # are in every document -- but what the panel is *for* is the question
    # the class bars answer, and on its own it invites the one reading it
    # cannot support: SM at 9.7% of peak under serialized replay is not 90%
    # of anything spare, because the replay removed the concurrency that the
    # deployed picture is made of. The concurrent panels above are the
    # ground truth here, and this is the counterfactual beside them; a
    # counterfactual with nothing to contrast against is just a low number
    # with a percent sign. Where the contrast exists, so does the panel.
    p2 = bn_scale_note = None
    if ann.enabled:
        s_why = [ann.why_s_busy(lp) for lp in lps]
        dl_why = [ann.why_deadline(lp) for lp in lps]
        src2 = ColumnDataSource(dict(cells=cells, sm=sm_w, dram=dram_w, l2=l2_w, s_why=s_why, dl_why=dl_why))
        p2 = figure(x_range=cells, height=320, frame_width=_PLOT_W, title='Per-kernel throughput SOL (duration-weighted % of peak)', toolbar_location='above', tools='save,reset')
        p2.line('cells', 'sm', source=src2, line_width=2, color='#1f77b4', legend_label='SM %')
        p2.line('cells', 'dram', source=src2, line_width=2, color='#d62728', legend_label='DRAM %')
        p2.line('cells', 'l2', source=src2, line_width=2, color='#2ca02c', legend_label='L2 %')
        bn_pts = []
        for col, color in [('sm', '#1f77b4'), ('dram', '#d62728'), ('l2', '#2ca02c')]:
            bn_pts.append(p2.scatter('cells', col, source=src2, size=8, color=color))
        bn_tips = [('cells', '@cells'),
                   ('SM / DRAM / L2', '@sm{0.0}% / @dram{0.0}% / @l2{0.0}%'),
                   ('device S driver', '@s_why'), ('deadline', '@dl_why')]
        p2.add_tools(HoverTool(renderers=bn_pts, tooltips=bn_tips))
        # Scaled to what was observed, not to full scale. Isolated per-kernel
        # SOL on this workload runs a few percent -- 0.008% to 10% across the
        # four studies to hand -- and against a 0-105 axis all three lines lay
        # on the baseline, so a panel with data in it read as a panel with
        # none. The caption carries the full scale instead, since the axis no
        # longer shows how much room is left.
        _bn_obs = max([v for v in list(sm_w) + list(dram_w) + list(l2_w)
                       if isinstance(v, (int, float))] or [0.0])
        p2.y_range.start = 0
        p2.y_range.end = min(105.0, max(1.0, _bn_obs * 1.25))
        p2.yaxis.axis_label = '% of peak'
        p2.legend.location = 'top_left'
        bn_scale_note = Div(text=f"<p style='margin:2px 0;color:#666;font-size:12px'>"
                                 f"<b>Axis note:</b> scaled to the observed range "
                                 f"(max {_bn_obs:.2g}%), not to full scale. Each "
                                 f"series is % of <i>that engine's</i> peak, so "
                                 f"100% is the ceiling in every case — these "
                                 f"kernels sit far below it under isolated "
                                 f"replay.</p>", width=_PLOT_W)
    nsys_hdr = Div(text="<h3 style='margin:6px 0 2px'>Warp-stall reason breakdown — Concurrent (Nsight Systems, real all-channels run, ground truth)</h3><p style='margin:0 0 4px;color:#666;font-size:12px'>Sampled device-wide while every channel runs together, so this is the deployed picture. Read this first.</p>", width=_PLOT_W)
    ncu_stall_hdr = Div(text="<h3 style='margin:16px 0 2px;border-top:2px solid #ddd;padding-top:10px'>Warp-stall reason breakdown — Isolated (Nsight Compute, per-kernel serialized replay; counterfactual)</h3><p style='margin:0 0 4px;color:#666;font-size:12px'>Each kernel replayed alone (cache-cold, no cross-channel contention). Corroboration only — compare its shape against the concurrent bars above; it can over/understate effects that only appear under concurrency.</p>", width=_PLOT_W)
    # A heading with nothing under it is worse than no heading: it reads as a
    # panel that failed to draw. It goes when its section does.
    bn_hdr = None
    if p1 is not None or p2 is not None:
        bn_hdr = Div(text="<h3 style='margin:18px 0 2px;border-top:2px solid #ddd;padding-top:10px'>Per-kernel "
                          + ("bottleneck class &amp; throughput" if p1 is not None else "throughput")
                          + " — Isolated (Nsight Compute)</h3><p style='margin:0 0 4px;color:#666;font-size:12px'>"
                          + ("Per-kernel roofline classification and SM/DRAM/L2 throughput SOL, duration-weighted (NCU, isolated replay)."
                             if p1 is not None else
                             "Per-kernel SM/DRAM/L2 throughput SOL, duration-weighted (NCU, isolated replay).")
                          + "</p>", width=_PLOT_W)
    # 1) Warp-stall reason breakdown: NSYS (concurrent) first, NCU (isolated)
    #    directly below, then the collapsible stall-reason reference.
    # 2) Per-kernel bottleneck class & throughput (NCU) afterwards.
    layout = []
    if stall_panels:
        layout += [nsys_hdr] + stall_panels
    if p_stall is not None:
        layout += [ncu_stall_hdr, stall_note, p_stall]
    layout += [_stall_reason_reference(report)]
    layout += [c for c in (bn_hdr, bn_note, p1, p2, bn_scale_note) if c is not None]
    layout += _build_channel_stall_panels(report)
    layout += _build_parity_panels(report)
    return TabPanel(child=column(*layout), title='Bottleneck (nsys + ncu)')
_AVP_LABELS = {'dram': 'DRAM', 'l2': 'L2 (R/W)', 'l2_agg': 'L2 (agg)', 'l1tex': 'L1TEX', 'sm_active': 'SM active', 'sm_issue': 'SM issue', 'sm_sol': 'SM throughput', 'tensor': 'Tensor'}
_AVP_ORDER = ['dram', 'l2_agg', 'l2', 'l1tex', 'sm_sol', 'sm_issue', 'tensor']
_AVP_EXCLUDE = {'sm_active'}
# 'Tensor pipe', not 'Tensor': the tensor *engine* is on the panel above with
# the same display name, so one tab carried two different measured quantities
# under one label -- device-wide tensor SOL and tensor instruction issue.
_AVP_PIPE_LABELS = {'pipe_inst_all': 'Inst executed (all)', 'pipe_fma': 'FMA', 'pipe_fmaheavy': 'FMA-heavy', 'pipe_fmaheavy_active': 'FMA-heavy (active)', 'pipe_aluheavy': 'ALU-heavy', 'pipe_alu64b': 'ALU 64b', 'pipe_xu': 'XU', 'pipe_uniform': 'Uniform', 'pipe_tensor': 'Tensor pipe', 'pipe_tensor_hmma': 'Tensor HMMA (FP)', 'pipe_tensor_imma': 'Tensor IMMA (int)'}
_AVP_PIPE_ORDER = ['pipe_inst_all', 'pipe_fma', 'pipe_fmaheavy', 'pipe_fmaheavy_active', 'pipe_aluheavy', 'pipe_alu64b', 'pipe_xu', 'pipe_uniform', 'pipe_tensor', 'pipe_tensor_hmma', 'pipe_tensor_imma']
_FUNC_BAR_COMPUTE = [('SM throughput', ['SM Throughput']), ('SM issue', ['SM Issue [']), ('Tensor cores', ['Tensor Active', 'Tensor Pipe']), ('FMA (FP32) pipe', ['FMA Pipe']), ('ALU pipe', ['ALU-Heavy Pipe', 'ALU 64b Pipe']), ('XU (transcendental)', ['XU Pipe']), ('Uniform pipe', ['Uniform Pipe'])]
_FUNC_BAR_MEMORY = [('DRAM (global)', ['DRAM R+W']), ('L2', ['L2 Throughput']), ('L1TEX', ['L1TEX Throughput'])]
def _func_bar_find(ts: Dict[str, Any], groups, needles):
    """First series across ``groups`` whose display name contains any needle."""
    for g in groups:
        for s in ts.get(g) or []:
            nm = (s.get('name') or '').lower()
            if any((n.lower() in nm for n in needles)):
                return s
    return None
def _func_bar_mean_p99(s):
    """(busy-mean, busy-P99) of a series' val array, in % of peak. Busy =
    samples > 0 (the unit doing work) — matches the deck's _series_mean_p99."""
    if not s:
        return (None, None)
    import numpy as _np
    v = _np.asarray(s.get('val') or [], dtype=float)
    v = v[_np.isfinite(v)]
    if v.size == 0:
        return (None, None)
    busy = v[v > 0.0]
    pool = busy if busy.size else v
    return (float(pool.mean()), float(_np.percentile(pool, 99)))
def _knee_clause(knee: Optional[float]) -> str:
    """The caption clause for the knee line, dropped when no line is drawn.

    The line is only drawn when the report carries a ``resource_knee``
    reference line, so a caption that always described one was pointing at
    nothing on most reports.
    """
    return '.' if knee is None else '; the red dotted line is the ~knee.'


def _xref_clause(ann: 'Annotations', text: str) -> str:
    """A caption clause pointing at another tab, dropped where there is none.

    :func:`_knee_clause`'s problem one level up. These builders are shared: a
    caller holding more than this module composes them into a dashboard whose
    tab set is larger than the one here, and a caption naming a tab only that
    dashboard has was a useful pointer there and a dangling cross-reference
    here -- the prose counterpart of the ordinal leak :func:`number_tabs`
    fixes. Annotations mark that richer caller, so they gate the clause.
    """
    return text if ann.enabled else ''


def _func_unit_bar_panel(report: Dict[str, Any], knee: Optional[float]):
    """Grouped-bar snapshot of per-functional-unit busy-mean vs peak (P99),
    the dashboard twin of the deck's 'Functional-unit utilization' slide.
    Returns a Bokeh layout (note + figure) or None when no timeseries block."""
    ts = report.get('timeseries') or {}
    if not ts.get('compute') and (not ts.get('pipes')) and (not ts.get('memory')):
                return
    cats = []
    mean_v = []
    peak_v = []
    for label, needles in _FUNC_BAR_COMPUTE:
        m, p = _func_bar_mean_p99(_func_bar_find(ts, ('compute', 'pipes'), needles))
        if m is None:
            continue
        cats.append(label)
        mean_v.append(round(m, 1))
        peak_v.append(round(p, 1))
    for label, needles in _FUNC_BAR_MEMORY:
        m, p = _func_bar_mean_p99(_func_bar_find(ts, ('memory',), needles))
        if m is None:
            continue
        cats.append(label)
        mean_v.append(round(m, 1))
        peak_v.append(round(p, 1))
    if not cats:
        return
    from bokeh.transform import dodge
    cells = L.load_point_tag(report, ts)
    _AVP_LEGEND_W = 200
    fr = FactorRange(*cats)
    src = ColumnDataSource(dict(cats=cats, mean=mean_v, peak=peak_v, gap=[round(p - m, 1) for m, p in zip(mean_v, peak_v)]))
    pb = figure(x_range=fr, height=_PLOT_H + 60, width=_PLOT_W + _AVP_LEGEND_W, title=f'Functional-unit utilization @ {cells} — active-mean vs peak (P99), per CUDA/Tensor pipe & memory engine', toolbar_location='above', tools='save,reset', y_axis_label='% of unit peak')
    b1 = pb.vbar(x=dodge('cats', (-0.17), range=fr), top='mean', width=0.3, source=src, color='#1f77b4', legend_label='Active mean %')
    b2 = pb.vbar(x=dodge('cats', 0.17, range=fr), top='peak', width=0.3, source=src, color='#ff7f0e', legend_label='Peak (P99) %')
    pb.add_tools(HoverTool(renderers=[b1, b2], tooltips=[('unit', '@cats'), ('active mean %', '@mean{0.0}'), ('peak P99 %', '@peak{0.0}'), ('gap %', '@gap{0.0}')]))
    if knee is not None:
        pb.add_layout(Span(location=knee, dimension='width', line_color='red', line_dash='dotted', line_width=1))
    pb.y_range.start = 0
    pb.y_range.end = 105
    pb.xgrid.grid_line_color = None
    pb.xaxis.major_label_orientation = 0.7
    pb.legend.label_text_font_size = '8pt'
    pb.legend.click_policy = 'hide'
    pb.add_layout(pb.legend[0], 'right')
    bar_note = describe('Per-functional-unit utilization snapshot @ the top load point: active-mean vs peak (P99)', 'Each functional unit\'s <b>active-mean</b> (busy-only mean) vs its <b>peak (P99)</b> instant, in % of that unit\'s own peak, reduced from the per-unit <b>timeseries</b> (compute pipes + Tensor + memory engines) at the highest cell count. The lines above show the same quantities <i>across the sweep</i>; this bar view is the single operating-point breakdown. Active-mean = while the unit is working; the gap to peak is within-slot burstiness. Click a legend entry to hide a series' + _knee_clause(knee), width=_PLOT_W)  # noqa: E501
    return column(bar_note, pb)
def _tab_avg_vs_peak(report: Dict[str, Any],
                     ann: 'Annotations' = NO_ANNOTATIONS) -> 'TabPanel':
    """Per-engine time-averaged SOL vs busy/tail SOL across the load sweep.

    The shaded band between each engine's average (dashed line) and its busy
    tail p99 (solid line) is the gap created by within-slot burstiness + idle.
    A large gap (e.g. DRAM averaging ~12% but its tail touching ~85%) means the
    engine is idle most of the slot yet runs near speed-of-light on the heavy
    kernels -- so the low time-average is structural, not sellable headroom.
    """
    lps = report['load_points']
    x = _cell_labels(lps, report)
    keys = []
    for lp in lps:
        for k in lp.get('engines') or {}:
            if k not in keys:
                keys.append(k)
    eng_present = [k for k in _AVP_ORDER if k in keys] + [k for k in keys if k not in _AVP_ORDER]
    eng_present = [k for k in eng_present if k not in _AVP_EXCLUDE]
    _AVP_LEGEND_W = 200
    p = figure(height=_PLOT_H + 60, width=_PLOT_W + _AVP_LEGEND_W, x_range=FactorRange(*x), title='Average vs peak utilization per engine — time-averaged (dashed) vs busy-tail p99 (solid)', toolbar_location='above', tools='save,reset,pan,wheel_zoom', x_axis_label=_load_axis_label(report), y_axis_label='% of peak')
    drew = False
    for ek in eng_present:
        mean = [(_num((lp.get('engines') or {}).get(ek, {}).get('sol_mean_overall')) or 0.0) * 100 for lp in lps]
        tail = [(_num((lp.get('engines') or {}).get(ek, {}).get('sol_p99_overall')) or 0.0) * 100 for lp in lps]
        if max(mean + tail) <= 1.0:
            continue
        color = _engine_color(ek)
        drew = True
        label = _AVP_LABELS.get(ek, ek)
        band = ColumnDataSource(dict(x=x, lo=mean, hi=tail))
        p.varea(x='x', y1='lo', y2='hi', source=band, fill_color=color, fill_alpha=0.12)
        tsrc = ColumnDataSource(dict(x=x, mean=mean, tail=tail, gap=[t - m for m, t in zip(mean, tail)], eng=[label] * len(x)))
        lt = p.line('x', 'tail', source=tsrc, color=color, line_width=2, legend_label=f'{label} busy tail (P99)')
        p.scatter('x', 'tail', source=tsrc, color=color, size=6)
        p.line('x', 'mean', source=tsrc, color=color, line_width=1.6, line_dash='dashed', legend_label=f'{label} slot avg')
        p.add_tools(HoverTool(renderers=[lt], mode='vline', tooltips=[('engine', '@eng'), (_load_axis_label(report), '@x'), ('tail p99 %', '@tail{0.0}'), ('avg %', '@mean{0.0}'), ('gap %', '@gap{0.0}')]))
    if not drew:
        return TabPanel(child=Div(text='<p>No per-engine SOL data.</p>', width=_PLOT_W), title='Average vs peak')
        # Same reasoning as the saturation tab: no line unless asked for one.
        # Optional rather than scoped inside the guard, because the pipe
        # sub-panel and the bar panel below read it too.
    knee_frac = reference_line(report, 'resource_knee')
    knee = knee_frac * 100 if knee_frac is not None else None
    if knee is not None:
        p.add_layout(Span(location=knee, dimension='width', line_color='red', line_dash='dotted', line_width=1))
        p.add_layout(Label(x=x[0] if x else 0, y=knee + 1, text=f'knee {knee:.0f}%', text_color='red', text_font_size='8pt'))
    p.y_range.start = 0
    p.y_range.end = 105
    p.legend.label_text_font_size = '8pt'
    p.legend.click_policy = 'hide'
    p.add_layout(p.legend[0], 'right')
    note = describe(
        'The “low average / near-peak tail” picture: why a low average is not '
        'spare capacity',
        'For each engine the <b>dashed</b> line is its slot-time-averaged SOL '
        'and the <b>solid</b> line is its busy-only tail (p99) SOL; the shaded '
        'band between them is the gap from within-slot burstiness plus idle. A '
        'large gap — an engine averaging low while its tail sits near peak — '
        'means it is idle for most of the slot yet reaches speed-of-light on '
        'the heavy kernels. Because the per-slot deadline is set by those '
        '<i>tails</i>'
        + _xref_clause(ann, ' (see the Saturation tab)')
        + ', that low time-average is '
        '<b>structural</b>, not headroom you can hand to a co-tenant'
        + _xref_clause(ann, ' without first checking the spare-resource '
                            'time-integral on the Headroom tab')
        + '. '
        '<b>Scope:</b> the plot above covers the device <i>composite</i> '
        'engines. The individual SM execution pipes are captured separately by '
        'the optional nsys pass-5/6 SM-pipe passes and appear in the SM-pipe '
        'sub-panel below for the whole cell sweep, and as a timeline on the '
        'Time series tab; the per-kernel NCU FLOPs / ALU / Other bar also '
        'lives there. Click a legend entry to hide a series'
        + _knee_clause(knee), width=_PLOT_W)
    children = [note, p]
    pipe_keys_present = []
    for lp in lps:
        for k in lp.get('pipes') or {}:
            if k not in pipe_keys_present:
                pipe_keys_present.append(k)
    pipe_present = [k for k in _AVP_PIPE_ORDER if k in pipe_keys_present] + [k for k in pipe_keys_present if k not in _AVP_PIPE_ORDER]
    if pipe_present:
        pp = figure(height=_PLOT_H + 60, width=_PLOT_W + _AVP_LEGEND_W, x_range=FactorRange(*x), title='SM execution pipes — average vs peak (device-wide instruction throughput, nsys pass-5/6): time-averaged (dashed) vs busy-tail p99 (solid)', toolbar_location='above', tools='save,reset,pan,wheel_zoom', x_axis_label=_load_axis_label(report), y_axis_label='% of pipe peak')
        for pk in pipe_present:
            mean = [(_num((lp.get('pipes') or {}).get(pk, {}).get('sol_mean_overall')) or 0.0) * 100 for lp in lps]
            tail = [(_num((lp.get('pipes') or {}).get(pk, {}).get('sol_p99_overall')) or 0.0) * 100 for lp in lps]
            color = _engine_color(pk)
            label = _AVP_PIPE_LABELS.get(pk, pk)
            band = ColumnDataSource(dict(x=x, lo=mean, hi=tail))
            pp.varea(x='x', y1='lo', y2='hi', source=band, fill_color=color, fill_alpha=0.1)
            tsrc = ColumnDataSource(dict(x=x, mean=mean, tail=tail, gap=[t - m for m, t in zip(mean, tail)], eng=[label] * len(x)))
            lt = pp.line('x', 'tail', source=tsrc, color=color, line_width=2, legend_label=f'{label} busy tail (P99)')
            pp.scatter('x', 'tail', source=tsrc, color=color, size=6)
            pp.line('x', 'mean', source=tsrc, color=color, line_width=1.6, line_dash='dashed', legend_label=f'{label} slot avg')
            pp.add_tools(HoverTool(renderers=[lt], mode='vline', tooltips=[('pipe', '@eng'), (_load_axis_label(report), '@x'), ('tail p99 %', '@tail{0.0}'), ('avg %', '@mean{0.0}'), ('gap %', '@gap{0.0}')]))
        if knee is not None:
            pp.add_layout(Span(location=knee, dimension='width', line_color='red', line_dash='dotted', line_width=1))
        pp.y_range.start = 0
        pp.y_range.end = 105
        pp.legend.label_text_font_size = '8pt'
        pp.legend.click_policy = 'hide'
        pp.add_layout(pp.legend[0], 'right')
        pipe_note = describe('SM execution pipes (device-wide, nsys pass-5/6): which pipe drives the SM-throughput SOL', 'The same avg-vs-tail view as above, but for the individual SM instruction pipes instead of the composite engines. This is the per-pipe breakdown as a <i>device-wide sweep</i> — the Time series tab shows these same pipes as a timeline for the max sustainable cell, and its NCU FLOPs / ALU / Other bar is the per-kernel cut. Use it to see <b>which pipe drives the high SM-throughput SOL</b>, and whether any single pipe\'s tail climbs toward its own ceiling as cells increase — a genuine compute-bound signal — vs. SM-throughput reading high for mixed issue / ALU reasons. % is of each pipe\'s own peak; click a legend entry to hide a series' + _knee_clause(knee), width=_PLOT_W)  # noqa: E501
        children += [pipe_note, pp]
    bar_panel = _func_unit_bar_panel(report, knee)
    if bar_panel is not None:
        children.append(bar_panel)
    return TabPanel(child=column(*children), title='Average vs peak')




def _pack_lanes(kernels: List[Dict[str, Any]]) -> int:
    """Greedy interval-packing: assign each kernel to the first lane whose last
    kernel ends at/before this one starts. Mutates each dict with ``lane``.
    Returns the lane count. Kernels are packed in start order."""
    order = sorted(range(len(kernels)), key=lambda i: _num(kernels[i].get('t0_us')) or 0.0)
    lane_end = []
    for i in order:
        t0 = _num(kernels[i].get('t0_us')) or 0.0
        t1 = _num(kernels[i].get('t1_us')) or t0
        placed = False
        for lane in range(len(lane_end)):
            if t0 >= lane_end[lane] - 1e-09:
                kernels[i]['lane'] = lane
                lane_end[lane] = t1
                placed = True
                break
        if not placed:
            kernels[i]['lane'] = len(lane_end)
            lane_end.append(t1)
    return len(lane_end)
_TS_W = 1600
_TS_LEGEND_W = 280
def _ts_tools():
    """Fresh tool list for one time-series figure + the horizontal wheel-zoom
    instance to set as the active scroll tool.

    Tools can't be shared across Bokeh figures, so each panel calls this. The
    pan and both zooms are constrained to the x (``width``) dimension so the
    time axis is the only thing that pans/zooms -- the % / lane y-axis stays
    put, which is what you want when scrubbing a slot timeline.
    """
    from bokeh.models import PanTool, WheelZoomTool, BoxZoomTool, ResetTool, SaveTool
    xwheel = WheelZoomTool(dimensions='width')
    tools = [PanTool(dimensions='width'), xwheel, BoxZoomTool(dimensions='width'), WheelZoomTool(), ResetTool(), SaveTool()]
    return (tools, xwheel)
def _shade_contention(p, regions: List[Any]) -> None:
    """Shade each memory-contention region [t0, t1] (µs) on a time-axis figure
    with a translucent red BoxAnnotation, so the same windows line up across
    the kernel timeline, the compute/IPC panel and the memory panel."""
    for r in regions or []:
        try:
            t0, t1 = (float(r[0]), float(r[1]))
        except (TypeError, ValueError, IndexError):
            pass
        else:
            p.add_layout(BoxAnnotation(left=t0, right=t1, fill_color='#d62728', fill_alpha=0.1, line_color='#d62728', line_alpha=0.25, line_width=1))
#: Docks the kernel-timeline ribbon to the top of the viewport. The time-series
#: panels all share one x-range, so they already pan and zoom together; what
#: they could not do is be *seen* together, because the timeline is one panel
#: and there are twenty-three of them below it.
_STICKY_CSS = (':host { position: sticky; top: 0; z-index: 30; '
               'background: #fff; padding: 2px 0 6px; '
               'box-shadow: 0 4px 10px rgba(0,0,0,0.10); '
               'border-bottom: 1px solid #e0e0e0; }')

#: A sticky element resolves against its nearest scrolling ancestor, so one
#: clipped container anywhere above it turns it silently back into a static
#: one -- no error, it just stops sticking. Applied to every layout between the
#: ribbon and the page that this module owns.
_UNCLIPPED_CSS = ':host { overflow: visible; }'


def _sticky(*children):
    """Dock *children* to the top of the viewport as the page scrolls."""
    return column(*children, stylesheets=[InlineStyleSheet(css=_STICKY_CSS)])


def _unclipped(layout):
    """Clear ``overflow`` on *layout* so a sticky descendant keeps sticking."""
    layout.stylesheets = list(layout.stylesheets or []) + [
        InlineStyleSheet(css=_UNCLIPPED_CSS)]
    return layout


def _iter_figures(root) -> List[Any]:
    """Every plot under *root*, through layout children and tab panels."""
    from bokeh.models import Plot
    out, stack = [], [root]
    while stack:
        node = stack.pop()
        if isinstance(node, Plot):
            out.append(node)
        stack.extend(getattr(node, 'children', None) or [])
        stack.extend(t.child for t in (getattr(node, 'tabs', None) or []))
    return out


def _iter_divs(root) -> List[Any]:
    """Every Div under *root*, through layout children and tab panels."""
    out, stack = [], [root]
    while stack:
        node = stack.pop()
        if isinstance(node, Div):
            out.append(node)
            continue
        stack.extend(getattr(node, 'children', None) or [])
        stack.extend(t.child for t in (getattr(node, 'tabs', None) or []))
    return out


def _first_figure(node) -> Optional[Any]:
    """The first plot under *node* in document order.

    ``_iter_figures`` walks depth-first off a stack and so returns them in no
    particular order, which is fine for attaching a shared tool to all of them
    and wrong for asking which plot a panel leads with.
    """
    from bokeh.models import Plot
    queue = [node]
    while queue:
        n = queue.pop(0)
        if isinstance(n, Plot):
            return n
        queue.extend(getattr(n, 'children', None) or [])
    return None


def _panel_label(node) -> str:
    """A short name for one stacked panel, for the show/hide control.

    Read off the figure's own title, so adding a panel does not also mean
    naming it in a second place. The title is cut at the first em-dash or
    ``@``: everything after those is method and load point, which every panel
    on the sub-tab shares and which therefore cannot tell them apart.
    """
    named = getattr(node, 'name', None)
    if named:
        return named
    fig = _first_figure(node)
    text = getattr(getattr(fig, 'title', None), 'text', '') or ''
    for cut in (' — ', ' @ '):
        text = text.split(cut)[0]
    return text.strip()


def _figure_picker(kids: List[Any]):
    """Show/hide the figures stacked in one sub-tab.

    Every panel shares the time axis and the kernel timeline is pinned above
    them, but a sub-tab is still taller than a screen -- the three DRAM panels
    come to roughly 1,100px -- so the figure you want to read against the
    timeline is usually the one you had to scroll past it. Hiding the rest
    lifts it up under the ribbon, which is the comparison the shared axis was
    for and the one scrolling breaks.

    Hidden rather than dropped: Bokeh gives an invisible layout child no
    space, so the column closes up, and nothing is rebuilt or recomputed when
    it comes back. Returns ``None`` when there is nothing to choose between.
    """
    from bokeh.models import CheckboxButtonGroup
    labelled = [(lbl, k) for k in kids
                for lbl in (_panel_label(k),) if lbl and _first_figure(k)]
    if len(labelled) < 2:
        return None
    panels = [k for _, k in labelled]
    grp = CheckboxButtonGroup(labels=[lbl for lbl, _ in labelled],
                              active=list(range(len(panels))))
    grp.js_on_change('active', CustomJS(args=dict(panels=panels), code="""
        const on = new Set(cb_obj.active);
        for (let i = 0; i < panels.length; i++) { panels[i].visible = on.has(i); }
    """))
    return row(Div(text="<b style='font-size:12px'>Figures:</b>",
                   styles={'margin': '6px 8px 0 0'}), grp)


def _with_picker(kids: List[Any]) -> List[Any]:
    """*kids* with a show/hide control in front, when one is worth having."""
    picker = _figure_picker(kids)
    return ([picker] + list(kids)) if picker is not None else list(kids)


def _link_crosshair(root) -> None:
    """One time cursor, tracked across every panel under *root*.

    A shared x-range means the panels agree on what window they are showing;
    it does not mean the reader can find the same *instant* on two of them.
    Bokeh links a crosshair by having each figure's tool draw the same Span,
    so hovering a bandwidth spike marks that microsecond on the pinned kernel
    timeline and on every other panel at once.

    Solid, opaque and in :data:`viz_palette.CURSOR`, where it used to be a
    dashed #666 at 0.65. Everything about that was working against it. The
    dash cost half its pixels, which is fine for a ceiling the reader locates
    once and then reads against, and wrong for something they are tracking
    across eight stacked panels. Solid also separates it from the reference
    lines, which are dashed throughout this module -- the SM caps dashed #666
    exactly, so the cursor and the ceilings were the same ink at the same
    weight, distinguished only by running the other way.

    Colour rather than weight is what makes it findable, and it took three
    goes. Near-black was the obvious choice and the wrong one: NEUTRAL_SERIES
    is near-black, so on any panel carrying a raw measured trace the cursor
    was drawn in the trace's own colour. A magenta no scale in the palette
    uses fixed that (see CURSOR) and was still not enough on its own, because
    distance from every *other* colour is not the same as contrast against
    the *particular* colour it happens to be crossing -- over the PDSCH fill
    on the attribution panels it was warm-on-warm at much the same lightness,
    and washed out.

    No single colour survives that test. These panels stack saturated fills
    across the whole hue circle, so whatever the cursor is, some band is
    close to it. The way out is not to depend on the background: a white
    halo under the stroke carries its own contrast, and the pair reads
    against a red fill exactly as it does against white paper.

    Drawn as two linked crosshairs because a tool takes one overlay. The
    halo is added first and that is load-bearing -- CrosshairToolView
    contributes its span via ``[...super.overlays, ...this._spans]``, so
    overlays paint in the order their tools were added, and reversing these
    two would paint the halo over the cursor and hide it.
    """
    figs = _iter_figures(root)
    if len(figs) < 2:
        return
    halo = Span(dimension='height', line_color='#ffffff',
                line_width=5.0, line_alpha=0.85)
    cursor = Span(dimension='height', line_color=_CURSOR,
                  line_width=2.0, line_alpha=1.0)
    for f in figs:
        f.add_tools(CrosshairTool(overlay=halo))
        f.add_tools(CrosshairTool(overlay=cursor))


def _kernel_ribbon(src, n_lanes: int, lane_labels: Optional[Dict[int, str]],
                   shared_x, frame_w: int, note: str,
                   grid: Optional[Dict[str, Any]] = None):
    """A compact kernel timeline, for docking above the panels.

    Shares the full timeline's source and x-range, at a height that still
    leaves a functional-unit panel on screen underneath it. Lane names are
    dropped once there are more lanes than fit as labels -- in that case the
    colours still carry the channel, and the full timeline a tab away still
    has the names.
    """
    from bokeh.models import Range1d
    tools, xwheel = _ts_tools()
    p = figure(height=min(150, max(68, 15 * n_lanes + 38)), frame_width=frame_w,
               x_range=shared_x, y_range=Range1d(0.4, n_lanes + 0.6),
               tools=tools, toolbar_location=None)
    p.toolbar.active_scroll = xwheel
    bars = p.hbar(y='y', left='t0', right='t1', height=0.82, color='color',
                  line_color=None, alpha='alpha', hatch_pattern='hatch',
                  hatch_color='#ffffff', hatch_alpha=0.5, hatch_weight=1.0,
                  hatch_scale=7, source=src)
    # Full lane height, not the breadth-scaled height the big panel uses: this
    # copy is 15 px per lane, where three-quarters of the difference between a
    # 1-CTA bar and a full-grid one is under two pixels and the only thing it
    # buys is bars too thin to see in the one place they have to stay findable.
    _slot_lines(p, grid)
    p.ygrid.grid_line_color = None
    p.min_border_top = 2
    p.min_border_bottom = 2
    if lane_labels and n_lanes <= 9:
        p.yaxis.ticker = sorted(lane_labels)
        p.yaxis.major_label_overrides = dict(lane_labels)
        p.yaxis.major_label_text_font_size = '8pt'
    else:
        p.yaxis.visible = False
    p.add_tools(HoverTool(tooltips=_KT_TOOLTIPS, renderers=[bars]))
    return column(Div(text=note, width=_TS_W), p)


def _metric_selector(built: List[Any], label: str):
    """One panel at a time out of a set that differs only in its metric.

    Sixteen attribution small multiples is six thousand pixels of identically
    shaped plot, and it is the reason nothing else could be on screen beside
    them. Every panel is still in the document -- hidden rather than dropped,
    so none has to be rebuilt client side and none of their stats, legends or
    cross-validation lines are recomputed here.
    """
    names = [n for n, _ in built]
    panels = [p for _, p in built]
    for i, p in enumerate(panels):
        p.visible = i == 0
    sel = Select(value=names[0], options=names, width=560)
    sel.js_on_change('value', CustomJS(
        args=dict(panels=panels, names=names), code="""
        const i = names.indexOf(cb_obj.value);
        for (let k = 0; k < panels.length; k++) { panels[k].visible = (k === i); }
    """))
    ctl = Div(text=f"<b style='font-size:12px'>{label}:</b>",
              styles={'margin': '8px 8px 0 0'})
    return column(row(ctl, sel), *panels)


def _unit_short(name: Any) -> str:
    """A functional unit's name without its metric-kind suffix."""
    return str(name or '').split(' [')[0].strip()


def _unit_list(series: List[Dict[str, Any]]) -> str:
    """The units actually plotted, named.

    The captions used to enumerate a fixed list. That list was written against
    a discrete part, which carries all fourteen memory subsystems; a
    unified-memory part resolves seven of them, and the caption went on naming
    DRAM read/write, SysL2 and PCIe on a panel that had no such lines -- so the
    reader was told to look for units the hardware never exposed, which reads
    as missing data rather than as an absent counter.
    """
    names = [_unit_short(s.get('name', s.get('key', ''))) for s in series]
    return ', '.join(n for n in names if n)


def _add_stat_lines(p, values: Optional[List[Any]], unit: str = '%',
                    name: str = '') -> None:
    """Draw the peak / P99 / mean rules on a time-series figure.

    Labels are staggered across the plot width rather than stacked at one
    edge, because on a flat series the three values sit close together and
    three labels at the same x would overprint.

    Marks that coincide are drawn once. A series pinned at its ceiling, or
    flat at zero, has one line to draw and three would just be three names
    for it.
    """
    st = _series_stats(values)
    if st is None or st['max'] <= 0.0:
        return
    from bokeh.models import Span, Label
    fmt = _stat_fmt(st)
    prefix = f'{name} ' if name else ''
    # Group the marks that round to the same drawn position, keeping the order
    # in STAT_MARKS so the label reads "peak/P99" and not "P99/peak".
    seen: Dict[str, List[Any]] = {}
    for label, _key, color, dash in _STAT_MARKS:
        seen.setdefault(format(st[label], fmt), []).append((label, color, dash))
    # A rule near the top of the axis (a series pinned at its ceiling, or a
    # panel whose y-range is clamped to 100%) would have its label sit above
    # the frame and be clipped, so those labels hang below their line.
    top = getattr(p.y_range, 'end', None)
    for i, (shown, group) in enumerate(seen.items()):
        label = '/'.join(g[0] for g in group)
        _, color, dash = group[0]
        y = st[group[0][0]]
        high = isinstance(top, (int, float)) and y > 0.93 * top
        p.add_layout(Span(location=y, dimension='width', line_color=color,
                          line_dash=dash, line_width=1, line_alpha=0.85))
        p.add_layout(Label(
            x=6 + 150 * i, y=y, x_units='screen', y_units='data',
            text=f'{prefix}{label} {shown}{unit}',
            text_font_size='8pt', text_color=color,
            y_offset=-11 if high else 2,
            background_fill_color='white', background_fill_alpha=0.6))


#: A panel with up to twenty lines gets the numbers per series in its legend
#: and hover; sixty horizontal rules would bury the data it exists to show.
_STAT_LEGEND_INLINE = (
    " <b>Per-series numbers:</b> each legend entry carries that series' "
    "<i>peak / P99 / average</i> over the plotted window; the emphasized "
    "series also has them drawn as rules."
)


def _sm_alloc_table(report: Dict[str, Any], at: Any) -> Optional['Div']:
    """Per-channel allocation-aware compute (SM) headroom table for the load
    point *at* -- the block whose identity selects it, e.g. the timeseries
    block -- from its NCU ``sm_allocation`` block. Returns None when no
    MPS/green SM-allocation analysis is present.

    Matched on the whole load-point identity rather than the cell count: a run
    with one cell at every point would otherwise take the first point that had
    an allocation block, whichever pattern it belonged to.
    """
    want = L.load_point_key(*L.load_point_coords(at))
    lp = None
    for r in report.get('load_points', []):
        if (L.load_point_key(*L.load_point_coords(r)) == want
                and (r.get('sm_allocation') or {}).get('available')):
                lp = r
                break
    if lp is None:
        return
    sa = lp['sm_allocation']
    total = sa.get('total_sms')
    binding = sa.get('binding_channel')
    method = sa.get('attribution', 'name')
    method_txt = 'CUDA context (each channel\'s graph = its own sub-context)' if method == 'context' else 'kernel-name fingerprint'
    per_channel = sa.get('per_channel', {}) or {}
    # headroom_alloc is the one derived column in this table, so it is
    # absent from a measurement document and the column is dropped rather
    # than printed empty. Formatting it unconditionally used to raise
    # TypeError on None, which also made this table fragile on any report
    # where the per-channel headroom had not been computed.
    show_hr = any(d.get('headroom_alloc') is not None
                  for d in per_channel.values())

    def _pctf(v: Any, scale: float = 1.0, dec: int = 0) -> str:
        f = _num(v)
        return f'{f * scale:.{dec}f}%' if f is not None else '-'

    rows = []
    for ch, d in sorted(per_channel.items(),
                        key=lambda kv: kv[1].get('headroom_alloc', 1.0)
                        if kv[1].get('headroom_alloc') is not None
                        else kv[1].get('sm_sol_alloc_wmean', 0.0)):
        mark = ' ◀ binding' if ch == binding else ''
        disp = 'other (unattributed)' if ch == 'other' else ch
        alloc = d.get('alloc_sms')
        hr_cell = (f"<td style='padding:2px 10px;text-align:right'>"
                   f"{_pctf(d.get('headroom_alloc'), 100)}</td>"
                   if show_hr else '')
        rows.append(f'<tr><td style=\'padding:2px 10px\'><b>{disp}</b>{mark}</td><td style=\'padding:2px 10px;text-align:right\'>{alloc}/{total} ({_pctf(d.get("cap_frac"), 100)})</td><td style=\'padding:2px 10px;text-align:right\'>{_pctf(d.get("sm_sol_devicewide_wmean"))}</td><td style=\'padding:2px 10px;text-align:right\'><b>{_pctf(d.get("sm_sol_alloc_wmean"))}</b></td>{hr_cell}</tr>')
    hr_hdr = ("<th style='padding:2px 10px'>headroom</th>" if show_hr else '')
    heading = ('Per-channel compute (SM) headroom — MPS SM-allocation aware'
               if show_hr else
               'Per-channel compute (SM) utilization — MPS SM-allocation aware')
    hr_blurb = (' Headroom = 1 − (SM SOL on allocated SMs). The binding '
                'channel sets the allocation-aware resource headroom '
                '(replaces the device-wide SM term).' if show_hr else '')
    html = TABLE_CSS + f'<h4 style=\'margin:10px 0 4px\'>{heading}</h4><p style=\'margin:2px 0;color:#666;font-size:12px\'>Each channel\'s per-kernel NCU <code>sm__throughput</code> (duration-weighted) shown device-wide vs rescaled to its <b>allocated</b> SMs.{hr_blurb} Kernel→channel attribution: <b>{method_txt}</b>. <i>other (unattributed)</i> = kernels in a context with no channel fingerprint; treated as uncapped.</p><table style=\'border-collapse:collapse;font-size:13px\'><tr style=\'border-bottom:1px solid #ccc\'><th style=\'padding:2px 10px;text-align:left\'>channel</th><th style=\'padding:2px 10px\'>SM alloc</th><th style=\'padding:2px 10px\'>SM SOL (device-wide)</th><th style=\'padding:2px 10px\'>SM SOL (of alloc)</th>{hr_hdr}</tr>' + ''.join(rows) + '</table>'
    return Div(text=html, width=_TS_W)
def _dram_is_c2c_proxy(report: Optional[Dict[str, Any]]) -> bool:
    """True when the DRAM rows came from the C2C link, not a ``dram__`` counter.

    Set by the analyzer on DGX Spark / N1X (chip GB20B), which exposes no DRAM
    counter at all, so its "DRAM" rows are really
    ``ctc__{rx,tx}_bytes_data_user``. A discrete part (GB203, RTX 5080) reads
    ``dram__sectors_op_*`` and has no C2C link in the path at all, so naming
    its trace "C2C" would be wrong rather than merely imprecise -- hence every
    label and caption below is chosen from this flag. Mirrors the deck's helper
    of the same name; see docs/methodology_measurement.md 4.1 for why the proxy is a lower bound.
    """
    return any(lp.get('dram_is_c2c_proxy')
               for lp in ((report or {}).get('load_points') or []))


def _c2c_skipped(report: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The capture's record of leaving the C2C rows out, if it left them out.

    Only ever set on a part with no ``dram__`` counter, so its presence is
    also the statement that the missing read/write split is a tooling gap
    and not a property of the workload.
    """
    rec = ((report or {}).get('config') or {}).get('dram_c2c')
    return rec if isinstance(rec, dict) and not rec.get('collected') else None


def _c2c_skip_note(skipped: Dict[str, Any], width: int):
    """Why this tab has one bandwidth trace instead of three."""
    need = skipped.get('nsys_required', '2026.7')
    have = skipped.get('nsys_version', 'unknown')
    mets = ', '.join(skipped.get('metrics') or ['ctc__*'])
    return Div(text=(
        "<div style='border:1px solid #e0c86a;background:#fffbe8;"
        "border-radius:4px;padding:8px 12px;margin:4px 0;font-size:12px;"
        "color:#5a4600'><b style='color:#7a5c00'>No direct DRAM "
        "read/write on this capture.</b> This GPU has no memory controller "
        "of its own to meter, so the read and write rows come from the "
        f"chip-to-chip link (<code>{mets}</code>). Those counters need "
        f"<b>Nsight Systems {need} or newer</b>; the capture ran on "
        f"<b>{have}</b>, where they are accepted and return nothing, so they "
        "were left out of the pass configs rather than collected empty. "
        "The bandwidth shown below is the independent L2 lookup-miss "
        "estimate, which is measured, aggregate-only, and has different "
        f"blind spots. Install nsys {need}+ and re-capture for the split."
        "</div>"), width=width)


def _split_confidence_note(sc: Optional[Dict[str, Any]], kind: str,
                           share_ok: Optional[float]=None,
                           share_low: Optional[float]=None) -> str:
    """One sentence on how much of this direction's split was unambiguous.

    Empty for reports without the field, so older reports render as before.
    The share is always stated; it is qualified only against the
    ``split_share_ok`` / ``split_share_low`` reference lines, and only when
    the document carries both.
    """
    share = ((sc or {}).get(kind) or {}).get('single_channel_share')
    if share is None:
        return ''
    lead = (f' <b>Split confidence:</b> {100.0 * share:.0f}% of these bytes fell in '
            f'windows where only one channel\'s kernels ran, so needed no split')
    if share_ok is None or share_low is None or share >= share_ok:
        return lead + '.'
    if share >= share_low:
        return lead + '; the rest were shared by time, so per-channel shares are approximate.'
    return (lead + '; the split is dominated by concurrency, so treat per-channel '
            'shares as indicative only.')


def _dram_panels(ts: Dict[str, Any], lp_tag: Any, shared_x: Any, frame_w: int, peak_gbps: Optional[float]=None, c2c_proxy: bool=False, c2c_skipped: Optional[Dict[str, Any]]=None, split_lines: Tuple[Optional[float], Optional[float]]=(None, None)) -> List[Any]:
    """DRAM bandwidth panels (GB/s), slot-aligned to the shared time axis.

    Opens with the per-direction detail -- the DRAM rows alone, since L2-miss
    has no read/write split on this hardware -- as either the per-channel
    share-attributed read/write pair or, when there is no attribution, the raw
    nsys read and write traces. *c2c_proxy* says which counter the DRAM rows
    actually came from (see ``_dram_is_c2c_proxy``) and picks the name they are
    given throughout: the C2C link on GB20B, a real ``dram__`` counter anywhere
    else.

    The R+W total from both independent sources on one axis closes the tab,
    below the detail it summarizes: it is the cross-check you read after the
    per-direction traces, not the way into them. It draws whenever *either*
    source resolved, which is what keeps a part that exposes only one of them
    from showing an empty tab. The theoretical DRAM peak is described in each
    caption rather than drawn on the plot. Returns the bokeh column panels to
    append (empty when no DRAM data at all)."""
    from bokeh.models import Range1d
    out = []
    total = None
    peak = _num(peak_gbps)
    chip = str(ts.get('chip') or '').strip()
    if c2c_skipped:
        out.append(_c2c_skip_note(c2c_skipped, frame_w))
    # The ceiling note used to be one fixed paragraph ending in GB203's 256-bit
    # GDDR arithmetic, drawn on every part. On a C2C-proxy device there is no
    # memory bus to apply that formula to and no DRAM controller being metered,
    # so the worked example was not merely irrelevant there, it described
    # different hardware.
    if c2c_proxy:
        peak_note = (f" <b>Ceiling:</b> these rows meter the chip-to-chip link"
                     f"{' on ' + chip if chip else ''}, not a memory controller, "
                     f"so the limit that applies is the link rate rather than a "
                     f"memory-bus figure.")
    else:
        peak_note = (' <b>Read and write have separate ceilings</b>, not a shared '
                     'budget: peak per direction = bus width [bits] × data rate '
                     '[Gb/s per pin] / 8.')
    if peak and peak > 0:
        # Stated without a direction: whether the configured figure is
        # per-direction or aggregate depends on how it was configured, and on a
        # unified-memory part it is the aggregate.
        peak_note += f' Configured peak for this device: ≈{peak:.0f} GB/s.'
    #: How the measured bytes were counted, for the captions below. The two
    #: per-direction panels said "sectors×32 on Blackwell" unconditionally,
    #: which contradicted this same function's own description of the C2C
    #: counter fifty lines down.
    bytes_from = ('C2C user bytes' if c2c_proxy else 'sectors × 32 B')
    #: What the per-direction panels call their rows. The totals panel below
    #: already switched on ``src_label``; these two did not, so a GB20B
    #: dashboard titled them "DRAM read bandwidth" with the C2C qualification
    #: only in the caption underneath -- which is the one place a reader
    #: skimming titles, or exporting a single panel as an image, does not
    #: look. nsys names the counter row ``DRAM Read Bandwidth (C2C)``, so the
    #: qualifier is the vendor's own rather than one invented here. "proxy"
    #: is added in the title, where there is room to say that the link is
    #: standing in for a memory controller; the axis keeps the short form.
    proxy_tag = ' (C2C proxy)' if c2c_proxy else ''
    axis_tag = 'DRAM (C2C)' if c2c_proxy else 'DRAM'
    pc = ts.get('dram_per_channel')
    raw = ts.get('dram_raw')
    cons = ts.get('dram_conservation') or {}
    def _cons_pct(a: float, b: float) -> str:
        if b:
            return f'{100.0 * a / b:.0f}%'
        return '-'
    # The two independent DRAM estimates on one axis, before the per-direction
    # detail below. Both are totals: the measured rows are summed over
    # read+write so they compare like-for-like against L2-miss, which has no
    # direction split to give. Drawn whenever *either* source is present, so a
    # part that exposes only one still gets a bandwidth trace instead of a
    # blank tab.
    src_name = 'C2C' if c2c_proxy else 'DRAM counters'
    src_label = 'C2C read+write' if c2c_proxy else 'DRAM read+write'
    src_counter = ('<code>ctc__{rx,tx}_bytes_data_user</code> — bytes crossing the '
                   'chip-to-chip link to memory, which is all GB20B offers: it has no '
                   'DRAM counter at all, so this is a <b>lower bound</b> on DRAM traffic'
                   if c2c_proxy else
                   '<code>dram__sectors_op_{read,write}</code> × 32 B — the memory '
                   'controller\'s own count of traffic to and from DRAM')
    l2m = ts.get('dram_l2miss_raw') or {}
    meas_t = (raw or {}).get('t_us') or []
    meas_r = (raw or {}).get('r_gbs') or []
    meas_w = (raw or {}).get('w_gbs') or []
    meas_v = [a + b for a, b in zip(meas_r, meas_w)] if (meas_r and meas_w) else []
    l2_t = l2m.get('t_us') or []
    l2_v = l2m.get('gbs') or []
    have_meas = bool(meas_t and meas_v)
    have_l2 = bool(l2_t and l2_v)
    if have_meas or have_l2:
        tools, xw = _ts_tools()
        # 'proxy' when every source on the panel is one. C2C counts bytes
        # crossing the link and L2-miss counts sectors leaving L2; neither is
        # the memory controller's own tally, and on a C2C part there is no
        # such tally to be had. dram__sectors_op_* is that tally, so a panel
        # carrying it is a measurement, and qualifying it would undersell it
        # -- the word has to distinguish the two cases to be worth printing.
        is_proxy = c2c_proxy or not have_meas
        p = figure(height=320, frame_width=frame_w, x_range=shared_x,
                   title=('DRAM total bandwidth'
                          + (' proxy' if is_proxy else '')
                          + ' — '
                          + (f'{src_name} vs L2-miss' if have_meas and have_l2 else
                             f'{src_name} only' if have_meas else 'L2-miss only')
                          + f' @ {lp_tag}'),
                   x_axis_label='time [µs]', y_axis_label='DRAM R+W [GB/s]',
                   tools=tools, toolbar_location='above')
        p.toolbar.active_scroll = xw
        items = []
        obs = 1.0
        if have_meas:
            msrc = ColumnDataSource(dict(t=meas_t, v=meas_v))
            ln = p.line('t', 'v', source=msrc, line_color='#111', line_width=1.5)
            items.append(LegendItem(label=src_label + _stats_tag(meas_v, ' GB/s'),
                                    renderers=[ln]))
            p.add_tools(HoverTool(tooltips=[('time [µs]', '@t{0.0}'),
                                            (f'{src_name} R+W [GB/s]', '@v{0.0}')],
                                  mode='vline', renderers=[ln]))
            obs = max(obs, max(meas_v))
        if have_l2:
            lsrc = ColumnDataSource(dict(t=l2_t, v=l2_v))
            ln2 = p.line('t', 'v', source=lsrc, line_color=_C10[1], line_width=1.5)
            items.append(LegendItem(label='L2 miss sectors (R+W)' + _stats_tag(l2_v, ' GB/s'),
                                    renderers=[ln2]))
            p.add_tools(HoverTool(tooltips=[('time [µs]', '@t{0.0}'), ('L2-miss [GB/s]', '@v{0.0}')],
                                  mode='vline', renderers=[ln2]))
            obs = max(obs, max(l2_v))
        p.y_range = Range1d(0, obs * 1.15)
        p.add_layout(Legend(items=items, location='center',
                            label_text_font_size='9pt', click_policy='hide'), 'right')
        # Only name the measured source when there actually is one. The proxy
        # flag is derived from the metric names that resolved, so a capture
        # where the DRAM rows resolved to nothing reads as "not a proxy" --
        # true, but not grounds for calling its absent trace a dram__ counter.
        if have_meas:
            lead = ('Two independent estimates of the same DRAM traffic, each summed over '
                    f'read+write. <b>{src_name}</b> is ' + src_counter + '. ')
        else:
            lead = 'The one DRAM traffic estimate this capture carries. '
        split_note = ('which is why this panel is R+W and the per-direction panels above '
                      f'are the {src_name} rows alone'
                      if have_meas else
                      'which is why this panel is R+W')
        if not have_meas:
            gap = (' <b>No measured DRAM read/write trace here</b> — no DRAM read/write '
                   'series resolved from this capture at all, so L2-miss is the only DRAM '
                   'bandwidth available. Nothing resolved means nothing records which '
                   'counter would have supplied it, so the panel does not name one.')
        elif not have_l2:
            gap = (' <b>No L2-miss trace in this document</b> — no '
                   '<code>L2 Miss Sectors [GB/s]</code> series was resolved, so the '
                   f'{src_name} estimate stands alone.')
        else:
            gap = (' Expect the two to <b>track in shape but not in level</b>: they meter '
                   'different points in the path, and traffic that misses L2 is not always '
                   'traffic that reaches memory. A divergence in <i>shape</i> is the '
                   'signal worth chasing; a constant offset is not.')
        _sum = (f'Two independent estimates of the same DRAM traffic: {src_name} '
                f'vs L2-miss' if have_meas and have_l2 else
                f'DRAM traffic from {src_name}' if have_meas else
                'DRAM traffic from L2-miss, the only source in this capture')
        sub = describe(_sum, lead +
                       '<b>L2-miss</b> is '
                       '<code>lts__t_sectors_lookup_miss_realtime</code> × 32 B — the L2→memory '
                       'demand, counted inside the GPU and so independent of the measured DRAM '
                       'rows; where a capture carries both, each is a check on the other. '
                       'L2-miss is aggregate only: the direction split is NCU-only'
                       + (f' on {chip}' if chip else ' on this part') + ', '
                       + split_note +
                       '. Which sources a capture has depends on its metric config as much as '
                       'on the part, so a missing trace is not a claim about the hardware.'
                       + gap + peak_note + _STAT_LEGEND_INLINE, width=_TS_W)
        total = column(sub, p)
    if pc and pc.get('t_us') and pc.get('channels'):
        t = pc['t_us']
        chans = pc['channels']
        raw_t = (raw or {}).get('t_us') or []
        for kind, src_map_key, raw_key, raw_mb_key, attr_mb_key in [('read', 'in_gbs', 'r_gbs', 'raw_read_mb', 'attr_read_mb'), ('write', 'out_gbs', 'w_gbs', 'raw_write_mb', 'attr_write_mb')]:
            src_map = pc.get(src_map_key) or {}
            totals = [0.0] * len(t)
            for ch in chans:
                arr = src_map.get(ch) or [0.0] * len(t)
                for i in range(len(t)):
                    totals[i] += arr[i]
            raw_v = (raw or {}).get(raw_key) or []
            obs = max([max(totals) if totals else 0.0, max(raw_v) if raw_v else 0.0, 1.0])
            tools, xw = _ts_tools()
            p = figure(height=360, frame_width=frame_w, x_range=shared_x, title=f'DRAM {kind} bandwidth{proxy_tag} — per channel (share-attributed) vs raw nsys measured @ {lp_tag}', x_axis_label='time [µs]', y_axis_label=f'{axis_tag} {kind} [GB/s]', tools=tools, toolbar_location='above')
            p.toolbar.active_scroll = xw
            base = [0.0] * len(t)
            items = []
            for ch in chans:
                color = _CHANNEL_COLORS.get(ch, '#888')
                arr = src_map.get(ch) or [0.0] * len(t)
                top = [b + a for b, a in zip(base, arr)]
                cds = ColumnDataSource(dict(t=t, lo=list(base), hi=top, v=arr, lbl=[f'{ch} {kind}'] * len(t)))
                rend = p.varea(x='t', y1='lo', y2='hi', source=cds, fill_color=color, fill_alpha=0.8)
                items.append(LegendItem(label=ch, renderers=[rend]))
                p.add_tools(HoverTool(tooltips=[('band', '@lbl'), ('time [µs]', '@t{0.0}'), ('GB/s', '@v{0.0}')], renderers=[rend], mode='vline'))
                base = top
            if raw_t and raw_v:
                    rsrc = ColumnDataSource(dict(t=raw_t, v=raw_v))
                    ln = p.line('t', 'v', source=rsrc, line_color='#111', line_width=1.6)
                    items.append(LegendItem(
                        label='raw nsys measured' + _stats_tag(raw_v, ' GB/s'),
                        renderers=[ln]))
                    p.add_tools(HoverTool(tooltips=[('time [µs]', '@t{0.0}'), (f'measured {kind} [GB/s]', '@v{0.0}')], mode='vline', renderers=[ln]))
            p.y_range = Range1d(0, obs * 1.15 or 1.0)
            if raw_t and raw_v:
                # After the y-range is set, so a mark near the top can tell.
                # The measured line is what the stack is checked against, so
                # its three marks are the ones worth drawing here.
                _add_stat_lines(p, raw_v, unit=' GB/s', name='measured')
            lg = Legend(items=items, location='center', label_text_font_size='8pt', click_policy='hide', spacing=0)
            p.add_layout(lg, 'right')
            cons_txt = ''
            if cons:
                rb = _num(cons.get(raw_mb_key)) or 0.0
                ab = _num(cons.get(attr_mb_key)) or 0.0
                cons_txt = f' <b>Cross-validation</b> (slot integral, attributed vs raw measured): {ab:.0f}/{rb:.0f} MB ({_cons_pct(ab, rb)}).'
            if raw_t and raw_v:
                cons_txt += _STAT_LEGEND
            sub = describe(
                f'Per-channel DRAM {kind}: measured bytes split among the kernels '
                f'that overlap each window, checked against the raw line',
                f'Each <code>GPU_METRICS</code> DRAM {kind} window\'s measured bytes '
                f'({bytes_from}) split among the kernels overlapping it by overlap '
                f'fraction (conservation-respecting), turned into a flat GB/s plateau '
                f'over each kernel\'s lifetime and stacked per channel. The black '
                f'<b>raw nsys measured</b> line is the same traffic at window cadence: '
                f'the stack\'s slot <i>integral</i> equals the measured bytes, but the '
                f'stack is smoother (kernel-lifetime plateaus) and the line spikier '
                f'(per-window), so the two track in area, not sample-by-sample. '
                f'<b>The per-channel split is an estimate</b>: overlapping kernels '
                f'share bytes by time, not by what each moved, and because the L2 is '
                f'write-back a kernel\'s writes can reach DRAM after it ends and be '
                f'counted against whatever runs then (docs/methodology_measurement.md sec 4.3).'
                + _split_confidence_note(ts.get('dram_split_confidence'), kind, *split_lines)
                + cons_txt + peak_note, width=_TS_W)
            out.append(column(sub, p))
    elif raw and raw.get('t_us'):
            t = raw['t_us']
            for kind, key, color in [('read', 'r_gbs', _CHANNEL_COLORS['PRACH']), ('write', 'w_gbs', _C10[3])]:
                v = raw.get(key) or [0.0] * len(t)
                src = ColumnDataSource(dict(t=t, zero=[0.0] * len(t), v=v, top=v))
                tools, xw = _ts_tools()
                obs = max(v) if v else 1.0
                p = figure(height=300, frame_width=frame_w, x_range=shared_x, title=f'DRAM {kind} bandwidth{proxy_tag} — raw nsys GPU_METRICS time-series @ {lp_tag}', x_axis_label='time [µs]', y_axis_label=f'{axis_tag} {kind} [GB/s]', tools=tools, toolbar_location='above')
                p.toolbar.active_scroll = xw
                ar = p.varea(x='t', y1='zero', y2='top', source=src, fill_color=color, fill_alpha=0.6)
                ln = p.line('t', 'v', source=src, line_color=color, line_width=1.3)
                p.y_range = Range1d(0, obs * 1.15 or 1.0)
                lg = Legend(items=[LegendItem(label=f'{axis_tag} {kind}' + _stats_tag(v, ' GB/s'), renderers=[ar])], location='center', label_text_font_size='9pt', click_policy='hide')
                p.add_layout(lg, 'right')
                p.add_tools(HoverTool(tooltips=[('time [µs]', '@t{0.0}'), (f'{kind} [GB/s]', '@v{0.0}')], mode='vline', renderers=[ln]))
                _add_stat_lines(p, v, unit=' GB/s')
                sub = describe(
                    f'DRAM {kind}: delivered bandwidth per sampling window, '
                    f'device-wide',
                    f'GPU-wide DRAM {kind} bytes per <code>GPU_METRICS</code> window '
                    f'({bytes_from}) ÷ window duration — the delivered bandwidth '
                    f'profile, with no per-kernel attribution.'
                    + peak_note + _STAT_LEGEND, width=_TS_W)
                out.append(column(sub, p))
    if total is not None:
        out.append(total)
    return out
def _compute_attr_panels(ts: Dict[str, Any], lp_tag: Any, shared_x: Any, frame_w: int, as_selector: bool=False) -> List[Any]:
    """One small-multiple per compute / SM-pipe metric: the device-wide
    intensive ``[Throughput %]`` share-attributed per channel (stacked) with
    the raw measured device-% line overlaid. Grouped into a Compute section
    and an SM-execution-pipe section. Empty list when no attribution data.

    With *as_selector*, each group collapses to one visible panel behind a
    metric dropdown instead of the full stack."""
    from bokeh.models import Range1d
    attr = ts.get('compute_attr') or []
    if not attr:
        return []
    out = []
    def _one(entry: Dict[str, Any]) -> Optional[Any]:
        pc = entry.get('per_channel') or {}
        t = pc.get('t_us') or []
        chans = pc.get('channels') or []
        pct_map = pc.get('pct') or {}
        if not t or not chans:
            return None
        name = entry.get('name', entry.get('key', ''))
        raw = entry.get('raw') or {}
        raw_t = raw.get('t_us') or []
        raw_v = raw.get('pct') or []
        totals = [0.0] * len(t)
        for ch in chans:
            arr = pct_map.get(ch) or [0.0] * len(t)
            for i in range(len(t)):
                totals[i] += arr[i]
        obs = max([max(totals) if totals else 0.0, max(raw_v) if raw_v else 0.0, 1.0])
        tools, xw = _ts_tools()
        p = figure(height=300, frame_width=frame_w, x_range=shared_x, y_range=Range1d(0, min(105.0, obs * 1.15)), title=f'{name} — per channel (share-attributed) vs raw @ {lp_tag}', x_axis_label='time [µs]', y_axis_label='utilization [% of peak]', tools=tools, toolbar_location='above')
        p.toolbar.active_scroll = xw
        base = [0.0] * len(t)
        items = []
        for ch in chans:
            color = _CHANNEL_COLORS.get(ch, '#888')
            arr = pct_map.get(ch) or [0.0] * len(t)
            top = [b + a for b, a in zip(base, arr)]
            cds = ColumnDataSource(dict(t=t, lo=list(base), hi=top, v=arr, lbl=[ch] * len(t)))
            rend = p.varea(x='t', y1='lo', y2='hi', source=cds, fill_color=color, fill_alpha=0.8)
            items.append(LegendItem(label=ch, renderers=[rend]))
            p.add_tools(HoverTool(tooltips=[('channel', '@lbl'), ('time [µs]', '@t{0.0}'), ('% of peak', '@v{0.0}')], renderers=[rend], mode='vline'))
            base = top
        if raw_t and raw_v:
                rsrc = ColumnDataSource(dict(t=raw_t, v=raw_v))
                ln = p.line('t', 'v', source=rsrc, line_color='#111', line_width=1.6)
                items.append(LegendItem(
                    label='raw device % (measured)' + _stats_tag(raw_v),
                    renderers=[ln]))
                p.add_tools(HoverTool(tooltips=[('time [µs]', '@t{0.0}'), ('measured % of peak', '@v{0.0}')], mode='vline', renderers=[ln]))
                _add_stat_lines(p, raw_v, name='measured')
        lg = Legend(items=items, location='center', label_text_font_size='8pt', click_policy='hide', spacing=0)
        p.add_layout(lg, 'right')
        cons = entry.get('conservation') or {}
        cons_txt = ''
        ra = _num(cons.get('raw_active_us'))
        aa = _num(cons.get('attr_active_us'))
        if ra and ra > 0 and (aa is not None):
                    cons_txt = f' <b>Cross-validation</b> (slot integral, attributed vs raw engine-active time): {aa:.0f}/{ra:.0f} µs ({100.0 * aa / ra:.0f}%).'
        sub = describe(
            f'{name} — how this metric is split across channels',
            f'<b>{name}</b>: the device-wide throughput % is integrated into '
            f'engine-active time, split among overlapping kernels by overlap '
            f'fraction, and re-expressed as a flat %-plateau over each kernel\'s '
            f'life, stacked per channel. The black line is the raw measured '
            f'device %% — the stack sums back to it in slot integral (smoother '
            f'stack, spikier line, as with DRAM).'
            + cons_txt + (_STAT_LEGEND if raw_t and raw_v else ''), width=_TS_W)
        return column(sub, p)
    for group, header, short in [
            ('compute', 'Compute functional units — per-channel attribution',
             'Compute units'),
            ('pipe', 'SM execution pipes — per-channel attribution (pass-5/6)',
             'SM execution pipes')]:
        grp = [e for e in attr if e.get('group') == group]
        built = [(str(e.get('name', e.get('key', ''))), pp)
                 for e, pp in ((e, _one(e)) for e in grp) if pp is not None]
        if not built:
            continue
        out.append(Div(text=f'<h3 style=\'margin:14px 0 2px\'>{header}</h3>',
                       width=_TS_W))
        out.append(describe(
            'How a device-wide metric is attributed to a channel',
            'Each panel attributes one device-wide compute metric to the '
            'channels by kernel overlap, mirroring the DRAM read/write panels. '
            'Intensive %% are integrated to engine-active time so the '
            'per-channel stack is conserved.', width=_TS_W))
        if as_selector:
            # Named for the group, not for whichever metric the dropdown is
            # currently showing -- the show/hide control labels itself off the
            # first figure, and here that changes as the reader picks.
            sel = _metric_selector(built, 'Metric')
            sel.name = short
            out.append(sel)
        else:
            out.extend(pp for _name, pp in built)
    return out
#: Fill for the D / S / U slot-role band under the kernel timeline. Downlink
#: and uplink are the two the reader is separating, so they are the two that
#: differ in hue; a special slot is neither and is drawn neutral.
_SLOT_ROLE_COLORS = {'D': '#0f766e', 'U': '#6a3d9a', 'S': '#6b7280',
                     None: '#9ca3af'}

#: Hatch for a pacing/offload wait bar. A wait is not a faint kernel -- it is
#: a different kind of thing -- and dimming one to 18% alpha said "unimportant
#: kernel" where the truth is "no kernel at all, the channel is being held".
#: That reading matters most on an offload path, where a channel launches one
#: of these and no compute: a lane that merely looked faint reads as a free
#: channel rather than a relocated one.
_WAIT_HATCH = '/'


def _ts_deadlines(report: Dict[str, Any], ts: Dict[str, Any],
                  kernels: List[Dict[str, Any]]) -> Dict[str, Any]:
    """The timeseries load point's per-channel budgets, for reports lacking them.

    The same reconstruction argument as the slot grid: a report written before
    the analyzer attached this block still carries the sweep row it was
    derived from, so the overlay is rebuilt rather than withheld from every
    report already on disk. The load point is matched on its whole identity --
    cells *and* pattern -- because a sweep that holds cells fixed and varies
    the TDD pattern would otherwise take whichever row came first.
    """
    want = L.load_point_key(*L.load_point_coords(ts))
    for r in report.get('load_points') or []:
        if L.load_point_key(*L.load_point_coords(r)) != want:
            continue
        detail = (r.get('deadline_detail') or {}).get('channels') or {}
        return SG.map_deadlines(
            {str(k.get('channel')) for k in kernels if k.get('channel')},
            detail)
    return {}


def _shape_str(k: Dict[str, Any]) -> str:
    """``256 thr · 40 reg · 2.1 KB smem``, with whichever parts were captured."""
    bits = []
    if k.get('threads'):
        bits.append(f"{int(k['threads'])} thr")
    if k.get('regs_per_thread'):
        bits.append(f"{int(k['regs_per_thread'])} reg")
    smem = k.get('shmem_bytes')
    if smem:
        bits.append(f'{int(smem) / 1024:.1f} KB smem')
    return ' · '.join(bits) or '—'


def _fill_str(k: Dict[str, Any]) -> str:
    """SM fill and what capped it, phrased as the shortfall's cause."""
    occ = k.get('occupancy') or {}
    fill = _num(occ.get('fill'))
    if fill is None:
        return '—'
    cap = occ.get('cta_per_sm')
    sup = _num(occ.get('cta_per_sm_supplied'))
    lim = _LIMITER_LABEL.get(occ.get('limiter'), occ.get('limiter') or '?')
    detail = (f'{sup:.1f} of {cap} CTA/SM, capped by {lim}'
              if sup is not None and cap else f'capped by {lim}')
    return f'{fill * 100:.0f}% ({detail})'


def _kernel_cols(kernels: List[Dict[str, Any]],
                 grid: Optional[Dict[str, Any]]) -> Dict[str, List[Any]]:
    """The columns the timeline needs beyond position, colour and name.

    Bar **height** is scaled by SM breadth, so how much of the machine a
    launch could occupy is carried by the axis that was previously constant.
    A flat timeline answers "was this channel running" and is read as if it
    answered "was the GPU busy with this channel", which is the same mistake
    a busy-% would make: a one-CTA kernel and a full-grid one drew identical
    bars. Height is ``0.25 + 0.75 × breadth`` of the full lane rather than
    breadth outright, because a bar proportional to a 1/84 breadth is a third
    of a pixel and a kernel that cannot be seen cannot be hovered either. So
    it is monotone in breadth and honest in ordering, while not claiming to
    be read as a ratio; the number is in the hover.

    Kernels with no geometry get full height, which is the pre-existing
    drawing rather than a claim of full breadth -- and the caption names the
    capture as geometry-less so the whole panel is read that way, instead of
    the reader having to notice that every bar happens to be the same height.
    """
    n = len(kernels)
    role = [str(k.get('role') or SG.kernel_role(k.get('name')))
            for k in kernels]
    breadth = [_num(k.get('breadth')) for k in kernels]
    ctas = [k.get('ctas') for k in kernels]
    height = [0.7 * (0.25 + 0.75 * b) if b is not None else 0.7
              for b in breadth]
    hatch = [_WAIT_HATCH if r in ('wait', 'fence') else ' ' for r in role]
    slot: List[Any] = [None] * n
    in_slot: List[Any] = [None] * n
    if grid:
        for i, k in enumerate(kernels):
            t0 = _num(k.get('t0_us'))
            if t0 is None:
                continue
            s = SG.slot_of(grid, t0)
            slot[i] = s
            in_slot[i] = t0 - SG.slot_span(grid, s)[0]
    return {
        'role': role,
        'hatch': hatch,
        'h': height,
        'ctas': ['—' if c is None else f'{int(c)}' for c in ctas],
        'breadth': ['—' if b is None else f'{b * 100:.0f}%' for b in breadth],
        'slot': ['—' if s is None else str(SG.slot_number(grid, s)) for s in slot],
        'ota': ['—' if o is None else str(o) for o in SG.ota_kernel_slots(kernels, grid)],
        'in_slot': ['—' if v is None else f'{v:.1f}' for v in in_slot],
        # The launch shape, on the hover rather than in the drawing: it is
        # what a reader reaches for once a bar has already caught their eye,
        # and there is no axis left to spend on it.
        'shape': [_shape_str(k) for k in kernels],
        'fill': [_fill_str(k) for k in kernels],
    }


#: Hover for a kernel bar. Slot index and offset-into-slot are on it because
#: the axis reads in microseconds-from-window-start and every budget the
#: workload is judged against is stated per slot -- without these the reader
#: does the division.
#: The occupancy limiter, in the words a reader of this tab uses. The model
#: names the hardware budget; these name the thing you would change.
_LIMITER_LABEL = {'warps': 'block shape', 'regs': 'registers',
                  'shmem': 'shared mem', 'blocks': 'blocks/SM'}

_KT_TOOLTIPS = [('kernel', '@name'), ('channel', '@channel'),
                ('kind', '@role'),
                ('start [µs]', '@t0{0.0}'), ('dur [µs]', '@dur{0.0}'),
                ('over-the-air slot', '@ota'),
                ('scheduler slot', '@slot'), ('at [µs into slot]', '@in_slot'),
                ('CTAs', '@ctas'), ('SM breadth', '@breadth'),
                ('launch shape', '@shape'), ('SM fill', '@fill')]


def _slot_px(grid: Optional[Dict[str, Any]], frame_w: int) -> float:
    """Pixels one slot gets at the opening zoom, for deciding what fits in it.

    A 50-slot window over 1320 pixels gives each slot 26 px, which holds an
    index and nothing else; a 9-slot window gives 147 and holds the role
    letter and the boundary time as well. Text that does not fit is dropped
    rather than drawn overlapping -- the reader can always zoom, and the
    hover carries every field unconditionally.
    """
    n = int((grid or {}).get('n_slots') or 0)
    return (float(frame_w) / n) if n else 0.0


def _slot_lines(p, grid: Optional[Dict[str, Any]], label: bool = False) -> None:
    """Draw *grid*'s slot boundaries on the time-axis figure *p*.

    Every panel in the tab shares one x-range, so putting the same boundaries
    on all of them costs nothing and makes a spike locatable in slot terms on
    whichever panel the reader happens to be looking at.

    Tagged on the figure so :func:`_slot_lines_all` can sweep the whole tab
    afterwards without double-drawing on the panels that asked for them
    directly -- a second identical dashed line at 45% alpha is a darker line,
    which reads as a distinction that is not there.
    """
    if not grid or 'slot-grid' in (p.tags or []):
        return
    p.tags = list(p.tags or []) + ['slot-grid']
    n = int(grid.get('n_slots') or 0)
    for i in range(n + 1):
        t, _e = SG.slot_span(grid, i)
        p.add_layout(Span(location=t, dimension='height', line_color='#d1436a',
                          line_dash='dashed', line_width=0.9, line_alpha=0.55))
    # The boundary times are worth having on the big panel and only where
    # they fit: at seven characters and 7pt they need roughly 34 px of slot,
    # and past that density they overprint into a red smear.
    if not label or _slot_px(grid, getattr(p, 'frame_width', 0) or 0) < 34.0:
        return
    for i in range(n):
        t, _e = SG.slot_span(grid, i)
        p.add_layout(Label(x=t, y=4, x_offset=3, y_units='screen',
                           text=f'{t:.0f} µs', text_font_size='7pt',
                           text_color='#b4234d'))


def _slot_lines_all(root, grid: Optional[Dict[str, Any]]) -> None:
    """Put the slot boundaries on every panel under *root* that lacks them.

    The same argument as the shared crosshair, made statically: the tab's
    panels agree on a time axis, and the reader's question about any of them
    is "which slot was that in". Done as a sweep at the end rather than at
    each ``figure()`` call so a panel added later gets it for free.
    """
    if not grid:
        return
    for f in _iter_figures(root):
        _slot_lines(f, grid)


def _slot_band(grid: Dict[str, Any], shared_x, frame_w: int):
    """The scheduler-slot index row that goes under the kernel timeline.

    The axis the timeline is drawn on counts microseconds from the start of
    the work window, which is a number the workload has no opinion about. The
    number it does have an opinion about is the slot: budgets, deadlines and
    the TDD pattern are all stated per slot, so the timeline needs the slot
    numbers on it before any of them can be read against it.

    The D/S/U letter is the *nominal* direction from ``tdd_pattern`` and is
    labelled as nominal, because the bench gates work on its own per-slot
    config rather than on the pattern letter -- a run can legitimately process
    downlink in a slot the pattern calls U. Where the roles could not be
    resolved at all the band still carries the indices, which is the half of
    it that never depended on the pattern.
    """
    from bokeh.models import Range1d
    n = int(grid.get('n_slots') or 0)
    if n <= 0:
        return None
    roles = list(grid.get('roles') or [None] * n)
    roles += [None] * (n - len(roles))
    # Index and role letter need about 30 px; the index alone about 16. Below
    # that the band still carries the colour and the hover, which is what it
    # is mainly for -- the numbers are legible again one scroll-wheel in.
    px = _slot_px(grid, frame_w)
    ref = grid.get('reference') or {}
    slot_n = ref.get('ota_slot_n_index')
    pattern = str(ref.get('ota_pattern') or '').upper()
    ota = slot_n is not None and bool(pattern)
    lo, hi, mid, txt, col, idx, oname, orole = [], [], [], [], [], [], [], []
    for i in range(n):
        s, e = SG.slot_span(grid, i)
        k = SG.slot_number(grid, i)
        lo.append(s)
        hi.append(e)
        mid.append(0.5 * (s + e))
        idx.append(k)
        # Over the air, each cell is the air slot and that slot's own type;
        # otherwise it is the scheduler slot and its nominal role.
        o = SG.ota_slot_number(grid, i) if ota else None
        r = pattern[o] if o is not None and o < len(pattern) else roles[i]
        num = k if o is None else o
        label = f'{num} ({r})' if r else str(num)
        txt.append(label if px >= 8.0 * len(label) else '')
        col.append(_SLOT_ROLE_COLORS.get(r, _SLOT_ROLE_COLORS[None]))
        oname.append('' if o is None else
                     (f'Slot {o} (N)' if o == int(slot_n) else f'Slot {o}'))
        orole.append(r or 'not labelled')
    src = ColumnDataSource(dict(
        lo=lo, hi=hi, mid=mid, t=txt, c=col, idx=idx, oname=oname,
        # Separate from the drawn text, which is blanked when the slot is too
        # narrow to hold it. The hover has no such constraint and should not
        # inherit one.
        role=orole))
    tools, xwheel = _ts_tools()
    p = figure(height=76 if ota else 64, frame_width=frame_w, x_range=shared_x,
               y_range=Range1d(0, 1), tools=tools, toolbar_location=None,
               min_border_top=0, min_border_bottom=0)
    p.toolbar.active_scroll = xwheel
    s_bot, s_top = (0.08, 0.74) if ota else (0.12, 0.88)
    r = p.quad(left='lo', right='hi', bottom=s_bot, top=s_top, source=src,
               fill_color='c', fill_alpha=0.85, line_color='#fff',
               line_width=1)
    p.add_layout(LabelSet(x='mid', y=0.5 * (s_bot + s_top), text='t', source=src,
                          text_font_size='8pt', text_color='#fff',
                          text_align='center', text_baseline='middle'))
    if ota:
        p.add_layout(Label(x=4, y=0.78, x_units='screen', text='Over-The-Air timeline',
                           text_font_size='7pt', text_font_style='bold',
                           text_color='#7a2e3a', text_baseline='bottom'))
        tips = [('over-the-air slot', '@oname'), ('slot type', '@role'),
                ('scheduler slot', '@idx')]
    else:
        tips = [('scheduler slot', '@idx'), ('nominal role', '@role')]
    tips += [('opens [µs]', '@lo{0.0}'), ('closes [µs]', '@hi{0.0}')]
    p.add_tools(HoverTool(tooltips=tips, renderers=[r]))
    p.xaxis.visible = False
    p.yaxis.visible = False
    p.xgrid.grid_line_color = None
    p.ygrid.grid_line_color = None
    p.outline_line_color = None
    p.tags = ['slot-grid']  # this panel *is* the grid; don't rule it as well
    return p


#: Where the per-slot deadline brackets sit, in lane units above the lane
#: centre, and the extra lane height each further row of them needs so rows
#: stay about 4 px apart.
_BRACKET_Y0 = 0.40
_BRACKET_DY = 0.08
_BRACKET_ROW_PX = 8


def _ota_slot_names(kernels: List[Dict[str, Any]],
                    grid: Optional[Dict[str, Any]]) -> Dict[Tuple[str, int], str]:
    """``(channel, scheduler slot)`` -> the over-the-air slot(s) the channel's
    work starting in that scheduler slot is for, e.g. ``'4'`` or ``'4/5'``.

    Two uplink instances can both start work in one scheduler slot, so the
    name is every slot present rather than one picked. Missing when the grid
    has no over-the-air reference, and the caller then names the scheduler
    slot as before.
    """
    if not grid:
        return {}
    got: Dict[Tuple[str, int], set] = {}
    for k, o in zip(kernels, SG.ota_kernel_slots(kernels, grid)):
        t0 = _num(k.get('t0_us'))
        if o is None or t0 is None:
            continue
        got.setdefault((str(k.get('channel') or 'other'), SG.slot_of(grid, t0)),
                       set()).add(o)
    return {key: '/'.join(str(o) for o in sorted(v)) for key, v in got.items()}


#: Kernel-timeline lanes, top to bottom: downlink, then uplink, then the rest.
_DL_LANES = ('PDSCH', 'PDCCH', 'PDCCH+CSIRS+SSB', 'CSIRS', 'CSI-RS', 'SSB', 'PBCH')
_UL_LANES = ('PUSCH', 'PUCCH', 'PRACH', 'SRS')


def _lane_order(channels: Iterable[str]) -> List[str]:
    """The channels present, downlink lanes first and uplink after, so the two
    directions never interleave; within each, the order above, then any
    channel it does not name in order of first appearance."""
    seen: List[str] = []
    for c in channels:
        if c not in seen:
            seen.append(c)

    def key(c: str) -> Tuple[int, int, int]:
        u = c.upper()
        for group, names in ((0, _DL_LANES), (1, _UL_LANES)):
            if u in names:
                return (group, names.index(u), 0)
        tokens = [t.rstrip('0123456789') for t in re.split(r'[^A-Z0-9-]+', u)]
        if set(tokens) & set(_DL_LANES + ('DLBFW',)):
            return (0, len(_DL_LANES), seen.index(c))
        if set(tokens) & set(_UL_LANES + ('ULBFW',)):
            return (1, len(_UL_LANES), seen.index(c))
        return (2, 0, seen.index(c))
    return sorted(seen, key=key)


def _deadline_overlay(p, grid: Optional[Dict[str, Any]],
                      deadlines: Optional[Dict[str, Any]],
                      lane_of: Optional[Dict[str, int]],
                      roll: Optional[Dict[str, Dict[int, Any]]],
                      names: Optional[Dict[Tuple[str, int], str]] = None
                      ) -> Tuple[List[str], int]:
    """Shade each channel lane's allowed window and rule off its deadline.

    Each window opens at the slot boundary. The red rule is the sweep's
    deadline counted from that boundary, and the amber rule is the tail the
    bench measured.

    Returns the channels an overlay was drawn for, so the caption can name
    them rather than claim a coverage it does not have, and how many rows of
    per-slot brackets the busiest lane needed.

    Drawn only in the slots where the channel actually ran. Repeating it
    across every slot was both noise and a claim: a budget longer than a
    slot repeated in every slot is a run of overlapping bands covering the
    whole panel in green, and each of the ones over an idle slot asserts a
    deadline for work that was never scheduled there.
    """
    if not grid or not deadlines or not lane_of:
        return [], 1
    drawn = []
    rows = []  # (dash, x, lane, channel, value, colour, what it is, slot)
    brackets = []  # (lane, bracket row, slot, start, end, channel)
    slot_word = 'over-the-air slot' if names else 'slot'

    def name_of(ch: str, i: int) -> str:
        return names.get((ch, i), '—') if names else str(SG.slot_number(grid, i))
    for ch, lane in lane_of.items():
        entry = deadlines.get(ch) or {}
        dl = _num(entry.get('deadline_us'))
        active = sorted((roll or {}).get(ch) or {})
        if dl is None or not active:
            continue
        drawn.append(ch)
        # Ambiguous channels get both edges: the tightest budget any of the
        # channel's occurrences carries, and the loosest. Which slot is which
        # occurrence is not in the trace, so drawing one rule would assert a
        # mapping this has no evidence for.
        edges = [(dl, 'solid', '#d40000', 'budget')]
        dl_max = _num(entry.get('deadline_max_us'))
        if entry.get('ambiguous') and dl_max is not None and dl_max > dl:
            edges.append((dl_max, 'dotted', '#d40000', 'budget (loosest)'))
        pq = _num(entry.get('pq_us'))
        if pq is not None:
            edges.append((pq, 'dashed', '#b26a00', 'measured tail'))
        reach = max(val for val, _d, _c, _w in edges)
        # A budget longer than a slot puts this slot's rules among the next
        # slots' work, so each slot's rules hang off a bracket from its own
        # boundary. Brackets that overlap in time take separate rows, or two
        # of them would draw as one line.
        row_end: List[float] = []
        for i in active:
            s, _e = SG.slot_span(grid, i)
            p.add_layout(BoxAnnotation(
                left=s, right=s + dl, bottom=lane - 0.45, top=lane + 0.45,
                fill_color='#2da44e', fill_alpha=0.06, line_alpha=0.0))
            for val, dash, col, what in edges:
                rows.append((dash, s + val, lane, ch, val, col, what,
                             name_of(ch, i)))
            r = next((k for k, end in enumerate(row_end) if end <= s), len(row_end))
            if r == len(row_end):
                row_end.append(s + reach)
            else:
                row_end[r] = s + reach
            brackets.append((lane, r, name_of(ch, i), s, s + reach, ch))
    # One renderer per dash pattern: Bokeh takes line_dash as a property of
    # the glyph, not as a column, so a mixed set cannot ride one source.
    for dash in ('solid', 'dotted', 'dashed'):
        sel = [r for r in rows if r[0] == dash]
        if not sel:
            continue
        sub = ColumnDataSource(dict(
            x=[r[1] for r in sel],
            y0=[r[2] - 0.45 for r in sel], y1=[r[2] + 0.45 for r in sel],
            ch=[r[3] for r in sel], dl=[r[4] for r in sel],
            col=[r[5] for r in sel], what=[r[6] for r in sel],
            slot=[r[7] for r in sel]))
        seg = p.segment(x0='x', y0='y0', x1='x', y1='y1', source=sub,
                        line_color='col', line_width=1.6,
                        line_dash=dash, line_alpha=0.85)
        p.add_tools(HoverTool(
            tooltips=[('channel', '@ch'), (slot_word, '@slot'), ('rule', '@what'),
                      ('µs from slot boundary', '@dl{0.0}')],
            renderers=[seg]))
    depth = 1 + max((b[1] for b in brackets), default=0)
    if brackets:
        # In the gap above the lane's bars (at most 0.35 of the lane), one
        # row per overlap; the caller makes the lanes taller to fit them.
        xs, ys, bslot, bch, bspan = [], [], [], [], []
        for lane, r, i, s, e, ch in brackets:
            y = lane + _BRACKET_Y0 + _BRACKET_DY * r
            xs.append([s, s, e, e])
            ys.append([y - 0.04, y, y, min(y, lane + 0.45)])
            bslot.append(i)
            bch.append(ch)
            bspan.append(e - s)
        ml = p.multi_line(xs='xs', ys='ys', source=ColumnDataSource(dict(
            xs=xs, ys=ys, slot=bslot, ch=bch, span=bspan)),
            line_color='#444', line_width=1.0, line_alpha=0.8)
        p.add_tools(HoverTool(
            tooltips=[('channel', '@ch'), (f'rules for {slot_word}', '@slot'),
                      ('bracket from slot boundary [µs]', '@span{0.0}')],
            renderers=[ml]))
        # The index needs about 16 px between neighbouring rules; below that
        # the bracket and the hover still say which slot.
        if _slot_px(grid, getattr(p, 'frame_width', 0) or 0) >= 16.0:
            p.add_layout(LabelSet(
                x='x', y='y', text='t', x_offset=3, source=ColumnDataSource(dict(
                    x=[b[4] for b in brackets],
                    y=[b[0] + _BRACKET_Y0 + _BRACKET_DY * b[1] for b in brackets],
                    t=[str(b[2]) for b in brackets])),
                text_font_size='7pt', text_color='#444',
                text_baseline='middle'))
    return drawn, depth


def _slot_end_markers(p, grid: Optional[Dict[str, Any]],
                      lane_of: Optional[Dict[str, int]],
                      roll: Optional[Dict[str, Dict[int, Any]]],
                      names: Optional[Dict[Tuple[str, int], str]] = None) -> int:
    """Tick where each channel's work finished in each slot.

    The timeline draws the kernels, so the finish is already on screen in
    principle; in practice, on an axis holding ten slots across 1320 pixels,
    finding the rightmost edge of the rightmost bar inside one slot is not
    something the eye does accurately, and the rules exist to be read against
    exactly that edge.

    This deliberately does *not* mark anything as late. The trace measures
    from the slot boundary; the bench measures from the channel's own start
    delay, which is not in the trace. The two can differ by enough that the
    trace-derived comparison calls a downlink channel late in every slot
    while the bench, measuring the same channel against the same budget,
    records zero misses -- so a red marker here would have been a
    confident contradiction of a ground truth sitting in the same report. The
    bench's own count is in the table instead.
    """
    if not grid or not lane_of or not roll:
        return 0
    xs, ys, fin, chans, slots = [], [], [], [], []
    for ch, lane in lane_of.items():
        for i, s in (roll.get(ch) or {}).items():
            xs.append(SG.slot_span(grid, i)[0] + s['finish_us'])
            ys.append(lane)
            fin.append(s['finish_us'])
            chans.append(ch)
            slots.append(names.get((ch, i), '—') if names
                         else str(SG.slot_number(grid, i)))
    if not xs:
        return 0
    src = ColumnDataSource(dict(x=xs, y=ys, fin=fin, ch=chans, slot=slots))
    mk = p.scatter(x='x', y='y', source=src, marker='dash', size=13,
                   angle=1.5708, line_color='#222', line_width=1.4,
                   line_alpha=0.7)
    p.add_tools(HoverTool(
        tooltips=[('channel', '@ch'),
                  ('over-the-air slot' if names else 'slot', '@slot'),
                  ('work ends [µs into slot]', '@fin{0.0}')],
        renderers=[mk]))
    return len(xs)


def _grid_note(grid: Optional[Dict[str, Any]]) -> str:
    """How the slot boundaries were found, and how well they agree.

    Printed as numbers rather than reduced to pass or fail. Whether a few
    microseconds of disagreement against a half-millisecond slot invalidates
    a reading depends on the reading, and this side of the tool measures
    rather than rules.
    """
    if not grid:
        return ('<b>No slot grid.</b> The capture records no slot budget, or '
                'its work window is shorter than one slot, so the axis below '
                'is microseconds from the first kernel and nothing on it is '
                'positioned against a scheduler slot.')
    budget = grid.get('budget_us')
    src = grid.get('budget_source')
    anchor = grid.get('anchor')
    n = grid.get('n_slots')
    ref = grid.get('reference') or {}
    snap = _num(ref.get('snap_us'))
    fit = _num(ref.get('fit_disagreement_us'))
    how = {
        'pacing-deadlines': (
            f"<b>numbered from the pattern start</b>: slot 0 opens one "
            f"{_num(ref.get('period_us')) or 0:.1f} µs period before the first "
            f"of the pass's {ref.get('n_deadlines')} <code>delay_ns_wait_until</code> "
            f'deadlines'
            + (f', moved {snap:.2f} µs to the nearest <code>get_ptimer_kernel</code> '
               f'read' if snap is not None else ' (no timer read in the capture)')
            + ('. The <b>Over-The-Air timeline</b> row starts at the pattern start '
               f"with <b>Slot N</b> = slot {ref.get('ota_slot_n_index')}, the pattern's "
               f"first uplink slot, so scheduler slot k is over-the-air slot "
               f"({ref.get('ota_slot_n_index')}+k) mod {ref.get('ota_period_slots')}"
               if ref.get('ota_slot_n_index') is not None else
               '. The pattern has no uplink slot, so no Over-The-Air timeline is drawn')
            + (f'. The boundaries fitted through the fences in the work window '
               f'sit {fit:.2f} µs from it' if fit is not None else '')),
        'fence': (f"measured from {grid.get('n_fences')} "
                  f"<code>delay_ns_wait_until</code> fence(s) — the bench's "
                  f'own slot boundary, since that kernel spins until an '
                  f'instant rather than for a duration'),
        'work-gap-fit': ('<b>inferred</b>: no fence kernel in this capture, so '
                         'the phase is the one whose boundaries cut through '
                         'the least kernel time'),
        'window-origin': ('<b>assumed</b>: no fence and no work to fit against, '
                          'so the grid simply starts where the work window '
                          'does'),
    }.get(str(anchor), str(anchor))
    txt = (f'<b>Slot grid:</b> {n} × {budget:.0f} µs '
           f'(budget from <code>{src}</code>), phase {how}. ')
    rmax = _num(grid.get('residual_max_us'))
    rmed = _num(grid.get('residual_median_us'))
    if rmax is not None:
        txt += (f'<b>Agreement:</b> every fence sits within '
                f'<b>{rmax:.2f} µs</b> of a drawn gridline (median '
                f'{rmed:.2f} µs), i.e. {100.0 * rmax / float(budget):.2f}% of '
                f'a slot. That is the cross-check on everything positioned '
                f'per slot below; it is reported and not thresholded, '
                f'because how much drift a conclusion can carry depends on '
                f'the conclusion. ')
    elif anchor not in ('fence', 'pacing-deadlines'):
        txt += ('<b>No agreement figure:</b> with no fence kernel there is no '
                'second, independent estimate of the boundary to check the '
                'first against. Per-slot readings here rest on the fit. ')
    reason = grid.get('roles_reason')
    if reason:
        txt += f'<b>Slot roles:</b> {_esc(str(reason))}. '
    tail = _num(grid.get('tail_us'))
    if tail is not None:
        txt += (f'The last slot is a {tail:.0f} µs fragment — the work window '
                f'closes on the last kernel, not on a boundary — so its '
                f'per-slot figures cover less time than the others. ')
    return txt


def _deadline_note(drawn: List[str],
                   deadlines: Optional[Dict[str, Any]]) -> str:
    """What the green bands and the rules on the timeline are, and are not."""
    if not drawn:
        if deadlines:
            return ('<br/><b>Deadlines.</b> The latency sweep measured budgets '
                    'for this run, but none of their channel names could be '
                    'matched to a kernel-name channel on this timeline, so no '
                    'deadline is drawn rather than one drawn against a guess.')
        return ('<br/><b>Deadlines.</b> None drawn: this report carries no '
                'per-channel latency budget for this load point, so there is '
                'nothing to read a finish against.')
    amb = [c for c in drawn if (deadlines or {}).get(c, {}).get('ambiguous')]
    txt = (f'<br/><b>Deadlines.</b> In each of '
           f'<b>{", ".join(_esc(c) for c in sorted(drawn))}</b>: the pale '
           f"green band is that channel's budget as a span, the red rule is "
           f'its edge, and the <span style="color:#b26a00"><b>amber dashed '
           f'rule is the tail latency the testbench itself measured</b></span>'
           f' for the channel. Drawn only in the slots where the channel '
           f'actually ran. <b>Which slot a rule belongs to:</b> each slot\'s '
           f'rules hang off a thin grey bracket that starts at that slot\'s '
           f'boundary, and the number at the bracket\'s end is the slot '
           f'index. A budget longer than a slot lands among later slots\' '
           f'work, so read a rule by its bracket, not by the slot it sits '
           f'in; brackets that overlap are stacked. The amber rule is the '
           f'sweep\'s tail for the channel, the same value in every slot.')
    txt += (' <b>The red rule and the black finish tick are not the same '
            'measurement and must not be subtracted.</b> Both the band and '
            'the tick are measured from the <b>slot boundary</b>, because '
            'that is the only origin a capture contains; the bench starts '
            'each channel\'s clock at its own <i>start delay</i>, which lives '
            'in the bench configuration and this report does not carry. So a '
            'tick past the red rule means the channel\'s work ran past the '
            'budget <i>counted from the boundary</i> — which, on a channel '
            'whose start delay is most of a slot, it routinely does while '
            'the bench records no miss at all. The amber rule is the '
            'comparison that is like-for-like, and the per-channel table '
            'below carries the bench\'s own miss count.')
    if amb:
        txt += (f' <b>{", ".join(_esc(c) for c in sorted(amb))}</b> '
                f'{"carries" if len(amb) == 1 else "carry"} more than one '
                f'budget in the sweep (it separates e.g. PUSCH1 from PUSCH2; '
                f'the kernel names give one PUSCH), so the tightest is drawn '
                f'solid and the loosest dotted — which occurrence a given '
                f'slot belongs to is not in the trace.')
    return txt


def _breadth_note(kernels: List[Dict[str, Any]],
                  sm_count: Optional[float]) -> str:
    """What bar height and the hatching mean on this particular capture."""
    known = sum(1 for k in kernels if _num(k.get('breadth')) is not None)
    if known:
        txt = (f'<br/><b>Bar height is SM breadth</b> — the fraction of the '
               f'device a launch\'s CTAs could cover'
               + (f', its grid size ÷ {sm_count:.0f} SMs, capped at 1'
                  if sm_count else '')
               + f'. A short bar is a launch that held the timeline without '
                 f'holding the machine, which a flat timeline drew '
                 f'identically to one that filled it. Height is '
                 f'<i>0.25 + 0.75 × breadth</i> of the lane, not breadth '
                 f'outright, so a single-CTA kernel is still a few pixels '
                 f'tall and still hoverable — read it as an ordering, and '
                 f'take the percentage from the hover.')
        if any((k.get('occupancy') or {}).get('fill') is not None
               for k in kernels):
            txt += (' Breadth is not fullness: a full-height bar means the '
                    'launch reached every SM, not that it filled one. The '
                    'hover carries <b>SM fill</b> beside it — the CTAs the '
                    'grid supplies per SM over the CTAs of that shape that '
                    'fit on one — and on a real trace the two routinely '
                    'differ by a factor of five.')
        if known < len(kernels):
            txt += (f' {len(kernels) - known} of {len(kernels)} launches have '
                    f'no recorded grid size and are drawn full height.')
    else:
        txt = ('<br/><b>Bar height carries nothing here:</b> this capture '
               'recorded no launch geometry, so SM breadth is unknown and '
               'every bar is drawn full height. A one-CTA kernel and a '
               'full-grid one look the same on this panel.')
    n_wait = sum(1 for k in kernels
                 if (k.get('role') or SG.kernel_role(k.get('name'))) != 'work')
    if n_wait:
        txt += (f' <b>{n_wait} hatched bars are pacing/offload waits</b>, not '
                f'work: they spin so the channel arrives on time, or stand in '
                f'for work that has been moved off this GPU. They are hatched '
                f'rather than dimmed because a dim bar reads as an '
                f'unimportant kernel, and the point is that there is no '
                f'kernel — an offloaded lane that merely looked faint reads '
                f'as a free channel rather than a relocated one.')
    return txt


#: Height of one channel's row, applied to the chart's *frame* and to the
#: table's cells so the two have the same pitch. A categorical axis divides
#: its frame evenly among its factors, so setting the figure height instead
#: would make the pitch depend on how tall the title and axis came out.
_CH_ROW_H = 26
#: What a panel spends above and below its frame: the title, the x-axis and
#: its label, and the borders. Bokeh resolves those in the browser, so this
#: is the figure height that leaves room for them rather than a measurement
#: of them. It only has to be generous -- a frame is not clipped by a height
#: larger than it needs, it is centred in it.
_CH_CHROME = 64
#: What a panel spends on its title, which the table spends on its header
#: row so that both first rows start at the same height. Bokeh resolves the
#: real title height in the browser, so this is fitted rather than derived
#: and the two line up closely rather than to the pixel. The pitch below is
#: exact, which is the part that matters: a constant offset reads as a
#: margin, a drifting one reads as a bug.
_CH_TITLE_H = 24
#: Frame width of one chart panel. Three of these plus the channel labels and
#: the table's six columns come to about 1300 of the 1600 the tab has.
_CH_PANEL_W = 205
#: Alpha for the two halves of the slot-occupancy bar. Contended time is the
#: same channel in the same colour, running at the same time as something
#: else, so it is the same hue at lower weight rather than a second colour.
_CH_ALONE_A = 0.95
_CH_CONT_A = 0.42
#: Idle is nobody's colour. Hatched for the reason the timeline's waits are:
#: it is the absence of a kernel, and a dim bar reads as a quiet one.
_CH_IDLE_C = '#b4b4b4'


_CH_HEAD = ("<h4 style='margin:10px 0 4px'>What each channel asked of the "
            'machine, over this window</h4>')


def _CH_NOTE(note: str) -> str:
    return f"<p style='margin:2px 0;color:#666;font-size:12px'>{note}</p>"


def _CH_TABLE(hdr: str, body: List[str], cls: str = '') -> str:
    c = f" class='{cls}'" if cls else ''
    return (f"<table{c} style='border-collapse:collapse;font-size:13px'>"
            + hdr + ''.join(body) + '</table>')


def _swatch(color: str, alpha: float = 1.0) -> str:
    """An inline colour chip, for naming a chart's segments in its caption.

    The segments are named here rather than in a Bokeh legend because a
    legend is drawn inside one panel's frame and would make that panel a
    different height from the two beside it, which is the one thing this
    block cannot afford -- its rows have to line up with the table's.
    """
    return (f"<span style='display:inline-block;width:9px;height:9px;"
            f"background:{color};opacity:{alpha};margin:0 3px 0 2px;"
            f"border-radius:2px'></span>")


def _ch_fig(yr, title: str, x_label: str, show_names: bool, xmax: float):
    """One panel of the channel chart block, sized to line up with the rest."""
    from bokeh.models import Range1d
    n = len(yr.factors)
    p = figure(frame_height=_CH_ROW_H * n, height=_CH_ROW_H * n + _CH_CHROME,
               frame_width=_CH_PANEL_W, y_range=yr, x_range=Range1d(0, xmax),
               title=title, x_axis_label=x_label, tools='',
               toolbar_location=None)
    p.ygrid.grid_line_color = None
    p.yaxis.visible = show_names
    p.yaxis.major_label_text_font_size = '9pt'
    p.yaxis.major_tick_line_color = None
    p.title.text_font_size = '9pt'
    p.title.text_font_style = 'normal'
    p.title.text_color = '#444'
    p.xaxis.axis_label_text_font_size = '8pt'
    p.xaxis.axis_label_text_color = '#666'
    p.xaxis.major_label_text_font_size = '8pt'
    p.min_border_top = 2
    p.min_border_bottom = 2
    p.outline_line_color = '#e0e0e0'
    return p


def _ch_labels(p, src, xmax: float, field: str):
    """Right-aligned value labels, on a wash so a full bar cannot eat them."""
    p.add_layout(LabelSet(
        x=xmax, y='ch', text=field, source=src, text_align='right',
        text_baseline='middle', text_font_size='8pt', text_color='#333',
        x_offset=-3, background_fill_color='#ffffff',
        background_fill_alpha=0.72))


def _p_slot_occupancy(rows, yr, budget: float):
    """Where each channel's slot goes: running alone, contended, or idle.

    The three are window totals over the slots the channel actually ran in,
    so dividing by that count puts them on the same axis the timeline above
    uses -- a channel resident for 378 of every 500 us and one resident for
    149 are doing visibly different things, and the table stated it as three
    unrelated microsecond totals with the slot count nowhere on the row.

    The bar is a duration anchored at zero, not a position: it says how much
    of the slot the channel held, not when it held it. Where the work sat is
    what the timeline directly above is for, and a positioned bar here would
    have to invent an ordering for three quantities that are only totals.
    """
    d = {'ch': [], 'a': [], 'b': [], 'c': [], 'color': [], 'txt': [],
         'alone': [], 'cont': [], 'idle': [], 'n': []}
    for r in rows:
        n = r.get('n_slots_active') or 0
        if not n:
            continue
        alone = r['exclusive_us'] / n
        cont = r['shared_us'] / n
        idle = (r.get('gap_us') or 0.0) / n
        d['ch'].append(r['channel'])
        d['a'].append(alone)
        d['b'].append(alone + cont)
        d['c'].append(alone + cont + idle)
        d['color'].append(_CHANNEL_COLORS.get(r['channel'], '#888'))
        d['alone'].append(f'{alone:.0f}')
        d['cont'].append(f'{cont:.0f}')
        d['idle'].append(f'{idle:.0f}')
        d['n'].append(n)
        d['txt'].append(f'{alone + cont + idle:.0f} µs · {n} slots')
    if not d['ch']:
        return None
    xmax = max(budget, max(d['c']) * 1.02)
    src = ColumnDataSource(d)
    p = _ch_fig(yr, 'Per slot it runs in', 'µs of the slot', True, xmax)
    g = [p.hbar(y='ch', left=0, right='a', height=0.6, color='color',
                alpha=_CH_ALONE_A, line_color=None, source=src),
         p.hbar(y='ch', left='a', right='b', height=0.6, color='color',
                alpha=_CH_CONT_A, line_color=None, source=src),
         p.hbar(y='ch', left='b', right='c', height=0.6, color=_CH_IDLE_C,
                alpha=0.85, line_color=None, hatch_pattern=_WAIT_HATCH,
                hatch_color='#ffffff', hatch_alpha=0.7, hatch_scale=6,
                source=src)]
    if xmax > budget:
        p.add_layout(Span(location=budget, dimension='height',
                          line_color='#888', line_dash='dashed',
                          line_width=1))
    _ch_labels(p, src, xmax, 'txt')
    p.add_tools(HoverTool(renderers=g, tooltips=[
        ('channel', '@ch'), ('slots it runs in', '@n'),
        ('alone [µs/slot]', '@alone'), ('contended [µs/slot]', '@cont'),
        ('idle in slot [µs/slot]', '@idle')]))
    return p


def _p_reach_fill(rows, yr, show_names: bool):
    """How far each channel reached across the device against how full it got.

    Breadth is never below fill, so the dumbbell always points left and its
    length is the shortfall -- which is the whole finding, and which the
    table asked the reader to get by noticing that two adjacent cells
    disagreed. The label is the limiter rather than the number, because the
    number is the bar and the limiter is what a reader would act on.
    """
    d = {'ch': [], 'fill': [], 'breadth': [], 'color': [], 'lim': [],
         'detail': [], 'fpct': [], 'bpct': []}
    for r in rows:
        f, b = r.get('fill_mean'), r.get('breadth_mean')
        if f is None or b is None:
            continue
        d['ch'].append(r['channel'])
        d['fill'].append(f * 100.0)
        d['breadth'].append(b * 100.0)
        d['color'].append(_CHANNEL_COLORS.get(r['channel'], '#888'))
        d['lim'].append(_LIMITER_LABEL.get(r.get('limiter'), '—'))
        d['fpct'].append(f'{f * 100:.0f}%')
        d['bpct'].append(f'{b * 100:.0f}%')
        d['detail'].append(_LIMITER_LABEL.get(r.get('limiter'), '—'))
    if not d['ch']:
        return None
    src = ColumnDataSource(d)
    p = _ch_fig(yr, 'Reached → filled', '% of the device', show_names, 118)
    p.segment(x0='fill', y0='ch', x1='breadth', y1='ch', line_width=3,
              color='color', alpha=0.3, source=src)
    hollow = p.scatter(x='breadth', y='ch', size=9, marker='circle',
                       fill_color='#ffffff', line_color='color',
                       line_width=1.6, source=src)
    solid = p.scatter(x='fill', y='ch', size=10, marker='circle',
                      fill_color='color', line_color='color', source=src)
    _ch_labels(p, src, 118, 'lim')
    p.add_tools(HoverTool(renderers=[hollow, solid], tooltips=[
        ('channel', '@ch'), ('reached (SM breadth)', '@bpct'),
        ('filled (SM fill)', '@fpct'), ('limited by', '@detail')]))
    return p


def _p_tail_vs_budget(rows, yr, show_names: bool):
    """Each channel's measured tail as a fraction of its own budget.

    Normalised because the budgets can differ several-fold across channels,
    and on the microsecond scale the table printed them at, the visual
    ranking is the wrong one: a tail just short of a long budget and a tail
    just short of a short one look far apart and are both nearly all spent.
    Recovering that from the table took a division per row.
    """
    d = {'ch': [], 'pct': [], 'color': [], 'txt': [], 'miss': [],
         'pq': [], 'dl': []}
    for r in rows:
        pq, dl = r.get('pq_us'), r.get('deadline_us')
        if pq is None or not dl:
            continue
        over = r.get('violations_over')
        d['ch'].append(r['channel'])
        d['pct'].append(pq / dl * 100.0)
        # Red is reserved for a miss the bench actually recorded. The bar
        # crossing the rule is the same statement, but the count is the
        # bench's and the rule is arithmetic on it, so they can disagree at
        # the boundary and the bench wins.
        d['color'].append('#c62828' if over else
                          _CHANNEL_COLORS.get(r['channel'], '#888'))
        d['pq'].append(f'{pq:.0f}')
        d['dl'].append(f'{dl:.0f}')
        n = r.get('violations_n')
        d['miss'].append('—' if over is None else f'{over} of {n}')
        amb = ' ⚠' if r.get('ambiguous') else ''
        d['txt'].append(f'{pq:.0f}/{dl:.0f}{amb}')
    if not d['ch']:
        return None
    src = ColumnDataSource(d)
    xmax = max(118.0, max(d['pct']) * 1.06)
    p = _ch_fig(yr, 'Tail vs its own budget', '% of budget spent',
                show_names, xmax)
    g = p.hbar(y='ch', left=0, right='pct', height=0.42, color='color',
               alpha=0.85, line_color=None, source=src)
    p.add_layout(Span(location=100.0, dimension='height', line_color='#444',
                      line_dash='dashed', line_width=1.2))
    _ch_labels(p, src, xmax, 'txt')
    p.add_tools(HoverTool(renderers=[g], tooltips=[
        ('channel', '@ch'), ('bench tail [µs]', '@pq'),
        ('budget [µs]', '@dl'), ('occurrences missed', '@miss')]))
    return p


def _channel_charts(rows: List[Dict[str, Any]],
                    grid: Optional[Dict[str, Any]]) -> Tuple[Any, int, set]:
    """The three relationships the table made the reader compute by hand.

    Returns the chart row, its width, and which groups of columns the charts
    now carry so the table beside can drop them. A panel is built exactly
    when the measurement behind it exists, and the table keeps whatever did
    not get drawn -- so a capture with no launch geometry still reports its
    breadth column rather than losing it to a chart that was never made.
    """
    from bokeh.models import FactorRange
    chans = [r['channel'] for r in rows]
    if not chans:
        return None, 0, set()
    # A categorical axis draws its first factor at the bottom; the table
    # beside this reads top-down, so the factors go in reversed or the two
    # halves of one object disagree about which row is which.
    yr = FactorRange(factors=list(reversed(chans)))
    budget = _num((grid or {}).get('budget_us'))

    built: List[Any] = []
    carried: set = set()
    slot_p = _p_slot_occupancy(rows, yr, budget) if budget else None
    if slot_p is not None:
        built.append(slot_p)
        carried.add('slot')
    for key, fn in (('fill', _p_reach_fill), ('tail', _p_tail_vs_budget)):
        p = fn(rows, yr, not built)
        if p is not None:
            built.append(p)
            carried.add(key)
    if not built:
        return None, 0, set()
    # Only the leftmost panel spends width on the channel names; the rest
    # share its rows. That first panel is whichever one got built.
    width = _CH_PANEL_W * len(built) + 78 + 58 * (len(built) - 1)
    return row(*built, spacing=6), width, carried


def _channel_slot_table(kernels: List[Dict[str, Any]],
                        grid: Optional[Dict[str, Any]],
                        deadlines: Optional[Dict[str, Any]],
                        sm_count: Optional[float]) -> Optional[Any]:
    """What each channel asked of the machine, beside the timeline that shows it.

    The timeline shows when; this shows how much, and the two are worth
    having on one screen.

    It is a chart block and a table, on one row and on the same rows. The
    split between them is not decorative: three of the readings here are
    *relationships* between numbers rather than numbers -- the shortfall
    between a channel's reach and its fill, the share of its own budget its
    tail spent, how its slot divides into alone, contended and idle -- and
    the table asked the reader to do the arithmetic across adjacent cells to
    get any of them. Those three are drawn. Everything that is a quantity
    somebody quotes stays a figure you can read off and copy.

    So the charts carry their own exact values as labels rather than hiding
    them in a tooltip, and the table drops exactly the columns a chart was
    actually built for -- a capture with no launch geometry keeps its breadth
    column instead of losing it to a panel that never got made.

    Four of the remaining columns carry most of the rest:

    *GPU-equivalent* weights each launch by its **SM breadth** -- the
    fraction of the device its grid can cover -- so a channel that holds the
    timeline for 700 µs across a tenth of the SMs is not reported as having
    asked for the same machine as one that held it for 700 µs across all of
    them. Where the capture carries no launch geometry the column degrades to
    plain kernel time and the caption says so, rather than a silent breadth
    of 1.0 passing itself off as a measurement.

    *Alone* and *contended* split each channel's time by whether another
    channel was running in it. This is the distinction a device-wide counter
    forces on any per-channel attribution -- one number for the whole GPU
    cannot be split between two concurrent channels -- but taken here from
    the kernel intervals rather than from counter samples, so it resolves to
    the timestamp rather than to the sampling period.

    *Worst slot ends* is the latest that channel's work finished in any slot,
    measured from that slot's own boundary, and it is kept in a separate
    column from the latency pair beside it rather than divided into it. They
    are different measurements: this one starts at the boundary because that
    is the only origin a capture has, and the bench's starts at the channel's
    configured start delay. Dividing them produced a table that called PDSCH
    late in every slot on a run where the bench recorded no miss at all, so
    the lateness column is now the bench's own tail against the bench's own
    budget, carried through rather than re-derived.
    """
    if not kernels:
        return None
    rows = SG.channel_summary(kernels, grid, deadlines)
    if not rows:
        return None
    charts, chart_w, carried = _channel_charts(rows, grid)
    any_breadth = any(r['breadth_known'] for r in rows) and 'fill' not in carried
    any_dl = any(r.get('deadline_us') for r in rows) and 'tail' not in carried
    any_fill = (any(r.get('fill_mean') is not None for r in rows)
                and 'fill' not in carried)
    any_gap = (bool(grid) and any(r.get('gap_frac') is not None for r in rows)
               and 'slot' not in carried)
    any_split = 'slot' not in carried
    pairs = SG.concurrency_pairs(kernels)
    # GPU-equivalent needs a breadth to weight by, and the breadth column is
    # gone once the dumbbell draws it. The weighted total is still worth a
    # column -- it is the one number that answers "how much machine" -- so it
    # keeps its own test rather than riding on the column that left.
    any_equiv = any(r['breadth_known'] for r in rows)

    def _cell(v: str, align: str = 'right') -> str:
        return (f"<td style='padding:0 10px;height:{_CH_ROW_H}px;"
                f"text-align:{align}'>{v}</td>")

    body = []
    for r in rows:
        ch = r['channel']
        color = _CHANNEL_COLORS.get(ch, '#888')
        swatch = (f"<span style='display:inline-block;width:9px;height:9px;"
                  f"background:{color};margin-right:6px;border-radius:2px'>"
                  f'</span>')
        waits = f" <span style='color:#888'>+{r['n_waits']} wait</span>" if r['n_waits'] else ''
        breadth = (f"{r['breadth_mean'] * 100:.0f}%"
                   if r['breadth_mean'] is not None else '—')
        fill = (f"{r['fill_mean'] * 100:.0f}%"
                if r.get('fill_mean') is not None else '—')
        lim = r.get('limiter')
        # Named rather than colour-coded. 'warps' is a launch-shape finding
        # and the memories are code findings, but which of those is the
        # problem depends on how much of the slot the channel is, and this
        # table is not the place that decides.
        limiter = _LIMITER_LABEL.get(lim, '—') if lim else '—'
        gapf = r.get('gap_frac')
        gap = ('—' if gapf is None
               else f"{gapf * 100:.0f}% <span style='color:#888'>"
                    f"({r['gap_us']:.0f})</span>")
        worst = r['worst_finish_us']
        dl = r.get('deadline_us')
        pq = r.get('pq_us')
        finish = '—' if worst is None else f'{worst:.0f}'
        if dl is None:
            latency = '—'
        else:
            over = r.get('violations_over')
            n = r.get('violations_n')
            amb = ' <span style="color:#888">(of 2+)</span>' if r.get('ambiguous') else ''
            head = f"{pq:.0f} / {dl:.0f}{amb}" if pq is not None else f"— / {dl:.0f}{amb}"
            if over:
                latency = (f'<b style="color:#c62828">{head}</b> '
                           f'<b style="color:#c62828">· {over}/{n} missed</b>')
            elif over == 0:
                latency = f'<span style="color:#16813b">{head}</span> · 0 missed'
            else:
                latency = head
        body.append(
            '<tr>'
            + _cell(f'{swatch}<b>{_esc(ch)}</b>', 'left')
            + _cell(f"{r['n_kernels']}{waits}")
            + _cell(f"{r['busy_us']:.0f}")
            + (_cell(f"<b>{r['gpu_equiv_us']:.0f}</b>") if any_equiv else '')
            + _cell(f"{r['share'] * 100:.0f}%")
            + (_cell(breadth) if any_breadth else '')
            + (_cell(fill) + _cell(limiter, 'left') if any_fill else '')
            + (_cell(f"{r['exclusive_us']:.0f}")
               + _cell(f"{r['shared_us']:.0f}") if any_split else '')
            + (_cell(gap) if any_gap else '')
            + (_cell(finish) if grid else '')
            + (_cell(latency) if any_dl else '')
            + '</tr>')

    hdr = ('<tr style="border-bottom:1px solid #ccc">'
           '<th style="padding:2px 10px;text-align:left">channel</th>'
           '<th style="padding:2px 10px">kernels</th>'
           '<th style="padding:2px 10px">busy µs</th>'
           + ('<th style="padding:2px 10px">GPU-equiv µs</th>'
              if any_equiv else '')
           + '<th style="padding:2px 10px">share</th>'
           + ('<th style="padding:2px 10px">SM breadth</th>'
              if any_breadth else '')
           + ('<th style="padding:2px 10px">SM fill</th>'
              '<th style="padding:2px 10px;text-align:left">limited by</th>'
              if any_fill else '')
           + ('<th style="padding:2px 10px">alone µs</th>'
              '<th style="padding:2px 10px">contended µs</th>'
              if any_split else '')
           + ('<th style="padding:2px 10px">idle in slot</th>'
              if any_gap else '')
           + ('<th style="padding:2px 10px">worst slot ends µs</th>'
              if grid else '')
           + ('<th style="padding:2px 10px">bench tail / budget µs</th>'
              if any_dl else '')
           + '</tr>')

    if any_equiv:
        eq = (f'<b>GPU-equivalent</b> = Σ(duration × SM breadth), breadth = '
              f'CTAs ÷ {sm_count:.0f} SMs capped at 1' if sm_count else
              '<b>GPU-equivalent</b> = Σ(duration × SM breadth)')
    else:
        eq = ('<b>There is no GPU-equivalent column on this capture</b>: it '
              'records no launch geometry, so SM breadth is unknown, a '
              'channel holding the GPU with three CTAs cannot be told from '
              'one filling it, and the column would only restate busy time. '
              'Re-run the capture with kernel launch geometry to get it')
    pair_txt = ''
    if pairs:
        pair_txt = (' <b>Most contended pairs:</b> '
                    + '; '.join(f"{_esc(p['channels'][0])} + "
                                f"{_esc(p['channels'][1])} "
                                f"({p['overlap_us']:.0f} µs)"
                                for p in pairs[:4]) + '.')
    note = (f'{eq}. <b>Busy</b> is the channel\'s own union of kernel time, so '
            f'two of its kernels running at once count once. <b>Alone</b> and '
            f'<b>contended</b> split that by whether another channel was '
            f'running at the same instant — computed from the kernel '
            f'intervals, not from counter samples, so it is exact rather than '
            f'quantised to a sampling period.{pair_txt}')
    if 'slot' in carried:
        note += (f' <b>Per slot it runs in</b> divides those by the number of '
                 f'slots the channel actually appears in — which differs per '
                 f'channel, and is on the bar — so the bar is on the same '
                 f'microsecond scale as the slot above it. Each bar is in its '
                 f'own channel colour: {_swatch("#555")}solid is <b>alone</b>, '
                 f'{_swatch("#555", 0.42)}faded is <b>contended</b> — the same '
                 f'channel running while another one was — and '
                 f'{_swatch(_CH_IDLE_C)}hatched grey is <b>idle</b>. It is a '
                 f'duration anchored at '
                 f'zero, <b>not</b> a position: it says how much of the slot '
                 f'the channel held, not when it held it. Where the work sits '
                 f'is the timeline directly above.')
    if 'fill' in carried:
        note += (' <b>Reached → filled</b> is the shortfall between how far '
                 'across the device a launch could reach (hollow marker, SM '
                 'breadth) and how full it actually got the SMs it reached '
                 '(solid marker, SM fill — the CTAs the grid supplies per SM '
                 'over the CTAs of that shape that fit on one). The two '
                 'routinely disagree: a grid of 143 CTAs on 82 SMs reaches '
                 'every SM and fills 15% of it, because 12 of those CTAs '
                 'would fit on each. The label names which per-SM budget set '
                 'that ceiling — <i>block shape</i> is a launch that can be '
                 'reshaped, <i>registers</i> or <i>shared mem</i> are '
                 'properties of the code. Both are duration-weighted, and '
                 'this is the theoretical ceiling from the launch '
                 'configuration, not achieved occupancy: the measured figure '
                 'is <i>sm_warp_slot_pct</i> on the utilisation panels, and a '
                 'large shortfall against this one is a stall or a tail '
                 'rather than a launch-shape problem.')
    if any_fill:
        note += (' <b>SM fill</b> is how full the SMs got, duration-weighted: '
                 'the CTAs the grid supplies per SM over the CTAs of that '
                 'shape that fit on one, capped at 1. It is not SM breadth '
                 'and the two routinely disagree — a grid of 143 CTAs on 82 '
                 'SMs reaches every SM (breadth 100%) and fills 15% of it, '
                 'because 12 of those CTAs would fit on each. <b>Limited '
                 'by</b> names which per-SM budget set that ceiling: '
                 '<i>block shape</i> is a launch that can be reshaped, '
                 '<i>registers</i> or <i>shared mem</i> are properties of the '
                 'code. This is the theoretical ceiling from the launch '
                 'configuration, not achieved occupancy — the measured figure '
                 'is <i>sm_warp_slot_pct</i> on the utilisation panels, and a '
                 'large shortfall against this one is a stall or a tail '
                 'rather than a launch-shape problem.')
    if any_gap or 'slot' in carried:
        lead = ('The <b>idle</b> segment is' if 'slot' in carried
                else '<b>Idle in slot</b> is')
        note += (f' {lead} the time the channel held its slot — first launch '
                 f'to last — and was running nothing. It is the one thing the '
                 f'utilisation panels cannot show, because a channel that is '
                 f'stalled and a channel that has finished both contribute '
                 f'nothing to a counter. It is computed per slot rather than '
                 f'over the window, or a channel that runs once per slot would '
                 f'read as ~98% idle. It does not say <i>why</i>: waiting on a '
                 f'launch, on a dependency, and on uplink symbols arriving over '
                 f'fronthaul are one number here, and the last of those is '
                 f'correct behaviour rather than a cost.')
    if grid:
        note += (' <b>Worst slot ends</b> is the latest this channel\'s work '
                 'finished in any slot, measured from that slot\'s boundary — '
                 'the black tick on the timeline above.')
    if 'tail' in carried:
        note += (' <b>Tail vs its own budget</b> is the testbench\'s measured '
                 'tail latency as a percentage of the budget for that channel, '
                 'with the microseconds on the bar and the dashed rule at the '
                 'budget. Normalised because the budgets can differ '
                 'several-fold between channels, and at that spread the '
                 'microsecond ranking is the wrong one — a tail just short of '
                 'a long budget and one just short of a short budget look far '
                 'apart and are both nearly all spent. A bar goes red where the bench recorded a missed '
                 'occurrence; hover gives the count. ⚠ marks a channel the '
                 'trace cannot disambiguate — the sweep gives PUCCH1 and '
                 'PUCCH2 separate budgets and the kernel names give one '
                 'PUCCH, so the tightest budget and the worst tail across '
                 'both are shown. It is <b>not</b> derived from <i>worst slot '
                 'ends</i> and the two do not measure from the same origin: '
                 'the bench starts each channel\'s clock at its configured '
                 'start delay, which never reaches a capture, so a channel '
                 'can end its slot work well past the boundary-relative '
                 'budget and still be comfortably on time.')
    if any_dl:
        note += (' <b>Bench tail / budget</b> is the testbench\'s own measured '
                 'tail latency against its own budget, with its own count of '
                 'missed occurrences, carried through unchanged. It is '
                 '<b>not</b> derived from the column to its left and the two '
                 'do not measure from the same origin: the bench starts each '
                 'channel\'s clock at its configured start delay, which never '
                 'reaches a capture, so a channel can end its slot work well '
                 'past the boundary-relative budget and still be comfortably '
                 'on time. <i>(of 2+)</i> marks a channel the trace cannot '
                 'disambiguate — the sweep gives PUCCH1 and PUCCH2 separate '
                 'budgets and the kernel names give one PUCCH, so the tightest '
                 'budget and the worst tail across both are shown.')
    if charts is None:
        return Div(text=(TABLE_CSS + _CH_HEAD + _CH_NOTE(note)
                         + _CH_TABLE(hdr, body)), width=_TS_W)
    # The header row stands in for the panel titles beside it, so the first
    # data row and the first category start level; the cells then step in
    # the same increment the chart's frame divides into.
    tbl = Div(text=(TABLE_CSS
                    + f'<style>.chtab th{{height:{_CH_TITLE_H}px;'
                      f'vertical-align:bottom}}</style>'
                    + _CH_TABLE(hdr, body, cls='chtab')),
              width=max(320, _TS_W - chart_w - 24))
    return column(
        Div(text=TABLE_CSS + _CH_HEAD + _CH_NOTE(note), width=_TS_W),
        row(charts, tbl, spacing=12))


def _tab_timeseries(report: Dict[str, Any],
                    ann: 'Annotations' = NO_ANNOTATIONS) -> Optional['TabPanel']:
    """Kernel timeline + compute & memory per-functional-unit utilization
    time series for the highest cell-capacity load point (nsys GPU_METRICS),
    plus per-channel share-attribution small multiples.

    All panels share one x-axis (slot-aligned time, µs) with a horizontal
    zoom/pan as the active tools, so a utilization spike can be read against
    the kernels live then. The kernel timeline is given extra width + height;
    the compute / memory panels match its width and reserve a right-hand
    column for their (long) legends.

    Sharing an x-axis is not the same as being readable together. As one flat
    scroll this ran twenty-three figures and about ten thousand pixels, with
    the kernel timeline as the first of them -- so the panel that says *what
    was running* was off screen for every panel that says *how hard a unit was
    driven*, which is the one comparison the tab exists to support. Three
    things fix that and none of them change a number:

    - a compact copy of the timeline is **docked** to the top of the viewport,
      so it stays beside whatever is scrolled under it;
    - the panels are grouped into **sub-tabs** below that dock, which the
      timeline sits outside of and is therefore visible on all of them;
    - a **shared crosshair** puts one time cursor on every panel at once, so
      an instant found on one is located on the rest.

    The timeline itself is drawn against the **scheduler slot grid** rather
    than against microseconds-from-window-start, which is the axis the
    workload's own budgets are written in. The boundaries come from
    :mod:`slot_grid`, which the analyzer also uses, so the grid the timeline
    draws and the grid the numbers are computed on are the same grid. Where
    the analyzer did not record one -- every report written before it did --
    the renderer resolves it from the kernels it already has, so the overlay
    appears on reports already on disk without re-measuring them.
    """
    from bokeh.models import Range1d
    from bokeh.palettes import Category20, Category10 as _C10
    irx = _infra_rx(report)
    ts = report.get('timeseries')
    if not ts or (not ts.get('compute') and (not ts.get('memory')) and (not ts.get('kernels'))):
        return None
    cells = L.load_point_tag(report, ts)
    window_us = _num(ts.get('window_us'))
    kernels = ts.get('kernels') or []
    cfg = report.get('config') or {}
    sm_count = _num(cfg.get('sm_count'))
    deadlines = ts.get('deadlines') or _ts_deadlines(report, ts, kernels)
    # Reports written before the analyzer emitted a grid still have the three
    # things a grid is made of -- the kernels, the window and the budget -- so
    # the overlay is reconstructed here rather than withheld. Recomputing from
    # the same function the analyzer calls means a stored grid and a rebuilt
    # one cannot disagree; an old report simply loses the fields the grid
    # itself does not carry (the per-kernel breadth, which needs launch
    # geometry the capture was never asked for).
    slot_grid = ts.get('slot_grid')
    if slot_grid is None and kernels and window_us:
        slot_grid = SG.resolve(kernels, _num(cfg.get('slot_budget_us')),
                               window_us, None)
    title = f'Time series @ {cells}'
    plot_frame_w = _TS_W - _TS_LEGEND_W
    x_hi = window_us if window_us else 1.0
    for k in kernels:
        x_hi = max(x_hi, _num(k.get('t1_us')) or 0.0)
    for grp in ['compute', 'memory']:
        for s in ts.get(grp) or []:
            tt = s.get('t_us') or []
            if tt:
                x_hi = max(x_hi, tt[(-1)])
    for _dblk in [ts.get('dram_raw'), ts.get('dram_per_channel')]:
        if _dblk and _dblk.get('t_us'):
                x_hi = max(x_hi, _dblk['t_us'][(-1)])
    for _ae in ts.get('compute_attr') or []:
        for _blk in [_ae.get('raw'), _ae.get('per_channel')]:
            if _blk and _blk.get('t_us'):
                    x_hi = max(x_hi, _blk['t_us'][(-1)])
    stretch = ts.get('pass_stretch') or {}
    stretch_note = None
    if stretch.get('stretched'):
        # A stretched pass's series run past the kernels drawn here; the axis
        # stops at those kernels rather than at the longest series.
        x_hi = window_us if window_us else 1.0
        for k in kernels:
            x_hi = max(x_hi, _num(k.get('t1_us')) or 0.0)
        spans = stretch.get('spans_us') or {}
        stretch_note = Div(width=_TS_W, text=(
            "<div style='margin:4px 0 8px;padding:6px 10px;border:1px solid #d4a72c;"
            "border-left:6px solid #d4a72c;background:#fff8c5;color:#4d3800;font-size:12px'>"
            '<b>Stretched capture.</b> '
            + _esc(', '.join(f'{n} ({_fmt(spans.get(n), 0)} µs)' for n in stretch['stretched']))
            + f" ran a work window well past the median of {_esc(_fmt(stretch.get('median_us'), 0))} µs "
            'for this load point: the uplink channels ran late in that capture, so its series '
            'describe a different schedule from the kernels drawn here. The time axis stops at '
            'those kernels; the stretched series continue past it.</div>'))
    pad = max(0.02 * x_hi, 5.0)
    shared_x = Range1d(-pad, x_hi + pad)
    overview: List[Any] = []
    units: List[Any] = []
    dram: List[Any] = []
    attrib: List[Any] = []
    heading = Div(
        text=f'<h3 style="margin:6px 0 2px">Per-functional-unit utilization '
             f'time series @ {cells}</h3>', width=_TS_W)
    note = describe(
        'How to read this tab, and how the series were collected',
        f'GPU-wide engine busy-% sampled from <code>GPU_METRICS</code> at the '
        f"capture's native cadence, narrowed to the workload work window and "
        f"rebased to its t=0. Each line is one functional unit's "
        f'<code>[Throughput %]</code> — 0–100% of <i>that unit\'s</i> peak. '
        f'<b>Read compute against memory:</b> high compute + low memory ⇒ '
        f'compute/occupancy-bound; the reverse ⇒ memory-bound; both low ⇒ '
        f'launch-latency or serialization bound. '
        f'<b>Navigation:</b> horizontal zoom (wheel / box-drag) and pan are the '
        f'active tools, and every panel shares one time axis — scrub any of them '
        f'and the rest follow, including the kernel timeline pinned above. '
        f'Hovering puts a shared cursor on all of them, so an instant found on '
        f'one panel is located on the others. '
        f'<b>Scheduler slots:</b> the dashed red rules on every panel are the '
        f'slot boundaries, so a spike on any of them can be placed in the slot '
        f'it happened in; the Timeline sub-tab carries the slot index band and '
        f'says how the boundaries were found. '
        f'<b>Provenance:</b> units are merged across {ts.get("n_passes", "several")} '
        f'nsys passes, each a deterministic re-run of the same NVTX-scoped slot '
        f'rebased to its own t=0, so cross-pass lines align to within '
        f'kernel-launch jitter; each unit\'s hover names the pass it came from.',
        width=_TS_W)
    overview.append(heading)
    overview.append(note)
    ribbon = None
    if kernels:
        ribbon_labels = None
        bar_labels = None
        has_channel = any((k.get('channel') for k in kernels))
        kt_tools, kt_xwheel = _ts_tools()
        if has_channel:
            present = _lane_order(str(k.get('channel') or 'other') for k in kernels)
            lane_of = {c: i + 1 for i, c in enumerate(reversed(present))}
            n_lanes = len(present)
            # Hue carries the channel, so this timeline keys to the
            # per-channel panels below it; lightness separates the kernels
            # inside one channel's lane, which a flat colour per channel
            # could not do at all -- every PDSCH kernel was one colour, so a
            # repeating kernel was invisible as a repeat. Nesting the two is
            # the memory-hierarchy argument in viz_palette: kernels within a
            # channel are a nesting, not unrelated categories. Ranked over
            # the channel's sorted names so each name holds one shade across
            # all of its launches, which is what makes the repeat legible.
            _names_by_ch: Dict[str, set] = {}
            for _k in kernels:
                _names_by_ch.setdefault(str(_k.get('channel') or 'other'), set()).add(str(_k.get('name', '')))
            _shade_of = {}
            _wrapped = sorted(c for c, ns in _names_by_ch.items() if len(ns) > _SHADE_STEPS)
            for _c, _ns in _names_by_ch.items():
                _ordered = sorted(_ns)
                for _i, _nm in enumerate(_ordered):
                    _shade_of[(_c, _nm)] = _shade(_CHANNEL_COLORS.get(_c, '#888'), _i, len(_ordered))
            src = ColumnDataSource(dict(channel=[str(k.get('channel') or 'other') for k in kernels], y=[lane_of[str(k.get('channel') or 'other')] for k in kernels], color=[_shade_of[(str(k.get('channel') or 'other'), str(k.get('name', '')))] for k in kernels], name=[str(k.get('name', '')) for k in kernels], t0=[_num(k.get('t0_us')) or 0.0 for k in kernels], t1=[_num(k.get('t1_us')) or 0.0 for k in kernels], dur=[(_num(k.get('t1_us')) or 0.0) - (_num(k.get('t0_us')) or 0.0) for k in kernels], alpha=[_INFRA_KERNEL_ALPHA if _is_infra_kernel(k.get('name'), irx) else _FUNC_KERNEL_ALPHA for k in kernels], line_alpha=[0.12 if _is_infra_kernel(k.get('name'), irx) else 0.3 for k in kernels], **_kernel_cols(kernels, slot_grid)))
            p_kt = figure(height=max(220, 34 * n_lanes + 90), frame_width=plot_frame_w, x_range=shared_x, y_range=Range1d(0.4, n_lanes + 0.6), title=f"Kernel timeline (slot-aligned, per channel) @ {cells} — {ts.get('n_kernels', len(kernels))} kernels, {n_lanes} channels", x_axis_label='time [µs]', tools=kt_tools, toolbar_location='above')
            p_kt.yaxis.ticker = list(lane_of.values())
            ribbon_labels = {v: k for k, v in lane_of.items()}
            p_kt.yaxis.major_label_overrides = dict(ribbon_labels)
            kt_caption = (
                'Colour: <b>hue is the channel</b>, the same hue that channel '
                'has in the per-channel panels below, so a kernel here and a '
                'band there are the same thing. <b>Lightness separates the '
                'kernels within one channel</b> — one shade per kernel name, '
                'so every launch of a kernel looks the same as itself and a '
                'repeating kernel reads as a repeat. Shades are only ever '
                'compared inside one lane.'
                + (f' The ramp is {_SHADE_STEPS} steps, and '
                   f'<b>{", ".join(_wrapped)}</b> '
                   f'{"has" if len(_wrapped) == 1 else "have"} more distinct '
                   f'kernels than that, so in '
                   f'{"that lane" if len(_wrapped) == 1 else "those lanes"} '
                   f'two names can share a shade — hover names the kernel.'
                   if _wrapped else ''))
        else:
            n_lanes = _pack_lanes(kernels)
            uniq = sorted({str(k.get('name', '')) for k in kernels})
            pal = Category20[20] if len(uniq) > 10 else _C10[max(3, len(uniq))]
            # Keyed by name, not by position in the sorted set: enumerating
            # made a kernel's colour depend on which other kernels happened
            # to be present, the same positional bug viz_palette exists to
            # prevent. A name now keeps its colour between load points and
            # between boards. The palette is still smaller than the set of
            # names on a full run -- 30 names onto 20 colours here -- so
            # colour cannot be the identity, and the wide bars are labelled
            # below to give one that does not depend on it.
            cmap = {n: pal[zlib.crc32(n.encode('utf-8')) % len(pal)] for n in uniq}
            src = ColumnDataSource(dict(channel=[str(k.get('channel') or '-') for k in kernels], y=[k.get('lane', 0) + 1 for k in kernels], color=[cmap[str(k.get('name', ''))] for k in kernels], name=[str(k.get('name', '')) for k in kernels], t0=[_num(k.get('t0_us')) or 0.0 for k in kernels], t1=[_num(k.get('t1_us')) or 0.0 for k in kernels], dur=[(_num(k.get('t1_us')) or 0.0) - (_num(k.get('t0_us')) or 0.0) for k in kernels], alpha=[_INFRA_KERNEL_ALPHA if _is_infra_kernel(k.get('name'), irx) else _FUNC_KERNEL_ALPHA for k in kernels], line_alpha=[0.12 if _is_infra_kernel(k.get('name'), irx) else 0.3 for k in kernels], **_kernel_cols(kernels, slot_grid)))
            p_kt = figure(height=max(360, 30 * n_lanes + 90), frame_width=plot_frame_w, x_range=shared_x, y_range=Range1d(0.4, n_lanes + 0.6), title=f"Kernel timeline (slot-aligned) @ {cells} — {ts.get('n_kernels', len(kernels))} kernels, {n_lanes} concurrency lanes", x_axis_label='time [µs]', tools=kt_tools, toolbar_location='above')
            p_kt.yaxis.visible = False
            # An identity that does not depend on colour, for the mode where
            # colour cannot carry one. Each name is labelled once, on its
            # widest launch, and only where the bar is wide enough to hold
            # the text at the opening zoom -- a label spilling off a 2 px
            # kernel would be worse than the hover the reader already has.
            _span = max((_num(k.get('t1_us')) or 0.0) for k in kernels) - min((_num(k.get('t0_us')) or 0.0) for k in kernels)
            if _span > 0:
                _widest: Dict[str, Dict[str, Any]] = {}
                for _k in kernels:
                    _nm = str(_k.get('name', ''))
                    _d = (_num(_k.get('t1_us')) or 0.0) - (_num(_k.get('t0_us')) or 0.0)
                    if _d > (_widest.get(_nm, {}).get('d', -1.0)):
                        _widest[_nm] = {'d': _d, 'k': _k}
                _lx, _ly, _lt = [], [], []
                for _nm, _w in _widest.items():
                    if _w['d'] / _span * plot_frame_w < 6.2 * len(_nm):
                        continue
                    _lx.append((_num(_w['k'].get('t0_us')) or 0.0) + _w['d'] / 2.0)
                    _ly.append(_w['k'].get('lane', 0) + 1)
                    _lt.append(_nm)
                if _lt:
                    bar_labels = LabelSet(x='x', y='y', text='t', source=ColumnDataSource(dict(x=_lx, y=_ly, t=_lt)), text_font_size='7pt', text_color='#111', text_align='center', text_baseline='middle')
            kt_caption = (
                '<b>This capture attributed no kernel to a channel</b>, so the '
                'lanes below are concurrency lanes — how many kernels were in '
                'flight at once — and <b>not</b> channels. Colour here is the '
                '<b>kernel name</b>, fixed per name so it is the same between '
                'load points and between boards, but it is drawn from a '
                f'{len(pal)}-colour palette against {len(uniq)} names, so two '
                'kernels can share one. <b>Colour on this panel does not '
                'correspond to the channel colours in the panels below.</b> '
                'The widest launch of each name is labelled where the bar has '
                'room; hover names any bar.')
        p_kt.toolbar.active_scroll = kt_xwheel
        bars = p_kt.hbar(y='y', left='t0', right='t1', height='h', color='color', line_color='#222', line_alpha='line_alpha', alpha='alpha', hatch_pattern='hatch', hatch_color='#ffffff', hatch_alpha=0.55, hatch_weight=1.0, hatch_scale=7, source=src)
        if bar_labels is not None:
            p_kt.add_layout(bar_labels)
        p_kt.ygrid.grid_line_color = None
        p_kt.add_tools(HoverTool(tooltips=_KT_TOOLTIPS, renderers=[bars]))
        _slot_lines(p_kt, slot_grid, label=True)
        # Deadlines are per channel, so they can only be drawn where the lanes
        # *are* channels; on a capture with no attribution the lanes are
        # concurrency lanes and there is nothing to hang a budget on.
        roll = SG.rollup(kernels, slot_grid) if slot_grid else {}
        lanes = lane_of if has_channel else None
        names = _ota_slot_names(kernels, slot_grid)
        dl_chans, dl_rows = _deadline_overlay(p_kt, slot_grid, deadlines, lanes, roll,
                                              names)
        if dl_rows > 1:
            p_kt.height += n_lanes * _BRACKET_ROW_PX * (dl_rows - 1)
        _slot_end_markers(p_kt, slot_grid, lanes, roll, names)
        overview.append(p_kt)
        band = _slot_band(slot_grid, shared_x, plot_frame_w) if slot_grid else None
        if band is not None:
            overview.append(band)
        overview.append(describe(
            'How to read the kernel timeline: slots, deadlines, bar height '
            'and the hatched bars',
            _grid_note(slot_grid)
            + _deadline_note(dl_chans, deadlines)
            + _breadth_note(kernels, sm_count)
            + '<br/><b>Colour.</b> ' + kt_caption, width=_TS_W))
        tbl = _channel_slot_table(kernels, slot_grid, deadlines, sm_count)
        if tbl is not None:
            overview.append(tbl)
        ribbon = _kernel_ribbon(
            src, n_lanes, ribbon_labels, shared_x, plot_frame_w,
            f"<p style='margin:2px 0;color:#444;font-size:12px'><b>Kernel "
            f"timeline @ {cells}</b> — pinned, so every panel below is read "
            f"against the kernels that were running.</p>", slot_grid)
    has_regime = False
    cont = ts.get('contention')
    if cont and cont.get('t_us') and cont.get('index'):
                regions = cont.get('regions') or []
                if kernels:
                    _shade_contention(p_kt, regions)
                ct_tools, ct_xwheel = _ts_tools()
                idx100 = [v * 100.0 for v in cont['index']]
                thr100 = (cont.get('thr') or 0.0) * 100.0
                csrc = ColumnDataSource(dict(t=cont['t_us'], v=idx100))
                p_ct = figure(height=240, frame_width=plot_frame_w, x_range=shared_x, y_range=Range1d(0, max(thr100 * 2, max(idx100) * 1.15 if idx100 else 10.0)), title=f'Memory-contention index @ {cells} (memory-busy x SM-not-issuing)', x_axis_label='time [µs]', y_axis_label='contention index [%]', tools=ct_tools, toolbar_location='above')
                p_ct.toolbar.active_scroll = ct_xwheel
                _shade_contention(p_ct, regions)
                ln = p_ct.line('t', 'v', source=csrc, color='#d62728', line_width=1.6)
                p_ct.add_layout(Span(location=thr100, dimension='width', line_color='#888', line_dash='dashed', line_width=1))
                p_ct.add_tools(HoverTool(tooltips=[('time [µs]', '@t{0.0}'), ('contention', '@v{0.0}%')], mode='vline', renderers=[ln]))
                _add_stat_lines(p_ct, idx100)
                comp = cont.get('components') or {}
                _floor = cont.get('mem_floor_pct')
                _rule = (f'Regions are contiguous windows above {thr100:.0f}%'
                         + (f' with memory ≥ {_floor:.0f}%.' if _floor is not None else '.')
                         + _STAT_LEGEND)
                ct_note = describe('Memory-contention index: memory busy while the SMs are not issuing', f"<b>Memory-contention regions</b> (shaded; also overlaid on the kernel timeline, compute and memory panels). Index = <i>memory pressure</i> ({comp.get('memory', 'DRAM R+W %')}) × <i>(1 − SM issue throughput)</i> ({comp.get('execution', 'SM Issue %')}, per elapsed cycle) — high only when the memory system is busy <b>while</b> the SMs are barely issuing, i.e. the slot is spent moving memory rather than computing. {_rule} <b>Why issue-throughput and not IPC(active):</b> on this workload IPC(active) sits near peak (when an SM is <i>active</i> it issues fine), so the memory stall instead shows up as low issue-rate per <i>elapsed</i> cycle — watch the <b>SM Issue [Throughput %]</b> line dip and the DRAM bandwidth spike inside each band, while the <b>IPC (active)</b> line stays high.", width=_TS_W)
                overview.append(column(ct_note, p_ct))
                has_regime = True
    if cont and cont.get('t_us') and (cont.get('compute') is not None) and (cont.get('latency') is not None):
                    rg_tools, rg_xwheel = _ts_tools()
                    comp100 = [v * 100.0 for v in cont['compute']]
                    mem100 = [v * 100.0 for v in cont['index']]
                    lat100 = [v * 100.0 for v in cont['latency']]
                    rsrc = ColumnDataSource(dict(t=cont['t_us'], compute=comp100, memory=mem100, latency=lat100))
                    p_rg = figure(height=260, frame_width=plot_frame_w, x_range=shared_x, y_range=Range1d(0, 100), title=f'Execution-regime decomposition @ {cells} (% of elapsed SM cycles)', x_axis_label='time [µs]', y_axis_label='% of elapsed cycles', tools=rg_tools, toolbar_location='above')
                    p_rg.toolbar.active_scroll = rg_xwheel
                    # Bands, not lines: a rule at one band's peak would be read
                    # against the stack rather than against that band, so the
                    # three numbers go in the band's own legend entry.
                    p_rg.varea_stack(stackers=['compute', 'memory', 'latency'], x='t', color=[_REGIME['compute'], _REGIME['memory'], _REGIME['latency']], alpha=0.85, source=rsrc, legend_label=['compute-bound (issuing)' + _stats_tag(comp100), 'memory-bound (stalled, memory busy)' + _stats_tag(mem100), 'latency / occupancy-bound (stalled, memory idle)' + _stats_tag(lat100)])
                    p_rg.legend.location = 'top_left'
                    p_rg.legend.label_text_font_size = '8pt'
                    p_rg.legend.background_fill_alpha = 0.6
                    p_rg.legend.click_policy = 'hide'
                    p_rg.add_tools(HoverTool(tooltips=[('time [µs]', '@t{0.0}'), ('compute %', '@compute{0.0}'), ('memory-bound %', '@memory{0.0}'), ('latency-bound %', '@latency{0.0}')], mode='vline'))
                    rg_note = describe('Execution regime: what every elapsed SM cycle was spent on', '<b>Execution regime</b> — every elapsed SM cycle split three ways (sums to 100%): <span style=\'color:#2da44e\'><b>compute-bound</b></span> = SMs issuing (= SM issue throughput %); <span style=\'color:#d62728\'><b>memory-bound</b></span> = not issuing while memory is busy (= the memory-contention index above); <span style=\'color:#9067a8\'><b>latency / occupancy-bound</b></span> = not issuing while memory is <i>idle</i> (stalled on latency or too few resident warps to hide it). Read it as the answer to “what is each microsecond spent on?”: a tall green band = the slot is genuinely computing (add work only via more SMs/clocks); tall red = move/reuse less memory; tall purple = raise occupancy or shorten dependency chains. This does <i>not</i> separate memory-<i>latency</i> vs L1↔L2/DRAM-<i>bandwidth</i> within the red band — use the NCU warp-stall mix (long_scoreboard vs mio_throttle) and the per-engine SOL panels for that, and the SM-pipe panel (FMA/ALU/XU/Tensor) to see <i>which</i> pipe the green band is using. <b>nsys-only attribution:</b> the green/red/purple split here <i>is</i> the device-wide reason attribution from Nsight Systems alone (no NCU) — steps 1–2 of docs/methodology_measurement.md §3. The latency-vs-bandwidth call within the red band (step 3) is then inferred from the average-vs-peak SOL gap and the near-linear scaling exponent α (a low slot-average DRAM SOL at near-peak tail ⇒ latency, not bandwidth); NCU / CUPTI PC-sampling only confirm it.', width=_TS_W)  # noqa: E501
                    overview.append(column(rg_note, p_rg))
                    has_regime = True
    _peak_dram = _num((report.get('config') or {}).get('peak_dram_bw_gbps'))
    for _p in _dram_panels(ts, cells, shared_x, plot_frame_w, _peak_dram,
                           _dram_is_c2c_proxy(report), _c2c_skipped(report),
                           (reference_line(report, 'split_share_ok'),
                            reference_line(report, 'split_share_low'))):
        dram.append(_p)
    # Below this capture's own DRAM panels, not above them: the tab is a
    # reading of one measurement, and a contributed panel is context on top
    # of it rather than the thing the reader came for.
    for _p in ann.dram_timeseries_panels(report, plot_frame_w, shared_x):
        dram.append(_p)
    sm_caps = ts.get('sm_caps') or []
    def _add_cap_lines(p) -> None:
        """Draw a dashed Span + label at each distinct SM-cap ceiling: the max
        a device-wide SM metric can read if only that (capped) channel ran."""
        if not sm_caps:
            return
        from bokeh.models import Span, Label
        by_pct = {}
        for c in sm_caps:
            pct = round(float(c.get('cap_pct') or 0.0), 1)
            if pct <= 0 or pct >= 100:
                continue
            by_pct.setdefault(pct, []).append(str(c.get('channel')))
        for pct, chans in sorted(by_pct.items()):
            sp = Span(location=pct, dimension='width', line_color='#888', line_dash='dashed', line_width=1, line_alpha=0.7)
            p.add_layout(sp)
            lbl = Label(x=5, y=pct, x_units='screen', y_units='data', text=f"{'/'.join(chans)} SM cap ({pct:.0f}%)", text_font_size='8pt', text_color='#666', y_offset=2)
            p.add_layout(lbl)
    def _series_panel(series: List[Dict[str, Any]], ptitle: str, subtitle: str, caps: bool=False, summary: str='') -> Optional[Any]:
        present = [s for s in series if s.get('t_us') and s.get('val')]
        if not present:
            return
        ymax = 10.0
        for s in present:
            v = s.get('val') or [0.0]
            ymax = max(ymax, max(v))
        ymax = ymax * 1.15
        if caps and sm_caps:
                ymax = max(ymax, max((float(c.get('cap_pct') or 0) for c in sm_caps), default=0) + 6.0)
        ymax = min(100.0, ymax)
        ln_tools, xwheel = _ts_tools()
        h = max(360, 26 * len(present) + 110)
        p = figure(height=h, frame_width=plot_frame_w, x_range=shared_x, y_range=Range1d(0, ymax), title=ptitle, x_axis_label='time [µs]', y_axis_label='utilization [% of peak]', tools=ln_tools, toolbar_location='above')
        p.toolbar.active_scroll = xwheel
        palette = Category20[20] if len(present) > 10 else _C10[10]
        items = []
        for i, s in enumerate(present):
            emph = bool(s.get('emphasis'))
            cds = ColumnDataSource(dict(t=s['t_us'], v=s['val']))
            ln = p.line('t', 'v', source=cds, color='#222' if emph else palette[i % len(palette)], line_width=3.0 if emph else 1.6, alpha=0.95 if emph else 0.85)
            _st = _series_stats(s.get('val'))
            lbl = (f"{s.get('name', s.get('key', ''))}  ({s.get('pass', '')})"
                   + _stats_tag(s.get('val')))
            items.append(LegendItem(label=lbl, renderers=[ln]))
            _tips = [('unit', s.get('name', '')), ('pass', s.get('pass', '')),
                     ('time [µs]', '@t{0.0}'), ('util [%]', '@v{0.0}')]
            if _st is not None:
                _tips.append(('peak / P99 / avg [%]',
                              f"{_st['max']:.1f} / {_st['P99']:.1f} / "
                              f"{_st['mean']:.1f}"))
            p.add_tools(HoverTool(tooltips=_tips, renderers=[ln], mode='vline'))
            # Rules for the emphasized series only. Every series has its three
            # numbers in the legend and the hover above; drawing all of them
            # would be twenty lines of data under sixty horizontal rules.
            if emph:
                _add_stat_lines(p, s.get('val'),
                                name=str(s.get('name', s.get('key', ''))))
        lg = Legend(items=items, location='center', label_text_font_size='9pt', click_policy='hide', spacing=1)
        p.add_layout(lg, 'right')
        if caps:
            _add_cap_lines(p)
        if cont and cont.get('regions'):
                _shade_contention(p, cont['regions'])
        _any_emph = any(s.get('emphasis') for s in present)
        body = (f'<b>Plotted here ({len(present)}):</b> {_unit_list(present)}. '
                f'{subtitle}')
        # Only claim the cap lines when they were drawn. Without an MPS or
        # green-context SM split there are no caps, and the sentence sent the
        # reader looking for dashed rules that _add_cap_lines had returned
        # early rather than draw.
        if caps and sm_caps:
            body += (" Dashed lines mark each MPS sub-context's SM cap "
                     '(alloc/total) — the ceiling a device-wide SM metric can '
                     'reach if only that channel ran.')
        body += _STAT_LEGEND_INLINE + (_STAT_LEGEND if _any_emph else '')
        sub = describe(summary or f'{len(present)} units — what each line is',
                       body, width=_TS_W)
        return column(sub, p)
    p_compute = _series_panel(
        ts.get('compute') or [],
        f'Compute utilization — per functional unit @ {cells}',
        "Each line is one engine's busy % of its own peak.", caps=True,
        summary='Compute engines: each line is one engine’s busy % of peak')
    if p_compute is not None:
        units.append(p_compute)
    else:
        units.append(Div(text='<p>No compute [Throughput %] units in the capture.</p>', width=_TS_W))
    sm_alloc_tbl = _sm_alloc_table(report, ts)
    if sm_alloc_tbl is not None:
        units.append(sm_alloc_tbl)
    p_pipes = _series_panel(
        ts.get('pipes') or [],
        f'SM execution-pipe instruction throughput @ {cells}',
        "Each datapath's instruction-issue % of peak, sampled GPU-wide over the "
        'slot (nsys pass-5/6). This is the per-pipe breakdown NCU gives only '
        'per-kernel, here as a continuous timeline.', caps=True,
        summary='SM execution pipes: which datapath the issued work went to')
    if p_pipes is not None:
        units.append(p_pipes)
    for _p in _compute_attr_panels(ts, cells, shared_x, plot_frame_w,
                                   as_selector=True):
        attrib.append(_p)
    p_memory = _series_panel(
        ts.get('memory') or [],
        f'Memory utilization — per functional unit @ {cells}',
        "Each line is one subsystem's busy % of its own peak. Which subsystems "
        'a part exposes differs: a discrete GPU meters DRAM, SysL2 and PCIe '
        'directly, a unified-memory part does not, so a shorter list here is an '
        'absent counter rather than an idle unit.',
        summary='Memory subsystems: each line is one subsystem’s busy % of peak')
    if p_memory is not None:
        units.append(p_memory)
    else:
        units.append(Div(text='<p>No memory [Throughput %] units in the capture.</p>', width=_TS_W))
    # Compute, pipes and memory share one sub-tab rather than getting three:
    # the note above tells the reader to decide bound-ness by reading compute
    # *against* memory, and a tab boundary between them is the one place that
    # comparison cannot be made.
    # The kernel timeline is docked above all of these, so putting the
    # sub-tab that *also* draws it first meant arriving on two copies of one
    # chart -- which reads as two different timelines until you notice the
    # bars are the same. _kernel_ribbon was written on the assumption this
    # would not happen: its docstring drops the lane names because "the full
    # timeline a tab away still has the names". Now it is a tab away.
    # Decomposed first, whole last, so the overview closes the tab rather
    # than duplicating what is pinned at the top of it.
    # Not "Overview" any more: it is last, and the thing that actually serves
    # as the overview is the timeline docked above all four of these. The
    # per-channel SM-active stack is not repeated here: the attribution tab
    # has it, under the same docked timeline.
    groups = [('Per-channel attribution', attrib),
              ('DRAM bandwidth', dram),
              ('Functional units', units),
              ('Timeline' + (' & regime' if has_regime else ''), overview)]
    sub = Tabs(tabs=[TabPanel(child=_unclipped(column(*_with_picker(kids))),
                              title=gtitle)
                     for gtitle, kids in groups if kids])
    _unclipped(sub)
    # One control for all of them: the descriptions are collapsed individually,
    # which is right for looking one thing up and wrong for reading the tab
    # through.
    all_desc = [d for d in _iter_divs(sub) if _DESC_CLASS in d.text]
    head = [describe_toggle(all_desc)] if all_desc else []
    if ribbon is not None:
        head.append(_sticky(ribbon))
    if stretch_note is not None:
        head.append(stretch_note)
    root = column(*head, sub)
    _slot_lines_all(root, slot_grid)
    _link_crosshair(root)
    return TabPanel(child=_unclipped(root), title=title)


def _kshort(name: Any) -> str:
    """A kernel's bare function name: no return type, namespace or template."""
    n = str(name or '').strip()
    if n.startswith('void '):
        n = n[5:]
    n = n.replace('(anonymous namespace)::', '')
    for sep in ('<', '('):
        n = n.split(sep, 1)[0]
    return n.rsplit('::', 1)[-1] or str(name)


def _fmt(x: Any, dec: int = 2) -> str:
    f = _num(x)
    return '-' if f is None else f'{f:,.{dec}f}'


def _html_table(head: List[str], rows: List[List[str]],
                label_cols: int = 1) -> str:
    th = ''.join(f'<th {TH_STYLE}>{h}</th>' for h in head)
    body = ''.join(
        '<tr>' + ''.join(f'<td {TD_LABEL if i < label_cols else TD_STYLE}>{c}</td>'
                         for i, c in enumerate(r)) + '</tr>'
        for r in rows)
    return f'{TABLE_CSS}<table {TABLE_STYLE}><tr>{th}</tr>{body}</table>'




def number_tabs(tabs: List['TabPanel'], start: int = 1) -> List['TabPanel']:
    """Prefix each tab's title with its position, contiguously.

    The ordinals used to be written into each builder's title, and the builders
    are shared with the internal dashboard -- so they carried *its* numbering.
    A released dashboard therefore ran 1, 2, 3, 4, 5, 7, 9: the gaps were the
    internal-only tabs, and a customer reading four missing numbers has no way
    to know they are not missing tabs. Numbering where the tabs are assembled
    means each dashboard counts its own.
    """
    for i, t in enumerate(tabs, start):
        t.title = f'{i}. {t.title}'
    return tabs


def build_dashboard(measurement: Dict[str, Any], out_path: str,
                    ann: 'Annotations' = NO_ANNOTATIONS) -> None:
    """Render the measurement tabs to a self-contained HTML file."""
    # Observation first, diagnosis last. The timeline is legible without any
    # of the derived quantities, so it is the tab to arrive on; the sweep
    # view comes next, and the per-kernel why last. Ordering this way also
    # keeps the one tab that can render a placeholder instead of a chart off
    # position 1 -- Bottleneck needs the optional ncu pass, and leading with
    # it opened an nsys-only report on a notice that there was no data.
    tabs = number_tabs([t for t in (_tab_timeseries(measurement, ann),
                        _tab_avg_vs_peak(measurement, ann),
                        _tab_bottleneck(measurement, ann),
                        ) if t is not None])
    title = (measurement.get('config', {}) or {}).get('label', 'measurement')
    output_file(out_path, title=f'GPU Utilization: {title}')
    banner = ann.banner(measurement)
    root = Tabs(tabs=tabs)
    if banner:
        root = column(Div(width=_PLOT_W, text=banner), root)
    save(root, resources=INLINE)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description='Render the measurement dashboard from a '
                    'measurement_<label>.json written by run_measure.py.')
    ap.add_argument('measurement_json', help='JSON written by run_measure.py')
    ap.add_argument('-o', '--output-file', default=None)
    args = ap.parse_args(argv)
    if not _HAVE_BOKEH:
        print("[error] bokeh is required for the dashboard. Install with "
              "'pip install bokeh' (the analyzer itself needs only "
              "numpy/pandas).", file=sys.stderr)
        return 1
    with open(args.measurement_json) as f:
        measurement = json.load(f)
    out = (args.output_file
           or str(Path(args.measurement_json).with_suffix('')) + '_dashboard.html')
    build_dashboard(measurement, out)
    print(f'[ok] wrote {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
