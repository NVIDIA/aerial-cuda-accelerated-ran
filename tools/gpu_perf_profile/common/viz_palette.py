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

"""What colour each measured thing is drawn in, in every renderer.

Four renderers draw the same quantities -- the measurement dashboard, the
combined dashboard, the matplotlib figures and the deck -- and each used to
pick its own colours by *position*: enumerate the engines present, index a
categorical palette. Two panels that listed engines in different orders then
gave the same engine different colours, silently, with nothing looking broken.
L1TEX was orange on the saturation tab and red on the average-vs-peak tab; in
the deck it was red on one slide and purple on the next, where purple had just
meant SM-active. The map is keyed by name here so that cannot happen.

Colour choices, and why these
-----------------------------
The palette is picked against simulated colour-vision deficiency rather than
by eye, because the distinctions it carries are the ones the tool exists to
report. Under deuteranopia -- the common form, around 6% of men -- the previous
compute-green/memory-red pair measured CIEDE2000 dE 8.7 and the released
dashboard's excess-capacity/inefficiency pair measured 4.6, which is two names
for one olive band. Every pair below clears dE 10 under all three deficiencies,
and the load-bearing three clear 24.

The memory engines are a lightness ramp rather than four hues, because
DRAM -> L2 -> L1 is a hierarchy and not a set of unrelated categories: a
sequential scale is the honest encoding, and lightness is the one channel that
survives every deficiency and greyscale printing. The compute engines are warm
and the memory engines cool, so the *group* is readable even where two members
of it are not.

Colour is never the only cue for anything that concludes. Nine engines cannot
be made mutually distinguishable under CVD -- deficiency collapses colour to
roughly two dimensions, and five or six categories is the practical ceiling --
so panels carrying more than that direct-label their series or separate them
into small multiples. This module makes the colours consistent and safe; it
cannot make a nine-way legend legible, and it is not a licence to draw one.
"""
from __future__ import annotations

import colorsys
from typing import Dict

__all__ = ['REGIME_COLORS', 'REGIME_ORDER', 'ENGINE_COLORS', 'IDLE_COLORS',
           'IDLE_HATCH', 'CHANNEL_COLORS', 'NEUTRAL_SERIES', 'CURSOR',
           'channel_color', 'engine_color', 'SHADE_STEPS', 'shade']


# --------------------------------------------------------------------------
# Execution regime
# --------------------------------------------------------------------------
#
# The report's central claim -- is the GPU computing, waiting on memory, or
# stalled with memory idle -- so this is the one triple that has to be
# unambiguous. Minimum pairwise CIEDE2000 across protanopia, deuteranopia and
# tritanopia: 24.2.
#
# The two regimes that mean "the GPU is doing something" are saturated; the one
# that means "the GPU is waiting" is a muted neutral. That is deliberate
# redundancy on top of hue: the latency band is usually the tallest, and a
# saturated colour on the dominant band draws the eye to the regime that is
# least interesting to look at.
REGIME_COLORS: Dict[str, str] = {
    'compute': '#0072B2',   # SM issuing
    'memory':  '#D55E00',   # stalled, memory busy
    'latency': '#B0A99F',   # stalled, memory idle
}

#: Bottom-to-top stack order. Least-to-most dominant, so the band the reader is
#: usually asked about is not the one floating on top of two others.
REGIME_ORDER = ('memory', 'compute', 'latency')


# --------------------------------------------------------------------------
# Engines and pipes
# --------------------------------------------------------------------------
#
#: Series with no semantic colour of their own -- a raw measured trace, a
#: reference curve, a total that bounds the others. Near-black so it reads as
#: ground truth against the coloured attributions rather than as one more
#: category.
NEUTRAL_SERIES = '#111111'

#: The linked time cursor on the timeline panels. Not a series colour and
#: deliberately outside every scale above it: it marks where the *pointer* is,
#: so the one thing it must never be mistaken for is data. It was near-black,
#: which is exactly NEUTRAL_SERIES -- the cursor and the raw measured trace
#: were the same colour, on panels that show both.
#:
#: Magenta because it is the gap left in this palette. Okabe-Ito spends its
#: eight on blue / vermillion / orange / bluish-green / sky / reddish-purple /
#: yellow, and the channel scale is Category10; measured against every colour
#: either of them puts on a panel, this sits dE ~36 from its nearest
#: neighbour, and it holds up where the alternatives do not -- a saturated
#: violet scores better still under normal vision and then collapses to dE ~4
#: against Category10's cyan under simulated protanopia. CVD matters less
#: here than for a category, since a cursor is identified by tracking the
#: mouse rather than by being told apart from a legend, but there is no
#: reason to take the worse option for free.
CURSOR = '#e6007e'

# Memory: a sequential ramp, darkest furthest from the SMs. Relative luminance
# runs 0.03 / 0.15 / 0.38 / 0.69, so the hierarchy reads even in greyscale.
# Compute: warm, so the group is distinguishable from the memory group.
ENGINE_COLORS: Dict[str, str] = {
    # -- memory hierarchy, far to near -------------------------------------
    'dram':      '#08306B',
    'l2_agg':    '#2171B5',
    'l2':        '#6BAED6',
    'l1tex':     '#C6DBEF',
    # -- compute ------------------------------------------------------------
    'sm_sol':    '#D55E00',
    'sm_issue':  '#E69F00',
    'sm_active': '#8C4A00',
    'tensor':    '#009E73',
    # -- not an engine, but plotted beside them in the scaling bars ---------
    'latency':   '#7E57C2',

    # -- SM execution pipes -------------------------------------------------
    # Drawn on two panels that enumerate them in different orders (the
    # average-vs-peak sub-panel walks _AVP_PIPE_ORDER, the timeline walks
    # whatever the capture recorded), so the same positional bug applied here.
    # Nine of them is past the point where colour alone can separate
    # categories under CVD; these are consistent and grouped by family --
    # FMA warm, ALU cool -- and the panels direct-label rather than relying on
    # a nine-way legend.
    'pipe_inst_all':        NEUTRAL_SERIES,       # total issue: the envelope
    'pipe_fma':             '#D55E00',
    'pipe_fmaheavy':        '#E69F00',
    'pipe_fmaheavy_active': '#8C4A00',
    'pipe_aluheavy':        '#0072B2',
    'pipe_alu64b':          '#56B4E9',
    'pipe_xu':              '#009E73',
    'pipe_uniform':         '#CC79A7',
    'pipe_tensor':          '#7E57C2',
}

#: Lightness steps a nested category may use inside one parent colour. Five
#: because that is where a lightness ramp stops separating: the band below
#: spans 0.33 and five steps put 0.08 between neighbours, which survives the
#: deficiencies and greyscale. A sixth step would be a distinction the reader
#: cannot make, drawn as though they could.
SHADE_STEPS = 5


def shade(base: str, i: int, n: int = SHADE_STEPS) -> str:
    """The *i*-th of *n* lightness steps of *base*, for a nested category.

    The module docstring's argument for the memory hierarchy, reused: when the
    thing being separated sits *inside* something that already has a colour,
    a lightness ramp is the honest encoding, because the members are a nesting
    and not a set of unrelated categories. Hue stays put, so the parent is
    still readable, and the reader is only ever asked to tell two shades apart
    within one parent.

    *n* is clamped to :data:`SHADE_STEPS`; past that the ramp wraps, which
    makes two members of one parent share a shade. That is a real ambiguity
    and the caller has to say so -- it is still the better failure than a
    sixth invented step, because a wrapped shade keeps the property the ramp
    is there for: one member always looks the same as itself.
    """
    n = max(1, min(int(n), SHADE_STEPS))
    if n == 1:
        return base
    r, g, b = (int(base[k:k + 2], 16) / 255.0 for k in (1, 3, 5))
    h, _l, s = colorsys.rgb_to_hls(r, g, b)
    lo, hi = 0.35, 0.68
    r, g, b = colorsys.hls_to_rgb(h, lo + (hi - lo) * ((i % n) / (n - 1)), s)
    return '#%02x%02x%02x' % (round(r * 255), round(g * 255), round(b * 255))


def engine_color(key: str, default: str = '#767676') -> str:
    """Colour for engine or pipe *key*.

    Falls back to a neutral grey rather than to a palette position, so an
    engine nobody has assigned a colour to renders as visibly unassigned
    instead of borrowing another engine's identity.
    """
    return ENGINE_COLORS.get(key, default)


# --------------------------------------------------------------------------
# Idle classification
# --------------------------------------------------------------------------
#
# The dashboard's idle-time split: end-of-slot slack means the work
# finished early and the hardware is oversized for this load, inter-kernel gaps
# mean the work is serialised. Those two conclusions were drawn in green and
# red, dE 4.6 apart under deuteranopia, with the caption making colour the
# entire discriminator -- no hatch, no label, no number on the bars.
#
# Minimum pairwise CVD distance here is 25.2, and the gap band additionally
# carries a hatch so the distinction survives greyscale and photocopying.
IDLE_COLORS: Dict[str, str] = {
    'busy':  '#9ECAE1',   # context, not part of the discriminator
    'slack': '#0072B2',   # end-of-slot slack
    'inter': '#D55E00',   # inter-kernel gaps
}

#: Redundant encoding for the band that classification turns on. Colour alone is not
#: enough for a distinction a reader is asked to act on.
IDLE_HATCH: Dict[str, str] = {
    'inter': '/',
}


# --------------------------------------------------------------------------
# 5G channels
# --------------------------------------------------------------------------
#
# Category10, kept at the literal values the measurement dashboard has always
# drawn, so moving it here changes no pixel. Not rederived from a palette
# import: these are named identities now, and a Bokeh release that reorders
# Category10 would otherwise recolour every channel in the archive.
#
# This is a category scale, and eleven of them is well past what colour can
# separate under CVD -- the module docstring puts the ceiling around five or
# six. It is here for consistency across renderers, not because an
# eleven-way channel legend is legible; panels that turn on telling two
# channels apart have to direct-label them.
CHANNEL_COLORS: Dict[str, str] = {
    'PRACH':            '#1f77b4',
    'PDCCH':            '#ff7f0e',
    'PDCCH+CSIRS+SSB':  '#ff7f0e',
    'PUCCH':            '#2ca02c',
    'PDSCH':            '#d62728',
    'PUSCH':            '#9467bd',
    'CSIRS':            '#8c564b',
    'SSB':              '#e377c2',
    'SRS':              '#7f7f7f',
    'MAC':              '#bcbd22',
    'other':            '#17becf',
}


def channel_color(name: str, default: str = '#888888') -> str:
    """Colour for channel *name*, grey for one nobody has assigned."""
    return CHANNEL_COLORS.get(name, default)
