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

"""The scheduler-slot grid a capture was run on, and what each channel did in it.

A kernel timeline drawn on a bare microsecond axis answers "what ran". It
cannot answer "did this channel finish in time", because the deadline is not a
duration -- it is a duration *from a slot boundary*, and nothing in a kernel
trace says where the boundaries are. This module finds them, and then says
what each channel did between them.

Everything here is arithmetic over the kernel list the measurement document
already carries (``timeseries.kernels``: name, channel, start, end). It reads
no capture and draws nothing, so the analyzer can resolve the grid once and
store it, a renderer can resolve it again from an older document that predates
the field, and the comparison side can bin traffic on the same boundaries the
dashboard draws -- all from one implementation.

Where the boundaries come from
------------------------------
Four sources, best first, and the document records which one was used,
because they are not equally good and a reader is entitled to know:

``pacing-deadlines``
    The bench's pattern start. Every slot of the pattern ends in a
    ``delay_ns_wait_until``, so over the *whole* pass (not only the work
    window) the first of them closes slot 0, and slot 0 opens one median
    period before it -- snapped to the ``get_ptimer_kernel`` read nearest that
    instant, when the capture has one. Slot *k* is numbered from it rather
    than from wherever the work window happened to open. Over the air, the
    pattern start is Slot N, the pattern's first uplink slot
    (``reference.ota_slot_n_index``); later slots count on from it and wrap
    at the pattern length (:func:`ota_slot_number`). Needs the pass-wide marks
    (:func:`pacing_marks`); a document without them falls back to ``fence``.

``fence``
    The testbench's own boundary. ``delay_ns_wait_until`` spins until a
    wall-clock instant and is the kernel that holds a slot open to its
    deadline, so *its end is a slot boundary as the workload understands one*.
    Given several of them the phase is measured, not inferred. This is the
    case worth having, and the one :func:`residuals` then cross-checks.

``work-gap-fit``
    No fences in the capture. Fall back to the phase that cuts through the
    least work: real boundaries fall in the quiet gaps between slots, so the
    tiling that severs the fewest kernel-microseconds is the likeliest one.
    A fit, and labelled as one.

``window-origin``
    Neither. The grid starts where the work window starts. Drawn so the axis
    has slot numbers on it, and trusted for nothing else.

Why the residual is reported and not thresholded
------------------------------------------------
:func:`residuals` gives the distance from every fence to the nearest gridline.
Under the ``fence`` anchor those distances are the disagreement between the
fences and the single phase fitted through all of them -- which is to say, how
much the testbench's own boundaries drift against a fixed 500 us grid over the
captured window. A capture whose residuals are a microsecond has a real grid
and every per-slot number in it means what it says; one whose residuals are a
large fraction of the budget has slots that straddle boundaries, and the
deadline overlay drawn on it would be decoration.

The numbers are emitted and never compared against a limit. Where the line
between "aligned" and "not" falls is a judgement about how much error a
conclusion can carry, it differs per conclusion, and this is the measurement
half of the tool. The renderer prints the figure; the reader draws the line.
``compare/dram_slots.py`` made the same call for the same reason and this is
the implementation it now shares.

Exclusive and shared occupancy
------------------------------
:func:`channel_summary` splits each channel's time into the part where it had
the GPU to itself and the part where it overlapped another channel. This is
the same distinction a sample-counting profiler draws when it refuses to
attribute a device-wide counter to one of two concurrent channels, but taken
from the kernel intervals rather than from samples, so its resolution is the
timestamp resolution rather than the sampling period -- exact, and free.
"""
from __future__ import annotations

import math
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

__all__ = [
    'FENCE_KERNELS', 'WAIT_KERNELS', 'DELAY_KERNELS', 'TIMER_KERNELS',
    'DEFAULT_BUDGET_US',
    'kernel_role', 'tdd_slot_roles', 'pacing_marks', 'resolve', 'residuals',
    'slot_of', 'slot_span', 'slot_number', 'ota_slot_number', 'ota_kernel_slots', 'rollup', 'channel_summary',
    'concurrency_pairs', 'map_deadlines',
]

#: Spins until a wall-clock instant, so its *end* is a slot boundary the
#: workload chose rather than one it happened to reach. The only kernel here
#: whose timestamp is evidence about the grid.
FENCE_KERNELS: Tuple[str, ...] = (
    'delay_ns_wait_until',
)

#: Holds the timeline for a duration -- inter-iteration pacing, per-channel
#: start delay, and the delay proxy an offloaded channel runs in place of its
#: kernels. These occupy a lane without computing, which is a thing worth
#: drawing: a channel on an offload path launches one of these and no compute
#: at all, and a lane that merely looked empty would be read as a free channel
#: rather than a relocated one.
WAIT_KERNELS: Tuple[str, ...] = (
    'delay_kernel_us',
    'delaykernel',
    'sleep_kernel',
    'gpu_us_delay',
    'gpu_ms_delay',
)

#: Every pacing kernel, in the order ``nsys_slot_metrics`` wants them for its
#: trimming regex. Kept as one list here so the classifier the dashboard draws
#: with and the regex the analyzer trims with cannot come to disagree about
#: what a pacing kernel is.
DELAY_KERNELS: Tuple[str, ...] = WAIT_KERNELS + FENCE_KERNELS

#: Reads the GPU timer at the instant the bench opens its pattern. Its
#: midpoint is the mark the pattern-start reference snaps to; it is not
#: pacing, so it stays out of DELAY_KERNELS and the trim is unchanged.
TIMER_KERNELS: Tuple[str, ...] = (
    'get_ptimer_kernel',
)

#: The empty node at the head of each launched CUDA graph. A channel that
#: runs one graph per instance starts every instance with one, including
#: instances launched back to back with no pacing wait between them.
GRAPH_HEAD_KERNELS: Tuple[str, ...] = (
    'graphs_empty_kernel',
)

#: 5G numerology 1. Used only when a document records no ``slot_budget_us``,
#: and the resolved grid says ``budget_source='default'`` when it was.
DEFAULT_BUDGET_US = 500.0

#: How finely the gap fit searches the phase space, when there are no fences
#: to measure it from. Not a tuned constant: it is the resolution of a search,
#: and the only thing a different value changes is how close the answer gets
#: to the one an exhaustive search would return.
_PHASE_STEPS = 400


def kernel_role(name: Any, pacing_rx: Optional['re.Pattern[str]'] = None) -> str:
    """``'fence'``, ``'wait'`` or ``'work'`` for a kernel called *name*.

    Fence before wait: ``delay_ns_wait_until`` would match neither of the
    wait spellings, but the ordering is stated rather than relied upon.
    *pacing_rx* is the workload's own pacing set: a kernel it matches that is
    none of the above is a ``'wait'``, never a fence, since only a fence's
    end is read as a slot boundary.
    """
    n = str(name or '').lower()
    if any(s in n for s in FENCE_KERNELS):
        return 'fence'
    if any(s in n for s in WAIT_KERNELS):
        return 'wait'
    if pacing_rx is not None and pacing_rx.search(str(name or '')):
        return 'wait'
    return 'work'


def _role(k: Dict[str, Any]) -> str:
    """The role the analyzer recorded for kernel *k*, else one from its name."""
    return k.get('role') or kernel_role(k.get('name'))


def tdd_slot_roles(
    pattern: Optional[str], n_slots: int
) -> Tuple[List[Optional[str]], Optional[str]]:
    """Per-slot 'D' / 'S' / 'U' roles from a TDD pattern string.

    ``pattern`` is the workload-style pattern name (e.g. ``dddsuudddd``); each
    character is one slot's role. Returns ``(roles, reason)`` where *reason*
    is None on success and otherwise says why the slots could not be labelled.

    Labelling requires the resolved slot count to match the pattern length
    exactly. When slot windows were *inferred* from a pattern-wide NVTX range
    the count can come out one or two short, and a shifted pattern would
    mislabel every slot -- attributing uplink work to a downlink slot is worse
    than leaving the role blank, so this declines instead of guessing.
    """
    if n_slots <= 0:
        return [], "no slots resolved"
    if not pattern:
        return [None] * n_slots, "no tdd_pattern configured (FDD or unknown)"
    chars = [c for c in str(pattern).lower() if c in ("d", "s", "u")]
    if not chars:
        return [None] * n_slots, f"tdd_pattern {pattern!r} has no D/S/U slots"
    if len(chars) != n_slots:
        return ([None] * n_slots,
                f"resolved {n_slots} slot window(s) but tdd_pattern "
                f"{pattern!r} has {len(chars)}; emit one NVTX range per slot "
                f"to label roles reliably")
    return [c.upper() for c in chars], None


def _num(x: Any) -> Optional[float]:
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else f


def _interval(k: Dict[str, Any]) -> Optional[Tuple[float, float]]:
    t0 = _num(k.get('t0_us'))
    t1 = _num(k.get('t1_us'))
    if t0 is None or t1 is None or t1 < t0:
        return None
    return t0, t1


def _union(spans: Iterable[Tuple[float, float]]) -> float:
    """Total length covered by *spans*, counting overlap once."""
    ordered = sorted(s for s in spans if s[1] > s[0])
    total = 0.0
    cur_s = cur_e = None
    for s, e in ordered:
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        elif e > cur_e:
            cur_e = e
    if cur_e is not None:
        total += cur_e - cur_s
    return total


def _fence_ends(kernels: Sequence[Dict[str, Any]]) -> List[float]:
    out = []
    for k in kernels or []:
        if _role(k) != 'fence':
            continue
        t1 = _num(k.get('t1_us'))
        if t1 is not None:
            out.append(t1)
    return sorted(out)


def _circular_phase(marks: Sequence[float], budget: float) -> float:
    """The phase, in ``(-budget/2, budget/2]``, that *marks* agree on.

    A plain mean of ``mark % budget`` is wrong at the wrap: fences landing at
    0.2 and 499.8 us on a 500 us budget are 0.4 us apart and average to 250,
    which is the one phase no fence is anywhere near. Averaging the unit
    vectors instead puts the answer back between them.

    Returned signed rather than in ``[0, budget)`` because a boundary a
    fraction of a microsecond *before* the work window opens is the ordinary
    case -- the window starts at the first work kernel, which lands just after
    the fence that released it -- and calling that phase 499.7 would push the
    whole grid a slot to the right.
    """
    if not marks:
        return 0.0
    two_pi = 2.0 * math.pi
    sx = sum(math.cos(two_pi * (m % budget) / budget) for m in marks)
    sy = sum(math.sin(two_pi * (m % budget) / budget) for m in marks)
    if abs(sx) < 1e-12 and abs(sy) < 1e-12:
        # The marks are spread evenly around the circle and have no mean
        # direction; there is no phase to report, so do not invent one.
        return 0.0
    phase = math.atan2(sy, sx) / two_pi * budget
    # atan2 gives (-budget/2, budget/2] already; normalise defensively so a
    # caller can rely on the range rather than on this identity.
    return ((phase + budget / 2.0) % budget) - budget / 2.0


def _gap_fit_phase(kernels: Sequence[Dict[str, Any]],
                   budget: float) -> Optional[float]:
    """The phase whose boundaries cut through the least work, or None.

    The same argument ``nsys_slot_metrics._best_slot_phase`` makes about
    tiling an NVTX range, applied to the kernel list instead of to interval
    arrays: slot boundaries fall in the quiet between slots, so the tiling
    that severs the fewest kernel-microseconds is the likeliest one.

    None when there is no work to fit against, which is a different answer
    from a fitted zero and has to stay distinguishable from it: the grid
    records which of the two it got.
    """
    spans: List[Tuple[float, float]] = []
    for k in kernels or []:
        if _role(k) != 'work':
            continue
        iv = _interval(k)
        if iv and iv[1] > iv[0]:
            spans.append(iv)
    if not spans or budget <= 0:
        return None
    step = budget / _PHASE_STEPS
    best_phase, best_cut = 0.0, None
    for i in range(_PHASE_STEPS):
        phase = i * step
        cut = 0.0
        for s, e in spans:
            first = math.floor((s - phase) / budget) + 1
            last = math.ceil((e - phase) / budget) - 1
            for n in range(int(first), int(last) + 1):
                b = phase + n * budget
                if s < b < e:
                    cut += min(b - s, e - b)
        if best_cut is None or cut < best_cut:
            best_phase, best_cut = phase, cut
        if best_cut == 0.0:
            break
    return ((best_phase + budget / 2.0) % budget) - budget / 2.0


def residuals(kernels: Sequence[Dict[str, Any]], budget_us: float,
              phase_us: float = 0.0) -> List[float]:
    """Each fence's distance to the nearest gridline of the resolved grid, in us.

    The cross-check on everything else here. Under the fence anchor these are
    the fences' disagreement with the single phase fitted through them, so a
    short list of short numbers means the workload's own boundaries and the
    drawn grid are the same boundaries.
    """
    if not budget_us or budget_us <= 0:
        return []
    out = []
    for end in _fence_ends(kernels):
        off = (end - phase_us) % budget_us
        out.append(min(off, budget_us - off))
    return out


def _median(values: Sequence[float]) -> Optional[float]:
    if not values:
        return None
    s = sorted(values)
    mid = len(s) // 2
    return s[mid] if len(s) % 2 else 0.5 * (s[mid - 1] + s[mid])


def pacing_marks(names: Sequence[Any], starts_ns: Sequence[Any],
                 ends_ns: Sequence[Any], origin_ns: float) -> Dict[str, List[float]]:
    """Fence ends and timer midpoints over a whole pass, in us from *origin_ns*.

    Taken from the untrimmed kernel list: the work window drops the leading
    and trailing pacing, and with it the first deadline of the pattern, which
    is the one the pattern-start reference is measured from.
    """
    deadlines: List[float] = []
    timers: List[float] = []
    for nm, s, e in zip(list(names if names is not None else []),
                        list(starts_ns if starts_ns is not None else []),
                        list(ends_ns if ends_ns is not None else [])):
        n = str(nm or '').lower()
        if any(f in n for f in FENCE_KERNELS):
            deadlines.append((float(e) - origin_ns) / 1000.0)
        elif any(t in n for t in TIMER_KERNELS):
            timers.append(((float(s) + float(e)) / 2.0 - origin_ns) / 1000.0)
    return {'deadlines_us': sorted(deadlines), 'timers_us': sorted(timers)}


def _pattern_start(marks: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Slot 0's opening instant from pass-wide pacing marks, or None.

    One median deadline period before the first deadline, moved to the
    nearest timer read when there is one; ``snap_us`` is how far it moved,
    the agreement between the two marks, reported rather than judged.
    """
    dl = sorted(v for v in ((_num(x) for x in (marks or {}).get('deadlines_us') or []))
                if v is not None)
    if len(dl) < 2:
        return None
    period = _median([b - a for a, b in zip(dl, dl[1:])])
    if not period or period <= 0:
        return None
    extrapolated = dl[0] - period
    timers = [v for v in ((_num(x) for x in (marks or {}).get('timers_us') or []))
              if v is not None]
    t0 = min(timers, key=lambda t: abs(t - extrapolated)) if timers else extrapolated
    return {
        'method': 'deadline-extrapolation+timer' if timers else 'deadline-extrapolation',
        't0_us': t0,
        'period_us': period,
        'n_deadlines': len(dl),
        'n_timers': len(timers),
        'snap_us': abs(t0 - extrapolated) if timers else None,
    }


def _roles_from(pattern: Optional[str], first: int,
                n_slots: int) -> Tuple[List[Optional[str]], Optional[str]]:
    """Roles for slots numbered from the pattern start, *first* being slot 0's index."""
    if not pattern:
        return [None] * n_slots, "no tdd_pattern configured (FDD or unknown)"
    chars = [c.upper() for c in str(pattern).lower() if c in ('d', 's', 'u')]
    if not chars:
        return [None] * n_slots, f"tdd_pattern {pattern!r} has no D/S/U slots"
    return [chars[(first + i) % len(chars)] for i in range(n_slots)], None


def _circular_distance(a: float, b: float, period: float) -> float:
    d = (a - b) % period
    return min(d, period - d)


def resolve(kernels: Sequence[Dict[str, Any]],
            budget_us: Optional[float],
            window_us: Optional[float],
            tdd_pattern: Optional[str] = None,
            marks: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """The slot grid a capture's work window sits on, or None if there is none.

    None when no slot budget is resolvable or the window is shorter than one
    slot: a grid with no second boundary in it is a pair of axis limits, and
    drawing slot numbers on it would assert a structure the capture cannot
    support.

    Slot *i* spans ``[phase + i*budget, phase + (i+1)*budget)``. Slots that
    overlap the window at all are counted, because the last one is where a
    late channel would be and dropping it would hide exactly the case the
    grid exists to show; ``n_whole`` says how many are complete and
    ``tail_us`` how much of the last one the window covers.

    With pass-wide *marks* (:func:`pacing_marks`) holding two or more
    deadlines, the grid is the ``pacing-deadlines`` one: slot 0 opens at the
    pattern start, ``first_index`` is the pattern slot the first drawn slot
    is, and roles follow the pattern from there. Without them the result is
    the fence/fit grid, unchanged.
    """
    window = _num(window_us)
    if window is None or window <= 0:
        return None
    budget = _num(budget_us)
    source = 'config.slot_budget_us'
    if budget is None or budget <= 0:
        budget, source = DEFAULT_BUDGET_US, 'default'
    if window < budget:
        return None

    fences = _fence_ends(kernels)
    ref = _pattern_start(marks)
    if ref is not None:
        return _resolve_from_pattern_start(kernels, budget, source, window,
                                           tdd_pattern, fences, ref)
    if fences:
        phase = _circular_phase(fences, budget)
        anchor = 'fence'
    else:
        fitted = _gap_fit_phase(kernels, budget)
        phase = fitted if fitted is not None else 0.0
        anchor = 'work-gap-fit' if fitted is not None else 'window-origin'

    # Slots overlapping [0, window). Slot 0 opens at `phase`, which is at or
    # just before zero whenever the window was trimmed to the first work
    # kernel, so the first slot is the one the window opens inside.
    first = math.floor((0.0 - phase) / budget)
    last = math.ceil((window - phase) / budget) - 1
    n_slots = max(1, int(last - first + 1))
    origin = phase + first * budget
    # A window that ends a hair past a boundary leaves a sliver of a slot
    # after the last kernel, and drawing it puts an empty lane on the axis
    # that the capture has nothing to say about. Keep the slots the capture
    # actually observed -- the ones some kernel started in. This is counting,
    # not a tolerance: an empty trailing slot is dropped whether it is a
    # microsecond wide or a full budget.
    starts = [iv[0] for iv in (_interval(k) for k in kernels or []) if iv]
    if starts:
        occupied = int(math.floor((max(starts) - origin) / budget)) + 1
        n_slots = max(1, min(n_slots, occupied))
    covered = (min(window, origin + n_slots * budget)
               - (origin + (n_slots - 1) * budget))
    n_whole = n_slots - (1 if covered < budget - 1e-9 else 0)

    roles, reason = tdd_slot_roles(tdd_pattern, n_slots)
    if reason and tdd_pattern and n_whole != n_slots:
        # One partial slot at the end is the ordinary shape of a work window
        # -- it closes on the last work kernel, not on a boundary -- and
        # refusing to label nine whole slots because a tenth is a fragment
        # costs the reader the labels on the nine. Label the whole ones and
        # leave the fragment blank, which is what it is.
        whole_roles, whole_reason = tdd_slot_roles(tdd_pattern, n_whole)
        if whole_reason is None:
            roles = whole_roles + [None] * (n_slots - n_whole)
            reason = (f'the last of {n_slots} slot(s) is a {covered:.3g} us '
                      f'fragment of a {budget:.0f} us slot and is left '
                      f'unlabelled; the {n_whole} whole slots carry '
                      f'{tdd_pattern!r}')

    res = residuals(kernels, budget, origin)
    return {
        'budget_us': budget,
        'budget_source': source,
        'anchor': anchor,
        'origin_us': origin,
        'phase_us': phase,
        'n_slots': n_slots,
        'n_whole': n_whole,
        'tail_us': covered if covered < budget - 1e-9 else None,
        'window_us': window,
        'roles': roles,
        'roles_reason': reason,
        'n_fences': len(fences),
        'residual_us': res,
        'residual_max_us': max(res) if res else None,
        'residual_median_us': _median(res),
    }


def _resolve_from_pattern_start(kernels: Sequence[Dict[str, Any]], budget: float,
                                source: str, window: float,
                                tdd_pattern: Optional[str], fences: List[float],
                                ref: Dict[str, Any]) -> Dict[str, Any]:
    """The grid numbered from the pattern start in *ref*.

    The first drawn slot is the one the earliest kernel other than the timer
    read starts in. The timer read straddles the pattern start by
    construction, and counting it opened a sliver slot before slot 0.
    """
    t0 = float(ref['t0_us'])
    starts = [iv[0] for iv in (_interval(k) for k in kernels or []) if iv]
    real = [iv[0] for k, iv in ((k, _interval(k)) for k in kernels or [])
            if iv and not any(t in str(k.get('name') or '').lower() for t in TIMER_KERNELS)]
    earliest = min(real) if real else 0.0
    first = int(math.floor((earliest - t0) / budget))
    origin = t0 + first * budget
    last = math.ceil((window - origin) / budget) - 1
    n_slots = max(1, int(last + 1))
    if starts:
        occupied = int(math.floor((max(starts) - origin) / budget)) + 1
        n_slots = max(1, min(n_slots, occupied))
    covered = (min(window, origin + n_slots * budget)
               - (origin + (n_slots - 1) * budget))
    n_whole = n_slots - (1 if covered < budget - 1e-9 else 0)
    roles, reason = _roles_from(tdd_pattern, first, n_slots)
    reference = dict(ref)
    reference['fit_disagreement_us'] = (
        _circular_distance(t0, _circular_phase(fences, budget), budget)
        if fences else None)
    # Over the air, the pattern start is Slot N, the pattern's first uplink
    # slot; later slots count on from it and wrap at the pattern length.
    # Without a pattern there is no U to find and no over-the-air numbering.
    letters = [c for c in str(tdd_pattern or '').lower() if c in ('d', 's', 'u')]
    reference['ota_slot_n_index'] = letters.index('u') if 'u' in letters else None
    reference['ota_period_slots'] = len(letters) if 'u' in letters else None
    reference['ota_pattern'] = ''.join(letters) if 'u' in letters else None
    res = residuals(kernels, budget, origin)
    return {
        'budget_us': budget,
        'budget_source': source,
        'anchor': 'pacing-deadlines',
        'origin_us': origin,
        'phase_us': ((t0 + budget / 2.0) % budget) - budget / 2.0,
        'first_index': first,
        'reference': reference,
        'n_slots': n_slots,
        'n_whole': n_whole,
        'tail_us': covered if covered < budget - 1e-9 else None,
        'window_us': window,
        'roles': roles,
        'roles_reason': reason,
        'n_fences': len(fences),
        'residual_us': res,
        'residual_max_us': max(res) if res else None,
        'residual_median_us': _median(res),
    }


def slot_number(grid: Optional[Dict[str, Any]], index: int) -> int:
    """The pattern slot drawn slot *index* is: counted from the pattern start
    when the grid has one, else the drawn index itself."""
    return int((grid or {}).get('first_index') or 0) + int(index)


def ota_slot_number(grid: Optional[Dict[str, Any]], index: int) -> Optional[int]:
    """The over-the-air slot drawn slot *index* falls in: the pattern start is
    Slot N (``reference.ota_slot_n_index``), counting on and wrapping at the
    pattern length. ``None`` when the grid has no over-the-air reference."""
    ref = (grid or {}).get('reference') or {}
    n, period = ref.get('ota_slot_n_index'), ref.get('ota_period_slots')
    if n is None or not period:
        return None
    return (int(n) + slot_number(grid, index)) % int(period)


#: Channels whose work in scheduler slot k is for over-the-air slot
#: ``ota_slot_number(k) + DL_LEAD_SLOTS``: the bench prepares downlink two
#: slots ahead of the air.
DL_CHANNELS: Tuple[str, ...] = ('PDSCH', 'PDCCH', 'SSB', 'PBCH', 'CSIRS', 'CSI-RS')
DL_LEAD_SLOTS = 2
#: Uplink channels launched once per uplink slot: the j-th instance in the
#: window is for the pattern's j-th U slot.
UL_CHANNELS: Tuple[str, ...] = ('PUSCH', 'PUCCH', 'SRS')
#: PRACH runs once, for the pattern's last U slot.
PRACH_CHANNELS: Tuple[str, ...] = ('PRACH',)


def ota_kernel_slots(kernels: Sequence[Dict[str, Any]],
                     grid: Optional[Dict[str, Any]]) -> List[Optional[int]]:
    """The over-the-air slot each kernel's work is for, or ``None``.

    Downlink is read from the scheduler slot the kernel starts in, two slots
    ahead. Uplink cannot be: one instance's kernels spread over two or three
    scheduler slots, so the slot a kernel starts in says nothing about which
    instance it belongs to. Each uplink channel instead splits into instances
    at its own pacing waits and at each graph-head kernel -- PUCCH launches
    its second instance straight after the first, with no wait between -- and
    a run that is only the pattern-start timer read is none. Pacing kernels,
    and channels outside the three families, get ``None``.
    """
    out: List[Optional[int]] = [None] * len(kernels or [])
    ref = (grid or {}).get('reference') or {}
    n, period = ref.get('ota_slot_n_index'), ref.get('ota_period_slots')
    if not grid or n is None or not period:
        return out
    ups = [i for i, c in enumerate(str(ref.get('ota_pattern') or '')) if c == 'u']
    ups = ups or [int(n)]
    by_ch: Dict[str, List[int]] = {}
    for j, k in enumerate(kernels):
        if _num(k.get('t0_us')) is None:
            continue
        by_ch.setdefault(str(k.get('channel') or 'other').upper(), []).append(j)
    for ch, idx in by_ch.items():
        idx.sort(key=lambda j: float(kernels[j]['t0_us']))
        if ch in DL_CHANNELS:
            for j in idx:
                if _role(kernels[j]) != 'work':
                    continue
                s = slot_of(grid, float(kernels[j]['t0_us']))
                out[j] = (ota_slot_number(grid, s) + DL_LEAD_SLOTS) % int(period)
            continue
        if ch not in UL_CHANNELS and ch not in PRACH_CHANNELS:
            continue
        def named(j: int, which: Tuple[str, ...]) -> bool:
            return any(t in str(kernels[j].get('name') or '').lower() for t in which)
        runs: List[List[int]] = [[]]
        for j in idx:
            if _role(kernels[j]) != 'work':
                if runs[-1]:
                    runs.append([])
                continue
            if named(j, GRAPH_HEAD_KERNELS) and runs[-1]:
                runs.append([])
            runs[-1].append(j)
        runs = [r for r in runs if any(not named(j, TIMER_KERNELS) for j in r)]
        for m, r in enumerate(runs):
            slot = ups[-1] if ch in PRACH_CHANNELS else ups[m % len(ups)]
            for j in r:
                out[j] = slot
    return out




def slot_span(grid: Dict[str, Any], index: int) -> Tuple[float, float]:
    """``(start, end)`` of slot *index*, in the timeline's own microseconds."""
    origin = float(grid.get('origin_us') or 0.0)
    budget = float(grid.get('budget_us') or DEFAULT_BUDGET_US)
    return origin + index * budget, origin + (index + 1) * budget


def slot_of(grid: Dict[str, Any], t_us: float) -> int:
    """Which slot *t_us* falls in, clamped to the resolved range."""
    origin = float(grid.get('origin_us') or 0.0)
    budget = float(grid.get('budget_us') or DEFAULT_BUDGET_US)
    n = int(grid.get('n_slots') or 1)
    return max(0, min(n - 1, int(math.floor((t_us - origin) / budget))))


def map_deadlines(channel_tokens: Iterable[str],
                  detail: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Match latency-sweep channel names to kernel-trace channel tokens.

    The sweep names channels the way the testbench's latency report does
    (``PUSCH1``, ``PUCCH2``, ``PDCCH+CSI-RS``); kernels are attributed to the
    coarser token the trace can support (``PUSCH``, ``PUCCH``, ``PDCCH``). One
    kernel token can therefore carry several budgets, and which of its slots
    belongs to which occurrence is not something the kernel trace knows -- the
    mapping lives in the testbench YAML, not in the capture.

    So every budget that maps is carried and ``ambiguous`` says when there was
    more than one. A consumer can draw them all and mark the tightest; it must
    not silently pick one, because picking the tight one reports a
    second-occurrence slot as late against a budget it never had, and picking
    the loose one hides a real miss.

    Lives here rather than in the analyzer because the renderer needs the same
    mapping to reconstruct the overlay for a report written before the
    analyzer emitted one, and two copies of a name-matching rule is two rules.
    """
    if not detail:
        return {}
    out: Dict[str, Any] = {}
    for tok in sorted({str(t) for t in channel_tokens if t}):
        nt = _alnum(tok)
        hits = []
        for name, entry in (detail or {}).items():
            dl = _num((entry or {}).get('deadline_us'))
            if dl is None:
                continue
            nn = _alnum(name)
            # Substring either way: the kernel token can be the coarser name
            # (PUSCH vs PUSCH1) or the finer one (PDCCH+CSIRS+SSB vs
            # PDCCH+CSI-RS), and both are the same channel.
            if nt and nn and (nt in nn or nn in nt):
                hits.append((dl, str(name), entry))
        if not hits:
            continue
        hits.sort()
        tails = [_num(h[2].get('pq_us')) for h in hits]
        tails = [t for t in tails if t is not None]
        # The bench's own count of how often this channel missed, carried
        # alongside the budget because it is the only statement about lateness
        # in the whole report that measures the same thing the budget is
        # written against. A kernel trace can say when a channel's last launch
        # ended relative to a slot boundary; it cannot say when the channel's
        # own clock started, so a "late" derived from the trace is a different
        # quantity wearing the same word.
        over = [int(v) for v in ((h[2].get('violations') or {}).get('n_over')
                                 for h in hits) if isinstance(v, int)]
        n = [int(v) for v in ((h[2].get('violations') or {}).get('n')
                              for h in hits) if isinstance(v, int)]
        out[tok] = {
            'deadline_us': hits[0][0],
            'deadline_max_us': hits[-1][0],
            'pq_us': max(tails) if tails else None,
            'violations_over': sum(over) if over else None,
            'violations_n': sum(n) if n else None,
            'sources': [h[1] for h in hits],
            'ambiguous': len(hits) > 1,
        }
    return out


def _alnum(s: Any) -> str:
    """*s* upper-cased with everything but letters and digits dropped."""
    return ''.join(c for c in str(s).upper() if c.isalnum())


def rollup(kernels: Sequence[Dict[str, Any]],
           grid: Dict[str, Any]) -> Dict[str, Dict[int, Dict[str, Any]]]:
    """``channel -> slot index -> what that channel did in that slot``.

    Per entry: how many kernels, when the channel first and last held the GPU
    relative to the slot's own start, and how much of the slot it was busy
    (union, so two concurrent kernels of one channel count once).

    ``finish_us`` is the measurement a deadline is read against: the offset
    from the slot boundary to the channel's last kernel end. Kernels are
    assigned to the slot their *start* falls in, so a kernel that runs past a
    boundary is counted against the slot that launched it -- which is the slot
    whose deadline it was working towards, and makes ``finish_us`` exceed the
    budget exactly when the work overran, rather than splitting the overrun
    across two slots where neither looks late.

    ``gap_us`` is the idle time inside the channel's own span in this slot:
    ``occupied_us`` (first launch to last) minus ``busy_us`` (the union of
    the launches). It is the one thing the utilization panels cannot show,
    because a channel that is stalled and a channel that has finished both
    contribute nothing to a counter -- and the tab's own caption already
    promises to diagnose a launch-latency or serialization bound, which is
    this number.

    It has to be computed per slot rather than per window. Across the window
    a channel's "gap" is dominated by the slots it legitimately sits out: on
    the GB203 sweep PDCCH's median window-level gap is 490 µs, which is not
    a stall, it is "PDCCH runs once per slot". Confined to the slot the
    measure separates PDSCH and PDCCH, which are back-to-back, from the
    uplink channels, which are not.

    What it cannot do is say *why* the channel was idle. Waiting for a
    launch, waiting on a dependency and waiting for uplink symbols to arrive
    over fronthaul are one number here, and the third is correct behaviour
    rather than a cost. So this is reported per channel and left to a reader
    who knows which channels wait on data.
    """
    out: Dict[str, Dict[int, Dict[str, Any]]] = {}
    if not grid:
        return out
    n = int(grid.get('n_slots') or 0)
    spans: Dict[Tuple[str, int], List[Tuple[float, float]]] = {}
    for k in kernels or []:
        if _role(k) != 'work':
            continue
        iv = _interval(k)
        if iv is None:
            continue
        ch = str(k.get('channel') or 'other')
        i = slot_of(grid, iv[0])
        if i < 0 or i >= n:
            continue
        spans.setdefault((ch, i), []).append(iv)
    for (ch, i), ivs in spans.items():
        s0, _s1 = slot_span(grid, i)
        first = min(a for a, _b in ivs)
        last = max(b for _a, b in ivs)
        busy = _union(ivs)
        out.setdefault(ch, {})[i] = {
            'n_kernels': len(ivs),
            'start_us': first - s0,
            'finish_us': last - s0,
            'busy_us': busy,
            'occupied_us': last - first,
            'gap_us': max(0.0, (last - first) - busy),
        }
    return out


def _occupancy(kernels: Sequence[Dict[str, Any]]
               ) -> Tuple[Dict[str, float], Dict[str, float],
                          Dict[Tuple[str, str], float]]:
    """Exclusive time, shared time, and pairwise overlap, per channel.

    One sweep over the interval endpoints. Between two consecutive endpoints
    the set of running channels does not change, so that slice is exclusive to
    one channel or shared among however many are in it, and every pair in the
    set overlaps for its length.
    """
    events: List[Tuple[float, int, str]] = []
    for k in kernels or []:
        if _role(k) != 'work':
            continue
        iv = _interval(k)
        if iv is None or iv[1] <= iv[0]:
            continue
        ch = str(k.get('channel') or 'other')
        events.append((iv[0], 1, ch))
        events.append((iv[1], -1, ch))
    events.sort(key=lambda e: (e[0], -e[1]))
    exclusive: Dict[str, float] = {}
    shared: Dict[str, float] = {}
    pairs: Dict[Tuple[str, str], float] = {}
    live: Dict[str, int] = {}
    prev: Optional[float] = None
    for t, delta, ch in events:
        if prev is not None and t > prev:
            active = sorted(c for c, n in live.items() if n > 0)
            if len(active) == 1:
                exclusive[active[0]] = exclusive.get(active[0], 0.0) + (t - prev)
            elif len(active) > 1:
                for c in active:
                    shared[c] = shared.get(c, 0.0) + (t - prev)
                for a in range(len(active)):
                    for b in range(a + 1, len(active)):
                        key = (active[a], active[b])
                        pairs[key] = pairs.get(key, 0.0) + (t - prev)
        live[ch] = live.get(ch, 0) + delta
        prev = t
    return exclusive, shared, pairs


def concurrency_pairs(kernels: Sequence[Dict[str, Any]],
                      limit: int = 6) -> List[Dict[str, Any]]:
    """The channel pairs that most often ran at the same time, longest first.

    Which channels contend is the question a device-wide counter cannot
    answer and this can: the counter is one number for the whole GPU, so a
    sample taken while two channels ran belongs to neither, whereas two kernel
    intervals either overlap or they do not.
    """
    _exc, _shr, pairs = _occupancy(kernels)
    ranked = sorted(pairs.items(), key=lambda kv: -kv[1])[:limit]
    return [{'channels': [a, b], 'overlap_us': v} for (a, b), v in ranked]


def channel_summary(kernels: Sequence[Dict[str, Any]],
                    grid: Optional[Dict[str, Any]] = None,
                    deadlines: Optional[Dict[str, Any]] = None,
                    ) -> List[Dict[str, Any]]:
    """One row per channel: how much of the machine it asked for, and when.

    ``busy_us`` is the channel's own union of kernel time -- how long it held
    the GPU at all. ``gpu_equiv_us`` weights each launch by its **SM breadth**
    (the fraction of the device its grid can cover, carried per kernel as
    ``breadth``), because holding the GPU is not the same as using it: a
    three-CTA kernel and a full-occupancy kernel of equal duration occupy the
    same span of the timeline and ask for very different amounts of machine.
    Absent breadth, ``gpu_equiv_us`` degrades to ``busy_us`` -- the union, not
    the sum of durations. Summing them would have a channel with two of its
    own kernels in flight asking for two GPUs, which is the very error the
    breadth weighting exists to avoid, arriving by the back door on exactly
    the captures that cannot measure it. ``breadth_known`` says which of the
    two a row is, so a silent 1.0 never passes as a measurement.

    ``worst_finish_us`` is the latest the channel's work ended in any slot,
    measured from that slot's own boundary. It is **not** the latency the
    testbench measures against ``deadline_us``, and the two must not be
    subtracted: the bench starts its clock at the channel's own start delay,
    which lives in the bench configuration and never reaches a capture, so
    this figure carries that delay inside it and is larger by however much it
    is. ``pq_us`` and ``violations_over`` are the bench's own tail and miss
    count, carried through unchanged, and they are what a statement about
    lateness has to be made from.

    ``gap_frac`` and ``fill_mean`` are the two ways a channel can be slower
    than its kernels: it was not running one (``gap_frac``, the share of its
    time in-slot spent between launches -- see :func:`rollup`), or the one it
    was running did not fill an SM (``fill_mean``, duration-weighted, with
    ``limiter`` naming the per-SM budget that stopped it). They are separate
    columns because they point at different fixes and neither implies the
    other.
    """
    exclusive, shared, _pairs = _occupancy(kernels)
    per_ch: Dict[str, Dict[str, Any]] = {}
    for k in kernels or []:
        role = _role(k)
        iv = _interval(k)
        # Fences belong to the grid, not to a channel: they carry no channel
        # token, and admitting them here conjured an empty 'other' row on
        # every capture that had any. The timer read is the same kind of
        # scaffolding, but stays a 'work' role: the grid is fitted to it.
        if (iv is None or role == 'fence'
                or any(t in str(k.get('name') or '').lower() for t in TIMER_KERNELS)):
            continue
        ch = str(k.get('channel') or 'other')
        row = per_ch.setdefault(ch, {
            'channel': ch, 'n_kernels': 0, 'n_waits': 0, 'spans': [],
            'plain_spans': [], 'gpu_equiv_us': 0.0, 'breadth_known': False,
            'breadth_num': 0.0, 'breadth_den': 0.0,
            'fill_num': 0.0, 'fill_den': 0.0, 'limiter_us': {},
        })
        dur = iv[1] - iv[0]
        if role == 'wait':
            row['n_waits'] += 1
            continue
        row['n_kernels'] += 1
        row['spans'].append(iv)
        b = _num(k.get('breadth'))
        if b is None:
            row['plain_spans'].append(iv)
        else:
            row['breadth_known'] = True
            row['gpu_equiv_us'] += dur * max(0.0, min(1.0, b))
            row['breadth_num'] += dur * max(0.0, min(1.0, b))
            row['breadth_den'] += dur
        # Duration-weighted, because a channel's SM fill is a property of the
        # kernels it spends its time in, not of the kernels it has. A long
        # kernel at 12% fill and a 2 µs one at 100% do not average to 56%.
        occ = k.get('occupancy') or {}
        fill = _num(occ.get('fill'))
        if fill is not None:
            row['fill_num'] += dur * fill
            row['fill_den'] += dur
            lim = str(occ.get('limiter') or '')
            if lim:
                row['limiter_us'][lim] = row['limiter_us'].get(lim, 0.0) + dur

    roll = rollup(kernels, grid) if grid else {}
    dl = deadlines or {}
    by_upper = {str(k).upper(): v for k, v in dl.items()}

    rows = []
    for r in per_ch.values():
        # Launches with no geometry contribute their union rather than their
        # sum: without breadth there is nothing to distinguish two concurrent
        # kernels of one channel from one, and adding them reports a channel
        # asking for more GPU than exists.
        r['gpu_equiv_us'] += _union(r['plain_spans'])
    total_equiv = sum(r['gpu_equiv_us'] for r in per_ch.values()) or 1.0
    for ch, r in per_ch.items():
        slots = roll.get(ch) or {}
        finishes = [s['finish_us'] for s in slots.values()]
        occupied = sum(s['occupied_us'] for s in slots.values())
        gap = sum(s['gap_us'] for s in slots.values()) if slots else None
        entry = by_upper.get(ch.upper()) or {}
        # The limiter that held back the most kernel-time, not the most
        # kernels: a channel whose one long kernel is register-bound and
        # whose twenty short ones are warp-bound is register-bound.
        lim = max(r['limiter_us'], key=lambda k: r['limiter_us'][k]) \
            if r['limiter_us'] else None
        rows.append({
            'channel': ch,
            'n_kernels': r['n_kernels'],
            'n_waits': r['n_waits'],
            'busy_us': _union(r['spans']),
            'gpu_equiv_us': r['gpu_equiv_us'],
            'share': r['gpu_equiv_us'] / total_equiv,
            'breadth_known': r['breadth_known'],
            'breadth_mean': (r['breadth_num'] / r['breadth_den']
                             if r['breadth_den'] > 0 and r['breadth_known']
                             else None),
            'exclusive_us': exclusive.get(ch, 0.0),
            'shared_us': shared.get(ch, 0.0),
            'n_slots_active': len(slots),
            'gap_us': gap,
            # Of the time the channel held the slot, the fraction it was not
            # running anything. Normalised because the absolute gap scales
            # with how long the channel is resident, which is the thing it
            # would otherwise be confused with.
            'gap_frac': (gap / occupied) if occupied > 0 else None,
            'fill_mean': (r['fill_num'] / r['fill_den']
                          if r['fill_den'] > 0 else None),
            'limiter': lim,
            'worst_finish_us': max(finishes) if finishes else None,
            'deadline_us': _num(entry.get('deadline_us')),
            'pq_us': _num(entry.get('pq_us')),
            'violations_over': entry.get('violations_over'),
            'violations_n': entry.get('violations_n'),
            'ambiguous': bool(entry.get('ambiguous')),
        })
    rows.sort(key=lambda r: -r['gpu_equiv_us'])
    return rows
