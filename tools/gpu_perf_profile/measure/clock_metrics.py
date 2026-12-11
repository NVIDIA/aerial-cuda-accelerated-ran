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

"""Requested-versus-achieved GPU clock verification.

Pure measurement layer: a requested clock, an observed clock distribution, and
the arithmetic between them. No policy on what counts as an acceptable
deviation.

Why verify at all
-----------------
Every frequency-sensitivity claim this tool makes, and every per-load-point
comparison, assumes the clock was the same at each load point. Nothing checked
that. A run pinned with ``--freq 1610`` can still sit below its request the
whole time (the requested point is not selectable and snaps to a neighbour) or
drop out of it part of the time (power or thermal capping, which a 22-cell load
is exactly the condition for). Either way the sweep coordinate is wrong and the
error is invisible in the report.

The check is cheap because the power sampler already records the SM clock
alongside board power, so this needs no extra capture -- only the request to
compare against and the spread rather than just the mean.

Note the asymmetry between the two failure modes. A clock that snapped to a
different selectable point is off by a fixed amount for the whole run, so the
mean shows it and the spread stays tight. Capping is intermittent, so the mean
barely moves while the minimum drops. That is why both are reported.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

__all__ = ['verify', 'inverse_clock_fit', 'joint_clock_fit']


def _f(x: Any) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if v == v else None


def verify(requested_mhz: Optional[float],
           stats: Optional[Dict[str, Any]] = None,
           max_clock_mhz: Optional[float] = None) -> Dict[str, Any]:
    """Compare a requested SM clock against the observed distribution.

    ``stats`` is a :func:`power_sampler.summarize` result, which supplies
    ``sm_clock_mhz_mean`` / ``_min`` / ``_max`` / ``_p01``.

    Returns the requested and achieved values, the mean deviation as a signed
    fraction of the request, and the spread. ``verified`` is ``True`` only when
    a request and an observation both exist -- it states that the comparison
    was possible, not that the result was good.
    """
    stats = stats or {}
    req = _f(requested_mhz)
    mean = _f(stats.get('sm_clock_mhz_mean'))
    lo = _f(stats.get('sm_clock_mhz_min'))
    hi = _f(stats.get('sm_clock_mhz_max'))
    p01 = _f(stats.get('sm_clock_mhz_p01'))
    out: Dict[str, Any] = {
        'requested_mhz': req,
        'achieved_mean_mhz': mean,
        'achieved_min_mhz': lo,
        'achieved_max_mhz': hi,
        'achieved_p01_mhz': p01,
        'device_max_mhz': _f(max_clock_mhz),
        'n_samples': stats.get('sm_clock_n_samples'),
        'verified': req is not None and mean is not None,
        'deviation_frac': None,
        'deviation_mhz': None,
        'spread_mhz': None,
        'droop_frac': None,
        'fraction_of_device_max': None,
        'reason': None,
    }
    if req is None and mean is None:
        out['reason'] = 'no requested clock and no clock samples'
        return out
    if req is None:
        out['reason'] = 'clock observed but no requested value to compare against'
    elif mean is None:
        out['reason'] = 'clock requested but no samples (power sampling off?)'
    if req and mean is not None and req > 0:
        out['deviation_mhz'] = mean - req
        out['deviation_frac'] = (mean - req) / req
    if lo is not None and hi is not None:
        out['spread_mhz'] = hi - lo
    # Droop is measured against what the run actually held, not the request, so
    # a snapped clock is not double-counted as capping.
    if hi and lo is not None and hi > 0:
        out['droop_frac'] = (hi - lo) / hi
    dev_max = _f(max_clock_mhz)
    if dev_max and mean is not None and dev_max > 0:
        out['fraction_of_device_max'] = mean / dev_max
    return out


# --------------------------------------------------------------------------- #
# Clock-scaling decomposition
# --------------------------------------------------------------------------- #
# The log-log elasticity answers "does this move with the clock", but not how
# much of it could. A time that is part clock-bound and part fixed follows
#     t(f) = c + a / f
# and the two terms are the answer: a/f is the part a faster clock shrinks,
# c the part it never will (DRAM round trips, launch and host latency,
# synchronisation). A weak elasticity with a large c is not "latency-bound"
# on its own -- c is every clock-invariant cost at once -- and L2 latency
# sits in a/f, because the L2 runs on the GPC clock. Sweeping the memory
# clock too separates one more term:
#     t(f_sm, f_mem) = t0 + a / f_sm + b / f_mem
# which is what joint_clock_fit fits across both one-knob sweeps.


def _lstsq(rows, ys):
    import numpy as np
    A = np.asarray(rows, dtype=float)
    y = np.asarray(ys, dtype=float)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ coef
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = (1.0 - ss_res / ss_tot) if ss_tot > 0 else None
    return [float(c) for c in coef], r2


def inverse_clock_fit(freqs, values) -> Optional[Dict[str, Any]]:
    """Fit ``t = c + a/f`` to one clock sweep.

    ``scaled_fraction_at`` is the share of the time that scales with the clock
    at the lowest and highest swept clock. None with fewer than three points:
    two points fit any two-parameter curve exactly and say nothing about it.
    """
    pts = [(float(f), float(v)) for f, v in zip(freqs or [], values or [])
           if _f(f) and _f(f) > 0 and _f(v) is not None]
    if len(pts) < 3 or len({f for f, _ in pts}) < 3:
        return None
    (c, a), r2 = _lstsq([[1.0, 1.0 / f] for f, _ in pts], [v for _, v in pts])
    lo, hi = min(f for f, _ in pts), max(f for f, _ in pts)

    def _frac(f):
        tot = c + a / f
        return (a / f) / tot if tot else None
    return {'model': 't = c + a/f', 'clock_invariant': c, 'clock_scaled_coeff': a,
            'r2': r2, 'n_points': len(pts),
            'scaled_fraction_at': {'min_clock': _frac(lo), 'max_clock': _frac(hi)},
            'clock_range': [lo, hi]}


def joint_clock_fit(points) -> Optional[Dict[str, Any]]:
    """Fit ``t = t0 + a/f_sm + b/f_mem`` over points from both clock sweeps.

    ``points`` are ``(f_sm, f_mem, t)``. Needs at least two distinct values of
    each clock and four points, or the three terms are not separable. The
    decomposition is reported at the fastest point of both sweeps.
    """
    pts = [(float(s), float(m), float(t)) for s, m, t in points or []
           if _f(s) and _f(m) and _f(t) is not None and float(s) > 0 and float(m) > 0]
    if len(pts) < 4 or len({p[0] for p in pts}) < 2 or len({p[1] for p in pts}) < 2:
        return None
    (t0, a, b), r2 = _lstsq([[1.0, 1.0 / s, 1.0 / m] for s, m, _ in pts], [t for *_, t in pts])
    fs, fm = max(p[0] for p in pts), max(p[1] for p in pts)
    parts = {'clock_invariant': t0, 'sm_clock_scaled': a / fs, 'mem_clock_scaled': b / fm}
    tot = sum(parts.values())
    # A term below zero has no physical reading (time cannot shrink as a
    # clock slows), so the fractions it produces are not shares of anything.
    negative = [k for k, v in (('t0', t0), ('a', a), ('b', b)) if v < 0]
    fractions = None if negative else {k: (v / tot if tot else None) for k, v in parts.items()}
    return {'model': 't = t0 + a/f_sm + b/f_mem', 't0': t0, 'a': a, 'b': b, 'r2': r2,
            'n_points': len(pts), 'at': {'f_sm': fs, 'f_mem': fm},
            'decomposition': parts, 'negative_terms': negative,
            'fractions': fractions}
