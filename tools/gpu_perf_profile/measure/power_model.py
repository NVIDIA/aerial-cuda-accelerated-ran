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

"""Fit a load-factor power model and emit power-frequency curves.

The customer asks for "a model to predict power consumption based on the load
factors" -- ideally "a set of power-frequency curves with different load
factors". This module fits exactly that from the measured operating points
(one per swept cell count): each point carries the board power, the GPU clock,
and the math/memory **load factors** (compute SOL, DRAM SOL, Tensor SOL, all in
0..1) measured during the same window.

Physical first-order model (documented, deliberately simple so it is
explainable and reproducible):

    P = P_static + P_clock * f + P_compute * f * A_compute
                              + P_dram * f * A_dram (+ P_tensor * f * A_tensor)

i.e. a static/leakage term, a clock-proportional term, and dynamic terms that
scale with the clock and the activity (load factor) of each unit. With a clock
sweep present, all four coefficients are fit directly. With a single clock (a
load-only sweep), the activity coefficients are fit at the measured clock and
the curves are extrapolated across frequency with an explicit, configurable
scaling assumption (``freq_exponent``: 1 = dynamic power linear in clock at
fixed voltage; 3 = the classic ~f^3 DVFS envelope) -- clearly a model
assumption, surfaced on the slide.

GPU-free and dependency-light (numpy only), so it is unit-testable.
"""
from __future__ import annotations
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
FACTORS = ('compute', 'dram', 'tensor')
_FACTOR_LABEL = {'compute': 'compute (SM)', 'dram': 'DRAM', 'tensor': 'Tensor'}
def extract_factors(result: Dict[str, Any]) -> Dict[str, float]:
    """Pull 0..1 load factors from a load-point result dict (analyzer output).

    Uses the window-averaged device-wide SOL (``sol_mean_overall``) per engine
    -- the activity that drives *average* power -- with sensible fallbacks.
    """
    engines = result.get('engines') or {}
    def _sol(keys: Sequence[str]) -> float:
        best = 0.0
        for k in keys:
            e = engines.get(k) or {}
            v = e.get('sol_mean_overall')
            if v is None:
                v = e.get('sol_mean_busy')
            if v is not None:
                best = max(best, float(v))
        return max(0.0, min(1.0, best))
    return {'compute': _sol(('sm_sol', 'sm_issue')), 'dram': _sol(('dram', 'l2', 'l2_agg', 'l1tex')), 'tensor': _sol(('tensor',))}
def _design(points: List[Dict[str, Any]], use_clock: bool, active_factors: Sequence[str]) -> np.ndarray:
    """Design matrix columns: [1, f, f*A_k...] (use_clock) or [1, A_k...]."""
    rows = []
    for p in points:
        f = float(p.get('freq_mhz') or 0.0)
        row = [1.0]
        if use_clock:
            row.append(f)
            for k in active_factors:
                row.append(f * float(p.get(k) or 0.0))
        else:
            for k in active_factors:
                row.append(float(p.get(k) or 0.0))
        rows.append(row)
    return np.asarray(rows, dtype=float)
def _r2(y: np.ndarray, yhat: np.ndarray) -> float:
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    if ss_tot > 0:
        return 1.0 - ss_res / ss_tot
    return float('nan')
def fit(points: List[Dict[str, Any]], target: str='power_mean_w', freq_exponent: float=1.0) -> Optional[Dict[str, Any]]:
    """Fit the power model. ``points`` need ``freq_mhz``, ``power_*``, factors.

    Returns a model dict (coefficients, fit quality, metadata) or ``None`` if
    there are too few usable points.
    """
    pts = [p for p in points if p.get(target) is not None]
    if len(pts) < 2:
        return
    y = np.asarray([float(p[target]) for p in pts], dtype=float)
    freqs = np.asarray([float(p.get('freq_mhz') or 0.0) for p in pts])
    f_mean = float(np.mean(freqs[freqs > 0])) if np.any(freqs > 0) else 0.0
    f_spread = float(np.ptp(freqs[freqs > 0])) / f_mean if f_mean > 0 and np.any(freqs > 0) else 0.0
    use_clock = f_spread > 0.05 and f_mean > 0
    active = []
    for k in FACTORS:
        col = np.asarray([float(p.get(k) or 0.0) for p in pts])
        if float(np.ptp(col)) > 0.001 or (not active and k == 'compute'):
            active.append(k)
    if not active:
        active = ['compute']
    max_factors = max(1, len(pts) - (2 if use_clock else 1))
    active = active[:max_factors]
    X = _design(pts, use_clock, active)
    if X.shape[1] > len(pts):
        # Underdetermined: lstsq would still return a minimum-norm solution
        # with a perfect but meaningless r2.
        return None
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    yhat = X @ coef
    r2 = _r2(y, yhat)
    rmse = float(np.sqrt(np.mean((y - yhat) ** 2)))
    names = ['P_static']
    if use_clock:
        names.append('P_clock')
        names += [f'P_{k}' for k in active]
    else:
        names += [f'P_{k}' for k in active]
    coef_map = {n: float(c) for n, c in zip(names, coef)}
    return {'use_clock': use_clock, 'freq_mhz_mean': f_mean, 'freq_spread': f_spread, 'freq_exponent': float(freq_exponent), 'active_factors': list(active), 'coef': coef_map, 'r2': r2, 'rmse_w': rmse, 'n_points': len(pts), 'equation': _equation(coef_map, use_clock, active, freq_exponent, f_mean)}
def _join_terms(head: str, terms: Sequence[Tuple[float, str]]) -> str:
    """``head`` followed by signed *terms*, as ``a + b·x - c·y``.

    A least-squares fit returns negative coefficients whenever the activity
    factors are collinear -- which they are on a load sweep, where compute and
    memory activity rise together. Joining the formatted terms with ``' + '``
    then printed ``P ≈ 25 + -27·A_compute``, so the one equation the customer
    is invited to reuse was malformed on every capture with a negative
    coefficient. ``predict()`` reads the coefficients, not this string, so the
    numbers were always right and only the rendering was wrong.
    """
    out = head
    for value, body in terms:
        out += f' - {body}' if value < 0 else f' + {body}'
    return out


def _equation(coef: Dict[str, float], use_clock: bool, active: Sequence[str], freq_exponent: float, f_mean: float) -> str:
    if use_clock:
        c = coef.get('P_clock', 0)
        terms = [(c, f"{abs(c):.3f}·f")]
        for k in active:
            v = coef.get('P_' + k, 0)
            terms.append((v, f"{abs(v):.1f}·f·A_{k}"))
        return _join_terms(f"P ≈ {coef.get('P_static', 0):.0f}", terms) + '   (f in MHz)'
    g = '' if abs(freq_exponent - 1.0) < 1e-09 else f'^{freq_exponent:g}'
    terms = []
    for k in active:
        v = coef.get('P_' + k, 0)
        terms.append((v, f"{abs(v):.0f}·A_{k}·(f/{f_mean:.0f}){g}"))
    return _join_terms(f"P ≈ {coef.get('P_static', 0):.0f}", terms) + '   (f in MHz)'
def predict(model: Dict[str, Any], freq_mhz: float, factors: Dict[str, float]) -> float:
    """Board power in watts at *freq_mhz* under *factors*, per a fitted *model*."""
    coef = model['coef']
    active = model['active_factors']
    if model['use_clock']:
        p = coef.get('P_static', 0.0) + coef.get('P_clock', 0.0) * freq_mhz
        for k in active:
            p += coef.get('P_' + k, 0.0) * freq_mhz * float(factors.get(k, 0.0))
        return p
    f0 = model['freq_mhz_mean'] or 1.0
    scale = (freq_mhz / f0) ** model['freq_exponent'] if f0 else 1.0
    dyn = sum((coef.get('P_' + k, 0.0) * float(factors.get(k, 0.0)) for k in active))
    return coef.get('P_static', 0.0) + dyn * scale
def make_curves(model: Dict[str, Any], base_factors: Dict[str, float], freq_grid: Sequence[float], fractions: Sequence[float]=(0.25, 0.5, 0.75, 1.0)) -> List[Dict[str, Any]]:
    """One power-frequency curve per load-factor fraction of ``base_factors``."""
    curves = []
    for fr in fractions:
        factors = {k: fr * float(base_factors.get(k, 0.0)) for k in FACTORS}
        power = [round(predict(model, f, factors), 2) for f in freq_grid]
        comp_pct = 100.0 * factors.get('compute', 0.0)
        curves.append({'load_factor_label': f'{int(round(fr * 100))}% load (compute {comp_pct:.0f}%)', 'fraction': float(fr), 'factors': factors, 'freqs_mhz': [float(f) for f in freq_grid], 'power_w': power})
    return curves
def build_model_block(points: List[Dict[str, Any]], freq_exponent: float=1.0, tail_pq_label: str='P99') -> Optional[Dict[str, Any]]:
    """Full model block: fit + curves + measured-vs-predicted operating points."""
    model = fit(points, target='power_mean_w', freq_exponent=freq_exponent)
    if model is None:
        return
    freqs = [float(p.get('freq_mhz') or 0.0) for p in points if p.get('freq_mhz')]
    f_mean = model['freq_mhz_mean'] or (np.mean(freqs) if freqs else 1000.0)
    if model['use_clock'] and freqs:
        f_lo, f_hi = (min(freqs), max(freqs))
    else:
        f_lo, f_hi = (0.6 * f_mean, 1.05 * f_mean)
    grid = list(np.linspace(f_lo, f_hi, 8))
    base = max(points, key=lambda p: float(p.get('compute') or 0.0) + float(p.get('dram') or 0.0)) if points else {}
    base_factors = {k: float(base.get(k) or 0.0) for k in FACTORS}
    curves = make_curves(model, base_factors, grid)
    ops = []
    for p in points:
        if p.get('power_mean_w') is None or not p.get('freq_mhz'):
            continue
        pred = predict(model, float(p['freq_mhz']), {k: float(p.get(k) or 0.0) for k in FACTORS})
        ops.append({'cells': p.get('cells'), 'freq_mhz': float(p['freq_mhz']), 'power_w': float(p['power_mean_w']), 'predicted_w': round(pred, 2)})
    model['curves'] = curves
    model['operating_points'] = ops
    model['base_factors'] = base_factors
    model['pq'] = tail_pq_label
    return model