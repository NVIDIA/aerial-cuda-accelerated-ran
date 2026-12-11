#!/usr/bin/env python

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""Profile the greedy MU-MIMO scheduler at 10 vs 30 UEs/cell.

Setup: Tier 0 (1 site, 3 cells), CPU float64. The scheduler always runs CPU-side.
After initializing CSI feedback, we use Python's `cProfile` performance profiler
to measure the time spent in each function while scheduling the first slot
(index 0) across all three cells.

Run with:
    uv run python benchmarks/bench_scheduler_profile.py
"""

from __future__ import annotations

import cProfile
import pstats
from collections import Counter
from functools import wraps

import torch

# ---------------------------------------------------------------------------
# Shape-recorder — must be installed before any greedy code runs.
# ---------------------------------------------------------------------------
_shape_log: list[tuple[int, int]] = []


def _install_shape_recorder() -> None:
    """Monkey-patch rzf_precoder to record h_eff last-two dims."""
    from aerial_sls.scheduler.greedy import algorithm as gmod

    orig = gmod.rzf_precoder

    @wraps(orig)
    def _patched(h_eff: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        _shape_log.append((int(h_eff.shape[-2]), int(h_eff.shape[-1])))
        return orig(h_eff, *args, **kwargs)

    gmod.rzf_precoder = _patched


# ---------------------------------------------------------------------------
# Build a ready-to-schedule state
# ---------------------------------------------------------------------------


def _build_ready_state(num_ues_cell: int):
    """Return (p, dl, serving_cell, stbs) with CSI fully warmed up."""
    import aerial_sls as sls
    from aerial_sls.feedback.csirs import warmup_feedback
    from aerial_sls.feedback.process import merge_feedback_reports
    from aerial_sls.feedback.warmup import warmup_all
    from aerial_sls.state import init_link_state
    from aerial_sls.traffic import detect_active_ues, ue_arrival

    runtime = sls.RuntimeContext(device="cpu", dtype=torch.float64)

    sim = sls.Simulation(
        sls.Scene(num_tiers=0, num_ues_cell=num_ues_cell),
        channel=sls.Channel(backend="native"),
        csi=sls.Csi(type="csirs"),
        runtime=runtime,
    )
    # Try seeds until one works (CIR tap raster is seed-sensitive)
    for seed in range(100):
        try:
            sim.scene.drop_ues(seed=seed, runtime=runtime)
            sim.gen_drop(seed=seed)
            break
        except ValueError:
            continue
    else:
        raise RuntimeError(f"Could not find a valid seed for num_ues_cell={num_ues_cell}")

    p = sim.build_params(num_slots=10)
    generator = sim._generator

    dl = init_link_state(p, "dl")
    updates = {}

    def feedback_fn(p_, ue, range_loss, channel, serving_cell):
        updates[ue] = warmup_feedback(p_, range_loss, channel, serving_cell, generator=generator)

    warmup_all(p, sim.drop, feedback_fn=feedback_fn)
    feedback = merge_feedback_reports(None, updates, source="csirs", slot=-1, num_ues=p.num_ues)

    # Activate UEs for the first slot: every UE in full-buffer mode,
    # or only UEs with packet arrivals in slot 0 in NFB mode.
    arrivals = ue_arrival(p, generator=generator)
    detect_active_ues(dl.traffic, p, slot=0, arrivals=arrivals)

    serving_cell = sim.drop.serving_cell
    stbs = 1e-3 * torch.ones(p.num_ues, dtype=torch.float64)

    return p, dl, serving_cell, stbs, feedback


# ---------------------------------------------------------------------------
# Profile one scheduling pass (one slot, all cells)
# ---------------------------------------------------------------------------


def _profile_scheduler(p, dl, serving_cell, stbs, feedback) -> pstats.Stats:
    from aerial_sls.feedback.process import convert_csi_report
    from aerial_sls.link_adaptation import (
        link_adaptation_model_from_params,
    )
    from aerial_sls.scheduler.factory import scheduler_model_from_params
    from aerial_sls.sim import _slot_schedule

    link_adaptation = link_adaptation_model_from_params(p)
    scheduler = scheduler_model_from_params(p)
    pr = cProfile.Profile()
    pr.enable()
    dl.pf_average_tbs.copy_(stbs)

    csi_report = convert_csi_report(feedback, direction="dl")
    _slot_schedule(
        p,
        dl,
        serving_cell,
        p.num_cells,
        0,
        0,
        csi_report,
        scheduler,
        link_adaptation,
    )

    pr.disable()
    return pstats.Stats(pr)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

_KEY_FNS = [
    "rzf_precoder",
    "post_rzf_sinr",
    "eesm_bler",
    "eesm_tx",
    "linalg_cond",
    "rcond",
]


def _collect(stats: pstats.Stats) -> dict[str, tuple[int, float]]:
    out: dict[str, tuple[int, float]] = {}
    for (_, _, fname), (_, nc, tt, _, _) in stats.stats.items():
        for k in _KEY_FNS:
            if k in fname:
                prev_n, prev_t = out.get(k, (0, 0.0))
                out[k] = (prev_n + nc, prev_t + tt)
    return out


def _report(num_ues: int, stats: pstats.Stats, p) -> None:
    n_alloc = p.num_prbgs
    n_cells = p.num_cells
    n_ports = p.num_antenna_ports_report

    print(f"\n{'=' * 65}")
    print(f"  num_ues_cell = {num_ues}   (Tier 0: {n_cells} cells)")
    print(f"  n_alloc={n_alloc}  n_ports={n_ports}  max_ue_rank={p.max_ue_rank}")
    print(f"  num_ues={p.num_ues}  num_ues_cell={p.num_ues_cell}")
    print(f"{'=' * 65}")

    fn_stats = _collect(stats)

    print(f"\n  {'Function':<30} {'calls':>8}  {'tottime_s':>10}  {'us/call':>10}")
    print(f"  {'-' * 30}  {'--------':>8}  {'----------':>10}  {'----------':>10}")
    for k in _KEY_FNS:
        if k in fn_stats:
            nc, tt = fn_stats[k]
            us_call = (tt / nc * 1e6) if nc > 0 else 0.0
            print(f"  {k:<30} {nc:>8}  {tt:>10.5f}  {us_call:>10.1f}")
        else:
            print(f"  {k:<30} {'0':>8}  {'—':>10}  {'—':>10}")

    # h_eff shapes
    shape_counts = Counter(_shape_log)
    total_nbf = sum(shape_counts.values())
    print(f"\n  rzf_precoder: {total_nbf} total calls")
    print(f"  Per cell per PRBG: {total_nbf / (n_cells * n_alloc):.2f}")
    print("  h_eff shapes (n_ports × L):")
    for shape, cnt in sorted(shape_counts.items(), key=lambda x: x[1]):
        pct = cnt / total_nbf * 100 if total_nbf else 0
        if shape[1] == 1:
            tag = " ← single-layer"
        elif shape[1] <= p.max_ue_rank:
            tag = " ← step-1 (single-UE)"
        else:
            tag = " ← greedy MU joint"
        print(f"    {shape[0]:3d} × {shape[1]:2d}  → {cnt:4d} calls ({pct:4.0f}%)  {tag}")

    # Greedy iteration depth proxy:
    # rzf_precoder is called in:
    #   (A) step-1 batch: once per rank group per cell (leading batch dims handle allocs)
    #   (B) greedy while-loop: once per batch of same-rank candidates per PRBG (L > step-1)
    #   (C) final BF write: once per PRBG per cell (L = total committed layers)
    # B+C shapes have L > p.max_ue_rank (multi-UE) or L == single rank (final pass).
    # C (final): exactly n_cells * n_alloc calls.
    # The rest are A + B; B reflects greedy additions.
    final_bf = n_cells * n_alloc
    print("\n  Greedy iteration depth estimate:")
    print(f"    final-BF calls (n_cells×n_alloc):  {final_bf}")
    greedy_and_step1 = total_nbf - final_bf
    print(f"    step-1 + greedy loop calls:        {greedy_and_step1}")
    print("    (greedy only) ≈ step-1+greedy - step-1 per cell:")
    # step-1: 1 call per unique rank per cell (usually 1-2 ranks)
    # Conservative: assume 1 step-1 call per cell
    step1_approx = n_cells  # lower bound
    greedy_approx = greedy_and_step1 - step1_approx
    print(
        f"    greedy loop ≈ {greedy_approx}  (~{greedy_approx / (n_cells * n_alloc):.1f} per cell-PRBG)"
    )

    # Top-10 by cumtime
    print("\n  Top-10 by cumtime:")
    print(f"  {'Function':<50} {'calls':>8}  {'cumtime_s':>10}")
    print(f"  {'-' * 50}  {'--------':>8}  {'----------':>10}")
    top = sorted(stats.stats.items(), key=lambda x: -x[1][3])[:10]
    for (_, _, fname), (_, nc, _tt, ct, _) in top:
        print(f"  {fname:<50} {nc:>8}  {ct:>10.5f}")

    total_t = sum(tt for (_, nc, tt, _, _) in stats.stats.values())
    print(f"\n  Total profiled wall-time: {total_t:.4f} s")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    _install_shape_recorder()

    for num_ues in (10, 30):
        _shape_log.clear()

        print(f"\nSetting up sim for {num_ues} UEs/cell…", flush=True)
        p, dl, serving_cell, stbs, feedback = _build_ready_state(num_ues)

        print(f"Profiling scheduler (slot 0, {p.num_cells} cells)…", flush=True)
        stats = _profile_scheduler(p, dl, serving_cell, stbs, feedback)

        _report(num_ues, stats, p)


if __name__ == "__main__":
    main()
