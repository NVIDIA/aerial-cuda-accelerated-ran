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

"""Generate a synthetic Nsight-Systems-style SQLite DB for testing.

The real analyzer consumes ``nsys export --type sqlite`` output. This helper
fabricates a DB with the same tables/columns the analyzer reads
(``TARGET_INFO_GPU``, ``CUPTI_ACTIVITY_KIND_KERNEL``, ``StringIds``,
``TARGET_INFO_GPU_METRICS``, ``GPU_METRICS``, ``NVTX_EVENTS``) so the SQL
paths and unit scaling can be validated without a GPU capture.

Usage:
    python3 -m gpu_perf_profile.capture.make_synthetic_capture out.sqlite \
        --slots 200 --slot-budget-us 500 --busy-us 100 \
        --sm-active 90 --dram-gbps 700 --chip GB203
"""
from __future__ import annotations
if not __package__:
    raise SystemExit('run this as a module, from the tool directory: '
                     'PYTHONPATH=.. python3 -m gpu_perf_profile.capture.make_synthetic_capture')

import argparse
import sqlite3
from pathlib import Path

import numpy as np

#: ``(contextId, shortName, demangledName, ctas)`` per synthetic cuPHY channel.
#: The demangled spellings are what ``_classify_channel`` matches on; the
#: contexts are distinct so context-voted attribution has something to vote
#: over; the CTA counts are deliberately unequal, and deliberately span the
#: device's 84 SMs, so SM breadth is a number that differs per channel rather
#: than one that is 1.0 everywhere and could be wrong without showing it.
#:
#: The rest of each tuple is the launch shape occupancy is read from --
#: threads per CTA, registers per thread, shared memory in bytes -- and the
#: three are chosen so that each channel is capped by a different per-SM
#: budget against the device below: PDSCH by warp slots, PUSCH by registers,
#: PDCCH by shared memory. A fixture where every kernel names the same
#: limiter would let the tie-breaking and the per-channel aggregation both
#: be wrong without any test noticing.
CHANNELS = (
    (1, 'pdsch_tx', 'void cuphy::pdsch_tx_kernel<float, 4>(cuphyPdschParams)',
     168, 256, 32, 0),
    (2, 'pusch_rx', 'void cuphy::pusch_rx_chest_kernel<half>(cuphyPuschParams)',
     42, 128, 64, 0),
    (3, 'pdcch_tx', 'void cuphy::pdcch_tx_encode_kernel(cuphyPdcchParams)',
     7, 64, 16, 49152),
)

#: The GPU the synthetic capture claims to be. Held here because the CTA
#: counts above are chosen against it.
SM_COUNT = 84

#: The per-SM budgets a CTA competes for, as TARGET_INFO_GPU reports them.
#: Ampere-shaped, and real: the occupancy path reads these off the capture
#: rather than off an architecture table, so a fixture that omitted them
#: would exercise only the "device did not say" branch.
SM_LIMITS = {'maxWarpsPerSm': 48, 'maxRegistersPerSm': 65536,
             'maxShmemPerSm': 102400, 'maxBlocksPerSm': 32,
             'threadsPerWarp': 32}

#: Launch shape of a pacing kernel. The testbench's spinners are one warp on
#: one SM, which is the whole reason they must not be counted as busy.
PACING_CTAS = 1
PACING_SHAPE = (32, 16, 0)


def build(path: str, slots: int, slot_budget_us: float, busy_us: float,
          sm_active: float, sm_issue: float, dram_gbps: float,
          peak_dram: float, chip: str, n_kernels_per_slot: int,
          inter_gap_us: float, seed: int = 0,
          lead_delay_us: float = 0.0, trail_delay_us: float = 0.0,
          fence_us: float = 0.0) -> None:
    """Write an nsys-shaped SQLite database at *path* with no GPU involved.

    Deterministic given *seed*, which is what lets the analyzer have a
    golden: every table the analyzer reads is populated, including the
    per-channel kernel names and context IDs that attribution needs. The
    lead and trail delays pad the busy window so the cuPHY-window trimming
    has something to trim.

    Raises ValueError when the busy time cannot hold *n_kernels_per_slot*
    kernels of at least 1 ns with their gaps, or does not fit the slot: the
    kernels would otherwise be clamped and run past the busy window.
    """
    if n_kernels_per_slot < 1:
        raise ValueError(f'n_kernels_per_slot must be >= 1, got {n_kernels_per_slot}')
    _busy = int(busy_us * 1000)
    _gaps = int(inter_gap_us * 1000) * (n_kernels_per_slot - 1)
    if _busy > int(slot_budget_us * 1000):
        raise ValueError(f'busy_us {busy_us} exceeds slot_budget_us {slot_budget_us}')
    if _busy - _gaps < n_kernels_per_slot:
        raise ValueError(
            f'busy_us {busy_us} cannot hold {n_kernels_per_slot} kernels of at '
            f'least 1 ns separated by {inter_gap_us} us gaps')
    rng = np.random.default_rng(seed)
    p = Path(path)
    if p.exists():
        p.unlink()
    conn = sqlite3.connect(str(p))
    c = conn.cursor()
    lim_cols = tuple(SM_LIMITS)
    c.execute("CREATE TABLE TARGET_INFO_GPU (chipName TEXT, name TEXT, "
              "smCount INTEGER, "
              + ', '.join(f'{k} INTEGER' for k in lim_cols) + ")")
    c.execute("INSERT INTO TARGET_INFO_GPU VALUES "
              "(?,?,?" + ',?' * len(lim_cols) + ")",
              (chip, f"NVIDIA {chip}", SM_COUNT)
              + tuple(SM_LIMITS[k] for k in lim_cols))
    c.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
    c.execute("INSERT INTO StringIds VALUES (1, 'synthetic_kernel')")
    c.execute("INSERT INTO StringIds VALUES (2, 'CUPHY_PHY_CHANNELS')")
    # delay/padding kernel (gpu_us_delay -> delay_kernel_us); the analyzer
    # trims leading/trailing instances of this out of the cuPHY window.
    c.execute("INSERT INTO StringIds VALUES (3, 'delay_kernel_us')")
    # The slot fence. Unlike delay_kernel_us it spins until an instant, so its
    # end is a slot boundary rather than wherever it got to -- which is what
    # makes it the thing a slot grid can be anchored on.
    c.execute("INSERT INTO StringIds VALUES (4, 'delay_ns_wait_until')")
    # Per-channel names, one CUDA context each, mirroring the per-channel graphs
    # a real cuPHY run isolates under MPS. The analyzer votes a channel per
    # context from these demangled names (_vote_context_channels), so without
    # them the per-channel attribution paths never execute.
    for sid, (_ctx, short, demangled, *_shape) in enumerate(CHANNELS, start=10):
        c.execute("INSERT INTO StringIds VALUES (?,?)", (sid, short))
        c.execute("INSERT INTO StringIds VALUES (?,?)", (sid + 100, demangled))
    # gridX/Y/Z are what SM breadth is read from, and the block shape,
    # register count and shared memory beside them are what occupancy is.
    # nsys emits all of them whenever it traced launches at all, so a
    # synthetic capture without them would leave both paths permanently on
    # their "no geometry in this export" branch.
    c.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL "
              "(start INTEGER, end INTEGER, shortName INTEGER, "
              "demangledName INTEGER, contextId INTEGER, "
              "gridX INTEGER, gridY INTEGER, gridZ INTEGER, "
              "blockX INTEGER, blockY INTEGER, blockZ INTEGER, "
              "registersPerThread INTEGER, staticSharedMemory INTEGER, "
              "dynamicSharedMemory INTEGER)")
    c.execute("CREATE TABLE NVTX_EVENTS "
              "(start INTEGER, end INTEGER, text TEXT, textId INTEGER)")
    c.execute("CREATE TABLE TARGET_INFO_GPU_METRICS "
              "(metricId INTEGER, metricName TEXT)")
    c.execute("CREATE TABLE GPU_METRICS "
              "(timestamp INTEGER, metricId INTEGER, value REAL)")

    metrics = [
        (0, "SMs Active [Throughput %]", "pct", sm_active),
        (1, "SM Issue [Throughput %]", "pct", sm_issue),
        (2, "DRAM Read Bandwidth [GB/s]", "gbps", dram_gbps * 0.6),
        (3, "DRAM Write Bandwidth [GB/s]", "gbps", dram_gbps * 0.4),
        # composite SOL roll-ups (pass-3/4 sol-rollup configs); SM Issue has
        # a second subMetric to exercise the kind-aware disambiguator.
        (4, "SM Throughput [Throughput %]", "pct", min(sm_issue * 1.15, 100.0)),
        (5, "SM Issue [IPC (active)]", "ipc", sm_issue / 25.0),
        (6, "L2 Throughput [Throughput %]", "pct", 45.0),
    ]
    for mid, name, _kind, _v in metrics:
        c.execute("INSERT INTO TARGET_INFO_GPU_METRICS VALUES (?,?)",
                  (mid, name))

    sector_based = chip.upper().startswith("GB")
    budget_ns = int(slot_budget_us * 1000)
    busy_ns = int(busy_us * 1000)
    gap_ns = int(inter_gap_us * 1000)
    lead_ns = int(lead_delay_us * 1000)
    trail_ns = int(trail_delay_us * 1000)
    sample_dt = 5000  # 200 kHz

    kernels = []
    nvtx = []
    gm = []

    def emit_samples(t0: int, t1: int, mult: float) -> None:
        """GPU-metric samples over [t0, t1) at *mult* of each metric's value."""
        ts = t0
        while ts < t1:
            for mid, name, kind, v in metrics:
                val = v * mult
                if kind == "gbps":
                    raw = val / 1e-9 / (32.0 if sector_based else 1.0)
                else:
                    raw = val
                gm.append((ts, mid, raw))
            ts += sample_dt

    # Leading delay-kernel padding (the inter-iteration gpu_us_delay). It spins
    # the SMs but does no cuPHY work; the analyzer must exclude it and its
    # samples from the cuPHY window.
    def krow(s, e, sid, dsid, ctx, ctas, threads, regs, shmem):
        """One CUPTI_ACTIVITY_KIND_KERNEL row, y and z dimensions flattened.

        The reader multiplies the three grid dimensions and the three block
        ones, so a fixture that exercised anything but 1 in y and z would be
        testing multiplication rather than the analyzer. Shared memory goes
        in the static column with dynamic at zero, for the same reason.
        """
        return (s, e, sid, dsid, ctx, ctas, 1, 1, threads, 1, 1, regs,
                shmem, 0)

    if lead_ns > 0:
        kernels.append(krow(0, lead_ns, 3, 3, 0, PACING_CTAS, *PACING_SHAPE))
        emit_samples(0, lead_ns, 0.5)

    offset = lead_ns
    for s in range(slots):
        slot_start = offset + s * budget_ns
        nvtx.append((slot_start, slot_start + budget_ns, "CUPHY_PHY_CHANNELS", 2))
        # split busy into n_kernels with inter-kernel gaps
        kdur = max(1, (busy_ns - gap_ns * (n_kernels_per_slot - 1))
                   // n_kernels_per_slot)
        ks = slot_start
        for k in range(n_kernels_per_slot):
            ke = ks + kdur
            # Round-robin the launches across the channels so every context
            # carries work in every slot.
            ctx, _short, _dem, ctas, thr, regs, smem = \
                CHANNELS[k % len(CHANNELS)]
            sid = 10 + (k % len(CHANNELS))
            kernels.append(krow(ks, ke, sid, sid + 100, ctx, ctas,
                                thr, regs, smem))
            ks = ke + gap_ns
        # The fence that holds the slot open to its boundary. Off by default:
        # it changes every duty-cycle and busy-mask number in a capture, and
        # the fixtures that were frozen without one should stay comparable.
        if fence_us > 0:
            fe = slot_start + budget_ns
            kernels.append(krow(max(ks, fe - int(fence_us * 1000)), fe,
                                4, 4, 0, PACING_CTAS, *PACING_SHAPE))
        # GPU metric samples across the whole slot; busy region uses target
        # values, idle region near zero (so busy-only mask matters).
        busy_end = slot_start + busy_ns
        ts = slot_start
        while ts < slot_start + budget_ns:
            is_busy = ts < busy_end
            for mid, name, kind, v in metrics:
                if is_busy:
                    val = v * (1.0 + 0.05 * rng.standard_normal())
                else:
                    val = v * 0.02
                if kind == "gbps":
                    # store raw counter the way nsys does: GB/s submetric on a
                    # sector GPU holds sector-rate; analyzer multiplies x32x1e-9
                    raw = val / 1e-9 / (32.0 if sector_based else 1.0)
                else:
                    raw = val
                gm.append((ts, mid, raw))
            ts += sample_dt

    # Trailing delay-kernel padding (the per-slot slot-boundary pad after the
    # last cuPHY kernel). Excluded from the cuPHY window like the leading one.
    if trail_ns > 0:
        tail_start = offset + slots * budget_ns
        kernels.append(krow(tail_start, tail_start + trail_ns, 3, 3, 0,
                            PACING_CTAS, *PACING_SHAPE))
        emit_samples(tail_start, tail_start + trail_ns, 0.5)

    c.executemany(
        "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES ("
        + ','.join('?' * 14) + ")", kernels)
    c.executemany("INSERT INTO NVTX_EVENTS VALUES (?,?,?,?)", nvtx)
    c.executemany("INSERT INTO GPU_METRICS VALUES (?,?,?)", gm)
    conn.commit()
    conn.close()
    print(f"[ok] wrote {path}: {len(kernels)} kernels, {slots} slots, "
          f"{len(gm)} gpu-metric rows, chip={chip}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--slots", type=int, default=200)
    ap.add_argument("--slot-budget-us", type=float, default=500.0)
    ap.add_argument("--busy-us", type=float, default=100.0)
    ap.add_argument("--sm-active", type=float, default=90.0)
    ap.add_argument("--sm-issue", type=float, default=70.0)
    ap.add_argument("--dram-gbps", type=float, default=700.0)
    ap.add_argument("--peak-dram", type=float, default=896.0)
    ap.add_argument("--chip", default="GB203")
    ap.add_argument("--kernels-per-slot", type=int, default=5)
    ap.add_argument("--inter-gap-us", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lead-delay-us", type=float, default=0.0,
                    help="leading gpu_us_delay padding kernel before the first "
                         "slot (exercises cuPHY-window trimming)")
    ap.add_argument("--trail-delay-us", type=float, default=0.0,
                    help="trailing slot-boundary pad delay kernel after the "
                         "last slot (exercises cuPHY-window trimming)")
    ap.add_argument("--fence-us", type=float, default=0.0,
                    help="length of a delay_ns_wait_until fence ending on "
                         "each slot boundary (exercises the measured slot "
                         "grid anchor); 0 emits none")
    a = ap.parse_args()
    build(a.out, a.slots, a.slot_budget_us, a.busy_us, a.sm_active, a.sm_issue,
          a.dram_gbps, a.peak_dram, a.chip, a.kernels_per_slot, a.inter_gap_us,
          a.seed, a.lead_delay_us, a.trail_delay_us, a.fence_us)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
