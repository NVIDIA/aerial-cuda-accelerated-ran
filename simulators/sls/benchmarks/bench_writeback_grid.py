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

"""Measure the state-memory cost of a finer scheduler writeback grid.

The fixed-grid downlink schedule stores scheduling decisions and precoders
for each nominal allocation. Allocation boundaries must lie on this grid, so
placing a boundary at any physical PRB requires one PRB per allocation.

This benchmark measures how downlink link-state tensor storage changes when
the default ``greedy`` scheduler moves from ``allocation_size_rbs=16`` to
``allocation_size_rbs=1``. At 100 MHz, the coarse grid contains 17 allocations
covering 272 PRBs; the fine grid contains 273 allocations of one PRB each.
The channel's FFT size remains unchanged.

The per-tensor rows and link-state total report bytes occupied by the allocated
tensors. The final row estimates memory for the entire simulation using channel
storage and heuristic allowances for channel workspace and per-UE state. These
are different quantities: the final row is not the sum of the measured rows.
CPU scheduler decision history is stored separately from the link state and is
currently omitted from the whole-run estimate. Greedy retains a history entry
for each nominal allocation, so the finer grid also increases history storage,
although that increase is absent from this report.

One-off decision evidence, not a maintained regression benchmark. It supported
the writeback-grid choice recorded in the RAT 1 scheduler plan, which rejected
``allocation_size_rbs=1`` and kept a coarse grid with an explicit
``(start, len)`` on the schedule state. Re-run it only to revisit that
decision.

Runtime was the other half of that decision and is deliberately not measured
here: `bench_slot_breakdown.py` already attributes per-slot time across
gen_slot, scheduler, receiver and harq, and is the right script to extend if
the runtime question is reopened. The conclusion drawn at the time — that the
per-slot cost at one RB per allocation falls mostly on feedback and receive,
which any contiguous-allocation scheduler still inherits, rather than on
greedy's per-PRBG pairing loop, which it does not reuse — is recorded in the
plan alongside the decision.

Run with:
    uv run python benchmarks/bench_writeback_grid.py
"""

from __future__ import annotations

import dataclasses

MB = 1024 * 1024

# Grids under comparison: RBs per scheduler allocation.
PRBG_GRID = 16
PRB_GRID = 1

# The default 100 MHz deployment the plan names.
MEMORY_TIERS = 1


def _tensor_bytes(obj, prefix: str = "") -> dict[str, int]:
    """Bytes per tensor held directly or in a nested dataclass, keyed by path."""
    import torch

    sizes: dict[str, int] = {}
    for field in dataclasses.fields(obj):
        value = getattr(obj, field.name)
        name = f"{prefix}{field.name}"
        if isinstance(value, torch.Tensor):
            sizes[name] = value.numel() * value.element_size()
        elif dataclasses.is_dataclass(value):
            sizes.update(_tensor_bytes(value, prefix=f"{name}."))
    return sizes


def _link_state_for(allocation_size_rbs: int):
    """Return ``(params, {tensor path: bytes})`` for one DL link state."""
    import aerial_sls as sls
    from aerial_sls.state import init_link_state

    sim = sls.Simulation(
        sls.Scene(num_tiers=MEMORY_TIERS),
        scheduler=sls.Scheduler(allocation_size_rbs=allocation_size_rbs),
        runtime=sls.RuntimeContext(device="cpu"),
    )
    p = sim.build_params()
    return p, _tensor_bytes(init_link_state(p, "dl"))


def report_memory() -> None:
    """Print per-tensor state growth from the PRBG grid to the exact PRB grid."""
    from aerial_sls.memory import estimate_run_memory

    coarse_p, coarse = _link_state_for(PRBG_GRID)
    fine_p, fine = _link_state_for(PRB_GRID)

    print(f"\n{'=' * 78}")
    print(
        f"  DL link-state memory — num_tiers={MEMORY_TIERS}, {coarse_p.num_cells} cells, "
        f"{coarse_p.num_ues} UEs, max_rbs_scheduled={coarse_p.max_rbs_scheduled}"
    )
    print(f"{'=' * 78}")
    print(
        f"  scheduler PRBGs: {coarse_p.num_prbgs} "
        f"({PRBG_GRID} RB each) -> {fine_p.num_prbgs} ({PRB_GRID} RB each)"
    )
    print(
        f"  channel axis n_freq/size_fft: {coarse_p.n_freq}/{coarse_p.size_fft} -> "
        f"{fine_p.n_freq}/{fine_p.size_fft}   (FFT size unchanged; coverage follows the grid)"
    )

    print(f"\n  {'tensor':<34}{'PRBG MiB':>12}{'PRB MiB':>12}{'growth':>10}")
    print(f"  {'-' * 34}{'-' * 12:>12}{'-' * 12:>12}{'-' * 10:>10}")
    for name in sorted(fine, key=lambda n: fine[n] - coarse.get(n, 0), reverse=True):
        before, after = coarse.get(name, 0), fine[name]
        if after == before:
            continue
        print(
            f"  {name:<34}{before / MB:>12.2f}{after / MB:>12.2f}"
            f"{after / before if before else 0:>9.0f}x"
        )

    coarse_total, fine_total = sum(coarse.values()), sum(fine.values())
    print(
        f"\n  {'DL link state total':<34}{coarse_total / MB:>12.2f}{fine_total / MB:>12.2f}"
        f"{fine_total / coarse_total:>9.1f}x"
    )
    print(f"  {'increase':<34}{'':>12}{(fine_total - coarse_total) / MB:>12.2f} MiB")
    coarse_run = estimate_run_memory(coarse_p).total_bytes
    fine_run = estimate_run_memory(fine_p).total_bytes
    print(
        f"  {'whole-run estimate incl. channel':<34}{coarse_run / MB:>12.2f}{fine_run / MB:>12.2f}"
        f"{fine_run / coarse_run:>9.1f}x"
    )


def main() -> None:
    """Run the writeback-grid memory measurement."""
    report_memory()


if __name__ == "__main__":
    main()
