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

"""Measure the cost of retaining completed scheduler decisions.

This reusable diagnostic times one full downlink scheduling pass (all three
Tier-0 cells) with 10 or 30 UEs/cell. It reports the median and interquartile
range over independent copies of a CSI-warmed state, plus the exact history
allocation size for the requested run length.

Run with:
    uv run python benchmarks/bench_scheduler_metadata.py --capture-decisions

For a branch-to-branch comparison, run this script from the candidate checkout
with ``--capture-decisions`` and against the baseline source without that flag.
"""

from __future__ import annotations

import argparse
import copy
import runpy
import statistics
import time
from pathlib import Path

import torch

_build_ready_state = runpy.run_path(
    str(Path(__file__).with_name("bench_scheduler_profile.py")),
    run_name="_scheduler_profile_helpers",
)["_build_ready_state"]


def _history_bytes(history) -> int:
    return sum(
        value.numel() * value.element_size()
        for value in vars(history).values()
        if isinstance(value, torch.Tensor)
    )


def _measure(num_ues_cell: int, samples: int, capture: bool, slots: int):
    from aerial_sls.feedback.process import SchedulerFeedback
    from aerial_sls.link_adaptation import link_adaptation_model_from_params
    from aerial_sls.scheduler.factory import scheduler_model_from_params
    from aerial_sls.sim import _slot_schedule

    p, ready_link, serving_cell, stbs, feedback = _build_ready_state(num_ues_cell)
    report = SchedulerFeedback.from_reports({feedback.source: feedback}, direction="dl")
    history = None
    if capture:
        from aerial_sls.scheduler.metadata import SchedulerDecisionHistory

        history = SchedulerDecisionHistory.allocate(
            p.num_ues,
            p.max_tb_rank,
            p.num_prbgs,
            slots,
        )

    timings = []
    for sample in range(samples + 3):
        link = copy.deepcopy(ready_link)
        link.pf_average_tbs.copy_(stbs)
        scheduler = scheduler_model_from_params(p)
        link_adaptation = link_adaptation_model_from_params(p)
        started = time.perf_counter()
        arguments = (
            p,
            link,
            serving_cell,
            p.num_cells,
            0,
            0,
            report,
            scheduler,
            link_adaptation,
        )
        if capture:
            _slot_schedule(*arguments, history)
        else:
            _slot_schedule(*arguments)
        elapsed = time.perf_counter() - started
        if sample >= 3:
            timings.append(elapsed)

    quartiles = statistics.quantiles(timings, n=4)
    return {
        "num_ues_cell": num_ues_cell,
        "total_ues": p.num_ues,
        "median_ms": statistics.median(timings) * 1e3,
        "iqr_ms": (quartiles[2] - quartiles[0]) * 1e3,
        "history_mib": 0.0 if history is None else _history_bytes(history) / 2**20,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-decisions", action="store_true")
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--slots", type=int, default=1000)
    args = parser.parse_args()
    if args.samples < 2:
        parser.error("--samples must be at least 2")
    if args.slots < 1:
        parser.error("--slots must be positive")

    mode = "capture" if args.capture_decisions else "no capture"
    print(f"scheduler decision metadata: {mode}; {args.samples} samples")
    print(f"{'UEs/cell':>8} {'total UEs':>9} {'median ms':>10} {'IQR ms':>9} {'history MiB':>12}")
    for num_ues_cell in (10, 30):
        row = _measure(num_ues_cell, args.samples, args.capture_decisions, args.slots)
        print(
            f"{row['num_ues_cell']:8d} {row['total_ues']:9d} "
            f"{row['median_ms']:10.3f} {row['iqr_ms']:9.3f} {row['history_mib']:12.3f}"
        )


if __name__ == "__main__":
    main()
