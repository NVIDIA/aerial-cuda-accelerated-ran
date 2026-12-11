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

"""Compare scalar and batched UL SRS feedback generation.

Run on the target GPU with, for example:

    uv run python benchmarks/bench_ul_srs_feedback.py --device cuda --ues 10
"""

from __future__ import annotations

import argparse
import json
import statistics
import time

import torch


def _measure(fn, *, device: str, warmup: int, repeats: int) -> tuple[float, float]:
    for _ in range(warmup):
        fn()
    if device == "cuda":
        torch.cuda.synchronize()
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
    else:
        baseline = 0
    timings = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        if device == "cuda":
            torch.cuda.synchronize()
        timings.append(1e3 * (time.perf_counter() - start))
    peak_mb = (
        (torch.cuda.max_memory_allocated() - baseline) / 1e6 if device == "cuda" else float("nan")
    )
    return statistics.median(timings), peak_mb


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--ues", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--workspace-mb", type=int, default=256)
    args = parser.parse_args()

    import aerial_sls as sls
    from aerial_sls.feedback.srs import (
        generate_user_feedback_ul,
        generate_user_feedback_ul_batched,
    )

    real = torch.float32 if args.device == "cuda" else torch.float64
    complex_dtype = torch.complex64 if args.device == "cuda" else torch.complex128
    runtime = sls.RuntimeContext(device=args.device, dtype=real)
    p = sls.Simulation(
        scene=sls.Scene(num_tiers=0, num_ues_cell=args.ues), runtime=runtime
    ).build_params(1)
    total_sc = p.num_prbgs * p.sched_alloc_size * 12
    generator = torch.Generator(device=args.device).manual_seed(17)
    with torch.device(args.device):
        h_fd = torch.complex(
            torch.randn(
                args.ues,
                p.num_tx,
                p.num_rx,
                total_sc,
                generator=generator,
                dtype=real,
            ),
            torch.randn(
                args.ues,
                p.num_tx,
                p.num_rx,
                total_sc,
                generator=generator,
                dtype=real,
            ),
        ).to(complex_dtype)
        losses = torch.linspace(65.0, 85.0, args.ues, dtype=real)
        covariance = torch.full((args.ues, p.num_prbgs), 1e-4, dtype=real)

    def scalar() -> None:
        with torch.device(args.device):
            for ue in range(args.ues):
                generate_user_feedback_ul(
                    p,
                    float(losses[ue]),
                    h_fd[ue],
                    covariance[ue],
                    serving_cell=0,
                )

    def batched() -> None:
        generate_user_feedback_ul_batched(
            p,
            losses,
            h_fd,
            covariance,
            workspace_bytes=args.workspace_mb << 20,
        )

    scalar_ms, scalar_peak = _measure(
        scalar,
        device=args.device,
        warmup=args.warmup,
        repeats=args.repeats,
    )
    batched_ms, batched_peak = _measure(
        batched,
        device=args.device,
        warmup=args.warmup,
        repeats=args.repeats,
    )
    print(
        json.dumps(
            {
                "device": args.device,
                "ues": args.ues,
                "scalar_ms": scalar_ms,
                "batched_ms": batched_ms,
                "speedup": scalar_ms / batched_ms,
                "workspace_mb": args.workspace_mb,
                "scalar_peak_allocated_mb": scalar_peak,
                "batched_peak_allocated_mb": batched_peak,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
