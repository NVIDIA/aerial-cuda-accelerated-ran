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

"""Reproducible case-3201 PDSCH TX latency and parity benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Callable

import torch

from aerial_lls.pdsch.workflow import PdschTxPlan
from aerial_lls.runtime import ExecutionPolicy


def _positive_integer(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def _percentile(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    index = max(0, math.ceil(percentile * len(ordered)) - 1)
    return ordered[index]


def _digest(tensor: torch.Tensor) -> str:
    payload = tensor.detach().contiguous().cpu().numpy().tobytes()
    return hashlib.sha256(payload).hexdigest()


def _measure(
    function: Callable[[], torch.Tensor],
    *,
    warmup: int,
    iterations: int,
) -> tuple[torch.Tensor, list[float]]:
    output: torch.Tensor | None = None
    for _ in range(warmup):
        output = function()
    torch.cuda.synchronize()
    elapsed: list[float] = []
    for _ in range(iterations):
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        output = function()
        stop.record()
        stop.synchronize()
        elapsed.append(float(start.elapsed_time(stop)))
    assert output is not None
    return output, elapsed


def benchmark(
    *,
    device: str,
    precision: str,
    mode: str,
    warmup: int,
    iterations: int,
) -> dict[str, object]:
    policy = ExecutionPolicy(
        device=device,
        fidelity="exact" if precision == "fp64" else "fast",
        precision=precision,
        mode=mode,
        noise_backend="threefry" if precision == "fp64" else "torch",
    )
    plan = PdschTxPlan(3201, policy)
    plan.prepare()

    def grid_once() -> torch.Tensor:
        return plan.run(None).resource_grid

    with torch.inference_mode():
        grid, grid_times = _measure(grid_once, warmup=warmup, iterations=iterations)

        def waveform_once() -> torch.Tensor:
            return plan.run_waveform()

        waveform, waveform_times = _measure(
            waveform_once, warmup=warmup, iterations=iterations
        )

    def summary(values: list[float]) -> dict[str, float]:
        return {
            "median_ms": statistics.median(values),
            "p95_ms": _percentile(values, 0.95),
            "mean_ms": statistics.fmean(values),
            "stdev_ms": statistics.pstdev(values),
        }

    return {
        "case": 3201,
        "device": str(torch.device(device)),
        "device_name": torch.cuda.get_device_name(torch.device(device)),
        "precision": precision,
        "mode": mode,
        "warmup": warmup,
        "iterations": iterations,
        "grid": {
            **summary(grid_times),
            "shape": list(grid.shape),
            "dtype": str(grid.dtype),
            "sha256": _digest(grid),
        },
        "waveform": {
            **summary(waveform_times),
            "shape": list(waveform.shape),
            "dtype": str(waveform.dtype),
            "sha256": _digest(waveform),
        },
        "telemetry": dict(plan.telemetry.snapshot().counters),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--precision", choices=("fp32", "fp64"), default="fp64")
    parser.add_argument(
        "--mode", choices=("eager", "graph", "cuda_graph"), default="eager"
    )
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=_positive_integer, default=200)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.warmup < 0:
        parser.error("--warmup must be non-negative")
    result = benchmark(
        device=args.device,
        precision=args.precision,
        mode=args.mode,
        warmup=args.warmup,
        iterations=args.iterations,
    )
    encoded = json.dumps(result, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
