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

"""Reproducible Phase-3 CUDA graph/batch/stream warm-run microbenchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from aerial_lls.runtime import (
    DeviceRuntime,
    ExecutionPolicy,
    ExecutionSignature,
    PlanSignature,
    SlotExecutionPlan,
    StreamAssignment,
)


def _elapsed(function, *, repetitions: int, device: torch.device) -> float:
    samples = []
    for _ in range(repetitions):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        function()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / 1000.0)
    return median(samples)


def benchmark(device: torch.device, repetitions: int) -> dict[str, object]:
    policy = ExecutionPolicy(
        device=str(device), fidelity="fast", precision="fp32", mode="auto"
    )
    signature = ExecutionSignature.create(
        PlanSignature.create("phase3-runtime-benchmark", {"size": 1 << 18}, policy),
        device=device,
    )
    runtime = DeviceRuntime(policy)
    values = torch.linspace(-1.0, 1.0, 1 << 18, device=device)

    def operation(tree):
        result = tree
        for index in range(8):
            result = torch.tanh(result * (1.001 + index * 0.001) + 0.01)
        return result

    plan = runtime.execution_plan_cache.resolve(
        signature,
        lambda: SlotExecutionPlan(
            signature,
            operation,
            graph_enabled=True,
            warmup=3,
            telemetry=runtime.telemetry,
        ),
    )
    eager_expected = plan.execute(values, backend="eager").clone()
    graph_expected = plan.execute(values, backend="graph").clone()
    torch.testing.assert_close(graph_expected, eager_expected)
    eager_seconds = _elapsed(
        lambda: plan.execute(values, backend="eager"),
        repetitions=repetitions,
        device=device,
    )
    graph_seconds = _elapsed(
        lambda: plan.execute(values, backend="graph"),
        repetitions=repetitions,
        device=device,
    )

    lanes = values.reshape(16, -1)
    serial_seconds = _elapsed(
        lambda: tuple(operation(lane) for lane in lanes),
        repetitions=repetitions,
        device=device,
    )
    batch_seconds = _elapsed(
        lambda: operation(lanes), repetitions=repetitions, device=device
    )

    left, right = values.chunk(2)
    single_seconds = _elapsed(
        lambda: (torch.sin(left), torch.cos(right)),
        repetitions=repetitions,
        device=device,
    )
    executor = runtime.multi_stream_executor(
        ((StreamAssignment("left", "lane-0"), StreamAssignment("right", "lane-1")),),
    )
    multi_seconds = _elapsed(
        lambda: executor.execute(
            {"left": lambda: torch.sin(left), "right": lambda: torch.cos(right)}
        ),
        repetitions=repetitions,
        device=device,
    )
    telemetry = plan.telemetry.snapshot()
    result = {
        "schema": "lls.phase3-runtime-benchmark.v1",
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device),
        "repetitions": repetitions,
        "graph": {
            "eager_seconds": eager_seconds,
            "replay_seconds": graph_seconds,
            "speedup": eager_seconds / graph_seconds,
            "captured_memory_bytes": plan.graph_memory_bytes,
        },
        "batch": {
            "serial_seconds": serial_seconds,
            "batched_seconds": batch_seconds,
            "speedup": serial_seconds / batch_seconds,
            "lanes": 16,
        },
        "streams": {
            "single_seconds": single_seconds,
            "multi_seconds": multi_seconds,
            "speedup": single_seconds / multi_seconds,
            "lanes": 2,
        },
        "telemetry": telemetry.to_dict(),
    }
    executor.close()
    runtime.close()
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--repetitions", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.repetitions < 3:
        parser.error("--repetitions must be at least 3")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        parser.error("Phase-3 runtime benchmark requires CUDA")
    started = perf_counter()
    result = benchmark(device, args.repetitions)
    result["wall_seconds"] = perf_counter() - started
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
