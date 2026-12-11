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

"""Benchmark fixed-duration PUSCH BLER eager and CUDA-graph execution."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from aerial_lls.pusch import PuschPerformancePlan, performance_case_config
from aerial_lls.runtime import ExecutionPolicy, RuntimeTelemetry
from aerial_lls.runtime.numerical_policy import RuntimeConfig


def _offsets(value: str) -> tuple[float, ...]:
    offsets = tuple(float(token) for token in value.replace(",", " ").split())
    if not offsets:
        raise ValueError("at least one SNR offset is required")
    return offsets


def _run_point(
    case_id: int,
    offset: float,
    *,
    frames: int,
    slots: int | None,
    backend: str,
    device: str,
    device_timing: bool,
    decode_batch_size: int | None,
) -> dict[str, object]:
    target = torch.device(device)
    device_index = torch.cuda.current_device() if target.index is None else target.index
    runtime = RuntimeConfig.create(
        device=device,
        fidelity="fast",
        precision="fp32",
        noise_backend="torch",
        backend=backend,
        require_graph=backend == "graph",
        graph_warmup=1,
    )
    policy = ExecutionPolicy(
        device=device,
        fidelity="fast",
        precision="fp32",
        noise_backend="torch",
        mode="graph" if backend == "graph" else "eager",
    )
    telemetry = RuntimeTelemetry(device_timing=device_timing)
    allocated_before = torch.cuda.memory_allocated(device_index)
    reserved_before = torch.cuda.memory_reserved(device_index)
    config = performance_case_config(
        case_id,
        frame_count=frames,
        snr_offset_db=offset,
    )
    with runtime.activated():
        plan = PuschPerformancePlan(
            config,
            policy,
            telemetry=telemetry,
            slot_count=slots,
            decode_batch_size=decode_batch_size,
        )
        torch.cuda.synchronize(target)
        started = time.perf_counter()
        result = plan.run(None)
        torch.cuda.synchronize(target)
        elapsed = time.perf_counter() - started
        snapshot = telemetry.snapshot()
        allocated_after_run = torch.cuda.memory_allocated(device_index)
        reserved_after_run = torch.cuda.memory_reserved(device_index)
        record = {
            "case": case_id,
            "snr_offset_db": offset,
            "backend": backend,
            "frames": frames,
            "slots": int(result.transport_blocks),
            "elapsed_seconds": elapsed,
            "transport_block_errors": int(result.transport_block_errors),
            "code_block_errors": int(result.code_block_errors),
            "csi1_bits": int(result.csi1_bits),
            "csi1_bit_errors": int(result.csi1_bit_errors),
            "csi1_ber": float(result.csi1_ber),
            "csi2_bits": int(result.csi2_bits),
            "csi2_bit_errors": int(result.csi2_bit_errors),
            "csi2_ber": float(result.csi2_ber),
            "rng_final_offset": int(result.slots[-1].rng_final_offset),
            "timings_seconds": dict(snapshot.timings_seconds),
            "counters": dict(snapshot.counters),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device_index),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device_index),
            "allocated_before_bytes": allocated_before,
            "allocated_after_run_bytes": allocated_after_run,
            "reserved_before_bytes": reserved_before,
            "reserved_after_run_bytes": reserved_after_run,
        }
        plan.close()
        torch.cuda.synchronize(target)
        record["allocated_after_close_bytes"] = torch.cuda.memory_allocated(
            device_index
        )
        record["reserved_after_close_bytes"] = torch.cuda.memory_reserved(device_index)
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=int, default=7950)
    parser.add_argument("--offsets", default="-0.2 0 0.2")
    parser.add_argument("--frames", type=int, default=10)
    parser.add_argument("--slots", type=int)
    parser.add_argument(
        "--backend", choices=("original", "prepared", "graph"), required=True
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--device-timing", action="store_true")
    parser.add_argument("--decode-batch-size", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    records = [
        _run_point(
            args.case,
            offset,
            frames=args.frames,
            slots=args.slots,
            backend=args.backend,
            device=args.device,
            device_timing=args.device_timing,
            decode_batch_size=args.decode_batch_size,
        )
        for offset in _offsets(args.offsets)
    ]
    rendered = json.dumps(records, indent=2, sort_keys=True)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
