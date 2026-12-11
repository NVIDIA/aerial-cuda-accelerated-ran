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

"""Reproducible case-7201 PUSCH RX boundary latency and parity benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Callable, Literal

import torch

from aerial_lls.common import ofdm_demodulate, ofdm_modulate
from aerial_lls.pusch import PuschCaseConfig
from aerial_lls.pusch.gentv_catalog import gentv_manifest
from aerial_lls.pusch.receiver import receive_pusch
from aerial_lls.pusch.workflow import PuschCasePlan
from aerial_lls.runtime import CudaGraphRunner, ExecutionPolicy
from aerial_lls.runtime.numerical_policy import RuntimeConfig

Boundary = Literal["cb", "tb"]
InputKind = Literal["grid", "ofdm"]
Mode = Literal["original", "prepared", "graph"]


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
    stream: torch.cuda.Stream,
    warmup: int,
    iterations: int,
) -> tuple[torch.Tensor, list[float]]:
    output: torch.Tensor | None = None
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            output = function()
    stream.synchronize()
    elapsed: list[float] = []
    for _ in range(iterations):
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(stream):
            start.record(stream)
            output = function()
            stop.record(stream)
        stop.synchronize()
        elapsed.append(float(start.elapsed_time(stop)))
    assert output is not None
    return output, elapsed


def _summary(values: list[float]) -> dict[str, float]:
    return {
        "median_ms": statistics.median(values),
        "p95_ms": _percentile(values, 0.95),
        "mean_ms": statistics.fmean(values),
        "stdev_ms": statistics.pstdev(values),
    }


def benchmark(
    *,
    device: str,
    precision: str,
    mode: Mode,
    warmup: int,
    iterations: int,
) -> dict[str, object]:
    fidelity = "exact" if precision == "fp64" else "fast"
    noise_backend = "threefry" if precision == "fp64" else "torch"
    policy = ExecutionPolicy(
        device=device,
        fidelity=fidelity,
        precision=precision,
        mode="eager",
        noise_backend=noise_backend,
    )
    config = PuschCaseConfig.from_semantic_manifest(gentv_manifest(7201))
    plan = PuschCasePlan(config, policy)
    plan.prepare()
    if plan.context.stream is None:
        raise RuntimeError("PUSCH CUDA plan did not create its private stream")

    # Materialize one deterministic noisy receive grid outside every timed
    # boundary.  The OFDM input is the corresponding remodulated waveform, so
    # both input boundaries represent the same detector observation.
    with torch.inference_mode():
        source = plan.run(None)
        raw_grid = source.raw_receive_grid.detach().clone()
        dmrs = source.transmit.trace["dmrs_sequence"].detach().clone()
        carrier = config.carrier
        waveform = ofdm_modulate(
            raw_grid,
            fft_size=carrier.fft_size,
            cp_long=carrier.cp_long,
            cp_short=carrier.cp_short,
            numerology=carrier.numerology,
            slot_index=carrier.slot_index,
            samples_per_slot=carrier.samples_per_slot,
            batched=mode != "original",
        )
    plan.context.stream.synchronize()

    runtime = RuntimeConfig.create(
        device=device,
        fidelity=fidelity,
        precision=precision,
        noise_backend=noise_backend,
        backend=mode,
        graph_warmup=3,
    )
    results: dict[str, object] = {}
    graph_captures = 0
    graph_replays = 0

    with torch.inference_mode(), runtime.activated(), plan.context.activate():
        for input_kind in ("grid", "ofdm"):
            for boundary in ("cb", "tb"):

                def receive(values: dict[str, torch.Tensor]) -> torch.Tensor:
                    receive_grid = values["grid"]
                    if input_kind == "ofdm":
                        receive_grid = ofdm_demodulate(
                            values["waveform"],
                            subcarriers=carrier.subcarriers,
                            symbols_per_slot=carrier.symbols_per_slot,
                            fft_size=carrier.fft_size,
                            cp_long=carrier.cp_long,
                            cp_short=carrier.cp_short,
                            numerology=carrier.numerology,
                            slot_index=carrier.slot_index,
                            batched=mode != "original",
                        )
                    decoded = receive_pusch(
                        config=config,
                        raw_receive_grid=receive_grid,
                        dmrs_sequence=values["dmrs"],
                        channel_estimators=plan._channel_estimators,
                        uci_route=plan._uci_route,
                        ldpc_decoder=(
                            None if mode == "original" else plan._ldpc_decoder
                        ),
                        fast_decoder=fidelity == "fast",
                        output_boundary=boundary,
                    )
                    if boundary == "cb":
                        return decoded.trace["decoded_code_blocks"]
                    return decoded.decoded_transport_block

                values = {
                    "grid": raw_grid,
                    "waveform": waveform,
                    "dmrs": dmrs,
                }
                runner: CudaGraphRunner[torch.Tensor] | None = None
                function: Callable[[], torch.Tensor]
                if mode == "graph":
                    runner = CudaGraphRunner(
                        receive,
                        warmup=3,
                        allow_fallback=False,
                        stream=plan.context.stream,
                        stable_inputs=True,
                    )
                    function = lambda runner=runner: runner(values)
                else:
                    function = lambda: receive(values)

                output, times = _measure(
                    function,
                    stream=plan.context.stream,
                    warmup=warmup,
                    iterations=iterations,
                )
                key = f"{input_kind}_to_{boundary}"
                results[key] = {
                    **_summary(times),
                    "shape": list(output.shape),
                    "dtype": str(output.dtype),
                    "sha256": _digest(output),
                }
                if runner is not None:
                    counters = runner.telemetry.snapshot().counters
                    graph_captures += int(counters.get("graph_capture_count", 0))
                    graph_replays += int(counters.get("graph_replay_count", 0))
                    runner.reset()

    return {
        "case": 7201,
        "device": str(torch.device(device)),
        "device_name": torch.cuda.get_device_name(torch.device(device)),
        "precision": precision,
        "mode": mode,
        "warmup": warmup,
        "iterations": iterations,
        "input_contract": {
            "grid_shape": list(raw_grid.shape),
            "waveform_shape": list(waveform.shape),
            "grid_dtype": str(raw_grid.dtype),
            "waveform_dtype": str(waveform.dtype),
            "waveform_source": "OFDM remodulation of the fixed noisy receive grid",
        },
        "boundaries": results,
        "graph_capture_count": graph_captures,
        "graph_replay_count": graph_replays,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--precision", choices=("fp32", "fp64"), default="fp64")
    parser.add_argument(
        "--mode", choices=("original", "prepared", "graph"), default="prepared"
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
