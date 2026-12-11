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

"""Compare serial and batched PUSCH RKHS windows for one Mode-10 case.

The synthetic received grid isolates the estimator from TX/RX processing.
This benchmark is diagnostic; it does not replace a full perfsim campaign.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace

import torch

from aerial_lls.pusch.catalogs.performance import pusch_performance_case
from aerial_lls.pusch.rkhs import PuschRkhsEstimator


def _measure(
    estimator: PuschRkhsEstimator,
    received: torch.Tensor,
    reference: torch.Tensor,
    *,
    repeats: int,
) -> tuple[dict[str, float], torch.Tensor]:
    device = received.device
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device=device))
    with torch.cuda.stream(stream):
        for _ in range(2):
            estimator.run(received, reference)
    torch.cuda.current_stream(device=device).wait_stream(stream)
    torch.cuda.synchronize(device=device)

    graph = torch.cuda.CUDAGraph()
    started = time.perf_counter()
    with torch.cuda.graph(graph, stream=stream):
        output = estimator.run(received, reference)
    torch.cuda.synchronize(device=device)
    capture_seconds = time.perf_counter() - started

    replay_seconds = []
    for _ in range(repeats):
        started = time.perf_counter()
        graph.replay()
        torch.cuda.synchronize(device=device)
        replay_seconds.append(time.perf_counter() - started)
    result = output.clone()
    return {
        "capture_seconds": capture_seconds,
        "median_replay_seconds": sorted(replay_seconds)[repeats // 2],
    }, result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=int, default=7916)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1 or args.repeats % 2 != 1:
        parser.error("--repeats must be a positive odd number")
    device = torch.device(args.device)
    if device.type != "cuda":
        parser.error("this graph benchmark requires a CUDA device")

    config = pusch_performance_case(args.case).config(channel_estimator=2)
    config = replace(
        config,
        dmrs=replace(config.dmrs, symbols=(config.dmrs.symbols[0],)),
    )
    if config.allocation.rb_size <= 64:
        parser.error("batched windows require more than 64 PRBs")
    generator = torch.Generator(device=device).manual_seed(args.case)
    received = torch.randn(
        (
            config.carrier.subcarriers,
            config.carrier.symbols_per_slot,
            config.channel.output_antennas,
        ),
        dtype=torch.complex64,
        device=device,
        generator=generator,
    )
    reference = torch.ones(
        (6 * config.allocation.rb_size, 1),
        dtype=torch.complex64,
        device=device,
    )
    measurements = {}
    outputs = {}
    for name, batched in (("serial", False), ("batched", True)):
        estimator = PuschRkhsEstimator(
            config,
            device=device,
            complex_dtype=torch.complex64,
            batch_windows=batched,
        )
        measurements[name], outputs[name] = _measure(
            estimator,
            received,
            reference,
            repeats=args.repeats,
        )
    difference = (outputs["serial"] - outputs["batched"]).abs()
    print(
        json.dumps(
            {
                "case": args.case,
                "device": str(device),
                "resource_blocks": config.allocation.rb_size,
                "layers": config.allocation.layers,
                "receive_antennas": config.channel.output_antennas,
                "measurements": measurements,
                "graph_replay_speedup": (
                    measurements["serial"]["median_replay_seconds"]
                    / measurements["batched"]["median_replay_seconds"]
                ),
                "max_absolute_estimate_difference": difference.max().item(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
