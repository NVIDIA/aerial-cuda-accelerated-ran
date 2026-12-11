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

"""Measure evaluation-context construction for nominal-allocation channel estimates."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import fields

import torch

from aerial_sls import RuntimeContext
from aerial_sls.link_adaptation import ILLA
from aerial_sls.phy import default_phy_params
from aerial_sls.scheduler.baseline.config import BaselineParameters
from aerial_sls.scheduler.baseline.limits import LayerLimits
from aerial_sls.scheduler.baseline.pairing import AllocationSearch
from aerial_sls.scheduler.baseline.rank_evaluation import RankEstimates
from aerial_sls.scheduler.baseline.scheduler import BaselinePfScheduler


def main() -> None:
    """Compare copying and borrowing without measuring allocation evaluation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--ues", type=int, default=16)
    parser.add_argument("--ports", type=int, default=64)
    args = parser.parse_args()
    if min(args.iterations, args.ues, args.ports) < 1:
        parser.error("iterations, ues, and ports must be positive")
    runtime = RuntimeContext(device=args.device, dtype=torch.float64)
    torch.set_num_threads(1)
    estimates = RankEstimates(
        effective_channel=torch.zeros(
            args.ues, 2, 17, args.ports, 2, dtype=torch.complex128, device=args.device
        ),
        sinr=torch.zeros(args.ues, 2, 17, 2, dtype=torch.float64, device=args.device),
        mcs=torch.full((args.ues, 2, 17), -1, dtype=torch.long, device=args.device),
        tbs=torch.zeros(args.ues, 2, 17, dtype=torch.float64, device=args.device),
    )
    global_ues = max(210, args.ues)
    inputs = dict(
        layer_limits=LayerLimits(2, 16, 16),
        olla_offsets=torch.ones(global_ues, 16, dtype=torch.float64, device=args.device),
        delivered_average=torch.ones(global_ues, dtype=torch.float64, device=args.device),
        illa=ILLA(),
        phy=default_phy_params(runtime=runtime),
        regularization=BaselineParameters().rzf_regularization,
        target_bler=0.1,
        ce_error_adjust=BaselinePfScheduler().ce_error_adjust,
    )
    output = {
        "device": args.device,
        "dtype": "float64/complex128",
        "ues": args.ues,
        "ports": args.ports,
        "iterations": args.iterations,
        "rank_estimate_bytes": sum(
            getattr(estimates, item.name).nbytes for item in fields(estimates)
        ),
        "link_snapshot_bytes": inputs["olla_offsets"].nbytes + inputs["delivered_average"].nbytes,
    }
    for borrow in (False, True):
        times = []
        for iteration in range(args.iterations + 10):
            if args.device == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            search = AllocationSearch(estimates, **inputs, borrow_readonly=borrow)
            if args.device == "cuda":
                torch.cuda.synchronize()
            elapsed = 1000 * (time.perf_counter() - start)
            del search
            if iteration >= 10:
                times.append(elapsed)
        output["borrowed_median_ms" if borrow else "snapshot_median_ms"] = statistics.median(times)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
