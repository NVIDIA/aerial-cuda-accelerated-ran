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

"""Time float32 cuPHY tables for ranks 1–2 and widths 1–273 PRBs.

Run ``uv run python benchmarks/bench_phy_tables.py --samples 5 --threads 1``.
Each cold sample re-executes this script in a fresh process; timings exclude
Python/PyTorch imports and CUDA initialization, and measure process-cold caches,
not cold filesystem I/O. Add ``--device cuda`` to include device transfers.
The warm configuration sweep reuses 48 sizing keys across 36 configurations
and reports the installed LRU capacity and its warm hit/miss counts.
The parent prints JSON; ``_worker`` is the private child entry point.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path


def _measure_configuration_sweep(device: str) -> tuple[float, dict]:
    import torch

    from aerial_sls import RuntimeContext
    from aerial_sls.phy.parameters import MCS_TABLE, _tbs_tables, build_phy_params

    runtime = RuntimeContext(device=device)
    configurations = [
        (width, rank, allocation)
        for width in (48, 80, 128, 160, 216, 272)
        for rank in (1, 2)
        for allocation in (4, 8, 16)
    ]
    sizing_keys = {
        key
        for width, rank, allocation in configurations
        for key in (
            (len(MCS_TABLE), rank, max(3, width // allocation), 142 * allocation),
            (len(MCS_TABLE), rank, width, 142),
        )
    }

    def sweep() -> None:
        for width, rank, allocation in configurations:
            build_phy_params(
                max_rbs_scheduled=width,
                max_ue_rank=rank,
                scheduler_allocation_size_rbs=allocation,
                runtime=runtime,
            )
        if device == "cuda":
            torch.cuda.synchronize()

    sweep()
    before = _tbs_tables.cache_info()
    timings = []
    for _ in range(5):
        started = time.perf_counter()
        sweep()
        timings.append((time.perf_counter() - started) * 1000)
    after = _tbs_tables.cache_info()
    return statistics.median(timings), {
        "maxsize": after.maxsize,
        "currsize": after.currsize,
        "configurations_per_pass": len(configurations),
        "unique_sizing_keys": len(sizing_keys),
        "passes": len(timings),
        "warm_hits": after.hits - before.hits,
        "warm_misses": after.misses - before.misses,
    }


def _measure(threads: int, device: str) -> dict:
    import torch

    from aerial_sls import RuntimeContext
    from aerial_sls.phy.table_loader import load_phy_abstraction_bundle
    from aerial_sls.phy.parameters import build_phy_params, default_phy_params

    runtime = RuntimeContext(device=device)
    torch.set_num_threads(threads)
    if device == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    bundle = load_phy_abstraction_bundle()
    loaded = time.perf_counter()
    params = build_phy_params(max_rbs_scheduled=273, runtime=runtime)
    if device == "cuda":
        torch.cuda.synchronize()
    constructed = time.perf_counter()
    build_phy_params(max_rbs_scheduled=273, runtime=runtime)
    if device == "cuda":
        torch.cuda.synchronize()
    warm = time.perf_counter()
    default_phy_params(runtime=runtime)
    if device == "cuda":
        torch.cuda.synchronize()
    repetitions = 1000
    cached_started = time.perf_counter()
    for _ in range(repetitions):
        default_phy_params(runtime=runtime)
    cached_finished = time.perf_counter()
    sweep_ms, sizing_cache = _measure_configuration_sweep(device)
    index = params.curve_index_by_prb_count
    return {
        "configuration": {
            "device": device,
            "device_name": torch.cuda.get_device_name() if device == "cuda" else platform.machine(),
            "dtype": "float32",
            "threads": threads,
            "max_prbs": 273,
            "max_rank": 2,
            "architecture": platform.machine(),
            "torch_version": torch.__version__,
        },
        "runtime_curves": len(bundle.runtime_keys),
        "dense_index_bytes": index.numel() * index.element_size(),
        "sizing_cache": sizing_cache,
        "timings_ms": {
            "load": (loaded - started) * 1000,
            "construct": (constructed - loaded) * 1000,
            "cold_total": (constructed - started) * 1000,
            "warm_factory": (warm - constructed) * 1000,
            "cached_access": (cached_finished - cached_started) * 1000 / repetitions,
            "warm_configuration_sweep": sweep_ms,
        },
    }


def main() -> None:
    """Measure cuPHY table initialization and print a JSON timing report.

    Reads ``--samples``, ``--threads``, and ``--device`` from process arguments.
    Each sample runs in a fresh child process; the report includes configuration,
    curve count, index size in bytes, sizing-cache capacity and warm sweep
    hit/miss counts, and median/minimum/maximum phase timings in milliseconds.
    The sweep uses 36 configurations and five warm passes per sample.
    Import time and CUDA initialization are excluded.

    Returns:
        ``None`` after printing the report to stdout.

    Raises:
        SystemExit: If argument parsing fails, counts are nonpositive, or help
            is requested.
        subprocess.CalledProcessError: If a measurement child process fails.
        OSError: If a child process cannot be started.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.samples < 1 or args.threads < 1:
        parser.error("samples and threads must be positive")
    rows = []
    for _ in range(args.samples):
        result = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "_worker",
                str(args.threads),
                args.device,
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        rows.append(json.loads(result.stdout))
    report = {
        key: rows[0][key]
        for key in ("configuration", "runtime_curves", "dense_index_bytes", "sizing_cache")
    }
    report["samples"] = args.samples
    report["timings_ms"] = {
        phase: {
            "median": statistics.median(row["timings_ms"][phase] for row in rows),
            "min": min(row["timings_ms"][phase] for row in rows),
            "max": max(row["timings_ms"][phase] for row in rows),
        }
        for phase in rows[0]["timings_ms"]
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "_worker":
        print(json.dumps(_measure(int(sys.argv[2]), sys.argv[3])))
    else:
        main()
