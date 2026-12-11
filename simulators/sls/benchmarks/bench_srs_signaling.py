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

"""Measure the runtime and memory cost of SRS signaling in downlink-only TDD.

This reusable benchmark compares CSI-RS alone with CSI-RS plus SRS. See
docs/performance/alternatives.md for the scenarios, measurement
methodology, and interpretation limits. Slot execution is timed separately
from runtime initialization and feedback warmup.

    uv run python benchmarks/bench_srs_signaling.py --device cpu --repeats 3
    uv run python benchmarks/bench_srs_signaling.py --device cuda --repeats 3
    uv run python benchmarks/bench_srs_signaling.py --scenario reference-21 --device cuda --seed 0
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

_RESULT_PREFIX = "RESULT_JSON "


def _peak_rss_mib() -> float | None:
    """Return process peak RSS in MiB when the platform provides it."""
    try:
        import resource

        peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except (ImportError, AttributeError, OSError, NotImplementedError):
        return None
    if peak_rss is None:
        return None
    rss_scale = 1 if sys.platform == "darwin" else 1024
    return peak_rss * rss_scale / 2**20


def _median_available(values) -> float | None:
    """Return the median of available measurements, or None if none exist."""
    available = [value for value in values if value is not None]
    return statistics.median(available) if available else None


def _snapshot(value):
    import torch

    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if dataclasses.is_dataclass(value):
        return {f.name: _snapshot(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {key: _snapshot(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return tuple(_snapshot(item) for item in value)
    return value


def _compare(actual, expected, *, device: str) -> int:
    import torch

    if isinstance(actual, torch.Tensor):
        tolerance = {"rtol": 0, "atol": 0} if device == "cpu" else {}
        torch.testing.assert_close(actual, expected, equal_nan=True, **tolerance)
        return 1
    if isinstance(actual, dict):
        assert actual.keys() == expected.keys()
        return sum(_compare(actual[key], expected[key], device=device) for key in actual)
    if isinstance(actual, tuple):
        assert len(actual) == len(expected)
        return sum(_compare(a, e, device=device) for a, e in zip(actual, expected, strict=True))
    assert actual == expected
    return 0


def _build_simulation(*, scenario: str, arm: str, seed: int, runtime=None):
    import aerial_sls as sls

    if scenario == "reference-21":
        from bench_slot_breakdown import build_reference_simulation

        simulation = build_reference_simulation(runtime=runtime)
        simulation.sim = dataclasses.replace(
            simulation.sim, duplex="TDD", tdd_pattern="DDDSU", seed=seed
        )
    else:
        simulation = sls.Simulation(
            sls.Scene(
                num_tiers=0,
                num_ues_cell=1,
                bs_ant=(2, 2),
                bs_subarray=(1, 1),
                ue_ant=(1, 1),
            ),
            channel=sls.Channel(backend="native"),
            runtime=runtime or sls.RuntimeContext(device="cpu"),
            csi=sls.Csi(type="csirs", availability_rate_ms=2.5),
            scheduler=sls.Scheduler(algorithm="greedy", num_threads=1),
            phy=sls.Phy(bandwidth_mhz=20, receiver_num_threads=1),
            sim=sls.SimConfig(
                duplex="TDD", direction="dl", tdd_pattern="DDDSU", num_slots=11, seed=seed
            ),
        )
    if arm == "mixed":
        simulation.csi += (
            sls.Csi(type="srs", availability_rate_ms=simulation.csi[0].availability_rate_ms),
        )
    return simulation


def _run_child(args) -> None:
    import torch

    import aerial_sls as sls
    from aerial_sls import engine

    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    runtime = sls.RuntimeContext(device=args.device)
    is_cuda = args.device == "cuda"

    def synchronize():
        if is_cuda:
            torch.cuda.synchronize()

    phase_times = {}

    def timed(name, function):
        def wrapped(*positional, **keywords):
            synchronize()
            start = time.perf_counter()
            value = function(*positional, **keywords)
            synchronize()
            phase_times[name] = phase_times.get(name, 0.0) + time.perf_counter() - start
            return value

        return wrapped

    simulation = _build_simulation(
        scenario=args.scenario, arm=args.arm, seed=args.seed, runtime=runtime
    )
    estimate = simulation.estimate_memory()
    if is_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    synchronize()
    start = time.perf_counter()
    simulation.gen_drop(seed=args.seed)
    synchronize()
    drop_seconds = time.perf_counter() - start
    with (
        patch.object(engine, "_execute_slot_loop", timed("slot_loop_s", engine._execute_slot_loop)),
        patch.object(
            engine,
            "_prepare_slot_runtimes",
            timed("setup_s", engine._prepare_slot_runtimes),
        ),
        patch.object(engine, "_warmup_downlink", timed("dl_warmup_s", engine._warmup_downlink)),
        patch.object(engine, "_warmup_uplink", timed("srs_warmup_s", engine._warmup_uplink)),
        patch.object(
            engine,
            "update_uplink_feedback",
            timed("srs_periodic_s", engine.update_uplink_feedback),
        ),
    ):
        synchronize()
        start = time.perf_counter()
        results = simulation.run()
        synchronize()
        run_seconds = time.perf_counter() - start
    allocated = torch.cuda.max_memory_allocated() if is_cuda else 0
    reserved = torch.cuda.max_memory_reserved() if is_cuda else 0
    row = {
        "scenario": args.scenario,
        "arm": args.arm,
        "device": args.device,
        "device_name": torch.cuda.get_device_name() if is_cuda else "CPU",
        "torch_version": torch.__version__,
        "seed": args.seed,
        "slot_loop_s": phase_times["slot_loop_s"],
        "setup_s": phase_times["setup_s"],
        "drop_s": drop_seconds,
        "run_s": run_seconds,
        "dl_warmup_s": phase_times.get("dl_warmup_s", 0.0),
        "srs_warmup_s": phase_times.get("srs_warmup_s", 0.0),
        "srs_periodic_s": phase_times.get("srs_periodic_s", 0.0),
        "peak_rss_mib": _peak_rss_mib(),
        "peak_cuda_allocated_mib": allocated / 2**20,
        "peak_cuda_reserved_mib": reserved / 2**20,
        "estimated_mib": estimate.total_bytes / 2**20,
        "cuda_allocated_within_estimate": allocated <= estimate.total_bytes if is_cuda else None,
        "feedback_occasions": results.feedback.occasion_slots,
    }
    assert results.uplink is None
    expected = {"csirs": (0,) if args.scenario == "reference-21" else (0, 5, 10)}
    if args.arm == "mixed":
        expected["srs"] = (4,) if args.scenario == "reference-21" else (4, 9)
    assert results.feedback.occasion_slots == expected
    torch.save(
        {
            "geometry": _snapshot(
                {
                    name: getattr(simulation.drop, name)
                    for name in ("prop_loss", "serving_cell", "geometry_sinr", "geometry_snr")
                }
            ),
            "downlink": _snapshot(results.downlink),
        },
        args.snapshot,
    )
    print(_RESULT_PREFIX + json.dumps(row), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--scenario", choices=("small", "reference-21"), default="small")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--arm", choices=("csirs", "mixed"), help=argparse.SUPPRESS)
    parser.add_argument("--snapshot", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.scenario == "reference-21" and args.device != "cuda":
        parser.error("--scenario reference-21 requires --device cuda and gpu3gppchan")
    if args.arm is not None:
        _run_child(args)
        return
    if args.repeats < 1:
        parser.error("--repeats must be positive")

    import torch

    rows = []
    compared_tensors = 0
    environment = os.environ.copy()
    source = str(Path(__file__).resolve().parents[1] / "src")
    environment["PYTHONPATH"] = os.pathsep.join(
        filter(None, [source, environment.get("PYTHONPATH")])
    )
    with tempfile.TemporaryDirectory(prefix="aerial-srs-bench-") as temporary:
        for repeat in range(args.repeats):
            snapshots = []
            for arm in ("csirs", "mixed"):
                snapshot = Path(temporary) / f"{repeat}-{arm}.pt"
                completed = subprocess.run(
                    [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "--device",
                        args.device,
                        "--scenario",
                        args.scenario,
                        "--seed",
                        str(args.seed),
                        "--arm",
                        arm,
                        "--snapshot",
                        str(snapshot),
                    ],
                    env=environment,
                    capture_output=True,
                    text=True,
                )
                if completed.returncode:
                    raise RuntimeError(completed.stderr or completed.stdout)
                line = next(
                    line
                    for line in completed.stdout.splitlines()
                    if line.startswith(_RESULT_PREFIX)
                )
                row = json.loads(line.removeprefix(_RESULT_PREFIX))
                rows.append(row)
                snapshots.append(torch.load(snapshot, weights_only=True))
                print(
                    f"Completed {args.device} {arm}, repetition {repeat + 1}/{args.repeats}",
                    flush=True,
                )
            compared_tensors += _compare(snapshots[0], snapshots[1], device=args.device)

    numeric_fields = [key for key in rows[0] if key.endswith(("_s", "_mib"))]
    medians = {
        arm: {
            key: _median_available(row[key] for row in rows if row["arm"] == arm)
            for key in numeric_fields
        }
        for arm in ("csirs", "mixed")
    }
    report = {
        "rows": rows,
        "medians": medians,
        "delta": {
            key: (
                medians["mixed"][key] - medians["csirs"][key]
                if medians["mixed"][key] is not None and medians["csirs"][key] is not None
                else None
            )
            for key in numeric_fields
        },
        "paired_geometry_and_payload_match": True,
        "compared_tensors": compared_tensors,
    }
    encoded = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(encoded + "\n")
    print(encoded)


if __name__ == "__main__":
    main()
