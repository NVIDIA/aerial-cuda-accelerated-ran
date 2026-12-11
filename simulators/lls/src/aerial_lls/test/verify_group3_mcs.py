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

"""Replay the Section 6.4 MCS table at five frames without searching MCS."""

from __future__ import annotations

import argparse
import gc
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from multiprocessing import get_context
from pathlib import Path

SNRS_DB = (-6, 0, 6, 12, 18, 24, 30)
TABLE_HEADER = (
    "| TC | Channel | L | -6 dB | 0 dB | 6 dB | 12 dB | 18 dB | 24 dB | 30 dB |"
)
DEFAULT_TABLE = Path(__file__).resolve().parents[1] / "data/group3_mcs_table.md"


def table_points(table: Path, mode: str) -> dict[int, tuple[int | None, ...]]:
    """Read the listed MCS for one estimator; ``--`` means MCS 0 must fail."""

    index = {"mmse": 0, "dft": 1, "rkhs": 2, "perfect": 3}[mode]
    lines = table.read_text(encoding="utf-8").splitlines()
    # Section 6.3 has the same SNR header for SINR values; the MCS table is last.
    start = len(lines) - 1 - lines[::-1].index(TABLE_HEADER) + 2
    points: dict[int, tuple[int | None, ...]] = {}
    for line in lines[start:]:
        if not line.startswith("| 79"):
            break
        cells = [value.strip() for value in line.strip("|").split("|")]
        case_id = int(cells[0])
        points[case_id] = tuple(
            None if (value := cell.split("/")[index].strip()) == "--" else int(value)
            for cell in cells[3:]
        )
    if set(points) != set(range(7911, 7919)) or any(
        len(row) != len(SNRS_DB) for row in points.values()
    ):
        raise ValueError("Section 6.4 must have eight cases and seven SNRs")
    return points


def _validate_search_mode(
    payload: dict[str, object],
    mode: str,
) -> None:
    """Preserve one bounded stage of the existing calculation."""
    if payload.get("schema") != "lls.group3-mcs-search.v1":
        raise ValueError("Group 3 MCS search file has the wrong schema")
    configuration = payload.get("configuration", {})
    expected_knowledge = "perfect" if mode == "perfect" else "estimated"
    expected_estimator = None if mode == "perfect" else mode
    if (
        configuration.get("channel_knowledge") != expected_knowledge
        or configuration.get("estimated_channel_estimator") != expected_estimator
    ):
        raise ValueError(f"Group 3 MCS search file does not match {mode} channel mode")


def search_points(path: Path, mode: str) -> dict[int, tuple[int | None, ...]]:
    """Read one channel profile's choices from a Group 3 MCS search."""

    payload = json.loads(path.read_text(encoding="utf-8"))
    _validate_search_mode(payload, mode)
    result = {}
    for case in payload["cases"]:
        case_id = int(case["case_id"])
        if case_id in result:
            raise ValueError(f"duplicate Group 3 MCS case {case_id}")
        rows = case["snr_results"]
        if tuple(float(row["snr_db"]) for row in rows) != SNRS_DB:
            raise ValueError(f"Group 3 MCS case {case_id} has incomplete SNR coverage")
        result[case_id] = tuple(
            None if row["selected_mcs"] is None else int(row["selected_mcs"])
            for row in rows
        )
    if set(result) != set(range(7911, 7919)):
        raise ValueError("Group 3 MCS file must cover all eight cases")
    if any(
        mcs is not None and not 0 <= mcs <= 27 for row in result.values() for mcs in row
    ):
        raise ValueError("Group 3 MCS file has an out-of-range MCS")
    return result


def dft_search_points(path: Path) -> dict[int, tuple[int | None, ...]]:
    """Read DFT choices from a completed Group 3 MCS search."""

    return search_points(path, "dft")


def _run_gpu(
    mode: str,
    gpu_id: int,
    cases: list[tuple[int, tuple[int | None, ...]]],
) -> list[dict[str, object]]:
    import torch

    from aerial_lls.pusch import PuschPerformancePlan
    from aerial_lls.regression.applications.performance.group3_mcs_search import (
        _resolved_config,
    )
    from aerial_lls.runtime import ExecutionPolicy
    from aerial_lls.runtime.numerical_policy import RuntimeConfig

    torch.set_num_threads(1)
    device = f"cuda:{gpu_id}"
    runtime = RuntimeConfig.create(
        device=device,
        fidelity="fast",
        precision="fp32",
        noise_backend="torch",
        torch_threads=1,
        workload="performance",
        backend="graph",
        graph_scope="stage",
        graph_warmup=3,
        plan_cache_mib=1024,
        require_graph=True,
        report_backend_decisions=True,
    )
    policy = ExecutionPolicy(
        device=device,
        fidelity="fast",
        precision="fp32",
        noise_backend="torch",
        torch_threads=1,
        optimization_backend="graph",
        graph_warmup=3,
        plan_cache_mib=1024,
        require_graph=True,
        report_backend_decisions=True,
    )
    rows: list[dict[str, object]] = []
    with runtime.activated():
        for case_id, choices in cases:
            for snr_db, chosen_mcs in zip(SNRS_DB, choices, strict=True):
                tested_mcs = 0 if chosen_mcs is None else chosen_mcs
                config = _resolved_config(
                    case_id,
                    snr_db,
                    tested_mcs,
                    5,
                    perfect_channel=(mode == "perfect"),
                    estimated_channel_estimator={"rkhs": 2, "dft": 4}.get(mode),
                )
                plan = PuschPerformancePlan(config, policy)
                started = time.perf_counter()
                try:
                    result = plan.run(None)
                    errors = int(result.transport_block_errors)
                    blocks = int(result.transport_blocks)
                    tber = float(result.tber)
                finally:
                    plan.close()
                passed = tber >= 0.3 if chosen_mcs is None else tber < 0.3
                rows.append(
                    {
                        "case_id": case_id,
                        "snr_db": snr_db,
                        "mcs": chosen_mcs,
                        "tested_mcs": tested_mcs,
                        "errors": errors,
                        "blocks": blocks,
                        "tber": tber,
                        "passed": passed,
                        "device": device,
                        "runtime_seconds": time.perf_counter() - started,
                    }
                )
                del result, plan, config
                gc.collect()
            print(f"{mode} TC{case_id} complete on {device}", flush=True)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=("mmse", "rkhs", "dft", "perfect"), required=True
    )
    parser.add_argument("--table", type=Path, default=DEFAULT_TABLE)
    parser.add_argument(
        "--search-json",
        type=Path,
        help="completed Group 3 MCS search for the selected mode",
    )
    parser.add_argument("--gpu-ids", default="4,5,6,7")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        points = (
            table_points(args.table, args.mode)
            if args.search_json is None
            else search_points(args.search_json, args.mode)
        )
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        parser.error(str(error))
    try:
        gpu_ids = tuple(int(value.strip()) for value in args.gpu_ids.split(","))
    except ValueError as error:
        parser.error(f"invalid --gpu-ids: {error}")
    if not gpu_ids or len(set(gpu_ids)) != len(gpu_ids) or min(gpu_ids) < 0:
        parser.error("--gpu-ids must be a nonempty list of distinct nonnegative IDs")
    if args.dry_run:
        print(
            f"{args.mode}: {len(points) * len(SNRS_DB)} fixed-MCS points, "
            f"five frames, GPUs {gpu_ids}"
        )
        return 0

    assignments = [
        [
            (case_id, points[case_id])
            for case_id in sorted(points)[index :: len(gpu_ids)]
        ]
        for index in range(len(gpu_ids))
    ]
    started = time.perf_counter()
    rows: list[dict[str, object]] = []
    with ProcessPoolExecutor(
        max_workers=len(gpu_ids), mp_context=get_context("spawn")
    ) as pool:
        futures = [
            pool.submit(_run_gpu, args.mode, gpu_id, assignment)
            for gpu_id, assignment in zip(gpu_ids, assignments, strict=True)
        ]
        for future in as_completed(futures):
            rows.extend(future.result())
            print(f"{args.mode}: {len(rows)}/56 points complete", flush=True)
    rows.sort(key=lambda row: (row["case_id"], row["snr_db"]))
    elapsed = time.perf_counter() - started
    payload = {
        "schema": "lls.group3-fixed-mcs-replay.v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "mode": args.mode,
        "frames": 5,
        "elapsed_seconds": elapsed,
        "points": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    failures = [row for row in rows if not row["passed"]]
    print(
        f"{args.mode}: {len(rows) - len(failures)}/{len(rows)} verified "
        f"in {elapsed:.3f} s; output={args.output}",
        flush=True,
    )
    for row in failures:
        print("MISMATCH", row, flush=True)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
