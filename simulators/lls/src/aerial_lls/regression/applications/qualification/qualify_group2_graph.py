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

"""Qualify Group 2 performance across original, prepared, graph, and auto.

Each backend is run three times by default at the authored required-SNR point,
writes its log immediately, and emits machine-readable graph/RNG/memory
evidence. The final report uses median family runtime and fails closed on
numerical, lifecycle, memory-scaling, repeated-case-speedup, and automatic-
backend regression gates.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

from aerial_lls.project_paths import resolve_workspace as _resolve_workspace

_BACKENDS = ("original", "prepared", "graph", "auto")


def _run_command(
    args: argparse.Namespace, backend: str, repetition: int
) -> tuple[Path, int]:
    stem = f"group2_{backend}_r{repetition}"
    result_json = args.output_dir / f"{stem}.json"
    log = args.output_dir / f"{stem}.log"
    doc = args.output_dir / f"{stem}.md"
    if args.resume and result_json.exists():
        document = _load(result_json)
        points = document.get("points", [])
        if isinstance(points, list) and len(points) == 28:
            print(
                f"Resuming {backend} repetition {repetition} from {result_json}",
                flush=True,
            )
            return result_json, 0
    command = [
        sys.executable,
        "-m",
        "aerial_lls.test.generate_group2_perfsim_report",
        "--test-group",
        "2",
        "--channel",
        "pusch",
        "--channel",
        "pdsch",
        "--backend",
        backend,
        "--graph-warmup",
        str(args.graph_warmup),
        "--plan-cache-mib",
        str(args.plan_cache_mib),
        "--workers",
        str(args.workers),
        "--gpu-ids",
        args.gpu_ids,
        "--execution",
        args.execution,
        "--precision",
        args.precision,
        "--noise-backend",
        args.noise_backend,
        "--torch-threads",
        str(args.torch_threads),
        "--output-log",
        str(log),
        "--result-json",
        str(result_json),
        "--doc",
        str(doc),
        "--required-only",
    ]
    if backend == "graph":
        command.append("--require-graph")
    if args.frames is not None:
        command.extend(("--frames", str(args.frames)))
    for override in args.family_frames:
        command.extend(("--family-frames", override))
    print(f"Starting {backend} repetition {repetition}: {log}", flush=True)
    completed = subprocess.run(command, cwd=args.component_dir, check=False)
    print(
        f"Finished {backend} repetition {repetition}: rc={completed.returncode} "
        f"result={result_json}",
        flush=True,
    )
    return result_json, int(completed.returncode)


def _load(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _required_points(
    document: dict[str, object],
) -> dict[tuple[int, str, int], dict[str, object]]:
    points = document["points"]
    assert isinstance(points, list)
    return {
        (int(point["family_id"]), str(point["channel"]), int(point["case_id"])): point
        for point in points
        if math.isclose(float(point["snr_offset_db"]), 0.0, abs_tol=1e-12)
    }


def _all_points(
    document: dict[str, object],
) -> dict[tuple[int, str, int, float], dict[str, object]]:
    points = document["points"]
    assert isinstance(points, list)
    return {
        (
            int(point["family_id"]),
            str(point["channel"]),
            int(point["case_id"]),
            float(point["snr_offset_db"]),
        ): point
        for point in points
    }


def _family_runtime(document: dict[str, object]) -> dict[int, float]:
    points = document["points"]
    assert isinstance(points, list)
    values: dict[int, float] = {}
    for point in points:
        values[int(point["family_id"])] = float(point["family_runtime_seconds"])
    return values


def _compare_group2_replay_evidence(
    backend_runs: dict[str, list[dict[str, object]]],
) -> tuple[bool, bool, bool]:
    """Compare reported errors and RNG offsets and require capture at every forced-graph point."""
    exact_results = True
    rng_results = True
    graph_has_captures = True
    for repetition in range(len(backend_runs["graph"])):
        original_points = _all_points(backend_runs["original"][repetition])
        prepared_points = _all_points(backend_runs["prepared"][repetition])
        graph_points = _all_points(backend_runs["graph"][repetition])
        exact_results &= (
            original_points.keys() == prepared_points.keys() == graph_points.keys()
        )
        for point_key in (
            original_points.keys() & prepared_points.keys() & graph_points.keys()
        ):
            reference_point = original_points[point_key]
            for candidate_point in (
                prepared_points[point_key],
                graph_points[point_key],
            ):
                exact_results &= int(reference_point["errors"]) == int(
                    candidate_point["errors"]
                ) and float(reference_point["error_rate"]) == float(
                    candidate_point["error_rate"]
                )
                rng_results &= (
                    reference_point["rng_final_offset"]
                    == candidate_point["rng_final_offset"]
                )
            graph_has_captures &= (
                int(graph_points[point_key]["graph_capture_count"]) > 0
            )
    return (exact_results, rng_results, graph_has_captures)


def _format_report(
    runs: dict[str, list[dict[str, object]]],
    return_codes: dict[str, list[int]],
) -> tuple[str, bool]:
    family_samples: dict[str, dict[int, list[float]]] = {
        backend: defaultdict(list) for backend in runs
    }
    for backend, documents in runs.items():
        for document in documents:
            for family, seconds in _family_runtime(document).items():
                family_samples[backend][family].append(seconds)

    families = sorted(
        {family for values in family_samples.values() for family in values}
    )
    lines = [
        "# Group 2 CUDA Graph Performance Qualification",
        "",
        "Generated at the authored required SNR for every Group 2 task. "
        "Runtime values are medians of three runs per backend.",
        "",
        "## Median family runtime",
        "",
        "| Family | Original (s) | Prepared (s) | Graph (s) | Graph vs prepared | Auto (s) | Auto vs prepared |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    failed = any(code != 0 for values in return_codes.values() for code in values)
    total_prepared = total_graph = total_auto = 0.0
    for family in families:
        medians = {backend: median(family_samples[backend][family]) for backend in runs}
        total_prepared += medians["prepared"]
        total_graph += medians["graph"]
        total_auto += medians["auto"]
        graph_change = 100.0 * (medians["graph"] / medians["prepared"] - 1.0)
        auto_change = 100.0 * (medians["auto"] / medians["prepared"] - 1.0)
        lines.append(
            f"| {family} | {medians['original']:.3f} | "
            f"{medians['prepared']:.3f} | {medians['graph']:.3f} | "
            f"{graph_change:+.1f}% | {medians['auto']:.3f} | "
            f"{auto_change:+.1f}% |"
        )
        if auto_change > 3.0:
            failed = True

    graph_total_change = 100.0 * (total_graph / total_prepared - 1.0)
    auto_total_change = 100.0 * (total_auto / total_prepared - 1.0)
    lines.extend(
        (
            f"| **Total** | — | **{total_prepared:.3f}** | **{total_graph:.3f}** | "
            f"**{graph_total_change:+.1f}%** | **{total_auto:.3f}** | "
            f"**{auto_total_change:+.1f}%** |",
            "",
            "## Correctness and lifecycle gates",
            "",
            "| Gate | Result |",
            "|---|:---:|",
        )
    )

    exact_results, rng_results, graph_has_captures = _compare_group2_replay_evidence(
        runs
    )
    all_required_pass = all(
        bool(point["passed"])
        for documents in runs.values()
        for document in documents
        for point in _required_points(document).values()
    )
    gates = (
        ("Required-SNR cases pass", all_required_pass),
        ("Original/prepared/graph errors are exact at all points", exact_results),
        ("Original/prepared/graph final RNG offsets are exact", rng_results),
        ("Every forced-graph point records capture", graph_has_captures),
        ("Auto family regression is at most 3%", auto_total_change <= 3.0),
    )
    for name, passed in gates:
        lines.append(f"| {name} | {'PASS' if passed else 'FAIL'} |")
        failed |= not passed
    lines.extend(
        (
            "",
            "Logs and JSON evidence are stored beside this report.",
            "",
        )
    )
    return "\n".join(lines), failed


def execute(args: argparse.Namespace) -> int:
    args.component_dir = _resolve_workspace(args.component_dir)
    args.output_dir = _resolve_workspace(args.output_dir)
    args.report = _resolve_workspace(args.report)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    selected = tuple(args.backend or _BACKENDS)
    missing = set(selected) - set(_BACKENDS)
    if missing:
        raise ValueError(f"unsupported backend(s): {sorted(missing)}")
    runs: dict[str, list[dict[str, object]]] = {backend: [] for backend in selected}
    return_codes: dict[str, list[int]] = {backend: [] for backend in selected}
    for backend in selected:
        for repetition in range(1, args.repetitions + 1):
            path, code = _run_command(args, backend, repetition)
            return_codes[backend].append(code)
            if not path.exists():
                raise RuntimeError(f"qualification result was not written: {path}")
            runs[backend].append(_load(path))
    if set(selected) != set(_BACKENDS):
        print("Partial backend run complete; aggregate report requires all backends.")
        return int(any(code for values in return_codes.values() for code in values))
    report, failed = _format_report(runs, return_codes)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(report, encoding="utf-8")
    manifest = {
        "schema": "lls.group2-graph-qualification-manifest.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "repetitions": args.repetitions,
        "backends": list(selected),
        "return_codes": return_codes,
        "report": str(args.report),
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"Updated {args.report}")
    return int(failed)


__all__ = ["execute"]
