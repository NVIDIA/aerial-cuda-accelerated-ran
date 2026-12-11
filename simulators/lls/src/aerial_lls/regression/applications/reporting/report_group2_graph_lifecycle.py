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

"""Aggregate focused Group 2 CUDA-graph lifecycle evidence."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

PointKey = tuple[int, str, int, int]


def _load_points(paths: list[Path]) -> dict[PointKey, dict[str, object]]:
    result: dict[PointKey, dict[str, object]] = {}
    for path in paths:
        document = json.loads(path.read_text(encoding="utf-8"))
        for point in document["points"]:
            if float(point["snr_offset_db"]) != 0.0:
                continue
            key = (
                int(point["frames"]),
                str(point["channel"]),
                int(point["case_id"]),
                int(point["family_id"]),
            )
            if key in result:
                raise ValueError(f"duplicate lifecycle point {key}")
            result[key] = point
    return result


def build_report(
    prepared: dict[PointKey, dict[str, object]],
    graph: dict[PointKey, dict[str, object]],
) -> tuple[str, bool]:
    if prepared.keys() != graph.keys():
        missing = sorted(prepared.keys() ^ graph.keys())
        raise ValueError(f"prepared/graph lifecycle inventories differ: {missing}")
    lines = [
        "# Group 2 CUDA Graph Lifecycle Qualification",
        "",
        "Focused required-SNR checks at 10, 100, and 960 frames. Runtime is "
        "the measured family time; memory is peak CUDA reserved memory for "
        "the worker running that point.",
        "",
        "| Frames | Family | Channel/case | Prepared (s) | Graph (s) | Graph change | Errors | RNG offset | Signatures | Captures/replays | Graph peak MiB | Result |",
        "|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    failed = False
    captures: dict[tuple[str, int, int], set[int]] = defaultdict(set)
    memory: dict[tuple[str, int, int], list[tuple[int, int]]] = defaultdict(list)
    for key in sorted(prepared):
        frames, channel, case_id, family = key
        eager = prepared[key]
        captured = graph[key]
        exact = (
            int(eager["errors"]) == int(captured["errors"])
            and float(eager["error_rate"]) == float(captured["error_rate"])
            and eager["rng_final_offset"] == captured["rng_final_offset"]
        )
        capture_count = int(captured["graph_capture_count"])
        replay_count = int(captured["graph_replay_count"])
        eager_seconds = float(eager["family_runtime_seconds"])
        graph_seconds = float(captured["family_runtime_seconds"])
        change = 100.0 * (graph_seconds / eager_seconds - 1.0)
        speed_gate = frames < 100 or change <= -10.0
        passed = exact and capture_count > 0 and speed_gate
        failed |= not passed
        signature = (channel, case_id, family)
        signature_count = int(captured.get("graph_signature_count", 0))
        captures[signature].add(signature_count or capture_count)
        memory[signature].append((frames, int(captured["peak_reserved_bytes"])))
        lines.append(
            f"| {frames} | {family} | {channel.upper()} {case_id} | "
            f"{eager_seconds:.3f} | {graph_seconds:.3f} | {change:+.1f}% | "
            f"{captured['errors']} | {captured['rng_final_offset']} | "
            f"{signature_count or capture_count} | "
            f"{capture_count}/{replay_count} | "
            f"{int(captured['peak_reserved_bytes']) / (1024 * 1024):.1f} | "
            f"{'PASS' if passed else 'FAIL'} |"
        )

    captures_bounded = all(len(values) == 1 for values in captures.values())
    memory_bounded = True
    for values in memory.values():
        values.sort()
        if len(values) > 1:
            smallest = values[0][1]
            largest = values[-1][1]
            memory_bounded &= largest <= smallest * 1.25 + 64 * 1024 * 1024
    failed |= not captures_bounded or not memory_bounded
    lines.extend(
        (
            "",
            "## Lifecycle gates",
            "",
            "| Gate | Result |",
            "|---|:---:|",
            "| Exact prepared/graph errors and RNG offsets | "
            f"{'PASS' if all(int(prepared[key]['errors']) == int(graph[key]['errors']) and prepared[key]['rng_final_offset'] == graph[key]['rng_final_offset'] for key in prepared) else 'FAIL'} |",
            "| Capture count independent of frame count | "
            f"{'PASS' if captures_bounded else 'FAIL'} |",
            "| Peak memory independent of frame count (25% + 64 MiB tolerance) | "
            f"{'PASS' if memory_bounded else 'FAIL'} |",
            "| At least 10% graph speedup for 100/960-frame points | "
            f"{'PASS' if all(int(key[0]) < 100 or float(graph[key]['family_runtime_seconds']) <= 0.9 * float(prepared[key]['family_runtime_seconds']) for key in prepared) else 'FAIL'} |",
            "",
        )
    )
    return "\n".join(lines), failed
