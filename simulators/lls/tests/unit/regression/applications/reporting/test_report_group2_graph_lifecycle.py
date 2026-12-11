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

from __future__ import annotations

from aerial_lls.regression.applications.reporting.report_group2_graph_lifecycle import (
    build_report,
)


def _point(seconds: float, *, captures: int) -> dict[str, object]:
    return {
        "errors": 2,
        "error_rate": 0.002,
        "rng_final_offset": 99,
        "graph_capture_count": captures,
        "graph_replay_count": 100,
        "peak_reserved_bytes": 128 * 1024 * 1024,
        "family_runtime_seconds": seconds,
    }


def test_lifecycle_report_accepts_bounded_faster_graph() -> None:
    keys = ((10, "prach", 5003, 19), (100, "prach", 5003, 19))
    prepared = {key: _point(float(key[0]), captures=0) for key in keys}
    graph = {key: _point(float(key[0]) / 2, captures=1) for key in keys}

    report, failed = build_report(prepared, graph)

    assert not failed
    assert "Capture count independent of frame count | PASS" in report


def test_lifecycle_report_rejects_rng_or_capture_drift() -> None:
    keys = ((10, "prach", 5003, 19), (100, "prach", 5003, 19))
    prepared = {key: _point(float(key[0]), captures=0) for key in keys}
    graph = {
        keys[0]: _point(5.0, captures=1),
        keys[1]: _point(40.0, captures=2),
    }
    graph[keys[1]]["rng_final_offset"] = 100

    _report, failed = build_report(prepared, graph)

    assert failed
