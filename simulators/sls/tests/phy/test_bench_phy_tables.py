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

import json
import subprocess
import sys
from pathlib import Path


def test_table_benchmark_reports_cold_construction_and_cached_access() -> None:
    script = Path(__file__).resolve().parents[2] / "benchmarks" / "bench_phy_tables.py"
    result = subprocess.run(
        [sys.executable, str(script), "--samples", "1", "--device", "cpu"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["samples"] == 1
    assert report["configuration"]["device"] == "cpu"
    for phase in (
        "load",
        "construct",
        "cold_total",
        "warm_factory",
        "cached_access",
        "warm_configuration_sweep",
    ):
        assert report["timings_ms"][phase]["median"] >= 0
    assert report["sizing_cache"]["configurations_per_pass"] == 36
    assert report["sizing_cache"]["unique_sizing_keys"] == 48
    assert report["sizing_cache"]["warm_hits"] == 360
    assert report["sizing_cache"]["warm_misses"] == 0
    assert report["sizing_cache"]["currsize"] >= 48
    assert report["runtime_curves"] == 4807
    assert report["dense_index_bytes"] == 122304
