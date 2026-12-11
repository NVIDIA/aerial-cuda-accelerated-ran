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

import runpy
from pathlib import Path
from typing import Any

import pytest
from matplotlib.figure import Figure

_BENCHMARKS = Path(__file__).parents[1] / "benchmarks"


@pytest.mark.parametrize(("slots", "expected"), [(1, 6.0), (5, 10.0), (1000, 1005.0)])
def test_projection_charges_setup_once(slots: int, expected: float) -> None:
    project = runpy.run_path(str(_BENCHMARKS / "_placement_projection.py"))["_project_seconds"]
    sample = {
        "gen_drop_seconds": 2.0,
        "run_seconds": 8.0,
        "slots_seconds": 5.0,
        "num_slots": 5,
    }
    assert project(sample, slots) == expected


def test_duration_conversion_uses_benchmark_numerology() -> None:
    convert = runpy.run_path(str(_BENCHMARKS / "_placement_projection.py"))["_slots_for_duration"]
    assert convert(0.05, 30) == 100
    assert convert(1.0, 30) == 2000
    assert convert(1.0, 15) == 1000
    assert convert(600.0, 30) == 1_200_000


def _capacity_samples() -> list[dict[str, Any]]:
    common = {
        "cells": 21,
        "ues_per_cell": 50,
        "bandwidth_mhz": 100,
        "frequency_granularity": "subcarrier",
        "num_slots": 10,
        "fft": 4096,
        "bs_ports": 64,
        "ue_ports": 4,
        "dtype": "float32",
        "host_ram_gib": 503,
        "gpu_vram_gib": 95.6,
        "status": "ok",
        "scheduler_workers": 21,
    }
    return [
        {
            **common,
            "channel_backend": "native",
            "device": "cpu",
            "individual_slots_seconds": [2, 4, 6, 8, 10, 12, 14, 16, 18, 200],
            "gen_drop_seconds": 10,
            "run_seconds": 320,
            "peak_rss_mib": 2048,
            "peak_gpu_mib": 0,
            "torch_threads": 8,
            "observed_chunk_sizes": [210, 350],
        },
        {
            **common,
            "channel_backend": "gpu3gpp",
            "device": "cuda",
            "individual_slots_seconds": [1, 2, 3, 4, 5, 6, 7, 8, 9, 100],
            "gen_drop_seconds": 20,
            "run_seconds": 160,
            "peak_rss_mib": 1024,
            "peak_gpu_mib": 32768,
            "torch_threads": 1,
            "chunk_cap_ues": 50,
        },
    ]


def test_capacity_table_uses_measured_medians_and_complete_run_totals() -> None:
    render = runpy.run_path(str(_BENCHMARKS / "_placement_projection.py"))["_capacity_sections"]
    rows = [line.strip() for line in render(_capacity_samples())]
    assert "| PyTorch UMa / CPU | 11.000 s | 330.000 s | 2.00 GiB | — |" in rows
    assert "| GPU3GPP / GPU | 5.500 s | 180.000 s | 1.00 GiB | 32.00 GiB |" in rows


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("cells", 3),
        ("num_slots", 2),
        ("status", "error"),
        ("host_ram_gib", 128),
        ("gpu_vram_gib", 24),
        ("bs_ports", 32),
        ("ue_ports", 2),
        ("dtype", "float64"),
    ],
)
@pytest.mark.parametrize("sample_index", [0, 1])
def test_capacity_table_rejects_incomplete_or_substituted_scenarios(
    field: str, value: int | str, sample_index: int
) -> None:
    render = runpy.run_path(str(_BENCHMARKS / "_placement_projection.py"))["_capacity_sections"]
    samples = _capacity_samples()
    samples[sample_index][field] = value
    with pytest.raises(ValueError, match="21 cells.*50 UEs.*100 MHz.*10"):
        render(samples)


@pytest.mark.parametrize(("cpu_slots", "gpu_slots"), [(10, 10), (5, 10)])
def test_projection_labels_match_each_arms_measured_slot_count(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cpu_slots: int, gpu_slots: int
) -> None:
    """Use each arm's measured slot count in projection prose and plot titles.

    Args:
        monkeypatch: Fixture for changing the directory and capturing plot titles.
        tmp_path: Temporary output directory for generated figures.
        cpu_slots: Number of measured active slots in the CPU arm.
        gpu_slots: Number of measured active slots in the GPU arm.
    """
    monkeypatch.chdir(tmp_path)
    (tmp_path / "docs/img").mkdir(parents=True)
    titles: list[str] = []
    original_suptitle = Figure.suptitle

    def capture_title(figure: Figure, title: str, **kwargs: Any) -> Any:
        titles.append(title)
        return original_suptitle(figure, title, **kwargs)

    monkeypatch.setattr(Figure, "suptitle", capture_title)
    render = runpy.run_path(str(_BENCHMARKS / "_placement_projection.py"))["_run_length_sections"]
    common = {"gen_drop_seconds": 2.0, "run_seconds": 8.0, "slots_seconds": 5.0}
    content = "\n".join(
        render(
            {
                ("large", "native-cpu"): {**common, "num_slots": cpu_slots},
                ("large", "native-cuda"): {**common, "num_slots": gpu_slots},
            },
            30,
        )
    )
    for count in {cpu_slots, gpu_slots}:
        assert f"T({count}) \N{MINUS SIGN} {count} × mean_slot_time" in content
    assert "five-slot" not in content
    assert titles
    if cpu_slots == gpu_slots:
        assert f"{cpu_slots}-slot" in content
        assert all(f"{cpu_slots}-slot" in title for title in titles)
    else:
        for arm, count in [("CPU", cpu_slots), ("GPU", gpu_slots)]:
            assert f"{arm}: {count}-slot" in content
            assert all(f"{arm}: {count}-slot" in title for title in titles)
