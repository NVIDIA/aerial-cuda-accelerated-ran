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
import re
import runpy
import sys
from collections.abc import Callable, Sized
from pathlib import Path
from typing import Any, cast

import pytest
from matplotlib.axes import Axes
from matplotlib.figure import Figure

_BENCHMARKS = Path(__file__).parents[1] / "benchmarks"
_CASES = {"small": (3, 512), "dense": (3, 1024), "multicell": (21, 512), "large": (21, 1024)}
_ARMS = ("native-cpu", "native-cuda", "gpu3gpp-cpu", "gpu3gpp-cuda")


def _report_samples() -> list[dict[str, Any]]:
    return [
        {
            "workload": name,
            "arm": arm,
            "repeat": repeat,
            "status": "ok",
            "gen_drop_seconds": 2.0,
            "run_seconds": 8.0,
            "setup_seconds": 2.0,
            "slots_seconds": 5.0,
            "finalization_seconds": 1.0,
            "scheduler_seconds": 1.0,
            "receive_seconds": 3.0,
            "channel_seconds": 1.0,
            "num_slots": 5,
            "torch_threads": 1,
            "scheduler_workers": cells,
            "gil_enabled": False,
            "cuda_initialized": arm != "native-cpu",
            "fft": fft,
            "peak_rss_mib": 2048.0,
            "peak_gpu_mib": 0.0 if arm == "native-cpu" else 1024.0,
            "detail": {
                "drop.geometry": 0.5,
                "drop.params": 0.25,
                "drop.channel": 1.0,
                "setup.feedback": 1.0,
                "slot.scheduler_cells": 0.5,
                "slot.assembly": 1.0,
                "slot.csi": 0.25,
                "slot.mmse": 0.25,
                "slot.phy": 0.25,
            },
        }
        for name, (cells, fft) in _CASES.items()
        for arm in _ARMS
        for repeat in range(3)
    ]


@pytest.fixture
def render_report(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Callable[..., tuple[str, Axes]]:
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(_BENCHMARKS))
    (tmp_path / "docs/performance").mkdir(parents=True)
    (tmp_path / "docs/img").mkdir()
    summary_axes = []
    savefig = Figure.savefig

    def capture_figure(figure: Figure, path: str | Path, *args: Any, **kwargs: Any) -> None:
        if Path(path).name == "cpu-gpu-summary.svg":
            summary_axes.append(figure.axes[0])
        return savefig(figure, path, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture_figure)

    def render(samples: list[dict[str, Any]], *, partial: bool = False) -> tuple[str, Axes]:
        source = tmp_path / "placement.json"
        source.write_text(
            json.dumps(
                {
                    "samples": samples,
                    "environment": {
                        "commit": "12345678",
                        "python": "3.14.7",
                        "torch": "2.13.0",
                        "cuda": "13.2",
                        "gpu": "Test GPU",
                        "lscpu": (
                            "Socket(s): 2\nCore(s) per socket: 24\n"
                            "Model name: Test CPU\nThread(s) per core: 1\n"
                        ),
                        "gpu_preflight": (
                            "name, driver_version, memory.total [MiB], memory.used [MiB], utilization.gpu [%]\n"
                            "Test GPU, 610.43, 98304 MiB, 3 MiB, 0 %\n"
                        ),
                        "measured_utc": "2026-10-27T12:00:00Z",
                    },
                }
            )
        )
        argv = ["render_placement_report.py", "--input", str(source)]
        if partial:
            argv.append("--partial")
        monkeypatch.setattr(sys, "argv", argv)
        script = runpy.run_path(str(_BENCHMARKS / "render_placement_report.py"))
        script["_main"]()
        return (tmp_path / "docs/performance/cpu-gpu.md").read_text(), summary_axes[-1]

    return render


@pytest.mark.parametrize(("cpu", "cuda"), [(1000.0, 0.1), (0.25, 0.25)])
def test_summary_keeps_native_measurements_inside_log_axis(
    render_report: Callable[..., tuple[str, Axes]], cpu: float, cuda: float
) -> None:
    samples = _report_samples()
    for sample in samples:
        if sample["arm"].startswith("native-"):
            scale = (cpu if sample["arm"] == "native-cpu" else cuda) / 10.0
            for key in sample:
                if key.endswith("_seconds"):
                    sample[key] *= scale
            sample["detail"] = {key: value * scale for key, value in sample["detail"].items()}
    _, axis = render_report(samples)
    lower, upper = axis.get_xlim()
    assert axis.get_xscale() == "log"
    assert 0 < lower < min(cpu, cuda)
    assert upper > max(cpu, cuda)
    assert sum(len(cast(Sized, collection.get_offsets())) for collection in axis.collections) == 8


@pytest.mark.parametrize(
    "completed",
    [("small",), ("dense", "large"), ("small", "dense", "multicell", "large")],
)
def test_partial_report_describes_only_completed_workloads(
    render_report: Callable[..., tuple[str, Axes]],
    completed: tuple[str, ...],
) -> None:
    samples = [sample for sample in _report_samples() if sample["workload"] in completed]
    incomplete = [name for name in _CASES if name not in completed]
    if incomplete:
        samples.append(next(s for s in _report_samples() if s["workload"] == incomplete[0]))
    content, _ = render_report(samples, partial=True)
    introduction = re.search(r"\*\*(\d+) completed workloads? .* = (\d+) runs\.\*\*", content)
    assert introduction is not None
    assert tuple(map(int, introduction.groups())) == (len(completed), 12 * len(completed))
    if incomplete:
        notice = content.split("## Configurations compared")[0]
        assert f"{12 * len(completed)} successful fresh-process runs" in notice
        remaining = re.search(r"Incomplete workloads: ([^.]+)\.", notice)
        assert remaining is not None
        assert set(remaining[1].split(", ")) == {name.title() for name in incomplete}
    else:
        assert "Benchmark in progress" not in content


def test_partial_report_with_no_completed_workload_exits_before_writing(
    render_report: Callable[..., tuple[str, Axes]], tmp_path: Path
) -> None:
    with pytest.raises(SystemExit, match="No workload"):
        render_report(_report_samples()[:2], partial=True)
    assert not (tmp_path / "docs/performance/cpu-gpu.md").exists()
    assert not list((tmp_path / "docs/img").glob("*.svg"))
