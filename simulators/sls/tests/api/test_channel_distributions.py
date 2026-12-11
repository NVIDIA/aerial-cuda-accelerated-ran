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

from collections.abc import Iterator

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest
import torch

from aerial_sls import Channel, RuntimeContext, Scene, Simulation
from aerial_sls.api._errors import SimError

_METHODS = [
    ("plot_snr_cdf", "snr", "cdf"),
    ("plot_sinr_cdf", "sinr", "cdf"),
    ("plot_snr_hist", "snr", "hist"),
    ("plot_sinr_hist", "sinr", "hist"),
]


@pytest.fixture(autouse=True)
def close_figures() -> Iterator[None]:
    yield
    plt.close("all")


def _simulation(ues_per_cell: int = 1) -> Simulation:
    simulation = Simulation(
        scene=Scene(num_tiers=0, num_ues_cell=ues_per_cell, bs_ant=(1, 2), bs_subarray=(1, 1)),
        channel=Channel(backend="native"),
        runtime=RuntimeContext(device="cpu"),
    )
    simulation.gen_drop(seed=0)
    assert simulation.drop is not None
    simulation.drop.H = []
    simulation._channel_model = None
    simulation._placement_scene = None
    return simulation


@pytest.mark.parametrize("method,metric,kind", _METHODS)
def test_selected_metric_has_one_plot_with_exact_sample_values(
    method: str, metric: str, kind: str
) -> None:
    simulation = _simulation()
    assert simulation.drop is not None
    simulation.drop.geometry_snr = torch.tensor([6.0, -3.0, -3.0], requires_grad=True)
    simulation.drop.geometry_sinr = torch.tensor([5.0, -5.0, 0.0])
    original = simulation.drop.geometry_snr.detach().clone()
    options = {"bins": [-10, 0, 10]} if kind == "hist" else {}

    axis = getattr(simulation, method)(label="Native UMa", **options)

    assert axis.figure.axes == [axis]
    assert axis.get_xlabel() == f"Geometry {metric.upper()} [dB]"
    assert axis.get_legend_handles_labels()[1] == ["Native UMa (n=3)"]
    if kind == "cdf":
        xs, ys = (
            ([-3, -3, 6], [0, 2 / 3, 1])
            if metric == "snr"
            else ([-5, -5, 0, 5], [0, 1 / 3, 2 / 3, 1])
        )
        assert axis.lines[0].get_xdata() == pytest.approx(xs)
        assert axis.lines[0].get_ydata() == pytest.approx(ys)
        assert axis.lines[0].get_drawstyle() == "steps-post"
        assert axis.get_ylim()[0] == 0 and axis.get_ylim()[1] >= 1
    else:
        assert [bar.get_height() for bar in axis.patches] == ([2, 1] if metric == "snr" else [1, 2])
        assert [bar.get_x() for bar in axis.patches] == [-10, 0]
        assert [bar.get_width() for bar in axis.patches] == [10, 10]
        assert axis.get_ylabel() == "UE count"
    assert torch.equal(simulation.drop.geometry_snr.detach(), original)
    assert simulation.drop.geometry_snr.requires_grad
    axis.figure.canvas.draw()


@pytest.mark.parametrize("kind", ["cdf", "hist"])
def test_identical_snr_and_sinr_samples_render_identically(kind: str) -> None:
    simulation = _simulation()
    assert simulation.drop is not None
    simulation.drop.geometry_snr = torch.tensor([-5.0, 0.0, 5.0])
    simulation.drop.geometry_sinr = simulation.drop.geometry_snr.clone()
    snr = getattr(simulation, f"plot_snr_{kind}")()
    sinr = getattr(simulation, f"plot_sinr_{kind}")()
    assert snr.get_xlim() == sinr.get_xlim()
    assert snr.get_ylim() == sinr.get_ylim()
    assert snr.get_ylabel() == sinr.get_ylabel()
    if kind == "cdf":
        for left, right in zip(snr.lines[0].get_data(), sinr.lines[0].get_data(), strict=True):
            assert left == pytest.approx(right)
        assert snr.lines[0].get_color() == sinr.lines[0].get_color()
    else:
        assert len(snr.patches) == len(sinr.patches) == 20
        for left, right in zip(snr.patches, sinr.patches, strict=True):
            assert left.get_bbox().bounds == right.get_bbox().bounds
            assert left.get_facecolor() == right.get_facecolor()


@pytest.mark.parametrize("method,metric,kind", _METHODS)
def test_only_the_requested_metric_is_required(method: str, metric: str, kind: str) -> None:
    simulation = _simulation()
    setattr(simulation.drop, "geometry_sinr" if metric == "snr" else "geometry_snr", None)
    axis = getattr(simulation, method)()
    assert len(axis.lines if kind == "cdf" else axis.patches) > 0


@pytest.mark.parametrize("method,metric,kind", _METHODS)
def test_overlays_keep_the_supplied_axis_and_each_sample_count(
    method: str, metric: str, kind: str
) -> None:
    first, second = _simulation(), _simulation(ues_per_cell=2)
    figure, axis = plt.subplots()
    assert getattr(first, method)(ax=axis, label="First") is axis
    assert getattr(second, method)(ax=axis, label="Second") is axis
    assert axis.get_legend_handles_labels()[1] == ["First (n=3)", "Second (n=6)"]
    assert figure.axes == [axis]


@pytest.mark.parametrize("method,metric,kind", _METHODS)
def test_requires_a_drop_without_generating_one(method: str, metric: str, kind: str) -> None:
    simulation = Simulation(runtime=RuntimeContext(device="cpu"))
    with pytest.raises(SimError, match="gen_drop"):
        getattr(simulation, method)()
    assert simulation.drop is None


@pytest.mark.parametrize("method,metric,kind", _METHODS)
@pytest.mark.parametrize(
    "values",
    [
        torch.tensor([]),
        torch.ones(1, 3),
        torch.tensor([1.0, float("nan"), 3.0]),
        torch.tensor([1.0, float("inf"), 3.0]),
        torch.tensor([1.0, -float("inf"), 3.0]),
        torch.ones(3, dtype=torch.complex64),
        torch.ones(3, dtype=torch.bool),
        None,
    ],
)
def test_invalid_samples_do_not_create_or_modify_a_plot(
    method: str, metric: str, kind: str, values: torch.Tensor | None
) -> None:
    simulation = _simulation()
    setattr(simulation.drop, f"geometry_{metric}", values)
    before = plt.get_fignums()
    with pytest.raises(ValueError, match=f"geometry_{metric}"):
        getattr(simulation, method)()
    assert plt.get_fignums() == before
    _, axis = plt.subplots()
    with pytest.raises(ValueError, match=f"geometry_{metric}"):
        getattr(simulation, method)(ax=axis)
    assert not axis.lines and not axis.patches


@pytest.mark.parametrize("method,metric,kind", _METHODS)
@pytest.mark.parametrize("axis", [[], (None,), object()])
def test_rejects_invalid_axes(method: str, metric: str, kind: str, axis: object) -> None:
    simulation = _simulation()
    before = plt.get_fignums()
    with pytest.raises(TypeError, match="Axes|ax"):
        getattr(simulation, method)(ax=axis)
    assert plt.get_fignums() == before


@pytest.mark.parametrize("method", ["plot_snr_hist", "plot_sinr_hist"])
def test_histogram_automatic_and_invalid_bins(method: str) -> None:
    simulation = _simulation()
    axis = getattr(simulation, method)(bins="auto")
    assert sum(bar.get_height() for bar in axis.patches) == 3
    with pytest.raises(ValueError, match="bins"):
        getattr(simulation, method)(bins=0)


@pytest.mark.parametrize("method,metric,kind", _METHODS)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_gpu_samples_are_detached_without_modifying_them(
    method: str, metric: str, kind: str
) -> None:
    simulation = _simulation()
    values = torch.tensor([1.0, 2.0, 3.0], device="cuda", requires_grad=True)
    setattr(simulation.drop, f"geometry_{metric}", values)
    options = {"bins": [0, 2, 4]} if kind == "hist" else {}
    axis = getattr(simulation, method)(**options)
    if kind == "cdf":
        assert axis.lines[0].get_xdata().tolist() == [1, 1, 2, 3]
    else:
        assert [bar.get_height() for bar in axis.patches] == [1, 2]
    assert values.device.type == "cuda" and values.requires_grad
    assert values.tolist() == [1, 2, 3]
