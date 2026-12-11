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

from typing import cast

import matplotlib
import numpy as np
import pytest
import torch

from aerial_sls import RuntimeContext
from aerial_sls.api._errors import SimError
from aerial_sls.api.scene import Scene

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # select the backend before importing pyplot
from matplotlib.patches import Wedge
from matplotlib.quiver import Quiver


def test_bs_positions_shape_tier1() -> None:
    s = Scene(num_tiers=1)
    pos = s.bs_positions
    assert pos.shape == (7, 3)
    assert not pos.is_complex()


def test_bs_positions_z_positive() -> None:
    assert (Scene(num_tiers=1).bs_positions[:, 2] > 0).all()


def test_ues_none_before_drop() -> None:
    assert Scene().ues is None


def test_drop_ues_reproducible() -> None:
    s1, s2 = Scene(num_tiers=1, num_ues_cell=5), Scene(num_tiers=1, num_ues_cell=5)
    s1.drop_ues(seed=42)
    s2.drop_ues(seed=42)
    assert s1.ues is not None
    assert s2.ues is not None
    assert torch.allclose(s1.ues.ue_position, s2.ues.ue_position)


def test_drop_ues_different_seeds_differ() -> None:
    s1, s2 = Scene(num_tiers=1, num_ues_cell=5), Scene(num_tiers=1, num_ues_cell=5)
    s1.drop_ues(seed=0)
    s2.drop_ues(seed=1)
    assert s1.ues is not None
    assert s2.ues is not None
    assert not torch.allclose(s1.ues.ue_position, s2.ues.ue_position)


def test_plot_layout_returns_ax() -> None:
    fig, ax = plt.subplots()
    assert Scene(num_tiers=1).plot_layout(ax=ax) is ax
    plt.close(fig)


def test_plot_ues_requires_drop() -> None:
    with pytest.raises(SimError):
        Scene(num_tiers=1).plot_ues()


def test_plot_ues_returns_ax() -> None:
    s = Scene(num_tiers=1, num_ues_cell=5)
    s.drop_ues(seed=0)
    fig, ax = plt.subplots()
    assert s.plot_ues(ax=ax) is ax
    plt.close(fig)


def test_plot_ues_arrows_follow_global_serving_link_azimuth() -> None:
    scene = Scene(num_tiers=0, num_ues_cell=2, wrap_around=False)
    scene.drop_ues(seed=0)
    fig, ax = plt.subplots()

    assert scene.plot_ues(orientations=True, ax=ax) is ax

    quivers = [collection for collection in ax.collections if isinstance(collection, Quiver)]
    assert len(quivers) == scene.num_cells
    for cell, quiver in enumerate(quivers):
        assert scene.ues is not None
        positions = scene.ues.ue_position[:, cell]
        directions = positions / positions.abs()
        assert torch.allclose(torch.from_numpy(quiver.U), directions.real, atol=1e-6)
        assert torch.allclose(torch.from_numpy(quiver.V), directions.imag, atol=1e-6)
    plt.close(fig)


def test_plot_ues_legend_uses_sector_major_cell_order() -> None:
    scene = Scene(num_tiers=1, num_ues_cell=1)
    scene.drop_ues(seed=0)
    fig, ax = plt.subplots()

    scene.plot_ues(legend=True, ax=ax)

    legend = ax.get_legend()
    assert legend is not None
    labels = [text.get_text() for text in legend.get_texts()]
    assert labels[:8] == [
        "Site 0 · Sec 0",
        "Site 1 · Sec 0",
        "Site 2 · Sec 0",
        "Site 3 · Sec 0",
        "Site 4 · Sec 0",
        "Site 5 · Sec 0",
        "Site 6 · Sec 0",
        "Site 0 · Sec 1",
    ]
    plt.close(fig)


def test_layout_and_ue_plots_use_the_same_color_for_each_cell() -> None:
    scene = Scene(num_tiers=1, num_ues_cell=1)
    scene.drop_ues(seed=0)
    layout_figure, layout_ax = plt.subplots()
    ue_figure, ue_ax = plt.subplots()

    scene.plot_layout(ax=layout_ax)
    scene.plot_ues(ax=ue_ax)

    wedges = [patch for patch in layout_ax.patches if isinstance(patch, Wedge)]
    for site in range(scene.num_sites):
        for sector in range(3):
            wedge = wedges[site * 3 + sector]
            cell = sector * scene.num_sites + site
            assert torch.allclose(
                torch.tensor(wedge.get_facecolor()[:3], dtype=torch.float64),
                torch.tensor(
                    np.asarray(ue_ax.collections[cell].get_facecolor())[0, :3], dtype=torch.float64
                ),
            )
    plt.close(layout_figure)
    plt.close(ue_figure)


# --------------------------------------------------------------------------- #
# bs_subarray — the TXRU grid follows the knob, not a table keyed on bs_ant
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("bs_ant", "bs_subarray", "num_tx"),
    [
        ((12, 8), (3, 1), 64),  # default
        ((12, 8), (1, 1), 192),  # no virtualisation
        ((12, 8), (3, 2), 32),  # both axes
        ((12, 8), (12, 8), 2),  # one sub-array spanning the panel
        ((6, 4), (2, 1), 24),  # bs_ant rows the old _VIRT_LENGTH table rejected
    ],
)
def test_num_tx_follows_bs_subarray(
    bs_ant: tuple[int, int], bs_subarray: tuple[int, int], num_tx: int
) -> None:
    p = Scene(bs_ant=bs_ant, bs_subarray=bs_subarray)._build_params(
        runtime=RuntimeContext(device="cpu")
    )
    assert (p.subarray_v, p.subarray_h) == bs_subarray
    assert p.num_tx == num_tx
    assert p.num_tx == (bs_ant[0] // bs_subarray[0]) * (bs_ant[1] // bs_subarray[1]) * 2
    # the CSI-RS codebook is sized from the same TXRU grid, not a fixed 8x4.
    if p.codebooks is not None:
        assert p.codebooks.rank1.shape[0] == num_tx


def test_bs_subarray_accepts_a_toml_list() -> None:
    assert Scene(bs_subarray=cast(tuple[int, int], [3, 1])).bs_subarray == (3, 1)


@pytest.mark.parametrize(
    ("bs_subarray", "axis"),
    [((5, 1), "rows"), ((3, 3), "cols")],
)
def test_bs_subarray_must_divide_the_panel(bs_subarray: tuple[int, int], axis: str) -> None:
    with pytest.raises(ValueError, match=f"bs_subarray {axis}="):
        Scene(bs_ant=(12, 8), bs_subarray=bs_subarray)._build_params(
            runtime=RuntimeContext(device="cpu")
        )


@pytest.mark.parametrize(
    ("bs_subarray", "d11", "d12"),
    [((3, 1), 32, 16), ((12, 1), 32, 1), ((1, 8), 1, 48), ((12, 8), 1, 1)],
)
def test_singleton_txru_axes_are_not_oversampled(
    bs_subarray: tuple[int, int], d11: int, d12: int
) -> None:
    """TS 38.214 Table 5.2.2.2.1-2: O=1 on a TXRU dimension of 1.

    At O=4 the four oversampled "beams" of a length-1 DFT are the same vector,
    so the CSI search would be 4x redundant along that axis.
    """

    p = Scene(bs_ant=(12, 8), bs_subarray=bs_subarray)._build_params(
        runtime=RuntimeContext(device="cpu")
    )
    assert p.codebooks is not None
    assert p.codebooks.rank1.shape[1:3] == (d11, d12)
