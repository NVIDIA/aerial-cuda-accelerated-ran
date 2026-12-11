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

"""Offline structural tests for large-scale channel parameters.

The Cholesky cross-correlation roots, the constant ``sigma_tot`` table, the
scenario-dispatch scope guard, structural invariants of ``calculate_lsps_uma``
(RiceanK -Inf mask + 3GPP angle caps), and the statistics of its draw: the
Table 7.5-6 spatial autocorrelation, cross-correlations and marginals.
"""

from __future__ import annotations

import math
from typing import cast

import pytest
import torch

from aerial_sls import Channel, RuntimeContext
from aerial_sls.channel.native.lsp import (
    _CXX0_BY_CATEGORY,
    _CXX0_LOS,
    _CXX0_NLOS,
    _CXX0_O2I,
    ChannelParamsUMa,
    LspParams,
    _cxx0_roots,
    calculate_lsps_uma,
    calculate_lsps_uma_alternate,
    draw_lsp_normals,
    load_channel_params_uma,
    lsp_3gpp_table756,
    lsp_3gpp_table756_uma,
)
from aerial_sls.channel.native.pathloss import PropCondition
from aerial_sls.channel.native.ssp import _select_common

REAL = torch.float32


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64, torch.float32, torch.float64])
def test_channel_params_promote_integer_distances_without_truncating_height(
    dtype: torch.dtype,
) -> None:
    distances = torch.full((1, 4), 100, dtype=dtype)
    heights = torch.tensor([[1.5, 26.5, 1.5, 26.5]])
    parameters = load_channel_params_uma(
        torch.tensor([[True, False, True, False]]),
        torch.tensor([[False, False, True, True]]),
        distances,
        heights,
        25.0,
        3.5,
    )

    expected_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    for name, expected in (
        ("zsd_mean", [[0.775, 0.705, 0.775, 0.705]]),
        ("zsd_std", [[0.4, 0.6, 0.4, 0.6]]),
        ("zod_offset", [[0.0, -math.sqrt(10), 0.0, -math.sqrt(10)]]),
    ):
        actual = getattr(parameters, name)
        assert actual.dtype == expected_dtype
        assert actual.device == distances.device
        torch.testing.assert_close(actual, torch.tensor(expected, dtype=expected_dtype))


def test_cxx0_roots_are_the_lower_cholesky_factors_gpu3gpp_uses() -> None:
    """Lower-triangular in [SF, K, DS, ASD, ASA, ZSD, ZSA] and reproducing Cxx0, like gpu3gppchan."""
    roots = _cxx0_roots(runtime=RuntimeContext(device="cpu", dtype=torch.float64))
    for root, mat in zip(roots, (_CXX0_LOS, _CXX0_NLOS, _CXX0_O2I), strict=True):
        cxx0 = torch.tensor(mat, dtype=torch.float64)
        assert torch.equal(root, root.tril())
        torch.testing.assert_close(root @ root.T, cxx0, atol=1e-12, rtol=0)
    # gpu3gppchan sls_table.h SQRT_CORR_MAT_UMA_LOS, rows DS, ASA and ZSA.
    los = roots[0]
    torch.testing.assert_close(
        los[2, :3], torch.tensor([-0.4, -0.4, 0.8246], dtype=torch.float64), atol=1e-4, rtol=0
    )
    torch.testing.assert_close(
        los[4, :5],
        torch.tensor([-0.5, -0.2, 0.6306, -0.4847, 0.2783], dtype=torch.float64),
        atol=1e-4,
        rtol=0,
    )
    torch.testing.assert_close(
        los[6],
        torch.tensor([-0.8, 0.0, -0.3881, -0.3679, 0.2385, 0.0, 0.1309], dtype=torch.float64),
        atol=1e-4,
        rtol=0,
    )


def test_table756_constant_sigmas() -> None:
    t = lsp_3gpp_table756_uma(3.5, 150.0, 25.0, 1.5, release=18)
    # sigma_tot is fc-independent (rows SF,K,DS,ASD,ASA,ZSD(0),ZSA; cols LOS,NLOS,O2I)
    expected = torch.tensor(
        [
            [4.0, 6.0, 7.0],
            [3.5, 0.0, 0.0],
            [0.66, 0.39, 0.32],
            [0.28, 0.28, 0.42],
            [0.20, 0.11, 0.16],
            [0.0, 0.0, 0.0],
            [0.16, 0.16, 0.43],
        ],
        dtype=REAL,
    )
    assert torch.allclose(t.sigma_tot, expected, atol=1e-12, rtol=0)
    assert (t.ncl_los, t.ncl_nlos, t.ncl_o2i) == (12, 20, 12)
    assert t.c_ds_o2i == 11.0


def test_table756_uses_corrected_uma_formulas() -> None:
    fc, d2d, h_ue = 7.0, 150.0, 10.0
    lf = math.log10(fc)
    t = lsp_3gpp_table756_uma(fc, d2d, 25.0, h_ue, release=18)

    # TR 38.901 Rel-18 uses +0.1114 for LOS and -0.1144 for NLOS ASD.
    assert float(t.mu_tot[3, 0]) == pytest.approx(0.1114 * lf + 1.06)
    assert float(t.mu_tot[3, 1]) == pytest.approx(-0.1144 * lf + 1.5)
    assert float(t.mu_zsd_tot[1]) == pytest.approx(
        max(-0.5, -2.1 * (d2d / 1000.0) - 0.01 * (h_ue - 1.5) + 0.9)
    )

    afc = 0.208 * lf - 0.782
    cfc = -0.13 * lf + 2.03
    efc = 7.66 * lf - 5.96
    expected_offset = efc - 10.0 ** (afc * math.log10(max(25.0, d2d)) + cfc - 0.07 * (h_ue - 1.5))
    assert t.mu_offset_nlos == pytest.approx(expected_offset)


@pytest.mark.parametrize("release", [18, 19])
@pytest.mark.parametrize("fc", [0.7, 3.5, 5.99])
def test_table756_evaluates_uma_below_6_ghz_at_6_ghz(fc: float, release: int) -> None:
    """Table 7.5-6 NOTE 6 and Table 7.5-7 NOTE 4: below 6 GHz, use fc = 6."""
    low = lsp_3gpp_table756_uma(fc, 150.0, 25.0, 10.0, release=release)
    six = lsp_3gpp_table756_uma(6.0, 150.0, 25.0, 10.0, release=release)
    assert torch.equal(low.mu_tot, six.mu_tot)
    assert torch.equal(low.sigma_tot, six.sigma_tot)
    assert (low.c_ds_los, low.c_ds_nlos) == (six.c_ds_los, six.c_ds_nlos)
    assert low.c_ds_los == pytest.approx(6.5622 - 3.4084 * math.log10(6.0))
    assert low.mu_offset_nlos == six.mu_offset_nlos


def test_table756_scenario_guard() -> None:
    with pytest.raises(NotImplementedError):
        lsp_3gpp_table756(3.5, 150.0, 25.0, 1.5, scenario="UMi")
    # the UMa dispatch matches the dedicated UMa builder.
    a = lsp_3gpp_table756(3.5, 150.0, 25.0, 1.5, scenario="UMa")
    b = lsp_3gpp_table756_uma(3.5, 150.0, 25.0, 1.5)
    assert torch.allclose(a.mu_tot, b.mu_tot, atol=0, rtol=0)
    assert math.isclose(a.mu_offset_nlos, b.mu_offset_nlos, abs_tol=1e-12)


def _make_prop(
    is_los: torch.Tensor,
    is_o2i: torch.Tensor,
    dist2d: torch.Tensor,
    ue_h: torch.Tensor,
    site_height: float = 25.0,
    fc: float = 3.5,
) -> PropCondition:
    z = torch.zeros_like(dist2d)
    return PropCondition(
        is_los=is_los,
        is_o2i=is_o2i,
        dist2d=dist2d,
        site_height=site_height,
        ue_height=ue_h,
        fc_ghz=fc,
        azim=z,
        elev=z,
        seeds=torch.zeros_like(dist2d, dtype=torch.long),
        ssp_seeds=torch.full_like(dist2d, 2, dtype=torch.long),
        az_dot=z,
    )


def test_correlated_lsp_structure_and_caps() -> None:
    g = torch.Generator().manual_seed(7)
    n_sites, n_ue = 4, 25
    dist2d = 40.0 + 500.0 * torch.rand(n_sites, n_ue, generator=g, dtype=REAL)
    ue_h = 1.5 + 20.0 * torch.rand(n_sites, n_ue, generator=g, dtype=REAL)
    is_los = torch.rand(n_sites, n_ue, generator=g, dtype=REAL) < 0.5
    o2i_ue = torch.rand(n_ue, generator=g, dtype=REAL) < 0.3  # indoor flag is per-UE
    is_o2i = o2i_ue.unsqueeze(0).expand(n_sites, n_ue).clone()
    prop = _make_prop(is_los, is_o2i, dist2d, ue_h)

    calculate_lsps_uma(prop, generator=g)
    lsp = prop.lsp_params
    assert isinstance(lsp, LspParams)

    for field in ("ds", "asd", "asa", "zsd", "zsa", "sf", "ricean_k_db"):
        assert getattr(lsp, field).shape == (n_sites, n_ue)

    # RiceanK_dB is -Inf everywhere except LOS outdoor links (only place it is set).
    k_set = is_los & ~is_o2i
    assert bool(torch.isinf(lsp.ricean_k_db[~k_set]).all())
    assert bool((lsp.ricean_k_db[~k_set] < 0).all())
    assert bool(torch.isfinite(lsp.ricean_k_db[k_set]).all())

    # spreads positive & finite; 3GPP angular caps applied.
    for field in ("ds", "asd", "asa", "zsd", "zsa"):
        v = getattr(lsp, field)
        assert bool(torch.isfinite(v).all())
        assert float(v.min()) > 0
    assert float(lsp.asd.max()) <= 104.0 + 1e-9
    assert float(lsp.asa.max()) <= 104.0 + 1e-9
    assert float(lsp.zsd.max()) <= 52.0 + 1e-9
    assert float(lsp.zsa.max()) <= 52.0 + 1e-9
    assert bool(torch.isfinite(lsp.sf).all())
    # channelParams attached too.
    assert prop.channel_params is not None


@pytest.mark.parametrize("release", [None, 18, 19])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_indoor_drop_asd_matches_cir_with_the_same_normals(
    release: int | None, dtype: torch.dtype
) -> None:
    """Reuse drop normals in CIR LSPs to check each release's indoor ASD moments.

    Args:
        release: TR 38.901 revision selected for both paths, or the default.
        dtype: Real precision used by the drop and CIR calculation.
    """
    prop = _make_prop(
        torch.tensor([[True, False]]),
        torch.ones((1, 2), dtype=torch.bool),
        torch.tensor([[100.0, 150.0]], dtype=dtype),
        torch.full((1, 2), 1.5, dtype=dtype),
    )
    generator = torch.Generator().manual_seed(23)
    if release is None:
        calculate_lsps_uma(prop, generator=generator)
    else:
        calculate_lsps_uma(prop, release=release, generator=generator)
    lsp = cast(LspParams, prop.lsp_params)
    for ue in range(2):
        _, _, cir = calculate_lsps_uma_alternate(
            3.5e9,
            float(prop.dist2d[0, ue]),
            25.0,
            1.5,
            1,
            int(prop.is_los[0, ue]),
            torch.zeros(4, dtype=dtype),
            release=release or 19,
            xi=lsp.normals[0, ue],
            ue_orient=torch.zeros(3, dtype=dtype),
            runtime=RuntimeContext(device="cpu", dtype=dtype),
        )
        assert float(lsp.asd[0, ue]) == pytest.approx(cir.asd, rel=2e-6)
    assert lsp.asd.dtype == dtype
    assert lsp.asd.shape == (1, 2)


def test_table756_release_19_matches_tr38901_v1920() -> None:
    """Rel-19 UMa Table 7.5-6 values (TR 38.901 V19.2.0), fc = 6 GHz."""
    lf = math.log10(6.0)
    t = lsp_3gpp_table756_uma(6.0, 150.0, 25.0, 1.5, release=19)
    mu, sg = t.mu_tot, t.sigma_tot
    # rows SF,K,DS,ASD,ASA,ZSD,ZSA ; cols LOS,NLOS,O2I
    expected_mu = {
        (2, 0): -7.067 - 0.0794 * lf,
        (3, 0): 0.92,
        (4, 0): 1.76,
        (6, 0): 0.96,
        (2, 1): -6.47 - 0.134 * lf,
        (3, 1): 1.09,
        (4, 1): 2.04 - 0.25 * lf,
        (6, 1): 1.445 - 0.2856 * lf,
        (3, 2): 0.58,
    }
    expected_sigma = {
        (2, 0): 0.57 + 0.026 * lf,
        (3, 0): 0.31,
        (4, 0): 0.19,
        (6, 0): 0.15,
        (2, 1): 0.39,
        (3, 1): 0.44,
        (4, 1): 0.17 - 0.03 * lf,
        (6, 1): 0.17,
        (3, 2): 0.70,
    }
    for (r, c), want in expected_mu.items():
        assert float(mu[r, c]) == pytest.approx(want, abs=1e-5)
    for (r, c), want in expected_sigma.items():
        assert float(sg[r, c]) == pytest.approx(want, abs=1e-5)


def test_table756_release_invariant_values_are_shared() -> None:
    """K, SF, cluster counts, c_DS and the cross-correlations did not move in Rel-19."""
    a = lsp_3gpp_table756_uma(6.0, 150.0, 25.0, 1.5, release=18)
    b = lsp_3gpp_table756_uma(6.0, 150.0, 25.0, 1.5, release=19)
    assert (a.ncl_los, a.ncl_nlos, a.ncl_o2i) == (b.ncl_los, b.ncl_nlos, b.ncl_o2i)
    assert (a.c_ds_los, a.c_ds_nlos, a.c_ds_o2i) == (b.c_ds_los, b.c_ds_nlos, b.c_ds_o2i)
    for x, y in zip(a.cxx0, b.cxx0, strict=True):
        assert torch.equal(x, y)
    # K (row 1) and SF (row 0) are unchanged; ZSD (row 5) is not in the revised table.
    for row in (0, 1, 5):
        assert torch.allclose(a.mu_tot[row], b.mu_tot[row])
        assert torch.allclose(a.sigma_tot[row], b.sigma_tot[row])
    assert torch.allclose(a.mu_zsd_tot, b.mu_zsd_tot)
    assert torch.allclose(a.sigma_zsd_tot, b.sigma_zsd_tot)


def test_release_19_is_the_default_as_in_gpu3gpp() -> None:
    """gpu3gppchan's default build uses TR 38.901 V19.2.0, so native defaults to Rel-19."""
    assert lsp_3gpp_table756_uma(6.0, 150.0, 25.0, 1.5).mu_tot.tolist() == (
        lsp_3gpp_table756_uma(6.0, 150.0, 25.0, 1.5, release=19).mu_tot.tolist()
    )
    assert _select_common(0, 0) == _select_common(0, 0, 19)
    assert Channel().release == 19
    lf = math.log10(6.0)
    mu = lsp_3gpp_table756_uma(6.0, 150.0, 25.0, 1.5).mu_tot
    assert float(mu[2, 0]) == pytest.approx(-7.067 - 0.0794 * lf, abs=1e-5)
    assert float(mu[3, 2]) == pytest.approx(0.58, abs=1e-5)


def test_select_common_c_asd_is_the_only_release_split() -> None:
    """Rel-19 moved c_ASD only; every other Part-2 cluster constant is shared."""

    for indoor, los, r18, r19 in ((1, 0, 5.0, 1.8), (0, 1, 5.0, 3.58), (0, 0, 2.0, 1.8)):
        a = _select_common(indoor, los, 18)
        b = _select_common(indoor, los, 19)
        assert a["cASD"] == pytest.approx(r18)
        assert b["cASD"] == pytest.approx(r19)
        assert {k: v for k, v in a.items() if k != "cASD"} == {
            k: v for k, v in b.items() if k != "cASD"
        }


def test_table756_rejects_unknown_release() -> None:
    with pytest.raises(ValueError, match="release must be 18 or 19"):
        lsp_3gpp_table756_uma(6.0, 150.0, 25.0, 1.5, release=17)


# TR 38.901 Table 7.5-6 UMa correlation distances (m), order [SF, K, DS, ASD, ASA, ZSD, ZSA].
_TABLE_756_CORR_DIST = {
    0: (37.0, 12.0, 30.0, 18.0, 15.0, 15.0, 15.0),
    1: (50.0, None, 40.0, 50.0, 50.0, 50.0, 50.0),
    2: (7.0, None, 10.0, 11.0, 17.0, 25.0, 25.0),
}
# UE offsets along a line, in meters; every site sees the same layout.
_OFFSETS_M = (0.0, 4.0, 12.0, 30.0, 70.0)


def _layout_normals(category: int, num_sites: int = 4000, seed: int = 21) -> torch.Tensor:
    """Fields over ``_OFFSETS_M`` for many independent sites, all links in one category."""
    xy = torch.tensor(_OFFSETS_M, dtype=torch.float64).to(torch.complex128)
    num_ues = len(_OFFSETS_M)
    return draw_lsp_normals(
        xy.expand(num_sites, num_ues),
        torch.full((num_sites, num_ues), category, dtype=torch.long),
        torch.zeros(num_ues, dtype=torch.long),
        generator=torch.Generator().manual_seed(seed),
    )


def _corr(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.corrcoef(torch.stack([a, b]))[0, 1])


@pytest.mark.parametrize("category", [0, 1, 2], ids=["LOS", "NLOS", "O2I"])
def test_lsp_normals_follow_the_table_756_spatial_autocorrelation(category: int) -> None:
    """Each field is N(0, 1) with correlation exp(-d / d_cor) (TR 38.901 eq. 7.4-5)."""

    fields = _layout_normals(category)
    for column, d_cor in enumerate(_TABLE_756_CORR_DIST[category]):
        values = fields[..., column]
        assert float(values.mean()) == pytest.approx(0.0, abs=0.06)
        assert float(values.std()) == pytest.approx(1.0, abs=0.05)
        for ue, offset in enumerate(_OFFSETS_M[1:], start=1):
            expected = 0.0 if d_cor is None else math.exp(-offset / d_cor)
            assert _corr(values[:, 0], values[:, ue]) == pytest.approx(expected, abs=0.08)
    # Independent components: the caller alone imposes the Table 7.5-6 cross-correlations.
    at_one_ue = torch.corrcoef(fields[:, 0, :].T)
    torch.testing.assert_close(at_one_ue, torch.eye(7, dtype=at_one_ue.dtype), atol=0.08, rtol=0)


def test_lsp_normals_are_independent_across_categories_floors_and_sites() -> None:
    """TR 38.901 step 4: separate fields per category, floor and site; one UE seen twice is one UE."""

    num_sites = 4000
    # UEs 1-4 sit 1 m from UE 0; UE 4 coincides with UE 1.
    xy = torch.tensor([0, 1, 1, 1, 1], dtype=torch.complex128).expand(num_sites, 5)
    category = torch.tensor([2, 2, 2, 1, 2]).expand(num_sites, 5)
    floor = torch.tensor([0, 0, 1, 0, 0])
    fields = draw_lsp_normals(xy, category, floor, generator=torch.Generator().manual_seed(3))
    sf = fields[..., 0]
    assert _corr(sf[:, 0], sf[:, 1]) == pytest.approx(math.exp(-1.0 / 7.0), abs=0.05)
    assert _corr(sf[:, 0], sf[:, 2]) == pytest.approx(0.0, abs=0.08)  # another floor
    assert _corr(sf[:, 0], sf[:, 3]) == pytest.approx(0.0, abs=0.08)  # another category
    assert _corr(sf[0::2, 0], sf[1::2, 0]) == pytest.approx(0.0, abs=0.1)  # another site
    spatial = [0, 2, 3, 4, 5, 6]  # O2I has no K correlation distance
    torch.testing.assert_close(fields[:, 4, spatial], fields[:, 1, spatial], atol=1e-4, rtol=0)


def _single_link_prop(category: int, num_sites: int) -> PropCondition:
    """``num_sites`` independent one-UE sites whose links all fall in ``category``.

    O2I links are LOS, so their ZSD takes the LOS moments, which the cap rarely clips.
    """
    shape = (num_sites, 1)
    return _make_prop(
        torch.full(shape, category != 1),
        torch.full(shape, category == 2),
        torch.full(shape, 200.0, dtype=torch.float64),
        torch.full(shape, 1.5, dtype=torch.float64),
    )


# Columns of [SF, K, DS, ASD, ASA, ZSD, ZSA] whose 3GPP angle cap clips under 1% of draws.
_UNCAPPED = {0: [0, 1, 2, 3, 5, 6], 1: [0, 2, 6], 2: [0, 2, 5]}


@pytest.mark.parametrize("category", [0, 1, 2], ids=["LOS", "NLOS", "O2I"])
def test_drop_lsps_keep_table_756_cross_correlations_and_marginals(category: int) -> None:
    """Mixing the spatial fields still yields the Table 7.5-6 cross-correlations and moments."""

    prop = _single_link_prop(category, num_sites=6000)
    calculate_lsps_uma(prop, generator=torch.Generator().manual_seed(5))
    lsp, cp = prop.lsp_params, prop.channel_params
    assert isinstance(lsp, LspParams)
    assert isinstance(cp, ChannelParamsUMa)
    table = (cp.los, cp.nlos, cp.o2i)[category]
    columns = {
        0: lsp.sf,
        1: lsp.ricean_k_db,
        2: torch.log10(lsp.ds),
        3: torch.log10(lsp.asd),
        4: torch.log10(lsp.asa),
        5: torch.log10(lsp.zsd),
        6: torch.log10(lsp.zsa),
    }
    caps = {3: 104.0, 4: 104.0, 5: 52.0, 6: 52.0}
    keep = _UNCAPPED[category]
    for column in keep:
        if column in caps:
            capped = columns[column] >= math.log10(caps[column]) - 1e-9
            assert float(capped.double().mean()) < 0.01
    samples = torch.stack([columns[c].reshape(-1) for c in keep])
    expected = torch.tensor(_CXX0_BY_CATEGORY[category], dtype=torch.float64)[keep][:, keep]
    torch.testing.assert_close(torch.corrcoef(samples), expected, atol=0.06, rtol=0)

    moments = [(0, 0.0, table["SF_Std_dB"]), (2, table["DS_Mean"], table["DS_Std"])]
    if category == 0:
        moments.append((1, table["K_Mean_dB"], table["K_Std_dB"]))
    for column, mean, std in moments:
        assert float(columns[column].mean()) == pytest.approx(mean, abs=0.05 * std)
        assert float(columns[column].std()) == pytest.approx(std, rel=0.05)


def test_nlos_excess_delay_follows_gpu3gpps_uma_distribution() -> None:
    """Clause 7.6.9 as gpu3gpp draws it for UMa: lg(delta_tau) ~ N(-7.4, 0.2^2); 0 for LOS."""
    num_sites, num_ues = 4000, 2
    shape = (num_sites, num_ues)
    is_los = torch.zeros(shape, dtype=torch.bool)
    is_los[:, 1] = True
    prop = _make_prop(
        is_los,
        torch.zeros(shape, dtype=torch.bool),
        torch.full(shape, 200.0, dtype=torch.float64),
        torch.full(shape, 1.5, dtype=torch.float64),
    )
    calculate_lsps_uma(prop, generator=torch.Generator().manual_seed(3))
    assert isinstance(prop.lsp_params, LspParams)
    delta_tau = prop.lsp_params.delta_tau
    assert bool((delta_tau[:, 1] == 0).all())
    lg = torch.log10(delta_tau[:, 0])
    assert float(lg.mean()) == pytest.approx(-7.4, abs=0.01)
    assert float(lg.std()) == pytest.approx(0.2, rel=0.05)


def test_drop_shadow_fading_is_spatially_correlated_through_the_mixed_fields() -> None:
    """The path-loss SF of nearby UEs is correlated through the mixed fields.

    With ``z = L @ xi`` and independent fields ``xi_k``, the SF autocorrelation
    is ``sum_k L[SF, k]^2 * exp(-d / d_cor_k)``. The Cholesky factor ``L`` leaves
    SF on its own field, so that is exactly ``exp(-d / 37 m)`` for LOS.
    """

    num_sites, num_ues = 4000, len(_OFFSETS_M)
    shape = (num_sites, num_ues)
    prop = _make_prop(
        torch.ones(shape, dtype=torch.bool),
        torch.zeros(shape, dtype=torch.bool),
        torch.tensor(_OFFSETS_M, dtype=torch.float64).expand(shape).clone() + 100.0,
        torch.full(shape, 1.5, dtype=torch.float64),
    )
    calculate_lsps_uma(prop, generator=torch.Generator().manual_seed(9))
    assert isinstance(prop.lsp_params, LspParams)
    sf = prop.lsp_params.sf
    weights = torch.linalg.cholesky(torch.tensor(_CXX0_LOS, dtype=torch.float64))[0] ** 2
    assert weights.tolist() == [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    distances = _TABLE_756_CORR_DIST[0]
    assert all(distance is not None for distance in distances)
    for ue, offset in enumerate(_OFFSETS_M[1:], start=1):
        expected = sum(
            float(w) * math.exp(-offset / cast(float, d))
            for w, d in zip(weights, distances, strict=True)
        )
        assert _corr(sf[:, 0], sf[:, ue]) == pytest.approx(expected, abs=0.08)
