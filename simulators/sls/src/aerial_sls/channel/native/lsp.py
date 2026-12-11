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

"""Large-scale parameters (LSPs): channel-parameter tables + correlated/alternate draws.

Merge of the four UMa LSP modules into one (the two internal chains
``channel_params -> large_scale`` and ``lsp_tables -> lsp_alternate`` are now
intra-file):

* channel-params loader -> :class:`ChannelParamsUMa` / :func:`load_channel_params_uma`
* TR 38.901 Table 7.5-6 builders -> :class:`Lsp3gppTable756`
  / :func:`lsp_3gpp_table756_uma` / :func:`lsp_3gpp_table756`
* spatially correlated drop LSPs -> :class:`LspParams` / :func:`draw_lsp_normals`
  / :func:`calculate_lsps_uma`
* per-link alternate LSPs -> :class:`LspAlternate`
  / :func:`calculate_lsps_uma_alternate`

``calculate_lsps_uma`` keeps its ``from .pathloss import PropCondition`` dependency
(acyclic: ``pathloss`` does not import this module).

--- load_channel_params_uma ---

Loads the per-category (LOS / NLOS / O2I) large-scale-parameter means, stds and
cross-correlations from 3GPP TR 38.901 Table 7.5-6 Part-1 and Table 7.5-7, plus
the per-link ZSD mean/std and ZoD offset matrices (which depend on the 2-D
distance and UE height). The scalar fields are kept in ``dict``s keyed by the
3GPP parameter names, so :func:`calculate_lsps_uma` can build the
cross-correlation matrices directly from the table literals. The carrier
frequency is clamped to ``max(fc, 6)`` GHz for the frequency-dependent values.

--- lsp_3gpp_table756(_uma) ---

These two builders are identical for the UMa scenario; the scenario-dispatching
one additionally carries the UMi branch (out of scope — UMi pathloss/channel is
"to be added"). :func:`lsp_3gpp_table756_uma` is the dedicated UMa builder;
:func:`lsp_3gpp_table756` is the scenario-dispatching variant that raises for
UMi and documents the gap. Below 6 GHz it evaluates every frequency-dependent
value at ``fc = 6`` GHz (Table 7.5-6 NOTE 6, Table 7.5-7 NOTE 4), including
``c_DS`` and the ZOD offset. ``d2D`` and ``hUE`` are per-UE scalars (the alternate LSP/SSP path
runs link-by-link), so ``mu_ZSD_*`` and ``mu_offset_NLOS`` are scalars.

--- calculate_lsps_uma (spatially correlated drop) ---

Generates the LSPs (SF, K, DS, ASD, ASA, ZSD, ZSA) of every site->UE link once
per drop, by the procedure TR 38.901 clause 7.5 step 4 takes from WINNER II
D1.1.2 clause 3.3.1. :func:`draw_lsp_normals` draws, for every site and
parameter, an independent standard-normal field over the UEs whose correlation
is ``exp(-d / d_cor)`` (clause 7.4.4, eq. 7.4-5), with the Table 7.5-6
correlation distances. Each link's 7 field values are then mixed with the
lower Cholesky factor of its category's ``Cxx0``, as gpu3gppchan does, to impose
the Table 7.5-6 cross-correlations
and mapped to the physical parameters (``10^(mean + std·z)`` for the spreads,
dB for SF / K). The field values are kept on :attr:`LspParams.normals`, so the
per-link draw reuses exactly the vector whose SF the path loss applies.

--- calculate_lsps_uma_alternate (per-link) ---

Used by the per-link CIR generator :func:`generate_cir_alternate_accel_uma`.
Computes a single link's LSPs from 3GPP Table 7.5-6
(:func:`lsp_3gpp_table756_uma`) by applying the correlation matrix's Cholesky factor
to the normal draw. Inputs are scalars (one link). The drop passes the link's
spatially correlated ``xi`` and its UE's
orientation; a standalone caller may omit them, and they are then drawn from
``generator``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from ...runtime import RuntimeContext
from .pathloss import PropCondition

__all__ = [
    "ChannelParamsUMa",
    "Lsp3gppTable756",
    "LspAlternate",
    "LspParams",
    "calculate_lsps_uma",
    "calculate_lsps_uma_alternate",
    "draw_lsp_normals",
    "draw_ue_orientations",
    "load_channel_params_uma",
    "lsp_3gpp_table756",
    "lsp_3gpp_table756_uma",
]

#: Table 7.5-6 NOTE 6 and Table 7.5-7 NOTE 4 evaluate UMa's frequency-dependent values at
#: no less than this carrier frequency.
_UMA_MIN_TABLE_FREQUENCY_GHZ = 6.0


# =========================================================================== #
# load_channel_params_uma
# =========================================================================== #


@dataclass
class ChannelParamsUMa:
    """Output of ``loadChannelParamsUMa`` (channel-parameter struct)."""

    los: dict[str, float]
    nlos: dict[str, float]
    o2i: dict[str, float]
    zsd_mean: torch.Tensor  # (numSites, numUEs)
    zsd_std: torch.Tensor  # (numSites, numUEs)
    zod_offset: torch.Tensor  # (numSites, numUEs)


def _los_params(log10_fc: float) -> dict[str, float]:
    return {
        "DS_Mean": -7.067 - 0.0794 * log10_fc,
        "DS_Std": 0.57 + 0.026 * log10_fc,
        "ASD_Mean": 0.92,
        "ASD_Std": 0.31,
        "ASA_Mean": 1.76,
        "ASA_Std": 0.19,
        "ZSA_Mean": 0.96,
        "ZSA_Std": 0.15,
        "SF_Std_dB": 4.0,
        "K_Mean_dB": 9.0,
        "K_Std_dB": 3.5,
        "ASD_vs_DS": 0.4,
        "ASA_vs_DS": 0.8,
        "ASA_vs_SF": -0.5,
        "ASD_vs_SF": -0.5,
        "DS_vs_SF": -0.4,
        "ASD_vs_ASA": 0.0,
        "ASD_vs_K": 0.0,
        "ASA_vs_K": -0.2,
        "DS_vs_K": -0.4,
        "SF_vs_K": 0.0,
        "ZSD_vs_SF": 0.0,
        "ZSA_vs_SF": -0.8,
        "ZSD_vs_K": 0.0,
        "ZSA_vs_K": 0.0,
        "ZSD_vs_DS": -0.2,
        "ZSA_vs_DS": 0.0,
        "ZSD_vs_ASD": 0.5,
        "ZSA_vs_ASD": 0.0,
        "ZSD_vs_ASA": -0.3,
        "ZSA_vs_ASA": 0.4,
        "ZSD_vs_ZSA": 0.0,
        "DelayScaling": 2.5,
        "XPR_Mean_dB": 8.0,
        "XPR_Std_dB": 4.0,
        "NumClusters": 12.0,
        "NumRaysInCluster": 20.0,
        "ClusterDS": max(0.25, 6.5622 - 3.4084 * log10_fc),
        "ClusterASD": 5.0,
        "ClusterASA": 11.0,
        "ClusterZSA": 7.0,
        "ClusterShadowStd_dB": 3.0,
    }


def _nlos_params(log10_fc: float) -> dict[str, float]:
    return {
        "DS_Mean": -6.47 - 0.134 * log10_fc,
        "DS_Std": 0.39,
        "ASD_Mean": 1.09,
        "ASD_Std": 0.44,
        "ASA_Mean": 2.04 - 0.25 * log10_fc,
        "ASA_Std": 0.17 - 0.03 * log10_fc,
        "ZSA_Mean": 1.445 - 0.2856 * log10_fc,
        "ZSA_Std": 0.17,
        "SF_Std_dB": 6.0,
        "ASD_vs_DS": 0.4,
        "ASA_vs_DS": 0.6,
        "ASA_vs_SF": 0.0,
        "ASD_vs_SF": -0.6,
        "DS_vs_SF": -0.4,
        "ASD_vs_ASA": 0.4,
        "DelayScaling": 2.3,
        "ZSD_vs_SF": 0.0,
        "ZSA_vs_SF": -0.4,
        "ZSD_vs_DS": -0.5,
        "ZSA_vs_DS": 0.0,
        "ZSD_vs_ASD": 0.5,
        "ZSA_vs_ASD": -0.1,
        "ZSD_vs_ASA": 0.0,
        "ZSA_vs_ASA": 0.0,
        "ZSD_vs_ZSA": 0.0,
        "XPR_Mean_dB": 7.0,
        "XPR_Std_dB": 3.0,
        "NumClusters": 20.0,
        "NumRaysInCluster": 20.0,
        "ClusterDS": max(0.25, 6.5622 - 3.4084 * log10_fc),
        "ClusterASD": 2.0,
        "ClusterASA": 15.0,
        "ClusterZSA": 7.0,
        "ClusterShadowStd_dB": 3.0,
    }


def _o2i_params(release: int) -> dict[str, float]:
    return {
        "DS_Mean": -6.62,
        "DS_Std": 0.32,
        "ASD_Mean": 0.58 if release == 19 else 1.25,
        "ASD_Std": 0.70 if release == 19 else 0.42,
        "ASA_Mean": 1.76,
        "ASA_Std": 0.16,
        "ZSA_Mean": 1.01,
        "ZSA_Std": 0.43,
        "SF_Std_dB": 7.0,
        "ASD_vs_DS": 0.4,
        "ASA_vs_DS": 0.4,
        "ASA_vs_SF": 0.0,
        "ASD_vs_SF": 0.2,
        "DS_vs_SF": -0.5,
        "ASD_vs_ASA": 0.0,
        "ZSD_vs_SF": 0.0,
        "ZSA_vs_SF": 0.0,
        "ZSD_vs_DS": -0.6,
        "ZSA_vs_DS": -0.2,
        "ZSD_vs_ASD": -0.2,
        "ZSA_vs_ASD": 0.0,
        "ZSD_vs_ASA": 0.0,
        "ZSA_vs_ASA": 0.5,
        "ZSD_vs_ZSA": 0.5,
        "DelayScaling": 2.2,
        "XPR_Mean_dB": 9.0,
        "XPR_Std_dB": 11.0,
        "NumClusters": 12.0,
        "NumRaysInCluster": 20.0,
        "ClusterDS": 11.0,
        "ClusterASD": 5.0,
        "ClusterASA": 8.0,
        "ClusterZSA": 3.0,
        "ClusterShadowStd_dB": 4.0,
    }


def load_channel_params_uma(
    is_los: torch.Tensor,
    is_o2i: torch.Tensor,
    dist2d: torch.Tensor,
    ue_height: torch.Tensor,
    site_height: float,
    fc_ghz: float,
    *,
    release: int = 19,
) -> ChannelParamsUMa:
    """Build :class:`ChannelParamsUMa` from the per-link propagation status.

    Args:
        is_los: Boolean ``(numSites, numUEs)`` line-of-sight mask.
        is_o2i: Boolean ``(numSites, numUEs)`` outdoor-to-indoor mask.
        dist2d: ``(numSites, numUEs)`` two-dimensional distances in meters.
            Floating inputs retain their precision; integer inputs use float32.
        ue_height: Matching UE heights in meters, converted to the distance
            computation dtype without truncating fractional heights.
        site_height: Base-station height in meters.
        fc_ghz: Carrier frequency in GHz.
        release: TR 38.901 revision, 18 or 19, for indoor ASD moments.

    Returns:
        ChannelParamsUMa: Propagation tables and ``(numSites, numUEs)`` zenith
        spread means, standard deviations, and departure offsets on the distance
        tensor's device and in its floating computation dtype.

    Raises:
        ValueError: The selected release is neither 18 nor 19.
    """
    if release not in (18, 19):
        raise ValueError(f"release must be 18 or 19, got {release!r}")
    real_dtype = dist2d.dtype if dist2d.is_floating_point() else torch.float32
    fc = max(fc_ghz, _UMA_MIN_TABLE_FREQUENCY_GHZ)
    log10_fc = math.log10(fc)

    dist2d = dist2d.to(real_dtype)
    ue_height = ue_height.to(real_dtype)
    los = is_los.to(torch.bool)
    nlos = ~los
    o2i = is_o2i.to(torch.bool)

    zsd_mean = torch.zeros_like(dist2d, dtype=real_dtype)
    zsd_std = torch.zeros_like(dist2d, dtype=real_dtype)
    zod_offset = torch.zeros_like(dist2d, dtype=real_dtype)

    def _fill_los(mask: torch.Tensor) -> None:
        zsd_mean[mask] = torch.clamp(
            -2.1 * dist2d[mask] / 1000.0 + 0.01 * torch.abs(ue_height[mask] - site_height) + 0.75,
            min=-0.5,
        )
        zsd_std[mask] = 0.4
        zod_offset[mask] = 0.0

    def _fill_nlos(mask: torch.Tensor) -> None:
        zsd_mean[mask] = torch.clamp(
            -2.1 * dist2d[mask] / 1000.0
            + 0.01 * torch.clamp(ue_height[mask] - site_height, min=0.0)
            + 0.9,
            min=-0.5,
        )
        zsd_std[mask] = 0.6
        zod_offset[mask] = -(
            10.0 ** (-0.55 * torch.log10(torch.clamp(dist2d[mask], min=10.0)) + 1.6)
        )

    _fill_los(los & ~o2i)
    _fill_nlos(nlos & ~o2i)
    _fill_los(los & o2i)
    _fill_nlos(nlos & o2i)

    return ChannelParamsUMa(
        los=_los_params(log10_fc),
        nlos=_nlos_params(log10_fc),
        o2i=_o2i_params(release),
        zsd_mean=zsd_mean,
        zsd_std=zsd_std,
        zod_offset=zod_offset,
    )


# =========================================================================== #
# lsp_3gpp_table756 / lsp_3gpp_table756_uma
# =========================================================================== #

# Cross-correlation matrices (param order SF, K, DS, ASD, ASA, ZSD, ZSA).
_CXX0_LOS = [
    [1, 0, -0.4, -0.5, -0.5, 0, -0.8],
    [0, 1, -0.4, 0, -0.2, 0, 0],
    [-0.4, -0.4, 1, 0.4, 0.8, -0.2, 0],
    [-0.5, 0, 0.4, 1, 0, 0.5, 0],
    [-0.5, -0.2, 0.8, 0, 1, -0.3, 0.4],
    [0, 0, -0.2, 0.5, -0.3, 1, 0],
    [-0.8, 0, 0, 0, 0.4, 0, 1],
]
_CXX0_NLOS = [
    [1, 0, -0.4, -0.6, 0, 0, -0.4],
    [0, 1, 0, 0, 0, 0, 0],
    [-0.4, 0, 1, 0.4, 0.6, -0.5, 0],
    [-0.6, 0, 0.4, 1, 0.4, 0.5, -0.1],
    [0, 0, 0.6, 0.4, 1, 0, 0],
    [0, 0, -0.5, 0.5, 0, 1, 0],
    [-0.4, 0, 0, -0.1, 0, 0, 1],
]
_CXX0_O2I = [
    [1, 0, -0.5, 0.2, 0, 0, 0],
    [0, 1, 0, 0, 0, 0, 0],
    [-0.5, 0, 1, 0.4, 0.4, -0.6, -0.2],
    [0.2, 0, 0.4, 1, 0, -0.2, 0],
    [0, 0, 0.4, 0, 1, 0, 0.5],
    [0, 0, -0.6, -0.2, 0, 1, 0.5],
    [0, 0, -0.2, 0, 0.5, 0.5, 1],
]

# Indexed like Table 7.5-6's columns: 0=LOS, 1=NLOS, 2=O2I.
_CXX0_BY_CATEGORY = (_CXX0_LOS, _CXX0_NLOS, _CXX0_O2I)

# The roots depend only on these constant matrices, so they are built once per dtype.
_CXX0_ROOT_CACHE: dict[torch.dtype, list[torch.Tensor]] = {}


def _cxx0_roots(*, runtime: RuntimeContext | None = None) -> list[torch.Tensor]:
    """Cached lower Cholesky factors ``[L_LOS, L_NLOS, L_O2I]`` of the Cxx0 matrices.

    The factor is lower-triangular in the LSP order ``[SF, K, DS, ASD, ASA, ZSD,
    ZSA]``, as in gpu3gppchan, so SF is its own field and each later LSP mixes in
    only the fields before it.

    Args:
        runtime: Precision context; defaults to CPU float32. The factors are CPU tensors.

    Returns:
        Three real ``(7, 7)`` CPU tensors in the runtime's real precision.
    """
    runtime = runtime or RuntimeContext(device="cpu")
    real_dtype = runtime.real_dtype
    cached = _CXX0_ROOT_CACHE.get(real_dtype)
    if cached is None:
        cached = [
            torch.linalg.cholesky(torch.tensor(cxx0, dtype=torch.float64, device="cpu")).to(
                real_dtype
            )
            for cxx0 in _CXX0_BY_CATEGORY
        ]
        _CXX0_ROOT_CACHE[real_dtype] = cached
    return cached


@dataclass
class Lsp3gppTable756:
    """Parsed Table 7.5-6 parameters for one (d2D, hUE) link."""

    ncl_los: int
    ncl_nlos: int
    ncl_o2i: int
    c_ds_los: float
    c_ds_nlos: float
    c_ds_o2i: float
    mu_tot: torch.Tensor  # (7, 3): rows SF,K,DS,ASD,ASA,ZSD(0),ZSA; cols LOS,NLOS,O2I
    sigma_tot: torch.Tensor  # (7, 3)
    mu_zsd_tot: torch.Tensor  # (2,): [mu_ZSD_LOS, mu_ZSD_NLOS]
    sigma_zsd_tot: torch.Tensor  # (2,): [sigma_ZSD_LOS, sigma_ZSD_NLOS]
    cxx0: list[torch.Tensor]  # lower Cholesky factors [L_LOS, L_NLOS, L_O2I] of Cxx0
    mu_offset_nlos: float
    mu_offset_los: float = 0.0


def lsp_3gpp_table756_uma(
    fc_ghz: float,
    d2d: float,
    h_bs: float,
    h_ue: float,
    release: int = 19,
    *,
    runtime: RuntimeContext | None = None,
) -> Lsp3gppTable756:
    """UMa Table 7.5-6 parameters for ``release`` (18 or 19).

    Rel-19 (TR 38.901 V19.2.0) revised the UMa DS/ASD/ASA/ZSA spreads from the
    7-24 GHz study; everything else in the table (K, SF, r_tau, XPR, cluster
    counts, c_DS, c_ASA, c_ZSA, ZSD and all cross-correlations) is unchanged.
    See :func:`~aerial_sls.channel.native.ssp._select_common` for the matching
    c_ASD split, which is the only Part-2 value that moved.

    Args:
        fc_ghz: Carrier frequency in GHz. Frequency-dependent values below 6 GHz,
            including ``c_DS`` and the ZOD offset, are evaluated at 6 GHz.
        d2d: BS-to-UE horizontal distance in meters.
        h_bs: BS height in meters.
        h_ue: UE height in meters.
        release: TR 38.901 revision, 18 or 19.
        runtime: Optional placement and precision context; defaults to CPU float32.

    Returns:
        UMa large-scale parameter moments, correlation roots, and cluster counts; tensors are CPU
        in the selected real precision.
    """
    runtime = runtime or RuntimeContext(device="cpu")
    real_dtype = runtime.real_dtype
    if release not in (18, 19):
        raise ValueError(f"release must be 18 or 19, got {release!r}")
    lf = math.log10(max(fc_ghz, _UMA_MIN_TABLE_FREQUENCY_GHZ))

    mu_ds_o2i, sigma_ds_o2i = -6.62, 0.32
    mu_asa_o2i, sigma_asa_o2i = 1.76, 0.16
    mu_zsa_o2i, sigma_zsa_o2i = 1.01, 0.43
    sigma_sf_o2i = 7.0

    ncl_los, ncl_nlos, ncl_o2i = 12, 20, 12

    if release == 19:
        mu_asd_o2i, sigma_asd_o2i = 0.58, 0.70

        mu_ds_los, sigma_ds_los = -7.067 - 0.0794 * lf, 0.57 + 0.026 * lf
        mu_ds_nlos, sigma_ds_nlos = -6.47 - 0.134 * lf, 0.39
        mu_asd_los, sigma_asd_los = 0.92, 0.31
        mu_asd_nlos, sigma_asd_nlos = 1.09, 0.44
        mu_asa_los, sigma_asa_los = 1.76, 0.19
        mu_asa_nlos, sigma_asa_nlos = 2.04 - 0.25 * lf, 0.17 - 0.03 * lf
        mu_zsa_los, sigma_zsa_los = 0.96, 0.15
        mu_zsa_nlos, sigma_zsa_nlos = -0.2856 * lf + 1.445, 0.17
    else:
        mu_asd_o2i, sigma_asd_o2i = 1.25, 0.42

        mu_ds_los, sigma_ds_los = -0.0963 * lf - 6.955, 0.66
        mu_ds_nlos, sigma_ds_nlos = -0.204 * lf - 6.28, 0.39
        # TR 38.901 Table 7.5-6 gives opposite log-frequency coefficient signs for LOS and NLOS ASD.
        mu_asd_los, sigma_asd_los = 0.1114 * lf + 1.06, 0.28
        mu_asd_nlos, sigma_asd_nlos = -0.1144 * lf + 1.5, 0.28
        mu_asa_los, sigma_asa_los = 1.81, 0.20
        mu_asa_nlos, sigma_asa_nlos = 2.08 - 0.27 * lf, 0.11
        mu_zsa_los, sigma_zsa_los = 0.95, 0.16
        mu_zsa_nlos, sigma_zsa_nlos = -0.3236 * lf + 1.512, 0.16

    mu_zsd_los = max(-0.5, -2.1 * (d2d / 1000.0) - 0.01 * (h_ue - 1.5) + 0.75)
    sigma_zsd_los = 0.40
    mu_zsd_nlos = max(-0.5, -2.1 * (d2d / 1000.0) - 0.01 * (h_ue - 1.5) + 0.9)
    sigma_zsd_nlos = 0.49

    afc = 0.208 * lf - 0.782
    bfc = 25.0
    cfc = -0.13 * lf + 2.03
    efc = 7.66 * lf - 5.96
    mu_offset_nlos = efc - 10.0 ** (afc * math.log10(max(bfc, d2d)) + cfc - 0.07 * (h_ue - 1.5))

    mu_k, sigma_k = 9.0, 3.5
    sigma_sf_los, sigma_sf_nlos = 4.0, 6.0

    c_ds = max(0.25, 6.5622 - 3.4084 * lf)
    c_ds_los = c_ds_nlos = c_ds
    c_ds_o2i = 11.0

    mu_tot = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [mu_k, 0.0, 0.0],
            [mu_ds_los, mu_ds_nlos, mu_ds_o2i],
            [mu_asd_los, mu_asd_nlos, mu_asd_o2i],
            [mu_asa_los, mu_asa_nlos, mu_asa_o2i],
            [0.0, 0.0, 0.0],
            [mu_zsa_los, mu_zsa_nlos, mu_zsa_o2i],
        ],
        dtype=real_dtype,
        device="cpu",
    )
    sigma_tot = torch.tensor(
        [
            [sigma_sf_los, sigma_sf_nlos, sigma_sf_o2i],
            [sigma_k, 0.0, 0.0],
            [sigma_ds_los, sigma_ds_nlos, sigma_ds_o2i],
            [sigma_asd_los, sigma_asd_nlos, sigma_asd_o2i],
            [sigma_asa_los, sigma_asa_nlos, sigma_asa_o2i],
            [0.0, 0.0, 0.0],
            [sigma_zsa_los, sigma_zsa_nlos, sigma_zsa_o2i],
        ],
        dtype=real_dtype,
        device="cpu",
    )

    cxx0 = _cxx0_roots(runtime=runtime)
    return Lsp3gppTable756(
        ncl_los=ncl_los,
        ncl_nlos=ncl_nlos,
        ncl_o2i=ncl_o2i,
        c_ds_los=c_ds_los,
        c_ds_nlos=c_ds_nlos,
        c_ds_o2i=c_ds_o2i,
        mu_tot=mu_tot,
        sigma_tot=sigma_tot,
        mu_zsd_tot=torch.tensor([mu_zsd_los, mu_zsd_nlos], dtype=real_dtype, device="cpu"),
        sigma_zsd_tot=torch.tensor([sigma_zsd_los, sigma_zsd_nlos], dtype=real_dtype, device="cpu"),
        cxx0=cxx0,
        mu_offset_nlos=mu_offset_nlos,
        mu_offset_los=0.0,
    )


def lsp_3gpp_table756(
    fc_ghz: float,
    d2d: float,
    h_bs: float,
    h_ue: float,
    scenario: str = "UMa",
    release: int = 19,
    *,
    runtime: RuntimeContext | None = None,
) -> Lsp3gppTable756:
    """Scenario-dispatching Table 7.5-6 loader (UMa only; UMi is out of scope).

    Args:
        fc_ghz: Carrier frequency in GHz.
        d2d: BS-to-UE horizontal distance in meters.
        h_bs: BS height in meters.
        h_ue: UE height in meters.
        release: TR 38.901 revision, 18 or 19.
        runtime: Optional placement and precision context; defaults to CPU float32.
        scenario: Scenario name; only UMa is implemented.

    Returns:
        UMa table values and CPU tensors in the selected real precision.
    """
    if scenario == "UMa":
        return lsp_3gpp_table756_uma(fc_ghz, d2d, h_bs, h_ue, release, runtime=runtime)
    if scenario == "UMi":
        raise NotImplementedError(
            "LSP_3gpp_table756 UMi branch is out of scope (UMi pathloss/channel is 'to be added')."
        )
    raise NotImplementedError(f"LSP_3gpp_table756 scenario {scenario!r} not supported")


# =========================================================================== #
# calculate_lsps_uma  (spatially correlated drop LSPs)
# =========================================================================== #

# TR 38.901 Table 7.5-6 UMa correlation distances in meters, in the LSP order
# [SF, K, DS, ASD, ASA, ZSD, ZSA]; rows LOS, NLOS, O2I. K exists only in LOS.
_CORR_DIST_M = (
    (37.0, 12.0, 30.0, 18.0, 15.0, 15.0, 15.0),
    (50.0, None, 40.0, 50.0, 50.0, 50.0, 50.0),
    (7.0, None, 10.0, 11.0, 17.0, 25.0, 25.0),
)
_NUM_LSPS = 7
_CHOLESKY_JITTER = (0.0, 1e-12, 1e-10, 1e-8)


def _columns_by_corr_dist(row: tuple[float | None, ...]) -> tuple[tuple[float, torch.Tensor], ...]:
    """Group LSP columns that share a correlation distance, so they share one factor."""
    groups: dict[float, list[int]] = {}
    for column, d_cor in enumerate(row):
        if d_cor is not None:
            groups.setdefault(d_cor, []).append(column)
    return tuple((d_cor, torch.tensor(columns, device="cpu")) for d_cor, columns in groups.items())


_CORR_DIST_COLUMNS = tuple(_columns_by_corr_dist(row) for row in _CORR_DIST_M)

#: Excess delay of NLOS links (TR 38.901 clause 7.6.9) as gpu3gppchan draws it for UMa:
#: lg(delta_tau / 1 s) ~ N(-7.4, 0.2^2), correlated over 50 m outdoors and 10 m indoors.
_LG_DELTA_TAU_MEAN = -7.4
_LG_DELTA_TAU_STD = 0.2
_DELTA_TAU_CORR_DIST_COLUMNS = tuple(
    _columns_by_corr_dist((d_cor,)) for d_cor in (50.0, 50.0, 10.0)
)


@dataclass
class LspParams:
    """``lspParams`` struct; every field but ``normals`` is ``(numSites, numUEs)``.

    ``sf`` and ``ricean_k_db`` are in dB, ``ds`` and ``delta_tau`` in seconds and
    the angle spreads in degrees. ``normals`` is the ``(numSites, numUEs, 7)``
    output of :func:`draw_lsp_normals` from which the first seven were derived;
    ``delta_tau`` is the clause 7.6.9 excess delay of NLOS links, 0 for LOS.
    """

    ds: torch.Tensor
    asd: torch.Tensor
    asa: torch.Tensor
    zsd: torch.Tensor
    zsa: torch.Tensor
    sf: torch.Tensor
    ricean_k_db: torch.Tensor
    normals: torch.Tensor
    delta_tau: torch.Tensor


def _lsp_category(is_los: torch.Tensor, is_o2i: torch.Tensor) -> torch.Tensor:
    """Table 7.5-6 column of each link: 0 LOS, 1 NLOS, 2 O2I (whatever its LOS state)."""
    return torch.where(is_o2i, 2, torch.where(is_los, 0, 1))


def _exponential_correlation_root(dist: torch.Tensor, d_cor: float) -> torch.Tensor:
    """Lower Cholesky factor of the eq. 7.4-5 correlation matrix ``exp(-dist / d_cor)``."""
    corr = torch.exp(-dist / d_cor)
    eye = torch.eye(corr.shape[0], dtype=corr.dtype, device=corr.device)
    # Coincident UEs make the matrix singular; a tiny diagonal load restores definiteness.
    for jitter in _CHOLESKY_JITTER:
        root, info = torch.linalg.cholesky_ex(corr + jitter * eye)
        if int(info) == 0:
            return root
    raise torch.linalg.LinAlgError("LSP spatial correlation matrix is not positive definite")


def draw_lsp_normals(
    ue_xy: torch.Tensor,
    category: torch.Tensor,
    floor: torch.Tensor,
    *,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Draw the spatially correlated LSP fields of TR 38.901 clause 7.5 step 4.

    As in WINNER II D1.1.2 clause 3.3.1, every site and parameter gets its own
    zero-mean, unit-variance Gaussian field over the UEs. Two UEs of one site are
    correlated by ``exp(-d / d_cor)`` (clause 7.4.4, eq. 7.4-5) when their links
    to that site share a Table 7.5-6 category and the UEs share a floor, and are
    uncorrelated otherwise. That is the same as drawing one field per site,
    parameter, category and floor, and reading each link from its own field.
    ``d_cor`` comes from Table 7.5-6; K has none outside LOS and is drawn
    independently per link there. Different sites are independent.

    Args:
        ue_xy: Complex ``(num_sites, num_ues)`` horizontal UE positions in
            meters, in each site's own frame: ``d`` between UEs ``u`` and ``v``
            seen from site ``s`` is ``|ue_xy[s, u] - ue_xy[s, v]|``.
        category: Integer ``(num_sites, num_ues)`` Table 7.5-6 column of each
            link: 0 LOS, 1 NLOS, 2 O2I.
        floor: Integer ``(num_ues,)`` floor label of each UE.
        generator: Optional CPU generator for the white Gaussian draws.

    Returns:
        Real ``(num_sites, num_ues, 7)`` CPU tensor in the real precision of
        ``ue_xy``, components in the order ``[SF, K, DS, ASD, ASA, ZSD, ZSA]``.
        The components are mutually independent; the caller imposes the Table
        7.5-6 cross-correlations.
    """
    return _draw_correlated_fields(
        ue_xy, category, floor, _CORR_DIST_COLUMNS, _NUM_LSPS, generator=generator
    )


def _draw_correlated_fields(
    ue_xy: torch.Tensor,
    category: torch.Tensor,
    floor: torch.Tensor,
    corr_dist_columns: tuple[tuple[tuple[float, torch.Tensor], ...], ...],
    num_fields: int,
    *,
    generator: torch.Generator | None,
) -> torch.Tensor:
    """Draw ``num_fields`` standard-normal fields per site, correlated within a category and floor.

    ``corr_dist_columns[category]`` groups the field columns by their correlation
    distance; a column missing from a category stays white. Returns a real
    ``(num_sites, num_ues, num_fields)`` CPU tensor; see :func:`draw_lsp_normals`.
    """
    real_dtype = ue_xy.real.dtype
    num_sites, num_ues = category.shape
    white = torch.randn(
        num_sites, num_ues, num_fields, generator=generator, dtype=real_dtype, device="cpu"
    )
    fields = white.clone()
    for site in range(num_sites):
        keys, group = torch.unique(torch.stack([category[site], floor]), dim=1, return_inverse=True)
        for label, cat in enumerate(keys[0].tolist()):
            ues = (group == label).nonzero().squeeze(1)
            if ues.numel() < 2:
                continue
            pos = ue_xy[site, ues].to(torch.complex128)
            dist = (pos[:, None] - pos[None, :]).abs()
            for d_cor, columns in corr_dist_columns[cat]:
                root = _exponential_correlation_root(dist, d_cor)
                block = white[site, ues[:, None], columns].to(torch.float64)
                fields[site, ues[:, None], columns] = (root @ block).to(real_dtype)
    return fields


def calculate_lsps_uma(
    prop: PropCondition, *, release: int = 19, generator: torch.Generator | None = None
) -> PropCondition:
    """Fill ``prop.lsp_params`` / ``prop.channel_params`` with one drop's UMa LSPs.

    The LSPs are spatially correlated between UEs per :func:`draw_lsp_normals`
    and cross-correlated per Table 7.5-6. A site sees each UE at
    ``dist2d * exp(1j * azim)`` from its sector-0 row, so separations follow the
    wrap-around image the link uses; UEs share a floor when their heights match.
    Mutates and returns ``prop`` (the in/out ``propCondition``).

    Args:
        prop: Propagation conditions with real (num_sites, num_ues) host geometry.
        release: TR 38.901 revision, 18 or 19, for indoor ASD moments.
        generator: Optional CPU generator for the Gaussian draws.

    Returns:
        The same propagation object, with CPU LSP tensors matching the geometry precision.

    Raises:
        ValueError: The selected release is neither 18 nor 19.
    """
    is_los = prop.is_los.to(torch.bool)
    is_o2i = prop.is_o2i.to(torch.bool)
    cp = load_channel_params_uma(
        is_los,
        is_o2i,
        prop.dist2d,
        prop.ue_height,
        prop.site_height,
        prop.fc_ghz,
        release=release,
    )
    real_dtype = prop.dist2d.dtype
    num_sites = is_los.shape[0]
    category = _lsp_category(is_los, is_o2i)
    ue_xy = torch.polar(prop.dist2d, prop.azim[:num_sites].to(real_dtype))
    _, floor = torch.unique(prop.ue_height[0], return_inverse=True)
    normals = draw_lsp_normals(ue_xy, category, floor, generator=generator)
    delta_tau_normals = _draw_correlated_fields(
        ue_xy, category, floor, _DELTA_TAU_CORR_DIST_COLUMNS, 1, generator=generator
    )[..., 0]
    lg_delta_tau = _LG_DELTA_TAU_MEAN + _LG_DELTA_TAU_STD * delta_tau_normals

    roots = torch.stack(_cxx0_roots(runtime=RuntimeContext(device="cpu", dtype=real_dtype)))
    z = (roots[category] @ normals.unsqueeze(-1)).squeeze(-1)

    def by_category(key: str) -> torch.Tensor:
        values = (cp.los[key], cp.nlos[key], cp.o2i[key])
        return torch.tensor(values, dtype=real_dtype, device="cpu")[category]

    def log_normal(key: str, column: int) -> torch.Tensor:
        return 10.0 ** (by_category(f"{key}_Mean") + by_category(f"{key}_Std") * z[..., column])

    los = cp.los
    # The angle caps are the 3GPP maxima of 104 degrees (azimuth) and 52 degrees (zenith).
    prop.lsp_params = LspParams(
        ds=log_normal("DS", 2),
        asd=log_normal("ASD", 3).clamp(max=104.0),
        asa=log_normal("ASA", 4).clamp(max=104.0),
        zsd=(10.0 ** (cp.zsd_mean + cp.zsd_std * z[..., 5])).clamp(max=52.0),
        zsa=log_normal("ZSA", 6).clamp(max=52.0),
        sf=by_category("SF_Std_dB") * z[..., 0],
        ricean_k_db=torch.where(
            category == 0, los["K_Mean_dB"] + los["K_Std_dB"] * z[..., 1], float("-inf")
        ),
        normals=normals,
        delta_tau=torch.where(is_los, 0.0, 10.0**lg_delta_tau),
    )
    prop.channel_params = cp
    return prop


# =========================================================================== #
# calculate_lsps_uma_alternate  (per-link alternate LSPs)
# =========================================================================== #


def draw_ue_orientations(
    num_ues: int,
    *,
    generator: torch.Generator | None = None,
    runtime: RuntimeContext | None = None,
) -> torch.Tensor:
    """Draw one array orientation per UE for a drop (TR 38.901 clause 7.5 step 1).

    The orientation belongs to the UE, so every BS->UE link of that UE must use
    the same value. The array is level with zero slant, as in TR 38.901 Table 7.8-2
    and gpu3gppchan; only the bearing is random. The distribution matches the
    per-link default of :func:`calculate_lsps_uma_alternate`.

    Args:
        num_ues: Number of UEs in the drop.
        generator: Optional CPU generator for the draws.
        runtime: Optional precision context; defaults to CPU float32.

    Returns:
        Real ``(num_ues, 3)`` CPU tensor of ``[bearing, downtilt, slant]`` in
        radians: bearing uniform on ``[-pi, pi)``, downtilt and slant zero.
    """
    real_dtype = (runtime or RuntimeContext(device="cpu")).real_dtype
    u = torch.rand(num_ues, generator=generator, dtype=real_dtype, device="cpu")
    orientation = torch.zeros(num_ues, 3, dtype=real_dtype, device="cpu")
    orientation[:, 0] = -math.pi + 2.0 * math.pi * u
    return orientation


@dataclass
class LspAlternate:
    """``LSP`` values returned for a single link."""

    sf: float
    k: float
    ds: float
    asd: float
    asa: float
    zsa: float
    zsd: float
    mu_offset_zod: float
    mu_zsd_tot: float
    ue_or: torch.Tensor  # (3,) UE orientation [bearing, downtilt, slant] rad
    c_ds: float
    los_angles: torch.Tensor  # (4,) [AOD, ZOD, AOA, ZOA] in degrees


def calculate_lsps_uma_alternate(
    f_hz: float,
    d2d: float,
    h_bs: float,
    h_ue: float,
    indoor_flag: int,
    has_los: int,
    los_angles_rad: torch.Tensor,
    *,
    release: int = 19,
    generator: torch.Generator | None = None,
    xi: torch.Tensor | None = None,
    ue_orient: torch.Tensor | None = None,
    runtime: RuntimeContext | None = None,
) -> tuple[int, int, LspAlternate]:
    """Return ``(Ncl, Nray, LSP)`` for a single BS->UE link.

    ``f_hz`` is the carrier frequency in Hz; ``indoor_flag`` / ``has_los`` are
    0/1; ``los_angles_rad`` is ``[AOD, ZOD, AOA, ZOA]`` in radians. ``release``
    selects the TR 38.901 revision of Table 7.5-6 (18 or 19).

    Args:
        f_hz: Carrier frequency in Hz.
        d2d: Horizontal link distance in meters.
        h_bs: BS height in meters.
        h_ue: UE height in meters.
        indoor_flag: One for an indoor UE, otherwise zero.
        has_los: One for LOS propagation, otherwise zero.
        los_angles_rad: Real (4,) departure azimuth/zenith and arrival azimuth/zenith, radians.
        release: TR 38.901 revision, 18 or 19.
        generator: Optional CPU generator for orientation and LSP draws.
        xi: Optional real (7,) independent standard normals in the order
            ``[SF, K, DS, ASD, ASA, ZSD, ZSA]``, before cross-correlation; the
            drop passes its link's :func:`draw_lsp_normals` values here, so the
            returned SF is the one its path loss applies.
        ue_orient: Optional injected real (3,) bearing, tilt, and slant, radians.
        runtime: Optional placement and precision context; defaults to CPU float32.

    Returns:
        Tuple of full cluster count, rays per cluster, and scalar LSP values with CPU orientation
        and angle tensors in the selected precision.
    """
    runtime = runtime or RuntimeContext(device="cpu")
    real_dtype = runtime.real_dtype
    if ue_orient is None:
        ue_orient = draw_ue_orientations(1, generator=generator, runtime=runtime)[0]

    fc = f_hz * 1e-9
    t = lsp_3gpp_table756_uma(fc, d2d, h_bs, h_ue, release, runtime=runtime)

    indoor = int(indoor_flag)
    los = int(has_los)
    ncl = t.ncl_o2i if indoor == 1 else (t.ncl_los if los == 1 else t.ncl_nlos)
    c_ds = t.c_ds_o2i if indoor == 1 else (t.c_ds_los if los == 1 else t.c_ds_nlos)
    c_ds = c_ds * 1e-9
    nray = 20

    if xi is None:
        xi = torch.randn(7, generator=generator, dtype=real_dtype, device="cpu")

    # idx (0-based column): 0=LOS, 1=NLOS, 2=O2I.
    idx = 2 if indoor == 1 else (0 if los == 1 else 1)
    idx_los = 0 if los == 1 else 1  # ZSD always follows LOS/NLOS even indoors

    tlsps = t.cxx0[idx] @ xi.to(real_dtype)  # (7,)

    # All 7 LSPs share one transform ``10^(scale * (mu + sigma * z))`` (column
    # order SF, K, DS, ASD, ASA, ZSD, ZSA), vectorised over the loop with two
    # per-LSP overrides:
    #   * SF and K (idx 0,1) carry the extra 0.1 dB exponent scale.
    #   * ZSD (idx 5) overrides mu/sigma with its own LOS/NLOS-only moments
    #     (``mu_zsd_tot``/``sigma_zsd_tot`` keyed by ``idx_los``, not ``idx``).
    # Bit-identical to the per-element loop (same float64 op order per LSP).
    mu = t.mu_tot[:, idx].clone()
    sg = t.sigma_tot[:, idx].clone()
    mu[5] = t.mu_zsd_tot[idx_los]
    sg[5] = t.sigma_zsd_tot[idx_los]
    scale = torch.ones(7, dtype=real_dtype, device="cpu")
    scale[0:2] = 0.1
    lsps = 10.0 ** (scale * (mu + sg * tlsps))

    sf = float(lsps[0])
    # Table 7.5-6 marks the O2I K-factor N/A; its all-zero mu/sigma column would
    # otherwise hand an indoor LOS link a 0 dB (K=1) specular component.
    k_factor = float(lsps[1]) * los * (1 - indoor)
    ds = float(lsps[2])
    asd = min(float(lsps[3]), 104.0)
    asa = min(float(lsps[4]), 104.0)
    zsd = min(float(lsps[5]), 52.0)
    zsa = min(float(lsps[6]), 52.0)

    los_angles_deg = torch.rad2deg(torch.as_tensor(los_angles_rad, dtype=real_dtype, device="cpu"))
    mu_zsd_tot2 = t.mu_zsd_tot[0] if los == 1 else t.mu_zsd_tot[1]
    mu_offset_zod = t.mu_offset_nlos if los == 0 else 0.0

    lsp = LspAlternate(
        sf=sf,
        k=k_factor,
        ds=ds,
        asd=asd,
        asa=asa,
        zsa=zsa,
        zsd=zsd,
        mu_offset_zod=float(mu_offset_zod),
        mu_zsd_tot=float(mu_zsd_tot2),
        ue_or=ue_orient,
        c_ds=c_ds,
        los_angles=los_angles_deg,
    )
    return ncl, nray, lsp
