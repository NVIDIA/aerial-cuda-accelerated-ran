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

"""UMa pathloss + shadow fading.

3GPP TR 38.901 UMa pathloss with the O2I penetration loss and the LOS-state /
breakpoint-height / building-depth random draws.

The function is split into:

* :func:`pathloss_shadowing_core` — the fully **deterministic** transform given
  resolved per-link random quantities (LOS state, breakpoint height ``hE`` and
  the O2I penetration loss). Validated bit-exactly.
* :func:`calculate_pathloss_shadowing_uma` — the full version including the
  random draws (``rand``/``randi``). The exact RNG stream is not reproducible
  across implementations; the RNG-driven outputs are validated
  structurally/distributionally.

The O2I state follows TR 38.901 clause 7.4.3.1 as gpu3gppchan draws it. Each
indoor UE has one indoor distance ``d_2D-in = 25 min(u1, u2)``, which sets the
``d_2D-out`` of its LOS probability. Below 6 GHz the Table 7.4.3-3 loss draws its
own link-specific ``U(0, 25)`` distance; from 6 GHz each indoor UE is in one
low-loss or high-loss building with its own ``sigma_P`` draw.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import torch

if TYPE_CHECKING:
    from .lsp import ChannelParamsUMa, LspParams

__all__ = [
    "PathlossShadowing",
    "PropCondition",
    "calculate_pathloss_shadowing_uma",
    "los_probability",
    "los_probability_value",
    "pathloss_shadowing_core",
]

_MIN_FREQUENCY_GHZ = 0.5
_MAX_FREQUENCY_GHZ = 100.0
_HEIGHT_CORRECTION_THRESHOLD_M = 13.0
_LOS_BREAKPOINT_DISTANCE_M = 18.0
_MAX_UE_HEIGHT_M = 23.0
_SUB6_FREQUENCY_GHZ = 6.0
_LOW_LOSS_PROBABILITY = 0.5
_MAX_INDOOR_DISTANCE_M = 25.0
_LEGACY_WALL_LOSS_DB = 20.0
_LOW_LOSS_SIGMA_DB = 4.4
_HIGH_LOSS_SIGMA_DB = 6.5
# A CPU generator seeds its Mersenne Twister from only the low 32 bits of a seed.
_LINK_SEED_SPACE = 2**32


class _RandomDraw(Protocol):
    def __call__(
        self, *shape: int, generator: torch.Generator | None, dtype: torch.dtype, device: str
    ) -> torch.Tensor: ...


@dataclass
class PropCondition:
    """``propCondition`` struct produced by the UMa pathloss step.

    ``lsp_params`` / ``channel_params`` are filled later by
    :func:`aerial_sls.channel.native.lsp.calculate_lsps_uma`.
    """

    is_los: torch.Tensor  # (numSites, numUEs) bool
    is_o2i: torch.Tensor  # (numSites, numUEs) bool
    dist2d: torch.Tensor  # (numSites, numUEs)
    site_height: float
    ue_height: torch.Tensor  # (numSites, numUEs)
    fc_ghz: float
    azim: torch.Tensor  # anglBsUe.Azim (numCells, numUEs)
    elev: torch.Tensor  # anglBsUe.Elev (numCells, numUEs)
    seeds: torch.Tensor  # (numCells, numUEs) long initial-phase seeds, random per drop
    ssp_seeds: torch.Tensor  # (numSites, numUEs) long SSP seeds, distinct from ``seeds``
    az_dot: torch.Tensor  # (numCells, numUEs) global travel azimuth, one per UE
    lsp_params: LspParams | None = None
    channel_params: ChannelParamsUMa | None = None


@dataclass
class PathlossShadowing:
    """Outputs of :func:`calculate_pathloss_shadowing_uma`."""

    path_loss: torch.Tensor  # (numSites, numUEs) dB, including the O2I penetration loss
    penetration_loss: torch.Tensor  # (numSites, numUEs) dB O2I loss; 0 for outdoor UEs
    dist2d_in: torch.Tensor  # (numSites, numUEs) the UE's d_2D-in; 0 for outdoor UEs
    prop_condition: PropCondition


def _los_probability_inline(
    dist2d_out: torch.Tensor, ue_height: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Inline UMa LOS probability used by the UMa pathloss calculation.

    Note this differs slightly from the standalone spec-form LOS probability
    (``ueHeight >= 13`` here vs ``>13 && <=23`` there, and ``min(18/d,1)``).
    """
    h_gr13 = ue_height >= _HEIGHT_CORRECTION_THRESHOLD_M
    d_gr18 = dist2d_out > _LOS_BREAKPOINT_DISTANCE_M
    sel = h_gr13 & d_gr18
    g_fun = torch.where(
        sel,
        (5.0 / 4.0) * (dist2d_out / 100.0) ** 3 * torch.exp(-dist2d_out / 150.0),
        torch.zeros_like(dist2d_out),
    )
    c_fun = torch.where(
        sel, ((ue_height - 13.0) / 10.0) ** 1.5 * g_fun, torch.zeros_like(dist2d_out)
    )
    base = torch.clamp(18.0 / dist2d_out, max=1.0) * (
        1.0 - torch.exp(-dist2d_out / 63.0)
    ) + torch.exp(-dist2d_out / 63.0)
    p_los = torch.where(h_gr13, base * (1.0 + c_fun), base)
    return p_los, c_fun


def pathloss_shadowing_core(
    dist2d: torch.Tensor,
    ue_height: torch.Tensor,
    site_height: float,
    fc_ghz: float,
    is_los: torch.Tensor,
    h_e: torch.Tensor,
    penetration_loss: torch.Tensor,
) -> torch.Tensor:
    """Deterministic UMa pathloss from resolved random state.

    All tensors have shape ``(numSites, numUEs)`` and must share a device.
    Floating tensors must share the real floating dtype of ``dist2d``.

    Args:
        dist2d: Real tensor of horizontal site-to-UE distances in meters.
        ue_height: Real tensor of UE antenna heights in meters.
        site_height: BS antenna height in meters.
        fc_ghz: Carrier frequency in GHz.
        is_los: Boolean tensor selecting LOS rather than NLOS propagation.
        h_e: Real tensor of resolved effective environmental heights in meters,
            used to compute the LOS breakpoint distance.
        penetration_loss: Real tensor of O2I penetration losses in dB;
            use zero for outdoor UEs.

    Returns:
        Single real pathloss tensor in dB, shaped ``(numSites, numUEs)`` on
        the input device and dtype, including ``penetration_loss``. Shadow
        fading is not included; it is handled by the large-scale parameters.
    """
    bs_ue_dh = site_height - ue_height
    dist3d = torch.sqrt(dist2d**2 + bs_ue_dh**2)
    fc_term = 20.0 * math.log10(fc_ghz)
    d_bp = 4.0 * (site_height - h_e) * (ue_height - h_e) * fc_ghz * 1e9 / 3e8

    path_loss = torch.zeros_like(dist2d)
    pl_less = 28.0 + 22.0 * torch.log10(dist3d) + fc_term
    pl_greater = (
        28.0 + 40.0 * torch.log10(dist3d) + fc_term - 9.0 * torch.log10(d_bp**2 + bs_ue_dh**2)
    )
    path_loss = torch.where(is_los & (dist2d < d_bp), pl_less, path_loss)
    path_loss = torch.where(is_los & (dist2d >= d_bp), pl_greater, path_loss)

    nlos = ~is_los
    pl_nlos = 13.54 + 39.08 * torch.log10(dist3d) + fc_term - 0.6 * (ue_height - 1.5)
    path_loss = torch.where(nlos, torch.maximum(path_loss, pl_nlos), path_loss)
    return path_loss + penetration_loss


def calculate_pathloss_shadowing_uma(
    dist2d: torch.Tensor,
    is_ue_outdoor: torch.Tensor,
    ue_height: torch.Tensor,
    azim: torch.Tensor,
    elev: torch.Tensor,
    site_height: float,
    fc_ghz: float,
    num_cells: int,
    low_loss: float,
    high_loss: float,
    *,
    generator: torch.Generator | None = None,
) -> PathlossShadowing:
    """UMa pathloss + shadow fading with the per-link random draws (RNG included).

    ``dist2d`` / ``is_ue_outdoor`` / ``ue_height`` are ``(numSites, numUEs)``;
    ``azim`` / ``elev`` (``anglBsUe``) are ``(numCells, numUEs)``. ``num_cells``
    sizes the per-cell ``seeds`` / ``azDoT`` matrices. ``low_loss`` / ``high_loss``
    are the Table 7.4.3-1/2 wall losses in dB used from 6 GHz.
    """
    real_dtype = dist2d.dtype
    if not (_MIN_FREQUENCY_GHZ <= fc_ghz <= _MAX_FREQUENCY_GHZ):
        raise ValueError("UMa center frequency must be in the (0.5, 100) GHz range")

    is_ue_outdoor = is_ue_outdoor.to(torch.bool)
    num_sites, num_ue = dist2d.shape
    indoor = ~is_ue_outdoor

    def _rand(*shape: int) -> torch.Tensor:
        return torch.rand(*shape, generator=generator, dtype=real_dtype, device="cpu").to(
            dist2d.device
        )

    # Clause 7.4.3.1: one indoor distance per UE; it sets d_2D-out for the LOS probability.
    d2d_in_ue = _MAX_INDOOR_DISTANCE_M * torch.minimum(_rand(1, num_ue), _rand(1, num_ue))
    dist2d_in = torch.where(indoor, d2d_in_ue.expand(num_sites, num_ue), 0.0)
    penetration = _o2i_penetration_loss(
        indoor, dist2d_in, fc_ghz, low_loss, high_loss, generator=generator
    )

    p_los, _ = _los_probability_inline(dist2d - dist2d_in, ue_height)
    is_los = _rand(num_sites, num_ue) < p_los

    # Breakpoint effective height hE (Table 7.4.1-1 NOTE 1), with C(d2D, hUT) on the total d2D.
    _, c_fun = _los_probability_inline(dist2d, ue_height)
    inds_1m = _rand(num_sites, num_ue) < (1.0 / (1.0 + c_fun))
    n_vals = torch.floor((ue_height - 1.5 - 12.0) / 3.0) + 1.0
    n_vals = n_vals.clamp(min=0.0)
    r = torch.floor(_rand(num_sites, num_ue) * n_vals) + 1.0
    h_e_not1m = torch.where(n_vals < 1.0, torch.ones_like(ue_height), 12.0 + 3.0 * (r - 1.0))
    h_e = torch.where(inds_1m, torch.ones_like(ue_height), h_e_not1m)

    path_loss = pathloss_shadowing_core(
        dist2d, ue_height, site_height, fc_ghz, is_los, h_e, penetration
    )

    # Steps 5-9 are drawn per site, so co-sited sectors share clusters and rays.
    link_seeds = _distinct_link_seeds((num_cells + num_sites) * num_ue, generator=generator)
    seeds = link_seeds[: num_cells * num_ue].reshape(num_cells, num_ue)
    ssp_seeds = link_seeds[num_cells * num_ue :].reshape(num_sites, num_ue)
    # One horizontal UT velocity per UE in global coordinates (step 1f), shared by all its links.
    az_dot = (math.pi * (2.0 * _rand(1, num_ue) - 1.0)).repeat(num_cells, 1)

    prop = PropCondition(
        is_los=is_los,
        is_o2i=indoor,
        dist2d=dist2d,
        site_height=site_height,
        ue_height=ue_height,
        fc_ghz=fc_ghz,
        azim=azim,
        elev=elev,
        seeds=seeds,
        ssp_seeds=ssp_seeds,
        az_dot=az_dot,
    )
    return PathlossShadowing(
        path_loss=path_loss,
        penetration_loss=penetration,
        dist2d_in=dist2d_in,
        prop_condition=prop,
    )


def _distinct_link_seeds(count: int, *, generator: torch.Generator | None) -> torch.Tensor:
    """Draw ``count`` distinct link seeds below ``2**32`` as a CPU ``int64`` tensor.

    Every value a CPU generator can tell apart is distinct, so no two links of a drop
    share a random stream. Repeats are redrawn from ``generator`` until every seed is
    unique; a seed keeps its value once it is unique.
    """
    seeds = torch.randint(0, _LINK_SEED_SPACE, (count,), generator=generator, device="cpu")
    redrawn = torch.ones(count, dtype=torch.bool, device="cpu")
    while True:
        # Unique seeds sort ahead of new draws of the same value, so they keep it.
        order = torch.argsort(redrawn.to(torch.int8), stable=True)
        order = order[torch.argsort(seeds[order], stable=True)]
        repeated = torch.zeros(count, dtype=torch.bool, device="cpu")
        repeated[order[1:]] = seeds[order[1:]] == seeds[order[:-1]]
        num_repeated = int(repeated.sum())
        if num_repeated == 0:
            return seeds
        seeds[repeated] = torch.randint(
            0, _LINK_SEED_SPACE, (num_repeated,), generator=generator, device="cpu"
        )
        redrawn = repeated


def _o2i_penetration_loss(
    indoor: torch.Tensor,
    dist2d_in: torch.Tensor,
    fc_ghz: float,
    low_loss: float,
    high_loss: float,
    *,
    generator: torch.Generator | None,
) -> torch.Tensor:
    """O2I building penetration loss [dB] of every ``(site, UE)`` link (clause 7.4.3.1).

    Below 6 GHz, Table 7.4.3-3 is a 20 dB wall plus ``0.5 d_2D-in`` with a
    link-specific ``d_2D-in ~ U(0, 25)`` m and no ``sigma_P``. From 6 GHz each
    indoor UE is in a low-loss or high-loss building with equal probability, and
    its wall loss, ``0.5 d_2D-in`` and ``N(0, sigma_P^2)`` term are shared by all
    of its links (Table 7.4.3-2). Outdoor links get 0.
    """
    real_dtype, device = dist2d_in.dtype, dist2d_in.device
    num_sites, num_ue = indoor.shape

    def _draw(fn: _RandomDraw, *shape: int) -> torch.Tensor:
        return fn(*shape, generator=generator, dtype=real_dtype, device="cpu").to(device)

    if fc_ghz < _SUB6_FREQUENCY_GHZ:
        legacy_d2d_in = _MAX_INDOOR_DISTANCE_M * _draw(torch.rand, num_sites, num_ue)
        loss = _LEGACY_WALL_LOSS_DB + 0.5 * legacy_d2d_in
    else:
        low = _draw(torch.rand, 1, num_ue) < _LOW_LOSS_PROBABILITY

        def _pick(low_value: float, high_value: float) -> torch.Tensor:
            values = torch.tensor([high_value, low_value], dtype=real_dtype, device=device)
            return values[low.long()]

        wall = _pick(low_loss, high_loss)
        sigma_p = _pick(_LOW_LOSS_SIGMA_DB, _HIGH_LOSS_SIGMA_DB)
        loss = wall + 0.5 * dist2d_in + sigma_p * _draw(torch.randn, 1, num_ue)
    return torch.where(indoor, loss, torch.zeros((), dtype=real_dtype, device=device))


# --------------------------------------------------------------------------- #
# Standalone LOS probability (3GPP TR 38.901 Table 7.4.2-1).
#
# Attachment uses _los_probability_inline; these standalone helpers expose probability and draws.
# --------------------------------------------------------------------------- #


def los_probability_value(
    d2d: torch.Tensor, h_ue: torch.Tensor, scenario: str = "UMa"
) -> torch.Tensor:
    """Per-link LOS probability ``PRL`` (deterministic), vectorized over links.

    ``d2d`` and ``h_ue`` broadcast together. Distances at or below 18 m have
    probability one; greater distances use the scenario-specific formula.
    """
    d2d = d2d if torch.is_tensor(d2d) else torch.as_tensor(d2d, dtype=torch.float32, device="cpu")
    real_dtype = d2d.dtype if d2d.is_floating_point() else torch.float32
    d2d = torch.as_tensor(d2d, dtype=real_dtype, device=d2d.device)
    h_ue = torch.as_tensor(h_ue, dtype=real_dtype, device=d2d.device)
    if scenario == "UMi":
        far = 18.0 / d2d + torch.exp(-d2d / 36.0) * (1.0 - 18.0 / d2d)
        return torch.where(d2d <= _LOS_BREAKPOINT_DISTANCE_M, torch.ones_like(d2d), far)
    if scenario == "UMa":
        cht = torch.where(
            (h_ue > _HEIGHT_CORRECTION_THRESHOLD_M) & (h_ue <= _MAX_UE_HEIGHT_M),
            ((h_ue - 13.0) / 10.0) ** 1.5,
            torch.zeros_like(h_ue),
        )
        base = 18.0 / d2d + torch.exp(-d2d / 63.0) * (1.0 - 18.0 / d2d)
        corr = 1.0 + cht * (5.0 / 4.0) * (d2d / 100.0) ** 3 * torch.exp(-d2d / 150.0)
        far = base * corr
        return torch.where(
            d2d <= _LOS_BREAKPOINT_DISTANCE_M, torch.ones_like(d2d), far * torch.ones_like(h_ue)
        )
    raise NotImplementedError(f"LOS_probability scenario {scenario!r} not supported")


def los_probability(
    d2d: torch.Tensor,
    h_ue: torch.Tensor,
    scenario: str = "UMa",
    *,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample LOS state using the 3GPP distance-dependent probability.

    Args:
        d2d: Two-dimensional link distances in meters; integer distances are
            promoted to float32, while floating inputs retain their precision.
        h_ue: UE heights in meters, broadcastable with the distance tensor.
        scenario: ``"UMa"`` or ``"UMi"`` propagation model.
        generator: Optional CPU generator for reproducible LOS draws.

    Returns:
        Boolean LOS states with the broadcast input shape, on the distance
        tensor's device. Random draws use the probability's floating dtype.

    Raises:
        NotImplementedError: The scenario is unsupported.
    """
    p = los_probability_value(d2d, h_ue, scenario)
    return torch.rand(p.shape, generator=generator, dtype=p.dtype, device="cpu").to(p.device) < p
