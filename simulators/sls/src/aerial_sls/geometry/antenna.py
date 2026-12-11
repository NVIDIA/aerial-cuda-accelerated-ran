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

"""Antenna-array runtime configuration.

Leaf module: imports nothing from ``config`` so the aggregate ``SimParams`` can
import this without a cycle. Channel/codebook code consumes the element-pattern
fields; geometry uses ``boresight_deg``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

__all__ = ["BS_BORESIGHTS_DEG", "AntennaArray", "bs_from_scene", "ue_from_scene"]

# Standardized antenna constants (match the build_params antenna construction):
# BS spacing/downtilt/polarization (the in-scope DL defaults).
_BS_VERTICAL_SPACING = 0.5
_BS_DOWNTILT_DEG = 6.0
_BS_POLARIZATION = "cross"
BS_BORESIGHTS_DEG = (30.0, 150.0, 270.0)
# NOTE: the current build leaves the UE array at the AntennaArray default
# ("cross") — the TR 38.901 "VH" UE comment is not reflected in the value, and
# this refactor preserves the existing behavior bit-for-bit.
_PLZ_UE = (0.0, 90.0)


@dataclass
class AntennaArray:
    """One antenna-array configuration.

    A single uniform planar array panel (``Mg = Ng = 1``); the element geometry
    is therefore fully described by ``M`` rows × ``N`` columns × ``P``
    polarizations. The per-element radiation pattern follows the 3GPP TR 38.901
    single-element model (Table 7.3-1).

    Args:
        boresight_deg: Sector boresight azimuths in degrees; empty for a UE array.
        tilt_deg: Mechanical downtilt from the horizon in degrees, or ``None``
            for a UE array.
        vert_beamwidth_deg: Vertical element-pattern 3 dB beamwidth in degrees.
        vert_sla_db: Vertical sidelobe attenuation in dB.
        horz_beamwidth_deg: Horizontal element-pattern 3 dB beamwidth in degrees.
        horz_atten_max: Maximum horizontal attenuation in dB.
        gain_db: Single-element antenna gain in dBi.
        num_m: Number of vertical element rows.
        num_n: Number of horizontal element columns.
        num_p: Number of polarizations per element position.
        sp_h: Horizontal element spacing in carrier wavelengths.
        sp_v: Vertical element spacing in carrier wavelengths.
        plz_ue: Pair of UE polarization slant angles in degrees.
        subarray_v: Vertical elements per TXRU, or ``None`` when not specified.
        subarray_h: Horizontal elements per TXRU, or ``None`` when not specified.
        polarization_type: Dual-polarization convention: ``"cross"`` for
            ±45 degrees or ``"VH"`` for 0/90 degrees. Defaults to ``"cross"``.
    """

    boresight_deg: tuple[float, ...]
    """Sector boresight azimuths [deg] (``boresight_deg``, the boresight of each
    cell); BS ``(30, 150, 270)`` for the three sectors, empty ``()`` at the
    UE (omnidirectional)."""
    tilt_deg: float | None
    """Mechanical downtilt from the horizon [deg] (``tilt_deg``); ``downtilt_deg``
    at the BS, ``None`` at the UE. Add 90° for a zenith-referenced calculation."""
    vert_beamwidth_deg: float
    """Vertical 3 dB beamwidth [deg] (``Vert.BeamWidth_deg``, the vertical
    beamwidth); BS ``65``, UE ``360`` (omnidirectional in elevation)."""
    vert_sla_db: float
    """Vertical sidelobe attenuation ``SLA_v`` [dB] (``Vert.sla_dB``, the
    sidelobe ratio); BS ``30``, UE ``60``."""
    horz_beamwidth_deg: float
    """Horizontal 3 dB beamwidth [deg] (``Horz.BeamWidth_deg``, the horizontal
    beamwidth); BS ``65``, UE ``360`` (omnidirectional in azimuth)."""
    horz_atten_max: float
    """Maximum horizontal attenuation / front-to-back ratio ``A_max`` [dB]
    (``Horz.Atten_max``, the front-to-back ratio); BS ``30``, UE ``60``."""
    gain_db: float
    """Single-element antenna gain [dBi] (``gain_dB``); BS ``8``, UE ``0`` (the
    UE element gain is set to ``0`` despite the "8 dBi" label in the config)."""
    num_m: int
    """Number of element rows ``M`` (vertical) (``numM``)."""
    num_n: int
    """Number of element columns ``N`` (horizontal) (``numN``)."""
    num_p: int
    """Number of polarizations ``P`` (``numP`` = ``2`` for cross/slant-pol)."""
    sp_h: float
    """Horizontal element spacing [wavelengths] (``spH``; typically ``0.5``)."""
    sp_v: float
    """Vertical element spacing [wavelengths] (``spV``; typically ``0.8``, but
    ``spacingVertBS`` defaults to ``0.5``)."""
    plz_ue: tuple[float, float]
    """Polarization slant angles [deg] (``plzUE`` = ``(0, 90)``)."""
    subarray_v: int | None = None
    """Vertical elements per TXRU; BS only, ``None`` at the UE."""
    subarray_h: int | None = None
    """Horizontal elements per TXRU; BS only, ``None`` at the UE."""
    polarization_type: str = "cross"
    """Polarization type for dual-pol arrays (``"cross"`` for ±45°, ``"VH"`` for
    0°/90°); used by the native pmat. BS default is ``"cross"`` (TR 38.901
    typical); UE uses ``"VH"``."""


class _AntennaScene(Protocol):
    @property
    def bs_ant(self) -> tuple[int, int]: ...

    @property
    def ue_ant(self) -> tuple[int, int]: ...


def bs_from_scene(scene: _AntennaScene) -> AntennaArray:
    """BS :class:`AntennaArray` from a :class:`Scene` (rows -> M, cols -> N).

    Mirrors the ``antenna_bs`` construction in ``build_params``: three-sector
    boresight, ``6°`` downtilt, ``65°`` beamwidths, cross-polarization, ``P = 2``.
    ``subarray_v`` is left ``None`` (the sub-array shape is derived elsewhere).
    """
    return AntennaArray(
        boresight_deg=BS_BORESIGHTS_DEG,
        tilt_deg=_BS_DOWNTILT_DEG,
        vert_beamwidth_deg=65.0,
        vert_sla_db=30.0,
        horz_beamwidth_deg=65.0,
        horz_atten_max=30.0,
        gain_db=8.0,
        num_m=scene.bs_ant[0],
        num_n=scene.bs_ant[1],
        num_p=2,
        sp_h=0.5,
        sp_v=_BS_VERTICAL_SPACING,
        plz_ue=_PLZ_UE,
        polarization_type=_BS_POLARIZATION,
    )


def ue_from_scene(scene: _AntennaScene) -> AntennaArray:
    """UE :class:`AntennaArray` from a :class:`Scene` (rows -> M, cols -> N).

    Mirrors the ``antenna_ue`` construction in ``build_params``:
    omnidirectional element pattern, ``0 dBi`` gain, ``P = 2``.
    """
    return AntennaArray(
        boresight_deg=(),
        tilt_deg=None,
        vert_beamwidth_deg=360.0,
        vert_sla_db=60.0,
        horz_beamwidth_deg=360.0,
        horz_atten_max=60.0,
        gain_db=0.0,
        num_m=scene.ue_ant[0],
        num_n=scene.ue_ant[1],
        num_p=2,
        sp_h=0.5,
        sp_v=_BS_VERTICAL_SPACING,
        plz_ue=_PLZ_UE,
        # polarization_type omitted -> AntennaArray default "cross" (matches current build)
    )
