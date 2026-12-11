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

"""UMa terrestrial tables shared by independent sampling and synthesis.

Values follow the reference's Table 7.5-6 and its rounded square roots. The
rounded factors are intentional: recomputing a Cholesky decomposition changes
the reference's population correlations. The default is TR 38.901 Rel-19;
Rel-18 is an explicit compatibility option for older calibrated wheel builds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# Variable order: SF,K,DS,ASD,ASA,ZSD,ZSA for LOS; omit K otherwise.
SQRT_CORR_UMA_LOS = (
    (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (-0.4, -0.4, 0.8246, 0.0, 0.0, 0.0, 0.0),
    (-0.5, 0.0, 0.2425, 0.8314, 0.0, 0.0, 0.0),
    (-0.5, -0.2, 0.6306, -0.4847, 0.2783, 0.0, 0.0),
    (0.0, 0.0, -0.2425, 0.6722, 0.6422, 0.2774, 0.0),
    (-0.8, 0.0, -0.3881, -0.3679, 0.2385, 0.0, 0.1309),
)
SQRT_CORR_UMA_NLOS = (
    (1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (-0.4, 0.9165, 0.0, 0.0, 0.0, 0.0),
    (-0.6, 0.1746, 0.7807, 0.0, 0.0, 0.0),
    (0.0, 0.6547, 0.3660, 0.6614, 0.0, 0.0),
    (0.0, -0.5455, 0.7624, 0.1181, 0.3273, 0.0),
    (-0.4, -0.1746, -0.3965, 0.3921, 0.4910, 0.5074),
)
SQRT_CORR_UMA_O2I = (
    (1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (-0.5, 0.8660, 0.0, 0.0, 0.0, 0.0),
    (0.2, 0.5774, 0.7916, 0.0, 0.0, 0.0),
    (0.0, 0.4619, -0.3369, 0.8205, 0.0, 0.0),
    (0.0, -0.6928, 0.2526, 0.4937, 0.4609, 0.0),
    (0.0, -0.2309, 0.1684, 0.8086, -0.2208, 0.4645),
)
RAY_OFFSETS = (
    0.0447,
    -0.0447,
    0.1413,
    -0.1413,
    0.2492,
    -0.2492,
    0.3715,
    -0.3715,
    0.5129,
    -0.5129,
    0.6797,
    -0.6797,
    0.8844,
    -0.8844,
    1.1481,
    -1.1481,
    1.5195,
    -1.5195,
    2.1551,
    -2.1551,
)
SUBCLUSTER_RAYS = (
    (0, 1, 2, 3, 4, 5, 6, 7, 18, 19),
    (8, 9, 10, 11, 16, 17),
    (12, 13, 14, 15),
)


@dataclass(frozen=True)
class UmaParameters:
    """One Table 7.5-6 column (log spreads in seconds/degrees)."""

    mu_ds: float
    sigma_ds: float
    mu_asd: float
    sigma_asd: float
    mu_asa: float
    sigma_asa: float
    mu_zsa: float
    sigma_zsa: float
    sf_std: float
    n_clusters: int
    r_tau: float
    xi: float
    mu_xpr: float
    sigma_xpr: float
    c_asd: float
    c_asa: float
    c_zsa: float
    c_ds_ns: float
    c_phi: float
    c_theta: float
    sqrt_correlation: tuple[tuple[float, ...], ...]


def uma_parameters(
    carrier_frequency_hz: float,
    *,
    outdoor: bool,
    los: bool,
    parameter_version: str = "rel19",
    optional_nlos_pathloss: bool = False,
) -> UmaParameters:
    """Select the reference UMa column, with the 6 GHz LSP frequency floor.

    Args:
        carrier_frequency_hz: Carrier frequency in Hz; LSP frequency formulas
            use a floor of 6 GHz.
        outdoor: Whether the link is outdoors; False selects O2I parameters.
        los: Whether an outdoor link has line of sight. Ignored for O2I.
        parameter_version: UMa table version, "rel18" or "rel19".
        optional_nlos_pathloss: Whether the optional NLOS pathloss policy is
            selected; this also selects its shadow-fading standard deviation.

    Returns:
        Scalar UMa spread, cluster and ray parameters plus the correlation
        square-root table. Logarithmic delay-spread formulas use seconds,
        angular spreads use degrees, and c_ds_ns is in nanoseconds. The
        returned Python values are independent of Torch device and precision.
    """
    if parameter_version not in ("rel18", "rel19"):
        raise ValueError("parameter_version must be rel18 or rel19")
    lgfc = math.log10(max(6.0, carrier_frequency_hz / 1e9))
    old = parameter_version == "rel18"
    c_ds = max(0.25, 6.5622 - 3.4084 * lgfc)
    if not outdoor:
        return _o2i_parameters(old)
    if los:
        return _los_parameters(lgfc, old, c_ds)
    return _nlos_parameters(lgfc, old, c_ds, optional_nlos_pathloss)


def _o2i_parameters(old: bool) -> UmaParameters:
    return UmaParameters(
        -6.62,
        0.32,
        1.25 if old else 0.58,
        0.42 if old else 0.7,
        1.76,
        0.16,
        1.01,
        0.43,
        7.0,
        12,
        2.2,
        4.0,
        9.0,
        5.0,
        5.0 if old else 1.8,
        8.0,
        3.0,
        11.0,
        1.146,
        1.104,
        SQRT_CORR_UMA_O2I,
    )


def _los_parameters(lgfc: float, old: bool, c_ds: float) -> UmaParameters:
    return UmaParameters(
        -6.955 - 0.0963 * lgfc if old else -7.067 - 0.0794 * lgfc,
        0.66 if old else 0.57 + 0.026 * lgfc,
        1.06 + 0.1114 * lgfc if old else 0.92,
        0.28 if old else 0.31,
        1.81 if old else 1.76,
        0.2 if old else 0.19,
        0.95 if old else 0.96,
        0.16 if old else 0.15,
        4.0,
        12,
        2.5,
        3.0,
        8.0,
        4.0,
        5.0 if old else 3.58,
        11.0,
        7.0,
        c_ds,
        1.146,
        1.104,
        SQRT_CORR_UMA_LOS,
    )


def _nlos_parameters(
    lgfc: float, old: bool, c_ds: float, optional_nlos_pathloss: bool
) -> UmaParameters:
    return UmaParameters(
        -6.28 - 0.204 * lgfc if old else -6.47 - 0.134 * lgfc,
        0.39,
        1.5 - 0.1144 * lgfc if old else 1.09,
        0.28 if old else 0.44,
        2.08 - 0.27 * lgfc if old else 2.04 - 0.25 * lgfc,
        0.11 if old else 0.17 - 0.03 * lgfc,
        1.512 - 0.3236 * lgfc if old else 1.445 - 0.2856 * lgfc,
        0.16 if old else 0.17,
        7.8 if optional_nlos_pathloss else 6.0,
        20,
        2.3,
        3.0,
        7.0,
        3.0,
        2.0 if old else 1.8,
        15.0,
        7.0,
        c_ds,
        1.289,
        1.178,
        SQRT_CORR_UMA_NLOS,
    )
