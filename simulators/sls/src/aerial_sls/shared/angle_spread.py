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

"""3GPP TR 38.901 angle-spread scaling constants ``C_phi`` / ``C_theta``.

These are the ratio of the maximum ray angular offset to the cluster rms angular
spread used when generating per-cluster departure/arrival angles
(Tables 7.5-2 / 7.5-4).

They are genuinely **cross-cutting**: both the small-scale-parameter draw
(:mod:`aerial_sls.channel.native.ssp`) and the channel-model antenna helpers
(:mod:`aerial_sls.channel.native.antenna`) need them. Both modules re-export
``c_phi`` / ``c_theta`` from here, which keeps one source of truth.

The number of clusters ``n_cl`` selects the NLOS constant from the table
(unknown ``n_cl`` falls back to ``1.0``); for LOS links it is multiplied by a
Ricean-K correction polynomial.

.. note::
   The 3GPP LOS correction polynomial expects the K-factor in dB.
   Callers convert linear K before passing it to these helpers.
"""

from __future__ import annotations

from typing import overload

import torch

__all__ = ["c_phi", "c_theta"]

# Table 7.5-2: ratio of max ray azimuth offset C_NLOS, keyed by cluster count.
_C_PHI_NLOS: dict[int, float] = {
    4: 0.779,
    5: 0.860,
    8: 1.018,
    10: 1.090,
    11: 1.123,
    12: 1.146,
    14: 1.190,
    15: 1.211,
    16: 1.226,
    19: 1.273,
    20: 1.289,
}
# Table 7.5-4: ratio of max ray zenith offset C_NLOS, keyed by cluster count.
_C_THETA_NLOS: dict[int, float] = {
    8: 0.889,
    10: 0.957,
    11: 1.031,
    12: 1.104,
    15: 1.1088,
    19: 1.184,
    20: 1.178,
}


@overload
def c_phi(n_cl: int, k: float, los: int) -> float: ...


@overload
def c_phi(n_cl: int, k: torch.Tensor, los: int) -> float | torch.Tensor: ...


def c_phi(n_cl: int, k: float | torch.Tensor, los: int) -> float | torch.Tensor:
    """Azimuth-spread scaling constant ``C_phi``.

    Args:
        n_cl: number of clusters (selects ``C_NLOS`` from Table 7.5-2; unknown
            counts fall back to ``1.0``).
        k: Ricean K-factor used in the LOS ``alpha`` polynomial. A Python float
            yields a float; a tensor yields an element-wise tensor.
        los: ``1`` for LOS (apply the K correction), else ``0`` (``alpha = 1``).

    Returns:
        ``C_NLOS(n_cl) * alpha`` as a float (scalar ``k``) or tensor (tensor ``k``).
    """
    alpha = 1.1035 - 0.028 * k - 0.002 * k**2 + 0.0001 * k**3 if los == 1 else 1.0
    return _C_PHI_NLOS.get(int(n_cl), 1.0) * alpha


@overload
def c_theta(n_cl: int, k: float, los: int) -> float: ...


@overload
def c_theta(n_cl: int, k: torch.Tensor, los: int) -> float | torch.Tensor: ...


def c_theta(n_cl: int, k: float | torch.Tensor, los: int) -> float | torch.Tensor:
    """Zenith-spread scaling constant ``C_theta``.

    Same structure as :func:`c_phi` with the Table 7.5-4 zenith constants and
    the zenith ``alpha`` polynomial.
    """
    alpha = 1.3086 + 0.0339 * k - 0.0077 * k**2 + 0.0002 * k**3 if los == 1 else 1.0
    return _C_THETA_NLOS.get(int(n_cl), 1.0) * alpha
