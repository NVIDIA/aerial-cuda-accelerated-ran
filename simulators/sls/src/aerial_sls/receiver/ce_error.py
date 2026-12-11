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

"""Channel-estimation error model — stub.

When ``Params.include_ce_error_model == 1`` the receiver applies a
Gaussian perturbation to the beamformed channel ``bfHUe`` before computing the
MMSE-IRC SINR. The perturbation variance is looked up from an
NMSE-vs-SINR table (SRS: from Zhen Hu; CSI-RS: from the DMRS paper).

This is gated by ``include_ce_error_model`` on ``SimParams`` (default 0),
bound from ``Phy.ce_error_model``.
Implementing the full model requires the NMSE tables to be added to
``PhyParams`` / ``SimParams``; the DL receiver's ``_apply_bf_granularity``
also needs extending to ``numBFSamples > 1``.
"""

from __future__ import annotations

import torch

from ..shared.rng import draw_device

__all__ = ["apply_ce_error"]


def apply_ce_error(
    bf_h: torch.Tensor,
    nmse_vs_sinr: torch.Tensor,
    r_cov: torch.Tensor,
    *,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Apply NMSE-based Gaussian channel estimation error to beamformed channel.

    Args:
        bf_h: beamformed channel ``(num_rx, num_layers, num_sc)`` complex.
        nmse_vs_sinr: ``(2, N)`` table: row 0 = SNR [dB], row 1 = NMSE [dB].
        r_cov: interference + noise covariance ``(num_rx, num_rx, num_sc)`` complex.
        generator: optional RNG.

    Returns:
        Perturbed ``bf_h`` of the same shape.
    """
    num_rx, num_layers, num_sc = bf_h.shape

    # Per-subcarrier SINR from beamformed channel power vs noise covariance.
    sig_power = (bf_h.abs() ** 2).sum(dim=(0, 1))  # (num_sc,)
    noise_power = r_cov.diagonal(dim1=0, dim2=1).real.sum(dim=-1)  # (num_sc,)
    sinr_db = 10.0 * (sig_power / noise_power.clamp(min=1e-20)).log10()  # (num_sc,)

    # Linear interpolation of NMSE table via torch.searchsorted.
    snr_axis = nmse_vs_sinr[0]
    nmse_axis = nmse_vs_sinr[1]
    sinr_clamped = sinr_db.clamp(snr_axis[0].item(), snr_axis[-1].item())
    idx = torch.searchsorted(snr_axis.contiguous(), sinr_clamped.contiguous()).clamp(
        1, len(snr_axis) - 1
    )
    x0, x1 = snr_axis[idx - 1], snr_axis[idx]
    y0, y1 = nmse_axis[idx - 1], nmse_axis[idx]
    t = (sinr_clamped - x0) / (x1 - x0).clamp(min=1e-10)
    nmse_lin = 10.0 ** ((y0 + t * (y1 - y0)) / 10.0)  # (num_sc,)

    # Noise std per subcarrier; each complex component gets σ/√2.
    ch_var = sig_power / (num_rx * num_layers)
    noise_std = (nmse_lin * ch_var).clamp(min=0.0).sqrt() / (2.0**0.5)  # (num_sc,)

    # Draw with the generator, then move the noise to the channel device.
    shape = (num_rx, num_layers, num_sc)
    noise_r = torch.randn(
        *shape, dtype=bf_h.real.dtype, generator=generator, device=draw_device(generator)
    )
    noise_i = torch.randn(
        *shape, dtype=bf_h.real.dtype, generator=generator, device=draw_device(generator)
    )
    noise = (noise_r + 1j * noise_i).to(device=bf_h.device, dtype=bf_h.dtype)
    noise = noise * noise_std.unsqueeze(0).unsqueeze(0)

    return bf_h + noise
