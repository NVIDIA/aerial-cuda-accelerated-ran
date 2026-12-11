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

"""Two-stage FP32 unfolded-WMMSE inference on channels in the noise = 1 convention.

``scale_channel_to_snr`` puts an SRS-scale channel on that convention the same
way the CUDA runtime's input SNR rescale does.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from types import ModuleType

import torch

from . import solver, utils
from .bundle import ModelBundle, build_network, read_bundle

SNR_LIMITS_DB = (-10.0, 40.0)
ADAPTIVE_RZF = "adaptive"


def scale_channel_to_snr(
    channel: torch.Tensor, snr_db: torch.Tensor, ranks: Sequence[int]
) -> torch.Tensor:
    """Rescale each UE's columns to mean |h|^2 = 10^(snr_db / 10) per element.

    Mirrors the runtime's ``scaleChannelToSnrKernel``: one gain per batch entry
    and UE, from the SNR saturated to ``SNR_LIMITS_DB``; a UE whose columns
    carry no energy is left unchanged.

    Args:
        channel: UE-major channel ``[batch, antennas, sum(ranks)]``.
        snr_db: Per-UE SNR in dB, ``[batch, len(ranks)]``.
        ranks: Layers of each UE, in column order.

    Returns:
        The rescaled channel, same shape and dtype; the input is not modified.
    """
    snr = snr_db.to(device=channel.device, dtype=torch.float32).clamp(*SNR_LIMITS_DB)
    gains = []
    start = 0
    for ue, rank in enumerate(ranks):
        columns = channel[..., start : start + rank]
        energy = columns.abs().square().sum(dim=(-2, -1))
        target = torch.pow(10.0, snr[:, ue] / 10.0) * (channel.shape[-2] * rank)
        gain = torch.where(
            energy > 1.0e-30,
            torch.sqrt(target / energy.clamp_min(1.0e-30)),
            torch.ones_like(energy),
        )
        gains.append(gain[:, None].expand(-1, rank))
        start += rank
    return channel * torch.cat(gains, dim=-1)[:, None, :].to(channel.real.dtype)


def _initial_rzf(
    solver: ModuleType, channel: torch.Tensor, streams: int, lambda_c: float | str
) -> torch.Tensor:
    """Initial rZF with the fixed ``lam = c * K`` or the adaptive v3.6.2 form."""
    if lambda_c != ADAPTIVE_RZF:
        return solver.compute_rzf_torch(channel, streams, lambda_c=float(lambda_c))
    # Match CUDA's Frobenius energy guard. The factor differs per entry, and
    # the solver accepts one factor for its batch.
    denominator = channel[:, :, :streams].abs().square().sum(dim=(-2, -1)) + 1e-10
    return torch.cat(
        [
            solver.compute_rzf_torch(
                channel[index : index + 1],
                streams,
                lambda_c=0.5 / float(denominator[index]),
            )
            for index in range(channel.shape[0])
        ]
    )


@torch.no_grad()
def infer_precoder(
    network: torch.nn.Module,
    solver: ModuleType,
    utils: ModuleType,
    channel: torch.Tensor,
    snr: torch.Tensor,
    layout: utils.BatchConfig,
) -> torch.Tensor:
    """Reference schedule; SNR conditions the network and never rescales H."""
    current = _initial_rzf(solver, channel, layout.K, network.rzf_lambda_c)
    current = solver.quantize_complex_fp16(current)
    s, t = solver.wmmse_aux_torch_fast(channel, current, 1.0, layout)
    normalized, _ = utils.frobenius_normalize_c(channel)
    energy = channel.abs().square().sum(dim=(-2, -1)).unsqueeze(-1) / 64.0
    for stage in range(2):
        v_normalized, _ = utils.frobenius_normalize_c(current)
        s_pred, t_pred, mu = network(normalized, v_normalized, snr, s, t, layout)
        current = network.physics(channel, s_pred, t_pred, mu * energy + 1.0, layout)
        if stage == 0:
            s, t = solver.wmmse_aux_torch_fast(channel, current, 1.0, layout)
    return current


class MlBfwEstimator:
    """One prepared network on an explicitly resolved CPU or CUDA device."""

    def __init__(
        self,
        model: ModelBundle | str | Path | None = None,
        *,
        device: str | torch.device = "cpu",
    ) -> None:
        from aerial_lls.runtime.numerical_policy import active_optimization_backend

        if active_optimization_backend() == "graph":
            raise ValueError("ML-BFW FP32 reference requires eager/prepared execution")
        self.bundle = model if isinstance(model, ModelBundle) else read_bundle(model)
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.network = build_network(self.bundle, self.device)
        self._layouts = {}

    def prepare(self, ranks: Sequence[int]) -> utils.BatchConfig:
        ranks = tuple(ranks)
        if ranks not in self._layouts:
            self._layouts[ranks] = utils.BatchConfig.from_ranks(len(ranks), list(ranks))
        return self._layouts[ranks]

    @torch.no_grad()
    def predict(
        self,
        channel: torch.Tensor,
        snr_db: torch.Tensor | Sequence[float],
        ranks: Sequence[int],
    ) -> torch.Tensor:
        ranks = tuple(ranks)
        if not ranks or len(ranks) > 16 or any(r < 1 or r > 4 for r in ranks):
            raise ValueError("ML-BFW requires 1..16 UEs with ranks 1..4")
        if sum(ranks) > 32:
            raise ValueError("ML-BFW supports at most 32 active streams")
        if channel.ndim != 3 or channel.shape[1:] != (64, sum(ranks)):
            raise ValueError("ML-BFW channel must have shape [batch, 64, sum(ranks)]")
        snr = torch.as_tensor(snr_db, dtype=torch.float32, device=self.device)
        if snr.ndim == 1:
            snr = snr.expand(channel.shape[0], -1)
        if tuple(snr.shape) != (channel.shape[0], len(ranks)):
            raise ValueError("ML-BFW needs one SNR per batch entry and UE")
        if not torch.isfinite(snr).all():
            raise ValueError("ML-BFW conditioning SNR must be finite")
        # Out-of-place conversion/clamping preserves the caller's SRS and SNR.
        h = channel.to(device=self.device, dtype=torch.complex64)
        result = infer_precoder(
            self.network,
            solver,
            utils,
            h,
            snr.clamp(*SNR_LIMITS_DB),
            self.prepare(ranks),
        )
        if not torch.isfinite(result).all():
            raise RuntimeError("ML-BFW produced non-finite coefficients")
        return result
