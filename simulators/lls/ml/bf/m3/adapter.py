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

"""Prepare channel gathers and restore the caller's BFW coefficient layout."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import torch

from aerial_lls.bfw.config import BfwCaseConfig, BfwGroupConfig

from .estimator import ADAPTIVE_RZF, MlBfwEstimator, scale_channel_to_snr
from .inputs import group_layout, validate_ml_bfw_inputs


def _checked_normalization_scale(scale: torch.Tensor) -> torch.Tensor:
    if not bool((torch.isfinite(scale) & (scale > 0)).all()):
        raise RuntimeError("ML-BFW power normalization requires finite, positive norms")
    return scale


def _require_finite_precoder(weights: torch.Tensor) -> torch.Tensor:
    if not bool(torch.isfinite(weights).all()):
        raise RuntimeError("ML-BFW produced non-finite precoder coefficients")
    return weights


def normalize_precoder(weights: torch.Tensor, algorithm: int) -> torch.Tensor:
    """Existing BFW power normalization, rejecting undefined normalization."""
    if algorithm == 0:
        scale = torch.linalg.vector_norm(weights, dim=(-2, -1), keepdim=True)
    elif algorithm == 1:
        scale = torch.linalg.vector_norm(weights, dim=1, keepdim=True)
    else:
        raise ValueError("unsupported BFW power-normalization algorithm")
    weights = weights / _checked_normalization_scale(scale)
    if algorithm == 1:
        maximum = weights.abs().square().sum(-1).amax(-1).sqrt()
        weights = weights / _checked_normalization_scale(maximum)[:, None, None]
    return _require_finite_precoder(weights)


class EstimatorModel:
    """Caller-owned, reusable PyTorch model exposing plain bound callables.

    The defaults follow the CUDA runtime's defaults: the SRS channel is rescaled
    to its target SNR (``ACAR_ML_BFW_INPUT_SNR_SCALE``) and the initial rZF uses
    the bundle's fixed regularizer (``ACAR_ML_BFW_RZF_LAMBDA_C``).

    Args:
        model: Bundle name or path; the packaged bundle when omitted.
        device: Torch device of the network.
        input_snr_scale: Rescale each UE's channel to its saturated target SNR
            before the model, as the runtime does by default.
        rzf_lambda_c: Fixed rZF factor ``c`` (``lam = c * K``), ``"adaptive"``
            for the v3.6.2 form, or ``None`` for the bundle's value.

    Raises:
        ValueError: The factor is not finite and positive, or the adaptive form
            is combined with the input SNR rescale.
    """

    def __init__(
        self,
        model: str | Path | None = None,
        *,
        device: str | torch.device = "cpu",
        input_snr_scale: bool = True,
        rzf_lambda_c: float | str | None = None,
    ) -> None:
        self.estimator = MlBfwEstimator(model, device=device)
        self.input_snr_scale = input_snr_scale
        network = self.estimator.network
        regularizer = network.rzf_lambda_c if rzf_lambda_c is None else rzf_lambda_c
        if regularizer == ADAPTIVE_RZF:
            if input_snr_scale:
                raise ValueError(
                    "the adaptive rZF regularizer requires input_snr_scale=False"
                )
        else:
            regularizer = float(regularizer)
            if not 0.0 < regularizer < float("inf"):
                raise ValueError("rzf_lambda_c must be finite and strictly positive")
        network.rzf_lambda_c = regularizer

    @property
    def input_settings(self) -> dict:
        """Input convention and regularizer, for the generation record."""
        return {
            "input_snr_scale": self.input_snr_scale,
            "rzf_lambda_c": self.estimator.network.rzf_lambda_c,
        }

    def estimate(
        self,
        channel: torch.Tensor,
        *,
        config: BfwCaseConfig,
        group: BfwGroupConfig | SimpleNamespace,
    ) -> torch.Tensor:
        validate_ml_bfw_inputs((group,), config.estimate_buffers)
        if any(
            not -64 <= value <= 63 or value % 0.5 != 0 for value in group.target_snr_db
        ):
            raise ValueError(
                "ML-BFW TV target SNR must be in [-64, 63] dB on the 0.5 dB FAPI grid; change the TV configuration"
            )
        _, ranks, order = group_layout(group)
        packed = channel[..., list(order)]
        if self.input_snr_scale:
            snr = torch.as_tensor(group.target_snr_db, dtype=torch.float32)
            packed = scale_channel_to_snr(
                packed, snr.expand(packed.shape[0], -1), ranks
            )
        output = self.estimator.predict(packed, group.target_snr_db, ranks)
        restore = [order.index(i) for i in range(len(order))]
        output = output[..., restore]
        normalized = normalize_precoder(output, config.power_normalization_algorithm)
        return normalized.permute(1, 2, 0).to(
            dtype=channel.dtype, device=channel.device
        )
