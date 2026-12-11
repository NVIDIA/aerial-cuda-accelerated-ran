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

"""Estimate per-layer downlink SINR at the gNB for scheduling.

The UE reports its chosen rank (number of layers) and one wideband CQI.
In this simulator, the CQI is one SINR value summarizing the reported
layers across the full bandwidth. SINR values are expressed as linear power ratios.

The gNB combines this report with singular values from its uplink SRS
measurements, using TDD channel reciprocity. The model assumes that the
relative downlink layer strengths follow the squared singular values.

`per_layer_sinr` accounts for the power sharing used in the reported rank
and estimates each layer's SINR before power is divided between layers.
The scheduler uses these estimates to construct the effective channel for RZF,
which shares the total transmit power across the layers being scheduled.

`rank_adjusted_sinr` estimates the CQI for a requested number of layers,
with the same total transmit power shared equally between those layers.
It is currently used only by validation tests.

These estimates are approximate because the UE reports one CQI value
for all reported layers. That value does not show how interference or
the selected beams affect each layer separately. Matching the reported CQI
therefore does not guarantee accurate MCS or TBS predictions; see the
scheduler guide for the model's assumptions and limitations.
"""

from __future__ import annotations

import torch

__all__ = ["per_layer_sinr", "rank_adjusted_sinr"]


def _layer_index(power: torch.Tensor) -> torch.Tensor:
    """Layer numbers shaped to broadcast against ``power``'s trailing axes."""
    layers = torch.arange(power.shape[0], device=power.device)
    return layers.reshape(-1, *([1] * (power.ndim - 1)))


def _geometric_mean(power: torch.Tensor, rank: torch.Tensor | int) -> torch.Tensor:
    """Geometric mean of each column's leading ``rank`` entries.

    Args:
        power: ``(layer, ...)`` nonnegative values.
        rank: Integer-valued count of leading layers to include, broadcastable against
            ``power``'s trailing axes so ranks may vary per UE.

    Returns:
        ``power`` without its layer axis.
    """
    included = _layer_index(power) < rank
    kept = torch.where(included, power, torch.ones_like(power))
    return (kept.log().sum(dim=0) / rank).exp()


def _validate_rank(rank: torch.Tensor | int, max_rank: int, name: str) -> None:
    """Require non-boolean integer values within the available layer count."""
    as_tensor = torch.as_tensor(
        rank, device="cpu" if not isinstance(rank, torch.Tensor) else rank.device
    )
    if (
        as_tensor.dtype == torch.bool
        or as_tensor.is_complex()
        or (isinstance(rank, float) and not rank.is_integer())
        or (
            as_tensor.is_floating_point()
            and not bool((torch.isfinite(as_tensor) & (as_tensor == as_tensor.round())).all())
        )
    ):
        raise ValueError(f"{name} must contain finite, non-boolean integer values, got {rank}")
    if bool(as_tensor.min() < 1) or bool(as_tensor.max() > max_rank):
        raise ValueError(f"{name} must be in [1, {max_rank}], got {rank}")


def _layer_power(singular_values: torch.Tensor) -> torch.Tensor:
    """Squared singular values relative to the strongest mode."""
    if not bool(torch.isfinite(singular_values).all()) or bool((singular_values < 0).any()):
        raise ValueError("singular values must be nonnegative and finite")
    scale = singular_values.amax(dim=0, keepdim=True)
    # Common channel attenuation cancels from the CQI ratio.
    return (singular_values / torch.where(scale > 0, scale, 1.0)).square()


def per_layer_sinr(
    reported_sinr: torch.Tensor,
    singular_values: torch.Tensor,
    reported_rank: torch.Tensor | int,
) -> torch.Tensor:
    """Infer full-power layer gains using ``r * CQI * sigma_l**2 / GM_r(sigma**2)``.

    Args:
        reported_sinr: Nonnegative, finite linear CSI-RS SINR, one value for the whole
            report, shaped to broadcast against ``singular_values``' trailing axes.
        singular_values: ``(layer, ...)`` singular values of the measured channel,
            filled for every layer the channel has rather than to the reported rank.
        reported_rank: Number of layers that CQI was reported for. Values must be
            finite, real, non-boolean integers; floating-point storage is allowed.

    Returns:
        ``singular_values``' shape, containing gains before transmit power is
        divided among scheduled layers. Zero modes have zero gain; if the
        reported rank has a zero geometric mean, every gain is zero because
        that allocation cannot supply the normalization reference.
    """
    _validate_rank(reported_rank, singular_values.shape[0], "reported_rank")
    if not bool(torch.isfinite(reported_sinr).all()) or bool((reported_sinr < 0).any()):
        raise ValueError("reported SINR must be nonnegative and finite")
    power = _layer_power(singular_values)
    reference = _geometric_mean(power, reported_rank)
    usable = reference > 0
    gains = reported_sinr * reported_rank * (power / torch.where(usable, reference, 1.0))
    return torch.where(usable, gains, 0.0)


def rank_adjusted_sinr(
    reported_sinr: torch.Tensor,
    singular_values: torch.Tensor,
    reported_rank: torch.Tensor | int,
    target_rank: torch.Tensor | int,
) -> torch.Tensor:
    """Restate a reported CQI as the CQI for a different rank.

    Args:
        reported_sinr: Linear SINR the source reported.
        singular_values: ``(layer, ...)`` singular values of the measured channel.
        reported_rank: Number of layers that CQI was reported for. Values must be
            finite, real, non-boolean integers; floating-point storage is allowed.
        target_rank: Number of layers to report it for instead, subject to the
            same integer-value requirement as ``reported_rank``.

    Returns:
        ``singular_values``' shape without its layer axis. With equal singular
        values the CQI scales by ``reported_rank / target_rank``, because both
        reports use the same total transmit power.
    """
    _validate_rank(target_rank, singular_values.shape[0], "target_rank")
    layers = per_layer_sinr(reported_sinr, singular_values, reported_rank)
    return _geometric_mean(layers, target_rank) / target_rank
