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

"""Scale reciprocal SRS modes with CSI-RS quality and evaluate fixed PRBG beams."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from ...phy.mmse import mmse_irc
from ..cqi import per_layer_sinr


def csirs_quality(reported_sinr: torch.Tensor, reported_rank: torch.Tensor) -> torch.Tensor:
    """Read one CSI-RS quality value per UE and nominal allocation.

    Args:
        reported_sinr: Floating-point linear SINR shaped ``(UE, layer, allocation,
            candidate rank)``. Entry ``rank - 1`` contains the chosen report.
        reported_rank: Integer-valued ``(UE,)`` downlink ranks; ranks select
            both the report's last axis and its leading layer entries.

    Returns:
        Real linear ``(UE, allocation)`` geometric mean across each report's
        layers, retaining its frequency resolution, dtype, and device.

    Raises:
        ValueError: Shapes, ranks, or the selected SINR entries are invalid.
    """
    if reported_sinr.ndim != 4 or not reported_sinr.is_floating_point():
        raise ValueError(
            "CSI-RS SINR must be floating-point (UE, layer, allocation, candidate rank)"
        )
    ranks = _ranks(
        reported_rank,
        reported_sinr.shape[0],
        reported_sinr.device,
        min(reported_sinr.shape[1], reported_sinr.shape[-1]),
    )
    selected = reported_sinr.gather(
        -1, (ranks - 1)[:, None, None, None].expand(*reported_sinr.shape[:-1], 1)
    ).squeeze(-1)
    included = torch.arange(selected.shape[1], device=selected.device)[None, :, None]
    included = included < ranks[:, None, None]
    selected = torch.where(included, selected, 1.0)
    if not bool(torch.isfinite(selected).all()) or bool((selected < 0).any()):
        raise ValueError("selected CSI-RS SINR must be nonnegative and finite")
    return (selected.log().sum(dim=1) / ranks[:, None]).exp()


def scaled_srs_channel(
    beams: torch.Tensor,
    singular_values: torch.Tensor,
    cqi: torch.Tensor,
    reported_rank: torch.Tensor,
    *,
    cqi_granularity: str = "per_allocation",
) -> torch.Tensor:
    """Estimate full-power downlink modes without flattening their PRB variation.

    Args:
        beams: Complex reciprocal SRS directions shaped ``(UE, BS port, mode,
            PRB within allocation, allocation)``; usable columns have unit norm.
        singular_values: Nonnegative finite ``(UE, mode, PRB, allocation)`` SRS
            singular values, retaining modes beyond the uplink reported rank.
        cqi: Nonnegative finite linear CSI-RS quality, shaped ``(UE, allocation)``
            for per-allocation reports or ``(UE,)`` for wideband reports. A
            wideband report may instead repeat its value across allocations.
        reported_rank: Integer-valued ``(UE,)`` downlink ranks associated with
            ``cqi``; the SRS report's uplink rank is not used.
        cqi_granularity: ``"per_allocation"`` normalizes each allocation using
            its RMS singular values; ``"wideband"`` uses the whole band.

    Returns:
        Complex ``(UE, allocation, PRB, BS port, retained mode)`` channels with
        the beams' dtype and device. Squared column norms are full-power gains
        before equal transmit-power sharing or OLLA. A zero normalization
        reference zeros every mode in that allocation, or the whole band for
        wideband CQI. A nonzero reference retains modes beyond the reported rank.

    Raises:
        ValueError: Shapes, ranks, units' value constraints, devices, or CQI
            granularity are incompatible.
    """
    ranks = _validate_channel_inputs(beams, singular_values, cqi, reported_rank)
    n_ue, _, _, _, n_alloc = beams.shape
    cqi = _region_quality(cqi, n_ue, n_alloc, cqi_granularity)
    if n_ue == 0:
        return beams.permute(0, 4, 3, 1, 2).contiguous()
    dimensions = (1, 2) if cqi_granularity == "per_allocation" else (1, 2, 3)
    maximum = singular_values.amax(dim=dimensions, keepdim=True)
    relative = singular_values / torch.where(maximum > 0, maximum, 1.0)
    if cqi_granularity == "per_allocation":
        rms = relative.square().mean(dim=2).sqrt()
        gains = per_layer_sinr(cqi, rms.permute(1, 0, 2), ranks[:, None]).permute(1, 0, 2)
        amplitudes = relative * (gains.sqrt() / torch.where(rms > 0, rms, 1.0))[:, :, None]
    else:
        rms = relative.square().mean(dim=(-2, -1)).sqrt()
        gains = per_layer_sinr(cqi, rms.mT, ranks).mT
        amplitudes = relative * (gains.sqrt() / torch.where(rms > 0, rms, 1.0))[:, :, None, None]
    return (beams * amplitudes[:, None].to(beams.dtype)).permute(0, 4, 3, 1, 2).contiguous()


def _region_quality(cqi: torch.Tensor, n_ue: int, n_alloc: int, granularity: str) -> torch.Tensor:
    """Validate CQI frequency coverage, including reports with no UEs."""
    if granularity == "per_allocation":
        if cqi.shape != (n_ue, n_alloc):
            raise ValueError("per-allocation CQI must have shape (UE, allocation)")
    elif granularity == "wideband":
        if cqi.shape == (n_ue, n_alloc):
            if not torch.equal(cqi, cqi[:, :1].expand_as(cqi)):
                raise ValueError("wideband CQI must repeat one value across allocations")
            cqi = cqi[:, 0]
        elif cqi.shape != (n_ue,):
            raise ValueError("wideband CQI must have shape (UE,) or (UE, allocation)")
    else:
        raise ValueError("CQI granularity must be 'per_allocation' or 'wideband'")
    return cqi


def _validate_channel_inputs(
    beams: torch.Tensor,
    singular_values: torch.Tensor,
    cqi: torch.Tensor,
    reported_rank: torch.Tensor,
) -> torch.Tensor:
    """Check the shared channel and CQI contracts before applying frequency scaling."""
    if beams.ndim != 5 or not beams.is_complex():
        raise ValueError("SRS beams must be complex (UE, port, mode, PRB, allocation)")
    expected = (beams.shape[0], *beams.shape[2:])
    if singular_values.shape != expected or singular_values.is_complex():
        raise ValueError("SRS singular values must match (UE, mode, PRB, allocation)")
    if cqi.is_complex():
        raise ValueError("CSI-RS quality must be real")
    if any(value.device != beams.device for value in (singular_values, cqi, reported_rank)):
        raise ValueError("SRS and CSI-RS tensors must share a device")
    if not bool(torch.isfinite(beams).all()):
        raise ValueError("SRS beams must be finite")
    if not bool(torch.isfinite(singular_values).all()) or bool((singular_values < 0).any()):
        raise ValueError("singular values must be nonnegative and finite")
    if not bool(torch.isfinite(cqi).all()) or bool((cqi < 0).any()):
        raise ValueError("CSI-RS quality must be nonnegative and finite")
    n_ue, _, n_mode, n_prb, n_alloc = beams.shape
    ranks = _ranks(reported_rank, n_ue, beams.device, n_mode)
    if n_prb < 1 or n_alloc < 1:
        raise ValueError("SRS measurements must include PRBs and allocations")
    return ranks


def fixed_precoder_sinr(
    channels: Sequence[torch.Tensor], ranks: Sequence[int], precoder: torch.Tensor
) -> torch.Tensor:
    """Evaluate one fixed PRBG precoder on every member's sounded PRB channel.

    Args:
        channels: One complex ``(..., PRB, BS port, retained receive mode)``
            full-power channel per UE in precoder member order. Leading batch
            axes, such as candidate trials, must broadcast with each other and
            with ``precoder``.
        ranks: Positive integer scheduled layer counts in the same member order.
        precoder: Complex ``(..., BS port, total scheduled layer)`` fixed group
            matrices, including their transmit-power sharing. Layer columns
            follow the members and each member's leading SRS modes.

    Returns:
        Real linear ``(..., PRB, total scheduled layer)`` MMSE-IRC SINRs, before
        OLLA, with the channels' precision and device. Every member uses all its
        retained receive modes; other members' layers contribute to covariance.
        Leading axes have the common broadcast shape of all inputs.

    Raises:
        ValueError: Membership, ranks, batch shapes, port/layer counts, dtype,
            or device are incompatible.
        torch.linalg.LinAlgError: The MMSE-IRC solve fails.
    """
    if not channels or len(channels) != len(ranks):
        raise ValueError("channels and ranks must describe the same nonempty member list")
    if any(isinstance(rank, bool) or not isinstance(rank, int) or rank < 1 for rank in ranks):
        raise ValueError("scheduled ranks must be positive non-boolean integers")
    if precoder.ndim < 2 or not precoder.is_complex() or precoder.shape[-1] != sum(ranks):
        raise ValueError("precoder layer count must equal the sum of scheduled ranks")
    n_prb = channels[0].shape[-3] if channels[0].ndim >= 3 else 0
    output = []
    batch_shape = precoder.shape[:-2]
    first = 0
    for channel, rank in zip(channels, ranks, strict=True):
        if (
            channel.ndim < 3
            or channel.shape[-3] != n_prb
            or channel.shape[-2] != precoder.shape[-2]
            or channel.shape[-1] < rank
            or channel.dtype != precoder.dtype
            or channel.device != precoder.device
        ):
            raise ValueError("member channel PRBs, ports, modes, dtype, and device must match")
        try:
            batch_shape = torch.broadcast_shapes(batch_shape, channel.shape[:-3])
        except RuntimeError as error:
            raise ValueError("channel and precoder batch shapes must broadcast") from error
        projected = channel.mH @ precoder.unsqueeze(-3)
        stop = first + rank
        other = torch.cat((projected[..., :first], projected[..., stop:]), dim=-1)
        covariance = other @ other.mH + torch.eye(
            channel.shape[-1], dtype=channel.dtype, device=channel.device
        )
        output.append(mmse_irc(projected[..., first:stop], covariance).clamp_min(0))
        first = stop
    return torch.cat([value.expand(*batch_shape, *value.shape[-2:]) for value in output], dim=-1)


def _ranks(rank: torch.Tensor, n_ue: int, device: torch.device, max_rank: int) -> torch.Tensor:
    """Validate the report's UE axis before using ranks as integer indices."""
    if rank.shape != (n_ue,) or rank.device != device:
        raise ValueError("reported ranks must have shape (UE,) on the report device")
    if (
        rank.dtype == torch.bool
        or rank.is_complex()
        or not bool((torch.isfinite(rank) & (rank == rank.round()) & (rank >= 1)).all())
    ):
        raise ValueError("reported ranks must be positive finite non-boolean integers")
    if bool((rank > max_rank).any()):
        raise ValueError("reported rank exceeds the available layers or candidate ranks")
    return rank.to(torch.long)
