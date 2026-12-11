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

"""Estimate baseline rates using a separate SRS-derived channel on every PRB.

The stored SRS factors describe the complex channel averaged over each PRB.
One CSI-RS CQI-derived scale per UE preserves their relative strengths across
frequency. Each candidate rank shares unit transmit power among its layers on
each PRB; EESM then combines PRB and layer SINRs for one nominal allocation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from ..cqi import per_layer_sinr
from ..precoding import post_rzf_sinr, rzf_precoder
from .precoding import prb_precoders

if TYPE_CHECKING:
    from ...link_adaptation.illa import ILLA
    from ...sim_params import PhyParams
    from .groups import AllocationGroup

__all__ = ["RankEstimates", "evaluate_ranks", "prb_channel"]


@dataclass(frozen=True)
class RankEstimates:
    """PRB-resolved channels and single-user estimates in candidate UE order.

    The channel is shared by all candidate ranks: rank r uses its first r
    columns. It excludes both transmit-power sharing and OLLA. Rank-indexed
    arrays use entry r - 1 for r layers, with unused SINR columns set to zero.
    Consumers must treat published tensors and their views as read-only;
    the frozen record does not prevent in-place tensor mutation.

    Args:
        effective_channel: Complex ``(UE, allocation, PRB, port, layer)``
            SRS modes scaled to unit background noise/interference; the squared
            column norm is the full-power layer gain. PRBs follow frequency order
            within each nominal allocation. No candidate-rank axis is stored.
        sinr: Real linear ``(UE, candidate_rank, allocation, PRB, layer)``
            single-user post-RZF SINR including equal layer power sharing and
            the single-user OLLA weight.
        mcs: Integer ``(UE, candidate_rank, allocation)`` highest MCS meeting
            the BLER target over all PRBs and layers; -1 means unsupported.
        tbs: Real ``(UE, candidate_rank, allocation)`` transport-block sizes
            in bits for one nominal allocation; zero where MCS is -1.
    """

    effective_channel: torch.Tensor
    sinr: torch.Tensor
    mcs: torch.Tensor
    tbs: torch.Tensor


def evaluate_ranks(
    *,
    beams: torch.Tensor,
    singular_values: torch.Tensor,
    wideband_cqi: torch.Tensor,
    reported_rank: torch.Tensor,
    olla_weight: torch.Tensor,
    illa: ILLA,
    phy: PhyParams,
    max_rank: int,
    regularization: float,
    target_bler: float,
    precoding_size_rbs: int = 1,
) -> RankEstimates:
    """Evaluate every rank up to ``max_rank`` on every nominal allocation.

    Args:
        beams: ``(UE, port, layer, PRB in the allocation, allocation)`` complex
            SVD beams from the sounding, as a reciprocal `SchedulerReport`
            carries them. Every PRB sample is retained.
        singular_values: ``(UE, layer, PRB in the allocation, allocation)`` real
            singular values of the sounded channel, filled for every layer
            rather than to the rank the sounding recommended.
        wideband_cqi: ``(UE,)`` real linear SINR the UE reported, one value for
            the whole band.
        reported_rank: ``(UE,)`` how many layers that CQI was reported for.
        olla_weight: ``(UE,)`` real single-UE OLLA offset, read only.
        illa: Inner-loop link adaptation, for the MCS and TBS lookup.
        phy: PHY abstraction tables behind that lookup.
        max_rank: Highest rank to evaluate; sets the number of candidate ranks.
        regularization: Positive, finite, dimensionless RZF trace multiplier.
        target_bler: BLER the inner loop selects an MCS against.
        precoding_size_rbs: PRBs sharing a precoder, one of ``1``, ``2``, ``4``,
            ``8`` or ``16``; SINR samples retain physical PRB resolution.

    Returns:
        `RankEstimates` with PRB-resolved channels and SINRs. An allocation with
        an unusable required mode has MCS -1 and TBS zero for that rank.
    """
    n_ue, _, _, n_prb, n_alloc = beams.shape
    effective_channel = _scaled_prb_channel(beams, singular_values, wideband_cqi, reported_rank)[
        ..., :max_rank
    ]
    sinr = torch.zeros(
        n_ue, max_rank, n_alloc, n_prb, max_rank, dtype=beams.real.dtype, device=beams.device
    )
    mcs = torch.full((n_ue, max_rank, n_alloc), -1, dtype=torch.long, device=beams.device)
    tbs = torch.zeros(n_ue, max_rank, n_alloc, dtype=beams.real.dtype, device=beams.device)

    for rank in range(1, max_rank + 1):
        channel = effective_channel[..., :rank]
        power = channel.abs().square().sum(-2)
        usable = (power > 0).all(-1) & torch.isfinite(channel).all(dim=(-2, -1))
        if not bool(usable.any()):
            continue
        if precoding_size_rbs == 1:
            precoder = rzf_precoder(channel[usable], regularization)
        else:
            safe_channel = torch.where(usable[..., None, None], channel, 0)
            precoder = prb_precoders(
                safe_channel.flatten(1, 2),
                regularization,
                precoding_size_rbs=precoding_size_rbs,
            ).reshape(channel.shape)[usable]
        weight = olla_weight[:, None, None, None].expand(n_ue, n_alloc, n_prb, rank)
        rank_sinr = sinr[:, rank - 1, ..., :rank]
        rank_sinr[usable] = post_rzf_sinr(channel[usable], precoder, weight[usable])
        supported = usable.all(-1)
        if bool(supported.any()):
            rank_mcs, rank_tbs = illa.batched_pooled_sinr_to_mcs_to_tbs(
                rank_sinr[supported], rank, phy, target_bler=target_bler, num_allocations=1
            )
            mcs[:, rank - 1][supported] = rank_mcs
            tbs[:, rank - 1][supported] = rank_tbs
    return RankEstimates(effective_channel, sinr, mcs, tbs)


def _scaled_prb_channel(
    beams: torch.Tensor,
    singular_values: torch.Tensor,
    wideband_cqi: torch.Tensor,
    reported_rank: torch.Tensor,
) -> torch.Tensor:
    """Use one wideband CQI reference without flattening PRB power variation."""
    if not bool(torch.isfinite(singular_values).all()) or bool((singular_values < 0).any()):
        raise ValueError("singular values must be nonnegative and finite")
    maximum = singular_values.amax(dim=(1, 2, 3), keepdim=True)
    relative = singular_values / torch.where(maximum > 0, maximum, 1.0)
    rms = relative.square().mean(dim=(-2, -1)).sqrt()
    gains = per_layer_sinr(wideband_cqi, rms.mT, reported_rank).mT
    amplitudes = relative * (gains.sqrt() / torch.where(rms > 0, rms, 1.0))[:, :, None, None]
    return (beams * amplitudes[:, None].to(beams.dtype)).permute(0, 4, 3, 1, 2).contiguous()


def prb_channel(estimates: RankEstimates, queue_index: int, group: AllocationGroup) -> torch.Tensor:
    """Select the sounded channel samples inside a physical allocation.

    Args:
        estimates: Queue-aligned channels for the complete nominal grid.
        queue_index: UE row in ``estimates``.
        group: Physical range and its intersections with the nominal grid.

    Returns:
        Complex ``(group.prb_length, port, layer)`` full-power channel in
        physical PRB order, with the input dtype and device.
    """
    width = estimates.effective_channel.shape[2]
    return torch.cat(
        [
            estimates.effective_channel[
                queue_index,
                overlap.allocation_index,
                overlap.prb_start % width : overlap.prb_start % width + overlap.prb_length,
            ]
            for overlap in group.frequency_overlaps
        ]
    )
