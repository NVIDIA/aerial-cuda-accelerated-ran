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

"""Evaluate a fixed allocation's members with joint regularized zero-forcing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

import torch

from ...phy.mmse import mmse_irc
from .precoding import prb_precoders
from .rank_evaluation import prb_channel

if TYPE_CHECKING:
    from ...link_adaptation.illa import ILLA
    from ...sim_params import PhyParams
    from .groups import AllocationGroup
    from .rank_evaluation import RankEstimates


class ChannelErrorAdjustment(Protocol):
    """Adjust linear SINR without changing its shape, dtype or device."""

    def __call__(
        self,
        sinr_post_zf: torch.Tensor,
        *,
        srs_sinr: torch.Tensor | None,
        band: list[int],
    ) -> torch.Tensor:
        """Apply policy compensation for the listed nominal allocation indices."""
        ...


@dataclass(frozen=True)
class AllocationEvaluation:
    """Joint estimates for one allocation; membership is unchanged.

    PRBs start at ``group.prb_start`` and follow frequency order. Layer columns
    follow the members and their SRS modes. Estimates describe supported rates;
    they do not replace a HARQ process's retained transmission parameters.
    Published tensors and their views are read-only to consumers; writeback
    may retain precoder slices that share this record's storage.

    Args:
        group: Physical PRB range and its scheduled UE/process members.
        precoder: Complex ``(physical PRB, port, layer)`` joint matrices with
            unit total power shared equally across layers on each PRB.
        sinr: Real linear ``(physical PRB, layer)`` MMSE-IRC SINRs including
            OLLA and channel-estimation adjustment.
        harq_sinr: Real linear tensor with the same shape, before adjustments,
            used to check retransmissions at their retained MCS.
        supported_mcs: Integer ``(member,)`` best MCS at the BLER target;
            -1 means unsupported.
        supported_tbs: Real ``(member,)`` supported sizes in bits for this
            allocation, before whole-TB finalization.
        sum_pf: Sum of supported TBS divided by each member's delivered-bits
            average. Each member contributes once, regardless of rank.
        _search_token: Optional internal token binding estimates to a search.
    """

    group: AllocationGroup
    precoder: torch.Tensor
    sinr: torch.Tensor
    harq_sinr: torch.Tensor
    supported_mcs: torch.Tensor
    supported_tbs: torch.Tensor
    sum_pf: float
    _search_token: object | None = field(default=None, repr=False, compare=False)

    def member_sinr_by_prb(self, member_index: int, *, harq: bool = False) -> torch.Tensor:
        """Prepare a UE/process's adjusted SINR profile for TB link adaptation.

        Args:
            member_index: Zero-based index into ``self.group.members``.
            harq: Select SINR before OLLA and channel-error adjustments when true.

        Returns:
            Linear SINR shaped ``(group.prb_length, member.rank)`` for the
            selected member, adjusted unless ``harq`` is true.
            Rows follow physical PRB order; columns contain only that
            UE/process's layers. Dtype and device match ``self.sinr``.
        """
        first = sum(member.rank for member in self.group.members[:member_index])
        stop = first + self.group.members[member_index].rank
        return (self.harq_sinr if harq else self.sinr)[:, first:stop]


def evaluate_allocation(
    group: AllocationGroup,
    estimates: RankEstimates,
    *,
    olla_offsets: torch.Tensor,
    delivered_average: torch.Tensor,
    illa: ILLA,
    phy: PhyParams,
    regularization: float,
    target_bler: float,
    ce_error_adjust: ChannelErrorAdjustment,
    precoding_size_rbs: int = 1,
) -> AllocationEvaluation | None:
    """Recompute all members' supported rates from the stored channel estimates.

    `queue_index` selects TDS rows; global UE IDs select the read-only
    ``(UE, MU UE count)`` OLLA offsets. Joint power is shared across layers,
    while the OLLA column counts distinct co-scheduled UEs. Precoding blocks
    share a joint matrix; MMSE-IRC uses each PRB's channel and the other members'
    interference before EESM pools the occupied PRBs and a member's layers.
    `delivered_average` is the global ``(UE,)`` PF denominator, held fixed
    throughout candidate evaluation. PF uses this allocation's TBS values.

    No scheduling, HARQ, PF, or OLLA state is modified.

    Args:
        group: Physical PRB range and unique UE/process members.
        estimates: Queue-aligned PRB channel estimates in linear power units.
        olla_offsets: Real linear ``(global UE, MU UE count)`` weights, read only.
        delivered_average: Positive finite ``(global UE,)`` average delivered
            bits per slot for the PF denominator, read only.
        illa: Inner-loop link adaptation provider.
        phy: PHY abstraction tables, including physical-width TBS lookup.
        regularization: Positive finite RZF regularization.
        target_bler: Required BLER upper bound for supported MCS selection.
        ce_error_adjust: Adjustment applied to OLLA-weighted PRB SINRs. Receives
            one nominal allocation index per PRB and ``srs_sinr=None``.
        precoding_size_rbs: Maximum PRBs sharing a precoder, one of ``1``, ``2``,
            ``4``, ``8`` or ``16``; blocks are clipped to this allocation.

    Returns:
        Joint precoders, PRB SINRs, per-member supported rates, and sum PF.
        Returns None for zero/nonfinite required channels or a failed solve.

    Raises:
        ValueError: Membership, ranks, PF denominators, or regularization is invalid.
    """
    if not group.members or not group.frequency_overlaps:
        raise ValueError("allocation evaluation requires members and frequency overlaps")
    if len({member.ue_id for member in group.members}) != len(group.members):
        raise ValueError("an allocation must contain at most one process per UE")
    denominators = delivered_average[[member.ue_id for member in group.members]]
    if not bool((torch.isfinite(denominators) & (denominators > 0)).all()):
        raise ValueError("PF throughput averages must be finite and positive")
    indices = [o.allocation_index for o in group.frequency_overlaps for _ in range(o.prb_length)]
    channels = []
    weights = []
    for member in group.members:
        if not 1 <= member.rank <= estimates.effective_channel.shape[-1]:
            raise ValueError("member rank must have a corresponding TDS channel estimate")
        channels.append(prb_channel(estimates, member.queue_index, group))
        weights.append(olla_offsets[member.ue_id, len(group.members) - 1].expand(member.rank))
    channel = torch.cat(
        [h[..., : m.rank] for h, m in zip(channels, group.members, strict=True)], dim=-1
    )
    if not bool(torch.isfinite(channel).all()) or not bool(
        (channel.abs().square().sum(-2) > 0).all()
    ):
        return None
    try:
        precoder = prb_precoders(
            channel,
            regularization,
            precoding_size_rbs=precoding_size_rbs,
            prb_start=group.prb_start,
        )
        harq_sinr = _member_sinr(channels, group, precoder)
    except torch.linalg.LinAlgError:
        return None
    sinr = harq_sinr * torch.cat(weights)
    if not bool(
        torch.isfinite(precoder).all()
        & torch.isfinite(harq_sinr).all()
        & torch.isfinite(sinr).all()
    ):
        return None
    sinr = ce_error_adjust(sinr, srs_sinr=None, band=indices)

    if not bool(torch.isfinite(sinr).all()):
        return None
    samples = sinr
    mcs_values = []
    tbs_values = []
    first_layer = 0
    for member in group.members:
        stop = first_layer + member.rank
        mcs, tbs = illa.batched_pooled_sinr_to_mcs_to_tbs(
            samples[:, first_layer:stop],
            member.rank,
            phy,
            target_bler=target_bler,
            num_physical_prbs=group.prb_length,
        )
        mcs_values.append(mcs)
        tbs_values.append(tbs)
        first_layer = stop
    supported_tbs = torch.stack(tbs_values)
    sum_pf = float((supported_tbs.to(torch.float64) / denominators.to(torch.float64)).sum())
    return AllocationEvaluation(
        group=group,
        precoder=precoder,
        sinr=sinr,
        harq_sinr=harq_sinr,
        supported_mcs=torch.stack(mcs_values),
        supported_tbs=supported_tbs,
        sum_pf=sum_pf,
    )


def _member_sinr(
    channels: list[torch.Tensor], group: AllocationGroup, precoder: torch.Tensor
) -> torch.Tensor:
    """Evaluate each UE's receive modes with all other scheduled layers as interference."""
    output = []
    first = 0
    for channel, member in zip(channels, group.members, strict=True):
        projected = channel.mH @ precoder
        stop = first + member.rank
        other = torch.cat((projected[..., :first], projected[..., stop:]), dim=-1)
        covariance = other @ other.mH + torch.eye(
            channel.shape[-1], dtype=channel.dtype, device=channel.device
        )
        output.append(mmse_irc(projected[..., first:stop], covariance).clamp_min(0))
        first = stop
    return torch.cat(output, dim=-1)
