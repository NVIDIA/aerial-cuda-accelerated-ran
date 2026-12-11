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

"""Stateless runtime contract and common services for downlink schedulers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from ..feedback.process import SchedulerFeedback
    from ..harq.transmission import HarqTransmissionId
    from ..link_adaptation import ILLA
    from ..sim_params import SimParams
    from ..state import LinkState
    from ..traffic.service_types import QueueWaitReason, RetryDeferralReason


@dataclass(frozen=True)
class CellScheduleContext:
    """Inputs for scheduling one downlink cell in one slot.

    ``feedback`` holds every live feedback process, and the policy decides which
    of them its algorithm uses: the configured source is
    ``feedback[params.dl_report_source]``, while a policy combining sources —
    RAT 1 takes its SINR from CSI-RS and its beams from SRS — names each.
    """

    params: SimParams
    link: LinkState
    serving_cell_ues: torch.Tensor
    cell: int
    num_valid_slots: int
    feedback: SchedulerFeedback
    illa: ILLA


@dataclass(frozen=True)
class EligibleUesSchedInfo:
    """Scheduling information for all eligible UEs before queue trimming.

    All tensors have shape ``(eligible_UE,)`` in `ue_ids` order. UE identifiers
    are global, priorities are the original policy scores, and buffer sizes
    are expressed in bits. This information is preserved for UEs excluded by
    the candidate limit and before resource allocation consumes buffered data.
    """

    ue_ids: torch.Tensor
    priorities: torch.Tensor
    is_harq: torch.Tensor
    buffer_bits: torch.Tensor


@dataclass
class PriorityResult[PolicyStateT]:
    """Priority calculation outputs and policy-local scheduling state.

    `eligible_ue_info` retains all eligible UEs before a policy reorders or trims
    its scheduling arrays and before frequency allocation consumes buffers.

    Args:
        ue_ids: Global UE identifiers, shaped (candidate UE,).
        priorities: Policy priority values aligned with ``ue_ids``.
        is_harq: Boolean pending-retry flags aligned with ``ue_ids``.
        rolling_pf: Global UE-indexed throughput state used by the policy;
            this tensor is not reordered with the candidate queue.
        policy_state: Policy-owned estimates and intermediate scheduling state.
        max_total_ues: Optional candidate limit; due retransmissions remain
            eligible even when their count exceeds this limit.
        queue_order: Global UE identifiers in selected candidate order.
        buffer_bits: Optional queued demand in bits aligned with ``ue_ids``.
        eligible_ue_info: Optional snapshot of eligibility before queue trimming.
        harq_deferrals: Final deferral reasons keyed by complete HARQ TB identity.
        unserved_reasons: Observed new-data exclusions keyed by global UE ID;
            reporting ignores an exclusion if that UE ultimately receives a new TB.
    """

    ue_ids: torch.Tensor
    priorities: torch.Tensor
    is_harq: torch.Tensor
    rolling_pf: torch.Tensor
    policy_state: PolicyStateT
    max_total_ues: int | None = None
    queue_order: tuple[int, ...] = ()
    buffer_bits: torch.Tensor | None = None
    eligible_ue_info: EligibleUesSchedInfo | None = None
    harq_deferrals: dict[HarqTransmissionId, RetryDeferralReason] = field(default_factory=dict)
    unserved_reasons: dict[int, QueueWaitReason] = field(default_factory=dict)

    def align_queue(self, order: torch.Tensor) -> None:
        """Reorder and trim shared per-UE outputs with one queue permutation."""
        self.ue_ids = self.ue_ids[order]
        self.priorities = self.priorities[order]
        self.is_harq = self.is_harq[order]
        if self.buffer_bits is not None:
            self.buffer_bits = self.buffer_bits[order]


@dataclass(frozen=True)
class ScheduledGroup:
    """One completed MU-MIMO group ready for commit."""

    allocation: int
    precoder: torch.Tensor
    served_ues: tuple[int, ...]
    served_processes: tuple[int, ...]
    ranks: tuple[int, ...]
    tb_counts: tuple[int, ...]
    mcs: tuple[float, ...]
    scheduled_tbs: tuple[float, ...]


class SchedulerModel[PolicyStateT, GroupSourceT, PairingOutputT: Iterable](ABC):
    """Template method and shared services for stateless downlink policies."""

    @staticmethod
    def num_prbgs(max_rbs_allowed: int, allocation_size_rbs: int) -> int:
        """Count complete fixed-size scheduler PRBGs within the available bandwidth.

        Every policy uses this grid. Any remaining physical PRBs are outside
        the scheduled band; 273 available PRBs give 17 groups of 16 PRBs.

        Args:
            max_rbs_allowed: Physical PRBs available for the configured bandwidth.
            allocation_size_rbs: Physical PRBs per fixed scheduler PRBG.

        Returns:
            The fixed scheduler PRBG count, excluding any partial final group.

        Raises:
            ValueError: The configured group size is less than one PRB.
        """
        if allocation_size_rbs < 1:
            raise ValueError(f"allocation_size_rbs must be >= 1, got {allocation_size_rbs}")
        return max_rbs_allowed // allocation_size_rbs

    def schedule_cell(self, context: CellScheduleContext) -> PriorityResult[PolicyStateT] | None:
        """Run one policy's scheduling phases for a cell."""
        self.validate_policy(context)
        self._validate_context(context)

        context.link.schedule.clear_cell(context.cell)
        context.link.tx_precoder[context.cell].zero_()

        result = self.compute_priorities(context)
        if result is None:
            return None

        order = self.priority_order(result.priorities, result.max_total_ues, is_harq=result.is_harq)
        if context.params.traffic_model:
            result.buffer_bits = context.link.traffic.file_size_remaining[result.ue_ids].clone()
        else:
            result.buffer_bits = torch.full_like(result.priorities, float("inf"))

        result.eligible_ue_info = EligibleUesSchedInfo(
            ue_ids=result.ue_ids.clone(),
            priorities=result.priorities.clone(),
            is_harq=result.is_harq.clone(),
            buffer_bits=result.buffer_bits.clone(),
        )
        self.align_policy_state(result.policy_state, order)
        result.align_queue(order)
        ordered_ues = result.ue_ids.tolist()
        result.queue_order = tuple(ordered_ues)

        source = self.init_mu_groups(context, result, ordered_ues)
        paired = self.pair_mu_layers(context, result, ordered_ues, source)
        for group in paired:
            self._commit_group(context, result, group)

        self.finalize_cell(context, result, paired)
        return result

    @abstractmethod
    def compute_priorities(
        self, context: CellScheduleContext
    ) -> PriorityResult[PolicyStateT] | None:
        """Calculate eligible UEs, their priorities, and policy-local state."""
        raise NotImplementedError

    @abstractmethod
    def init_mu_groups(
        self,
        context: CellScheduleContext,
        result: PriorityResult[PolicyStateT],
        ordered_ues: list[int],
    ) -> GroupSourceT:
        """Initialize the policy's source of MU-MIMO candidate groups."""
        raise NotImplementedError

    @abstractmethod
    def pair_mu_layers(
        self,
        context: CellScheduleContext,
        result: PriorityResult[PolicyStateT],
        ordered_ues: list[int],
        group_source: GroupSourceT,
    ) -> PairingOutputT:
        """Return iterable groups and any frequency-domain state for finalization."""
        raise NotImplementedError

    @staticmethod
    def _validate_context(context: CellScheduleContext) -> None:
        if context.link.direction != "dl":
            raise ValueError("downlink scheduler model requires downlink state")
        source = context.params.dl_report_source
        if source is None:
            raise ValueError("downlink scheduling requires a configured dl_report_source")
        report = context.feedback[source]
        if report.direction != "dl" or report.reported_sinr is None:
            raise ValueError("downlink scheduling requires downlink CSI with SINR")

    def validate_policy(self, context: CellScheduleContext) -> None:
        """Reject inputs unsupported by a concrete scheduling policy."""
        del context

    def observe_delivered_tbs(
        self, p: SimParams, link: LinkState, delivered_tbs: torch.Tensor, slot: int
    ) -> None:
        """Observe one slot's delivered bytes, after HARQ has resolved them.

        Does nothing by default: a policy that advances its own state at schedule
        time needs no end-of-slot observation. Only a policy whose denominator is
        delivered throughput over a window overrides this, and it reads its own
        horizon from `p` so no other layer has to know the window exists.
        """
        del p, link, delivered_tbs, slot

    def align_policy_state(self, state: PolicyStateT, order: torch.Tensor) -> None:
        """Align policy-owned per-UE state with the precomputed candidate queue."""
        del state, order

    @staticmethod
    def priority_order(
        priorities: torch.Tensor,
        max_total_ues: int | None,
        *,
        is_harq: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return candidate positions in stable priority order, limited by capacity.

        When `is_harq` is provided, retransmissions precede new-data UEs and
        remain mandatory even when their count exceeds the candidate limit.
        Each class keeps descending order of the original policy scores, with
        ties retaining their input order. The priority and boolean HARQ tensors
        have shape ``(eligible_UE,)``; the returned positions use the same device.
        """
        order = torch.argsort(priorities, descending=True, stable=True)

        if is_harq is not None:
            pending = is_harq[order]
            retransmissions = order[pending]
            order = torch.cat((retransmissions, order[~pending]))
            if max_total_ues is not None:
                max_total_ues = max(max_total_ues, retransmissions.numel())

        return order if max_total_ues is None else order[:max_total_ues]

    @staticmethod
    def sort_and_trim(
        ue_ids: torch.Tensor,
        priorities: torch.Tensor,
        max_total_ues: int | None,
        *,
        is_harq: torch.Tensor | None = None,
    ) -> list[int]:
        """Return UE identifiers in the same candidate order as `priority_order`."""
        order = SchedulerModel.priority_order(priorities, max_total_ues, is_harq=is_harq)
        return ue_ids[order].tolist()

    @staticmethod
    def _commit_group(
        context: CellScheduleContext, result: PriorityResult[PolicyStateT], group: ScheduledGroup
    ) -> None:
        link = context.link
        cell = context.cell
        allocation = group.allocation
        num_layers = group.precoder.shape[1]
        link.tx_precoder[cell, :, :num_layers, allocation] = group.precoder
        count = len(group.served_ues)
        device = link.schedule.served_ues.device
        link.schedule.served_ues[cell, :count, allocation] = torch.tensor(
            group.served_ues, dtype=torch.long, device=device
        )
        link.schedule.served_processes[cell, :count, allocation] = torch.tensor(
            group.served_processes, dtype=torch.long, device=device
        )
        for position in range(count):
            tb_count = group.tb_counts[position]
            link.schedule.rank[cell, :tb_count, position, allocation] = group.ranks[position]
            link.schedule.mcs[cell, :tb_count, position, allocation] = group.mcs[position]
        for ue, tbs in zip(group.served_ues, group.scheduled_tbs, strict=True):
            result.rolling_pf[ue] += tbs / (context.num_valid_slots + 1)

    @staticmethod
    def ce_error_adjust(
        sinr_post_zf: torch.Tensor, srs_sinr: torch.Tensor | None, band: list[int]
    ) -> torch.Tensor:
        """Apply channel-estimation error compensation when tables are available.

        Args:
            sinr_post_zf: Linear post-precoding SINR tensor, with arbitrary shape.
            srs_sinr: Optional sounding SINR with the same device and precision.
            band: Nominal allocation indices covered by the SINR samples.

        Returns:
            The input SINR tensor with its shape, dtype and device preserved.
        """
        del srs_sinr, band
        return sinr_post_zf

    def finalize_cell(
        self,
        context: CellScheduleContext,
        result: PriorityResult[PolicyStateT],
        paired: PairingOutputT,
    ) -> None:
        """Finalize the pairing output after its groups have been processed.

        Args:
            context: Inputs for scheduling this cell and slot.
            result: Time-domain priorities and aligned candidate state.
            paired: The original pairing output; any one-shot iterator is exhausted.
        """
        del context, result, paired
