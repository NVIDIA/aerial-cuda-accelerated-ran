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

"""Baseline scheduler orchestration for RAT 1 downlink allocations."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, TypedDict

import torch

from ..model import PriorityResult, SchedulerModel
from .config import BaselineParameters
from .frequency_evaluation import FrequencyLayoutEvaluation
from .groups import FrequencyLayout, build_su_layout, estimate_su_rates
from .harq import order_harq_processes, restore_harq_allocations
from .limits import layer_limits_from_params
from .metric import harq_status, pf_priorities
from .pairing import AllocationSearch
from .pf_window import advance_pf_window
from .queue import align_to_queue
from .rank_evaluation import RankEstimates, evaluate_ranks
from .su_ranges import select_su_group
from .writeback import write_allocations

if TYPE_CHECKING:
    from collections.abc import Iterator

    from ...harq.transmission import HarqTransmissionId
    from ...link_adaptation import ILLA
    from ...phy.parameters import PhyParams
    from ...sim_params import SimParams
    from ...state import LinkState
    from ..model import CellScheduleContext
    from .group_evaluation import AllocationEvaluation
    from .groups import AllocationGroup
    from .limits import LayerLimits

__all__ = ["BaselinePfScheduler", "FrequencySearchState", "TimeDomainSchedOutput"]

# RAT 1 takes its CQI from the UE's report and its beams from the gNB's own
# sounding, so neither source is substitutable for the other.
_CQI_SOURCE = "csirs"
_BEAM_SOURCE = "srs"


@dataclass
class TimeDomainSchedOutput:
    """Per-rank transmission estimates and HARQ status from time-domain scheduling.

    The UE axis follows `PriorityResult.ue_ids`; queue alignment reorders and
    trims these arrays together before the frequency-domain phases begin.

    Attributes:
        rank_estimates: Per-rank, per-allocation effective channel, SINR, MCS and TBS.
        harq_status: ``(UE,)`` status 1, 2, or 3 for zero, one, or two pending
            retransmissions, as `metric.harq_status` classifies it.
    """

    rank_estimates: RankEstimates
    harq_status: torch.Tensor


@dataclass(frozen=True)
class FrequencySearchState:
    """Pairing output retained through finalization for one cell and slot.

    Args:
        search: Fixed scoring context used by pairing and finalization.
        evaluation: Physical layout and its aligned allocation estimates.
        initial_deferred_harq: Retries already deferred before joint evaluation,
            used to distinguish them from retries removed during this pass.
    """

    search: AllocationSearch
    evaluation: FrequencyLayoutEvaluation
    initial_deferred_harq: frozenset[HarqTransmissionId] = frozenset()

    def __iter__(self) -> Iterator[AllocationEvaluation]:
        """Iterate available joint estimates in retained layout order."""
        return (evaluation for evaluation in self.evaluation.allocations if evaluation is not None)


class BaselinePfScheduler(
    SchedulerModel[TimeDomainSchedOutput, FrequencyLayout, FrequencySearchState]
):
    """Proportional-fair scheduler: RAT 1 Type 1 contiguous allocations.

    TDS evaluates candidate ranks and orders UEs by rank-one PF priority.
    Frequency allocation restores retransmissions, admits additional layers,
    and compares transport-block estimates before final transmission writeback.
    """

    def validate_policy(self, context: CellScheduleContext) -> None:
        """Require PHY tables, CSI-RS as the CQI source, and SRS beam feedback."""
        if not isinstance(context.params.scheduler.parameters, BaselineParameters):
            raise TypeError(
                "the baseline scheduler requires resolved baseline scheduler parameters"
            )
        if context.params.phy is None:
            raise ValueError("scheduler PHY abstraction tables are unavailable")
        if context.params.dl_report_source != _CQI_SOURCE:
            raise ValueError(
                f"the baseline scheduler requires dl_report_source={_CQI_SOURCE!r}; "
                f"got {context.params.dl_report_source!r}"
            )
        for source in (_CQI_SOURCE, _BEAM_SOURCE):
            if source not in context.feedback:
                raise ValueError(
                    f"the baseline scheduler (RAT 1) needs a {source!r} feedback "
                    f"process; it reads the CQI from {_CQI_SOURCE!r} and the beams from "
                    f"{_BEAM_SOURCE!r}, so configure both"
                )
        beams = context.feedback[_BEAM_SOURCE]
        if beams.singular_values is None:
            raise ValueError(
                f"the {_BEAM_SOURCE!r} report carries no singular values, which Phase 1 "
                "needs to convert the reported CQI to another rank"
            )
        if context.params.harq.mode != "off" and context.link.harq.allocation_history is None:
            raise ValueError(
                "baseline scheduler HARQ state requires original allocation history; initialize "
                "link state with the selected HARQ mode"
            )

    def observe_delivered_tbs(
        self, p: SimParams, link: LinkState, delivered_tbs: torch.Tensor, slot: int
    ) -> None:
        """Advance the sliding window that carries this policy's PF denominator.

        Nothing else advances it: `_commit_group` is a no-op here, and greedy's
        accumulator is written from a `_postprocess` this policy never runs.
        """
        assert isinstance(p.scheduler.parameters, BaselineParameters)
        advance_pf_window(link, delivered_tbs, slot, p.scheduler.parameters.pf_window_slots)

    def align_policy_state(self, state: TimeDomainSchedOutput, order: torch.Tensor) -> None:
        """Reorder and trim outputs owned by the baseline scheduler to match the candidate list."""
        align_to_queue(state, order)

    def compute_priorities(
        self, context: CellScheduleContext
    ) -> PriorityResult[TimeDomainSchedOutput] | None:
        """Evaluate eligible UEs and calculate their rank-one PF priorities.

        Args:
            context: Cell and link inputs supplying CSI-RS and SRS feedback,
                HARQ state, delivered-throughput history, OLLA and PHY settings.

        Returns:
            Priorities, HARQ status and per-rank transmission estimates indexed
            by eligible UE, or ``None`` when the cell has no eligible UEs.
            The shared scheduler orders and trims these outputs afterward.

        Raises:
            ValueError: Feedback, rank estimates or PF inputs are invalid.
        """
        p = context.params
        assert p.phy is not None
        assert isinstance(p.scheduler.parameters, BaselineParameters)
        link = context.link
        ue_ids = self._eligible_ues(context)
        if ue_ids.numel() == 0:
            return None

        cqi = context.feedback[_CQI_SOURCE]
        beams = context.feedback[_BEAM_SOURCE]
        assert beams.singular_values is not None
        assert cqi.reported_sinr is not None
        reported_rank = cqi.reported_rank[ue_ids].to(torch.long)
        rank_estimates = evaluate_ranks(
            beams=beams.reported_precoder[ue_ids],
            singular_values=beams.singular_values[ue_ids],
            wideband_cqi=_wideband_cqi(cqi.reported_sinr[ue_ids], reported_rank),
            reported_rank=reported_rank,
            olla_weight=link.olla_offsets[ue_ids, 0],
            illa=context.illa,
            phy=p.phy,
            max_rank=p.max_ue_rank,
            regularization=p.scheduler.parameters.rzf_regularization,
            precoding_size_rbs=p.scheduler.parameters.precoding_size_rbs,
            target_bler=p.target_bler_pdsch,
        )

        status = harq_status(link.harq.due_processes[ue_ids])
        return PriorityResult(
            ue_ids=ue_ids,
            priorities=pf_priorities(rank_estimates.tbs, link.pf_average_tbs[ue_ids]),
            is_harq=status > 1,
            rolling_pf=link.pf_average_tbs,
            policy_state=TimeDomainSchedOutput(rank_estimates, status),
            max_total_ues=p.scheduler.max_total_ues,
        )

    @staticmethod
    def _eligible_ues(context: CellScheduleContext) -> torch.Tensor:
        """This cell's UEs with something to send, as global ids."""
        served = (
            context.serving_cell_ues.to(context.params.runtime.real_dtype) == context.cell
        ).nonzero(as_tuple=True)[0]
        if served.numel() == 0:
            return served
        traffic = context.link.traffic
        if traffic.payload_state is None:
            queued = traffic.active_mask[served]
        else:
            queued = traffic.file_size_remaining[served] > 0
        has_work = queued | (context.link.harq.due_processes[served] >= 0).any(dim=1)
        return served[has_work]

    def init_mu_groups(
        self,
        context: CellScheduleContext,
        result: PriorityResult[TimeDomainSchedOutput],
        ordered_ues: list[int],
    ) -> FrequencyLayout:
        """Restore due HARQ allocations, then fill free PRBs with rank-one new data.

        Args:
            context: Cell inputs supplying HARQ history, bandwidth, layer limits
                and PHY settings for range selection.
            result: Queue-aligned UE identifiers, buffered payload in bits,
                HARQ status and per-rank transmission estimates.
            ordered_ues: Global UE identifiers in the aligned candidate order.

        Returns:
            Physical PRB groups and deferred retry identities. Each new-data
            candidate reserves at most one usable contiguous range; released
            PRBs remain available to later candidates. Link state is unchanged.

        Raises:
            ValueError: The candidate order, HARQ history or allocation inputs
                are invalid.
        """
        if tuple(ordered_ues) != result.queue_order:
            raise ValueError(
                "baseline scheduler allocation order must match the aligned candidate queue"
            )
        return self._build_initial_layout(context, result, excluded_harq=frozenset())

    def _build_initial_layout(
        self,
        context: CellScheduleContext,
        result: PriorityResult[TimeDomainSchedOutput],
        *,
        excluded_harq: frozenset[HarqTransmissionId],
    ) -> FrequencyLayout:
        """Restore and initialize allocations, excluding retries rejected in this slot."""
        assert result.buffer_bits is not None
        p = context.params
        ue_ids = result.ue_ids
        harq = context.link.harq
        initial = restore_harq_allocations(
            tuple(
                candidate
                for candidate in order_harq_processes(ue_ids, harq)
                if candidate.transmission.identity not in excluded_harq
            ),
            max_rbs_scheduled=p.max_rbs_scheduled,
            allocation_size_rbs=p.scheduler_allocation_size_rbs,
            layer_limits=layer_limits_from_params(p, result.policy_state.rank_estimates),
        )
        if excluded_harq:
            initial = replace(
                initial,
                deferred_harq=tuple(
                    sorted(
                        set(initial.deferred_harq) | excluded_harq,
                        key=lambda identity: (
                            identity.ue_id,
                            identity.process_id,
                            identity.initial_slot,
                        ),
                    ),
                ),
            )
        new_processes = harq.new_process[ue_ids].clone()
        deferred_ues = {identity.ue_id for identity in initial.deferred_harq}
        for row, ue in enumerate(ue_ids.tolist()):
            if result.policy_state.harq_status[row] >= 3 or ue in deferred_ues:
                new_processes[row] = -1
        bits_per_prb = estimate_su_rates(
            result.policy_state.rank_estimates.tbs[:, 0, :],
            allocation_size_rbs=p.scheduler_allocation_size_rbs,
        )

        def select_group(
            group: AllocationGroup, keep_start: bool, prb_end_limit: int
        ) -> AllocationGroup:
            selected = select_su_group(
                context, result, group, keep_start=keep_start, prb_end_limit=prb_end_limit
            )
            if not selected.members:
                result.unserved_reasons[group.members[0].ue_id] = "no_supported_su_range"
            return selected

        return build_su_layout(
            ue_ids,
            new_processes,
            result.buffer_bits,
            bits_per_prb,
            max_rbs_scheduled=p.max_rbs_scheduled,
            allocation_size_rbs=p.scheduler_allocation_size_rbs,
            initial_layout=initial,
            select_group=select_group,
        )

    def pair_mu_layers(
        self,
        context: CellScheduleContext,
        result: PriorityResult[TimeDomainSchedOutput],
        ordered_ues: list[int],
        group_source: FrequencyLayout,
    ) -> FrequencySearchState:
        """Evaluate the cell's groups and admit eligible new-data spatial layers.

        Args:
            context: Cell and link inputs supplying HARQ state, OLLA/PF values,
                PHY tables and link adaptation for this slot.
            result: Time-domain output with queue-aligned UE identifiers, buffered
                bits, HARQ status and per-rank channel estimates.
            ordered_ues: Candidate UE order from the shared scheduler interface;
                alignment has already been applied to ``result``.
            group_source: Initial ``FrequencyLayout`` after HARQ restoration and
                SU range selection, including deferred retry identities.

        Returns:
            ``FrequencySearchState`` holding the fixed scoring context, paired
            joint estimates and initially deferred retries. It is iterable over
            available allocation evaluations and must be passed to finalization.
            Pairing does not write the schedule or consume buffered payload.

        Raises:
            ValueError: Layout members, rank estimates or scoring inputs are invalid.
        """
        del ordered_ues
        estimates = result.policy_state.rank_estimates
        search = AllocationSearch(
            estimates,
            ce_error_adjust=self.ce_error_adjust,
            borrow_readonly=True,
            **_evaluation_inputs(context, result),
        )
        return self._pair_layout(context, result, group_source, search)

    def _pair_layout(
        self,
        context: CellScheduleContext,
        result: PriorityResult[TimeDomainSchedOutput],
        group_source: FrequencyLayout,
        search: AllocationSearch,
    ) -> FrequencySearchState:
        """Evaluate and pair a provisional layout using the cell's fixed scoring context."""
        assert result.buffer_bits is not None
        evaluated = search.evaluate_layout(group_source)
        paired = search.pair_layout(
            evaluated,
            ue_ids=result.ue_ids,
            new_processes=context.link.harq.new_process[result.ue_ids],
            buffer_bits=result.buffer_bits,
            harq_status=result.policy_state.harq_status,
            harq=context.link.harq,
        )
        evaluations = tuple(
            evaluation for evaluation in paired.allocations if evaluation is not None
        )
        evaluation = replace(
            paired,
            layout=replace(
                paired.layout, groups=tuple(evaluation.group for evaluation in evaluations)
            ),
            allocations=evaluations,
            new_tb_evaluations=None,
        )
        return FrequencySearchState(search, evaluation, frozenset(group_source.deferred_harq))

    @staticmethod
    def _commit_group(
        context: CellScheduleContext, result: PriorityResult[TimeDomainSchedOutput], group: object
    ) -> None:
        """Defer writeback and preserve the delivered-throughput PF history."""
        del context, result, group

    def finalize_cell(
        self,
        context: CellScheduleContext,
        result: PriorityResult[TimeDomainSchedOutput],
        paired: FrequencySearchState,
    ) -> None:
        """Rebuild after dropped retries, then write the completed transmission layout.

        Each rebuild excludes at least one additional retry for this cell and
        slot, while preserving its HARQ state and next-slot eligibility. Only
        the final layout updates payload budgets or writes transmission parameters.

        Args:
            context: Cell inputs and destination schedule, traffic buffers and
                shared HARQ state. Rejected retries retain their original dates,
                attempt counts, combining history and transmission parameters.
            result: Queue-aligned time-domain estimates and buffered payload in
                bits, reused when rebuilding the provisional frequency layout.
            paired: ``FrequencySearchState`` returned by this cell's pairing pass.
                Its search context is reused for every rebuild and finalization.

        Returns:
            None. Writes the completed cell schedule and frequency-dependent
            precoders, reducing each candidate's buffered demand by its new TB's
            payload. Tracked file payload remains queued until the runtime commits
            the final HARQ parameters; legacy finite buffers are consumed here.
            Persistent HARQ process state is unchanged by this method.

        Raises:
            TypeError: ``paired`` is not a ``FrequencySearchState``.
            ValueError: The layout belongs to another search or final transmission
                parameters disagree with the layout, schedule capacity or HARQ state.
        """
        if not isinstance(paired, FrequencySearchState):
            raise TypeError("baseline scheduler finalization requires FrequencySearchState")
        excluded_harq: frozenset[HarqTransmissionId] = frozenset()
        while True:
            finalized = paired.search.finalize_transmissions(
                paired.evaluation, harq=context.link.harq
            )
            dropped = (
                frozenset(finalized.layout.deferred_harq)
                - paired.initial_deferred_harq
                - excluded_harq
            )
            if not dropped:
                break
            excluded_harq |= dropped
            source = self._build_initial_layout(context, result, excluded_harq=excluded_harq)
            paired = self._pair_layout(context, result, source, paired.search)
        result.harq_deferrals = {
            identity: "invalid_retry_layout_or_estimate"
            if identity in excluded_harq
            else "resource_or_layer_constraints"
            for identity in finalized.layout.deferred_harq
        }
        for row, ue in enumerate(result.ue_ids.tolist()):
            if any(identity.ue_id == ue for identity in result.harq_deferrals):
                result.unserved_reasons[ue] = "deferred_harq"
            elif (
                result.policy_state.harq_status[row] >= 3
                or int(context.link.harq.new_process[ue]) < 0
            ):
                result.unserved_reasons[ue] = "harq_process_unavailable"
            elif not bool((result.policy_state.rank_estimates.tbs[row] > 0).any()):
                result.unserved_reasons[ue] = "no_supported_rank_estimate"
        provisional = {
            member.ue_id
            for group in paired.evaluation.layout.groups
            for member in group.members
            if member.harq is None
        }
        assert finalized.new_tb_evaluations is not None
        retained = {tb.ue_id for tb in finalized.new_tb_evaluations}
        for ue in provisional - retained:
            result.unserved_reasons[ue] = "no_usable_final_tb"
        write_allocations(context, result, finalized)


class _EvaluationInputs(TypedDict):
    layer_limits: LayerLimits
    olla_offsets: torch.Tensor
    delivered_average: torch.Tensor
    illa: ILLA
    phy: PhyParams
    regularization: float
    precoding_size_rbs: int
    target_bler: float


def _evaluation_inputs(
    context: CellScheduleContext, result: PriorityResult[TimeDomainSchedOutput]
) -> _EvaluationInputs:
    """Read fixed slot inputs shared by joint evaluation and finalization."""
    p = context.params
    assert p.phy is not None
    assert isinstance(p.scheduler.parameters, BaselineParameters)
    return {
        "layer_limits": layer_limits_from_params(p, result.policy_state.rank_estimates),
        "olla_offsets": context.link.olla_offsets,
        "delivered_average": context.link.pf_average_tbs,
        "illa": context.illa,
        "phy": p.phy,
        "regularization": p.scheduler.parameters.rzf_regularization,
        "precoding_size_rbs": p.scheduler.parameters.precoding_size_rbs,
        "target_bler": p.target_bler_pdsch,
    }


def _wideband_cqi(reported_sinr: torch.Tensor, reported_rank: torch.Tensor) -> torch.Tensor:
    """Read a UE's wideband CQI from the column for its reported rank.

    CSI-RS broadcasts its wideband CQI across allocations and the reported
    layers; reject a report that does not satisfy that contract.
    """
    ues = torch.arange(reported_sinr.shape[0], device=reported_sinr.device)
    selected = reported_sinr[ues, :, :, reported_rank - 1]
    cqi = selected[:, 0, 0]
    layers = torch.arange(selected.shape[1], device=selected.device)
    reported = layers[None, :, None] < reported_rank[:, None, None]
    if bool(((selected != cqi[:, None, None]) & reported).any()):
        raise ValueError(
            "the baseline scheduler requires wideband CSI-RS CQI broadcast across reported layers"
        )
    return cqi
