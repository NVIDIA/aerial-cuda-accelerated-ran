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

"""Concrete greedy proportional-fair scheduler orchestration."""

from __future__ import annotations

from collections.abc import Iterator

import torch

from ...harq.transmission import transmission_identity
from ..model import CellScheduleContext, PriorityResult, ScheduledGroup, SchedulerModel
from .algorithm import (
    _align_candidates,
    _assert_supported_bf_config,
    _candidate_metrics,
    _CandidateQueue,
    _Cell,
    _classify_harq,
    _collect_active_ues,
    _greedy_pair,
    _postprocess,
)
from .config import GreedyParameters, validate_srs_channel_runtime

__all__ = ["GreedyPfScheduler"]


class GreedyPfScheduler(SchedulerModel[_Cell, range, Iterator[ScheduledGroup]]):
    """Greedy MU-MIMO proportional-fair scheduler for RAT 0."""

    def validate_policy(self, context: CellScheduleContext) -> None:
        """Check PHY availability and the reports required by the selected channel model.

        Args:
            context: Cell scheduling inputs, including policy settings and live
                downlink views of configured feedback sources.

        Returns:
            None. Valid inputs are left unchanged.

        Raises:
            ValueError: PHY tables or required reciprocal SRS measurements are
                unavailable, or hybrid estimation lacks downlink-only TDD and CSI-RS.
            NotImplementedError: The quality-report layout or PHY abstraction
                method is unsupported.
        """
        assert isinstance(context.params.scheduler.parameters, GreedyParameters)
        _assert_supported_bf_config(context.params)
        if context.params.phy is None:
            raise ValueError("scheduler PHY abstraction tables are unavailable")
        if context.params.scheduler.parameters.use_srs_channel:
            validate_srs_channel_runtime(context.params)
            for source in ("csirs", "srs"):
                if source not in context.feedback:
                    raise ValueError(
                        f"greedy use_srs_channel requires an available {source!r} scheduling report"
                    )
            report = context.feedback["srs"]
            if report.direction != "dl" or report.singular_values is None:
                raise ValueError("greedy SRS channels require a reciprocal downlink SRS report")

    def compute_priorities(self, context: CellScheduleContext) -> PriorityResult[_Cell] | None:
        """Estimate candidate rates and construct the cell's scheduling priorities.

        Args:
            context: Cell inputs with global UE identifiers, prepared HARQ state,
                linear OLLA weights and downlink feedback reports.

        Returns:
            Priorities and working state for eligible UEs, in their original
            order, or None when this cell has no active UE. Hybrid estimation
            retains full-power PRB channel columns and linear SINR samples;
            the PF throughput accumulator remains globally UE-indexed.

        Raises:
            ValueError: HARQ state has not been prepared or the feedback tensor
                shapes, rank values or channel normalization inputs are invalid.
        """
        assert isinstance(context.params.scheduler.parameters, GreedyParameters)
        assert context.params.dl_report_source is not None
        c = _Cell(
            context.params,
            context.link,
            context.num_valid_slots,
            context.feedback[context.params.dl_report_source],
            context.illa,
            srs_report=(
                context.feedback["srs"]
                if context.params.scheduler.parameters.use_srs_channel
                else None
            ),
        )
        if not _collect_active_ues(c, context.serving_cell_ues, context.cell):
            return None
        _candidate_metrics(c)
        _classify_harq(c)
        ue_ids = c.eligible_ues_t
        priorities = c.tbss_sel[0] / (c.sched_tbs_local[ue_ids] ** c.alpha)
        is_harq = (c.link.harq.due_processes[ue_ids] >= 0).any(dim=1)
        return PriorityResult(
            ue_ids=ue_ids,
            priorities=priorities,
            is_harq=is_harq,
            rolling_pf=c.sched_tbs_local,
            policy_state=c,
            max_total_ues=context.params.scheduler.max_total_ues,
            harq_deferrals={
                transmission_identity(
                    context.link.harq, ue, process
                ): "resource_or_layer_constraints"
                for ue, process in c.deferred_retries
            },
        )

    def align_policy_state(self, state: _Cell, order: torch.Tensor) -> None:
        """Align greedy's UE-local working arrays with its priority order."""
        _align_candidates(state, order)

    def init_mu_groups(
        self, context: CellScheduleContext, result: PriorityResult[_Cell], ordered_ues: list[int]
    ) -> range:
        """Return allocation indices in scheduling order."""
        del context, ordered_ues
        return range(result.policy_state.n_alloc)

    def pair_mu_layers(
        self,
        context: CellScheduleContext,
        result: PriorityResult[_Cell],
        ordered_ues: list[int],
        group_source: range,
    ) -> Iterator[ScheduledGroup]:
        """Yield greedy groups and finalize per-UE state after all commits."""
        c = result.policy_state
        queue_positions = {ue: position for position, ue in enumerate(ordered_ues)}
        retained_eligible_ues = [ue for ue in c.eligible_ues if ue in queue_positions]
        queue = _CandidateQueue(
            tuple(ordered_ues),
            result.ue_ids,
            tuple(queue_positions[ue] for ue in retained_eligible_ues),
        )
        for i_prbg in group_source:
            group = _greedy_pair(c, queue, i_prbg)
            if group is not None:
                yield group
        _postprocess(c, queue, context.cell)
