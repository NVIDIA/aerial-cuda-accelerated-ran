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

"""Search allocation membership without committing schedule or link state."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import fields, replace
from itertools import pairwise
from typing import TYPE_CHECKING

import torch

from ...harq.transmission import transmission_identity
from ...phy.eesm import eesm_bler
from .adjacency import can_join_allocation
from .frequency_evaluation import FrequencyLayoutEvaluation
from .group_evaluation import AllocationEvaluation, evaluate_allocation
from .groups import AllocationMember
from .pruning import _choose_retained_group, _pruned_groups
from .tb_eval import TransportBlockEvaluation, evaluate_transport_block

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ...harq.transmission import HarqTransmissionId
    from ...link_adaptation.illa import ILLA
    from ...sim_params import PhyParams
    from ...state import HarqState
    from .group_evaluation import ChannelErrorAdjustment
    from .groups import AllocationGroup, FrequencyLayout
    from .limits import LayerLimits
    from .rank_evaluation import RankEstimates


def new_data_candidates(
    layout: FrequencyLayout,
    allocation_index: int,
    *,
    ue_ids: torch.Tensor,
    new_processes: torch.Tensor,
    buffer_bits: torch.Tensor,
    harq_status: torch.Tensor,
    layer_limits: LayerLimits,
) -> tuple[AllocationMember, ...]:
    """Enumerate one possible layer addition per UE, in retained TDS queue order.

    All input vectors are ``(candidate UE,)`` in the same queue order. A new
    member starts at rank one; an existing new-data member proposes its next
    rank. Two due processes or a deferred process exclude new data. HARQ
    members keep their rank and frequency support. `layer_limits` must be resolved
    for the available channel estimates. All allocations of a UE/process must
    keep the same rank and TDS queue row.
    """
    target = layout.groups[allocation_index]
    deferred = {identity.ue_id for identity in layout.deferred_harq}
    candidates = []
    for row, (ue, process, demand, status) in enumerate(
        zip(
            ue_ids.tolist(),
            new_processes.tolist(),
            buffer_bits.tolist(),
            harq_status.tolist(),
            strict=True,
        )
    ):
        if process < 0 or demand <= 0 or status >= 3 or ue in deferred:
            continue
        current = next((member for member in target.members if member.ue_id == ue), None)
        if current is not None:
            if (
                current.harq is not None
                or current.process_id != process
                or current.rank >= layer_limits.per_ue
            ):
                continue
            candidate = replace(current, rank=current.rank + 1)
        else:
            candidate = AllocationMember(ue, row, process, 1, 0.0)
        if (
            _preserves_process_parameters(layout, allocation_index, candidate)
            and _with_added_layer(target, candidate, layer_limits) is not None
            and can_join_allocation(layout, allocation_index, ue_id=ue, process_id=process)
        ):
            candidates.append(candidate)
    return tuple(candidates)


class AllocationSearch:
    """Evaluate, pair, prune and finalize allocations using one fixed scoring context.

    Construct once per cell's allocation search. By default, all scoring
    inputs are snapshotted. A caller can borrow read-only channel estimates and
    PHY tables while still copying mutable OLLA/PF values and policy settings.
    A new context requires a new search and reevaluation of the layout.

    Start with `evaluate_layout()`, add eligible layers with `pair_layout()`,
    then call `finalize_transmissions()` to prune and remove unusable transport
    blocks. `prune_allocations()` exposes the pruning stage independently.
    Each operation accepts only layout estimates produced by the same search.
    Results describe supported transmissions; payload accounting, HARQ updates
    and transmission writeback belong to the caller.
    """

    def __init__(
        self,
        estimates: RankEstimates,
        *,
        layer_limits: LayerLimits,
        olla_offsets: torch.Tensor,
        delivered_average: torch.Tensor,
        illa: ILLA,
        phy: PhyParams,
        regularization: float,
        target_bler: float,
        ce_error_adjust: ChannelErrorAdjustment,
        borrow_readonly: bool = False,
        precoding_size_rbs: int = 1,
    ) -> None:
        """Capture the inputs used to compare candidates during pairing and pruning.

        Args:
            estimates: Rank estimates indexed by the retained UE candidate queue.
            layer_limits: Spatial-layer and UE limits, further bounded by channel dimensions.
            olla_offsets: Linear SINR weights shaped ``(global UE, MU UE count)``.
            delivered_average: PF denominators shaped ``(global UE,)`` in bits per slot.
            illa: Link-adaptation implementation and its settings.
            phy: PHY abstraction tables used for rate and HARQ feasibility estimates.
            regularization: Positive, finite, dimensionless RZF trace multiplier
                applied independently to each candidate channel matrix.
            target_bler: Strict BLER limit for supported rates and original HARQ MCSs.
            ce_error_adjust: Concrete scheduler's adjustment hook. Bound policy state
                is copied; function closures must keep scoring settings immutable.
            borrow_readonly: Share estimates and PHY tables without copying. The caller
                must keep their tensors and containers unchanged until all operations
                using this search have completed.
            precoding_size_rbs: Maximum PRBs sharing a joint precoder, one of
                ``1``, ``2``, ``4``, ``8`` or ``16``; fixed for this search.
        """
        self._search_token = object()
        self._layer_limits = layer_limits.for_estimates(estimates)
        self._estimates = (
            estimates
            if borrow_readonly
            else replace(
                estimates,
                **{f.name: getattr(estimates, f.name).detach().clone() for f in fields(estimates)},
            )
        )
        self._olla_offsets = olla_offsets.detach().clone()
        self._delivered_average = delivered_average.detach().clone()
        self._illa = deepcopy(illa)
        self._phy = phy if borrow_readonly else deepcopy(phy)
        self._regularization = regularization
        self._precoding_size_rbs = precoding_size_rbs
        self._target_bler = target_bler
        self._ce_error_adjust = deepcopy(ce_error_adjust)

    def _validate_state(self, state: FrequencyLayoutEvaluation) -> None:
        """Reject estimates produced by another search or by standalone helpers."""
        if state._search_token is not self._search_token:
            raise ValueError("layout must be evaluated by this search before pairing or pruning")

    def evaluate_allocation(self, group: AllocationGroup) -> AllocationEvaluation | None:
        """Recompute one group's joint estimates using this session's scoring inputs.

        Args:
            group: Occupied physical PRB range, members and nominal-frequency overlaps.

        Returns:
            Joint precoder, SINRs and supported rates, bound to this search;
            `None` if a required channel column or the joint solve is unusable.

        Raises:
            ValueError: Members, overlaps, ranks or PF denominators are invalid.
        """
        evaluation = evaluate_allocation(
            group,
            self._estimates,
            olla_offsets=self._olla_offsets,
            delivered_average=self._delivered_average,
            illa=self._illa,
            phy=self._phy,
            regularization=self._regularization,
            target_bler=self._target_bler,
            ce_error_adjust=self._ce_error_adjust,
            precoding_size_rbs=self._precoding_size_rbs,
        )
        return None if evaluation is None else replace(evaluation, _search_token=self._search_token)

    def evaluate_layout(self, layout: FrequencyLayout) -> FrequencyLayoutEvaluation:
        """Validate layout constraints and bind allocation scores to this search.

        Args:
            layout: Groups and deferred retry identities to evaluate.

        Returns:
            One aligned estimate per group, with `None` for empty groups or
            unavailable joint estimates. Whole-TB estimates are unset.
            Finalization removes unusable processes.

        Raises:
            ValueError: Layer limits are exceeded, or a UE/process has different
                ranks or TDS queue rows across allocations.
        """
        if any(
            not self._layer_limits.allows([member.rank for member in group.members])
            for group in layout.groups
        ):
            raise ValueError("baseline scheduler layout exceeds its spatial-layer or UE limits")
        process_parameters: dict[tuple[int, int], tuple[int, int]] = {}
        for group in layout.groups:
            for member in group.members:
                key = (member.ue_id, member.process_id)
                parameters = (member.rank, member.queue_index)
                if process_parameters.setdefault(key, parameters) != parameters:
                    raise ValueError(
                        f"UE {member.ue_id} process {member.process_id} must use the same "
                        "rank and queue_index across allocations"
                    )
        return FrequencyLayoutEvaluation(
            layout,
            tuple(
                self.evaluate_allocation(group) if group.members else None
                for group in layout.groups
            ),
            _search_token=self._search_token,
        )

    def try_add_layer(
        self,
        state: FrequencyLayoutEvaluation,
        allocation_index: int,
        candidate: AllocationMember,
        *,
        harq: HarqState,
    ) -> FrequencyLayoutEvaluation | None:
        """Accept a layer only when PF improves and original HARQ MCSs remain usable.

        The caller supplies an eligible candidate; this search enforces layer caps.
        Rejection returns `None`; acceptance replaces only the target group and
        its evaluation. Shared HARQ state supplies current process identities
        and retained TB parameters and is never modified here.

        Args:
            state: Layout evaluated by this search.
            allocation_index: Group position in the layout and its aligned estimates.
            candidate: Eligible UE/process with the proposed rank and TDS queue row.
            harq: Shared HARQ state, read only for feasibility checks.

        Returns:
            Updated layout and allocation estimates with whole-TB estimates
            unset, or `None` if the addition is rejected.

        Raises:
            ValueError: The state was not evaluated by this search.
        """
        self._validate_state(state)
        before = state.allocations[allocation_index]
        if before is None:
            return None
        if not _preserves_process_parameters(
            state.layout, allocation_index, candidate
        ) or not can_join_allocation(
            state.layout, allocation_index, ue_id=candidate.ue_id, process_id=candidate.process_id
        ):
            return None
        group = _with_added_layer(
            state.layout.groups[allocation_index],
            candidate,
            self._layer_limits,
        )
        if group is None:
            return None
        position = next(
            i for i, member in enumerate(group.members) if member.ue_id == candidate.ue_id
        )
        after = self.evaluate_allocation(group)
        if (
            after is None
            or after.sum_pf <= before.sum_pf
            or not bool(after.supported_tbs[position] > 0)
        ):
            return None
        groups = list(state.layout.groups)
        groups[allocation_index] = group
        allocations = list(state.allocations)
        allocations[allocation_index] = after
        proposed = FrequencyLayoutEvaluation(
            replace(state.layout, groups=tuple(groups)),
            tuple(allocations),
            _search_token=self._search_token,
        )
        if any(
            not supports_harq_transmission(
                proposed, member.harq, harq=harq, phy=self._phy, target_bler=self._target_bler
            )
            for member in group.members
            if member.harq is not None
        ):
            return None
        return proposed

    def evaluate_transport_block(
        self, state: FrequencyLayoutEvaluation, *, ue_id: int, process_id: int
    ) -> TransportBlockEvaluation:
        """Estimate one new TB using this session's PHY and link-adaptation settings.

        Args:
            state: Layout evaluated by this search.
            ue_id: Global UE identifier.
            process_id: New-data HARQ process identifier for that UE.

        Returns:
            Common supported MCS and total TBS in bits across the process's groups;
            MCS -1 and TBS zero if the transmission is unsupported.

        Raises:
            ValueError: The state belongs to another search, or the selected process
                is absent, is a retry, or lacks contiguous PRBs with one rank and TDS row.
        """
        self._validate_state(state)
        return evaluate_transport_block(
            state,
            ue_id=ue_id,
            process_id=process_id,
            illa=self._illa,
            phy=self._phy,
            target_bler=self._target_bler,
        )

    def supports_harq(
        self, state: FrequencyLayoutEvaluation, identity: HarqTransmissionId, *, harq: HarqState
    ) -> bool:
        """Check live HARQ identity and raw SINR with this session's PHY settings.

        Args:
            state: Layout evaluated by this search.
            identity: Original transmission identity of the retry being checked.
            harq: Shared process state and allocation history, read only.

        Returns:
            Whether the complete retry retains its rank and allocation widths and
            supports its stored MCS before OLLA and channel-error adjustment.

        Raises:
            ValueError: The state was not evaluated by this search.
        """
        self._validate_state(state)
        return supports_harq_transmission(
            state, identity, harq=harq, phy=self._phy, target_bler=self._target_bler
        )

    def pair_layout(
        self,
        state: FrequencyLayoutEvaluation,
        *,
        ue_ids: torch.Tensor,
        new_processes: torch.Tensor,
        buffer_bits: torch.Tensor,
        harq_status: torch.Tensor,
        harq: HarqState,
    ) -> FrequencyLayoutEvaluation:
        """Visit allocations in frequency order and admit one layer at a time.

        Candidate vectors follow the TDS queue. After each accepted layer, restart
        that queue against the updated layout; stop when no candidate passes.
        Processes with unavailable joint estimates are removed before admission.
        Spatial limits bound the loop. PF averages and OLLA offsets stay fixed.
        This operation does not prune allocations or write transmission state.

        Args:
            state: Layout evaluated by this search.
            ue_ids: Global UE identifiers in retained TDS queue order.
            new_processes: Available new-data process IDs; negative entries exclude UEs.
            buffer_bits: Buffered demand in bits, in the same queue order.
            harq_status: HARQ status in the same queue order; three excludes new data.
            harq: Shared HARQ state, read only for feasibility checks.

        Returns:
            The layout and joint estimates after all accepted layer additions.

        Raises:
            ValueError: The state was not evaluated by this search.
        """
        state = self._remove_failed_allocations(state, harq=harq)
        for index in sorted(
            range(len(state.layout.groups)), key=lambda i: state.layout.groups[i].prb_start
        ):
            while True:
                candidates = new_data_candidates(
                    state.layout,
                    index,
                    ue_ids=ue_ids,
                    new_processes=new_processes,
                    buffer_bits=buffer_bits,
                    harq_status=harq_status,
                    layer_limits=self._layer_limits,
                )
                for candidate in candidates:
                    proposed = self.try_add_layer(
                        state,
                        index,
                        candidate,
                        harq=harq,
                    )
                    if proposed is not None:
                        state = proposed
                        break
                else:
                    break
        return state

    def prune_allocations(
        self,
        state: FrequencyLayoutEvaluation,
        *,
        harq: HarqState,
    ) -> FrequencyLayoutEvaluation:
        """Compare each new TB's combined TBS with its largest allocation-local TBS.

        Visit processes once in TDS order, then process-ID order. A strict increase
        retains the run; otherwise try the best individual allocation, breaking
        ties by lowest physical PRB. Preserve the full run if pruning would break
        UE contiguity, invalidate joint evaluation or lose original HARQ support.
        The rule also applies to new data beside the same UE's retransmission.

        Later decisions use refreshed joint estimates. Final whole-TB estimates
        are recalculated after the pass, without another comparison or refill.
        No persistent link state, OLLA offset, or PF average is changed.

        Args:
            state: Paired layout evaluated by this search.
            harq: Shared HARQ state, read only for feasibility checks.

        Returns:
            The retained layout and joint estimates, with whole-TB estimates
            populated. These may still describe unsupported new transmissions.

        Raises:
            ValueError: The state was not evaluated by this search.
        """
        self._validate_state(state)
        rows = {
            (member.ue_id, member.process_id): member.queue_index
            for group in state.layout.groups
            for member in group.members
            if member.harq is None
        }
        ordered_block_keys = sorted(rows, key=lambda key: (rows[key], key[1]))
        for ue_id, process_id in ordered_block_keys:
            combined = self.evaluate_transport_block(state, ue_id=ue_id, process_id=process_id)
            group_index = _choose_retained_group(state, combined)
            if group_index is None:
                continue
            proposed = self.try_retain_single_allocation(
                state,
                group_index=group_index,
                ue_id=ue_id,
                process_id=process_id,
                harq=harq,
            )
            if proposed is not None:
                state = proposed
        return replace(state, new_tb_evaluations=self._evaluate_new_tbs(state, ordered_block_keys))

    def _evaluate_new_tbs(
        self, state: FrequencyLayoutEvaluation, ordered_block_keys: Sequence[tuple[int, int]]
    ) -> tuple[TransportBlockEvaluation, ...]:
        """Reevaluate each new TB against the final layout in the supplied order."""
        return tuple(
            self.evaluate_transport_block(state, ue_id=ue_id, process_id=process_id)
            for ue_id, process_id in ordered_block_keys
        )

    def try_retain_single_allocation(
        self,
        state: FrequencyLayoutEvaluation,
        group_index: int,
        *,
        ue_id: int,
        process_id: int,
        harq: HarqState,
    ) -> FrequencyLayoutEvaluation | None:
        """Keep one allocation of a new TB and recompute groups that lose that member.

        The caller chooses the retained allocation. This operation preserves the
        UE's contiguous PRB union and every other process's membership. Empty groups
        remain at their original positions with no evaluation. Reject an invalid
        solve or loss of original-MCS support for any affected HARQ transmission.
        Rejection returns `None` and leaves all input records and tensors unchanged.

        Args:
            state: Layout evaluated by this search.
            group_index: Position in ``state.layout.groups`` and aligned
                ``state.allocations`` of the group to retain for this process.
            ue_id: Global identifier of the UE whose new TB is being pruned.
            process_id: New-data HARQ process identifier for that UE.
            harq: Shared HARQ state, read only for feasibility checks.

        Returns:
            Updated joint estimates with whole-TB estimates unset, or `None`
            if pruning is infeasible.

        Raises:
            IndexError: The group index is outside the layout.
            ValueError: The state belongs to another search, the retained group does
                not contain the process, or the process is a retransmission.
        """
        self._validate_state(state)
        groups, changed = _pruned_groups(state, group_index, ue_id, process_id)
        intervals = sorted(
            (group.prb_start, group.prb_start + group.prb_length)
            for group in groups
            if any(member.ue_id == ue_id for member in group.members)
        )
        if any(left[1] != right[0] for left, right in pairwise(intervals)):
            return None
        evaluations = list(state.allocations)
        affected_harq = set()
        for changed_group_index in changed:
            group = groups[changed_group_index]
            evaluations[changed_group_index] = None
            if not group.members:
                continue
            evaluations[changed_group_index] = self.evaluate_allocation(group)
            if evaluations[changed_group_index] is None:
                return None
            affected_harq.update(member.harq for member in group.members if member.harq is not None)
        proposed = FrequencyLayoutEvaluation(
            replace(state.layout, groups=groups),
            tuple(evaluations),
            _search_token=self._search_token,
        )
        if any(not self.supports_harq(proposed, original, harq=harq) for original in affected_harq):
            return None
        return proposed

    def _remove_failed_allocations(
        self, state: FrequencyLayoutEvaluation, *, harq: HarqState
    ) -> FrequencyLayoutEvaluation:
        """Omit whole processes touching an allocation with no usable joint estimate.

        Empty ranges stay idle. HARQ state is unchanged, and omitted retries
        remain deferred. A deferred retry also removes that UE's new TB.
        Reevaluation continues while another group is unusable.

        Args:
            state: Layout evaluated by this search.
            harq: Shared HARQ state, read only for feasibility checks.

        Returns:
            Refreshed estimates with unusable processes removed from all groups.

        Raises:
            ValueError: The state was not evaluated by this search.
        """
        self._validate_state(state)
        while True:
            omitted = {
                (member.ue_id, member.process_id)
                for group, evaluation in zip(state.layout.groups, state.allocations, strict=True)
                if evaluation is None
                for member in group.members
            }
            if not omitted:
                return state
            state = self._remove_processes(state, omitted, harq=harq)

    def finalize_transmissions(
        self, state: FrequencyLayoutEvaluation, *, harq: HarqState
    ) -> FrequencyLayoutEvaluation:
        """Finalize usable transport blocks without refilling released PRBs.

        Processes with unavailable joint estimates are removed before pruning.
        Removing a whole process refreshes the remaining joint estimates; it
        does not repeat pruning or add layers. A deferred retry also removes
        that UE's new TB. Valid retries retain their original MCS even when
        its predicted BLER exceeds the new-transmission target. New TBs with
        MCS -1 are removed, while MCS 0 is a valid selection. This operation
        does not consume payload or modify shared HARQ state.

        Args:
            state: Layout evaluated by this search, with unavailable estimates allowed.
            harq: Shared HARQ state, read only for feasibility checks.

        Returns:
            Final joint estimates and supported parameters for each usable new TB.

        Raises:
            ValueError: The state was not evaluated by this search.
        """
        state = self._remove_failed_allocations(state, harq=harq)
        result = self.prune_allocations(state, harq=harq)
        while True:
            assert result.new_tb_evaluations is not None
            omitted = {
                (tb.ue_id, tb.process_id)
                for tb in result.new_tb_evaluations
                if tb.supported_mcs < 0
            }
            omitted.update(self._invalid_retries(result, harq=harq))
            if not omitted:
                return result
            state = self._remove_processes(result, omitted, harq=harq)
            state = self._remove_failed_allocations(state, harq=harq)
            rows = {
                (member.ue_id, member.process_id): member.queue_index
                for group in state.layout.groups
                for member in group.members
                if member.harq is None
            }
            keys = sorted(rows, key=lambda key: (rows[key], key[1]))
            result = replace(state, new_tb_evaluations=self._evaluate_new_tbs(state, keys))

    def _remove_processes(
        self, state: FrequencyLayoutEvaluation, omitted: set[tuple[int, int]], *, harq: HarqState
    ) -> FrequencyLayoutEvaluation:
        """Remove complete processes and defer retries with invalid restored resources."""
        while True:
            updated = self.evaluate_layout(_without_processes(state, omitted))
            invalid_retries = self._invalid_retries(updated, harq=harq)
            if not invalid_retries:
                return updated
            omitted = omitted | invalid_retries

    def _is_valid_harq_retry(
        self, state: FrequencyLayoutEvaluation, identity: HarqTransmissionId, *, harq: HarqState
    ) -> bool:
        """Check retry identity, resources and estimates independently of the BLER target."""
        return _validated_harq_sinr(state, identity, harq=harq, phy=self._phy) is not None

    def _invalid_retries(
        self, state: FrequencyLayoutEvaluation, *, harq: HarqState
    ) -> set[tuple[int, int]]:
        """Identify retries with invalid identity, restored resources or channel estimates."""
        identities = {
            member.harq
            for group in state.layout.groups
            for member in group.members
            if member.harq is not None
        }
        return {
            (identity.ue_id, identity.process_id)
            for identity in identities
            if not self._is_valid_harq_retry(state, identity, harq=harq)
        }


def _without_processes(
    state: FrequencyLayoutEvaluation, omitted: set[tuple[int, int]]
) -> FrequencyLayout:
    """Remove omitted TBs and new TBs of UEs with a deferred retry."""
    deferred = set(state.layout.deferred_harq)
    deferred.update(
        member.harq
        for group in state.layout.groups
        for member in group.members
        if (member.ue_id, member.process_id) in omitted and member.harq is not None
    )
    deferred_ues = {identity.ue_id for identity in deferred}
    groups = tuple(
        replace(
            group,
            members=tuple(
                member
                for member in group.members
                if (member.ue_id, member.process_id) not in omitted
                and not (member.harq is None and member.ue_id in deferred_ues)
            ),
        )
        for group in state.layout.groups
    )
    return replace(
        state.layout,
        groups=groups,
        deferred_harq=tuple(
            sorted(
                deferred,
                key=lambda identity: (identity.ue_id, identity.process_id, identity.initial_slot),
            )
        ),
    )


def _preserves_process_parameters(
    layout: FrequencyLayout, allocation_index: int, candidate: AllocationMember
) -> bool:
    """Preserve the rank and TDS row of this UE/process's other allocations."""
    return all(
        (member.rank, member.queue_index) == (candidate.rank, candidate.queue_index)
        for index, group in enumerate(layout.groups)
        if index != allocation_index
        for member in group.members
        if (member.ue_id, member.process_id) == (candidate.ue_id, candidate.process_id)
    )


def _with_added_layer(
    group: AllocationGroup, candidate: AllocationMember, layer_limits: LayerLimits
) -> AllocationGroup | None:
    """Build a one-layer extension without changing a HARQ member's rank."""
    if candidate.harq is not None or not 1 <= candidate.rank <= layer_limits.per_ue:
        return None
    members = list(group.members)
    position = next(
        (i for i, member in enumerate(members) if member.ue_id == candidate.ue_id), len(members)
    )
    if position == len(members):
        if candidate.rank != 1:
            return None
        members.append(candidate)
    else:
        current = members[position]
        if current.harq is not None or candidate.rank != current.rank + 1:
            return None
        members[position] = replace(current, rank=candidate.rank)
    if not layer_limits.allows([member.rank for member in members]):
        return None
    return replace(group, members=tuple(members))


def supports_harq_transmission(
    state: FrequencyLayoutEvaluation,
    identity: HarqTransmissionId,
    *,
    harq: HarqState,
    phy: PhyParams,
    target_bler: float,
) -> bool:
    """Protect a retained retry when evaluating a change to its MU partners.

    Pool unweighted post-RZF SINR over occupied PRBs and layers and test the
    stored MCS independently of OLLA. This check predicts BLER using only the
    proposed retransmission's SINR. It does not account for HARQ combining with
    earlier attempts, which can improve decoding at the receiver. It must not
    veto an otherwise valid retry.

    Args:
        state: Evaluated layout containing the complete restored transmission.
        identity: UE, process and initial slot identifying the retained TB.
        harq: Shared process parameters and original allocation history, read only.
        phy: PHY abstraction tables and MCS calibration.
        target_bler: Strict maximum predicted BLER for the proposed layout change.

    Returns:
        True if identity, rank, widths and estimates are valid and the retained
        MCS meets the target across the complete transmission; False otherwise.
    """
    sinr = _validated_harq_sinr(state, identity, harq=harq, phy=phy)
    if sinr is None:
        return False
    ue, process = identity.ue_id, identity.process_id
    rank = int(harq.rank[ue, process])
    mcs = int(harq.mcs[ue, process])
    assert harq.allocation_history is not None
    original = harq.allocation_history.get(identity)
    assert original is not None
    bler = eesm_bler(
        sinr.reshape(-1),
        phy.eesm_tables,
        rank,
        1,
        num_physical_prbs=sum(allocation.prb_length for allocation in original.allocations),
    )
    return bool(bler[mcs] < target_bler)


def _validated_harq_sinr(
    state: FrequencyLayoutEvaluation,
    identity: HarqTransmissionId,
    *,
    harq: HarqState,
    phy: PhyParams,
) -> torch.Tensor | None:
    """Return linear ``(physical PRB, layer)`` SINR for a valid retry, or None."""
    ue, process = identity.ue_id, identity.process_id
    if (
        not bool(harq.process_occupied[ue, process])
        or harq.allocation_history is None
        or transmission_identity(harq, ue, process) != identity
    ):
        return None
    original = harq.allocation_history.get(identity)
    if original is None:
        return None
    rank = int(harq.rank[ue, process])
    mcs = int(harq.mcs[ue, process])
    samples = []
    restored = set()
    for group, evaluation in zip(state.layout.groups, state.allocations, strict=True):
        for position, member in enumerate(group.members):
            if member.harq == identity:
                index = member.original_allocation_index
                if (
                    evaluation is None
                    or index is None
                    or index in restored
                    or not 0 <= index < len(original.allocations)
                    or member.rank != rank
                    or group.prb_length != original.allocations[index].prb_length
                ):
                    return None
                restored.add(index)
                samples.append(evaluation.member_sinr_by_prb(position, harq=True))
    if (
        not samples
        or len(restored) != len(original.allocations)
        or not 0 <= mcs < phy.beta_values.numel()
    ):
        return None
    sinr = torch.cat(samples, dim=0)
    if not bool(torch.isfinite(sinr).all() & (sinr >= 0).all()):
        return None
    return sinr
