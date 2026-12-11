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

"""Whole-TB estimates preserve process identity and physical PRB weighting."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from aerial_sls.link_adaptation.illa import ILLA
from aerial_sls.phy import default_phy_params
from aerial_sls.scheduler.baseline.frequency import nominal_overlaps
from aerial_sls.scheduler.baseline.frequency_evaluation import FrequencyLayoutEvaluation
from aerial_sls.scheduler.baseline.group_evaluation import AllocationEvaluation
from aerial_sls.scheduler.baseline.groups import AllocationGroup, AllocationMember, FrequencyLayout
from aerial_sls.scheduler.baseline.tb_eval import TransportBlockEvaluation, evaluate_transport_block

from ._types import _required
from .test_harq_layout import _transmission

COMPLEX = torch.complex64
REAL = torch.float32


def _transport_block_fixture() -> FrequencyLayoutEvaluation:
    own = AllocationMember(7, 1, 3, 2, 0)
    peer = AllocationMember(2, 0, 0, 1, 0)
    early = AllocationGroup(
        3, 5, (peer, own), nominal_overlaps(3, 5, allocation_size_rbs=16, max_rbs_scheduled=32)
    )
    late = AllocationGroup(
        8, 17, (own, peer), nominal_overlaps(8, 17, allocation_size_rbs=16, max_rbs_scheduled=32)
    )
    evaluations = tuple(
        AllocationEvaluation(
            group=group,
            precoder=torch.zeros(group.prb_length, 4, 3, dtype=COMPLEX),
            sinr=torch.tensor(sinr, dtype=REAL).repeat_interleave(
                torch.tensor([o.prb_length for o in group.frequency_overlaps]), dim=0
            ),
            harq_sinr=torch.tensor(sinr, dtype=REAL).repeat_interleave(
                torch.tensor([o.prb_length for o in group.frequency_overlaps]), dim=0
            ),
            supported_mcs=torch.tensor([1, 1]),
            supported_tbs=torch.tensor([100.0, 100.0], dtype=REAL),
            sum_pf=200.0,
        )
        for group, sinr in [(late, [[20, 8, 1], [6, 3, 1]]), (early, [[1, 4, 2]])]
    )
    return FrequencyLayoutEvaluation(FrequencyLayout((late, early), 32), evaluations)


def _evaluate(state: FrequencyLayoutEvaluation, *, process_id: int = 3) -> TransportBlockEvaluation:
    return evaluate_transport_block(
        state,
        ue_id=7,
        process_id=process_id,
        illa=ILLA(),
        phy=default_phy_params(),
        target_bler=0.1,
    )


def test_transport_block_uses_all_prbs_and_correct_member_columns_despite_different_mu_order() -> (
    None
):
    state = _transport_block_fixture()
    before = [_required(evaluation).sinr.clone() for evaluation in state.allocations]
    samples = torch.tensor([[4, 2]] * 5 + [[20, 8]] * 8 + [[6, 3]] * 9, dtype=REAL)
    mcs, tbs = ILLA.batched_pooled_sinr_to_mcs_to_tbs(
        samples, 2, default_phy_params(), target_bler=0.1, num_physical_prbs=22
    )

    result = _evaluate(state)

    assert (result.ue_id, result.process_id, result.queue_index, result.rank) == (7, 3, 1, 2)
    assert result.group_indices == (1, 0)
    assert result.supported_mcs == int(mcs) and result.supported_tbs == float(tbs)
    assert result.supported_tbs > 0
    for evaluation, original in zip(state.allocations, before, strict=True):
        assert evaluation is not None
        torch.testing.assert_close(evaluation.sinr, original, rtol=0, atol=0)


def test_another_process_of_the_same_ue_is_not_included_in_the_transport_block() -> None:
    state = _transport_block_fixture()
    early = replace(
        state.layout.groups[1], members=(replace(state.layout.groups[1].members[1], process_id=4),)
    )
    assert state.allocations[1] is not None
    evaluation = replace(
        state.allocations[1],
        group=early,
        sinr=state.allocations[1].sinr[:, 1:],
        harq_sinr=state.allocations[1].harq_sinr[:, 1:],
        supported_mcs=state.allocations[1].supported_mcs[1:],
        supported_tbs=state.allocations[1].supported_tbs[1:],
    )
    state = FrequencyLayoutEvaluation(
        replace(state.layout, groups=(state.layout.groups[0], early)),
        (state.allocations[0], evaluation),
    )

    first = _evaluate(state)
    second = _evaluate(state, process_id=4)

    assert first.group_indices == (0,)
    assert second.group_indices == (1,)
    assert first.process_id != second.process_id


def test_missing_allocation_estimate_cannot_silently_shorten_the_combined_evaluation() -> None:
    state = _transport_block_fixture()

    result = _evaluate(replace(state, allocations=(None, state.allocations[1])))

    assert result.group_indices == (1, 0)
    assert result.supported_mcs == -1 and result.supported_tbs == 0


def test_harq_values_are_not_recalculated_by_transport_block_evaluation() -> None:
    state = _transport_block_fixture()
    group = state.layout.groups[0]
    member = replace(
        group.members[0], harq=_transmission(7, 3, [17]).identity, original_allocation_index=0
    )
    group = replace(group, members=(member, group.members[1]))
    state = replace(
        state,
        layout=replace(state.layout, groups=(group, state.layout.groups[1])),
        allocations=(replace(_required(state.allocations[0]), group=group), state.allocations[1]),
    )

    with pytest.raises(ValueError, match="retain their original MCS and TBS"):
        _evaluate(state)


@pytest.mark.parametrize("violation", ["rank", "gap"])
def test_one_transport_block_requires_equal_ranks_and_contiguous_prbs(violation: str) -> None:
    state = _transport_block_fixture()
    group = state.layout.groups[0]
    if violation == "rank":
        group = replace(group, members=(replace(group.members[0], rank=1), group.members[1]))
        message = "common rank"
    else:
        group = replace(group, prb_start=9)
        message = "contiguous physical PRBs"
    state = replace(
        state,
        layout=replace(state.layout, groups=(group, state.layout.groups[1])),
        allocations=(replace(_required(state.allocations[0]), group=group), state.allocations[1]),
    )

    with pytest.raises(ValueError, match=message):
        _evaluate(state)
