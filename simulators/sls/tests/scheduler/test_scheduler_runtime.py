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

from __future__ import annotations

from typing import Any, NoReturn, cast

import pytest
import torch

import aerial_sls as sls
from aerial_sls.feedback.process import CsiSource, SchedulerFeedback
from aerial_sls.harq import prepare_harq_for_scheduling
from aerial_sls.harq.transmission import HarqTransmissionId, record_transmission
from aerial_sls.link_adaptation import (
    ILLA,
)
from aerial_sls.scheduler.greedy.model import GreedyPfScheduler
from aerial_sls.scheduler.model import CellScheduleContext

from .test_scheduler import _params, _rank1_all_allocations, _state

REAL = torch.float32


class _IndependentILLA(ILLA):
    def select_mcs(self, bler: torch.Tensor, target: float) -> int:
        supported = (bler < target).nonzero(as_tuple=True)[0]
        return int(supported[-1]) if supported.numel() else -1

    def select_mcs_batched(self, bler: torch.Tensor, target: float) -> torch.Tensor:
        indices = torch.arange(bler.shape[-1], dtype=REAL, device=bler.device)
        return torch.where(bler < target, indices, -1).amax(dim=-1)


def _reject_class_level_illa(*_args: Any, **_kwargs: Any) -> NoReturn:
    raise AssertionError("Greedy PF bypassed the scheduling-context ILLA")


def test_greedy_model_missing_phy_preserves_schedule_and_precoder() -> None:
    params = _params(num_ues=1)
    params.phy = None
    link = _state(num_ues=1)
    link.schedule.served_ues[0, 0, 0] = 99
    link.schedule.served_processes[0, 0, 0] = 2
    link.schedule.rank[0, 0, 0, 0] = 2
    link.schedule.mcs[0, 0, 0, 0] = 17
    link.schedule.tbs[0, 0, 0, 0] = 1234.0
    link.tx_precoder[0, 0, 0, 0] = torch.tensor(1.0 + 2.0j)

    with pytest.raises(ValueError, match="scheduler PHY abstraction tables are unavailable"):
        GreedyPfScheduler().schedule_cell(
            CellScheduleContext(
                params=params,
                link=link,
                serving_cell_ues=torch.zeros(1, dtype=REAL),
                cell=0,
                num_valid_slots=0,
                feedback=SchedulerFeedback(
                    {cast(CsiSource, params.dl_report_source): link._test_report}
                ),
                illa=ILLA(),
            )
        )

    assert int(link.schedule.served_ues[0, 0, 0]) == 99
    assert int(link.schedule.served_processes[0, 0, 0]) == 2
    assert int(link.schedule.rank[0, 0, 0, 0]) == 2
    assert int(link.schedule.mcs[0, 0, 0, 0]) == 17
    assert float(link.schedule.tbs[0, 0, 0, 0]) == 1234.0
    assert complex(link.tx_precoder[0, 0, 0, 0]) == torch.tensor(1.0 + 2.0j)


def test_greedy_passes_priority_order_to_pairing_without_rewriting_eligible_ues() -> None:
    params = _params(num_ues=2, n_alloc=1)
    link = _state(num_ues=2, n_alloc=1)
    _rank1_all_allocations(link, 0, sinr=1.0, basis=0)
    _rank1_all_allocations(link, 1, sinr=30.0, basis=0)
    prepare_harq_for_scheduling(link.harq, range(2), 1, enabled=True)

    result = GreedyPfScheduler().schedule_cell(
        CellScheduleContext(
            params=params,
            link=link,
            serving_cell_ues=torch.zeros(2, dtype=REAL),
            cell=0,
            num_valid_slots=0,
            feedback=SchedulerFeedback(
                {cast(CsiSource, params.dl_report_source): link._test_report}
            ),
            illa=ILLA(),
        )
    )

    assert result is not None
    assert result.queue_order == (1, 0)
    assert result.ue_ids.tolist() == [1, 0]
    assert result.policy_state.eligible_ues == [0, 1]
    assert result.policy_state.eligible_ues_t is not None
    assert result.policy_state.eligible_ues_t.tolist() == [0, 1]
    assert result.policy_state.tbss_sel is not None
    assert result.policy_state.tbss_sel[0, 0] > result.policy_state.tbss_sel[0, 1]
    assert int(link.schedule.served_ues[0, 0, 0]) == 1


def test_greedy_trims_the_priority_queue_with_the_common_total_ue_limit() -> None:
    params = _params(num_ues=3, n_alloc=1)
    params.scheduler = sls.Scheduler(max_total_ues=2)
    link = _state(num_ues=3, n_alloc=1)
    for ue, sinr in enumerate((1.0, 20.0, 30.0)):
        _rank1_all_allocations(link, ue, sinr=sinr, basis=0)
    prepare_harq_for_scheduling(link.harq, range(3), 1, enabled=True)

    result = GreedyPfScheduler().schedule_cell(
        CellScheduleContext(
            params=params,
            link=link,
            serving_cell_ues=torch.zeros(3, dtype=REAL),
            cell=0,
            num_valid_slots=0,
            feedback=SchedulerFeedback(
                {cast(CsiSource, params.dl_report_source): link._test_report}
            ),
            illa=ILLA(),
        )
    )

    assert result is not None
    assert result.queue_order == (2, 1)
    assert result.ue_ids.tolist() == [2, 1]
    assert result.eligible_ue_info is not None
    assert result.eligible_ue_info.ue_ids.tolist() == [0, 1, 2]


def test_greedy_limits_each_mu_group_without_rejecting_a_larger_candidate_queue() -> None:
    params = _params(num_ues=3, n_alloc=1)
    params.scheduler = sls.Scheduler(max_total_ues=3)
    link = _state(num_ues=3, n_alloc=1)
    link.schedule.served_ues = link.schedule.served_ues[:, :2].clone()
    link.schedule.served_processes = link.schedule.served_processes[:, :2].clone()
    link.schedule.rank = link.schedule.rank[:, :, :2].clone()
    link.schedule.mcs = link.schedule.mcs[:, :, :2].clone()
    link.schedule.tbs = link.schedule.tbs[:, :, :2].clone()
    for ue, basis in enumerate((0, 1, 2)):
        _rank1_all_allocations(link, ue, sinr=30.0, basis=basis)
    prepare_harq_for_scheduling(link.harq, range(3), 1, enabled=True)

    result = GreedyPfScheduler().schedule_cell(
        CellScheduleContext(
            params=params,
            link=link,
            serving_cell_ues=torch.zeros(3, dtype=REAL),
            cell=0,
            num_valid_slots=0,
            feedback=SchedulerFeedback(
                {cast(CsiSource, params.dl_report_source): link._test_report}
            ),
            illa=ILLA(),
        )
    )

    assert result is not None
    assert len(result.queue_order) == 3
    assert int((link.schedule.served_ues[0, :, 0] >= 0).sum()) == 2


def test_greedy_defers_retransmissions_beyond_the_mu_group_capacity() -> None:
    params = _params(num_ues=3, n_alloc=1)
    params.scheduler = sls.Scheduler(max_total_ues=2)
    link = _state(num_ues=3, n_alloc=1)
    link.schedule.served_ues = link.schedule.served_ues[:, :2].clone()
    link.schedule.served_processes = link.schedule.served_processes[:, :2].clone()
    link.schedule.rank = link.schedule.rank[:, :, :2].clone()
    link.schedule.mcs = link.schedule.mcs[:, :, :2].clone()
    link.schedule.tbs = link.schedule.tbs[:, :, :2].clone()
    slot = 5
    for ue in range(3):
        _rank1_all_allocations(link, ue, sinr=30.0, basis=ue)
        assert params.phy is not None
        coded_tbs = float(params.phy.tbs[7, 0, 0])
        record_transmission(
            link.harq, ue, 0, slot=0, rank=1, mcs=7, coded_tbs=coded_tbs, payload_bits=coded_tbs
        )
        link.harq.num_attempts[ue, 0] = 1
        link.harq.retransmission_slots[ue, 0, 0] = slot
        link.harq.allocation_mask[ue, 0, 0] = True
    prepare_harq_for_scheduling(link.harq, range(3), slot, enabled=True)

    before = {
        name: value.clone() for name, value in vars(link.harq).items() if torch.is_tensor(value)
    }
    result = GreedyPfScheduler().schedule_cell(
        CellScheduleContext(
            params=params,
            link=link,
            serving_cell_ues=torch.zeros(3, dtype=REAL),
            cell=0,
            num_valid_slots=0,
            feedback=SchedulerFeedback(
                {cast(CsiSource, params.dl_report_source): link._test_report}
            ),
            illa=ILLA(),
        )
    )

    assert result is not None
    assert len(result.queue_order) == 3
    assert link.schedule.served_ues[0, :, 0].tolist() == [0, 1]
    assert result.harq_deferrals == {HarqTransmissionId(2, 0, 0): "resource_or_layer_constraints"}
    for name, value in before.items():
        torch.testing.assert_close(getattr(link.harq, name), value, rtol=0, atol=0)


@pytest.mark.parametrize("ue_ids", [(0, 1, 2), (2, 5, 7)])
@pytest.mark.parametrize("second_sinr, winner", [(30.0, 0), (100.0, 1)])
def test_greedy_seed_preserves_eligible_order_for_allocation_ties(
    ue_ids: tuple[int, int, int], second_sinr: float, winner: int
) -> None:
    """Equal allocation scores retain eligible order despite a different slot queue."""
    num_ues = max(ue_ids) + 1
    params = _params(num_ues=num_ues, n_alloc=2)
    link = _state(num_ues=num_ues, n_alloc=2)
    link.traffic.active_mask[:] = False
    link.traffic.active_mask[list(ue_ids)] = True
    for ue, sinr in zip(ue_ids, (1.0, 20.0, 30.0), strict=True):
        _rank1_all_allocations(link, ue, sinr=sinr, basis=0)
    assert link._test_report.reported_sinr is not None
    link._test_report.reported_sinr[list(ue_ids), 0, 1, 0] = torch.tensor(
        [30.0, second_sinr, 1.0], dtype=REAL
    )
    prepare_harq_for_scheduling(link.harq, range(num_ues), 1, enabled=True)

    result = GreedyPfScheduler().schedule_cell(
        CellScheduleContext(
            params=params,
            link=link,
            serving_cell_ues=torch.zeros(num_ues, dtype=REAL),
            cell=0,
            num_valid_slots=0,
            feedback=SchedulerFeedback(
                {cast(CsiSource, params.dl_report_source): link._test_report}
            ),
            illa=ILLA(),
        )
    )

    assert result is not None
    assert result.queue_order == tuple(reversed(ue_ids))
    assert result.ue_ids.tolist() == list(result.queue_order)
    assert result.policy_state.eligible_ues == list(ue_ids)
    assert link.schedule.served_ues[0, 0].tolist() == [ue_ids[2], ue_ids[winner]]
    assert bool((link.schedule.served_ues[0, 1:] == -1).all())


@pytest.mark.parametrize("mu_weight, winner", [(20.0, 0), (10.0, 1)])
def test_greedy_mu_addition_preserves_eligible_order_for_equal_scores(
    mu_weight: float, winner: int
) -> None:
    """Equal MU scores use eligible order; a larger score still takes precedence."""
    params = _params(num_ues=3, n_alloc=1)
    link = _state(num_ues=3, n_alloc=1)
    _rank1_all_allocations(link, 0, sinr=1.0, basis=1)
    _rank1_all_allocations(link, 1, sinr=20.0, basis=1)
    _rank1_all_allocations(link, 2, sinr=30.0, basis=0)
    # The two-UE OLLA weight equalizes the candidate SINRs when mu_weight is 20.
    link.olla_offsets[0, 1] = mu_weight
    prepare_harq_for_scheduling(link.harq, range(3), 1, enabled=True)

    result = GreedyPfScheduler().schedule_cell(
        CellScheduleContext(
            params=params,
            link=link,
            serving_cell_ues=torch.zeros(3, dtype=REAL),
            cell=0,
            num_valid_slots=0,
            feedback=SchedulerFeedback(
                {cast(CsiSource, params.dl_report_source): link._test_report}
            ),
            illa=ILLA(),
        )
    )

    assert result is not None
    assert result.queue_order == (2, 1, 0)
    assert result.ue_ids.tolist() == [2, 1, 0]
    assert result.policy_state.eligible_ues == [0, 1, 2]
    assert link.schedule.served_ues[0, :2, 0].tolist() == [2, winner]
    assert bool((link.schedule.served_ues[0, 2:, 0] == -1).all())


def test_greedy_places_harq_retransmissions_in_canonical_queue_order() -> None:
    params = _params(num_ues=2, n_alloc=1)
    link = _state(num_ues=2, n_alloc=1)
    _rank1_all_allocations(link, 0, sinr=1.0, basis=0)
    _rank1_all_allocations(link, 1, sinr=30.0, basis=1)
    slot = 5
    for ue, process, mcs in ((0, 0, 7), (1, 1, 13)):
        link.harq.process_occupied[ue, process] = True
        link.harq.num_attempts[ue, process] = 1
        link.harq.retransmission_slots[ue, process, 0] = slot
        link.harq.allocation_mask[ue, process, 0] = True
        link.harq.rank[ue, process] = 1
        link.harq.mcs[ue, process] = mcs
        assert params.phy is not None
        link.harq.coded_tbs[ue, process] = params.phy.tbs[mcs, 0, 0]
    prepare_harq_for_scheduling(link.harq, range(2), slot, enabled=True)

    result = GreedyPfScheduler().schedule_cell(
        CellScheduleContext(
            params=params,
            link=link,
            serving_cell_ues=torch.zeros(2, dtype=REAL),
            cell=0,
            num_valid_slots=0,
            feedback=SchedulerFeedback(
                {cast(CsiSource, params.dl_report_source): link._test_report}
            ),
            illa=ILLA(),
        )
    )

    assert result is not None
    assert result.queue_order == (1, 0)
    assert link.schedule.served_ues[0, :2, 0].tolist() == [1, 0]
    assert link.schedule.served_processes[0, :2, 0].tolist() == [1, 0]
    assert link.schedule.mcs[0, 0, :2, 0].tolist() == [13, 7]
    assert link.schedule.tbs[0, 0, 0, 0] > link.schedule.tbs[0, 0, 1, 0]
    assert link.tx_precoder[0, :, 0, 0].abs().argmax() == 1
    assert link.tx_precoder[0, :, 1, 0].abs().argmax() == 0


def test_context_illa_preserves_direct_greedy_mu_mimo_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    params = _params(num_ues=2, n_alloc=4)
    link = _state(num_ues=2, n_alloc=4)
    _rank1_all_allocations(link, 0, sinr=30.0, basis=0)
    _rank1_all_allocations(link, 1, sinr=20.0, basis=1)
    prepare_harq_for_scheduling(link.harq, range(2), 1, enabled=True)
    monkeypatch.setattr(ILLA, "select_mcs", _reject_class_level_illa)
    monkeypatch.setattr(ILLA, "select_mcs_batched", _reject_class_level_illa)

    GreedyPfScheduler().schedule_cell(
        CellScheduleContext(
            params=params,
            link=link,
            serving_cell_ues=torch.zeros(2, dtype=REAL),
            cell=0,
            num_valid_slots=0,
            feedback=SchedulerFeedback(
                {cast(CsiSource, params.dl_report_source): link._test_report}
            ),
            illa=_IndependentILLA(),
        )
    )

    assert torch.equal(
        link.schedule.served_ues[0, :2],
        torch.tensor([[0, 1, 0, 0], [1, 0, 1, 1]], dtype=torch.long),
    )
    assert torch.equal(
        link.schedule.mcs[0, 0, :2],
        torch.tensor([[12, 10, 12, 12], [10, 12, 10, 10]], dtype=torch.long),
    )
    assert torch.equal(
        link.schedule.tbs[0, 0, :2],
        torch.tensor(
            [[27656.0, 23568.0, 27656.0, 27656.0], [23568.0, 27656.0, 23568.0, 23568.0]],
            dtype=REAL,
        ),
    )


def test_fixed_seed_native_runtime_is_bit_exact() -> None:
    scene = sls.Scene(num_tiers=0, num_ues_cell=2, isd=200.0)
    scene.drop_ues(seed=42, runtime=sls.RuntimeContext(device="cpu", dtype=torch.float64))
    sim = sls.Simulation(
        scene,
        runtime=sls.RuntimeContext(device="cpu", dtype=torch.float64),
        channel=sls.Channel(backend="native", freq_granularity="subcarrier"),
        csi=sls.Csi(type="perfect"),
    )
    sim.gen_drop(seed=0, skip_memory_check=True)
    result = sim.run(num_slots=2, skip_memory_check=True)

    expected_user_tbs = torch.tensor(
        [[540776.0, 467216.0, 540776.0, 1130920.0, 827768.0, 0.0]],
        dtype=torch.float64,
        device="cpu",
    )
    expected_cell_tbs = torch.tensor(
        [[[233608.0, 233608.0], [1098192.0, 573504.0], [909648.0, 458896.0]]],
        dtype=torch.float64,
        device="cpu",
    )
    expected_pf_weights = torch.tensor(
        [
            [540776.001, 827528.001],
            [233608.001, 350412.001],
            [540776.001, 827528.001],
            [557416.001, 844168.001],
            [368872.001, 598320.0009999999],
            [540776.001, 827528.001],
        ],
        dtype=torch.float64,
        device="cpu",
    )

    assert result.user_tbs.dtype == expected_user_tbs.dtype == torch.float64
    assert result.cell_tbs.dtype == expected_cell_tbs.dtype == torch.float64
    assert result.scheduler is not None
    assert result.scheduler.pf_weights.dtype == expected_pf_weights.dtype == torch.float64
    assert result.user_tbs.device == expected_user_tbs.device == torch.device("cpu")
    assert result.cell_tbs.device == expected_cell_tbs.device == torch.device("cpu")
    assert result.scheduler.pf_weights.device == expected_pf_weights.device == torch.device("cpu")
    assert torch.equal(result.user_tbs, expected_user_tbs)
    assert torch.equal(result.cell_tbs, expected_cell_tbs)
    assert torch.equal(result.scheduler.pf_weights, expected_pf_weights)
