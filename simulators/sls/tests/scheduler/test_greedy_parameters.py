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

"""Public greedy settings control candidate scoring, MU admission and precoding."""

from __future__ import annotations

import math

import pytest
import torch

import aerial_sls as sls
from aerial_sls.harq import prepare_harq_for_scheduling
from aerial_sls.runtime import RuntimeContext
from aerial_sls.scheduler.greedy.model import GreedyPfScheduler

from .test_scheduler import _orthogonal_report, _TestLinkState
from .test_scheduler_model import _context


def _schedule_nonorthogonal_pair(**parameters: float) -> _TestLinkState:
    context = _context(num_ues=2)
    context.params.scheduler = sls.Scheduler(parameters=parameters)
    for ue in range(2):
        _orthogonal_report(context.link, ue, sinr=30.0, basis=ue)
    context.link._test_report.reported_precoder[1, :2, 0, 0, 0] = torch.tensor(
        [0.5, math.sqrt(0.75)]
    )
    prepare_harq_for_scheduling(context.link.harq, range(2), 0, enabled=False)
    GreedyPfScheduler().schedule_cell(context)
    return context.link


def test_configured_conditioning_threshold_changes_mu_admission() -> None:
    """Raising the threshold excludes a nonorthogonal pair that otherwise fits."""
    permissive = _schedule_nonorthogonal_pair(min_rcond=0.01)
    restrictive = _schedule_nonorthogonal_pair(min_rcond=0.9)

    assert permissive.schedule.served_ues[0, :2, 0].tolist() == [0, 1]
    assert restrictive.schedule.served_ues[0, :2, 0].tolist() == [0, -1]


def test_configured_regularization_changes_mu_precoding_and_rate_estimates() -> None:
    """Stronger regularization lowers the rate while both UEs remain admitted."""
    small = _schedule_nonorthogonal_pair(rzf_regularization=1e-6)
    large = _schedule_nonorthogonal_pair(rzf_regularization=0.2)

    assert small.schedule.served_ues[0, :2, 0].tolist() == [0, 1]
    torch.testing.assert_close(large.schedule.served_ues, small.schedule.served_ues)
    assert not torch.allclose(large.tx_precoder, small.tx_precoder)
    assert large.schedule.tbs.sum() < small.schedule.tbs.sum()


@pytest.mark.parametrize(("exponent", "first_ue"), [(0.0, 0), (0.5, 1), (1.0, 1)])
def test_configured_exponent_changes_priority_order_and_greedy_seed(
    exponent: float, first_ue: int
) -> None:
    """The public exponent affects both queue order and the first served UE.

    Args:
        exponent: History weight configured through the public API.
        first_ue: Expected first UE in the queue and completed allocation.
    """
    params = sls.Simulation(
        runtime=RuntimeContext(device="cpu"),
        scene=sls.Scene(num_tiers=0, num_ues_cell=2),
        channel=sls.Channel(backend="native"),
        scheduler=sls.Scheduler(parameters={"pf_exponent": exponent}),
    ).build_params(1)
    context = _context(num_ues=2)
    context.params.alpha_sched = params.alpha_sched
    context.link.pf_average_tbs[:] = torch.tensor([10000.0, 1.0])
    _orthogonal_report(context.link, 0, sinr=30.0, basis=0)
    _orthogonal_report(context.link, 1, sinr=10.0, basis=0)
    prepare_harq_for_scheduling(context.link.harq, range(2), 0, enabled=False)

    result = GreedyPfScheduler().schedule_cell(context)

    assert result is not None
    assert result.queue_order[0] == first_ue
    assert context.link.schedule.served_ues[0, 0, 0].item() == first_ue
