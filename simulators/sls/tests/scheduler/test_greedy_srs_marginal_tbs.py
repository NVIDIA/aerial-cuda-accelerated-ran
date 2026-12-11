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

"""Full-TB admission protects candidate capacity with either greedy channel model."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import pytest
import torch

from aerial_sls.feedback.process import SchedulerReport
from aerial_sls.link_adaptation import ILLA
from aerial_sls.phy.eesm import eesm_tx

from .test_greedy_srs_channel import _WIDTH, _pending, _run, _samples, _scene
from .test_scheduler import REAL, _TestLinkState, _TestParams


def _capacity(params: _TestParams, gains: Sequence[float], rank: int = 1) -> tuple[int, float]:
    samples = torch.tensor(gains, dtype=REAL).reshape(-1, 1).expand(-1, rank)
    samples = samples.repeat_interleave(_WIDTH, dim=0)
    assert params.phy is not None
    mcs = ILLA().select_mcs(eesm_tx(samples, params.phy.eesm_tables, len(gains)), 0.1)
    return mcs, float(params.phy.tbs[mcs, rank - 1, len(gains) - 1]) if mcs >= 0 else 0.0


def _append_scene(
    gains: Sequence[float], rank: int, granularity: str
) -> tuple[_TestParams, _TestLinkState, SchedulerReport]:
    params, link, sounding = _scene((100.0,), allocations=len(gains), rank=rank)
    if granularity == "wideband":
        csirs, srs = params.feedback_processes
        params.feedback_processes = (replace(csirs, cqi_granularity="wideband"), srs)
        assert link._test_report.reported_sinr is not None
        link._test_report.reported_sinr[0, :rank, :, rank - 1] = sum(gains) / len(gains)
        assert sounding.singular_values is not None
        sounding.singular_values[0, :rank] = torch.tensor(gains, dtype=REAL).sqrt()
    else:
        assert link._test_report.reported_sinr is not None
        link._test_report.reported_sinr[0, :rank, :, rank - 1] = torch.tensor(gains, dtype=REAL)
    return params, link, sounding


@pytest.mark.parametrize("use_srs", [False, True])
@pytest.mark.parametrize(
    "metric, count, tbs", [("nominal_tbs", 3, 18432), ("full_tb_delta", 2, 25104)]
)
def test_admission_metric_is_independent_of_the_channel_model(
    use_srs: bool, metric: str, count: int, tbs: int
) -> None:
    """A weak third PRBG is retained only by the explicit reference admission rule.

    Args:
        use_srs: Whether reciprocal SRS supplies the channel estimates.
        metric: New-data admission metric used with either channel model.
        count: Expected number of occupied nominal allocations.
        tbs: Expected complete transport-block capacity in bits.
    """
    params, link, sounding = _append_scene([100.0, 100.0, 1 / 3], 1, "per_allocation")
    params.scheduler = replace(
        params.scheduler,
        parameters=replace(
            params.scheduler.parameters, use_srs_channel=use_srs, admission_metric=metric
        ),
    )

    result = _run(params, link, sounding)

    assert link.schedule.served_ues[0, 0].tolist() == [0] * count + [-1] * (3 - count)
    assert float(link.schedule.tbs[0, 0, 0, 0]) == tbs
    assert result is not None
    assert result.policy_state.num_prbs == [[count, 0]]


@pytest.mark.parametrize("later_gain", [0.0, 1 / 3])
@pytest.mark.parametrize(
    "rank,granularity,prior_count",
    [
        (1, "per_allocation", 1),
        (2, "per_allocation", 2),
        (2, "wideband", 1),
        (2, "wideband", 2),
    ],
)
def test_weak_append_cannot_reduce_a_new_transport_blocks_capacity(
    later_gain: float, rank: int, granularity: str, prior_count: int
) -> None:
    """A weak append preserves the earlier PRBGs' supported capacity.

    Args:
        later_gain: Linear SINR of an allocation that lowers the complete TBS.
        rank: Number of scheduled layers.
        granularity: CSI-RS quality resolution.
        prior_count: Number of PRBGs already assigned to the transport block.
    """
    gains = [100.0] * prior_count
    params, link, sounding = _append_scene([*gains, later_gain], rank, granularity)
    first_mcs, first_tbs = _capacity(params, gains, rank)
    _, appended_tbs = _capacity(params, [*gains, later_gain], rank)
    assert 0 < appended_tbs < first_tbs

    result = _run(params, link, sounding)

    assert link.schedule.served_ues[0, 0].tolist() == [0] * prior_count + [-1]
    assert int(link.schedule.mcs[0, 0, 0, 0]) == first_mcs
    assert float(link.schedule.tbs[0, 0, 0, 0]) == first_tbs
    assert not bool(link.schedule.tbs[..., -1].any())
    torch.testing.assert_close(
        _samples(result, 0), torch.full((prior_count * _WIDTH, rank), 100.0, dtype=REAL)
    )
    assert result is not None
    assert result.policy_state.num_prbs[0][0] == prior_count


@pytest.mark.parametrize("later_gain", [30.0, 100.0])
@pytest.mark.parametrize(
    "rank,granularity,prior_count",
    [
        (1, "per_allocation", 1),
        (2, "per_allocation", 2),
        (2, "wideband", 1),
        (2, "wideband", 2),
    ],
)
def test_useful_append_keeps_the_full_width_tbs_even_if_mcs_decreases(
    later_gain: float, rank: int, granularity: str, prior_count: int
) -> None:
    """A wider transport block remains useful when its supported bit count grows.

    Args:
        later_gain: Linear SINR of a beneficial second allocation.
        rank: Number of scheduled layers.
        granularity: CSI-RS quality resolution.
        prior_count: Number of PRBGs already assigned to the transport block.
    """
    gains = [100.0] * prior_count
    params, link, sounding = _append_scene([*gains, later_gain], rank, granularity)
    first_mcs, first_tbs = _capacity(params, gains, rank)
    final_mcs, final_tbs = _capacity(params, [*gains, later_gain], rank)
    assert final_tbs > first_tbs
    if later_gain == 30.0:
        assert final_mcs < first_mcs

    result = _run(params, link, sounding)

    assert link.schedule.served_ues[0, 0].tolist() == [0] * (prior_count + 1)
    assert link.schedule.mcs[0, 0, 0].tolist() == [final_mcs] * (prior_count + 1)
    assert link.schedule.tbs[0, 0, 0].tolist() == [final_tbs] * (prior_count + 1)
    assert result is not None
    assert result.policy_state.num_prbs[0][0] == prior_count + 1
    torch.testing.assert_close(
        _samples(result, 0),
        torch.tensor([*gains, later_gain], dtype=REAL)
        .reshape(-1, 1)
        .expand(-1, rank)
        .repeat_interleave(_WIDTH, 0),
    )


def test_mu_addition_accounts_for_an_incumbents_common_mcs_over_earlier_prbgs() -> None:
    """A candidate's nominal gain cannot conceal a larger loss over the incumbent's TB."""
    params, link, sounding = _scene((100.0, 3.0), allocations=2)
    link.pf_average_tbs.fill_(1e6)
    sounding.reported_precoder[1, :, :, :, 0] = sounding.reported_precoder[0, :, :, :, 0]
    single_mcs, single_tbs = _capacity(params, [100.0, 100.0])
    pair_mcs, pair_tbs = _capacity(params, [100.0, 50.0])
    _, candidate_tbs = _capacity(params, [1.5])
    assert params.phy is not None
    assert float(params.phy.tbs[pair_mcs, 0, 0]) + candidate_tbs > float(
        params.phy.tbs[single_mcs, 0, 0]
    )
    assert pair_tbs + candidate_tbs < single_tbs

    result = _run(params, link, sounding)

    assert link.schedule.served_ues[0, :2].tolist() == [[0, 0], [-1, -1]]
    assert link.schedule.mcs[0, 0, 0].tolist() == [single_mcs, single_mcs]
    assert link.schedule.tbs[0, 0, 0].tolist() == [single_tbs, single_tbs]
    torch.testing.assert_close(_samples(result, 0), torch.full((2 * _WIDTH, 1), 100.0, dtype=REAL))
    assert _samples(result, 1) is None
    assert result is not None
    assert result.policy_state.num_prbs == [[2, 0], [0, 0]]


@pytest.mark.parametrize("later_gain, expected_delta", [(4.0, -2304), (7.5, 0), (15.0, 2816)])
@pytest.mark.parametrize("use_srs", [False, True])
def test_mu_append_requires_the_candidates_own_capacity_to_increase(
    later_gain: float, expected_delta: int, use_srs: bool
) -> None:
    """An incumbent's improved MU estimate cannot justify an unhelpful candidate append.

    Args:
        later_gain: Candidate's linear single-user SINR on the second allocation.
        expected_delta: Candidate's full-TB capacity change in bits under MU sharing.
        use_srs: Whether reciprocal SRS supplies the channel estimates.
    """
    params, link, sounding = _scene((60.0, 100.0), allocations=2, use_srs=use_srs)
    link.pf_average_tbs[:] = torch.tensor([1e8, 1e6], dtype=REAL)
    assert link._test_report.reported_sinr is not None
    link._test_report.reported_sinr[0, 0, 1, 0] = later_gain
    link._test_report.reported_sinr[1, 0, 0, 0] = 0
    # UE 1's MU OLLA estimate is better than its SU estimate despite the power split.
    link.olla_offsets[1, 0] = 0.01
    first_mcs, first_tbs = _capacity(params, [60.0])
    appended_mcs, appended_tbs = _capacity(params, [60.0, later_gain / 2])
    _, incumbent_single_tbs = _capacity(params, [1.0])
    _, incumbent_mu_tbs = _capacity(params, [50.0])
    assert appended_tbs - first_tbs == expected_delta
    assert (
        expected_delta / 1e8**params.alpha_sched + incumbent_mu_tbs / 1e6**params.alpha_sched
        > incumbent_single_tbs / 1e6**params.alpha_sched
    )

    result = _run(params, link, sounding)

    accepted = expected_delta > 0
    assert link.schedule.served_ues[0, :2].tolist() == [[0, 1], [-1, 0 if accepted else -1]]
    assert float(link.schedule.tbs[0, 0, 0, 0]) == (appended_tbs if accepted else first_tbs)
    assert int(link.schedule.mcs[0, 0, 0, 0]) == (appended_mcs if accepted else first_mcs)
    assert float(link.schedule.tbs[0, 0, 0, 1]) == (
        incumbent_mu_tbs if accepted else incumbent_single_tbs
    )
    assert result is not None
    assert result.policy_state.num_prbs == [[2 if accepted else 1, 0], [1, 0]]
    gains = [60.0, later_gain / 2] if accepted else [60.0]
    torch.testing.assert_close(
        _samples(result, 0),
        torch.tensor(gains, dtype=REAL)
        .reshape(-1, 1)
        .repeat_interleave(_WIDTH if use_srs else 1, 0),
    )


def test_rejecting_a_weak_new_data_append_preserves_the_same_ues_retransmission() -> None:
    """The new process's marginal capacity does not include the UE's retained HARQ TB."""
    params, link, sounding = _scene((100.0,), allocations=3)
    _pending(params, link, mcs=0, allocations=(0,))
    retained = {
        name: getattr(link.harq, name)[0, 0].clone()
        for name in (
            "rank",
            "mcs",
            "coded_tbs",
            "payload_bits",
            "allocation_mask",
            "initial_slot",
            "num_attempts",
            "retransmission_slots",
        )
    }
    assert link._test_report.reported_sinr is not None
    link._test_report.reported_sinr[0, 0, 2, 0] = 0
    new_mcs, new_tbs = _capacity(params, [100.0])

    result = _run(params, link, sounding)

    assert link.schedule.served_ues[0, 0].tolist() == [0, 0, -1]
    assert link.schedule.served_processes[0, 0].tolist() == [0, 1, -1]
    assert link.schedule.mcs[0, 0, 0].tolist() == [0, new_mcs, -1]
    assert link.schedule.tbs[0, 0, 0].tolist() == [float(retained["coded_tbs"]), new_tbs, 0]
    assert result is not None
    assert result.policy_state.num_prbs == [[1, 1]]
    torch.testing.assert_close(_samples(result, 0, 0), torch.full((_WIDTH, 1), 100.0, dtype=REAL))
    torch.testing.assert_close(_samples(result, 0, 1), torch.full((_WIDTH, 1), 100.0, dtype=REAL))
    for name, value in retained.items():
        torch.testing.assert_close(getattr(link.harq, name)[0, 0], value, rtol=0, atol=0)
