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

"""Sounded channels supply PRB SINR samples without changing greedy's resource grid."""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from dataclasses import replace

import pytest
import torch

from aerial_sls.feedback.process import (
    CsiSource,
    FeedbackProcess,
    SchedulerFeedback,
    SchedulerReport,
)
from aerial_sls.harq import commit_harq_schedule, prepare_harq_for_scheduling
from aerial_sls.harq.transmission import record_transmission
from aerial_sls.link_adaptation import ILLA
from aerial_sls.phy.eesm import eesm_tx
from aerial_sls.phy.mmse import mmse_irc
from aerial_sls.scheduler import GreedyPfScheduler, Scheduler
from aerial_sls.scheduler.greedy.algorithm import _Cell, _direction_gram
from aerial_sls.scheduler.greedy.config import GreedyParameters
from aerial_sls.scheduler.model import CellScheduleContext, PriorityResult

from .test_scheduler import (
    COMPLEX,
    N_PORTS,
    REAL,
    _orthogonal_report,
    _params,
    _state,
    _TestLinkState,
    _TestParams,
)

_WIDTH = 16


def _scene(
    gains: Sequence[float],
    *,
    allocations: int = 1,
    rank: int = 1,
    use_srs: bool = True,
    capacity: int = 16,
    admission_metric: str = "full_tb_delta",
    conditioning_basis: str = "directions",
) -> tuple[_TestParams, _TestLinkState, SchedulerReport]:
    params = _params(num_ues=len(gains), n_alloc=allocations)
    params.simulation_mode = 3
    params.direction = "dl"
    params.scheduler_allocation_size_rbs = _WIDTH
    params.feedback_processes = (
        FeedbackProcess("csirs", 2, 10, 0, ("D",)),
        FeedbackProcess("srs", 2, 10, 4, ("U",)),
    )
    params.scheduler = Scheduler(
        max_total_ues=capacity,
        parameters=GreedyParameters(
            use_srs_channel=use_srs,
            admission_metric=admission_metric,
            conditioning_basis=conditioning_basis,
        ),
    )
    link = _state(num_ues=len(gains), n_alloc=allocations)
    beams = torch.zeros(len(gains), N_PORTS, 2, _WIDTH, allocations, dtype=COMPLEX)
    values = torch.zeros(len(gains), 2, _WIDTH, allocations, dtype=REAL)
    for ue, gain in enumerate(gains):
        _orthogonal_report(link, ue, rank=rank, sinr=gain, basis=ue * rank)
        for layer in range(rank):
            beams[ue, (ue * rank + layer) % N_PORTS, layer] = 1
            values[ue, layer] = 1
    report = link._test_report
    report.reported_precoder.div_(rank**0.5)
    for name in ("reported_precoder", "reported_sinr"):
        value = getattr(report, name)
        value.copy_(value[..., :1, :].expand_as(value).clone())
    sounding = SchedulerReport(
        direction="dl",
        reported_precoder=beams,
        reported_rank=torch.ones(len(gains), allocations, dtype=torch.long),
        singular_values=values,
    )
    return params, link, sounding


def _run(
    params: _TestParams, link: _TestLinkState, sounding: SchedulerReport | None, *, slot: int = 1
) -> PriorityResult[_Cell] | None:
    link.schedule.clear_cell(0)
    prepare_harq_for_scheduling(link.harq, range(params.num_ues), slot, enabled=True)
    feedback: dict[CsiSource, SchedulerReport] = {"csirs": link._test_report}
    if sounding is not None:
        feedback["srs"] = sounding
    result = GreedyPfScheduler().schedule_cell(
        CellScheduleContext(
            params=params,
            link=link,
            serving_cell_ues=torch.zeros(params.num_ues, dtype=REAL),
            cell=0,
            num_valid_slots=0,
            feedback=SchedulerFeedback(feedback),
            illa=ILLA(),
        )
    )
    commit_harq_schedule(link.harq, link.schedule, slot=slot)
    return result


def _samples(
    result: PriorityResult[_Cell] | None, ue: int, process_position: int = 0
) -> torch.Tensor | None:
    assert result is not None
    return result.policy_state.sinr_accum[result.queue_order.index(ue)][process_position]


def _pending(
    params: _TestParams,
    link: _TestLinkState,
    *,
    ue: int = 0,
    process: int = 0,
    rank: int = 1,
    mcs: int = 0,
    allocations: tuple[int] | tuple[int, int] = (0,),
) -> None:
    assert params.phy is not None
    tbs = float(params.phy.tbs[mcs, rank - 1, len(allocations) - 1])
    record_transmission(
        link.harq,
        ue,
        process,
        slot=0,
        rank=rank,
        mcs=mcs,
        coded_tbs=tbs,
        payload_bits=tbs,
    )
    link.harq.num_attempts[ue, process] = 1
    link.harq.retransmission_slots[ue, process, 0] = 1
    link.harq.allocation_mask[ue, process, list(allocations)] = True


def test_disabled_srs_option_preserves_csi_only_schedule() -> None:
    """Configuring sounding does not change the legacy path unless it is selected."""
    params, link, sounding = _scene((30.0, 20.0), allocations=2, use_srs=False)
    control = deepcopy(link)
    sounding.reported_precoder.zero_()

    with_srs = _run(params, link, sounding)
    without_srs = _run(params, control, None)

    assert with_srs is not None
    assert without_srs is not None
    assert with_srs.queue_order == without_srs.queue_order
    for name in ("served_ues", "served_processes", "rank", "mcs", "tbs"):
        torch.testing.assert_close(
            getattr(link.schedule, name), getattr(control.schedule, name), rtol=0, atol=0
        )
    torch.testing.assert_close(link.tx_precoder, control.tx_precoder, rtol=0, atol=0)
    torch.testing.assert_close(link.pf_average_tbs, control.pf_average_tbs, rtol=0, atol=0)
    for ue in range(params.num_ues):
        torch.testing.assert_close(
            _samples(with_srs, ue), _samples(without_srs, ue), rtol=0, atol=0
        )
        samples = _samples(with_srs, ue)
        assert samples is not None and samples.shape == (2, 1)


@pytest.mark.parametrize("rank", [torch.tensor([1.5]), torch.tensor([True])])
def test_srs_scheduler_validates_reported_rank_before_integer_conversion(
    rank: torch.Tensor,
) -> None:
    params, link, sounding = _scene((30.0,))
    link._test_report = replace(link._test_report, reported_rank=rank)
    with pytest.raises(ValueError, match="positive finite non-boolean integers"):
        _run(params, link, sounding)


@pytest.mark.parametrize("min_rcond", [1e-2, 1.0])
@pytest.mark.parametrize("use_srs", [False, True])
def test_direction_conditioning_admits_orthogonal_users_with_unequal_strengths(
    min_rcond: float, use_srs: bool
) -> None:
    """Spatially distinct users remain candidates when their channel powers differ.

    Args:
        min_rcond: Admission threshold, including the exactly orthogonal endpoint.
        use_srs: Whether reciprocal SRS supplies the channel estimates.
    """
    params, link, sounding = _scene((4000.0, 10.0), use_srs=use_srs)
    control_params, control, control_sounding = _scene((4000.0,))
    params.scheduler = replace(
        params.scheduler, parameters=replace(params.scheduler.parameters, min_rcond=min_rcond)
    )

    result = _run(params, link, sounding)
    _run(control_params, control, control_sounding)

    assert link.schedule.served_ues[0, :2, 0].tolist() == [0, 1]
    assert link.schedule.tbs.sum() > control.schedule.tbs.sum()
    width = _WIDTH if use_srs else 1
    torch.testing.assert_close(_samples(result, 0), torch.full((width, 1), 2000.0, dtype=REAL))
    torch.testing.assert_close(_samples(result, 1), torch.full((width, 1), 5.0, dtype=REAL))
    expected = torch.eye(N_PORTS, dtype=COMPLEX)[:, :2] / 2**0.5
    torch.testing.assert_close(link.tx_precoder[0, :, :2, 0], expected)


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_direction_gram_preserves_correlations_under_column_power_scaling(
    dtype: torch.dtype,
) -> None:
    """Positive column scaling preserves complex correlations and missing directions.

    Args:
        dtype: Complex precision used for the channel and Gram matrices.
    """
    channel = torch.tensor([[1 + 1j, 1j, 0], [1j, 2, 0], [0, 1, 0]], dtype=dtype)
    scales = torch.tensor([[1, 1, 1], [0.01, 100, 3]], dtype=channel.real.dtype)
    channels = channel * scales.unsqueeze(-2)
    gram = channels.mH @ channels
    original = gram.clone()

    directions = _direction_gram(gram)

    torch.testing.assert_close(directions[0], directions[1])
    expected_correlation = torch.vdot(channel[:, 0], channel[:, 1]) / (
        torch.linalg.vector_norm(channel[:, 0]) * torch.linalg.vector_norm(channel[:, 1])
    )
    assert expected_correlation.imag != 0
    torch.testing.assert_close(directions[:, 0, 1], expected_correlation.expand(2))
    torch.testing.assert_close(
        directions.diagonal(dim1=-2, dim2=-1),
        torch.tensor([[1, 1, 0], [1, 1, 0]], dtype=dtype),
        rtol=0,
        atol=0,
    )
    assert torch.count_nonzero(directions[..., 2, :]) == 0
    assert torch.count_nonzero(directions[..., :, 2]) == 0
    assert bool(torch.isfinite(directions).all())
    torch.testing.assert_close(gram, original, rtol=0, atol=0)


def test_srs_conditioning_rejects_collinear_directions() -> None:
    """Unit-power normalization cannot make identical spatial directions distinct."""
    params, link, sounding = _scene((30.0, 30.0))
    sounding.reported_precoder[1].copy_(sounding.reported_precoder[0])

    result = _run(params, link, sounding)

    assert link.schedule.served_ues[0, :2, 0].tolist() == [0, -1]
    assert _samples(result, 1) is None
    assert bool(torch.isfinite(link.tx_precoder).all())


def test_srs_conditioning_rejects_zero_columns_without_invalid_values() -> None:
    """A missing channel direction stays unscheduled and leaves finite working state."""
    params, link, sounding = _scene((30.0, 20.0))
    assert sounding.singular_values is not None
    sounding.singular_values[1].zero_()

    result = _run(params, link, sounding)

    assert link.schedule.served_ues[0, :2, 0].tolist() == [0, -1]
    assert _samples(result, 1) is None
    assert result is not None
    for value in (
        result.policy_state.prb_channel,
        result.policy_state.h_sel,
        result.policy_state.single_ue_sinr,
        link.tx_precoder,
    ):
        assert value is not None
        assert bool(torch.isfinite(value).all())


def test_srs_direction_gate_does_not_admit_an_unsupported_weak_user() -> None:
    """Spatial separation does not replace the MCS and proportional-fair requirements."""
    params, link, sounding = _scene((300.0, 1.0))

    result = _run(params, link, sounding)

    assert link.schedule.served_ues[0, :2, 0].tolist() == [0, -1]
    torch.testing.assert_close(_samples(result, 0), torch.full((_WIDTH, 1), 300.0, dtype=REAL))
    assert _samples(result, 1) is None


@pytest.mark.parametrize("use_srs", [False, True])
def test_full_power_conditioning_rejects_unequal_powers_for_either_channel(use_srs: bool) -> None:
    """Full-power conditioning remains available independently of channel selection.

    Args:
        use_srs: Whether reciprocal SRS supplies the channel estimates.
    """
    params, link, sounding = _scene(
        (4000.0, 10.0), use_srs=use_srs, conditioning_basis="full_power"
    )

    result = _run(params, link, sounding)

    assert link.schedule.served_ues[0, :2, 0].tolist() == [0, -1]
    assert _samples(result, 1) is None
    width = _WIDTH if use_srs else 1
    torch.testing.assert_close(_samples(result, 0), torch.full((width, 1), 4000.0, dtype=REAL))


@pytest.mark.parametrize("missing_source", ["csirs", "srs"])
def test_configured_process_requires_an_available_scheduling_report(
    missing_source: CsiSource,
) -> None:
    """A missing live report is distinguished from a missing configuration.

    Args:
        missing_source: Configured measurement whose persisted report is absent.
    """
    params, link, sounding = _scene((30.0,))
    reports: dict[CsiSource, SchedulerReport] = {"csirs": link._test_report, "srs": sounding}
    del reports[missing_source]
    context = CellScheduleContext(
        params=params,
        link=link,
        serving_cell_ues=torch.zeros(1, dtype=REAL),
        cell=0,
        num_valid_slots=0,
        feedback=SchedulerFeedback(reports),
        illa=ILLA(),
    )
    with pytest.raises(ValueError, match=f"available '{missing_source}' scheduling report"):
        GreedyPfScheduler().validate_policy(context)


@pytest.mark.parametrize("rank", [1, 2])
def test_sounding_supplies_beams_and_csi_supplies_downlink_rank_and_quality(rank: int) -> None:
    """The uplink rank and unavailable uplink SINR do not replace downlink feedback.

    Args:
        rank: Downlink layer count chosen by CSI-RS.
    """
    params, link, sounding = _scene((30.0,), allocations=2, rank=rank)
    link._test_report.reported_precoder.zero_()
    sounding.reported_rank.fill_(3 - rank)
    if rank == 1:
        sounding.reported_precoder[0, 1, 1] = 1
        assert sounding.singular_values is not None
        sounding.singular_values[0, 1] = 0.5
    link.olla_offsets[:, 0] = 0.5

    result = _run(params, link, sounding)

    assert link.schedule.rank[0, 0, 0].tolist() == [rank, rank]
    torch.testing.assert_close(
        _samples(result, 0), torch.full((2 * _WIDTH, rank), 15.0, dtype=REAL)
    )
    assert result is not None
    assert result.policy_state.num_prbs[0][0] == 2
    assert sounding.reported_sinr is None
    for allocation in range(2):
        expected = torch.eye(N_PORTS, dtype=COMPLEX)[:, :rank] / rank**0.5
        torch.testing.assert_close(link.tx_precoder[0, :, :rank, allocation], expected)


def test_fixed_group_precoder_is_evaluated_on_every_prb() -> None:
    """A central beam's weaker response on other PRBs reaches EESM and MCS selection."""
    params, link, sounding = _scene((30.0,))
    angle = torch.full((_WIDTH,), torch.pi / 3, dtype=REAL)
    angle[_WIDTH // 2] = 0
    sounding.reported_precoder[0, 0, 0, :, 0] = angle.cos().to(COMPLEX)
    sounding.reported_precoder[0, 1, 0, :, 0] = angle.sin().to(COMPLEX)

    result = _run(params, link, sounding)

    precoder = link.tx_precoder[0, :, :1, 0]
    physical_channel = (
        (30**0.5 * sounding.reported_precoder[0, :, :1, :, 0]).permute(2, 1, 0).conj()
    )
    expected = mmse_irc(physical_channel @ precoder, torch.eye(1, dtype=COMPLEX))
    torch.testing.assert_close(_samples(result, 0), expected)
    assert torch.unique(expected).numel() > 1
    assert params.phy is not None
    mcs = ILLA().select_mcs(eesm_tx(expected, params.phy.eesm_tables, 1), 0.1)
    central_mcs = ILLA().select_mcs(
        eesm_tx(torch.full((1, 1), 30.0, dtype=REAL), params.phy.eesm_tables, 1), 0.1
    )
    assert mcs < central_mcs
    assert int(link.schedule.mcs[0, 0, 0, 0]) == mcs
    assert result is not None
    assert result.policy_state.num_prbs[0][0] == 1
    samples = _samples(result, 0)
    assert samples is not None and samples.shape == (_WIDTH, 1)


@pytest.mark.parametrize("srs_samples", [1, _WIDTH])
def test_default_cqi_resolution_calibrates_each_nominal_allocation(srs_samples: int) -> None:
    """Per-allocation CSI-RS quality sets each group's level independently of SRS power.

    Args:
        srs_samples: Frequency-flat SRS samples or one measurement per PRB.
    """
    params, link, sounding = _scene((30.0,), allocations=2)
    assert link._test_report.reported_sinr is not None
    link._test_report.reported_sinr[0, 0, 1, 0] = 3
    assert sounding.singular_values is not None
    sounding.singular_values[..., 1] *= 100
    sounding = replace(
        sounding,
        reported_precoder=sounding.reported_precoder[..., :srs_samples, :],
        singular_values=sounding.singular_values[..., :srs_samples, :],
    )

    result = _run(params, link, sounding)

    expected = torch.cat(
        (torch.full((_WIDTH, 1), 30.0, dtype=REAL), torch.full((_WIDTH, 1), 3.0, dtype=REAL))
    )
    torch.testing.assert_close(_samples(result, 0), expected)
    assert result is not None
    assert result.policy_state.num_prbs[0][0] == 2
    assert params.feedback_processes[0].cqi_granularity == "per_allocation"
    assert params.phy is not None
    mcs = ILLA().select_mcs(eesm_tx(expected, params.phy.eesm_tables, 2), 0.1)
    assert link.schedule.mcs[0, 0, 0].tolist() == [mcs, mcs]


@pytest.mark.parametrize("zero_source", ["cqi", "normalization_reference", "unused_mode"])
def test_zero_quality_or_singular_modes_leave_finite_scheduler_state(zero_source: str) -> None:
    """Unavailable rank estimates stay unscheduled while a usable lower rank remains valid.

    Args:
        zero_source: Zero CQI, a zero required rank-two mode, or an unused mode.
    """
    rank = 2 if zero_source == "normalization_reference" else 1
    params, link, sounding = _scene((30.0,), rank=rank)
    if zero_source == "cqi":
        assert link._test_report.reported_sinr is not None
        link._test_report.reported_sinr.zero_()
    elif zero_source == "normalization_reference":
        assert sounding.singular_values is not None
        sounding.singular_values[:, 1] = 0
    result = _run(params, link, sounding)

    assert result is not None
    state = result.policy_state
    for value in (
        state.prb_channel,
        state.single_ue_sinr,
        state.h_sel,
        state.tbss_sel,
        link.tx_precoder,
    ):
        assert value is not None
        assert value is not None
        assert bool(torch.isfinite(value).all())
    if zero_source == "unused_mode":
        assert int(link.schedule.rank[0, 0, 0, 0]) == 1
        torch.testing.assert_close(_samples(result, 0), torch.full((_WIDTH, 1), 30.0, dtype=REAL))
        assert state.prb_channel is not None
        assert not bool(state.prb_channel[..., 1].abs().any())
    else:
        assert bool((link.schedule.served_ues == -1).all())
        assert state.tbss_sel is not None
        assert not bool(state.tbss_sel.any())
        assert state.single_ue_sinr is not None
        assert not bool(state.single_ue_sinr.any())
        assert _samples(result, 0) is None
        assert state.num_prbs[0][0] == 0


def test_mu_rescoring_replaces_the_complete_current_prbg_block() -> None:
    """A new MU group preserves earlier PRBs and replaces every current PRB sample."""
    params, link, sounding = _scene((30.0, 20.0), allocations=2)
    link.pf_average_tbs.fill_(1e6)
    sounding.reported_precoder[1, :, :, :, 0] = sounding.reported_precoder[0, :, :, :, 0]
    link._test_report.reported_precoder[1].copy_(link._test_report.reported_precoder[0])

    result = _run(params, link, sounding)

    assert link.schedule.served_ues[0, :2].tolist() == [[0, 0], [-1, 1]]
    expected_first = torch.cat(
        (torch.full((_WIDTH, 1), 30.0, dtype=REAL), torch.full((_WIDTH, 1), 15.0, dtype=REAL))
    )
    torch.testing.assert_close(_samples(result, 0), expected_first)
    torch.testing.assert_close(_samples(result, 1), torch.full((_WIDTH, 1), 10.0, dtype=REAL))
    for ue, count in ((0, 2), (1, 1)):
        assert result is not None
        row = result.queue_order.index(ue)
        assert result.policy_state.num_prbs[row][0] == count
        assert params.phy is not None
        samples = _samples(result, ue)
        assert samples is not None
        expected_mcs = ILLA().select_mcs(eesm_tx(samples, params.phy.eesm_tables, count), 0.1)
        hits = link.schedule.served_ues[0] == ue
        assert bool((link.schedule.mcs[0, 0][hits] == expected_mcs).all())


def test_three_member_group_rescores_all_members_without_duplicate_samples() -> None:
    """Successive additions retain exactly one sample for each PRB and member layer."""
    params, link, sounding = _scene((30.0, 30.0, 30.0), allocations=2)

    result = _run(params, link, sounding)

    assert bool((link.schedule.served_ues[0, :3] >= 0).all())
    for ue in range(3):
        torch.testing.assert_close(
            _samples(result, ue), torch.full((2 * _WIDTH, 1), 10.0, dtype=REAL)
        )
        assert result is not None
        assert result.policy_state.num_prbs[result.queue_order.index(ue)][0] == 2


def test_rejected_mu_trial_preserves_single_user_samples_and_allocation_count() -> None:
    """An unprofitable addition leaves the committed member's PRB history intact."""
    params, link, sounding = _scene((30.0, 1.0), allocations=2)
    link.pf_average_tbs.fill_(1e6)

    result = _run(params, link, sounding)

    assert link.schedule.served_ues[0, :2].tolist() == [[0, 0], [-1, -1]]
    torch.testing.assert_close(_samples(result, 0), torch.full((2 * _WIDTH, 1), 30.0, dtype=REAL))
    assert _samples(result, 1) is None
    for ue, count in ((0, 2), (1, 0)):
        assert result is not None
        assert result.policy_state.num_prbs[result.queue_order.index(ue)][0] == count


@pytest.mark.parametrize("mcs", [0, 15])
def test_mu_admission_checks_the_retained_harq_mcs_using_prb_samples(mcs: int) -> None:
    """A candidate may join only when the original retransmission MCS remains feasible.

    Args:
        mcs: Retained MCS supported with either two members or only one.
    """
    params, link, sounding = _scene((30.0, 30.0))
    _pending(params, link, mcs=mcs)
    retained_tbs = link.harq.coded_tbs[0, 0].clone()

    result = _run(params, link, sounding)

    assert link.schedule.served_ues[0, :2, 0].tolist() == [0, 1 if mcs == 0 else -1]
    expected = 15.0 if mcs == 0 else 30.0
    torch.testing.assert_close(_samples(result, 0), torch.full((_WIDTH, 1), expected, dtype=REAL))
    assert int(link.schedule.mcs[0, 0, 0, 0]) == mcs
    assert link.schedule.tbs[0, 0, 0, 0] == retained_tbs
    assert link.harq.mcs[0, 0] == mcs
    assert link.harq.coded_tbs[0, 0] == retained_tbs


def test_capacity_selection_keeps_sounded_channels_aligned_with_global_ue_ids() -> None:
    """Priority sorting and candidate trimming preserve the UE identity of channel rows."""
    params, link, sounding = _scene((5.0, 30.0, 10.0), allocations=2, capacity=2)

    result = _run(params, link, sounding)

    assert result is not None
    assert result.queue_order == (1, 2)
    for row, ue in enumerate(result.queue_order):
        expected = torch.zeros(2, _WIDTH, N_PORTS, 2, dtype=COMPLEX)
        expected[:, :, ue, 0] = (30.0 if ue == 1 else 10.0) ** 0.5
        assert result.policy_state.prb_channel is not None
        torch.testing.assert_close(result.policy_state.prb_channel[row], expected)
    assert not bool((link.schedule.served_ues == 0).any())


def test_retry_uses_retained_rank_when_current_csi_reports_fewer_layers() -> None:
    """Retained SRS modes support the original HARQ rank without inventing CSI candidates."""
    params, link, sounding = _scene((30.0,), allocations=2)
    sounding.reported_precoder[0, 1, 1] = 1
    assert sounding.singular_values is not None
    sounding.singular_values[0, 1] = 1
    _pending(params, link, rank=2, mcs=0, allocations=(0, 1))
    retained = {
        name: getattr(link.harq, name).clone()
        for name in ("rank", "mcs", "coded_tbs", "payload_bits", "allocation_mask", "num_attempts")
    }

    result = _run(params, link, sounding)

    torch.testing.assert_close(_samples(result, 0), torch.full((2 * _WIDTH, 2), 15.0, dtype=REAL))
    assert link.schedule.rank[0, 0, 0].tolist() == [2, 2]
    assert link.schedule.mcs[0, 0, 0].tolist() == [0, 0]
    assert bool((link.schedule.tbs[0, 0, 0] == retained["coded_tbs"][0, 0]).all())
    for name, value in retained.items():
        torch.testing.assert_close(getattr(link.harq, name), value, rtol=0, atol=0)


def test_overlapping_retry_is_deferred_and_later_uses_its_retained_rank() -> None:
    """Sounded estimates leave an overlapping process intact until its complete retry fits."""
    params, link, sounding = _scene((30.0,), allocations=2)
    sounding.reported_precoder[0, 1, 1] = 1
    assert sounding.singular_values is not None
    sounding.singular_values[0, 1] = 1
    _pending(params, link, process=0, rank=1, mcs=3, allocations=(0, 1))
    _pending(params, link, process=1, rank=2, mcs=0, allocations=(0, 1))
    saved = {
        name: getattr(link.harq, name).clone()
        for name in (
            "rank",
            "mcs",
            "coded_tbs",
            "payload_bits",
            "allocation_mask",
            "num_attempts",
            "retransmission_slots",
            "initial_slot",
        )
    }

    first = _run(params, link, sounding)

    assert link.schedule.served_processes[0, 0].tolist() == [0, 0]
    assert not bool((link.schedule.served_processes == 1).any())
    samples = _samples(first, 0)
    assert samples is not None and samples.shape == (2 * _WIDTH, 1)
    for name, value in saved.items():
        torch.testing.assert_close(getattr(link.harq, name), value, rtol=0, atol=0)
    link.harq.release_process(0, 0)

    resumed = _run(params, link, sounding, slot=2)

    assert link.schedule.served_processes[0, 0].tolist() == [1, 1]
    assert link.schedule.rank[0, 0, 0].tolist() == [2, 2]
    assert link.schedule.mcs[0, 0, 0].tolist() == [0, 0]
    torch.testing.assert_close(_samples(resumed, 0), torch.full((2 * _WIDTH, 2), 15.0, dtype=REAL))
    assert bool((link.schedule.tbs[0, 0, 0] == saved["coded_tbs"][0, 1]).all())
