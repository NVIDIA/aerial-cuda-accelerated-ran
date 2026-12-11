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

"""Verify the baseline scheduler's Phase 1 priorities, HARQ status, and feedback requirements.

Phase 1 evaluates eligible UEs before frequency resources are assigned. Each
UE's proportional-fair (PF) priority is its rank-one transport block size
(TBS), averaged over nominal frequency allocations, divided by its average
delivered bits per slot. Estimates for higher ranks are retained for later
scheduling decisions. HARQ status distinguishes UEs with zero, one, or at
least two retransmissions due.

`compute_priorities` returns these results and the configured candidate-list
limit. The shared scheduler then promotes UEs with due retransmissions, sorts
the candidate list, and applies the limit.

These tests check the PF calculation, HARQ classification, retained rank
estimates, candidate-limit configuration, and feedback validation. Phase 1 uses
wideband CSI-RS CQI together with SRS beam directions and singular values; the
tests exercise CQI reports at both supported ranks. The detailed channel,
SINR, MCS, and TBS calculations are tested in `test_rank_evaluation.py`.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Literal, Unpack, cast

import pytest
import torch

from aerial_sls import Channel, Csi, Harq, Phy, Scene, Scheduler, Traffic
from aerial_sls.api._params_builder import build_params
from aerial_sls.feedback.codebook import build_codebooks, flatten_for_search
from aerial_sls.feedback.csirs import generate_user_feedback_prbg
from aerial_sls.feedback.process import (
    SchedulerFeedback,
    SchedulerReport,
    merge_feedback_reports,
)
from aerial_sls.harq.mac import prepare_harq_for_scheduling
from aerial_sls.harq.transmission import HarqTransmissionId, record_transmission
from aerial_sls.link_adaptation.illa import ILLA
from aerial_sls.runtime import RuntimeContext
from aerial_sls.scheduler import BaselinePfScheduler
from aerial_sls.scheduler.baseline.metric import harq_status, pf_priorities
from aerial_sls.scheduler.model import CellScheduleContext
from aerial_sls.sim_params import SimParams
from aerial_sls.state import init_link_state
from aerial_sls.traffic import ArrivalSchedule, FileArrival, FileQueues, detect_active_ues

from ._types import _ReportOptions, _required, _SchedulerOptions

COMPLEX = torch.complex64
REAL = torch.float32

_UES = 4
_PORTS = 4
_RANKS = 2


def _params(
    *, csi: Csi | tuple[Csi, ...] | None = None, **scheduler_kwargs: Unpack[_SchedulerOptions]
) -> SimParams:
    """Params for a 100 MHz run using the baseline scheduler, with the PHY tables Phase 1 needs."""
    return build_params(
        scene=Scene(num_tiers=0, num_ues_cell=_UES, bs_ant=(1, 2), bs_subarray=(1, 1)),
        channel=Channel(model="UMa"),
        csi=Csi(type="csirs") if csi is None else csi,
        harq=Harq(mode="off"),
        scheduler=Scheduler(algorithm="baseline", **scheduler_kwargs),
        traffic=Traffic(),
        phy=Phy(bandwidth_mhz=100),
        duplex="FDD",
        direction="dl",
        num_slots=50,
        tdd_pattern="",
        build_codebook=False,
        build_phy=True,
    )


def _reports(p: SimParams, *, reported_rank: int = 1, cqi: float = 8.0) -> SchedulerFeedback:
    """A wideband CSI-RS CQI and a PRB-resolved SRS sounding, keyed by source."""
    users = p.num_ues
    allocs = p.num_prbgs
    prbs = p.sched_alloc_size

    sinr = torch.zeros(users, _RANKS, allocs, _RANKS, dtype=REAL)
    # The collapse broadcasts the reported value flat, and fills only the
    # column of the rank it was reported for, out to that rank's layers.
    sinr[:, :reported_rank, :, reported_rank - 1] = cqi
    csirs = SchedulerReport(
        "dl",
        torch.zeros(users, _PORTS, _RANKS, allocs, _RANKS, dtype=COMPLEX),
        torch.full((users,), reported_rank, dtype=torch.long),
        reported_sinr=sinr,
    )

    generator = torch.Generator().manual_seed(11)
    beams = torch.randn(users, _PORTS, _RANKS, prbs, allocs, dtype=COMPLEX, generator=generator)
    beams, _ = torch.linalg.qr(beams.permute(0, 3, 4, 1, 2))
    beams = beams.permute(0, 3, 4, 1, 2).contiguous()
    values = torch.tensor([2.0, 1.0], dtype=REAL).reshape(1, _RANKS, 1, 1)
    srs = SchedulerReport(
        "dl",
        beams / beams.norm(dim=1, keepdim=True),
        torch.full((users,), _RANKS, dtype=torch.long),
        singular_values=values.expand(users, _RANKS, prbs, allocs).contiguous(),
    )
    return SchedulerFeedback({"csirs": csirs, "srs": srs})


def _context(
    p: SimParams | None = None,
    *,
    feedback: SchedulerFeedback | None = None,
    **report_kwargs: Unpack[_ReportOptions],
) -> CellScheduleContext:
    """A cell ready for Phase 1, with every served UE holding traffic.

    Every UE is put on cell 0, so the queue is the whole population rather than
    one sector's share of it.
    """
    p = p if p is not None else _params()
    link = init_link_state(p, "dl")
    link.traffic.active_mask[:] = True
    return CellScheduleContext(
        params=p,
        link=link,
        serving_cell_ues=torch.zeros(p.num_ues, dtype=REAL),
        cell=0,
        num_valid_slots=0,
        feedback=feedback if feedback is not None else _reports(p, **report_kwargs),
        illa=ILLA(),
    )


def _queued_packets(context: CellScheduleContext, sizes: dict[int, int]) -> None:
    """Initialize NFB traffic with one queued packet per listed UE."""
    p, traffic = context.params, context.link.traffic
    p.traffic_model = 1
    traffic.file_queues = FileQueues(p.num_ues)
    traffic.active_mask.zero_()
    traffic.file_size_remaining.zero_()
    traffic.arrival_slot.fill_(-1)
    arrivals = ArrivalSchedule(
        tuple(
            FileArrival(file_id, ue, 0.0, 0, size, available_slot=0)
            for file_id, (ue, size) in enumerate(sizes.items())
        ),
        p.num_slots,
    )
    detect_active_ues(traffic, p, 0, arrivals)


def test_the_metric_ranks_on_one_layer_and_ignores_every_higher_rank() -> None:
    """Phase 1 evaluates every rank, but only rank-one TBS contributes to UE ordering."""
    tbs = torch.tensor([[[10.0, 20.0], [900.0, 900.0]]], dtype=REAL)
    delivered = torch.tensor([2.0], dtype=REAL)

    priorities = pf_priorities(tbs, delivered)

    louder = tbs.clone()
    louder[:, 1] *= 1000.0
    assert float(priorities[0]) == pytest.approx(7.5), "mean of the one-layer row over 2.0"
    torch.testing.assert_close(priorities, pf_priorities(louder, delivered))


def test_the_metric_divides_by_delivered_throughput() -> None:
    """A UE that has been served more has to rank lower on the same rate."""
    tbs = torch.ones(2, _RANKS, 3, dtype=REAL) * 60.0

    priorities = pf_priorities(tbs, torch.tensor([2.0, 6.0], dtype=REAL))

    assert float(priorities[0]) == pytest.approx(30.0)
    assert float(priorities[1]) == pytest.approx(10.0)


def test_the_metric_rejects_a_denominator_of_the_wrong_width() -> None:
    with pytest.raises(ValueError, match="tbs covers 2 UEs"):
        pf_priorities(torch.ones(2, _RANKS, 1, dtype=REAL), torch.ones(3, dtype=REAL))


def test_harq_status_counts_the_retransmissions_a_ue_owes() -> None:
    """1 may take a new process, 2 may still, 3 may not."""
    due = torch.tensor([[-1, -1], [3, -1], [3, 5]])

    assert harq_status(due).tolist() == [1, 2, 3]


def test_harq_status_saturates_rather_than_counting_past_three() -> None:
    """The status answers a yes/no question, so a third due process adds nothing."""
    due = torch.tensor([[1, 2, 4]])

    assert harq_status(due).tolist() == [3]


@pytest.mark.parametrize("cap", [16, 1, 8])
def test_phase_one_ranks_every_eligible_ue_and_carries_the_slot_cap(cap: int) -> None:
    """Evaluate all eligible UEs before the shared policy applies the configured cap.

    Args:
        cap: Maximum number of fresh UE candidates in the shared priority queue.
    """
    context = _context(_params(max_total_ues=cap))

    result = BaselinePfScheduler().compute_priorities(context)

    assert result is not None
    assert result.ue_ids.tolist() == list(range(context.params.num_ues))
    assert result.priorities.shape == (context.params.num_ues,)
    assert bool((result.priorities > 0).all())
    assert result.max_total_ues == cap
    order = BaselinePfScheduler.priority_order(result.priorities, result.max_total_ues)
    assert order.numel() == min(cap, context.params.num_ues)
    assert not bool(result.is_harq.any()), "nothing is due in a fresh link state"


@pytest.mark.parametrize("queued_bits", [1, 2**24 + 1])
def test_tracked_traffic_requires_queued_payload_or_a_due_retry(queued_bits: int) -> None:
    p = _params(max_total_ues=1)
    p.traffic_model = 1
    p.harq = replace(p.harq, mode="chase")
    context = _context(p)
    link = context.link
    link.traffic.active_mask.zero_()
    arrivals = ArrivalSchedule(
        tuple(
            FileArrival(ue, ue, 0.0, 0, size, available_slot=0)
            for ue, size in enumerate([100, 100, queued_bits])
        ),
        num_slots=p.num_slots,
    )
    detect_active_ues(link.traffic, p, 0, arrivals)
    for ue, retry_slot in [(0, 10), (1, 4)]:
        identity = HarqTransmissionId(ue, 0, 0)
        assert link.traffic.payload_state is not None
        payload = link.traffic.payload_state.select_payload(ue, 100)
        link.traffic.commit_payload(identity, payload)
        record_transmission(
            link.harq, ue, 0, slot=0, rank=1, mcs=1, coded_tbs=128, payload_bits=100
        )
        link.harq.num_attempts[ue, 0] = 1
        link.harq.retransmission_slots[ue, 0, 0] = retry_slot
    prepare_harq_for_scheduling(link.harq, range(p.num_ues), 5, enabled=True)

    result = BaselinePfScheduler().compute_priorities(context)

    assert bool(link.traffic.active_mask[0])
    assert link.traffic.payload_state.queued_bits(0) == 0
    assert link.traffic.payload_state.queued_bits(2) == queued_bits
    assert result is not None
    assert result.ue_ids.tolist() == [1, 2]
    assert result.policy_state.harq_status.tolist() == [2, 1]
    assert result.is_harq.tolist() == [True, False]


def test_phase_one_marks_a_due_retransmission_as_harq() -> None:
    """`is_harq` follows the status, so promotion and the status cannot disagree."""
    context = _context()
    context.link.harq.due_processes[1, 0] = 2
    context.link.harq.due_processes[2, :2] = torch.tensor([0, 4])

    result = BaselinePfScheduler().compute_priorities(context)

    assert result is not None
    status = result.policy_state.harq_status
    assert status[:3].tolist() == [1, 2, 3]
    assert bool((status[3:] == 1).all())
    assert torch.equal(result.is_harq, status > 1)


def test_phase_one_retains_estimates_for_every_rank() -> None:
    """The ordering reads one layer; the arrays keep every rank for the phases."""
    context = _context()

    result = BaselinePfScheduler().compute_priorities(context)

    assert result is not None
    rank_estimates = result.policy_state.rank_estimates
    allocs = context.params.num_prbgs
    assert tuple(rank_estimates.tbs.shape) == (context.params.num_ues, _RANKS, allocs)
    assert bool((rank_estimates.tbs[:, 0] > 0).all()), "the rank-one TBS used by the PF metric"


def _measured_context(
    *, warmup: bool = False, reported_rank: int = 1, caps: tuple[int, int] = (2, 2)
) -> CellScheduleContext:
    """Codebook-aligned channels with optional spatially unequal interference."""
    p = _params(csi=(Csi(type="csirs", max_rank=caps[0]), Csi(type="srs", max_rank=caps[1])))
    codebooks = build_codebooks(n1=2, n2=2, o1=4, o2=4)
    vectors = flatten_for_search(codebooks.rank2, 2)[:, :, 0] * 2**0.5
    values = torch.tensor([10**0.5, 3.0 if warmup else 10**0.5], dtype=REAL)
    channel = torch.diag(values.to(COMPLEX)) @ vectors.conj().T
    interference = torch.zeros_like(channel)
    if warmup:
        interference[0, 0] = (99 * channel.shape[-1]) ** 0.5
    channels = torch.stack([channel, interference])[:, None].expand(-1, p.size_fft, -1, -1)
    measured = SimpleNamespace(
        runtime=RuntimeContext(device="cpu"),
        num_cells=2,
        num_rx=2,
        size_fft=p.size_fft,
        num_prbgs=p.num_prbgs,
        scheduler_allocation_size_rbs=p.sched_alloc_size,
        max_ue_rank=p.max_ue_rank,
        sinr_gap_cqi_db=0.0,
        codebooks=codebooks,
        subcarrier_inds=torch.arange(p.max_rbs_scheduled * 12),
        noise_floor_sc=1.0,
    )
    report = generate_user_feedback_prbg(
        warmup,
        cast(SimParams, measured),
        torch.zeros(2, dtype=REAL),
        channels,
        torch.ones(p.num_prbgs, dtype=REAL),
        0,
        slot=-1,
        process=next(process for process in p.feedback_processes if process.source == "csirs"),
        previous_rank=reported_rank,
    )
    csirs = merge_feedback_reports(
        None,
        dict.fromkeys(range(p.num_ues), report),
        source="csirs",
        slot=-1,
        num_ues=p.num_ues,
    )
    srs = SchedulerReport(
        "dl",
        vectors[None, :, :, None, None].expand(p.num_ues, -1, -1, p.sched_alloc_size, p.num_prbgs),
        torch.ones(p.num_ues, p.num_prbgs, dtype=torch.long),
        singular_values=values[None, :, None, None].expand(
            p.num_ues, -1, p.sched_alloc_size, p.num_prbgs
        ),
    )
    feedback = SchedulerFeedback(
        {"csirs": SchedulerReport.from_report(csirs, direction="dl"), "srs": srs}
    )
    return _context(p, feedback=feedback)


@pytest.mark.parametrize("caps", [(2, 1), (2, 2), (1, 2)])
def test_aligned_csirs_reports_at_both_ranks_produce_the_same_estimates(
    caps: tuple[int, int],
) -> None:
    """Carry configured process rank caps through measured CQI and rank conversion.

    Args:
        caps: CSI-RS and SRS maximum reported ranks, respectively.
    """
    scheduler = BaselinePfScheduler()
    one_context = _measured_context(reported_rank=1, caps=caps)
    two_context = _measured_context(reported_rank=min(2, caps[0]), caps=caps)
    assert one_context.params.max_ue_rank == max(caps)
    assert [process.max_rank for process in one_context.params.feedback_processes] == list(caps)
    assert bool((two_context.feedback["csirs"].reported_rank == min(2, caps[0])).all())
    one = scheduler.compute_priorities(one_context)
    two = scheduler.compute_priorities(two_context)
    assert two is not None
    assert two.policy_state.rank_estimates.sinr.shape[1] == max(caps)

    for field in ("effective_channel", "sinr", "mcs", "tbs"):
        assert one is not None
        torch.testing.assert_close(
            getattr(one.policy_state.rank_estimates, field),
            getattr(two.policy_state.rank_estimates, field),
        )
    torch.testing.assert_close(one.priorities, two.priorities)
    assert float(two.policy_state.rank_estimates.sinr[0, 0, 0, 0, 0]) == pytest.approx(10.0)
    torch.testing.assert_close(
        two.policy_state.rank_estimates.sinr[0, 1, 0, 0], torch.full((2,), 5.0)
    )


def test_rank_two_selected_at_warmup_reaches_phase_one() -> None:
    context = _measured_context(warmup=True)
    report = context.feedback["csirs"]
    assert bool((report.reported_rank == 2).all())
    assert report.reported_sinr is not None
    q = report.reported_sinr[0, 0, 0, 1]
    assert float(q) == pytest.approx((0.05 * 4.5) ** 0.5, rel=1e-5)

    result = BaselinePfScheduler().compute_priorities(context)

    assert result is not None
    rank_estimates = result.policy_state.rank_estimates
    assert bool((result.priorities > 0).all())
    assert bool(torch.isfinite(rank_estimates.effective_channel).all())
    # The SVD-equivalent model retains the reported pooled quality at its rank.
    torch.testing.assert_close(rank_estimates.sinr[0, 1, 0, 0].prod().sqrt(), q)


def test_a_slot_ranks_and_writes_a_single_user_transmission() -> None:
    context = _context(_params(parameters={"max_layers_per_allocation": 1}))
    context.link.harq.new_process.fill_(0)

    result = BaselinePfScheduler().schedule_cell(context)

    assert result is not None
    assert int((context.link.schedule.rank > 0).sum()) == 1
    assert context.link.schedule.prb_length is not None
    assert int(context.link.schedule.prb_length.sum()) == 272
    assert context.link.schedule.frequency_instances is not None
    assert len(context.link.schedule.frequency_instances[0]) == 17


@pytest.mark.parametrize("source", ["srs", "perfect"])
def test_baseline_rejects_another_cqi_source_before_resetting_the_slot(
    source: Literal["srs", "perfect"],
) -> None:
    context = _context()
    context.params.dl_report_source = source
    reports = dict(context.feedback)
    csirs = reports["csirs"]
    reports["srs"] = replace(reports["srs"], reported_sinr=csirs.reported_sinr)
    reports["perfect"] = csirs
    context = replace(context, feedback=SchedulerFeedback(reports))
    context.link.schedule.served_ues[0, 0, 0] = 2
    context.link.tx_precoder[0].fill_(1)

    with pytest.raises(
        ValueError, match="the baseline scheduler requires dl_report_source='csirs'"
    ):
        BaselinePfScheduler().schedule_cell(context)

    assert int(context.link.schedule.served_ues[0, 0, 0]) == 2
    assert bool((context.link.tx_precoder[0] == 1).all())


def test_phase_one_skips_a_cell_with_nothing_to_send() -> None:
    context = _context()
    context.link.traffic.active_mask[:] = False

    assert BaselinePfScheduler().compute_priorities(context) is None


@pytest.mark.parametrize("rank,layer,allocation", [(1, 0, 1), (2, 1, 0)])
def test_phase_one_rejects_a_report_that_is_not_wideband(
    rank: int, layer: int, allocation: int
) -> None:
    context = _context(reported_rank=rank)
    _required(context.feedback["csirs"].reported_sinr)[0, layer, allocation, rank - 1] *= 2

    with pytest.raises(ValueError, match="the baseline scheduler requires wideband CSI-RS CQI"):
        BaselinePfScheduler().compute_priorities(context)


def test_phase_one_needs_both_feedback_sources() -> None:
    """The CQI comes from the UE and the beams from the gNB's own sounding."""
    p = _params()
    cqi_only = SchedulerFeedback({"csirs": _reports(p)["csirs"]})

    with pytest.raises(ValueError, match="needs a 'srs' feedback process"):
        BaselinePfScheduler().validate_policy(_context(p, feedback=cqi_only))


def test_phase_one_needs_the_soundings_singular_values() -> None:
    """Without them there is no ratio to convert the reported CQI with."""
    p = _params()
    reports = _reports(p)
    beams = reports["srs"]
    stripped = SchedulerFeedback(
        {
            "csirs": reports["csirs"],
            "srs": SchedulerReport("dl", beams.reported_precoder, beams.reported_rank),
        }
    )

    with pytest.raises(ValueError, match="carries no singular values"):
        BaselinePfScheduler().validate_policy(_context(p, feedback=stripped))
