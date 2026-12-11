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

"""Every live feedback process reaches the scheduler, as the only representation.

RAT 1 Phase 1 takes its SINR from CSI-RS and its beams from SRS, so a policy has
to see both in one slot. The context carries one mapping rather than a mapping
plus a separately converted selected report: the policy indexes the source its
algorithm wants, so there is no second copy to fall out of step, and each source
is converted and moved to the scheduler device once.

The mapping is complete: an uplink-measured SRS process arrives through
reciprocal conversion rather than being skipped, so the configured source is an
entry by construction and not by two rules happening to agree.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, TypedDict, Unpack, cast

import pytest
import torch

from aerial_sls import engine
from aerial_sls import sim as sim_module
from aerial_sls.api.csi import Csi
from aerial_sls.api.scene import Scene
from aerial_sls.api.sim_config import SimConfig
from aerial_sls.api.simulation import Simulation
from aerial_sls.channel import Channel
from aerial_sls.feedback.process import (
    CsiDirection,
    CsiFeedbackReport,
    CsiSource,
    SchedulerFeedback,
    SchedulerReport,
)
from aerial_sls.harq import prepare_harq_for_scheduling
from aerial_sls.link_adaptation import ILLA
from aerial_sls.runtime import RuntimeContext
from aerial_sls.scheduler.baseline.scheduler import TimeDomainSchedOutput
from aerial_sls.scheduler.greedy.algorithm import _Cell
from aerial_sls.scheduler.greedy.model import GreedyPfScheduler
from aerial_sls.scheduler.model import CellScheduleContext, PriorityResult
from aerial_sls.sim_params import SimParams
from aerial_sls.state import LinkState

from .test_scheduler import _params, _rank1_all_allocations, _state


def _report(direction: CsiDirection = "dl") -> SchedulerReport:
    return SchedulerReport(
        direction,
        reported_precoder=torch.zeros(1),
        reported_rank=torch.zeros(1),
    )


class _ContextFields(TypedDict, total=False):
    params: SimParams
    link: LinkState
    serving_cell_ues: torch.Tensor
    cell: int
    num_valid_slots: int
    feedback: SchedulerFeedback
    illa: ILLA


def _context(**overrides: Unpack[_ContextFields]) -> CellScheduleContext:
    fields: _ContextFields = {
        "params": cast(SimParams, SimpleNamespace(dl_report_source="csirs")),
        "link": cast(LinkState, object()),
        "serving_cell_ues": torch.zeros(1),
        "cell": 0,
        "num_valid_slots": 1,
        "feedback": SchedulerFeedback({"csirs": _report()}),
        "illa": cast(ILLA, object()),
    }
    return CellScheduleContext(**(fields | overrides))


@pytest.mark.parametrize("source,winner", [("csirs", 0), ("perfect", 1)])
def test_configured_source_controls_policy_scores_and_preserves_report_identity(
    source: CsiSource, winner: int
) -> None:
    """Give competing reports to the policy and observe its source and actual allocation.

    Args:
        source: Selected downlink report source.
        winner: Global UE ID with the higher SINR in the selected report.
    """
    params = _params(num_ues=2)
    params.dl_report_source = source
    link = _state(num_ues=2)
    _rank1_all_allocations(link, 0, sinr=30.0, basis=0)
    _rank1_all_allocations(link, 1, sinr=1.0, basis=0)
    csirs = link._test_report
    assert csirs.reported_sinr is not None
    perfect = replace(csirs, reported_sinr=csirs.reported_sinr.flip(0))
    feedback = SchedulerFeedback({"csirs": csirs, "perfect": perfect})
    prepare_harq_for_scheduling(link.harq, range(2), 1, enabled=True)
    context = CellScheduleContext(
        params=params,
        link=link,
        serving_cell_ues=torch.zeros(2, dtype=torch.float32),
        cell=0,
        num_valid_slots=0,
        feedback=feedback,
        illa=ILLA(),
    )

    result = GreedyPfScheduler().schedule_cell(context)

    assert result is not None
    assert result.policy_state.csi is {"csirs": csirs, "perfect": perfect}[source]
    assert result.queue_order == (winner, 1 - winner)
    assert int(link.schedule.served_ues[0, 0, 0]) == winner
    assert int(link.schedule.served_processes[0, 0, 0]) == 0
    assert int(link.schedule.mcs[0, 0, 0, 0]) == 15
    assert float(link.schedule.tbs[0, 0, 0, 0]) == 8968.0


def test_a_missing_source_names_what_is_available() -> None:
    """A policy asking for feedback nobody configured should say so plainly."""
    context = _context(feedback=SchedulerFeedback({"csirs": _report()}))

    with pytest.raises(KeyError, match=r"no 'srs' feedback in this slot; available: csirs"):
        context.feedback["srs"]

    with pytest.raises(KeyError, match="available: none"):
        SchedulerFeedback()["csirs"]


def test_a_missing_source_is_still_absent_rather_than_raising() -> None:
    """The Mapping contract holds, so a policy can probe before it commits."""
    feedback = SchedulerFeedback({"csirs": _report()})

    assert "srs" not in feedback
    assert feedback.get("srs") is None
    assert set(feedback) == {"csirs"}
    assert len(feedback) == 1


def test_a_key_that_names_no_source_is_rejected() -> None:
    """Centralized validation: a typo cannot masquerade as a missing source."""
    with pytest.raises(ValueError, match="unknown feedback source"):
        SchedulerFeedback({"csi_rs": _report()})  # ty: ignore[invalid-argument-type]  # Exercise invalid source validation.


def test_a_report_without_factors_names_what_it_is_missing() -> None:
    """WP1c skipped uplink-measured reports because conversion could not work.

    Now it can, so they come through — and the honest failure moved to the one
    case that is genuinely impossible: a report whose generator retained no SVD
    factors. Converting that would mean inventing beams, so it raises. The
    message names the source, because with several processes live the caller
    otherwise cannot tell which one is unconvertible.
    """
    stored = CsiFeedbackReport(
        source="srs",
        measured_direction="ul",
        updated_slot=0,
        channel_estimate=None,  # as persisted
        reported_precoder=torch.zeros(1),
        reported_rank=torch.zeros(1),
    )
    downlink = CsiFeedbackReport(
        source="csirs",
        measured_direction="dl",
        updated_slot=0,
        channel_estimate=None,
        reported_precoder=torch.zeros(1),
        reported_rank=torch.zeros(1),
        reported_sinr=torch.zeros(1),
    )

    with pytest.raises(NotImplementedError, match="'srs'"):
        SchedulerFeedback.from_reports({"csirs": downlink, "srs": stored}, direction="dl")


def _captured_feedback() -> tuple[
    list[tuple[SimParams, SchedulerFeedback]],
    Callable[..., PriorityResult[TimeDomainSchedOutput] | PriorityResult[_Cell] | None],
]:
    captured = []
    original = sim_module._schedule_one_cell

    def record(
        *args: Any, **kwargs: Any
    ) -> PriorityResult[TimeDomainSchedOutput] | PriorityResult[_Cell] | None:
        captured.append((args[1], args[6]))
        return original(*args, **kwargs)

    return captured, record


def test_a_downlink_run_delivers_every_live_process(monkeypatch: pytest.MonkeyPatch) -> None:
    """End to end: two configured processes, both visible to the scheduler."""
    scene = Scene(num_tiers=0, num_ues_cell=2)
    scene.drop_ues(seed=5)
    simulation = Simulation(
        scene, runtime=RuntimeContext(device="cpu"), csi=(Csi(type="csirs"), Csi(type="perfect"))
    )
    captured, record = _captured_feedback()
    monkeypatch.setattr(sim_module, "_schedule_one_cell", record)

    simulation.run(num_slots=2, verbose=False, skip_memory_check=True)

    assert captured, "the scheduler was never called"
    for _, feedback in captured:
        assert set(feedback) == {"csirs", "perfect"}
        assert all(report.direction == "dl" for report in feedback.values())


def test_the_configured_source_is_always_one_of_them(monkeypatch: pytest.MonkeyPatch) -> None:
    """The configured source is present, and carries the SINR scoring needs.

    Presence is structural now that the mapping is complete, so what is worth
    asserting is the part that is not: `reported_sinr` survives for the source
    the policy scores on, which reciprocal conversion drops for the sources it
    does not.
    """
    scene = Scene(num_tiers=0, num_ues_cell=2)
    scene.drop_ues(seed=5)
    simulation = Simulation(
        scene, runtime=RuntimeContext(device="cpu"), csi=(Csi(type="csirs"), Csi(type="perfect"))
    )
    captured, record = _captured_feedback()
    monkeypatch.setattr(sim_module, "_schedule_one_cell", record)

    simulation.run(num_slots=2, verbose=False, skip_memory_check=True)

    assert captured
    for params, feedback in captured:
        assert feedback[cast(CsiSource, params.dl_report_source)].reported_sinr is not None


def test_an_srs_process_reaches_the_downlink_by_reciprocity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The gap WP1c pinned, now closed — and closed a different way than pinned.

    That test blamed `_DEFAULT_SLOT_TYPES` and `engine._warmup_downlink` for
    keeping SRS uplink-only, which are the obstacles on the SRS-based
    downlink-beamforming route. That route turned out unreachable and was
    rejected. On the reciprocal route an uplink-only SRS process is correct, so
    neither needed lifting: what blocked delivery was `SchedulerReport.from_report`
    refusing a persisted report, which WP1f's retained factors fixed.

    Through `run_attached_simulation` rather than `Simulation.run`, because
    `validate_public_run_config` still refuses a bidirectional run — reciprocal
    beams need uplink slots to sound on, so this path stays internal until that
    gate lifts.
    """
    scene = Scene(num_tiers=0, num_ues_cell=1, bs_ant=(2, 2), bs_subarray=(1, 1), ue_ant=(1, 1))
    simulation = Simulation(
        scene,
        runtime=RuntimeContext(device="cpu"),
        channel=Channel(backend="native"),
        csi=(Csi(type="csirs"), Csi(type="srs")),
        sim=SimConfig(duplex="TDD", direction="both", tdd_pattern="DUSSS", num_slots=10, seed=7),
    )
    simulation.gen_drop()
    captured, record = _captured_feedback()
    monkeypatch.setattr(sim_module, "_schedule_one_cell", record)

    params = simulation.build_params(num_slots=10)
    assert simulation.drop is not None
    assert simulation._channel_model is not None
    engine.run_attached_simulation(
        params,
        simulation.drop,
        simulation._channel_model,
        generator=simulation._generator,
        seed=simulation._seed,
        gen_drop_seconds=simulation._gen_drop_seconds,
    )

    assert captured
    # From the first D slot onward: uplink warmup sounds before the slot loop.
    assert all(set(feedback) == {"csirs", "srs"} for _, feedback in captured)

    srs = captured[-1][1]["srs"]
    assert srs.direction == "dl", "an uplink sounding presented as a downlink view"
    assert srs.reported_sinr is None, "SINR does not survive the direction change"
    # The direction change swaps which end each factor sits at: the precoder
    # now spans the BS ports it will transmit from, the effective channel the
    # UE ports it arrives at. In the uplink report these were the other way up.
    assert srs.reported_precoder.shape[-4] == params.num_tx
    assert srs.effective_channel is not None
    assert srs.effective_channel.shape[-4] == params.num_rx
