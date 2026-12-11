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

from types import SimpleNamespace
from typing import cast

import pytest
import torch

from _sim_params import sim_params
from aerial_sls.channel.model import ChannelDrop
from aerial_sls.feedback.process import CsiDirection, CsiFeedbackReport, CsiSource, FeedbackProcess
from aerial_sls.feedback.state import FeedbackState
from aerial_sls.link_adaptation import LinkAdaptationModel
from aerial_sls.scheduler.greedy import GreedyPfScheduler
from aerial_sls.sim import initialize_downlink_slots, initialize_uplink_slots
from aerial_sls.state import init_link_state, init_sim_state


def _report(source: CsiSource, direction: CsiDirection) -> CsiFeedbackReport:
    return CsiFeedbackReport(
        source=source,
        measured_direction=direction,
        updated_slot=-1,
        channel_estimate=torch.zeros(1, 1),
        reported_precoder=torch.zeros(1),
        reported_rank=torch.ones(1),
        reported_sinr=torch.zeros(1) if direction == "dl" else None,
        effective_channel=torch.zeros(1) if direction == "ul" else None,
    )


def test_runtime_keeps_reports_keyed_by_csi_source() -> None:
    p = sim_params(num_tiers=0, num_ues_cell=1, num_slots=1)
    p.dl_report_source = "srs"
    state = initialize_downlink_slots(
        p,
        init_link_state(p, "dl"),
        [torch.zeros(0)] * p.num_ues,
        feedback=FeedbackState(
            reports={"csirs": _report("csirs", "dl"), "srs": _report("srs", "dl")}
        ),
    )

    assert set(state.feedback.reports) == {"csirs", "srs"}
    assert isinstance(state.link_adaptation_model, LinkAdaptationModel)
    assert isinstance(state.scheduler_model, GreedyPfScheduler)
    assert not hasattr(state.scheduler_model, "illa")


def test_runtime_rejects_a_missing_source() -> None:
    p = sim_params(num_tiers=0, num_ues_cell=1, num_slots=1)
    p.dl_report_source = "srs"
    dl = init_link_state(p, "dl")
    interferers = [torch.zeros(0)] * p.num_ues

    with pytest.raises(ValueError, match="source 'srs' is unavailable"):
        initialize_downlink_slots(
            p, dl, interferers, feedback=FeedbackState(reports={"csirs": _report("csirs", "dl")})
        )


def test_runtime_rejects_a_reciprocal_report() -> None:
    p = sim_params(num_tiers=0, num_ues_cell=1, num_slots=1)
    p.dl_report_source = "srs"

    with pytest.raises(NotImplementedError, match="reciprocal scheduler reports"):
        initialize_downlink_slots(
            p,
            init_link_state(p, "dl"),
            [torch.zeros(0)] * p.num_ues,
            feedback=FeedbackState(reports={"srs": _report("srs", "ul")}),
        )


def test_directional_runners_borrow_one_drop_feedback_state() -> None:
    p = sim_params(simulation_mode=5, tdd_pattern="DUSSS", num_tiers=0, num_ues_cell=1, num_slots=3)
    p.dl_report_source = "csirs"
    p.ul_report_source = "srs"
    p.feedback_processes = (
        FeedbackProcess("csirs", 1, 1, 0, ("D",)),
        FeedbackProcess("srs", 1, 1, 0, ("U",)),
    )
    serving = torch.zeros(p.num_ues, dtype=torch.long)
    state = init_sim_state(p, cast(ChannelDrop, SimpleNamespace(serving_cell=serving)))
    state.feedback.reports.update(csirs=_report("csirs", "dl"), srs=_report("srs", "ul"))
    assert state.downlink is not None
    downlink = initialize_downlink_slots(
        p, state.downlink, [torch.zeros(0)] * p.num_ues, feedback=state.feedback
    )
    assert state.uplink is not None
    uplink = initialize_uplink_slots(
        p, state.uplink, serving, torch.zeros(p.num_ues), None, feedback=state.feedback
    )

    assert downlink.feedback is uplink.feedback is state.feedback
    refreshed = _report("srs", "ul")
    uplink.feedback.reports["srs"] = refreshed
    uplink.feedback.occasion_slots["srs"].append(1)

    assert downlink.feedback.reports["srs"] is refreshed
    assert downlink.feedback.occasion_slots == {"csirs": [], "srs": [1]}
