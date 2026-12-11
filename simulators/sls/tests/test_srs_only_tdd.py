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

"""TDD sounding updates downlink feedback without creating uplink payload state."""

from __future__ import annotations

from typing import Any, cast

import pytest
import torch

import aerial_sls as sls
from aerial_sls import RuntimeContext, engine, sim, state
from aerial_sls.channel.model import ChannelModel
from aerial_sls.feedback.process import CsiFeedbackReport, SchedulerFeedback
from aerial_sls.results import FeedbackStats, TrialStats
from aerial_sls.sim import DownlinkSlotRuntime
from aerial_sls.sim_params import SimParams
from aerial_sls.state import LinkState, SimulationState


def _simulation(algorithm: str = "greedy", num_slots: int = 11) -> sls.Simulation:
    return sls.Simulation(
        sls.Scene(
            num_tiers=0,
            num_ues_cell=1,
            bs_ant=(2, 2),
            bs_subarray=(1, 1),
            ue_ant=(1, 1),
        ),
        channel=sls.Channel(backend="native"),
        csi=(
            sls.Csi(type="csirs", availability_rate_ms=2.5),
            sls.Csi(type="srs", availability_rate_ms=2.5),
        ),
        scheduler=sls.Scheduler(algorithm=algorithm, num_threads=1),
        harq=sls.Harq(mode="off"),
        phy=sls.Phy(bandwidth_mhz=20, receiver_num_threads=1),
        sim=sls.SimConfig(
            duplex="TDD", direction="dl", tdd_pattern="DDDSU", num_slots=num_slots, seed=7
        ),
        runtime=RuntimeContext(device="cpu"),
    )


def _guard_uplink_payload(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    initialized_directions = []
    init_link_state = state.init_link_state

    def capture_link(p: SimParams, direction: str) -> LinkState:
        assert direction == "dl"
        initialized_directions.append(direction)
        return init_link_state(p, direction)

    def reject_uplink_payload(*args: Any, **kwargs: Any) -> None:
        pytest.fail("DL-only sounding invoked uplink payload processing")

    monkeypatch.setattr(state, "init_link_state", capture_link)
    monkeypatch.setattr(engine, "initialize_uplink_slots", reject_uplink_payload)
    monkeypatch.setattr(engine, "run_uplink_slot", reject_uplink_payload)
    monkeypatch.setattr(sim, "schedule_greedy_ul", reject_uplink_payload)
    monkeypatch.setattr(sim, "receiver_cell_ul", reject_uplink_payload)
    return initialized_directions


def _assert_downlink_wall_clock_results(results: sls.SimResults) -> None:
    downlink = results.downlink
    assert downlink is not None
    assert downlink.active_slot_mask.tolist() == [
        True,
        True,
        True,
        False,
        False,
        True,
        True,
        True,
        False,
        False,
        True,
    ]
    assert torch.isfinite(downlink.user_tbs).all()
    assert downlink.user_tbs.sum() > 0
    assert downlink.num_active_slots == 7
    assert results.total_time == pytest.approx(11 * 0.0005)
    torch.testing.assert_close(
        downlink.ue_throughput(), downlink.user_tbs.reshape(-1) / (11 * 0.0005)
    )
    torch.testing.assert_close(
        downlink.cell_throughput(),
        downlink.cell_tbs.nansum(dim=-1).reshape(-1) / (11 * 0.0005),
    )
    inactive = ~downlink.active_slot_mask
    assert torch.isnan(downlink.cell_tbs[..., inactive]).all()
    assert torch.isnan(downlink.num_layers[..., inactive]).all()
    assert torch.isnan(downlink.num_ues[..., inactive]).all()


@pytest.mark.parametrize("algorithm", ["greedy", "baseline"])
def test_dl_only_scheduler_receives_current_srs_without_uplink_payload(
    monkeypatch: pytest.MonkeyPatch, algorithm: str
) -> None:
    simulation = _simulation(algorithm)
    initialized_directions = _guard_uplink_payload(monkeypatch)
    simulation_states = []
    reports_at_downlink = {}
    current_slot = None
    init_sim_state = engine.init_sim_state
    run_downlink_slot = engine.run_downlink_slot
    scheduler_feedback = SchedulerFeedback.from_reports

    def capture_state(*args: Any, **kwargs: Any) -> SimulationState:
        created = init_sim_state(*args, **kwargs)
        simulation_states.append(created)
        return created

    def capture_downlink(
        p: SimParams, runtime: DownlinkSlotRuntime, *args: Any, slot: int, **kwargs: Any
    ) -> None:
        nonlocal current_slot
        current_slot = slot
        shared = simulation_states[0]
        assert runtime.feedback is shared.feedback
        if slot == 0:
            assert shared.feedback.reports["csirs"].updated_slot == -1
            assert shared.feedback.reports["srs"].updated_slot == -1
            assert shared.feedback.occasion_slots == {"csirs": [], "srs": []}
        return run_downlink_slot(p, runtime, *args, slot=slot, **kwargs)

    def capture_scheduler_feedback(
        cls: type[SchedulerFeedback],
        reports: dict[str, CsiFeedbackReport],
        *,
        direction: str,
    ) -> SchedulerFeedback:
        assert direction == "dl"
        assert reports is simulation_states[0].feedback.reports
        reports_at_downlink[current_slot] = reports["srs"]
        return scheduler_feedback(reports, direction=direction)

    monkeypatch.setattr(engine, "init_sim_state", capture_state)
    monkeypatch.setattr(engine, "run_downlink_slot", capture_downlink)
    monkeypatch.setattr(SchedulerFeedback, "from_reports", classmethod(capture_scheduler_feedback))

    results = simulation.run()

    assert simulation.build_params().slot_duration == 0.0005
    assert results.uplink is None
    assert simulation_states[0].uplink is None
    assert initialized_directions == ["dl"]
    assert results.feedback.occasion_slots == {"csirs": (0, 5, 10), "srs": (4, 9)}
    assert {slot: report.updated_slot for slot, report in reports_at_downlink.items()} == {
        0: -1,
        1: -1,
        2: -1,
        5: 4,
        6: 4,
        7: 4,
        10: 9,
    }
    assert reports_at_downlink[0] is reports_at_downlink[1] is reports_at_downlink[2]
    assert reports_at_downlink[5] is reports_at_downlink[6] is reports_at_downlink[7]
    assert reports_at_downlink[0] is not reports_at_downlink[5]
    assert reports_at_downlink[5] is not reports_at_downlink[10]
    _assert_downlink_wall_clock_results(results)


@pytest.mark.parametrize(("coherence", "channel_slots"), [(1, [4, 14]), (20, [4])])
def test_sounding_uses_shared_history_fixed_inputs_and_only_due_channels(
    monkeypatch: pytest.MonkeyPatch, coherence: int, channel_slots: list[int]
) -> None:
    simulation = _simulation(num_slots=16)
    simulation.channel = sls.Channel(backend="native", coherence_slots=coherence)
    simulation.csi = (
        sls.Csi(type="csirs", availability_rate_ms=2.5),
        sls.Csi(type="srs", availability_rate_ms=5),
    )
    simulation_states = []
    generated_slots = []
    producer_channels = []
    feedback_stats = []
    init_sim_state = engine.init_sim_state
    initialize_downlink = engine.initialize_downlink_slots
    serving_channels = engine._serving_channels
    update_feedback = engine.update_uplink_feedback
    collect_stats = engine._collect_slot_stats

    def capture_state(*args: Any, **kwargs: Any) -> SimulationState:
        created = init_sim_state(*args, **kwargs)
        simulation_states.append(created)
        return created

    def capture_runtime(*args: Any, **kwargs: Any) -> DownlinkSlotRuntime:
        runtime = initialize_downlink(*args, **kwargs)
        assert runtime.feedback is simulation_states[0].feedback
        runtime.feedback.occasion_slots.clear()
        return runtime

    def capture_channels(
        p: SimParams,
        channel: object,
        states: list[list[object]],
        serving: torch.Tensor,
        slot: int,
        chunk: int | None,
    ) -> torch.Tensor:
        generated_slots.append(slot)
        return serving_channels(p, cast(ChannelModel, channel), states, serving, slot, chunk)

    def capture_update(p: SimParams, **kwargs: Any) -> None:
        assert simulation.drop is not None
        assert kwargs["tx_powers"] is simulation.drop.tx_powers_ul
        assert kwargs["range_loss_ul"] is simulation.drop.range_loss_ul
        assert kwargs["serving_cell"] is simulation.drop.serving_cell
        assert kwargs.get("locked_rank") is None
        assert simulation.drop.r_cov_ul is not None
        torch.testing.assert_close(
            kwargs["feedback_covariance"],
            simulation.drop.r_cov_ul[:, None].expand(-1, p.num_prbgs),
        )
        assert kwargs["feedback"] is simulation_states[0].feedback
        producer_channels.append(kwargs["h_serving"])
        return update_feedback(p, **kwargs)

    def capture_stats(
        *args: Any, **kwargs: Any
    ) -> tuple[TrialStats | None, TrialStats | None, FeedbackStats]:
        collected = collect_stats(*args, **kwargs)
        feedback_stats.append(collected[2])
        return collected

    monkeypatch.setattr(engine, "_collect_slot_stats", capture_stats)
    monkeypatch.setattr(engine, "init_sim_state", capture_state)
    monkeypatch.setattr(engine, "initialize_downlink_slots", capture_runtime)
    monkeypatch.setattr(engine, "_serving_channels", capture_channels)
    monkeypatch.setattr(engine, "update_uplink_feedback", capture_update)

    results = simulation.run()

    assert results.feedback is feedback_stats[0]
    assert results.feedback.occasion_slots == {"csirs": (0, 5, 10, 15), "srs": (4, 14)}
    assert simulation_states[0].feedback.occasion_slots == {"csirs": [0, 5, 10, 15], "srs": [4, 14]}
    assert generated_slots == channel_slots
    assert len(producer_channels) == 2
    assert (producer_channels[0] is producer_channels[1]) == (coherence == 20)
