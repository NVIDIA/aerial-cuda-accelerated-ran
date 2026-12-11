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

"""Reject unsupported signaling before channel generation or payload initialization."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest

import aerial_sls as sls
from aerial_sls import (
    Channel,
    Csi,
    Harq,
    Phy,
    RuntimeContext,
    Scene,
    Scheduler,
    SimConfig,
    Simulation,
    engine,
    sim,
)
from aerial_sls.channel.model import ChannelDrop, ChannelModel
from aerial_sls.feedback.state import FeedbackState
from aerial_sls.sim_params import SimParams
from aerial_sls.state import SimulationState


def _simulation(
    *,
    csi: sls.Csi | tuple[sls.Csi, ...] | None = None,
    duplex: str = "TDD",
    direction: str = "dl",
    scheduler: sls.Scheduler | None = None,
) -> sls.Simulation:
    return Simulation(
        Scene(num_tiers=0, num_ues_cell=1),
        channel=Channel(backend="native"),
        csi=(Csi(type="csirs"), Csi(type="srs")) if csi is None else csi,
        scheduler=Scheduler(algorithm="baseline") if scheduler is None else scheduler,
        sim=SimConfig(
            duplex=duplex,
            direction=direction,
            tdd_pattern="DDDSU" if duplex == "TDD" else "",
            num_slots=1,
        ),
        runtime=RuntimeContext(device="cpu"),
    )


def _forbid_drop(monkeypatch: pytest.MonkeyPatch, simulation: sls.Simulation) -> None:
    monkeypatch.setattr(
        simulation, "gen_drop", lambda **_: pytest.fail("channel generation was reached")
    )


def test_baseline_fdd_parameters_are_valid_but_run_requires_tdd_reciprocity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    simulation = _simulation(duplex="FDD")
    params = simulation.build_params()
    assert params.scheduler.algorithm == "baseline"
    assert params.simulation_mode == 1
    _forbid_drop(monkeypatch, simulation)

    with pytest.raises(ValueError) as error:
        simulation.run(skip_memory_check=True)

    message = str(error.value).lower()
    assert "baseline" in message
    assert "tdd" in message
    assert "reciproc" in message


@pytest.mark.parametrize(
    ("processes", "missing_source"),
    [
        ((Csi(type="csirs"),), "srs"),
        ((Csi(type="perfect"), Csi(type="srs")), "csirs"),
    ],
)
def test_baseline_requires_both_configured_sources_before_drop(
    monkeypatch: pytest.MonkeyPatch, processes: tuple[Csi] | tuple[Csi, Csi], missing_source: str
) -> None:
    simulation = _simulation(csi=processes)
    simulation.build_params()
    _forbid_drop(monkeypatch, simulation)

    with pytest.raises(ValueError) as error:
        simulation.run(skip_memory_check=True)

    message = str(error.value).lower()
    assert "baseline" in message
    assert missing_source in message
    assert "process" in message
    assert "configur" in message


def test_baseline_rejects_another_configured_downlink_source_before_drop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    simulation = _simulation(
        csi=(Csi(type="csirs"), Csi(type="srs"), Csi(type="perfect")),
        scheduler=Scheduler(algorithm="baseline", dl_report_source="perfect"),
    )
    _forbid_drop(monkeypatch, simulation)

    with pytest.raises(ValueError, match="baseline.*dl_report_source.*csirs"):
        simulation.run(skip_memory_check=True)


@pytest.mark.parametrize("mode", ["chase", "ir"])
def test_baseline_accepts_chase_and_ir_run_configuration(mode: str) -> None:
    simulation = _simulation()
    simulation.harq = Harq(mode=mode)
    engine.validate_run_config(simulation.build_params())


@pytest.mark.parametrize(
    ("simulation_mode", "sources", "report_source", "message"),
    [
        (1, (), "perfect", "the baseline scheduler requires TDD reciprocity for SRS beams"),
        (
            3,
            (),
            "perfect",
            "the baseline scheduler requires a configured 'csirs' feedback process",
        ),
        (
            3,
            ("csirs",),
            "perfect",
            "the baseline scheduler requires a configured 'srs' feedback process",
        ),
        (
            3,
            ("csirs", "srs"),
            "perfect",
            "the baseline scheduler requires dl_report_source='csirs'",
        ),
    ],
)
def test_baseline_prerequisite_errors_precede_unsupported_tdd_traffic(
    simulation_mode: int,
    sources: tuple[()] | tuple[str] | tuple[str, str],
    report_source: str,
    message: str,
) -> None:
    params = SimpleNamespace(
        scheduler=Scheduler(algorithm="baseline"),
        direction="dl",
        simulation_mode=simulation_mode,
        feedback_processes=tuple(SimpleNamespace(source=source) for source in sources),
        dl_report_source=report_source,
        traffic_model=True,
    )

    with pytest.raises(ValueError) as error:
        engine.validate_run_config(cast(SimParams, params))

    assert str(error.value) == message


@pytest.mark.parametrize("missing_source", ["csirs", "srs"])
def test_configured_source_without_a_warmup_report_is_an_initialization_failure(
    monkeypatch: pytest.MonkeyPatch, missing_source: str
) -> None:
    params = _simulation().build_params()
    state = SimpleNamespace(downlink=object(), uplink=None, feedback=FeedbackState())
    monkeypatch.setattr(engine, "init_sim_state", lambda *_, **__: state)
    monkeypatch.setattr(
        engine,
        "_warmup_downlink",
        lambda *_, **__: {} if missing_source == "csirs" else {"csirs": object()},
    )
    monkeypatch.setattr(
        engine,
        "_warmup_uplink",
        lambda *_, **__: {} if missing_source == "srs" else {"srs": object()},
    )
    monkeypatch.setattr(
        engine,
        "initialize_downlink_slots",
        lambda *_, **__: pytest.fail("payload initialization was reached"),
    )
    drop = SimpleNamespace(strong_interferers=None, release_channel=lambda: None)
    channel = SimpleNamespace(release_slot_cache=lambda: None)

    with pytest.raises(ValueError) as error:
        engine._run_slots(
            params, cast(ChannelDrop, drop), cast(ChannelModel, channel), None, None, None
        )

    message = str(error.value).lower()
    assert missing_source in message
    assert "configured" in message
    assert any(word in message for word in ("initializ", "producer", "warmup"))
    assert "configure both" not in message


@pytest.mark.parametrize("direction", ["ul", "both"])
def test_independent_srs_does_not_enable_public_uplink_payload(
    monkeypatch: pytest.MonkeyPatch, direction: str
) -> None:
    simulation = _simulation(direction=direction, scheduler=Scheduler())
    _forbid_drop(monkeypatch, simulation)

    with pytest.raises(NotImplementedError, match="manual validation"):
        simulation.run(skip_memory_check=True)


def test_srs_special_slots_remain_unsupported() -> None:
    with pytest.raises(ValueError, match="invalid slot types for srs"):
        Csi(type="srs", slot_types=("U", "S"))


def _small_simulation(
    *, duplex: str, downlink_source: str, offset_slots: int | None = None
) -> sls.Simulation:
    return Simulation(
        Scene(
            num_tiers=0,
            num_ues_cell=1,
            bs_ant=(2, 2),
            bs_subarray=(1, 1),
            ue_ant=(1, 1),
        ),
        channel=Channel(backend="native"),
        csi=(
            Csi(
                type=downlink_source,
                availability_rate_ms=2.5,
                offset_slots=offset_slots,
            ),
            Csi(type="srs", availability_rate_ms=2.5),
        ),
        scheduler=Scheduler(num_threads=1),
        phy=Phy(bandwidth_mhz=20, receiver_num_threads=1),
        sim=SimConfig(
            duplex=duplex,
            direction="dl",
            tdd_pattern="DDDSU" if duplex == "TDD" else "",
            num_slots=6,
            seed=7,
        ),
        runtime=RuntimeContext(device="cpu"),
    )


@pytest.mark.parametrize("perfect_offset", [None, 4])
def test_tdd_srs_does_not_overwrite_downlink_perfect_feedback(
    monkeypatch: pytest.MonkeyPatch, perfect_offset: int | None
) -> None:
    simulation = _small_simulation(
        duplex="TDD", downlink_source="perfect", offset_slots=perfect_offset
    )
    states = []
    reports_at_downlink = {}
    initialize = engine.init_sim_state
    run_downlink = engine.run_downlink_slot

    def capture_state(*args: Any, **kwargs: Any) -> SimulationState:
        state = initialize(*args, **kwargs)
        states.append(state)
        return state

    def capture_downlink(*args: Any, slot: int, **kwargs: Any) -> None:
        report = states[0].feedback.reports["perfect"]
        assert report.measured_direction == "dl"
        reports_at_downlink[slot] = report
        return run_downlink(*args, slot=slot, **kwargs)

    monkeypatch.setattr(engine, "init_sim_state", capture_state)
    monkeypatch.setattr(engine, "run_downlink_slot", capture_downlink)

    results = simulation.run(skip_memory_check=True)

    assert reports_at_downlink[0].updated_slot == -1
    assert reports_at_downlink[5].updated_slot == (0 if perfect_offset is None else -1)
    assert states[0].feedback.reports["perfect"].measured_direction == "dl"
    assert states[0].feedback.reports["srs"].measured_direction == "ul"
    assert states[0].feedback.reports["srs"].updated_slot == 4
    assert results.feedback.occasion_slots["srs"] == (4,)
    assert results.feedback.occasion_slots.get("perfect", ()) == (
        (0, 5) if perfect_offset is None else ()
    )
    assert results.uplink is None


def test_fdd_unused_srs_does_not_initialize_or_execute_signaling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    simulation = _small_simulation(duplex="FDD", downlink_source="csirs")
    assert not simulation.build_params().needs_ul_measurements

    def reject_srs(*args: Any, **kwargs: Any) -> None:
        pytest.fail("DL-only FDD invoked uplink signaling")

    monkeypatch.setattr(engine, "_warmup_uplink", reject_srs)
    monkeypatch.setattr(sim, "update_uplink_feedback", reject_srs)
    if hasattr(engine, "update_uplink_feedback"):
        monkeypatch.setattr(engine, "update_uplink_feedback", reject_srs)

    results = simulation.run(skip_memory_check=True)

    assert simulation.drop is not None
    assert simulation.drop.range_loss_ul is None
    assert simulation.drop.tx_powers_ul is None
    assert simulation.drop.r_cov_ul is None
    assert results.feedback.occasion_slots.get("srs", ()) == ()
    assert results.feedback.occasion_slots["csirs"] == (0, 5)
    assert results.uplink is None
