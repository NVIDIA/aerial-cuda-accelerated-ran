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

"""Tests for Simulation orchestrator class."""

from __future__ import annotations

from typing import TypedDict

import matplotlib
import pytest
import torch

from aerial_sls import Channel, Csi, Harq, RuntimeContext, Scheduler, Traffic
from aerial_sls.api._errors import SimError
from aerial_sls.api.scene import Scene
from aerial_sls.api.sim_config import SimConfig
from aerial_sls.api.simulation import Simulation
from aerial_sls.engine import (
    run_attached_simulation,
    validate_public_run_config,
    validate_run_config,
)
from aerial_sls.traffic.factory import create_file_state
from aerial_sls.traffic.payload import FilePayloadState
from aerial_sls.traffic.queue import FileQueues

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # select the backend before importing pyplot


class _SrsOptions(TypedDict, total=False):
    offset_slots: int
    availability_rate_ms: float


class _SimulationOptions(TypedDict, total=False):
    csi: Csi | tuple[Csi, ...]
    sim: SimConfig
    harq: Harq
    traffic: Traffic


class _SchedulerOptions(TypedDict, total=False):
    dl_report_source: str
    ul_report_source: str


def test_gen_drop_verbose_reports_elapsed_time(capsys: pytest.CaptureFixture[str]) -> None:
    sim = Simulation(Scene(num_tiers=0, num_ues_cell=1), runtime=RuntimeContext(device="cpu"))

    sim.gen_drop(seed=0, verbose=True)

    output = capsys.readouterr().out
    assert "drop generated" in output
    assert f"{sim._gen_drop_seconds:.1f}s" in output


def test_gen_drop_is_quiet_by_default(capsys: pytest.CaptureFixture[str]) -> None:
    sim = Simulation(Scene(num_tiers=0, num_ues_cell=1), runtime=RuntimeContext(device="cpu"))

    sim.gen_drop(seed=0)

    output = capsys.readouterr()
    assert output.out == ""
    assert output.err == ""


def test_gen_drop_reproducible() -> None:
    s = Scene(num_tiers=0, num_ues_cell=3)
    sim1, sim2 = (
        Simulation(s, runtime=RuntimeContext(device="cpu")),
        Simulation(s, runtime=RuntimeContext(device="cpu")),
    )
    sim1.gen_drop(seed=7)
    sim2.gen_drop(seed=7)
    assert sim1.drop is not None
    assert sim2.drop is not None
    assert torch.allclose(sim1.drop.prop_loss, sim2.drop.prop_loss)


def test_run_uses_configured_seed_for_implicit_drop() -> None:
    config = SimConfig(num_slots=1, seed=7)
    sim1 = Simulation(
        Scene(num_tiers=0, num_ues_cell=1),
        channel=Channel(backend="native"),
        sim=config,
        runtime=RuntimeContext(device="cpu"),
    )
    sim2 = Simulation(
        Scene(num_tiers=0, num_ues_cell=1),
        channel=Channel(backend="native"),
        sim=config,
        runtime=RuntimeContext(device="cpu"),
    )

    results1 = sim1.run(num_slots=1)
    results2 = sim2.run(num_slots=1)

    assert results1.metadata.seed == results2.metadata.seed == 7
    assert sim1.drop is not None
    assert sim2.drop is not None
    assert torch.equal(sim1.drop.prop_loss, sim2.drop.prop_loss)


def test_plot_ues_requires_drop() -> None:
    sim = Simulation(Scene(num_tiers=0, num_ues_cell=3), runtime=RuntimeContext(device="cpu"))
    with pytest.raises(SimError):
        sim.plot_ues(color_by="sinr")


def test_run_returns_results() -> None:
    sim = Simulation(Scene(num_tiers=0, num_ues_cell=3), runtime=RuntimeContext(device="cpu"))
    assert sim.drop is None
    results = sim.run(num_slots=1)
    assert results.user_tbs is not None
    assert results.run_seconds is not None and results.run_seconds > 0
    assert sim._run_seconds == results.run_seconds
    assert results.downlink is not None
    scheduler = results.downlink.scheduler
    assert scheduler is not None
    assert scheduler.transmission_state is not None
    assert scheduler.queue_position is not None
    queued = scheduler.queue_position >= 0
    assert bool(queued.any())
    assert bool((scheduler.transmission_state[queued] == 1).all())


def test_run_uses_configured_num_slots_by_default() -> None:
    sim = Simulation(
        Scene(num_tiers=0, num_ues_cell=1),
        sim=SimConfig(num_slots=1),
        runtime=RuntimeContext(device="cpu"),
    )

    results = sim.run()

    assert results.num_slots == 1


def _fdd_uplink_simulation() -> Simulation:
    return Simulation(
        Scene(num_tiers=0, num_ues_cell=1),
        csi=Csi(type="srs"),
        sim=SimConfig(duplex="FDD", direction="ul", num_slots=1),
        runtime=RuntimeContext(device="cpu"),
    )


def test_run_rejects_uplink_before_drop(monkeypatch: pytest.MonkeyPatch) -> None:
    sim = _fdd_uplink_simulation()
    monkeypatch.setattr(sim, "gen_drop", lambda **_: pytest.fail("generated a drop"))

    with pytest.raises(NotImplementedError, match="manual validation"):
        sim.run(num_slots=1)


@pytest.mark.parametrize(
    ("pattern", "srs_kwargs", "error", "message"),
    [
        ("DDDDS", {}, ValueError, "no schedulable slot phase exists for srs"),
        ("DDDSU", {"offset_slots": 0}, ValueError, "incompatible slot type"),
        (
            "DDDSU",
            {"availability_rate_ms": 0.5},
            ValueError,
            "no schedulable slot phase exists for srs",
        ),
        (
            "DDDSU",
            {"availability_rate_ms": 0.75},
            ValueError,
            "whole number of slots",
        ),
        (
            "DDDSU",
            {"availability_rate_ms": 0.25},
            NotImplementedError,
            "sub-slot feedback periodicity",
        ),
    ],
)
def test_dl_only_tdd_rejects_unusable_srs_timing_before_drop(
    monkeypatch: pytest.MonkeyPatch,
    pattern: str,
    srs_kwargs: _SrsOptions,
    error: type[Exception],
    message: str,
) -> None:
    simulation = Simulation(
        Scene(num_tiers=0, num_ues_cell=1),
        channel=Channel(backend="native"),
        csi=(Csi(type="csirs"), Csi(type="srs", **srs_kwargs)),
        sim=SimConfig(duplex="TDD", direction="dl", tdd_pattern=pattern, num_slots=1),
        runtime=RuntimeContext(device="cpu"),
    )
    monkeypatch.setattr(
        simulation, "gen_drop", lambda **_: pytest.fail("channel generation was reached")
    )

    with pytest.raises(error, match=message):
        simulation.run(skip_memory_check=True)


def test_internal_runtime_dispatches_fdd_uplink() -> None:
    sim = _fdd_uplink_simulation()
    sim.gen_drop(seed=0)
    p = sim.build_params(num_slots=1)

    assert sim.drop is not None
    assert sim._channel_model is not None
    results = run_attached_simulation(
        p,
        sim.drop,
        sim._channel_model,
        generator=sim._generator,
        seed=sim._seed,
        gen_drop_seconds=sim._gen_drop_seconds,
    )

    assert results.uplink is not None and results.downlink is None
    assert results.slot_types == ("U",)
    assert results.run_seconds is not None and results.run_seconds > 0


@pytest.mark.parametrize(
    ("block", "message"),
    [
        ({"harq": "chase"}, "uplink HARQ timing"),
        ({"traffic": "nfb"}, "TDD NFB traffic"),
        ({"csi": "perfect"}, "bidirectional perfect feedback"),
    ],
)
def test_run_rejects_unsupported_tdd_before_drop(
    monkeypatch: pytest.MonkeyPatch, block: dict[str, str], message: str
) -> None:
    kwargs: _SimulationOptions = {
        "csi": (Csi(type="csirs"), Csi(type="srs")),
        "sim": SimConfig(duplex="TDD", direction="both", tdd_pattern="DUSSS"),
    }
    if "harq" in block:
        kwargs["harq"] = Harq(mode=block["harq"])
    if "traffic" in block:
        kwargs["traffic"] = Traffic(model=block["traffic"])
    if "csi" in block:
        kwargs["csi"] = Csi(type=block["csi"])
    sim = Simulation(
        Scene(num_tiers=0, num_ues_cell=1), **kwargs, runtime=RuntimeContext(device="cpu")
    )
    monkeypatch.setattr(sim, "gen_drop", lambda **_: pytest.fail("generated a drop"))

    with pytest.raises(NotImplementedError, match=message):
        sim.run(num_slots=2)


@pytest.mark.parametrize(
    ("algorithm", "direction", "harq_mode", "parameters", "supported"),
    [
        ("greedy", "dl", "off", {}, True),
        ("greedy", "dl", "chase", {}, True),
        ("greedy", "dl", "ir", {}, True),
        ("greedy", "ul", "off", {}, False),
        ("greedy", "both", "off", {}, False),
        ("baseline", "dl", "off", {}, True),
        ("baseline", "dl", "off", {"max_layers_per_allocation": 1}, True),
        ("baseline", "dl", "chase", {"max_layers_per_allocation": 1}, True),
        ("baseline", "dl", "ir", {"max_layers_per_allocation": 1}, True),
        ("baseline", "dl", "chase", {}, True),
        ("baseline", "dl", "ir", {}, True),
        ("baseline", "ul", "off", {}, False),
        ("baseline", "both", "off", {}, False),
        ("baseline", "ul", "off", {"max_layers_per_allocation": 1}, False),
        ("baseline", "both", "off", {"max_layers_per_allocation": 1}, False),
    ],
)
def test_tdd_nfb_scope_allows_downlink_and_rejects_other_directions(
    monkeypatch: pytest.MonkeyPatch,
    algorithm: str,
    direction: str,
    harq_mode: str,
    parameters: dict[str, int],
    supported: bool,
) -> None:
    simulation = Simulation(
        Scene(num_tiers=0, num_ues_cell=1),
        channel=Channel(backend="native"),
        csi=(Csi(type="csirs"), Csi(type="srs")),
        scheduler=Scheduler(algorithm=algorithm, parameters=parameters),
        harq=Harq(mode=harq_mode),
        traffic=Traffic(model="nfb"),
        sim=SimConfig(duplex="TDD", direction=direction, tdd_pattern="DDDSU", num_slots=5),
    )
    params = simulation.build_params()
    if direction in {"dl", "ul"}:
        file_state = create_file_state(params, direction)
        assert isinstance(file_state, FilePayloadState if supported else FileQueues)
    if supported:
        validate_run_config(params)
        validate_public_run_config(params)
        return
    with pytest.raises(NotImplementedError, match="TDD NFB traffic"):
        validate_run_config(params)
    monkeypatch.setattr(simulation, "gen_drop", lambda **_: pytest.fail("generated a drop"))

    with pytest.raises(NotImplementedError, match="TDD NFB traffic"):
        simulation.run(skip_memory_check=True)


@pytest.mark.parametrize(
    ("scheduler_kwargs", "direction"),
    [
        ({"dl_report_source": "srs"}, "dl"),
        ({"ul_report_source": "csirs"}, "ul"),
    ],
)
def test_run_rejects_cross_direction_scheduler_reports_before_drop(
    monkeypatch: pytest.MonkeyPatch, scheduler_kwargs: _SchedulerOptions, direction: str
) -> None:
    sim = Simulation(
        Scene(num_tiers=0, num_ues_cell=1),
        csi=(Csi(type="csirs"), Csi(type="srs")),
        scheduler=Scheduler(**scheduler_kwargs),
        sim=SimConfig(duplex="TDD", direction="both", tdd_pattern="DUSSS"),
        runtime=RuntimeContext(device="cpu"),
    )
    monkeypatch.setattr(sim, "gen_drop", lambda **_: pytest.fail("generated a drop"))

    with pytest.raises(ValueError, match=f"configured {direction} report source"):
        sim.run(num_slots=2)


def test_run_records_independent_feedback_processes() -> None:
    sim = Simulation(
        Scene(num_tiers=0, num_ues_cell=1),
        csi=(
            Csi(type="csirs", availability_rate_ms=1),
            Csi(type="perfect", availability_rate_ms=1.5),
        ),
        scheduler=Scheduler(dl_report_source="csirs"),
        runtime=RuntimeContext(device="cpu"),
    )

    results = sim.run(num_slots=3)

    assert results.feedback.occasion_slots == {"csirs": (0, 2), "perfect": (0,)}
    assert results.downlink is not None
    scheduler = results.downlink.scheduler
    assert scheduler is not None
    assert scheduler.algorithm == "greedy"
    assert scheduler.priority is not None
    assert scheduler.priority.shape == (results.user_tbs.shape[1], 3)
    assert scheduler.spatial_position is not None
    assert scheduler.spatial_position.shape[2] == 3
    assert scheduler.priority.device.type == "cpu"
    params = sim.build_params(num_slots=3)
    assert scheduler.pf_weights.shape == (params.num_ues, 3)
    assert scheduler.ues_scheduled.shape == (params.num_cells, 3)
    assert scheduler.olla_offset.shape == (params.num_ues, params.max_bs_rank)


def test_run_reuses_existing_drop() -> None:
    scene = Scene(num_tiers=0, num_ues_cell=3)
    sim = Simulation(scene, runtime=RuntimeContext(device="cpu"))
    assert sim.scene is scene
    sim.gen_drop(seed=0)
    drop_before = sim.drop
    sim.run(num_slots=1)
    assert sim.drop is drop_before
    assert sim.scene is scene


def test_plot_ues_sinr() -> None:
    sim = Simulation(Scene(num_tiers=0, num_ues_cell=3), runtime=RuntimeContext(device="cpu"))
    sim.gen_drop(seed=0)
    fig, ax = plt.subplots()
    result = sim.plot_ues(color_by="sinr", ax=ax)
    assert result is ax
    plt.close(fig)
