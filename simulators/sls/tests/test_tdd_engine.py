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

from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

import aerial_sls as sls
from aerial_sls import RuntimeContext, engine
from aerial_sls import sim as slot_kernels
from aerial_sls.api.sim_config import SimConfig
from aerial_sls.channel.model import ChannelDrop, ChannelModel
from aerial_sls.engine import _serving_channels
from aerial_sls.feedback.state import FeedbackState
from aerial_sls.sim_params import SimParams


class _ChunkedChannel:
    def gen_slot_chunks(
        self, states: list[list[object]], islot: int, *, chunk: int | None
    ) -> Iterator[tuple[list[int], torch.Tensor]]:
        del states, islot, chunk
        values = torch.zeros(3, 2, 2, 1, 1, dtype=torch.complex64)
        for ue in range(3):
            for cell in range(2):
                values[ue, cell].fill_(10 * ue + cell)
        yield [0, 1], values[:2]
        yield [2], values[2:]

    def gen_slot(self, states: list[list[object]], islot: int) -> torch.Tensor:
        raise AssertionError("dense channel generation was used")


class _SimulationState:
    def __init__(self) -> None:
        self.feedback = FeedbackState()
        self.downlink = object()
        self.uplink = object()


class RecordingChannel:
    def __init__(self) -> None:
        self.release_calls = 0

    def release_slot_cache(self) -> None:
        self.release_calls += 1


def _mixed_case() -> tuple[SimpleNamespace, SimpleNamespace, _SimulationState]:
    p = SimpleNamespace(
        runtime=RuntimeContext(device="cpu"),
        scheduler=sls.Scheduler(),
        simulation_mode=5,
        direction="both",
        traffic_model=False,
        feedback_processes=(),
        dl_report_source="csirs",
        ul_report_source="srs",
        harq=SimpleNamespace(mode="off"),
        num_cells=3,
        num_ues=3,
        num_slots=5,
        slot_duration=0.0005,
        tdd_pattern="DUS",
        channel_coherence_slots=2,
    )
    drop = SimpleNamespace(
        serving_cell=torch.arange(3),
        strong_interferers=None,
        tx_powers_ul=torch.ones(3),
        r_cov_ul=torch.zeros(3),
        states=None,
        range_loss=None,
        range_loss_ul=torch.zeros(3, 3),
        r_cov_weak=None,
        r_cov_pow_cell_nfb=None,
        r_cov_ul_weak=torch.zeros(3),
        release_channel=lambda: None,
    )
    return p, drop, _SimulationState()


def _install_runtime_stubs(monkeypatch: pytest.MonkeyPatch, sim_state: _SimulationState) -> None:
    downlink_runtime = SimpleNamespace(_scheduler_pool=None)
    monkeypatch.setattr(engine, "init_sim_state", lambda *args, **kwargs: sim_state)
    monkeypatch.setattr(engine, "_warmup_downlink", lambda *args: {})
    monkeypatch.setattr(engine, "_warmup_uplink", lambda *args: {})
    monkeypatch.setattr(
        engine, "initialize_downlink_slots", lambda *args, **kwargs: downlink_runtime
    )
    monkeypatch.setattr(engine, "initialize_uplink_slots", lambda *args, **kwargs: "ul")
    monkeypatch.setattr(engine, "ue_arrival", lambda *args, **kwargs: None)
    monkeypatch.setattr(engine, "_serving_channels", lambda *args, **kwargs: torch.empty(0))
    monkeypatch.setattr(engine, "run_downlink_slot", lambda *args, **kwargs: None)
    monkeypatch.setattr(engine, "run_uplink_slot", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        engine,
        "_runtime_stats",
        lambda runtime, *args, **kwargs: "dl" if runtime is downlink_runtime else runtime,
    )


def test_tdd_uplink_keeps_only_serving_channels_from_chunks() -> None:
    channels = _serving_channels(
        cast(SimParams, SimpleNamespace(num_ues=3)),
        cast(ChannelModel, _ChunkedChannel()),
        states=[],
        serving_cell=torch.tensor([1, 0, 1]),
        slot=4,
        chunk=2,
    )

    assert channels.shape == (3, 2, 1, 1)
    assert channels[:, 0, 0, 0].real.tolist() == [1, 10, 21]


def test_mixed_tdd_dispatches_each_active_slot(monkeypatch: pytest.MonkeyPatch) -> None:
    p, drop, sim_state = _mixed_case()
    channel = RecordingChannel()
    slots = []

    _install_runtime_stubs(monkeypatch, sim_state)
    monkeypatch.setattr(
        engine,
        "run_downlink_slot",
        lambda *args, slot, **kwargs: slots.append(("D", slot)),
    )
    monkeypatch.setattr(
        engine,
        "run_uplink_slot",
        lambda *args, slot, **kwargs: slots.append(("U", slot)),
    )
    downlink, uplink, feedback = engine._run_slots(
        cast(SimParams, p), cast(ChannelDrop, drop), cast(ChannelModel, channel), None, 2, None
    )

    assert (downlink, uplink) == ("dl", "ul")
    assert feedback.occasion_slots == {}
    assert slots == [("D", 0), ("U", 1), ("D", 3), ("U", 4)]
    assert channel.release_calls == 1


def test_run_slots_releases_cache_when_downlink_slot_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    p, drop, sim_state = _mixed_case()
    channel = RecordingChannel()
    _install_runtime_stubs(monkeypatch, sim_state)

    def fail_slot(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("injected slot failure")

    monkeypatch.setattr(engine, "run_downlink_slot", fail_slot)

    with pytest.raises(RuntimeError, match="injected slot failure"):
        engine._run_slots(
            cast(SimParams, p), cast(ChannelDrop, drop), cast(ChannelModel, channel), None, 2, None
        )

    assert channel.release_calls == 1


def test_run_slots_releases_cache_when_warmup_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    p, drop, sim_state = _mixed_case()
    channel = RecordingChannel()
    _install_runtime_stubs(monkeypatch, sim_state)

    def fail_warmup(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("injected warmup failure")

    monkeypatch.setattr(engine, "_warmup_downlink", fail_warmup)

    with pytest.raises(RuntimeError, match="injected warmup failure"):
        engine._run_slots(
            cast(SimParams, p), cast(ChannelDrop, drop), cast(ChannelModel, channel), None, 2, None
        )

    assert channel.release_calls == 1


def test_mixed_tdd_reuses_uplink_channel_within_coherence_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = SimpleNamespace(
        runtime=RuntimeContext(device="cpu"),
        scheduler=sls.Scheduler(),
        simulation_mode=5,
        direction="both",
        traffic_model=False,
        feedback_processes=(),
        dl_report_source="csirs",
        ul_report_source="srs",
        harq=SimpleNamespace(mode="off"),
        num_cells=3,
        num_ues=3,
        num_slots=5,
        slot_duration=0.0005,
        tdd_pattern="DUUUS",
        channel_coherence_slots=2,
    )
    drop = SimpleNamespace(
        serving_cell=torch.arange(3),
        strong_interferers=None,
        tx_powers_ul=torch.ones(3),
        r_cov_ul=torch.zeros(3),
        states=None,
        range_loss=None,
        range_loss_ul=torch.zeros(3, 3),
        r_cov_weak=None,
        r_cov_pow_cell_nfb=None,
        r_cov_ul_weak=torch.zeros(3),
        release_channel=lambda: None,
    )
    channel = SimpleNamespace(release_slot_cache=lambda: None)
    generated_slots = []

    sim_state = _SimulationState()
    downlink_runtime = SimpleNamespace(_scheduler_pool=None)
    monkeypatch.setattr(engine, "init_sim_state", lambda *args, **kwargs: sim_state)
    monkeypatch.setattr(engine, "_warmup_downlink", lambda *args: {})
    monkeypatch.setattr(engine, "_warmup_uplink", lambda *args: {})
    monkeypatch.setattr(
        engine, "initialize_downlink_slots", lambda *args, **kwargs: downlink_runtime
    )
    monkeypatch.setattr(engine, "initialize_uplink_slots", lambda *args, **kwargs: "ul")
    monkeypatch.setattr(engine, "ue_arrival", lambda *args, **kwargs: None)

    def record_serving_channels(
        _p: SimpleNamespace,
        _channel: object,
        _states: None,
        _serving: torch.Tensor,
        slot: int,
        _chunk: int | None,
    ) -> torch.Tensor:
        generated_slots.append(slot)
        return torch.empty(0)

    monkeypatch.setattr(
        engine,
        "_serving_channels",
        record_serving_channels,
    )
    monkeypatch.setattr(engine, "run_downlink_slot", lambda *args, **kwargs: None)
    monkeypatch.setattr(engine, "run_uplink_slot", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        engine,
        "_runtime_stats",
        lambda runtime, *args, **kwargs: "dl" if runtime is downlink_runtime else runtime,
    )

    engine._run_slots(
        cast(SimParams, p), cast(ChannelDrop, drop), cast(ChannelModel, channel), None, 2, None
    )

    assert generated_slots == [1, 2]


@pytest.mark.parametrize("rank_mode", ["locked", "free"])
def test_internal_mixed_tdd_updates_feedback_once_and_preserves_directional_results(
    monkeypatch: pytest.MonkeyPatch, rank_mode: str
) -> None:
    calls = []
    update_feedback = slot_kernels.update_uplink_feedback

    def capture_update(p: SimParams, **kwargs: Any) -> None:
        locked = kwargs["locked_rank"]
        if rank_mode == "locked":
            assert locked.shape == (p.num_ues, p.num_prbgs)
        else:
            assert locked is None
        update_feedback(p, **kwargs)
        calls.append(kwargs["slot"])

    monkeypatch.setattr(slot_kernels, "update_uplink_feedback", capture_update)
    monkeypatch.setattr(engine, "update_uplink_feedback", capture_update)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        scene = sls.Scene(
            num_tiers=0,
            num_ues_cell=1,
            bs_ant=(2, 2),
            bs_subarray=(1, 1),
            ue_ant=(1, 1),
        )
        sim = sls.Simulation(
            scene,
            channel=sls.Channel(backend="native"),
            csi=(
                sls.Csi(type="csirs", availability_rate_ms=2.5),
                sls.Csi(type="srs", availability_rate_ms=2.5),
            ),
            harq=sls.Harq(retx_csi_rank=rank_mode),
            phy=sls.Phy(bandwidth_mhz=20),
            sim=SimConfig(
                duplex="TDD",
                direction="both",
                tdd_pattern="DUSSS",
                num_slots=7,
                seed=7,
            ),
            runtime=RuntimeContext(device="cpu"),
        )
        sim.gen_drop(seed=7)
        assert sim.drop is not None
        assert sim._channel_model is not None
        result = engine.run_attached_simulation(
            sim.build_params(),
            sim.drop,
            sim._channel_model,
            generator=sim._generator,
            seed=sim._seed,
            gen_drop_seconds=sim._gen_drop_seconds,
        )

    assert calls == [1, 6]
    assert result.slot_types == ("D", "U", "S", "S", "S", "D", "U")
    assert result.feedback.occasion_slots == {"csirs": (0, 5), "srs": (1, 6)}
    assert result.downlink is not None
    assert result.downlink.active_slot_mask.tolist() == [
        True,
        False,
        False,
        False,
        False,
        True,
        False,
    ]
    assert result.uplink is not None
    assert result.uplink.active_slot_mask.tolist() == [
        False,
        True,
        False,
        False,
        False,
        False,
        True,
    ]

    for results in (result.downlink, result.uplink):
        active = results.active_slot_mask
        assert torch.isfinite(results.cell_tbs[..., active]).all()
        assert torch.isnan(results.cell_tbs[..., ~active]).all()
        assert torch.all(results.user_tbs >= 0)
        assert torch.nansum(results.cell_tbs).item() == pytest.approx(results.user_tbs.sum().item())

    assert result.downlink.user_tbs.data_ptr() != result.uplink.user_tbs.data_ptr()


def test_prepared_runners_share_only_the_drop_feedback_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p, drop, state = _mixed_case()
    _install_runtime_stubs(monkeypatch, state)
    for initializer in ("initialize_downlink_slots", "initialize_uplink_slots"):
        monkeypatch.setattr(
            engine,
            initializer,
            lambda *args, feedback, **kwargs: SimpleNamespace(feedback=feedback),
        )

    runtimes = engine._prepare_slot_runtimes(
        cast(SimParams, p), cast(ChannelDrop, drop), cast(ChannelModel, RecordingChannel()), None
    )

    assert runtimes.uplink is not None
    assert runtimes.downlink is not None
    assert runtimes.downlink.feedback is runtimes.uplink.feedback is runtimes.feedback
    assert runtimes.feedback is state.feedback
    assert not hasattr(runtimes, "simulation_state")
    assert not hasattr(runtimes, "srs_only_processes")


def test_feedback_snapshot_is_detached_from_runtime() -> None:
    p, drop, state = _mixed_case()
    state.feedback.occasion_slots = {"csirs": [0, 3], "srs": [1, 4]}
    runtimes = engine._SlotRuntimes(None, None, None, state.feedback)

    _, _, feedback = engine._collect_slot_stats(
        runtimes, drop.serving_cell, num_slots=p.num_slots, slot_duration=p.slot_duration
    )
    state.feedback.occasion_slots["srs"].append(7)
    state.feedback.occasion_slots["new"] = [8]

    assert feedback.occasion_slots == {"csirs": (0, 3), "srs": (1, 4)}
