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

"""End-to-end equivalence across channel chunk sizes."""

from __future__ import annotations

from dataclasses import fields
from typing import Any

import pytest
import torch

from aerial_sls import Csi, Phy, RuntimeContext, Scheduler, SimConfig, engine
from aerial_sls.api.scene import Scene
from aerial_sls.api.simulation import Simulation
from aerial_sls.channel import Channel
from aerial_sls.feedback.process import CsiFeedbackReport
from aerial_sls.results import SimResults
from aerial_sls.state import SimulationState

if not torch.cuda.is_available():  # pragma: no cover - environment gate
    pytest.skip("gpu3gpp backend needs a CUDA GPU", allow_module_level=True)

pytest.importorskip("gpu3gppchan")
cp = pytest.importorskip("cupy")

pytestmark = pytest.mark.slow


def _run(chunk: int | None, granularity: str = "subcarrier") -> SimResults:
    sc = Scene(
        num_tiers=0,
        num_ues_cell=4,
        bs_ant=(2, 2),
        bs_subarray=(1, 1),
    )
    sc.drop_ues(seed=42)
    channel = Channel(backend="gpu3gpp", model="UMa", freq_granularity=granularity)
    sim = Simulation(sc, channel=channel, runtime=RuntimeContext(device="cuda"))
    sim._stream_chunk_override = chunk
    sim.gen_drop(seed=0, skip_memory_check=True)
    return sim.run(num_slots=4, verbose=False, skip_memory_check=True)


@pytest.mark.parametrize("granularity", ["subcarrier", "prbg"])
@pytest.mark.parametrize("chunk", [1, 2, 6])
def test_kpis_are_bit_identical_across_chunk_sizes(chunk: int, granularity: str) -> None:
    ref = _run(12, granularity)  # whole network in one chunk
    got = _run(chunk, granularity)
    assert ref.user_tbs.sum() > 0, "reference run delivered no data — test proves nothing"
    assert torch.equal(got.user_tbs, ref.user_tbs), f"user_tbs differs at chunk={chunk}"
    assert torch.equal(got.cell_tbs, ref.cell_tbs), f"cell_tbs differs at chunk={chunk}"
    assert torch.equal(got.num_layers, ref.num_layers), f"num_layers differs at chunk={chunk}"


def test_peak_memory_scales_with_chunk() -> None:
    peaks = {}
    for chunk in (1, 12):
        cp.get_default_memory_pool().free_all_blocks()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        _run(chunk)
        peaks[chunk] = (
            torch.cuda.max_memory_allocated() + cp.get_default_memory_pool().total_bytes()
        )

    assert peaks[1] < peaks[12], f"peak did not scale with chunk: {peaks}"


def _run_tdd_sounding(
    monkeypatch: pytest.MonkeyPatch, chunk: int | None, granularity: str
) -> tuple[SimResults, dict[str, CsiFeedbackReport]]:
    simulation = Simulation(
        Scene(
            num_tiers=0,
            num_ues_cell=1,
            bs_ant=(2, 2),
            bs_subarray=(1, 1),
            ue_ant=(1, 1),
        ),
        channel=Channel(backend="gpu3gpp", freq_granularity=granularity),
        csi=(
            Csi(type="csirs", availability_rate_ms=2.5),
            Csi(type="srs", availability_rate_ms=2.5),
        ),
        scheduler=Scheduler(num_threads=1),
        phy=Phy(bandwidth_mhz=20, receiver_num_threads=1),
        sim=SimConfig(duplex="TDD", tdd_pattern="DDDSU", num_slots=11, seed=7),
        runtime=RuntimeContext(device="cuda"),
    )
    simulation._stream_chunk_override = chunk
    states = []
    initialize = engine.init_sim_state

    def capture_state(*args: Any, **kwargs: Any) -> SimulationState:
        state = initialize(*args, **kwargs)
        states.append(state)
        return state

    with monkeypatch.context() as patch:
        patch.setattr(engine, "init_sim_state", capture_state)
        results = simulation.run(skip_memory_check=True)

    assert results.uplink is None
    assert results.downlink is not None
    assert results.downlink.user_tbs.sum() > 0
    assert results.feedback.occasion_slots == {"csirs": (0, 5, 10), "srs": (4, 9)}
    return results, states[0].feedback.reports


@pytest.mark.parametrize("granularity", ["subcarrier", "prbg"])
@pytest.mark.parametrize("chunk", [1, 2])
def test_tdd_sounding_and_downlink_results_match_across_chunks(
    monkeypatch: pytest.MonkeyPatch, chunk: int, granularity: str
) -> None:
    reference, reference_reports = _run_tdd_sounding(monkeypatch, 3, granularity)
    result, reports = _run_tdd_sounding(monkeypatch, chunk, granularity)

    assert result.feedback == reference.feedback
    for name in ("user_tbs", "cell_tbs", "num_layers", "num_ues", "active_slot_mask"):
        torch.testing.assert_close(
            getattr(result.downlink, name), getattr(reference.downlink, name), equal_nan=True
        )
    for source in ("csirs", "srs"):
        report, expected = reports[source], reference_reports[source]
        assert report.channel_estimate is None
        assert report.updated_slot == expected.updated_slot
        for field in fields(report):
            value = getattr(report, field.name)
            if isinstance(value, torch.Tensor):
                assert value.device.type == "cuda"
                torch.testing.assert_close(value, getattr(expected, field.name))
