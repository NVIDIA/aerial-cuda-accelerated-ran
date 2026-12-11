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

import math
import tomllib
from pathlib import Path

import pytest

from aerial_sls import Csi, Phy, Scene, SimConfig
from aerial_sls.api.csi import Csi as ApiCsi
from aerial_sls.api.simulation import Simulation
from aerial_sls.channel import Channel
from aerial_sls.feedback.config import Csi as FeedbackCsi
from aerial_sls.harq import Harq
from aerial_sls.harq.params import HarqParams
from aerial_sls.loader import load_blocks
from aerial_sls.scheduler import Scheduler
from aerial_sls.traffic import Traffic


def test_channel_defaults() -> None:
    c = Channel()
    assert c.backend == "auto"
    assert c.model == "UMa"


@pytest.mark.parametrize(
    ("model", "backend", "height"), [("UMa", "native", 25.0), ("UMi", "gpu3gpp", 10.0)]
)
def test_channel_selection_reaches_the_runtime_geometry(
    model: str, backend: str, height: float
) -> None:
    params = Simulation(channel=Channel(backend=backend, model=model)).build_params(1)

    assert params.channel_backend == backend
    assert params.scenario == model
    assert params.site_height == height


def test_scene_default_isd_agrees_with_shipped_toml() -> None:
    config = tomllib.loads((Path(__file__).parents[2] / "params.toml").read_text())
    assert Scene().isd == 500.0
    assert config["scene"]["isd"] == 500.0


def test_channel_invalid_backend() -> None:
    with pytest.raises(ValueError, match="backend"):
        Channel(backend="bad")


def test_harq_defaults() -> None:
    h = Harq()
    assert h.mode == "off"
    assert HarqParams().mode == h.mode
    assert HarqParams.from_block(h).max_harq_retransmission == h.max_retx
    config = tomllib.loads((Path(__file__).parents[2] / "params.toml").read_text())
    assert config["harq"]["mode"] == h.mode
    # The public retransmission limit matches the runtime default.
    assert h.max_retx == 4
    assert h.min_delay_slots == HarqParams().retransmission_delay_slots == 4
    assert config["harq"]["min_delay_slots"] == h.min_delay_slots


def test_harq_invalid_mode() -> None:
    with pytest.raises(ValueError, match="mode"):
        Harq(mode="bad")


@pytest.mark.parametrize("mode", ["chase", "ir"])
def test_harq_requires_locked_rank(mode: str) -> None:
    with pytest.raises(ValueError, match="requires retx_csi_rank='locked'"):
        Harq(mode=mode, retx_csi_rank="free")


def test_csi_defaults() -> None:
    c = Csi()
    assert c.type == "perfect"
    assert c.max_rank == 2


def test_python_and_toml_defaults_use_fdd() -> None:
    config = tomllib.loads((Path(__file__).parents[2] / "params.toml").read_text())
    sim = SimConfig()

    assert (sim.duplex, sim.direction, sim.tdd_pattern) == ("FDD", "dl", "")
    _, reference, _ = load_blocks(Path(__file__).parents[2] / "params.toml")
    assert (reference.duplex, reference.direction, reference.tdd_pattern) == (
        "FDD",
        "dl",
        "",
    )
    assert reference.num_slots == sim.num_slots
    assert config["csi"]["type"] == "csirs"
    assert Csi().type == "perfect"


def test_csi_invalid_type() -> None:
    with pytest.raises(ValueError, match="type"):
        Csi(type="bad")


def test_csi_rejects_an_unknown_cqi_granularity() -> None:
    with pytest.raises(ValueError, match="cqi_granularity must be one of"):
        Csi(type="csirs", cqi_granularity="subband")


def test_csi_refuses_a_cqi_granularity_on_a_gnb_measured_source() -> None:
    """Only a codebook report carries a CQI the UE chose; SRS is the gNB's own."""
    with pytest.raises(ValueError, match="does not apply to 'srs'"):
        Csi(type="srs", cqi_granularity="wideband")


def test_csi_api_is_a_domain_reexport() -> None:
    assert Csi is ApiCsi is FeedbackCsi


def test_scheduler_rejects_unknown_algorithm() -> None:
    with pytest.raises(ValueError, match="unsupported scheduler algorithm 'unknown'"):
        Scheduler(algorithm="unknown")


def test_scheduler_rejects_negative_thread_count() -> None:
    with pytest.raises(ValueError, match="num_threads must be >= 0"):
        Scheduler(num_threads=-1)


def test_scheduler_prefers_directional_feedback_sources() -> None:
    reports = {"csirs": object(), "srs": object()}
    scheduler = Scheduler()

    assert scheduler.resolve_report_source("dl", reports) == "csirs"
    assert scheduler.resolve_report_source("ul", reports) == "srs"


def test_phy_rejects_negative_receiver_thread_count() -> None:
    with pytest.raises(ValueError, match="receiver_num_threads must be >= 0"):
        Phy(receiver_num_threads=-1)


def test_scheduler_explicit_feedback_source_must_exist() -> None:
    with pytest.raises(ValueError, match="unavailable"):
        Scheduler(dl_report_source="srs").resolve_report_source("dl", {"csirs": object()})


def test_traffic_defaults() -> None:
    t = Traffic()
    assert t.model == "full_buffer"


def test_traffic_invalid() -> None:
    with pytest.raises(ValueError, match="model"):
        Traffic(model="bad")


@pytest.mark.parametrize(
    ("factory", "field"),
    [
        (lambda: SimConfig(num_slots=0), "num_slots"),
        (lambda: Channel(coherence_slots=0), "coherence_slots"),
        (lambda: Scheduler(allocation_size_rbs=0), "allocation_size_rbs"),
        (lambda: Traffic(arrival_lambda=0.0), "arrival_lambda"),
        (lambda: Traffic(file_size_bytes=0), "file_size_bytes"),
        (lambda: Traffic(file_size_bytes=-1), "file_size_bytes"),
        (lambda: Traffic(file_size_bytes="500000"), "file_size_bytes"),  # ty: ignore[invalid-argument-type]  # Exercise invalid input validation.
        (lambda: Harq(max_retx=-1), "max_retx"),
        (lambda: Harq(min_delay_slots=0), "min_delay_slots"),
        (lambda: Harq(min_delay_slots=-1), "min_delay_slots"),
        (lambda: Scene(num_tiers=-1), "num_tiers"),
        (lambda: Scene(num_ues_cell=0), "num_ues_cell"),
        (lambda: Scene(isd=0.0), "isd"),
        (lambda: Scene(carrier_frequency_ghz=0.0), "carrier_frequency_ghz"),
        (lambda: Scene(ue_speed_kmh=-0.1), "ue_speed_kmh"),
    ],
)
def test_public_blocks_reject_invalid_numeric_domains(factory, field: str) -> None:
    with pytest.raises(ValueError, match=field):
        factory()


@pytest.mark.parametrize("value", [True, 1.5])
@pytest.mark.parametrize(
    ("factory", "field"),
    [
        (lambda value: SimConfig(num_slots=value), "num_slots"),
        (lambda value: Scene(num_tiers=value), "num_tiers"),
        (lambda value: Scene(num_ues_cell=value), "num_ues_cell"),
        (lambda value: Channel(coherence_slots=value), "coherence_slots"),
        (lambda value: Scheduler(allocation_size_rbs=value), "allocation_size_rbs"),
        (lambda value: Harq(max_retx=value), "max_retx"),
        (lambda value: Harq(min_delay_slots=value), "min_delay_slots"),
        (lambda value: Traffic(file_size_bytes=value), "file_size_bytes"),
    ],
)
def test_public_integer_fields_reject_booleans_and_fractional_values(
    value: bool | float, factory, field: str
) -> None:
    with pytest.raises(ValueError, match=field):
        factory(value)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize(
    ("factory", "field"),
    [
        (lambda value: Scene(isd=value), "isd"),
        (lambda value: Scene(carrier_frequency_ghz=value), "carrier_frequency_ghz"),
        (lambda value: Scene(ue_speed_kmh=value), "ue_speed_kmh"),
        (lambda value: Traffic(arrival_lambda=value), "arrival_lambda"),
        (lambda value: Traffic(file_size_bytes=value), "file_size_bytes"),
        (lambda value: Phy(tx_power_dbm=value), "tx_power_dbm"),
        (lambda value: Harq(min_delay_slots=value), "min_delay_slots"),
        (lambda value: Phy(sinr_gap_cqi_db=value), "sinr_gap_cqi_db"),
    ],
)
def test_public_blocks_reject_non_finite_values(value: float, factory, field: str) -> None:
    with pytest.raises(ValueError, match=field):
        factory(value)


def test_zero_valued_public_boundaries_that_are_valid() -> None:
    assert Scene(num_tiers=0, ue_speed_kmh=0.0).num_tiers == 0
    assert Harq(max_retx=0).max_retx == 0
    assert SimConfig(num_slots=1).num_slots == 1
    assert Channel(coherence_slots=1).coherence_slots == 1
    assert Scheduler(allocation_size_rbs=1).allocation_size_rbs == 1
