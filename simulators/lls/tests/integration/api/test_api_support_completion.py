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

"""Acceptance tests for the completed public channel API surface."""

from __future__ import annotations

from pathlib import Path

import pytest

import aerial_lls.sim as sim
from aerial_lls.csirs.catalogs.gentv import csirs_gentv_case
from aerial_lls.pdcch.catalogs.gentv import pdcch_gentv_case
from aerial_lls.pdsch.catalogs.gentv import pdsch_gentv_case
from aerial_lls.pdsch.catalogs.performance import pdsch_performance_case
from aerial_lls.srs.catalogs.performance import srs_performance_case
from aerial_lls.srs.performance import SrsPerformancePoint
from aerial_lls.ssb.catalogs.gentv import ssb_gentv_case


@pytest.mark.parametrize(
    ("channel", "case_id", "allocation_type"),
    (
        ("ssb", 1001, sim.Ssb),
        ("pdcch", 2001, sim.Pdcch),
        ("pdsch", 3201, sim.Pdsch),
        ("csirs", 4001, sim.Csirs),
    ),
)
def test_downlink_scenario_yaml_round_trip(
    tmp_path: Path,
    channel: str,
    case_id: int,
    allocation_type: type[object],
) -> None:
    scenario = sim.Scenario.from_case(channel, case_id)
    path = scenario.to_yaml(tmp_path / f"{channel}.yaml")
    loaded = sim.Scenario.from_yaml(path)

    assert loaded == scenario
    assert isinstance(loaded.channels[0], allocation_type)


def test_bfw_scenario_yaml_round_trip(tmp_path: Path) -> None:
    scenario = sim.Scenario(
        carrier=sim.Carrier(),
        channels=(sim.Bfw(case_id=9000, dependency_tv_dir="/tmp/srs-tv"),),
    )
    assert sim.Scenario.from_yaml(scenario.to_yaml(tmp_path / "bfw.yaml")) == scenario


@pytest.mark.parametrize(
    ("channel", "case_id"),
    (("pusch", 7226), ("prach", 5109), ("pdsch", 3300), ("srs", 8046)),
)
def test_scenario_rejects_unaccepted_catalog_case(channel: str, case_id: int) -> None:
    with pytest.raises(
        sim.UnsupportedConfigurationError,
        match=rf"{channel.upper()} case {case_id} is not supported",
    ):
        sim.Scenario.from_case(channel, case_id)


@pytest.mark.parametrize("channel", ("pusch", "prach", "pucch", "ulmix", "dlmix"))
def test_scenario_normalizes_unknown_catalog_case(channel: str) -> None:
    with pytest.raises(
        sim.UnsupportedConfigurationError,
        match=rf"{channel.upper()} case 999999 is not supported",
    ):
        sim.Scenario.from_case(channel, 999999)


def test_dlmix_scenario_projects_visible_allocations(tmp_path: Path) -> None:
    scenario = sim.Scenario.from_dlmix_case(100)
    loaded = sim.Scenario.from_yaml(scenario.to_yaml(tmp_path / "dlmix.yaml"))

    assert loaded == scenario
    assert loaded.dlmix_case_id == 100
    assert tuple(value.channel for value in loaded.channels) == (
        "ssb",
        "pdcch",
        "pdcch",
        "pdsch",
        "pdsch",
    )


@pytest.mark.parametrize(
    ("factory", "case_id", "channel"),
    (
        (ssb_gentv_case, 1001, "ssb"),
        (pdcch_gentv_case, 2001, "pdcch"),
        (pdsch_gentv_case, 3201, "pdsch"),
        (csirs_gentv_case, 4001, "csirs"),
    ),
)
def test_typed_downlink_gentv_catalog(factory, case_id: int, channel: str) -> None:
    case = factory(case_id)

    assert case.status.runnable
    assert case.provenance.case_id == case_id
    assert case.scenario.channels[0].channel == channel
    assert case.workflow().channel == channel


def test_typed_performance_catalogs(monkeypatch: pytest.MonkeyPatch) -> None:
    srs = srs_performance_case(8001)
    config = srs.config
    point = SrsPerformancePoint(
        case_id=8001,
        offset_db=0.0,
        detected=True,
        snr_error_db=0.0,
        timing_error_microseconds=0.0,
        hest_error_db=-40.0,
        config=config,
    )
    monkeypatch.setattr(
        "aerial_lls.srs.catalogs.performance.run_srs_performance_sweep",
        lambda *args, **kwargs: (point,),
    )

    assert srs.run().passed
    pdsch = pdsch_performance_case(3001)
    assert pdsch.status.runnable
    assert pdsch.provenance.case_id == 3001


def test_scenario_dispatches_dl_and_bfw(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import aerial_lls.sim.session.scenario_execution as execution

    sentinel = sim.RunResult(())
    monkeypatch.setattr(execution, "_run_downlink_scenario", lambda *args: sentinel)
    monkeypatch.setattr(execution, "_run_bfw_scenario", lambda *args: sentinel)

    assert sim.Scenario.from_downlink_case("ssb", 1001).run() is sentinel
    bfw = sim.Scenario(carrier=sim.Carrier(), channels=(sim.Bfw(9000),))
    assert bfw.run() is sentinel
