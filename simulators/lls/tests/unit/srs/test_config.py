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

"""SRS table, full override, public API, and artifact contracts."""

from types import SimpleNamespace

import pytest
import torch

from aerial_lls.artifacts.srs import srs_config_document
from aerial_lls.sim import Srs
from aerial_lls.sim.topology.mapping import scenario_from_srs_config
from aerial_lls.srs import gentv_case_ids, gentv_rows, resolve_gentv_case
from aerial_lls.srs.workflow import _srs_rx_graph_key
from tests._paths import PROJECT_ROOT

ROOT = PROJECT_ROOT


def test_srs_noisy_and_clean_reference_graphs_have_distinct_owners() -> None:
    config = SimpleNamespace(case_id=3702, slot_index=3)
    detector = torch.empty((12, 14, 64), dtype=torch.complex64)

    noisy = _srs_rx_graph_key(config, detector, allow_compact=False, graph_role="noisy")
    clean = _srs_rx_graph_key(
        config, detector, allow_compact=False, graph_role="clean_reference"
    )

    assert noisy != clean
    config.algorithm = SimpleNamespace(report_physical_phase=True)
    diagnostic = _srs_rx_graph_key(
        config, detector, allow_compact=False, graph_role="noisy"
    )
    assert diagnostic != noisy
    with pytest.raises(ValueError, match="unsupported SRS receiver graph role"):
        _srs_rx_graph_key(config, detector, allow_compact=False, graph_role="unbounded")


def test_all_275_level1_rows_resolve_up_front() -> None:
    rows = gentv_rows()
    assert len(rows) == 276
    configs = tuple(resolve_gentv_case(row.case_id) for row in rows)
    assert all(
        config.case_id == row.case_id for config, row in zip(configs, rows, strict=True)
    )
    assert all(config.ue_count >= 1 for config in configs)


def test_gentv_authoring_uses_readable_cfg_and_case_blocks() -> None:
    catalog_source = (
        ROOT / "src" / "aerial_lls" / "srs" / "config_catalog.py"
    ).read_text(encoding="utf-8")

    assert "CFG = [" in catalog_source
    assert "# Multiple parameters" in catalog_source
    assert "# 32-antenna test cases" in catalog_source
    assert catalog_source.index("CFG = [") < catalog_source.index(
        "def resolve_gentv_case("
    )
    assert "if case_num == 8027:" in catalog_source
    # The bandwidth sweep can be authored as branches or an ordered table.
    widths = (
        11,
        24,
        38,
        51,
        65,
        78,
        106,
        133,
        162,
        189,
        217,
        245,
        273,
        25,
        52,
        79,
        106,
        133,
        160,
        216,
        270,
    )
    for case_id, width in zip(range(8201, 8222), widths, strict=True):
        case = resolve_gentv_case(case_id)
        assert case.carrier.grid_resource_blocks == width
        assert case.carrier.numerology == (1 if case_id <= 8213 else 0)
        assert case.pdus[0].bwp_size == width
    assert "if case_num == 8058:" in catalog_source
    assert "maps =" not in catalog_source
    assert "simple =" not in catalog_source
    assert "timed =" not in catalog_source
    assert "gains =" not in catalog_source


def test_named_full_excludes_lls_release_disabled_cases() -> None:
    assert len(gentv_case_ids(include_disabled=True)) == 276
    assert 8558 not in gentv_case_ids()
    enabled = set(gentv_case_ids())
    assert set(range(8559, 8567)) <= enabled
    assert resolve_gentv_case(8559).algorithm.estimator == 1


def test_ordered_multi_ue_dynamic_bf_and_rng_overrides() -> None:
    case = resolve_gentv_case(8411)
    assert case.ue_count == 8 and case.carrier.gnb_antennas == 32
    assert tuple(p.antenna_ports for p in case.pdus) == (1, 2, 2, 4, 1, 4, 2, 2)
    assert case.algorithm.normalization == 0
    assert case.algorithm.constant_scaler == 8196

    reset = resolve_gentv_case(8801)
    assert reset.rng_seed == 1
    assert all(channel.rng_seed == 1 for channel in reset.channels)
    assert tuple(channel.matrix_rng_offset for channel in reset.channels) == tuple(
        range(0, 256, 32)
    )


def test_mixed_symbol_count_users_share_one_comb() -> None:
    case = resolve_gentv_case(8425)
    assert case.ue_count == 3 and case.carrier.gnb_antennas == 32
    assert tuple(
        (p.antenna_ports, p.symbols, p.repetitions, p.start_symbol, p.cyclic_shift)
        for p in case.pdus
    ) == ((2, 4, 4, 10, 0), (1, 1, 1, 13, 3), (1, 2, 2, 12, 9))
    assert {(p.comb_size, p.comb_offset) for p in case.pdus} == {(4, 1)}


def test_extra_descriptor_cases_preserve_scheduled_ue_count() -> None:
    case = resolve_gentv_case(8076)
    assert case.ue_count == 10
    assert len(case.pdus) == 11
    assert len(case.channels) == 10


def test_lls_yaml_initialization_and_dormant_pusch_defaults() -> None:
    document = srs_config_document(resolve_gentv_case(8001))

    assert len(document["ssb"]["mib"]) == 24
    assert len(document["pdcch"][0]["DCI"][0]["Payload"]) == 45
    assert (
        document["SimCtrl"]["alg"]
        | {
            "enableCfoEstimation": 1,
            "enableCfoCorrection": 1,
            "enableToEstimation": 1,
            "TdiMode": 1,
        }
        == document["SimCtrl"]["alg"]
    )
    assert {
        key: document["pusch"][0][key]
        for key in (
            "RNTI",
            "mcsIndex",
            "dataScramblingId",
            "DmrsScramblingId",
            "rbStart",
            "rbSize",
            "NrOfSymbols",
            "seed",
        )
    } == {
        "RNTI": 46,
        "mcsIndex": 27,
        "dataScramblingId": 41,
        "DmrsScramblingId": 41,
        "rbStart": 120,
        "rbSize": 100,
        "NrOfSymbols": 8,
        "seed": 0,
    }


def test_lls_yaml_preserves_single_channel_quirk_for_case_8075() -> None:
    config = resolve_gentv_case(8075)
    assert config.ue_count == 12
    assert len(srs_config_document(config)["Chan"]) == 1


def test_lls_yaml_preserves_sparse_late_rows_for_case_8413() -> None:
    rows = srs_config_document(resolve_gentv_case(8413))["srs"]

    assert len(rows) == 8
    assert "BWPSize" in rows[3]
    assert list(rows[4]) == [
        "RNTI",
        "idxUE",
        "digBFInterfaces",
        "beamIdx",
        "srsChestBufferIndex",
    ]
    assert rows[4]["RNTI"] == 11
    assert rows[4]["idxUE"] == 4
    assert rows[4]["srsChestBufferIndex"] == 10


def test_srs_scenario_round_trip_and_entity_projection(tmp_path) -> None:
    config = resolve_gentv_case(8027)
    scenario = scenario_from_srs_config(config)
    assert len(scenario.channels) == config.ue_count
    assert all(isinstance(value, Srs) for value in scenario.channels)
    assert tuple(value.estimate_buffer_index for value in scenario.channels) == tuple(
        p.estimate_buffer_index for p in config.pdus[: config.ue_count]
    )
    assert type(scenario).from_yaml(scenario.to_yaml(tmp_path / "srs.yaml")) == scenario


@pytest.mark.parametrize("estimator", [0, 3])
@pytest.mark.parametrize("physical_phase", [False, True])
def test_prg_mean_rejects_estimators_without_a_reconstructed_report(
    estimator: int,
    physical_phase: bool,
) -> None:
    from aerial_lls.srs.config import SrsAlgorithmConfig

    with pytest.raises(ValueError, match="report_prg_mean requires RKHS or DFT"):
        SrsAlgorithmConfig(
            estimator=estimator,
            report_prg_mean=True,
            report_physical_phase=physical_phase,
        )
