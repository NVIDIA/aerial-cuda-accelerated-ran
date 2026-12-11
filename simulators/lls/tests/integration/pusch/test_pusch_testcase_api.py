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

"""PUSCH object, GenTV catalog, and performance catalog API contracts."""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import h5py
import numpy as np
import pytest
import torch

from aerial_lls.pusch import FULL_ORDINARY_PERFORMANCE_CASES
from aerial_lls.pusch.catalogs.gentv import (
    pusch_gentv_case,
    pusch_gentv_cases,
)
from aerial_lls.pusch.catalogs.performance import (
    PuschPerformancePoint,
    PuschPerformanceResult,
    pusch_performance_case,
    pusch_performance_cases,
)
from aerial_lls.pusch.gentv_registry import registered_gentv_case_ids
from aerial_lls.runtime import ExecutionPolicy
from aerial_lls.sim import AwgnRadioLink, Gnb, Scenario, Ue
from aerial_lls.sim.topology.mapping import resolve_pusch_config


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _dataset_signatures(
    path: Path, expected: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    with h5py.File(path) as artifact:
        return {
            name: {
                "shape": list(artifact[name].shape),
                "sha256": hashlib.sha256(
                    np.asarray(artifact[name][()]).tobytes()
                ).hexdigest(),
            }
            for name in expected
        }


def _performance_point(
    *, offset: float, tber: float, raw_receive_samples: torch.Tensor
) -> PuschPerformancePoint:
    scalar = lambda value: torch.tensor(float(value), dtype=torch.float64)
    accepted = SimpleNamespace(
        tber=scalar(tber),
        cber=scalar(tber / 2),
        csi1_ber=scalar(tber / 3),
        csi2_ber=scalar(tber / 4),
        channel_estimation_nmse_db=scalar(-20),
        cfo_error_hz=scalar(0.25),
        timing_error_microseconds=scalar(0.5),
        sinr_error_db=scalar(0.75),
        post_eq_sinr_error_db=scalar(1.0),
        code_blocks=scalar(10),
        code_block_errors=scalar(1),
        transport_blocks=scalar(5),
        transport_block_errors=scalar(2),
        slots=(SimpleNamespace(raw_receive_samples=raw_receive_samples),),
    )
    case = pusch_performance_case(7001)
    return PuschPerformancePoint(
        case_id=case.case_id,
        snr_offset_db=offset,
        snr_db=case.spec.required_snr_db + offset,
        accepted=accepted,
    )


def test_complete_pusch_catalogs_are_visible_without_case_execution() -> None:
    gentv = pusch_gentv_cases()
    performance = pusch_performance_cases()
    assert tuple(case.case_id for case in gentv) == registered_gentv_case_ids()
    assert len(performance) == 161
    assert len({case.case_id for case in performance}) == 161
    assert len(FULL_ORDINARY_PERFORMANCE_CASES) == 111


def test_tc7202_resolves_real_time_configuration_and_entity_objects() -> None:
    case = pusch_gentv_case(7202)
    config = case.configs[0]
    scenario = case.scenario
    assert isinstance(scenario, Scenario)
    assert isinstance(scenario.gnb, Gnb)
    assert all(isinstance(ue, Ue) for ue in scenario.ues)
    assert all(isinstance(link, AwgnRadioLink) for link in scenario.radio_links)
    assert config.case_id == 7202
    assert config.coding.mcs_index == 28
    assert config.coding.mcs_table == 0
    assert not config.transform_precoding
    assert config.channel.rng_seed == 7202
    assert scenario.channels[0].mcs == 28
    assert scenario.channels[0].transform_precoding == 0
    assert scenario.radio_links[0].seed == 7202


def test_every_gentv_pdu_round_trips_through_public_pusch_authoring() -> None:
    """Keep all migrated PUSCH branches reachable through the public resolver."""

    for case in pusch_gentv_cases():
        scenario = case.scenario
        for authored, expected in zip(scenario.channels, case.configs, strict=True):
            actual = resolve_pusch_config(
                authored,
                scenario.carrier,
                scenario.grid,
                gnb_antennas=scenario.gnb.antennas,
            )
            assert (
                actual.carrier.numerology,
                actual.carrier.cell_identity,
                actual.carrier.grid_resource_blocks,
                actual.carrier.tx_antennas,
                actual.allocation,
                actual.dmrs,
                actual.rnti,
                actual.harq_process_id,
                actual.data_scrambling_identity,
                actual.transform_precoding,
                actual.coding.mcs_index,
                actual.coding.modulation_order,
                actual.coding.target_code_rate,
                actual.coding.transport_block_size,
                actual.dmrs.symbols,
                actual.pdu_bitmap,
                actual.harq_ack_bit_length,
                actual.csi_part1_bit_length,
                actual.csi_part2_bit_length,
                actual.pusch_identity,
            ) == (
                expected.carrier.numerology,
                expected.carrier.cell_identity,
                expected.carrier.grid_resource_blocks,
                expected.carrier.tx_antennas,
                expected.allocation,
                expected.dmrs,
                expected.rnti,
                expected.harq_process_id,
                expected.data_scrambling_identity,
                expected.transform_precoding,
                expected.coding.mcs_index,
                expected.coding.modulation_order,
                expected.coding.target_code_rate,
                expected.coding.transport_block_size,
                expected.dmrs.symbols,
                expected.pdu_bitmap,
                expected.harq_ack_bit_length,
                expected.csi_part1_bit_length,
                expected.csi_part2_bit_length,
                expected.pusch_identity,
            ), f"public PUSCH resolution diverged for TC{case.case_id}"


@pytest.mark.parametrize(
    ("case_id", "kind"),
    [
        (7202, "single"),
        (7246, "multi_ue"),
        (7324, "harq"),
        (7326, "multi_ue_harq"),
        (7897, "persistent"),
    ],
)
def test_gentv_catalog_owns_workflow_dispatch(case_id: int, kind: str) -> None:
    case = pusch_gentv_case(case_id)
    assert case.workflow.kind == kind
    assert len(case.scenario.channels) == len(case.configs)


def test_harq_catalog_uses_feedback_scheduling_for_reference_cases() -> None:
    assert not pusch_gentv_case(7324).workflow.forced_harq_schedule
    assert not pusch_gentv_case(7711).workflow.forced_harq_schedule


def test_entity_rich_scenario_yaml_round_trip(tmp_path: Path) -> None:
    scenario = pusch_gentv_case(7202).scenario
    path = scenario.to_yaml(tmp_path / "tc7202-object-scenario.yaml")
    assert Scenario.from_yaml(path) == scenario


def test_gentv_runtime_snr_and_seed_overrides_do_not_mutate_catalog() -> None:
    case = pusch_gentv_case(7202)
    original = case.configs
    runtime = case.runtime_configs(snr_db=11.5, seed=123)
    assert runtime[0].channel.snr_db == 11.5
    assert runtime[0].channel.rng_seed == 123
    assert case.configs is original
    assert case.configs[0].channel.rng_seed == 7202
    scenario = case.scenario_with(snr_db=11.5, seed=123)
    assert scenario.radio_links[0].snr_db == 11.5
    assert scenario.radio_links[0].seed == 123
    assert scenario.channels[0].radio_unit_id == "ru-0"


def test_overlapping_gentv_and_performance_ids_are_unambiguous() -> None:
    gentv = pusch_gentv_case(7950)
    performance = pusch_performance_case(7950)
    assert gentv.case_id == performance.case_id == 7950
    assert gentv.configs[0].channel.frame_count == 1
    assert performance.spec.mode == 11
    assert performance.config(frame_count=3).channel.frame_count == 3


def test_all_performance_source_rows_have_explicit_disposition() -> None:
    cases = {case.case_id: case for case in pusch_performance_cases()}
    assert cases[7001].status.state == "accepted"
    assert cases[7702].status.state == "accepted"
    assert cases[7704].status.state == "accepted"
    assert cases[7718].status.state == "accepted"
    assert cases[7720].status.state == "accepted"
    assert cases[7701].status.state == "accepted"
    assert cases[7705].status.state == "accepted"
    assert cases[7732].status.state == "accepted"
    assert cases[7733].status.state == "accepted"
    assert cases[7748].status.state == "accepted"
    assert cases[7993].status.state == "blocked"
    assert "not selected" in cases[7993].status.reason
    assert cases[7994].status.state == "blocked"


def test_performance_result_exposes_metrics_iq_and_margin() -> None:
    iq = torch.tensor([1 + 2j], dtype=torch.complex128)
    points = tuple(
        _performance_point(offset=offset, tber=tber, raw_receive_samples=iq)
        for offset, tber in ((-1.0, 0.8), (0.0, 0.4), (1.0, 0.1))
    )
    result = PuschPerformanceResult(
        case=pusch_performance_case(7001), frames=1, points=points
    )
    assert result.bler_curve == tuple(point.tber for point in points)
    assert points[0].iq_samples == (iq,)
    assert points[0].channel_estimation_nmse_db.item() == -20.0
    assert points[0].transport_block_errors.item() == 2.0
    margin = result.snr_margin(0.5)
    assert margin.metric == "TBER"
    assert margin.measured_rate == pytest.approx(0.4)
    assert margin.margin == pytest.approx(0.25)
    analysis = result.analysis
    assert analysis.layout.axes.names == ("snr_offset_db",)
    assert analysis.metric("tber")[0].value is points[0].tber


def test_performance_seed_override_is_run_scoped() -> None:
    case = pusch_performance_case(7001)
    original = case.config()
    overridden = case.config(seed=321)
    assert original.channel.rng_seed != 321
    assert overridden.channel.rng_seed == 321
    assert case.config().channel.rng_seed == original.channel.rng_seed


def test_catalog_provenance_is_metadata_not_a_public_constructor_name() -> None:
    case = pusch_gentv_case(7202)
    assert case.provenance.source_model == "LLS"
    assert case.provenance.catalog_sha256
    assert {name for name in dir(Scenario) if name.startswith("from_")} == {
        "from_case",
        "from_dlmix_case",
        "from_downlink_case",
        "from_ulmix_case",
        "from_yaml",
    }


@pytest.mark.gpu
def test_tc7202_catalog_run_and_tv_emission(
    tmp_path: Path,
    lls_tv_signatures: dict[str, Any],
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    case = pusch_gentv_case(7202)
    execution = case.run(
        policy=ExecutionPolicy(
            device="cuda:0",
            fidelity="exact",
            precision="fp64",
            noise_backend="threefry",
        )
    )
    assert execution.detected
    artifacts = case.emit_tv(execution, tmp_path)
    assert artifacts.config_yaml is None
    assert [path.name for path in artifacts.ue_cuphy] == [
        "TVnr_7202_PUSCH_UE_CUPHY_s0p0.h5"
    ]
    assert all(path.is_file() for path in artifacts.paths)
    expected = lls_tv_signatures["cases"]["7202"]
    assert _file_sha256(artifacts.ue_cuphy[0]) == expected["ue_cuphy"]["sha256"]
    assert (
        _dataset_signatures(artifacts.gnb_cuphy[0], expected["gnb_cuphy"]["datasets"])
        == expected["gnb_cuphy"]["datasets"]
    )
    assert (
        _dataset_signatures(artifacts.gnb_fapi[0], expected["gnb_fapi"]["datasets"])
        == expected["gnb_fapi"]["datasets"]
    )
