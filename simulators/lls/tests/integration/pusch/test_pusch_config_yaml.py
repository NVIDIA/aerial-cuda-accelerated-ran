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

"""PUSCH resolved-configuration YAML artifact tests."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from aerial_lls.artifacts import pusch_config_document, write_pusch_config_yaml
from aerial_lls.pusch.gentv_catalog import gentv_manifest
from aerial_lls.regression.applications.gentv.testCompGenTV_pusch import (
    _case_configs,
    _manifest,
)


def test_tc7201_and_tc7202_explicit_yaml_serialization_is_byte_pinned(
    tmp_path: Path,
) -> None:
    expected = {
        7201: "003ebdf7d9fe6707c372f83decddf55d1c37d795852cf124b76b8d6c6ef4396b",
        7202: "804dd1199bb45925e0983109c5d0d650374ef8a3f707a9da415d77554ff42b1a",
    }
    for case_id, digest in expected.items():
        output = write_pusch_config_yaml(
            tmp_path / f"Cfg_{case_id:04d}.yaml", gentv_manifest(case_id)
        )
        assert hashlib.sha256(output.read_bytes()).hexdigest() == digest


@pytest.mark.parametrize("case_id", (7412, 7413))
def test_rx_power_gain_cases_serialize_builtin_floats(
    tmp_path: Path, case_id: int
) -> None:
    manifest = gentv_manifest(case_id)
    channel = manifest["configuration"]["channel"]
    channel_all = manifest["configuration"]["channel_all"]

    assert type(channel["gain"]) is float
    assert all(type(item["gain"]) is float for item in channel_all)
    output = write_pusch_config_yaml(tmp_path / f"Cfg_{case_id:04d}.yaml", manifest)
    assert output.is_file()


def test_yaml_and_typed_config_preserve_nondefault_dmrs_type_a_position() -> None:
    manifest = gentv_manifest(7211)
    document = pusch_config_document(manifest)
    config = _case_configs(manifest)[0]
    assert document["carrier"]["dmrsTypeAPos"] == 3
    assert config.carrier.dmrs_type_a_position == 3


def test_singleton_port_and_beam_are_yaml_scalars() -> None:
    document = pusch_config_document(gentv_manifest(7226))
    assert document["pusch"][0]["portIdx"] == 0
    assert document["pusch"][0]["beamIdx"] == 1


@pytest.mark.parametrize(
    ("case_id", "expected_starts"),
    (
        (7155, (0, 0, 0)),
        (7297, (0, 0, 0, 0)),
        (7329, (0,) * 16),
        (7332, (0,)),
        (7891, (0, 2, 4, 6) * 16),
        (7964, (0, 2, 4, 6)),
    ),
)
def test_multi_layer_yaml_preserves_matlab_starting_port_scalar(
    case_id: int, expected_starts: tuple[int, ...]
) -> None:
    manifest = gentv_manifest(case_id)
    document = pusch_config_document(manifest)
    configs = _case_configs(manifest)

    yaml_starts = tuple(pdu["portIdx"] for pdu in document["pusch"])
    assert yaml_starts == expected_starts
    for yaml_start, config in zip(yaml_starts, configs, strict=True):
        assert config.dmrs.port_indices[0] == yaml_start + 1
        assert len(config.dmrs.port_indices) == config.allocation.layers


def test_multi_pdu_dmrs_pattern_can_override_the_shared_case_row() -> None:
    configs = _case_configs(gentv_manifest(7246))
    assert configs[0].dmrs.symbols == (3,)
    assert configs[1].dmrs.symbols == (3, 4, 11, 12)
    assert configs[1].dmrs.max_length == 2
    assert configs[1].dmrs.additional_position == 1
    assert configs[1].dmrs.reported_additional_position == 0


def test_daily_execution_fixture_uses_complete_catalog_for_yaml() -> None:
    document = pusch_config_document(gentv_manifest(7293))
    assert document["testAlloc"]["pusch"] == 1
    assert len(_manifest(7293)["configuration"]["pusch_all"]) == 1


def test_rkhs_family_yaml_preserves_late_lls_logging_overrides() -> None:
    rkhs = pusch_config_document(gentv_manifest(7374))["SimCtrl"]
    mmse = pusch_config_document(gentv_manifest(7376))["SimCtrl"]
    assert rkhs["genTV"]["enable_logging_dbg_pusch_chest"] == 0
    assert rkhs["genTV"]["enable_logging_tx_Xtf"] == 1
    assert rkhs["genTV"]["enable_logging_carrier_and_channel_info"] == 1
    assert rkhs["enable_snapshot_gNB_UE_into_SimCtrl"] == 1
    assert mmse["delaySpread"] == 2.31e-6
    assert mmse["genTV"]["enable_logging_dbg_pusch_chest"] == 1


def test_legacy_chest_family_yaml_disables_debug_logging() -> None:
    for case_id in range(7486, 7491):
        document = pusch_config_document(gentv_manifest(case_id))
        assert document["SimCtrl"]["genTV"]["enable_logging_dbg_pusch_chest"] == 0
