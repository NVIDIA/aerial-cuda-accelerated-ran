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

"""Closure tests for readable TV configuration and artifact ownership."""

from __future__ import annotations

from pathlib import Path

import pytest

from aerial_lls.artifacts.policy import (
    ArtifactOutputPolicy,
    artifact_h5_path,
    fapi_artifact_stem,
)
from aerial_lls.interop.matlab.structure import struct
from tests._paths import PROJECT_ROOT

ROOT = PROJECT_ROOT / "src" / "aerial_lls"


def test_gentv_authoring_has_one_visible_file_per_channel() -> None:
    for channel in (
        "ssb",
        "pdcch",
        "pdsch",
        "csirs",
        "prach",
        "pucch",
        "pusch",
        "srs",
        "bfw",
    ):
        source = (ROOT / channel / "config_catalog.py").read_text()
        assert "CFG =" in source
        assert "customization" in source.lower()


def test_performance_authoring_is_separate_from_execution() -> None:
    tables = {
        "pdsch": "PDSCH_PERFORMANCE_CFG",
        "prach": "PRACH_PERFORMANCE_CFG",
        "pucch": "PUCCH_PERFORMANCE_38_104_V16_4_CFG",
        "pusch": "PUSCH_PERFORMANCE_CFG",
        "srs": "SRS_PERFORMANCE_CFG",
    }
    for channel, table in tables.items():
        source = (ROOT / channel / "performance_config.py").read_text()
        assert table in source
        assert "# TC," in source
        assert "pytest" not in source

    pdsch_execution = (ROOT / "pdsch" / "performance.py").read_text()
    assert "PDSCH_PERFORMANCE_CFG =" not in pdsch_execution
    assert "run_pdsch_performance_sweep" in pdsch_execution

    pusch_compat = (ROOT / "pusch" / "catalogs" / "model.py").read_text()
    assert "PUSCH_PERFORMANCE_CFG =" not in pusch_compat
    assert "performance_config" in pusch_compat


def test_mixed_cfg_and_support_data_have_distinct_ownership() -> None:
    for package in ("mixed_downlink", "mixed_uplink"):
        root = ROOT / "catalogs" / package
        catalog = (root / "config_catalog.py").read_text()
        resolver = (root / "config.py").read_text()
        support = (root / "support_tables.py").read_text()
        compatibility = (root / "config_table.py").read_text()
        live_support = (root / "live_support.py").read_text()

        assert "CFG =" in catalog and "_derived_rows(" in catalog
        assert "config_catalog import CFG" in resolver
        assert "SUPPORT_TABLES =" in support
        assert "support_tables import" in live_support
        assert "CFG =" not in compatibility


def test_fapi_writer_is_lls_owned() -> None:
    canonical = (ROOT / "artifacts" / "fapi.py").read_text()
    runsim = (ROOT / "artifacts" / "runsim.py").read_text()

    assert "def saveTV_FAPI(" in canonical
    assert "def write_fapi_artifact(" in canonical
    assert "from aerial_lls.artifacts.fapi import" in runsim


def test_shared_artifact_naming_and_optional_output_policy() -> None:
    assert artifact_h5_path("/tmp/tv", "TVnr_1001") == Path("/tmp/tv/TVnr_1001.h5")
    assert fapi_artifact_stem("TVnr_1001", "gNB", 3) == ("TVnr_1001_gNB_FAPI_s3")
    assert fapi_artifact_stem("TV_cuphy_1001", "gNB", 0) == "TV_fapi_1001"
    with pytest.raises(ValueError):
        artifact_h5_path("/tmp/tv", "nested/TVnr_1001")

    policy = ArtifactOutputPolicy.from_sim_control(
        struct(
            genTV=struct(
                bypassComp=0,
                enableUE=1,
                FAPI=1,
                genYamlCfg=0,
                FAPIyaml=1,
            )
        )
    )
    assert policy == ArtifactOutputPolicy(
        compression=True, ue=True, fapi=True, yaml=True
    )


def test_channel_writers_use_shared_path_policy() -> None:
    for name in (
        "ssb.py",
        "pdcch.py",
        "csirs.py",
        "pdsch_tx.py",
        "pdsch_rx.py",
        "bfw.py",
    ):
        source = (ROOT / "artifacts" / name).read_text()
        assert "artifact_h5_path" in source
