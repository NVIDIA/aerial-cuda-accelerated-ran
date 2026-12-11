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

"""Human-readable Python CFG-table ownership and companion-table gates."""

from __future__ import annotations

from importlib import import_module

from aerial_lls.bfw.config_catalog import STATIC_TABLES
from aerial_lls.catalogs.mixed_downlink.config_catalog import CFG as DLMIX_CFG
from aerial_lls.catalogs.mixed_uplink.config_catalog import CFG as ULMIX_CFG
from aerial_lls.pdsch.config_catalog import INVALID_CFG
from aerial_lls.pusch.config_catalog import UCI_CFG
from tests._paths import PROJECT_ROOT

ROOT = PROJECT_ROOT / "src" / "aerial_lls"
CHANNEL_CASE_COUNTS = {
    "pdcch": 95,
    "pdsch": 502,
    "csirs": 103,
    "prach": 71,
    "pucch": 544,
    "pusch": 670,
    "srs": 267,
    "bfw": 361,
}

PERFORMANCE_CATALOGS = {
    "pdsch/performance_config.py": ("PDSCH_PERFORMANCE_CFG", 65),
    "pusch/performance_config.py": ("PUSCH_PERFORMANCE_CFG", 161),
    "pucch/performance_config.py": ("PUCCH_PERFORMANCE_38_104_V16_4_CFG", 74),
    "prach/performance_config.py": ("PRACH_PERFORMANCE_CFG", 24),
    "srs/performance_config.py": ("SRS_PERFORMANCE_CFG", 54),
}


def test_every_channel_owns_cfg_and_configuration_in_one_catalog() -> None:
    for channel, expected in CHANNEL_CASE_COUNTS.items():
        module = import_module(f"aerial_lls.{channel}.config_catalog")
        assert len(module.CFG) == expected
        source = (ROOT / channel / "config_catalog.py").read_text(encoding="utf-8")
        assert "CFG =" in source
        assert "#" in source
        assert source.index("CFG =") < max(
            source.find("def build_system"),
            source.find("def build_pdsch_system"),
            source.find("def build_pusch_system"),
            source.find("def resolve_gentv_case"),
        )


def test_companion_tables_from_matlab_are_not_hidden_or_dropped() -> None:
    assert len(UCI_CFG) == 71
    assert len(INVALID_CFG) == 24
    assert set(STATIC_TABLES) == {
        "SRS_CHEST_BUFF_CFG0",
        "SRS_CHEST_BUFF_CFG0_30MHZ",
        "SRS_CHEST_BUFF_CFG0_50MHZ",
        "SRS_CHEST_BUFF_CFG20",
        "SRS_CHEST_BUF_CFG21",
        "SRS_CHEST_BUFF_CFG22",
        "SRS_CHEST_BUFF_CFG23",
        "SRS_CHEST_BUFF_CFG24",
        "SRS_CHEST_BUFF_CFG25",
        "SRS_CHEST_BUFF_CFG26",
        "SRS_CHEST_BUFF_CFG27",
        "SRS_CHEST_BUFF_CFG28",
        "SRS_CHEST_BUFF_CFG29",
        "SRS_CHEST_BUFF_CFG30",
        "UE_GRPS_CFG",
        "SRS_BFW_TV_LOOKUP",
    }


def test_mixed_cfg_tables_are_python_owned_and_complete() -> None:
    assert len(DLMIX_CFG) == 10_713
    assert len(ULMIX_CFG) == 6_925
    for package in ("mixed_downlink", "mixed_uplink"):
        source = (ROOT / "catalogs" / package / "config_catalog.py").read_text(
            encoding="utf-8"
        )
        assert "CFG =" in source
        assert "#" in source


def test_performance_cfg_and_customization_are_python_owned_together() -> None:
    """Performance follows the same readable ownership rule as GenTV."""

    for relative_path, (table_name, expected_rows) in PERFORMANCE_CATALOGS.items():
        source = (ROOT / relative_path).read_text(encoding="utf-8")
        assert table_name in source
        assert "# TC," in source
        assert any(
            name in source
            for name in (
                "resolve_performance_case",
                "performance_case_config",
                "build_performance_system",
            )
        )

        module_name = "aerial_lls." + relative_path.removesuffix(".py").replace(
            "/", "."
        )
        module = import_module(module_name)
        assert len(getattr(module, table_name)) == expected_rows


def test_performance_catalogs_do_not_load_detached_json_tables() -> None:
    for relative_path in PERFORMANCE_CATALOGS:
        source = (ROOT / relative_path).read_text(encoding="utf-8")
        assert "performance_config_table.json" not in source
        assert "performance_catalog.json" not in source
        assert "testPerformance_pdsch_cfg.json" not in source


def test_pdsch_performance_application_uses_channel_owned_catalog() -> None:
    source = (
        ROOT / "regression/applications/performance/testPerformance_pdsch.py"
    ).read_text(encoding="utf-8")
    assert "performance_rows" in source
    assert "load_cfg_asset" not in source
