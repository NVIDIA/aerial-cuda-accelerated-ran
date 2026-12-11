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

"""All-case DLMIX configuration and bounded-TV contracts."""

from __future__ import annotations

import ast
from pathlib import Path

import aerial_lls.catalogs.mixed_downlink.config as dlmix_config
from aerial_lls.catalogs.mixed_downlink import (
    compact_dlmix_case_ids,
    compact_dlmix_fapi_only_case_ids,
    configured_dlmix_case_ids,
    dlmix_table_rows,
    executable_dlmix_tv_case_ids,
    full_dlmix_case_ids,
    full_dlmix_fapi_only_case_ids,
    pattern_103_dlmix_tv_case_ids,
    pattern_107_dlmix_tv_case_ids,
    resolve_dlmix_case,
    write_dlmix_configs,
)
from aerial_lls.catalogs.mixed_downlink.config_catalog import (
    CFG as AUTHORED_CFG,
)
from aerial_lls.catalogs.mixed_downlink.config_catalog import (
    CFG_FIELD_NAMES,
)
from aerial_lls.regression.applications.gentv.testCompGenTV_dlmix import (
    _artifact_emission,
    _selected_cases,
)
from aerial_lls.regression.regression_profile import (
    coverage_profile,
)
from aerial_lls.test.testCompGenTV_dlmix import main as dlmix_main


def test_complete_cfg_inventory_and_tv_catalogs_are_separate() -> None:
    assert len(dlmix_table_rows()) == 10998
    assert len(configured_dlmix_case_ids()) == 10998
    assert len(executable_dlmix_tv_case_ids()) == 201
    assert all(100 <= case_id < 500 for case_id in executable_dlmix_tv_case_ids())
    assert len(compact_dlmix_case_ids()) > len(executable_dlmix_tv_case_ids())
    assert coverage_profile(1).tv["dlmix"] == "compact"


def test_compact_selection_matches_live_matlab_case_policy() -> None:
    compact = compact_dlmix_case_ids()
    fapi_only = set(compact_dlmix_fapi_only_case_ids())

    assert _selected_cases("compact", config_only=False, perf_pattern=None) == compact
    assert len(compact) == 2751
    assert len(fapi_only) == 1404
    assert {103, 120, 204, 296, 480, 3720, 9472, 20000, 20584} <= set(compact)
    assert {100, 119, 4324}.isdisjoint(compact)
    assert {480, 20584} <= fapi_only
    assert _artifact_emission(
        case_id=3720,
        selector_context_value="compact",
        default_cuphy=True,
        default_fapi=True,
    ) == (True, True)
    assert _artifact_emission(
        case_id=3721,
        selector_context_value="compact",
        default_cuphy=True,
        default_fapi=True,
    ) == (False, True)
    assert _artifact_emission(
        case_id=480,
        selector_context_value="compact",
        default_cuphy=True,
        default_fapi=True,
    ) == (False, True)
    assert _artifact_emission(
        case_id=3721,
        selector_context_value="numeric",
        default_cuphy=True,
        default_fapi=True,
    ) == (True, True)


def test_full_selection_includes_matlab_perf_pattern_cells() -> None:
    full = full_dlmix_case_ids()
    assert _selected_cases("full", config_only=False, perf_pattern=None) == full
    assert len(full) > len(compact_dlmix_case_ids())
    assert set(compact_dlmix_case_ids()) <= set(full)
    assert 3721 in full_dlmix_fapi_only_case_ids()
    assert _artifact_emission(
        case_id=3721,
        selector_context_value="full",
        default_cuphy=True,
        default_fapi=True,
    ) == (False, True)
    assert _artifact_emission(
        case_id=3720,
        selector_context_value="full",
        default_cuphy=True,
        default_fapi=True,
    ) == (True, True)
    assert resolve_dlmix_case(3721).authorizes_execution_scope("full")
    assert not resolve_dlmix_case(100).authorizes_execution_scope("compact")


def test_new_configured_dlmix_row_joins_level0_and_level1(monkeypatch) -> None:
    current = configured_dlmix_case_ids()
    assert 29999 not in current
    with monkeypatch.context() as patch:
        patch.setattr(
            dlmix_config,
            "configured_dlmix_case_ids",
            lambda: (*current, 29999, 30000),
        )
        compact_dlmix_case_ids.cache_clear()
        full_dlmix_case_ids.cache_clear()
        assert 29999 in compact_dlmix_case_ids()
        assert 29999 in full_dlmix_case_ids()
        assert 30000 not in compact_dlmix_case_ids()
        assert 30000 not in full_dlmix_case_ids()
    compact_dlmix_case_ids.cache_clear()
    full_dlmix_case_ids.cache_clear()


def test_cfg_expands_compact_authored_and_derived_rows() -> None:
    assert len(AUTHORED_CFG) == 10998
    direct = tuple(int(row[0]) for row in AUTHORED_CFG if 100 <= int(row[0]) < 500)
    assert direct == executable_dlmix_tv_case_ids()
    assert CFG_FIELD_NAMES == (
        "case_id",
        "slot_index",
        "cell_config",
        "ssb_configs",
        "pdcch_configs",
        "pdsch_configs",
        "csirs_configs",
    )
    assert all(len(row) == len(CFG_FIELD_NAMES) for row in AUTHORED_CFG)

    source = (
        Path(dlmix_config.__file__)
        .with_name("config_catalog.py")
        .read_text(encoding="utf-8")
    )
    catalog = ast.parse(source)
    cfg = next(
        statement.value
        for statement in catalog.body
        if isinstance(statement, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "CFG"
            for target in statement.targets
        )
    )
    assert isinstance(cfg, ast.Tuple)
    literal_rows = [
        ast.literal_eval(row) for row in cfg.elts if isinstance(row, ast.Tuple)
    ]
    assert len(literal_rows) == 1194
    authored_rows = {int(row[0]): row for row in AUTHORED_CFG}
    assert all(authored_rows[int(row[0])] == row for row in literal_rows)
    derived_rows = [row.value for row in cfg.elts if isinstance(row, ast.Starred)]
    assert len(derived_rows) == 319
    assert all(
        isinstance(row, ast.Call)
        and isinstance(row.func, ast.Name)
        and row.func.id in {"_derived_rows", "_six_pdsch_rows"}
        for row in derived_rows
    )
    assert "range(2828, 2840)" in source
    assert "pattern 103: multichannel" in source


def test_high_cases_are_owned_by_the_human_config_catalog() -> None:
    case_ids = {int(row[0]) for row in AUTHORED_CFG}
    assert {7520, 7591, 7640, 7711, 13966, 20000, 21309} <= case_ids
    assert resolve_dlmix_case(13966).case_id == 13966


def test_matlab_copy_on_write_keeps_other_prach_fdm_defaults() -> None:
    resolved = resolve_dlmix_case(10000)
    assert [int(prach.msg1_FDM) for prach in resolved.system.prach] == [4, 1, 1, 1]


def test_public_live_builder_contains_no_generated_customization() -> None:
    path = Path(dlmix_config.__file__).with_name("live_builder.py")
    source = path.read_text(encoding="utf-8")
    assert len(source.splitlines()) < 50
    assert "Generated with SMOP" not in source
    assert "testCompGenTV_dlmix.m:" not in source
    assert "config_catalog" in source
    assert "from aerial_lls.catalogs.mixed_downlink._generated" not in source


def test_config_catalog_follows_ssb_table_then_customization_layout() -> None:
    path = Path(dlmix_config.__file__).with_name("config_catalog.py")
    source = path.read_text(encoding="utf-8")
    assert source.index("CFG = (") < source.index("def build_system(")
    assert "Case-specific customization follows testCompGenTV_dlmix.m" in source
    assert "override_map" not in source


def test_case_row_lookup_is_cached() -> None:
    dlmix_config._dlmix_table_rows_by_case.cache_clear()
    first = dlmix_config._dlmix_table_rows_by_case()
    second = dlmix_config._dlmix_table_rows_by_case()
    assert first is second
    assert first[101].case_id == 101
    assert dlmix_config._dlmix_table_rows_by_case.cache_info().hits == 1


def test_live_resolver_covers_direct_and_pattern_rows() -> None:
    direct = resolve_dlmix_case(101)
    assert direct.executable_tv_case
    assert not direct.pattern_103_tv_case
    assert dict(direct.allocation_counts) == {
        "ssb": 1,
        "pdcch": 2,
        "pdsch": 2,
        "csirs": 0,
    }

    pattern = resolve_dlmix_case(7520)
    assert not pattern.executable_tv_case
    assert pattern.pattern_103_tv_case
    pattern_107 = resolve_dlmix_case(7640)
    assert not pattern_107.executable_tv_case
    assert pattern_107.pattern_107_tv_case


def test_readable_direct_customization_preserves_cell_and_negative_tv_rules() -> None:
    assert resolve_dlmix_case(130).system.carrier.N_ID_CELL == 41
    assert resolve_dlmix_case(150).system.carrier.N_ID_CELL == 41
    negative = resolve_dlmix_case(482).system.SimCtrl.negTV
    assert negative.enable == 1
    assert negative.pduFieldName == ["SsbOffsetPointA"]
    assert negative.pduFieldValue == [232]
    assert resolve_dlmix_case(103).system.SimCtrl.enable_codebook_BF == 1
    assert [pdu.RNTI for pdu in resolve_dlmix_case(126).system.pdsch] == [2, 1, 0]
    assert [pdu.idxUeg for pdu in resolve_dlmix_case(481).system.pdsch] == list(
        range(16)
    )


def test_high_non_pattern_row_is_configuration_only(tmp_path) -> None:
    config = resolve_dlmix_case(21309)
    assert not config.executable_tv_case
    assert not config.pattern_103_tv_case
    paths = write_dlmix_configs((101, 7520, 21309), tmp_path)
    assert {path.name for path in paths} == {
        "Cfg_DLMIX_00101.yaml",
        "Cfg_DLMIX_07520.yaml",
        "Cfg_DLMIX_21309.yaml",
    }


def test_cli_selection_separates_direct_pattern_and_configuration_scopes() -> None:
    assert _selected_cases("full", config_only=False, perf_pattern=None) == (
        full_dlmix_case_ids()
    )
    assert _selected_cases("full", config_only=False, perf_pattern=103) == (
        pattern_103_dlmix_tv_case_ids()
    )
    assert _selected_cases("full", config_only=False, perf_pattern=107) == (
        pattern_107_dlmix_tv_case_ids()
    )
    assert _selected_cases("100:105", config_only=False, perf_pattern=None) == (
        100,
        101,
        102,
        103,
    )
    assert _selected_cases("full", config_only=False, perf_pattern="48") == (
        tuple(range(3720, 4040))
    )


def test_config_cli_accepts_high_non_pattern_row(tmp_path) -> None:
    assert (
        dlmix_main(
            [
                "21309",
                "--mode",
                "genCfg",
                "--output-root",
                str(tmp_path),
            ]
        )
        == 0
    )
    assert (tmp_path / "Cfg_DLMIX_21309.yaml").is_file()
