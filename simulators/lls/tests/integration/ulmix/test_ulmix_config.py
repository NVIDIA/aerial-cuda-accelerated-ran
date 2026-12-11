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

"""All-case ULMIX configuration and bounded-TV catalog contracts."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch

import aerial_lls.catalogs.mixed_uplink.config as ulmix_config
from aerial_lls.artifacts.ulmix import (
    _post_update_carrier_ports,
    _static_fronthaul_ports,
    _trim_main_fapi_grid,
)
from aerial_lls.catalogs.mixed_uplink import (
    ULMIX_TV_MAX_CASE_EXCLUSIVE,
    ULMIX_TV_MIN_CASE,
    build_ulmix_case_config,
    build_ulmix_case_configs,
    clear_ulmix_resolution_cache,
    compact_ulmix_case_ids,
    compact_ulmix_fapi_only_case_ids,
    configured_ulmix_case_ids,
    executable_ulmix_tv_case_ids,
    full_ulmix_case_ids,
    full_ulmix_fapi_only_case_ids,
    pattern_103_ulmix_tv_case_ids,
    resolve_ulmix_case,
    ulmix_table_rows,
)
from aerial_lls.catalogs.mixed_uplink.config_catalog import (
    CFG as AUTHORED_CFG,
)
from aerial_lls.catalogs.mixed_uplink.config_catalog import (
    CFG_FIELD_NAMES,
)
from aerial_lls.pusch.group_receiver import joint_group_config
from aerial_lls.pusch.receiver import _detector_receive_grid
from aerial_lls.pusch.workflow import PuschCasePlan
from aerial_lls.regression.applications.gentv.testCompGenTV_ulmix import (
    _artifact_emission,
    _parse_case_tokens,
)
from aerial_lls.regression.applications.gentv.testCompGenTV_ulmix import (
    testCompGenTV_ulmix as run_ulmix_gentv,
)
from aerial_lls.regression.regression_profile import (
    coverage_profile,
)
from aerial_lls.test.testCompGenTV_ulmix import main as ulmix_main


def test_complete_cfg_inventory_and_tv_subset_are_separate() -> None:
    rows = ulmix_table_rows()
    assert len(rows) == 7305
    assert len(configured_ulmix_case_ids()) == 7305
    executable = executable_ulmix_tv_case_ids()
    assert len(executable) == 134
    assert all(
        ULMIX_TV_MIN_CASE <= value < ULMIX_TV_MAX_CASE_EXCLUSIVE for value in executable
    )
    assert 504 in executable
    assert 703 in executable
    assert 21925 in configured_ulmix_case_ids()
    assert 21925 not in executable
    assert len(compact_ulmix_case_ids()) > len(executable)
    assert not set(executable) & set(pattern_103_ulmix_tv_case_ids())


def test_ulmix_disables_config_yaml() -> None:
    assert build_ulmix_case_config(3840).yaml_configuration is None


def test_ulmix_pusch_uses_live_force_receive_value_not_standalone_case_id() -> None:
    config = build_ulmix_case_config(7953)
    assert len(config.pusch) == 8
    assert all(pdu.force_receive_value == 0 for pdu in config.pusch)


def test_compact_selection_matches_live_matlab_case_policy() -> None:
    compact = compact_ulmix_case_ids()
    fapi_only = set(compact_ulmix_fapi_only_case_ids())

    assert _parse_case_tokens(["compact"], config_only=False) == compact
    assert len(compact) == 1219
    assert len(fapi_only) == 664
    assert {508, 605, 833, 4471, 4472, 4544, 7890, 8712, 8732, 8793, 8852} <= set(
        compact
    )
    assert {743, 823, 21203, 21523, 21793}.isdisjoint(compact)

    assert _artifact_emission(
        case_id=4471, selector_context="compact", default_cuphy=True, default_fapi=True
    ) == (True, True)
    assert _artifact_emission(
        case_id=4472, selector_context="compact", default_cuphy=True, default_fapi=True
    ) == (False, True)
    assert _artifact_emission(
        case_id=4544, selector_context="compact", default_cuphy=False, default_fapi=True
    ) == (True, True)
    assert _artifact_emission(
        case_id=605, selector_context="compact", default_cuphy=True, default_fapi=True
    ) == (False, True)
    assert _artifact_emission(
        case_id=4472, selector_context="numeric", default_cuphy=True, default_fapi=True
    ) == (True, True)


def test_full_selection_includes_matlab_perf_pattern_cells() -> None:
    full = full_ulmix_case_ids()
    assert _parse_case_tokens(["full"], config_only=False) == full
    assert len(full) > len(compact_ulmix_case_ids())
    assert set(compact_ulmix_case_ids()) <= set(full)
    assert 4472 in full_ulmix_fapi_only_case_ids()
    assert _artifact_emission(
        case_id=4472, selector_context="full", default_cuphy=True, default_fapi=True
    ) == (False, True)
    assert _artifact_emission(
        case_id=4471, selector_context="full", default_cuphy=False, default_fapi=True
    ) == (True, True)


def test_new_configured_ulmix_row_joins_level0_and_level1(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    current = configured_ulmix_case_ids()
    assert 29999 not in current
    with monkeypatch.context() as patch:
        patch.setattr(
            ulmix_config,
            "configured_ulmix_case_ids",
            lambda: (*current, 29999, 30000),
        )
        compact_ulmix_case_ids.cache_clear()
        full_ulmix_case_ids.cache_clear()
        assert 29999 in compact_ulmix_case_ids()
        assert 29999 in full_ulmix_case_ids()
        assert 30000 not in compact_ulmix_case_ids()
        assert 30000 not in full_ulmix_case_ids()
    compact_ulmix_case_ids.cache_clear()
    full_ulmix_case_ids.cache_clear()


def test_compact_selector_context_survives_parallel_case_dispatch(
    monkeypatch, tmp_path
) -> None:
    calls = []

    def fake_run_case_calls(values, workers):
        assert workers == 2
        calls.extend(values)
        return [((0, 0, 1, 1, 0), "") for _ in values]

    monkeypatch.setattr(
        "aerial_lls.regression.applications.gentv.testCompGenTV_ulmix.run_case_calls",
        fake_run_case_calls,
    )
    result = run_ulmix_gentv(
        "compact",
        "genTV",
        workers=2,
        _device="cpu",
        output_root=tmp_path,
        _emit_summary=False,
    )

    assert result == (0, 0, 1219, 1219, 0)
    assert len(calls) == 1219
    assert all(call[3]["_selector_context"] == "compact" for call in calls)


def test_cli_forwards_compact_as_a_symbolic_selector(monkeypatch, tmp_path) -> None:
    captured = {}
    configured = []

    def fake_resolve(device, value, *, workers, contexts_per_gpu):
        configured.append((device, value, workers, contexts_per_gpu))
        return "cuda:4", (4, 5, 6, 7)

    def fake_ulmix(case_set, *args, **kwargs):
        captured["case_set"] = case_set
        captured["output_root"] = kwargs["output_root"]
        captured["device"] = kwargs["_device"]
        return 0, 0, 0, 0, 0

    monkeypatch.setattr(
        "aerial_lls.regression.applications.gentv.testCompGenTV_ulmix.testCompGenTV_ulmix",
        fake_ulmix,
    )
    monkeypatch.setattr(
        "aerial_lls.regression.applications.gentv.testCompGenTV_ulmix.resolve_cli_device",
        fake_resolve,
    )
    assert (
        ulmix_main(
            [
                "compact",
                "--mode",
                "genTV",
                "--workers",
                "4",
                "--gpu-ids",
                "4,5,6,7",
                "--output-root",
                str(tmp_path),
            ]
        )
        == 0
    )
    assert configured == [(None, "4,5,6,7", 4, 1)]
    assert captured == {
        "case_set": "compact",
        "output_root": tmp_path,
        "device": "cuda:4",
    }


def test_cfg_expands_compact_authored_and_derived_rows() -> None:
    assert len(AUTHORED_CFG) == 7305
    direct = tuple(int(row[0]) for row in AUTHORED_CFG if 500 <= int(row[0]) < 1000)
    assert direct == executable_ulmix_tv_case_ids()
    assert CFG_FIELD_NAMES == (
        "case_id",
        "slot_index",
        "cell_config",
        "prach_configs",
        "pucch_configs",
        "pusch_configs",
        "srs_configs",
    )
    assert all(len(row) == len(CFG_FIELD_NAMES) for row in AUTHORED_CFG)

    source = (
        Path(ulmix_config.__file__)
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
    assert len(literal_rows) == 471
    authored_rows = {int(row[0]): row for row in AUTHORED_CFG}
    assert all(authored_rows[int(row[0])] == row for row in literal_rows)
    derived_rows = [row.value for row in cfg.elts if isinstance(row, ast.Starred)]
    assert len(derived_rows) == 338
    assert all(
        isinstance(row, ast.Call)
        and isinstance(row.func, ast.Name)
        and row.func.id in {"_derived_rows", "_six_pusch_rows"}
        for row in derived_rows
    )
    assert "range(1632, 1648)" in source
    assert "pattern 103: multichannel" in source


def test_high_cases_are_owned_by_the_human_config_catalog() -> None:
    case_ids = {int(row[0]) for row in AUTHORED_CFG}
    assert {1632, 8712, 8871, 8872, 9015, 21003, 21925} <= case_ids
    assert resolve_ulmix_case(8711).case_id == 8711


def test_public_live_builder_contains_no_generated_customization() -> None:
    path = Path(ulmix_config.__file__).with_name("live_builder.py")
    source = path.read_text(encoding="utf-8")
    assert len(source.splitlines()) < 50
    assert "Generated with SMOP" not in source
    assert "testCompGenTV_ulmix.m:" not in source
    assert "config_catalog" in source
    assert "from aerial_lls.catalogs.mixed_uplink._generated" not in source


def test_config_catalog_follows_ssb_table_then_customization_layout() -> None:
    path = Path(ulmix_config.__file__).with_name("config_catalog.py")
    source = path.read_text(encoding="utf-8")
    assert source.index("CFG = (") < source.index("def build_system(")
    assert "Case-specific customization follows testCompGenTV_ulmix.m" in source
    assert "override_map" not in source


def test_level_profiles_preserve_lls_ulmix_execution_scope() -> None:
    assert coverage_profile(1).tv["ulmix"] == "compact"

    smoke = coverage_profile(3).tv["ulmix"]
    assert isinstance(smoke, tuple)
    assert all(500 <= value < 1000 for value in smoke)

    daily = coverage_profile(2).tv["ulmix"]
    assert isinstance(daily, tuple)
    assert daily[-15:] == (
        21203,
        21363,
        21523,
        21641,
        21642,
        21653,
        21673,
        21733,
        21734,
        21735,
        21743,
        21753,
        21763,
        21833,
        21843,
    )


def test_live_resolver_applies_mixed_and_high_case_branches() -> None:
    mixed = resolve_ulmix_case(504)
    assert dict(mixed.allocation_counts) == {
        "prach": 0,
        "pucch": 4,
        "pusch": 2,
        "srs": 0,
    }
    assert mixed.row.pucch_configs == (3, 4)
    assert mixed.row.pusch_configs == (3, 4)


def test_readable_direct_customization_preserves_cell_and_negative_tv_rules() -> None:
    identities = [
        resolve_ulmix_case(case).system.carrier.N_ID_CELL for case in (520, 521, 522)
    ]
    assert identities == [41, 42, 43]
    for case_id, bit_length in ((609, 33), (611, 6)):
        negative = resolve_ulmix_case(case_id).system.SimCtrl.negTV
        assert negative.enable == 1
        assert negative.channel == ["PUSCH"]
        assert negative.pduFieldName == ["csiPart1BitLength", "rank"]
        assert negative.pduFieldValue == [bit_length, 1]
    assert resolve_ulmix_case(605).system.SimCtrl.negTV.enable == 6
    assert resolve_ulmix_case(606).system.SimCtrl.negTV.enable == 4

    for case_id in (3840, 6996):
        config = build_ulmix_case_configs((case_id,))[0]
        assert config.negative_ro_fields == (("prachZeroCorrConf", 16),)


@pytest.mark.parametrize(
    "case_id,duplex", ((8793, 1), (8872, 0), (8908, 0), (8944, 0), (8980, 0))
)
def test_pattern_carrier_duplex_reaches_every_pusch_config(
    case_id: int, duplex: int
) -> None:
    """Propagate each pattern's carrier duplex to all of its PUSCH configs."""
    assert resolve_ulmix_case(case_id).system.carrier.duplex == duplex
    config = build_ulmix_case_configs((case_id,))[0]
    assert config.pusch
    assert all(pusch.carrier.duplex == duplex for pusch in config.pusch)


def test_ulmix_early_harq_control_is_resolved_from_live_configuration() -> None:
    disabled = build_ulmix_case_configs((6621,))[0]
    enabled = build_ulmix_case_configs((6601,))[0]

    assert dict(disabled.alg_overrides)["enableEarlyHarq"] == 0
    assert dict(enabled.alg_overrides)["enableEarlyHarq"] == 1


def test_readable_direct_customization_preserves_prach_ue_dependencies() -> None:
    assert [prach.idxUE for prach in resolve_ulmix_case(555).system.prach] == [
        [0, 1],
        [2, 3],
        4,
        5,
    ]
    assert [prach.idxUE for prach in resolve_ulmix_case(575).system.prach] == [
        [0, 1],
        [2, 3],
        [4, 5],
    ]
    assert [prach.idxUE for prach in resolve_ulmix_case(705).system.prach] == [
        0,
        1,
        2,
        3,
    ]
    assert [prach.idxUE for prach in resolve_ulmix_case(825).system.prach] == [0]


def test_typed_model_preserves_special_rng_and_physical_dynamic_antennas() -> None:
    from aerial_lls.catalogs.mixed_uplink.model import build_ulmix_case_config

    seeded = build_ulmix_case_config(834)
    assert seeded.rng_seed == 100
    assert seeded.pusch[0].channel.matrix_rng_seed == 100
    assert seeded.receive_rng_seed == 834

    dynamic = build_ulmix_case_config(534)
    assert dynamic.physical_gnb_antennas == 32
    assert dynamic.pusch[0].channel.output_antennas == 4

    srs = resolve_ulmix_case(703)
    assert dict(srs.allocation_counts)["srs"] == 1
    assert srs.system.carrier.Nant_gNB == 64

    high = resolve_ulmix_case(21925)
    assert dict(high.allocation_counts)["pucch"] == 168
    assert not high.executable_tv_case

    pattern = build_ulmix_case_configs((8712,))[0]
    assert all(pdu.csi2_fapi_v3_enabled for pdu in pattern.pusch)
    assert [pdu.csi2_report_count for pdu in pattern.pusch] == [
        0,
        0,
        0,
        0,
        1,
        1,
        1,
        1,
    ]
    assert [pdu.csi_part2_flag for pdu in pattern.pusch] == [
        0,
        0,
        0,
        0,
        65535,
        65535,
        65535,
        65535,
    ]
    assert [pdu.csi_part2_bit_length for pdu in pattern.pusch] == [
        0,
        0,
        0,
        0,
        11,
        11,
        11,
        11,
    ]

    seed_zero = build_ulmix_case_configs((21424,))[0]
    assert [event.reset_seed for event in seed_zero.rng_events] == [0] * 8
    assert seed_zero.receive_rng_seed == 0
    assert seed_zero.receive_rng_offset == 176208

    prach_pattern = build_ulmix_case_configs((8752,))[0]
    assert prach_pattern.prach is not None
    assert prach_pattern.prach.occasions[0].digital_bf_interfaces == 2

    shared_prach_channel = build_ulmix_case_configs((4324,))[0]
    assert shared_prach_channel.prach is not None
    assert len(shared_prach_channel.prach.channels) == 8
    assert tuple(
        occasion.ue_indices
        for occasion in shared_prach_channel.prach.scheduled_occasions
    ) == ((0,), (1,), (2,), (3,))


def test_config_document_excludes_runtime_rng_object() -> None:
    document = resolve_ulmix_case(504).to_document()
    assert document["schema"] == "lls.ulmix.config.v1"
    assert "matlabRngStream" not in document["resolved"]["SimCtrl"]


def test_ulmix_resolution_cache_returns_isolated_mutable_graphs() -> None:
    clear_ulmix_resolution_cache()
    first = resolve_ulmix_case(504)
    original = int(first.system.SimCtrl.N_UE)
    first.system.SimCtrl.N_UE = original + 99
    second = resolve_ulmix_case(504)
    assert second.system is not first.system
    assert int(second.system.SimCtrl.N_UE) == original


def test_every_executable_row_converts_to_current_typed_channel_configs() -> None:
    configs = build_ulmix_case_configs(executable_ulmix_tv_case_ids())
    assert len(configs) == 134
    assert {
        name: sum(name in value.channels for value in configs)
        for name in (
            "prach",
            "pucch",
            "pusch",
            "srs",
        )
    } == {"prach": 44, "pucch": 103, "pusch": 118, "srs": 52}
    assert all(
        value.receiver_order
        == (
            "srs_preprocess",
            "beamforming",
            "pucch",
            "prach",
            "pusch",
            "results",
        )
        for value in configs
    )


def test_config_cli_accepts_high_case_without_numerical_execution(tmp_path) -> None:
    assert (
        ulmix_main(
            [
                "504",
                "21925",
                "--mode",
                "genCfg",
                "--output-root",
                str(tmp_path),
            ]
        )
        == 0
    )
    assert {path.name for path in tmp_path.iterdir()} == {
        "Cfg_ULMIX_00504.yaml",
        "Cfg_ULMIX_21925.yaml",
    }


def test_live_batch_preserves_caller_order_not_cfg_table_order() -> None:
    selected = (553, 619, 504, 21925)
    assert (
        tuple(value.case_id for value in build_ulmix_case_configs(selected)) == selected
    )


def test_bfw_dependency_rows_preserve_post_update_carrier_ports() -> None:
    for config in build_ulmix_case_configs((21833, 21843)):
        assert config.enable_static_dynamic_beamforming
        assert not config.enable_dynamic_beamforming
        assert not config.srs_state_enabled
        assert not config.srs_known_channel
        assert config.srs_update_slots == 1
        assert config.physical_gnb_antennas == 64
        assert _post_update_carrier_ports(config) == (64, 64)
        assert _static_fronthaul_ports(config, post_update_carrier_ports=True) == (
            64,
            64,
        )


def test_pre_high_case_ul_rx_bf_rows_request_live_carrier_ports() -> None:
    for config in build_ulmix_case_configs((7470, 7485, 7515, 7530)):
        assert config.cell_config_ports == config.physical_gnb_antennas == 64
        assert config.pusch
        assert all(item.ul_receive_beamforming_enabled for item in config.pusch)
        assert _static_fronthaul_ports(config, post_update_carrier_ports=True) == (
            64,
            64,
        )


def test_mixed_bfw_dependency_does_not_bind_same_slot_srs_to_pusch() -> None:
    config = build_ulmix_case_configs((21734,))[0]
    assert len(config.pusch) == 8
    assert config.srs is not None
    assert config.srs.scheduled_ue_count == 12
    assert not config.srs_state_enabled
    assert config.pusch[0].cell_config_ports == 64
    joint = joint_group_config(config.pusch)
    assert joint.channel.output_antennas == 8


def test_ulmix_7890_singleton_group_uses_one_detector_stream() -> None:
    config = build_ulmix_case_configs((7890,))[0]
    singleton = config.pusch[16]
    assert singleton.ul_receive_beamforming_enabled
    assert singleton.static_dynamic_beamforming_enabled
    assert singleton.cell_config_ports == 16
    assert singleton.allocation.layers == 1

    plan = object.__new__(PuschCasePlan)
    plan.config = singleton
    detector = plan._detector_config()
    projected = _detector_receive_grid(
        singleton,
        torch.zeros((12, 14, 16), dtype=torch.complex128),
    )

    assert detector.channel.output_antennas == 1
    assert projected.shape[-1] == detector.channel.output_antennas


def test_direct_static_bf_ulmix_preserves_authored_fronthaul_ports() -> None:
    config = build_ulmix_case_configs((703,))[0]
    assert config.enable_static_dynamic_beamforming
    assert _static_fronthaul_ports(config, post_update_carrier_ports=False) == (16, 16)


def test_dynamic_bf_ulmix_uses_live_asymmetric_fronthaul_ports() -> None:
    config = build_ulmix_case_configs((21424,))[0]
    assert config.enable_dynamic_beamforming
    assert _static_fronthaul_ports(config, post_update_carrier_ports=False) == (0, 16)


def test_pattern_only_high_case_preserves_authored_fapi_tx_ports() -> None:
    for case_id in (21423, 21433, 21443, 21453, 21463, 21473):
        config = build_ulmix_case_configs((case_id,))[0]
        assert not config.pusch
        assert config.srs is not None
        assert config.srs.carrier.downlink_fronthaul_ports == 0
        assert config.num_tx_ports == 16


def test_dynamic_bf_trims_only_main_fapi_grid_datasets(tmp_path) -> None:
    import h5py
    import numpy as np

    path = tmp_path / "fapi.h5"
    with h5py.File(path, "w") as handle:
        handle.create_dataset("X_tf", data=np.arange(64 * 2).reshape(64, 2))
        handle.create_dataset("X_tf_fp16", data=np.arange(64 * 2).reshape(64, 2))
        handle.create_dataset(
            "X_tf_cSamples_bfp14", data=np.arange(64 * 7).reshape(-1, 1)
        )
        handle.create_dataset(
            "X_tf_cSamples_bfp9", data=np.arange(64 * 5).reshape(-1, 1)
        )
        handle.create_dataset("X_tf_fx", data=np.arange(64 * 3).reshape(1, -1))
        handle.create_dataset("X_tf_srs", data=np.zeros((64, 2)))
        _trim_main_fapi_grid(handle, 16)

        assert handle["X_tf"].shape == (16, 2)
        assert handle["X_tf_fp16"].shape == (16, 2)
        assert handle["X_tf_cSamples_bfp14"].shape == (16 * 7, 1)
        assert handle["X_tf_cSamples_bfp9"].shape == (16 * 5, 1)
        assert handle["X_tf_fx"].shape == (1, 16 * 3)
        assert handle["X_tf_srs"].shape == (64, 2)


def test_programmatic_gentv_accepts_one_scalar_case(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(
        "aerial_lls.sim.slots.uplink.run_ulmix_tvs",
        lambda case_ids, output_root, **runtime: (0, 0, 1, 1, 0),
    )
    assert run_ulmix_gentv(504, "genTV", output_root=tmp_path) == (0, 0, 1, 1, 0)


def test_programmatic_gentv_configures_multiple_gpu_affinity(
    monkeypatch, tmp_path
) -> None:
    configured = []
    runtime_devices = []

    def fake_resolve(device, value, *, workers, contexts_per_gpu):
        configured.append((device, value, workers, contexts_per_gpu))
        return "cuda:4", (4, 5, 6, 7)

    def fake_run(case_ids, output_root, **runtime):
        runtime_devices.append(runtime["device"])
        return 0, 0, 1, 1, 0

    monkeypatch.setattr(
        "aerial_lls.regression.applications.gentv.testCompGenTV_ulmix.resolve_cli_device",
        fake_resolve,
    )
    monkeypatch.setattr("aerial_lls.sim.slots.uplink.run_ulmix_tvs", fake_run)

    assert run_ulmix_gentv(
        504,
        "genTV",
        workers=1,
        output_root=tmp_path,
        gpu_ids="4,5,6,7",
        contexts_per_gpu=1,
        _emit_summary=False,
    ) == (0, 0, 1, 1, 0)
    assert configured == [(None, "4,5,6,7", 1, 1)]
    assert runtime_devices == ["cuda:4"]


def test_profile_authorization_is_internal_and_preserved_by_workers(
    monkeypatch, tmp_path
) -> None:
    calls = []

    def fake_run_case_calls(values, workers):
        assert workers == 2
        calls.extend(values)
        return [((0, 0, 1, 1, 0), "") for _ in values]

    monkeypatch.setattr(
        "aerial_lls.regression.applications.gentv.testCompGenTV_ulmix.run_case_calls",
        fake_run_case_calls,
    )
    result = run_ulmix_gentv(
        (21203, 21363),
        "genTV",
        workers=2,
        _device="cpu",
        output_root=tmp_path,
        _profile_cases=True,
        _emit_summary=False,
    )
    assert result == (0, 0, 2, 2, 0)
    assert all(call[3]["_profile_cases"] is True for call in calls)


def test_profile_high_port_context_survives_parallel_case_split(
    monkeypatch, tmp_path
) -> None:
    calls = []

    def fake_run_case_calls(values, workers):
        assert workers == 2
        calls.extend(values)
        return [((0, 0, 1, 1, 0), "") for _ in values]

    monkeypatch.setattr(
        "aerial_lls.regression.applications.gentv.testCompGenTV_ulmix.run_case_calls",
        fake_run_case_calls,
    )
    run_ulmix_gentv(
        (703, 21734),
        "genTV",
        workers=2,
        _device="cpu",
        output_root=tmp_path,
        _profile_cases=True,
        _post_update_carrier_ports_for_high=True,
        _emit_summary=False,
    )
    assert all(call[3]["_post_update_carrier_ports_for_high"] is True for call in calls)


def test_pattern_103_authorization_survives_parallel_case_split(
    monkeypatch, tmp_path
) -> None:
    calls = []

    def fake_run_case_calls(values, workers):
        del workers
        calls.extend(values)
        return [((0, 0, 1, 1, 0), "") for _ in values]

    monkeypatch.setattr(
        "aerial_lls.regression.applications.gentv.testCompGenTV_ulmix.run_case_calls",
        fake_run_case_calls,
    )
    selected = _parse_case_tokens(["full"], config_only=False, perf_pattern=103)
    assert selected == tuple(range(8712, 8872))
    result = run_ulmix_gentv(
        "full",
        "genTV",
        workers=2,
        _device="cpu",
        output_root=tmp_path,
        _perf_pattern=103,
        _emit_summary=False,
    )
    assert result == (0, 0, 160, 160, 0)
    assert len(calls) == 160
    assert all(call[3]["_perf_pattern"] == 103 for call in calls)


def test_perf_patterns_skip_authored_range_gaps_without_cfg_rows() -> None:
    pattern_66c = _parse_case_tokens(["full"], config_only=False, perf_pattern="66c")
    assert len(pattern_66c) == 91
    assert 833 in pattern_66c
    assert 5461 not in pattern_66c
    assert pattern_66c[-1] == 5580

    pattern_89 = _parse_case_tokens(["full"], config_only=False, perf_pattern="89")
    assert len(pattern_89) == 54
    assert 7907 in pattern_89
    assert 7908 not in pattern_89
    assert pattern_89[-1] == 7952


@pytest.mark.parametrize(
    "case_num,profile,ue_index,harq,csi1,rank,report_count",
    [
        (609, "4TR_4_21or8_0or11", 4, 4, 21, 3, 0),
        (609, "4TR_4_21or8_0or11", 5, 4, 8, 3, 1),
        (21520, "64TR_0_6_11", 1, 0, 6, None, 1),
        (21620, "64TR_4_6_11", 1, 4, 18, 1, 1),
    ],
)
def test_ulmix_uci_profiles_preserve_ordered_partial_overwrites(
    case_num,
    profile,
    ue_index,
    harq,
    csi1,
    rank,
    report_count,
) -> None:
    """Mapped profiles retain unauthored fields from earlier numeric cases."""
    from aerial_lls.catalogs.mixed_uplink._generated_compatibility_builder import (
        _configure_ulmix_pusch_uci,
    )
    from aerial_lls.catalogs.mixed_uplink.live_support import MatlabMap, struct

    system = struct("SimCtrl", struct("MAX_NUM_CSI1_PRM", 8, "MAX_NUM_CSI2_REPORTS", 4))
    system.pusch[ue_index] = struct()
    _configure_ulmix_pusch_uci(
        system, case_num, ue_index, MatlabMap({case_num: profile})
    )
    fields = vars(system.pusch[ue_index])
    assert fields["harqAckBitLength"] == harq
    assert fields["csiPart1BitLength"] == csi1
    assert fields.get("rank") == rank
    assert fields.get("nCsi2Reports", 0) == report_count
    assert fields["flagCsiPart2"] == (65535 if report_count else 0)
    assert fields["calcCsi2Size_prmValues"].reshape(-1).tolist() == (
        [5] + [0] * 31 if report_count else [0] * 32
    )
