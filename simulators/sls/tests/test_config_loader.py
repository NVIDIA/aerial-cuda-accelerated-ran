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

"""TOML configuration loading, nested settings, and CLI overrides."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest

import aerial_sls as sls
from aerial_sls import RuntimeContext
from aerial_sls.cli import build_parser, collect_overrides
from aerial_sls.loader import ConfigError, load_blocks


def test_load_blocks_roundtrip(tmp_path: Path) -> None:
    toml = tmp_path / "c.toml"
    toml.write_text(
        "[scene]\nnum_tiers = 0\nnum_ues_cell = 2\n\n"
        '[csi]\ntype = "csirs"\nmax_rank = 4\n\n'
        "[phy]\nbandwidth_mhz = 100\n\n"
        '[simulation]\nduplex = "FDD"\ndirection = "dl"\nnum_slots = 5\n'
    )
    blocks, sim, runtime = load_blocks(str(toml))
    assert blocks["scene"] == sls.Scene(num_tiers=0, num_ues_cell=2)
    assert blocks["csi"] == sls.Csi(type="csirs", max_rank=4)
    assert blocks["phy"] == sls.Phy(bandwidth_mhz=100)
    assert sim.num_slots == 5
    assert sim.simulation_mode == 1


def test_load_blocks_defaults_when_path_none() -> None:
    blocks, sim, runtime = load_blocks(None)
    assert blocks["scene"] == sls.Scene()
    assert sim == sls.SimConfig()


def test_traffic_packet_size_from_toml_and_cli(tmp_path: Path) -> None:
    toml = tmp_path / "traffic.toml"
    toml.write_text("[traffic]\nmodel = 'nfb'\nfile_size_bytes = 1234\n")
    blocks, _, _ = load_blocks(toml)
    assert blocks["traffic"] == sls.Traffic(model="nfb", file_size_bytes=1_234)

    args = build_parser().parse_args(["--set", "traffic.file_size_bytes=20480"])
    overridden, _, _ = load_blocks(toml, overrides=collect_overrides(args))
    assert overridden["traffic"] == sls.Traffic(model="nfb", file_size_bytes=20_480)


def test_harq_retry_delay_from_toml_and_cli(tmp_path: Path) -> None:
    toml = tmp_path / "harq.toml"
    toml.write_text("[harq]\nmode = 'chase'\nmin_delay_slots = 3\n")
    blocks, _, _ = load_blocks(toml)
    assert blocks["harq"] == sls.Harq(mode="chase", min_delay_slots=3)

    args = build_parser().parse_args(["--set", "harq.min_delay_slots=7"])
    overridden, _, _ = load_blocks(toml, overrides=collect_overrides(args))
    assert overridden["harq"] == sls.Harq(mode="chase", min_delay_slots=7)


@pytest.mark.parametrize(
    "overrides",
    [
        {"runtime.dtype": "float16"},
        {"runtime.device": "not-a-device"},
        {"channel.backend": "bad"},
    ],
)
def test_loader_normalizes_invalid_configuration(overrides: dict[str, str]) -> None:
    with pytest.raises(ConfigError):
        load_blocks(None, overrides=overrides)


def test_load_blocks_overrides() -> None:
    blocks, sim, runtime = load_blocks(
        None, overrides={"scene.num_tiers": 0, "channel.backend": "native"}
    )
    assert blocks["scene"].num_tiers == 0
    assert blocks["channel"].backend == "native"


@pytest.mark.parametrize("algorithm", ["pf_greedy", "round_robin", "PF", "", "unknown"])
def test_loader_rejects_unsupported_scheduler_algorithms(algorithm: str) -> None:
    with pytest.raises(ValueError, match="unsupported scheduler algorithm"):
        load_blocks(None, overrides={"scheduler.algorithm": algorithm})


@pytest.mark.parametrize(
    ("shared", "policy", "max_total_ues", "expected"),
    [
        ("", "", 16, {}),
        ("", "[scheduler.baseline]\n", 16, {}),
        ("max_total_ues = 3\n", "[scheduler.baseline]\n", 3, {}),
        (
            "max_total_ues = 3\n",
            (
                "[scheduler.baseline]\npf_window_slots = 17\n"
                "rzf_regularization = 0.001\nmax_layers_per_allocation = 8\n"
                "underfill_strategy = 'zero-pad'\nprecoding_size_rbs = 8\n"
            ),
            3,
            {
                "pf_window_slots": 17,
                "rzf_regularization": 0.001,
                "max_layers_per_allocation": 8,
                "underfill_strategy": "zero-pad",
                "precoding_size_rbs": 8,
            },
        ),
    ],
)
def test_scheduler_toml_matches_typed_python_configuration(
    tmp_path: Path,
    shared: str,
    policy: str,
    max_total_ues: int,
    expected: dict[str, Any] | dict[str, int | float | str],
) -> None:
    toml = tmp_path / "scheduler.toml"
    toml.write_text("[scheduler]\nalgorithm = 'baseline'\nmax_mu_ues = 8\n" + shared + policy)

    blocks, _, _ = load_blocks(toml)

    assert blocks["scheduler"] == sls.Scheduler(
        algorithm="baseline",
        max_total_ues=max_total_ues,
        max_mu_ues=8,
        parameters=expected,
    )


@pytest.mark.parametrize("selection", ["", "algorithm = 'greedy'\n"])
def test_baseline_table_does_not_select_the_algorithm(tmp_path: Path, selection: str) -> None:
    toml = tmp_path / "scheduler.toml"
    toml.write_text("[scheduler]\n" + selection + "[scheduler.baseline]\npf_window_slots = 19\n")

    blocks, _, _ = load_blocks(toml)

    assert blocks["scheduler"].algorithm == "greedy"
    assert blocks["scheduler"].parameters == sls.Scheduler().parameters


@pytest.mark.parametrize("use_file", [False, True])
def test_cli_overrides_create_or_update_nested_scheduler_configuration(
    tmp_path: Path, use_file: bool
) -> None:
    toml = tmp_path / "scheduler.toml"
    toml.write_text("[scheduler]\nmax_total_ues = 9\n[scheduler.baseline]\npf_window_slots = 27\n")
    args = build_parser().parse_args(
        [
            "--set",
            "scheduler.algorithm=baseline",
            "--set",
            "scheduler.max_total_ues=4",
            "--set",
            "scheduler.baseline.rzf_regularization=0.005",
            "--set",
            "scheduler.baseline.max_layers_per_allocation=8",
        ]
    )

    blocks, _, _ = load_blocks(toml if use_file else None, overrides=collect_overrides(args))

    assert blocks["scheduler"] == sls.Scheduler(
        algorithm="baseline",
        max_total_ues=4,
        parameters={
            "pf_window_slots": 27 if use_file else 100,
            "rzf_regularization": 0.005,
            "max_layers_per_allocation": 8,
        },
    )


def test_algorithm_override_selects_only_the_corresponding_table(tmp_path: Path) -> None:
    toml = tmp_path / "scheduler.toml"
    toml.write_text(
        "[scheduler]\nalgorithm = 'baseline'\nmax_total_ues = 3\nmax_mu_ues = 8\n"
        "[scheduler.baseline]\n[scheduler.greedy]\npf_exponent = 0.5\n"
    )

    baseline, _, _ = load_blocks(toml)
    greedy, _, _ = load_blocks(toml, overrides={"scheduler.algorithm": "greedy"})

    assert baseline["scheduler"] == sls.Scheduler(
        algorithm="baseline", max_total_ues=3, max_mu_ues=8
    )
    assert greedy["scheduler"] == sls.Scheduler(
        max_total_ues=3, max_mu_ues=8, parameters={"pf_exponent": 0.5}
    )


def test_cli_override_sets_the_greedy_pf_exponent() -> None:
    args = build_parser().parse_args(["--set", "scheduler.greedy.pf_exponent=0.0"])

    blocks, _, _ = load_blocks(None, overrides=collect_overrides(args))

    assert blocks["scheduler"] == sls.Scheduler(parameters={"pf_exponent": 0.0})


def test_greedy_table_preserves_all_selected_parameters(tmp_path: Path) -> None:
    """The greedy table resolves scoring and spatial settings together.

    Args:
        tmp_path: Temporary directory for the TOML configuration.
    """
    toml = tmp_path / "scheduler.toml"
    toml.write_text(
        "[scheduler]\nalgorithm = 'greedy'\n[scheduler.greedy]\n"
        "pf_exponent = 0.5\nrzf_regularization = 0.001\nmin_rcond = 0.2\n"
    )

    blocks, _, _ = load_blocks(toml)

    assert blocks["scheduler"] == sls.Scheduler(
        parameters={"pf_exponent": 0.5, "rzf_regularization": 0.001, "min_rcond": 0.2}
    )


def test_cli_rejects_the_obsolete_greedy_table() -> None:
    """An obsolete policy table is rejected even when the selector is omitted."""
    args = build_parser().parse_args(["--set", "scheduler.pf_greedy.pf_exponent=0.0"])

    with pytest.raises(ConfigError, match=r"unknown \[scheduler\].*pf_greedy"):
        load_blocks(None, overrides=collect_overrides(args))


@pytest.mark.parametrize("field", ["rzf_regularization", "min_rcond"])
def test_greedy_spatial_settings_are_validated_only_when_selected(field: str) -> None:
    """An inactive policy's values are excluded from the runtime configuration.

    Args:
        field: Greedy spatial setting containing an invalid value.
    """
    overrides = {f"scheduler.greedy.{field}": float("inf")}
    with pytest.raises(ConfigError, match=field):
        load_blocks(None, overrides=overrides)

    blocks, _, _ = load_blocks(None, overrides=overrides | {"scheduler.algorithm": "baseline"})
    assert blocks["scheduler"] == sls.Scheduler(algorithm="baseline")


@pytest.mark.parametrize("value", [-1, float("inf"), True])
def test_greedy_exponent_is_validated_only_when_selected(value: int | float | bool) -> None:
    overrides = {"scheduler.greedy.pf_exponent": value}

    with pytest.raises(ConfigError, match="pf_exponent"):
        load_blocks(None, overrides=overrides)

    blocks, _, _ = load_blocks(None, overrides=overrides | {"scheduler.algorithm": "baseline"})
    assert blocks["scheduler"] == sls.Scheduler(algorithm="baseline")


def test_flat_greedy_exponent_points_to_its_policy_table() -> None:
    with pytest.raises(ConfigError, match=r"scheduler.greedy"):
        load_blocks(None, overrides={"scheduler.pf_exponent": 0.5})


def test_flat_regularization_points_to_both_owning_policy_tables() -> None:
    """A shared parameter name still belongs to each policy's separate table."""
    with pytest.raises(ConfigError) as error:
        load_blocks(None, overrides={"scheduler.rzf_regularization": 0.01})

    assert "scheduler.greedy" in str(error.value)
    assert "scheduler.baseline" in str(error.value)


@pytest.mark.parametrize("policy", ["baseline", "greedy"])
@pytest.mark.parametrize("value", [1, [{"max_total_ues": 3}]])
def test_scheduler_policy_sections_must_be_tables(
    policy: str, value: int | list[dict[str, int]]
) -> None:
    with pytest.raises(ConfigError, match=rf"scheduler\.{policy}.*must be a table"):
        load_blocks(None, overrides={f"scheduler.{policy}": value})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("unknown", 1),
        ("max_mu_ues", 8),
        ("max_total_ues", 1.5),
        ("pf_window_slots", 1.5),
        ("underfill_strategy", "unsupported"),
    ],
)
def test_inactive_policy_settings_are_validated_only_when_selected(
    field: str, value: int | float | str
) -> None:
    overrides = {f"scheduler.baseline.{field}": value}

    blocks, _, _ = load_blocks(None, overrides=overrides)
    assert blocks["scheduler"].parameters == sls.Scheduler().parameters

    with pytest.raises(ConfigError, match=field):
        load_blocks(None, overrides=overrides | {"scheduler.algorithm": "baseline"})


@pytest.mark.parametrize(
    "section", ["pf_greedy", "basline", "round_robin", "maximum_rate", "parameters"]
)
def test_unknown_or_generic_scheduler_subsections_are_rejected(section: str) -> None:
    with pytest.raises(ConfigError, match=section):
        load_blocks(None, overrides={f"scheduler.{section}": {}})


@pytest.mark.parametrize("include_nested", [False, True])
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("pf_window_slots", "20"),
        ("rzf_regularization", "0.001"),
    ],
)
def test_flat_scheduler_baseline_keys_require_migration(
    tmp_path: Path, field: str, value: str, include_nested: bool
) -> None:
    toml = tmp_path / "scheduler.toml"
    nested = "[scheduler.baseline]\npf_window_slots = 30\n" if include_nested else ""
    toml.write_text(f"[scheduler]\n{field} = {value}\n" + nested)

    with pytest.raises(ConfigError) as exc_info:
        load_blocks(toml)

    assert field in str(exc_info.value)
    assert "scheduler.baseline" in str(exc_info.value)


def test_cli_accepts_the_common_total_ue_limit() -> None:
    args = build_parser().parse_args(["--set", "scheduler.max_total_ues=4"])

    blocks, _, _ = load_blocks(None, overrides=collect_overrides(args))

    assert blocks["scheduler"].max_total_ues == 4


@pytest.mark.parametrize("section", ["scheduler", "scheduler.baseline"])
def test_toml_rejects_obsolete_band_offset(tmp_path: Path, section: str) -> None:
    toml = tmp_path / "scheduler.toml"
    settings = "band_offset = 'per_slot_random'\n"
    if section != "scheduler":
        settings = f"[{section}]\n" + settings
    toml.write_text("[scheduler]\nalgorithm = 'baseline'\n" + settings)

    with pytest.raises(ConfigError, match="band_offset"):
        load_blocks(toml)


@pytest.mark.parametrize(
    ("override", "field"),
    [
        ({"simulation.num_slots": 0}, "num_slots"),
        ({"channel.coherence_slots": 0}, "coherence_slots"),
        ({"scheduler.allocation_size_rbs": 0}, "allocation_size_rbs"),
        ({"scene.isd": 0}, "isd"),
        ({"scene.num_ues_cell": 0}, "num_ues_cell"),
        ({"harq.max_retx": -1}, "max_retx"),
    ],
)
def test_loader_rejects_invalid_public_numeric_values(override: dict[str, int], field: str) -> None:
    with pytest.raises(ValueError, match=field):
        load_blocks(None, overrides=override)


@pytest.mark.parametrize("value", ["true", "1.5"])
@pytest.mark.parametrize(
    ("section", "field"),
    [
        ("simulation", "num_slots"),
        ("scene", "num_tiers"),
        ("scene", "num_ues_cell"),
        ("channel", "coherence_slots"),
        ("scheduler", "allocation_size_rbs"),
        ("harq", "max_retx"),
    ],
)
def test_toml_rejects_non_integral_public_integer_fields(
    tmp_path: Path, value: str, section: str, field: str
) -> None:
    toml = tmp_path / "invalid_integer.toml"
    toml.write_text(f"[{section}]\n{field} = {value}\n")

    with pytest.raises(ValueError, match=field):
        load_blocks(str(toml))


def test_csi_subtables_configure_one_process_per_source(tmp_path: Path) -> None:
    """Mixed feedback from TOML: CSI-RS for the CQI, SRS for the beams."""
    toml = tmp_path / "mixed.toml"
    toml.write_text(
        "[csi.csirs]\navailability_rate_ms = 160.0\n\n"
        "[csi.srs]\navailability_rate_ms = 10.0\nmax_rank = 1\n\n"
        '[simulation]\nduplex = "TDD"\ndirection = "both"\ntdd_pattern = "DDDSUUDDDD"\n'
    )
    blocks, sim, _ = load_blocks(str(toml))

    # The subtable name is the source, so `type` never appears in the file.
    assert blocks["csi"] == (
        sls.Csi(type="csirs", availability_rate_ms=160.0),
        sls.Csi(type="srs", availability_rate_ms=10.0, max_rank=1),
    )
    # Independent periods are the whole point; one flat [csi] cannot say this.
    params = sls.Simulation(**blocks, sim=sim, runtime=RuntimeContext(device="cpu")).build_params(1)
    periods = {process.source: process.period_slots for process in params.feedback_processes}
    assert set(periods) == {"csirs", "srs"}
    assert periods["csirs"] == 16 * periods["srs"]  # 160 ms against 10 ms


def test_a_single_csi_table_still_yields_one_block(tmp_path: Path) -> None:
    """The subtable form is additive; the existing spelling is unchanged."""
    toml = tmp_path / "single.toml"
    toml.write_text('[csi]\ntype = "srs"\n')

    assert load_blocks(str(toml))[0]["csi"] == sls.Csi(type="srs")


def test_an_override_addresses_one_source_by_name(tmp_path: Path) -> None:
    """What the subtable form buys: every process has a stable dotted path."""
    toml = tmp_path / "mixed.toml"
    toml.write_text("[csi.csirs]\navailability_rate_ms = 10.0\n\n[csi.srs]\nmax_rank = 1\n")

    blocks, _, _ = load_blocks(
        str(toml), overrides={"csi.csirs.availability_rate_ms": 160.0, "csi.srs.max_rank": 2}
    )

    assert blocks["csi"] == (
        sls.Csi(type="csirs", availability_rate_ms=160.0),
        sls.Csi(type="srs", max_rank=2),
    )


def test_an_override_may_add_a_source(tmp_path: Path) -> None:
    """Naming an absent source creates it, so a CLI can reach mixed feedback."""
    toml = tmp_path / "one.toml"
    toml.write_text("[csi.csirs]\navailability_rate_ms = 160.0\n")

    blocks, _, _ = load_blocks(str(toml), overrides={"csi.srs.availability_rate_ms": 10.0})

    assert blocks["csi"] == (
        sls.Csi(type="csirs", availability_rate_ms=160.0),
        sls.Csi(type="srs", availability_rate_ms=10.0),
    )


def test_an_unknown_source_name_is_rejected(tmp_path: Path) -> None:
    """A mistyped source fails on Csi's own validation, not silently."""
    toml = tmp_path / "typo.toml"
    toml.write_text("[csi.csrs]\nmax_rank = 2\n")
    with pytest.raises(ValueError, match="type must be"):
        load_blocks(str(toml))


def test_a_source_subtable_must_not_restate_its_type(tmp_path: Path) -> None:
    toml = tmp_path / "redundant.toml"
    toml.write_text('[csi.srs]\ntype = "srs"\n')
    with pytest.raises(ConfigError, match="must not set 'type'"):
        load_blocks(str(toml))


def test_mixing_shared_keys_with_source_subtables_is_refused(tmp_path: Path) -> None:
    """The two spellings are alternatives, not layers."""
    toml = tmp_path / "mixed_forms.toml"
    toml.write_text("[csi]\nmax_rank = 2\n\n[csi.srs]\navailability_rate_ms = 10.0\n")
    with pytest.raises(ConfigError, match="alternatives"):
        load_blocks(str(toml))


def test_an_array_of_tables_names_the_subtable_form(tmp_path: Path) -> None:
    """[[csi]] was never released; the error points at what replaced it."""
    toml = tmp_path / "array.toml"
    toml.write_text('[[csi]]\ntype = "csirs"\n')
    with pytest.raises(ConfigError, match=r"\[csi\.srs\]"):
        load_blocks(str(toml))


def test_an_array_section_says_it_must_be_a_table(tmp_path: Path) -> None:
    toml = tmp_path / "bad.toml"
    toml.write_text('[[channel]]\nbackend = "native"\n')
    with pytest.raises(ConfigError, match="must be a table"):
        load_blocks(str(toml))


def test_an_override_into_a_value_is_refused(tmp_path: Path) -> None:
    """Walking through a scalar would otherwise write where nothing reads."""
    toml = tmp_path / "single.toml"
    toml.write_text("[csi]\nmax_rank = 2\n")
    with pytest.raises(ConfigError, match="holds a value, not a table"):
        load_blocks(str(toml), overrides={"csi.max_rank.nonsense": 1})


def test_load_blocks_unknown_section_raises(tmp_path: Path) -> None:
    toml = tmp_path / "bad.toml"
    toml.write_text("[nonsense]\nx = 1\n")
    with pytest.raises(ConfigError):
        load_blocks(str(toml))


def test_cli_override_collection() -> None:
    args = build_parser().parse_args(
        [
            "--set",
            "scene.num_tiers=0",
            "--set",
            "simulation.num_slots=5",
            "--seed",
            "7",
            "--device",
            "cpu",
        ]
    )
    ov = collect_overrides(args)
    assert ov["scene.num_tiers"] == 0 and isinstance(ov["scene.num_tiers"], int)
    assert ov["simulation.num_slots"] == 5
    assert ov["simulation.seed"] == 7  # --seed alias now maps to simulation.seed
    assert ov["runtime.device"] == "cpu"


def test_simulation_smoke_finite() -> None:
    """A tiny config built via load_blocks runs end-to-end and returns finite KPIs."""
    blocks, sim_cfg, _ = load_blocks(
        None,
        overrides={
            "scene.num_tiers": 0,
            "scene.num_ues_cell": 2,
            "simulation.num_slots": 1,
            "simulation.seed": 1000,
        },
    )
    sim = sls.Simulation(**blocks, sim=sim_cfg, runtime=RuntimeContext(device="cpu"))
    sim.gen_drop(seed=sim_cfg.seed)
    results = sim.run(num_slots=sim_cfg.num_slots)
    assert math.isfinite(float(results.ue_throughput().mean()))
