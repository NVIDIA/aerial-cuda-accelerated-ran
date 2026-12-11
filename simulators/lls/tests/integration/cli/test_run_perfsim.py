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

"""Tests for the standards-focused ``run_perfsim`` command."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

import aerial_lls.regression.applications.performance.group2_mcs_search as group2_mcs_search
import aerial_lls.regression.applications.performance.group3_mcs_search as group3_mcs_search
import aerial_lls.regression.applications.performance.run_perfsim as run_perfsim
import aerial_lls.test.run_perfsim as run_perfsim_cli
from aerial_lls.regression import performance_campaign
from aerial_lls.regression.campaign import WorkTiming


def test_level_campaigns_match_table_2_and_revised_level_1() -> None:
    level0 = run_perfsim.level_stages(0)
    assert len(level0) == 23
    assert all(stage.campaign not in {"snr-search", "mcs-search"} for stage in level0)
    assert [(stage.section, stage.name) for stage in run_perfsim.level_stages(1)] == [
        ("4", "group1_required"),
        ("5.1", "group2_required_mmse"),
        ("6.1", "group3_required_mmse"),
        ("6.2", "group3_estimation_error_mmse"),
        ("6.3", "group3_post_sinr_mmse"),
        ("6.4", "group3_fixed_mcs_mmse"),
        ("7", "group4_required"),
    ]
    assert [stage.name for stage in run_perfsim.level_stages(2)] == [
        "group1_required",
        "group4_required",
    ]


def test_level_commands_qualify_without_search_inputs(tmp_path: Path) -> None:
    args = run_perfsim_cli._parser().parse_args(["--level", "0"])
    stages = {stage.name: stage for stage in run_perfsim.level_stages(0)}
    for name in (
        "group2_required_dft",
        "group3_required_dft",
        "group3_required_perfect",
        "group3_fixed_mcs_dft",
    ):
        command = run_perfsim._level_command(stages[name], tmp_path, args, "0,1")
        assert not {
            "--search-json",
            "--group2-boundaries-json",
            "--group3-boundaries-json",
        }.intersection(command)
    assert "--require-graph" in run_perfsim._level_command(
        stages["group3_required_mmse"], tmp_path, args, "0,1"
    )


def test_stored_dft_and_perfect_qualification_points() -> None:
    assert run_perfsim.GROUP2_REQUIRED_DFT_SNR_DB == {
        3704: -7.50,
        3720: -7.90,
        3736: -7.45,
        3752: -1.30,
        7704: -2.35,
        7720: -6.65,
        7736: -2.15,
    }
    expected_cases = set(group3_mcs_search.GROUP3_REQUIRED_BOUNDARIES)
    for mode in ("dft", "perfect"):
        points = group3_mcs_search.group3_required_boundaries(mode)
        assert set(points) == expected_cases
        assert all(
            [mcs for mcs, _ in points[case_id]]
            == [mcs for mcs, _ in group3_mcs_search.GROUP3_REQUIRED_BOUNDARIES[case_id]]
            for case_id in expected_cases
        )
    assert group3_mcs_search.group3_required_boundaries("dft")[7911][0] == (0, -11.75)
    assert group3_mcs_search.group3_required_boundaries("perfect")[7917][-1] == (
        21,
        24.50,
    )


def test_level_stops_after_first_failed_campaign(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        run_perfsim,
        "resolve_cli_device",
        lambda *_args, **_kwargs: ("cuda:0", (0,)),
    )
    calls: list[list[str]] = []

    def fail_second(command: list[str], *, check: bool) -> subprocess.CompletedProcess:
        assert not check
        calls.append(command)
        return subprocess.CompletedProcess(command, 3 if len(calls) == 2 else 0)

    monkeypatch.setattr(run_perfsim.subprocess, "run", fail_second)
    assert (
        run_perfsim_cli.main(
            [
                "--level",
                "2",
                "--level-output-dir",
                str(tmp_path),
            ]
        )
        == 3
    )
    assert len(calls) == 2
    assert "group1_required.log" in " ".join(calls[0])
    assert "group4_required.log" in " ".join(calls[1])
    assert "--result-json" not in calls[1]
    summary = (tmp_path / "level_summary.log").read_text()
    assert "group1_required" in summary and "PASS" in summary
    assert "group4_required" in summary and "FAIL (3)" in summary
    assert "passed: 1; failed: 1; skipped: 0" in summary
    assert capsys.readouterr().out.endswith(summary)


def test_level_summary_marks_unrun_campaigns_skipped() -> None:
    summary = run_perfsim._level_summary(
        1,
        run_perfsim.level_stages(1),
        [(0, 1.25), (2, 0.5)],
        1.75,
    )
    assert "group2_required_mmse" in summary and "FAIL (2)" in summary
    assert summary.count("SKIPPED") == 5
    assert summary.endswith("passed: 1; failed: 1; skipped: 5; elapsed: 1.750 s\n")


def test_default_group_1_contains_former_group_2_conformance_cases() -> None:
    plan = run_perfsim.build_plan(frame_override=1)
    cases = {
        channel: {task.case_id for task in plan if task.channel == channel}
        for channel in ("pusch", "pucch", "prach")
    }

    assert cases == {
        "pusch": {
            7004,
            7005,
            7006,
            7012,
            7013,
            7051,
            7052,
            7053,
            7054,
            7056,
            7059,
        },
        "pucch": {
            6003,
            6004,
            6015,
            6016,
            6102,
            6108,
            6202,
            6212,
            6303,
            6304,
            6308,
        },
        "prach": {5003, 5004},
    }
    assert len(plan) == 37
    assert set(run_perfsim.TEST_GROUP_CASES) == {1, 2, 3, 4}


def test_group_1_plan_encodes_qualified_prach_profile() -> None:
    plan = run_perfsim.build_plan(test_group=1)
    prach = {
        (task.family_id, task.case_id): task for task in plan if task.channel == "prach"
    }

    assert {task.prach_threshold for task in prach.values()} == {8.2}
    assert {task.frames for key, task in prach.items() if key[0] == 19} == {959}
    assert {task.frames for key, task in prach.items() if key[0] == 20} == {951}


def test_group_2_contains_complete_cdla_diagnostic_set() -> None:
    plan = run_perfsim.build_plan(test_group=2, frame_override=1)

    assert len(plan) == 28
    assert {task.family_id for task in plan} == {21, 22}
    assert {task.case_id for task in plan if task.channel == "pusch"} == {
        7703,
        7704,
        7711,
        7712,
        7719,
        7720,
        7727,
        7728,
        7735,
        7736,
        7743,
        7744,
    }
    assert {task.case_id for task in plan if task.channel == "pdsch"} == {
        3703,
        3704,
        3711,
        3712,
        3719,
        3720,
        3727,
        3728,
        3735,
        3736,
        3743,
        3744,
        3751,
        3752,
        3759,
        3760,
    }
    assert all(task.strict_target and task.target == 0.3 for task in plan)
    assert {task.tber_reduction for task in plan} == {"worst-ue"}
    assert {task.case_id: task.required_snr_db for task in plan} == {
        3703: -7.35,
        3704: -6.5,
        3711: -7.6,
        3712: -6.6,
        3719: -8.2,
        3720: -4.4,
        3727: -8.2,
        3728: -4.4,
        3735: -7.7,
        3736: -2.45,
        3743: -8.6,
        3744: -2.65,
        3751: -3.45,
        3752: 4.2,
        3759: -8.35,
        3760: 2.55,
        7703: -2.65,
        7704: -0.6,
        7711: -2.65,
        7712: -0.6,
        7719: -7.0,
        7720: -4.4,
        7727: -7.0,
        7728: -4.4,
        7735: -2.4,
        7736: -0.65,
        7743: -2.45,
        7744: -0.65,
    }


def test_group_2_required_selects_estimated_srs20_subset(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from aerial_lls.pdsch.performance_config import (
        build_performance_system,
        performance_row,
    )
    from aerial_lls.pusch.performance_config import mmimo_performance_config

    pusch_cases = (7704, 7720, 7736)
    pdsch_cases = (3704, 3720, 3736, 3752)
    for case_id in pusch_cases:
        config = mmimo_performance_config(case_id)
        assert not config.known_channel
        assert config.srs_update_slots == 20
    for case_id in pdsch_cases:
        row = performance_row(case_id)
        system = build_performance_system(
            (
                row.case_id,
                row.frc,
                row.channel,
                row.receive_antennas,
                row.required_snr_db,
                row.cfo_hz,
                row.delay_seconds,
            )
        )
        assert int(system.SimCtrl.BfKnownChannel) == 0
        assert int(system.SimCtrl.nSlotSrsUpdate) == 20

    result = run_perfsim_cli.main(
        [
            "--test-group",
            "2",
            "--campaign",
            "required-snr",
            "--dry-run",
        ]
    )

    output = capsys.readouterr().out
    assert result == 0
    assert "Planned simulations: 7" in output
    assert all(f" {case_id}" in output for case_id in (*pdsch_cases, *pusch_cases))
    assert all(
        f" {case_id}" not in output
        for case_id in (
            3703,
            3711,
            3719,
            3727,
            3735,
            3743,
            3751,
            3759,
            7703,
            7711,
            7719,
            7727,
            7735,
            7743,
        )
    )


def test_group_2_required_rkhs_uses_qualified_snr_without_changing_catalog(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mmse_plan = run_perfsim.build_plan(test_group=2)
    catalog_snr = {task.case_id: task.required_snr_db for task in mmse_plan}
    selected: dict[int, float] = {}

    def capture_plan(
        plan: tuple[run_perfsim.PerformanceTask, ...],
        _args: object,
    ) -> int:
        selected.update({task.case_id: task.required_snr_db for task in plan})
        return 0

    monkeypatch.setattr(run_perfsim, "_execute", capture_plan)

    assert (
        run_perfsim_cli.main(
            [
                "--test-group",
                "2",
                "--campaign",
                "required-snr",
                "--srs-channel-estimator",
                "rkhs",
            ]
        )
        == 0
    )
    assert selected == run_perfsim.GROUP2_REQUIRED_RKHS_SNR_DB
    for case_id, qualified_snr in selected.items():
        assert catalog_snr[case_id] != qualified_snr

    assert (
        run_perfsim_cli.main(
            [
                "--test-group",
                "2",
                "--campaign",
                "required-snr",
                "--srs-channel-estimator",
                "rkhs",
                "--dry-run",
            ]
        )
        == 0
    )
    output = capsys.readouterr().out
    for case_id, qualified_snr in selected.items():
        assert f"TC{case_id}: {qualified_snr:.2f}, {qualified_snr - 0.25:.2f}" in output


def test_group_2_required_tber_selects_the_worst_ue() -> None:
    task = run_perfsim.build_plan(
        test_group=2, cases=frozenset({7720}), frame_override=1
    )[0]

    trials, errors, rate = performance_campaign._tber_counters(
        task,
        aggregate_blocks=200,
        aggregate_errors=50,
        per_user_blocks=(100, 100),
        per_user_errors=(10, 40),
    )

    assert (trials, errors) == (100, 40)
    assert rate == pytest.approx(0.4)


def test_group_2_required_campaign_uses_adjacent_quarter_db_points() -> None:
    family_plan = run_perfsim.build_plan(
        test_group=2,
        cases=frozenset({7704, 3704}),
        frame_override=5,
    )
    tasks, offsets = run_perfsim._family_campaign_points(
        family_plan,
        SimpleNamespace(test_group=2, campaign="required-snr"),
    )

    assert [(task.channel, task.case_id) for task in tasks] == [
        ("pusch", 7704),
        ("pusch", 7704),
        ("pdsch", 3704),
        ("pdsch", 3704),
    ]
    assert offsets == (0.0, -0.25, 0.0, -0.25)


def test_required_boundary_verdict_requires_pass_then_fail() -> None:
    task = run_perfsim.build_plan(
        test_group=2, cases=frozenset({7704}), frame_override=5
    )[0]
    authored = run_perfsim.PerformanceResult(
        task=task, trials=100, errors=29, error_rate=0.29, snr_offset_db=0.0
    )
    lower = run_perfsim.PerformanceResult(
        task=task, trials=100, errors=30, error_rate=0.30, snr_offset_db=-0.25
    )

    assert run_perfsim._required_boundary_passed((authored, lower), (True, False))
    assert not run_perfsim._required_boundary_passed((authored, lower), (True, True))
    assert not run_perfsim._required_boundary_passed((authored, lower), (False, False))


@pytest.mark.parametrize("campaign", ("required-snr", "snr-search"))
def test_group_2_qualification_campaigns_fix_five_frames(
    campaign: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    result = run_perfsim_cli.main(
        [
            "--test-group",
            "2",
            "--campaign",
            campaign,
            "--case",
            "7704,3704",
            "--dry-run",
        ]
    )

    rows = [
        line.split()
        for line in capsys.readouterr().out.splitlines()
        if line.startswith(("21 ", "22 "))
    ]
    assert result == 0
    assert rows
    assert {int(row[-2]) for row in rows} == {5}


def test_group_2_mcs_search_requires_every_ue_to_pass() -> None:
    trial = group2_mcs_search._per_user_projection(
        case_id=7720,
        channel="pusch",
        snr_db=6.0,
        mcs=12,
        frames=5,
        transport_blocks=(100, 100),
        transport_block_errors=(29, 30),
        runtime_seconds=1.0,
        equation_post_eq_snr_db=(9.0, 8.0),
        dmrs_evm_post_eq_snr_db=(8.5, 7.5),
        data_evm_post_eq_snr_db=(8.0, 7.0),
    )

    assert trial["per_user_tber"] == [0.29, 0.3]
    assert trial["max_per_user_tber"] == 0.3
    assert trial["mean_per_user_tber"] == pytest.approx(0.295)
    assert trial["tber"] == 0.3
    assert not trial["passed"]
    assert trial["per_user_data_evm_post_eq_snr_db"] == [8.0, 7.0]


def test_group_2_required_snr_can_accept_mean_ue_tber() -> None:
    trial = group2_mcs_search._per_user_projection(
        case_id=7720,
        channel="pusch",
        snr_db=6.0,
        mcs=0,
        frames=5,
        transport_blocks=(100, 100),
        transport_block_errors=(10, 40),
        runtime_seconds=1.0,
    )

    assert not trial["passed"]
    accepted = group2_mcs_search._apply_required_snr_acceptance(trial, "mean-ue")

    assert accepted["required_snr_acceptance_tber"] == pytest.approx(0.25)
    assert accepted["passed"]


def test_group_2_required_snr_dry_run_accepts_fixed_mcs_and_mean_ue(
    capsys: pytest.CaptureFixture[str],
) -> None:
    result = run_perfsim_cli.main(
        [
            "--test-group",
            "2",
            "--campaign",
            "snr-search",
            "--snr-search-mcs",
            "0",
            "--snr-search-tber-reduction",
            "mean-ue",
            "--dry-run",
        ]
    )

    output = capsys.readouterr().out
    assert result == 0
    assert "Planned simulations: 28" in output
    assert "table-2 MCS 0" in output
    assert "strict mean-UE TBER < 0.3" in output


def test_group_2_rkhs_required_snr_search_uses_original_backend(
    capsys: pytest.CaptureFixture[str],
) -> None:
    result = run_perfsim_cli.main(
        [
            "--test-group",
            "2",
            "--campaign",
            "snr-search",
            "--case",
            "3704,7704",
            "--srs-channel-estimator",
            "rkhs",
            "--backend",
            "original",
            "--dry-run",
        ]
    )

    output = capsys.readouterr().out
    assert result == 0
    assert "1/0.5/0.25 dB bracketing/refinement" in output
    assert "strict worst-UE TBER < 0.3" in output
    assert "rkhs SRS, original execution" in output


def test_group_2_required_snr_search_passes_rkhs_to_each_trial(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    estimators: list[int | None] = []

    def fake_pusch_trial(
        case_id: int,
        snr_db: float,
        mcs: int,
        frames: int,
        policy: object,
        srs_channel_estimator: int | None = None,
    ) -> dict[str, object]:
        estimators.append(srs_channel_estimator)
        return group2_mcs_search._per_user_projection(
            case_id=case_id,
            channel="pusch",
            snr_db=snr_db,
            mcs=mcs,
            frames=frames,
            transport_blocks=(100,),
            transport_block_errors=(0 if snr_db >= -0.85 else 100,),
            runtime_seconds=0.0,
        )

    monkeypatch.setattr(group2_mcs_search, "_run_pusch_trial", fake_pusch_trial)
    result = group2_mcs_search.run_group2_case_required_snr_search(
        "pusch",
        7704,
        -0.60,
        5,
        {
            "device": "cpu",
            "backend": "prepared",
            "torch_threads": 1,
            "graph_warmup": 1,
            "plan_cache_mib": 1024,
            "require_graph": False,
            "report_backend_decisions": False,
            "srs_channel_estimator": 1,
        },
        search_limit_db=2.0,
    )

    assert result["status"] == "bounded"
    assert result["required_snr_db"] == pytest.approx(-0.85)
    assert result["adjacent_failed_snr_db"] == pytest.approx(-1.10)
    assert estimators == [1] * len(result["attempts"])


def test_group_2_mcs_search_formats_every_attempt_and_ue() -> None:
    result = {
        "case_id": 3736,
        "channel": "pdsch",
        "users": 2,
        "trials": [
            {
                "snr_db": 6.0,
                "mcs": 16,
                "frames": 1,
                "phase": "screen+8",
                "passed": True,
                "max_per_user_tber": 0.05,
                "per_user_tber": [0.0, 0.05],
                "per_user_equation_post_eq_snr_db": [8.0, 7.0],
                "per_user_dmrs_evm_post_eq_snr_db": [7.5, 6.5],
            },
            {
                "snr_db": 6.0,
                "mcs": 17,
                "frames": 5,
                "phase": "confirm",
                "passed": False,
                "max_per_user_tber": 0.3,
                "per_user_tber": [0.1, 0.3],
                "per_user_equation_post_eq_snr_db": [9.0, 8.0],
                "per_user_dmrs_evm_post_eq_snr_db": [8.5, 7.5],
            },
        ],
    }

    output = run_perfsim._format_group2_trial_log(result)

    assert "PDSCH TC3736 attempted MCS results (2 UEs" in output
    assert "6.0  16      1 screen+8" in output
    assert "PASS" in output
    assert "[UE0=0.000, UE1=0.050]" in output
    assert "6.0  17      5 confirm" in output
    assert "FAIL" in output
    assert "[UE0=0.100, UE1=0.300]" in output
    assert "[UE0=9.000, UE1=8.000]" in output
    assert "[UE0=8.500, UE1=7.500]" in output


def test_group_2_post_snr_formats_one_completed_case_as_one_log_block() -> None:
    result = {
        "case_id": 3704,
        "channel": "pdsch",
        "device": "cuda:4",
        "runtime_seconds": 12.5,
        "snr_results": [
            {
                "case_id": 3704,
                "channel": "pdsch",
                "snr_db": -6.0,
                "mcs": 0,
                "awgn_snr_at_tber_0p3_db": -4.68,
                "equation_post_eq_snr_db": 1.0,
                "dmrs_evm_post_eq_snr_db": 2.0,
                "data_evm_post_eq_snr_db": 3.0,
            },
        ],
    }

    output = run_perfsim._format_group2_post_snr_case_log(result)

    assert "PDSCH TC3704 complete on cuda:4 in 12.500 seconds." in output
    assert "PDSCH   3704  -6.0   0" in output
    assert "1.000        2.000        3.000" in output


def test_group_2_mcs_search_is_binary_and_independent_per_ue() -> None:
    calls: list[tuple[int, int, str]] = []

    def evaluate(mcs: int, frames: int, phase: str) -> dict[str, object]:
        calls.append((mcs, frames, phase))
        rates = [0.1 if mcs <= 10 else 0.4, 0.1 if mcs <= 17 else 0.4]
        return {
            "mcs": mcs,
            "frames": frames,
            "per_user_tber": rates,
        }

    selected, _trials = group2_mcs_search.search_per_user_one_snr(
        evaluate,
        user_count=2,
        previous_mcs=[None, None],
    )

    assert selected == [10, 17]
    assert calls[0] == (13, 1, "binary-screen")


def test_group_2_mcs_search_can_select_one_mcs_for_the_ue_group() -> None:
    calls: list[tuple[int, int, str]] = []

    def evaluate(mcs: int, frames: int, phase: str) -> dict[str, object]:
        calls.append((mcs, frames, phase))
        rates = [0.1 if mcs <= 17 else 0.4, 0.1 if mcs <= 10 else 0.4]
        return {
            "mcs": mcs,
            "frames": frames,
            "per_user_tber": rates,
            "passed": all(rate < 0.3 for rate in rates),
        }

    selected, _trials = group2_mcs_search.search_group_one_snr(
        evaluate,
        previous_mcs=None,
    )

    assert selected == 10
    assert calls[0] == (13, 1, "binary-screen")


def test_mcs_search_accepts_selected_absolute_snr_points() -> None:
    args = run_perfsim_cli._parser().parse_args(
        [
            "--test-group",
            "2",
            "--campaign",
            "mcs-search",
            "--mcs-snr-db",
            "12",
            "--mcs-snr-db",
            "6",
        ]
    )

    assert run_perfsim._mcs_search_snr_values(
        args, group2_mcs_search.GROUP2_DEFAULT_SNR_DB
    ) == (6.0, 12.0)


def test_mcs_search_accepts_one_comma_separated_snr_option() -> None:
    args = run_perfsim_cli._parser().parse_args(
        [
            "--test-group",
            "2",
            "--campaign",
            "mcs-search",
            "--mcs-snr-db",
            "0,",
            "6",
        ]
    )

    assert run_perfsim._mcs_search_snr_values(
        args, group2_mcs_search.GROUP2_DEFAULT_SNR_DB
    ) == (0.0, 6.0)


def test_group_2_mcs_search_resolves_table_2_for_every_ue() -> None:
    required_snr_db = run_perfsim.performance_case_spec(7720).required_snr_db
    config = group2_mcs_search.mmimo_performance_config(
        7720,
        frame_count=5,
        snr_offset_db=6.0 - required_snr_db,
        mcs_table=group3_mcs_search.MCS_TABLE_INTERNAL,
        mcs_index=17,
    )

    assert config.user_count == 2
    assert {value.channel.snr_db for value in config.pusch} == {6.0}
    assert {value.channel.frame_count for value in config.pusch} == {5}
    assert {value.coding.mcs_table for value in config.pusch} == {1}
    assert {value.coding.mcs_index for value in config.pusch} == {17}


def test_group_2_mcs_search_resolves_pdsch_table_2_for_every_ue() -> None:
    system = group2_mcs_search._resolved_pdsch_system(
        case_id=3736, snr_db=12.0, mcs=19, frames=5
    )

    assert int(system.SimCtrl.N_UE) == 8
    assert int(system.SimCtrl.N_frame) == 5
    assert {float(value.SNR) for value in system.Chan} == {12.0}
    assert {int(value.mcsTable) for value in system.pdsch} == {1}
    assert {int(value.mcsIndex) for value in system.pdsch} == {19}
    assert int(system.SimCtrl.collectDmrsEvm) == 1
    assert int(system.SimCtrl.collectDataEvm) == 1


def test_group_2_section_5_1_post_snr_grid_uses_recorded_mcs() -> None:
    assert group2_mcs_search.GROUP2_DEFAULT_SNR_DB == (
        -6.0,
        0.0,
        6.0,
        12.0,
        18.0,
        24.0,
        30.0,
    )
    assert group2_mcs_search.GROUP2_SECTION_5_1_MCS == {
        3704: (10, 17, 23, 27, 27, 27, 27),
        3720: (6, 16, 23, 27, 27, 27, 27),
        3736: (3, 13, 17, 18, 19, 19, 19),
        3752: (0, 5, 10, 11, 11, 11, 11),
        7704: (4, 10, 16, 23, 27, 27, 27),
        7720: (6, 14, 19, 25, 27, 27, 27),
        7736: (3, 10, 17, 23, 27, 27, 27),
    }
    boundaries = group2_mcs_search.MCS_TABLE2_AWGN_SNR_AT_TBER_0P3_DB
    assert len(boundaries) == 28
    assert boundaries[0] == -4.68
    assert boundaries[10] == 9.31
    assert boundaries[27] == 26.59


def test_group_2_pdsch_equation_snr_averages_slot_reports_in_db() -> None:
    assert group2_mcs_search._mean_equation_snr_db(()) is None
    assert group2_mcs_search._mean_equation_snr_db((40.0, 40.0)) == pytest.approx(40.0)
    assert group2_mcs_search._mean_equation_snr_db((20.0, 40.0)) == pytest.approx(30.0)


def test_group_2_post_snr_averages_every_ue_in_db() -> None:
    assert group2_mcs_search._mean_complete_reported_db(
        (10.0, 20.0, 30.0)
    ) == pytest.approx(20.0)
    assert group2_mcs_search._mean_complete_reported_db((10.0, None)) is None


def test_group_2_post_snr_defaults_to_all_28_cases(capsys) -> None:
    result = run_perfsim_cli.main(
        [
            "--test-group",
            "2",
            "--campaign",
            "post-snr",
            "--dry-run",
        ]
    )

    output = capsys.readouterr().out
    assert result == 0
    assert "Planned simulations: 28" in output
    assert "2 frames" in output
    assert "table-2 MCS 0" in output
    assert "SNR (-6.0, 0.0, 6.0, 12.0, 18.0, 24.0, 30.0)" in output


def test_group_2_post_snr_accepts_case_snr_and_frame_overrides(capsys) -> None:
    result = run_perfsim_cli.main(
        [
            "--test-group",
            "2",
            "--campaign",
            "post-snr",
            "--case",
            "7703,7704",
            "--mcs-snr-db",
            "0,",
            "6",
            "--frames",
            "1",
            "--dry-run",
        ]
    )

    output = capsys.readouterr().out
    assert result == 0
    assert "Planned simulations: 2" in output
    assert "1 frame" in output
    assert "SNR (0.0, 6.0)" in output


def test_group_2_post_snr_rkhs_srs_override_reaches_both_channels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aerial_lls.runtime import ExecutionPolicy

    assert (
        run_perfsim_cli.main(
            [
                "--test-group",
                "2",
                "--campaign",
                "post-snr",
                "--case",
                "3736,7736",
                "--srs-channel-estimator",
                "rkhs",
                "--backend",
                "original",
                "--dry-run",
            ]
        )
        == 0
    )
    assert (
        run_perfsim_cli.main(
            [
                "--test-group",
                "2",
                "--campaign",
                "post-snr",
                "--case",
                "3736,7736",
                "--srs-channel-estimator",
                "rkhs",
                "--backend",
                "graph",
                "--require-graph",
                "--dry-run",
            ]
        )
        == 0
    )

    system = group2_mcs_search._resolved_pdsch_system(
        3736,
        6.0,
        0,
        2,
        srs_channel_estimator=1,
    )
    assert system.SimCtrl.alg.srs_chEst_alg_selector == 1

    def capture_pusch_config(config, _policy):
        assert config.srs.algorithm.estimator == 1
        raise RuntimeError("captured RKHS SRS config")

    monkeypatch.setattr(
        group2_mcs_search,
        "PuschMmimoPerformancePlan",
        capture_pusch_config,
    )
    with pytest.raises(RuntimeError, match="captured RKHS SRS config"):
        group2_mcs_search._run_pusch_trial(
            7736,
            6.0,
            0,
            2,
            ExecutionPolicy(device="cpu"),
            srs_channel_estimator=1,
        )


def test_group_3_post_sinr_defaults_to_all_cases(capsys) -> None:
    result = run_perfsim_cli.main(
        [
            "--test-group",
            "3",
            "--campaign",
            "post-sinr",
            "--dry-run",
        ]
    )

    output = capsys.readouterr().out
    assert result == 0
    assert "Planned simulations: 8" in output
    assert "estimated channel" in output
    assert "2 frames" in output
    assert "table-2 MCS 0" in output
    assert "SNR (-6.0, 0.0, 6.0, 12.0, 18.0, 24.0, 30.0)" in output


def test_group_3_post_sinr_accepts_case_snr_and_frame_overrides(capsys) -> None:
    result = run_perfsim_cli.main(
        [
            "--test-group",
            "3",
            "--campaign",
            "post-sinr",
            "--case",
            "7913,7914",
            "--mcs-snr-db",
            "24,",
            "30",
            "--frames",
            "1",
            "--dry-run",
        ]
    )

    output = capsys.readouterr().out
    assert result == 0
    assert "Planned simulations: 2" in output
    assert "1 frame" in output
    assert "SNR (24.0, 30.0)" in output


@pytest.mark.parametrize("case_id", range(7911, 7919))
def test_group_3_six_prb_experiment_keeps_grid_and_bwp(case_id: int) -> None:
    from aerial_lls.pusch.catalogs.performance import pusch_performance_case

    estimation = pusch_performance_case(case_id).config(
        allocation_resource_blocks=6,
    )
    post_sinr = group3_mcs_search._resolved_config(
        case_id,
        0.0,
        0,
        2,
        allocation_resource_blocks=6,
    )
    for config in (estimation, post_sinr):
        assert config.carrier.grid_resource_blocks == 273
        assert config.allocation.bwp_size == 273
        assert config.allocation.rb_start == 0
        assert config.allocation.rb_size == 6


def test_pusch_allocation_rejects_conflicting_grid_and_mode7() -> None:
    from aerial_lls.pusch.catalogs.performance import pusch_performance_case

    with pytest.raises(ValueError, match="cannot be combined"):
        pusch_performance_case(7911).config(
            resource_blocks=6, allocation_resource_blocks=6
        )
    with pytest.raises(ValueError, match="fit in the carrier grid"):
        pusch_performance_case(7911).config(allocation_resource_blocks=274)
    with pytest.raises(ValueError, match="non-Mode-7"):
        pusch_performance_case(7704).config(allocation_resource_blocks=6)


@pytest.mark.parametrize("campaign", ("estimation-error", "post-sinr"))
def test_group_3_allocation_cli_forwards_width_and_reports_geometry(
    campaign: str, capsys: pytest.CaptureFixture[str]
) -> None:
    args = run_perfsim_cli._parser().parse_args(
        [
            "--test-group",
            "3",
            "--campaign",
            campaign,
            "--case",
            "7911",
            "--pusch-allocation-prbs",
            "6",
            "--dry-run",
        ]
    )
    plan, *_ = run_perfsim._resolve_perfsim_command_selection(
        args, run_perfsim_cli._parser()
    )
    assert len(plan) == 1
    assert plan[0].pusch_allocation_blocks == 6
    assert (
        run_perfsim_cli.main(
            [
                "--test-group",
                "3",
                "--campaign",
                campaign,
                "--case",
                "7911",
                "--pusch-allocation-prbs",
                "6",
                "--dry-run",
            ]
        )
        == 0
    )
    output = capsys.readouterr().out
    assert "PUSCH allocation: 6 PRBs" in output
    assert "carrier grid: 273 PRBs; BWP: 273 PRBs" in output


@pytest.mark.parametrize("knowledge", ("estimated", "perfect"))
def test_post_sinr_cli_passes_allocation_to_campaign_runner(
    knowledge: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: list[tuple[int, int | None, str]] = []

    def capture(plan, args):
        captured.extend(
            (task.case_id, task.pusch_allocation_blocks, args.post_sinr_channel)
            for task in plan
        )
        return 0

    monkeypatch.setattr(run_perfsim, "_execute_group3_post_sinr", capture)
    assert (
        run_perfsim_cli.main(
            [
                "--test-group",
                "3",
                "--campaign",
                "post-sinr",
                "--case",
                "7911",
                "--post-sinr-channel",
                knowledge,
                "--pusch-allocation-prbs",
                "6",
                "--device",
                "cpu",
                "--backend",
                "prepared",
            ]
        )
        == 0
    )
    assert captured == [(7911, 6, knowledge)]


def test_estimation_error_adapter_forwards_allocation_to_pusch_runner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aerial_lls.pusch.catalogs import performance as pusch_performance
    from aerial_lls.regression import performance_campaign
    from aerial_lls.runtime import ExecutionPolicy

    task = run_perfsim.build_plan(test_group=3, cases=(7911,), frame_override=1)[0]
    task = run_perfsim.replace(task, pusch_allocation_blocks=6)
    request = performance_campaign.PerformancePointRequest(
        task=task, snr_offsets_db=(0.0,), version="current", legacy_slot_channel=False
    )
    forwarded: dict[str, object] = {}

    class Captured(Exception):
        pass

    def capture_case(_case_id: int) -> SimpleNamespace:
        def capture_run(**kwargs: object) -> None:
            forwarded.update(kwargs)
            raise Captured

        return SimpleNamespace(
            spec=SimpleNamespace(required_snr_db=task.required_snr_db),
            run=capture_run,
        )

    monkeypatch.setattr(pusch_performance, "pusch_performance_case", capture_case)
    with pytest.raises(Captured):
        performance_campaign.run_pusch_performance_point(
            request, ExecutionPolicy(device="cpu"), None, SimpleNamespace()
        )
    assert forwarded["allocation_resource_blocks"] == 6
    assert forwarded["resource_blocks"] is None


@pytest.mark.parametrize("campaign", ("estimation-error", "post-sinr", "required-mcs"))
@pytest.mark.parametrize("width", ("0", "274"))
def test_pusch_allocation_rejects_invalid_width_before_dispatch(
    campaign: str, width: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        run_perfsim_cli.main(
            [
                "--test-group",
                "3",
                "--campaign",
                campaign,
                "--pusch-allocation-prbs",
                width,
                "--dry-run",
            ]
        )
    assert "--pusch-allocation-prbs" in capsys.readouterr().err


def test_required_mcs_rejects_supported_allocation_width() -> None:
    with pytest.raises(SystemExit):
        run_perfsim_cli.main(
            [
                "--test-group",
                "3",
                "--campaign",
                "required-mcs",
                "--pusch-allocation-prbs",
                "6",
                "--dry-run",
            ]
        )


def test_group_3_post_sinr_accepts_rkhs_for_estimated_channel(capsys) -> None:
    result = run_perfsim_cli.main(
        [
            "--test-group",
            "3",
            "--campaign",
            "post-sinr",
            "--pusch-channel-estimator",
            "rkhs",
            "--dry-run",
        ]
    )

    assert result == 0
    assert "estimated-channel estimator RKHS" in capsys.readouterr().out


def test_group_3_post_sinr_selects_perfect_channel_explicitly(capsys) -> None:
    assert (
        run_perfsim_cli.main(
            [
                "--test-group",
                "3",
                "--campaign",
                "post-sinr",
                "--post-sinr-channel",
                "perfect",
                "--dry-run",
            ]
        )
        == 0
    )
    assert "perfect channel" in capsys.readouterr().out

    with pytest.raises(SystemExit):
        run_perfsim_cli.main(
            [
                "--test-group",
                "3",
                "--campaign",
                "post-sinr",
                "--post-sinr-channel",
                "perfect",
                "--pusch-channel-estimator",
                "dft",
                "--dry-run",
            ]
        )


@pytest.mark.parametrize(
    ("campaign", "expected"),
    (
        ("required-snr", "estimator=perfect"),
        ("mcs-search", "channel=perfect"),
        ("snr-search", "Group 3 perfect SNR search"),
        ("post-sinr", "perfect channel"),
    ),
)
def test_group_3_perfect_estimator_alias_selects_perfect_channel(
    campaign: str,
    expected: str,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    command = [
        "--test-group",
        "3",
        "--campaign",
        campaign,
        "--case",
        "7911",
        "--pusch-channel-estimator",
        "perfect",
        "--dry-run",
    ]
    if campaign == "snr-search":
        command.extend(("--result-json", str(tmp_path / "search.json")))
    assert run_perfsim_cli.main(command) == 0
    assert expected in capsys.readouterr().out

    if campaign == "required-snr":
        with pytest.raises(SystemExit):
            run_perfsim_cli.main(command + ["--perfect-channel"])


@pytest.mark.parametrize("estimator", ("mmse", "dft", "rkhs", "perfect"))
def test_group_3_required_mcs_dispatches_to_fixed_mcs_verifier(
    estimator: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from aerial_lls.test import verify_group3_mcs

    received: list[str] = []

    def capture(arguments: list[str]) -> int:
        received.extend(arguments)
        return 0

    monkeypatch.setattr(verify_group3_mcs, "main", capture)
    result = tmp_path / f"fixed-{estimator}.json"
    assert (
        run_perfsim_cli.main(
            [
                "--test-group",
                "3",
                "--campaign",
                "required-mcs",
                "--pusch-channel-estimator",
                estimator,
                "--workers",
                "2",
                "--gpu-ids",
                "0,1",
                "--qualification-json",
                str(result),
                "--dry-run",
            ]
        )
        == 0
    )
    assert received == [
        "--mode",
        estimator,
        "--gpu-ids",
        "0,1",
        "--output",
        str(result),
        "--dry-run",
    ]


def test_group_3_required_mcs_uses_search_json_as_input(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from aerial_lls.test import verify_group3_mcs

    received: list[str] = []

    def capture(arguments: list[str]) -> int:
        received.extend(arguments)
        return 0

    monkeypatch.setattr(verify_group3_mcs, "main", capture)
    search = tmp_path / "perfect-search.json"
    assert (
        run_perfsim_cli.main(
            [
                "--test-group",
                "3",
                "--campaign",
                "required-mcs",
                "--pusch-channel-estimator",
                "perfect",
                "--workers",
                "2",
                "--gpu-ids",
                "0,1",
                "--result-json",
                str(search),
                "--dry-run",
            ]
        )
        == 0
    )
    assert received == [
        "--mode",
        "perfect",
        "--gpu-ids",
        "0,1",
        "--output",
        str(tmp_path / "perfect-search-qualified.json"),
        "--search-json",
        str(search),
        "--dry-run",
    ]


def test_group_3_required_mcs_default_output_is_unique(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aerial_lls.test import verify_group3_mcs

    outputs: list[Path] = []

    def capture(arguments: list[str]) -> int:
        outputs.append(Path(arguments[arguments.index("--output") + 1]))
        return 0

    monkeypatch.setattr(verify_group3_mcs, "main", capture)
    command = [
        "--test-group",
        "3",
        "--campaign",
        "required-mcs",
        "--workers",
        "2",
        "--gpu-ids",
        "0,1",
        "--dry-run",
    ]
    assert run_perfsim_cli.main(command) == 0
    assert run_perfsim_cli.main(command) == 0
    assert len(set(outputs)) == 2
    assert all(path.name.startswith("group3-fixed-mcs-mmse-") for path in outputs)


def test_group_3_required_mcs_rejects_partial_table(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        run_perfsim_cli.main(
            [
                "--test-group",
                "3",
                "--campaign",
                "required-mcs",
                "--case",
                "7911",
                "--dry-run",
            ]
        )
    assert "complete stored Section 6.4 table" in capsys.readouterr().err


def test_group_3_required_mcs_preserves_search_json(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    search = tmp_path / "search.json"
    with pytest.raises(SystemExit):
        run_perfsim_cli.main(
            [
                "--test-group",
                "3",
                "--campaign",
                "required-mcs",
                "--workers",
                "2",
                "--gpu-ids",
                "0,1",
                "--result-json",
                str(search),
                "--qualification-json",
                str(search),
                "--dry-run",
            ]
        )
    assert "qualification output must differ" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("channel_knowledge", "expected"),
    (("estimated", False), ("perfect", True)),
)
def test_group_3_post_sinr_runs_only_selected_channel(
    monkeypatch,
    channel_knowledge: str,
    expected: bool,
) -> None:
    selected: list[bool] = []
    widths: list[int | None] = []

    def resolved_config(
        case_id,
        snr_db,
        mcs,
        frames,
        *,
        perfect_channel=False,
        estimated_channel_estimator=None,
        allocation_resource_blocks=None,
    ):
        selected.append(perfect_channel)
        widths.append(allocation_resource_blocks)
        return SimpleNamespace(
            channel=SimpleNamespace(profile="AWGN"),
            allocation=SimpleNamespace(layers=1),
        )

    class FakePlan:
        def __init__(self, _config, _policy):
            pass

        def run(self, _input):
            return SimpleNamespace(
                sinr_measurement_db=0.0,
                post_eq_sinr_measurement_db=0.0,
                dmrs_evm_post_eq_sinr_db=0.0,
                data_evm_post_eq_sinr_db=0.0,
            )

        def close(self):
            pass

    monkeypatch.setattr(group3_mcs_search, "_resolved_config", resolved_config)
    monkeypatch.setattr(group3_mcs_search, "PuschPerformancePlan", FakePlan)
    runtime = {
        "device": "cpu",
        "allocation_resource_blocks": 6,
        "backend": "prepared",
        "torch_threads": 1,
        "graph_warmup": 1,
        "plan_cache_mib": 1,
        "require_graph": False,
        "report_backend_decisions": False,
    }
    result = group3_mcs_search.run_group3_case_post_sinr(
        7911,
        (0.0, 6.0),
        1,
        runtime,
        channel_knowledge=channel_knowledge,
    )

    assert selected == [expected, expected, False]
    assert widths == [6, 6, 6]
    assert {row["channel_knowledge"] for row in result["snr_results"]} == {
        channel_knowledge
    }


def test_group_3_post_sinr_formats_completed_case_as_one_log_block() -> None:
    result = {
        "case_id": 7914,
        "channel": "TDLC300-100-Low",
        "layers": 1,
        "device": "cuda:4",
        "runtime_seconds": 12.5,
        "snr_results": [
            {
                "channel_knowledge": knowledge,
                "snr_db": 30.0,
                "pre_eq_snr_db": pre_eq,
                "equation_post_eq_sinr_db": equation,
                "dmrs_evm_post_eq_sinr_db": dmrs,
                "data_evm_post_eq_sinr_db": data,
            }
            for knowledge, pre_eq, equation, dmrs, data in (
                ("estimated", 18.0, 29.9, 33.2, 30.4),
                ("perfect", 29.8, 36.1, 39.0, 35.9),
            )
        ],
    }

    output = run_perfsim._format_group3_post_sinr_case_log(result)

    assert "TC7914 complete on cuda:4" in output
    assert "estimated" in output and "perfect" in output
    assert "Pre-EQ(dB)" in output
    assert "Equation-postEQ(dB)" in output
    assert "DMRS-EVM-postEQ(dB)" in output
    assert "Data-EVM-postEQ(dB)" in output


def test_group_3_contains_complete_pusch_mode_10_measurement_campaign() -> None:
    plan = run_perfsim.build_plan(test_group=3)

    assert len(plan) == 8
    assert {task.family_id for task in plan} == {23}
    assert {task.channel for task in plan} == {"pusch"}
    assert {task.case_id for task in plan} == set(range(7911, 7919))
    assert {task.pusch_mode for task in plan} == {10}
    assert {task.metric for task in plan} == {"measurement"}
    assert {task.target for task in plan} == {0.0}
    assert run_perfsim.GROUP3_DEFAULT_FRAMES == 2
    assert {task.frames for task in plan} == {2}
    assert all(task.catalog_acceptance for task in plan)
    assert {task.case_id: task.propagation_channel for task in plan} == {
        7911: "AWGN",
        7912: "TDLA30-10-Low",
        7913: "TDLB100-400-Low",
        7914: "TDLC300-100-Low",
        7915: "AWGN",
        7916: "TDLA30-10-Low",
        7917: "TDLB100-400-Low",
        7918: "TDLC300-100-Low",
    }


def test_group_4_contains_mode_11_with_split_prbs_and_ten_frames() -> None:
    plan = run_perfsim.build_plan(test_group=4)

    assert len(plan) == 34
    assert {task.family_id for task in plan} == {24}
    assert {task.case_id for task in plan} == set(range(7950, 7984))
    assert all(task.pusch_mode == 11 for task in plan)
    assert all(task.frames == 10 for task in plan)
    assert all(task.strict_target and task.target == 0.3 for task in plan)
    assert {task.case_id: task.required_snr_db for task in plan} == {
        7950: -4.5,
        7951: -2.75,
        7952: -0.5,
        7953: 1.5,
        7954: 3.25,
        7955: 5.25,
        7956: 6.25,
        7957: 7.25,
        7958: 8.0,
        7959: 9.0,
        7960: 9.5,
        7961: 10.75,
        7962: 12.0,
        7963: 13.0,
        7964: 13.75,
        7965: 14.5,
        7966: 15.5,
        7967: 16.25,
        7968: 17.25,
        7969: 18.25,
        7970: 19.5,
        7971: 20.0,
        7972: 21.25,
        7973: 22.25,
        7974: 23.0,
        7975: 24.0,
        7976: 24.5,
        7977: 26.75,
        7978: -8.5,
        7979: -7.75,
        7980: -7.25,
        7981: -6.5,
        7982: -5.75,
        7983: -5.0,
    }
    assert all(task.pusch_resource_blocks is None for task in plan)
    for task in plan:
        expected_prbs = 273 if task.case_id <= 7977 else 24
        assert run_perfsim.performance_case_spec(task.case_id).frc.endswith(
            f"B{expected_prbs:03d}"
        )
        config = run_perfsim.performance_case_config(task.case_id)
        assert config.allocation.rb_size == expected_prbs
        assert config.carrier.grid_resource_blocks == expected_prbs


def test_group_4_required_campaign_uses_adjacent_quarter_db_points() -> None:
    family_plan = run_perfsim.build_plan(
        test_group=4,
        cases=frozenset({7950, 7983}),
    )
    tasks, offsets = run_perfsim._family_campaign_points(
        family_plan,
        SimpleNamespace(test_group=4, campaign="required-snr"),
    )

    assert [task.case_id for task in tasks] == [7950, 7950, 7983, 7983]
    assert offsets == (0.0, -0.25, 0.0, -0.25)
    assert {task.frames for task in tasks} == {10}


def test_group_4_required_reads_search_result_json(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    task = run_perfsim.build_plan(test_group=4, cases=frozenset({7983}))[0]
    minimum = task.required_snr_db + 0.5
    payload = {
        "schema": "lls.group4-snr-search.v2",
        "configuration": {
            "test_group": 4,
            "pusch_mode": 11,
            "frames": task.frames,
            "snr_step_db": 0.25,
        },
        "cases": [
            {
                "case_id": task.case_id,
                "resource_blocks": run_perfsim.performance_case_config(
                    task.case_id,
                ).allocation.rb_size,
                "authored_snr_db": task.required_snr_db,
                "minimum_snr_db": minimum,
                "minimum_tber": 0.2,
                "lower_failed_snr_db": minimum - 0.25,
                "lower_failed_tber": 0.4,
            }
        ],
    }
    path = tmp_path / "group4-search.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    args = [
        "--test-group",
        "4",
        "--campaign",
        "required-snr",
        "--case",
        "7983",
        "--result-json",
        str(path),
        "--dry-run",
    ]
    assert run_perfsim_cli.main(args) == 0
    output = capsys.readouterr().out
    assert "searched required-SNR boundaries" in output
    assert f"TC7983: {minimum:.2f}, {minimum - 0.25:.2f}" in output

    payload["cases"][0]["lower_failed_snr_db"] = minimum - 0.5
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        run_perfsim_cli.main(args)
    assert error.value.code == 2
    assert "adjacent lower point" in capsys.readouterr().err


def test_group_4_search_uses_one_db_coarse_and_quarter_db_fine(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path,
) -> None:
    plan = run_perfsim.build_plan(test_group=4, cases=frozenset({7983}))
    result_json = tmp_path / "group4-search.json"
    args = run_perfsim_cli._parser().parse_args(
        [
            "--test-group",
            "4",
            "--campaign",
            "snr-search",
            "--case",
            "7983",
            "--device",
            "cuda:3",
            "--workers",
            "1",
            "--snr-margin-limit",
            "4",
            "--result-json",
            str(result_json),
        ]
    )
    observed_offsets: list[float] = []

    def fake_execute_performance_wave(
        tasks, _args, *, device, offsets: dict, identity, scheduler
    ):
        del device, identity, scheduler
        outcomes = []
        for task in tasks:
            key = (task.family_id, task.channel, task.case_id)
            offset = float(offsets[key])
            observed_offsets.append(offset)
            rate = 0.4 if offset < 1.375 else 0.2
            outcomes.append(
                (
                    run_perfsim.PerformanceResult(
                        task=task,
                        trials=200,
                        errors=round(200 * rate),
                        error_rate=rate,
                        snr_offset_db=offset,
                        runtime_seconds=1.0,
                        accepted=rate < 0.3,
                    ),
                    "",
                )
            )
        return outcomes

    class FakeScheduler:
        def __init__(self, *_args, **_kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    class FakeRuntimeConfig(FakeScheduler):
        def activated(self):
            return self

    from aerial_lls.regression import campaign

    monkeypatch.setattr(run_perfsim, "configure_gpu_ids", lambda *args, **kwargs: (3,))
    monkeypatch.setattr(
        run_perfsim, "_execute_performance_wave", fake_execute_performance_wave
    )
    monkeypatch.setattr(campaign, "CampaignScheduler", FakeScheduler)
    monkeypatch.setattr(
        run_perfsim.RuntimeConfig,
        "create",
        lambda **_kwargs: FakeRuntimeConfig(),
    )

    assert run_perfsim._execute_group4_snr_search(plan, args) == 0
    assert observed_offsets == [0.0, 1.0, 2.0, 1.5, 1.25]
    output = capsys.readouterr().out
    assert "1 dB coarse / 0.25 dB fine" in output
    assert "boundary found" in output
    assert "-3.50" in output
    payload = json.loads(result_json.read_text(encoding="utf-8"))
    assert payload["schema"] == "lls.group4-snr-search.v2"
    assert payload["configuration"]["resource_blocks"] == [24]
    assert payload["cases"][0]["resource_blocks"] == 24


def test_group_3_frame_override_and_dry_run() -> None:
    plan = run_perfsim.build_plan(test_group=3, frame_override=3)

    assert {task.frames for task in plan} == {3}


def test_group_3_mcs_search_uses_requested_staged_steps() -> None:
    calls: list[tuple[int, int, str]] = []

    def evaluate(mcs: int, frames: int, phase: str) -> dict[str, object]:
        calls.append((mcs, frames, phase))
        return {"mcs": mcs, "frames": frames, "tber": 0.25 if mcs <= 13 else 0.3}

    selected, _trials = group3_mcs_search.search_one_snr(
        evaluate,
        previous_mcs=5,
    )

    assert selected == 13
    assert calls == [
        (13, 1, "screen+8"),
        (21, 1, "screen+8"),
        (17, 1, "screen+/-4"),
        (15, 1, "screen+/-2"),
        (14, 1, "screen+/-1"),
        (13, 5, "confirm"),
        (14, 5, "confirm-up"),
    ]


def test_group_3_mcs_search_resolves_table_2_config() -> None:
    config = group3_mcs_search._resolved_config(
        case_id=7911, snr_db=12.0, mcs=27, frames=5
    )

    assert config.case_id == 7911
    assert config.channel.snr_db == 12.0
    assert config.channel.frame_count == 5
    assert config.coding.modulation_order == 8
    assert config.coding.target_code_rate == 948.0
    assert not config.harq.enabled


def test_group_3_mcs_search_applies_tc7992_perfect_channel_receiver() -> None:
    estimated = group3_mcs_search._resolved_config(
        case_id=7917, snr_db=30.0, mcs=17, frames=5
    )
    perfect = group3_mcs_search._resolved_config(
        case_id=7917,
        snr_db=30.0,
        mcs=17,
        frames=5,
        perfect_channel=True,
    )

    assert perfect.channel == estimated.channel
    assert perfect.allocation == estimated.allocation
    assert perfect.coding == estimated.coding
    assert perfect.receiver.genie_channel_enabled
    assert perfect.receiver.genie_equalizer_enabled
    assert perfect.receiver.tdi_mode == 2
    assert not perfect.receiver.cfo_correction_enabled
    assert not perfect.harq.enabled


def test_group_3_post_sinr_rkhs_changes_only_estimated_receiver() -> None:
    mmse = group3_mcs_search._resolved_config(7916, 18.0, 0, 2)
    rkhs = group3_mcs_search._resolved_config(
        7916, 18.0, 0, 2, estimated_channel_estimator=2
    )
    perfect = group3_mcs_search._resolved_config(
        7916,
        18.0,
        0,
        2,
        perfect_channel=True,
        estimated_channel_estimator=2,
    )

    assert mmse.receiver.channel_estimator == 1
    assert rkhs.receiver.channel_estimator == 2
    assert rkhs.channel == mmse.channel
    assert rkhs.allocation == mmse.allocation
    assert perfect.receiver.channel_estimator == mmse.receiver.channel_estimator
    assert perfect.receiver.genie_equalizer_enabled


def test_group_3_estimation_error_campaign_defaults_to_absolute_snr_range() -> None:
    plan = run_perfsim.build_plan(test_group=3)
    args = run_perfsim_cli._parser().parse_args(
        [
            "--test-group",
            "3",
            "--campaign",
            "estimation-error",
        ]
    )

    tasks, offsets = run_perfsim._family_campaign_points(plan, args)

    expected = (-6.0, 0.0, 6.0, 12.0, 18.0, 24.0, 30.0)
    assert run_perfsim.GROUP3_DEFAULT_SNR_DB == expected
    assert len(tasks) == len(plan) * len(expected)
    assert offsets is not None
    for index, task in enumerate(plan):
        first = index * len(expected)
        assert tasks[first : first + len(expected)] == (task,) * len(expected)
        assert offsets[first : first + len(expected)] == expected


def test_group_3_estimation_error_can_select_rkhs_without_changing_catalog() -> None:
    from aerial_lls.pusch.catalogs.performance import pusch_performance_case

    case = pusch_performance_case(7911)
    original = case.config()
    rkhs = case.config(channel_estimator=2)

    assert original.receiver.channel_estimator == 1
    assert rkhs.receiver.channel_estimator == 2
    assert rkhs.allocation == original.allocation
    assert rkhs.channel == original.channel
    assert case.config().receiver.channel_estimator == 1


def test_group_3_dft_cli_routes_sections_6_1_to_6_4(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    expected = group3_mcs_search.GROUP3_REQUIRED_BOUNDARIES[7911]
    boundaries = tmp_path / "dft-boundaries.json"
    boundaries.write_text(
        json.dumps(
            {
                "schema": "lls.group3-snr-search.v1",
                "configuration": {"estimated_channel_estimator": "dft"},
                "cases": [
                    {
                        "case_id": 7911,
                        "boundaries": [
                            {"mcs": mcs, "status": "qualified", "qualified_snr_db": snr}
                            for mcs, snr in expected
                        ],
                    }
                ],
            }
        )
    )
    for campaign in ("estimation-error", "post-sinr", "mcs-search", "snr-search"):
        args = [
            "--test-group",
            "3",
            "--campaign",
            campaign,
            "--case",
            "7911",
            "--pusch-channel-estimator",
            "dft",
            "--dry-run",
        ]
        if campaign == "snr-search":
            args += ["--result-json", str(tmp_path / "searched.json")]
        assert run_perfsim_cli.main(args) == 0
        output = capsys.readouterr().out.lower()
        assert "7911" in output
        if campaign != "estimation-error":
            assert "dft" in output
    assert (
        run_perfsim_cli.main(
            [
                "--test-group",
                "3",
                "--campaign",
                "required-snr",
                "--case",
                "7911",
                "--pusch-channel-estimator",
                "dft",
                "--group3-boundaries-json",
                str(boundaries),
                "--device",
                "cpu",
                "--backend",
                "prepared",
                "--dry-run",
            ]
        )
        == 0
    )
    assert "10 boundaries" in capsys.readouterr().out
    assert run_perfsim._load_group3_dft_boundaries(boundaries, {7911})[7911] == expected


def test_group_3_dft_worker_config_and_boundary_validation(tmp_path: Path) -> None:
    dft = group3_mcs_search._resolved_config(
        7911,
        0.0,
        0,
        1,
        estimated_channel_estimator=4,
    )
    assert dft.receiver.channel_estimator == 4
    assert (
        group3_mcs_search._select_snr_search(4, None)
        is group3_mcs_search.search_snr_upward
    )
    path = tmp_path / "incomplete.json"
    path.write_text(
        json.dumps(
            {
                "schema": "lls.group3-snr-search.v1",
                "configuration": {"estimated_channel_estimator": "dft"},
                "cases": [
                    {
                        "case_id": 7911,
                        "boundaries": [
                            {"mcs": 0, "status": "qualified", "qualified_snr_db": -9.25}
                        ],
                    }
                ],
            }
        )
    )
    with pytest.raises(ValueError, match="incomplete MCS coverage"):
        run_perfsim._load_group3_dft_boundaries(path, {7911})


def test_group_2_dft_srs_campaign_routes_and_requires_characterized_boundary(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for campaign in ("snr-search", "post-snr"):
        assert (
            run_perfsim_cli.main(
                [
                    "--test-group",
                    "2",
                    "--campaign",
                    campaign,
                    "--case",
                    "3704",
                    "--srs-channel-estimator",
                    "dft",
                    "--dry-run",
                ]
            )
            == 0
        )
        assert "dft" in capsys.readouterr().out.lower()

    path = tmp_path / "group2-dft-boundaries.json"
    payload = {
        "schema": "lls.group2-required-snr-search.v2",
        "configuration": {
            "srs_channel_estimator": "dft",
            "tber_reduction": "worst-ue",
            "mcs": "authored",
        },
        "cases": [
            {
                "case_id": 3704,
                "status": "bounded",
                "required_snr_db": -7.5,
                "adjacent_failed_snr_db": -7.75,
            }
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert (
        run_perfsim_cli.main(
            [
                "--test-group",
                "2",
                "--campaign",
                "required-snr",
                "--case",
                "3704",
                "--srs-channel-estimator",
                "dft",
                "--group2-boundaries-json",
                str(path),
                "--dry-run",
            ]
        )
        == 0
    )
    assert "-7.50" in capsys.readouterr().out
    payload["configuration"]["mcs"] = 10
    payload["cases"][0].update(mcs=10, authored_mcs=10)
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert (
        run_perfsim_cli.main(
            [
                "--test-group",
                "2",
                "--campaign",
                "required-snr",
                "--case",
                "3704",
                "--srs-channel-estimator",
                "dft",
                "--group2-boundaries-json",
                str(path),
                "--dry-run",
            ]
        )
        == 0
    )
    payload["cases"][0]["authored_mcs"] = 9
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="authored MCS 10"):
        run_perfsim._load_group2_dft_boundaries(path, {3704})
    payload["configuration"]["mcs"] = "authored"
    payload["cases"][0]["authored_mcs"] = 10
    payload["cases"].append(
        {
            "case_id": 3720,
            "status": "above-search-range",
            "required_snr_db": None,
        }
    )
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert run_perfsim._load_group2_dft_boundaries(path, {3704}) == {3704: -7.5}
    with pytest.raises(ValueError, match="not bounded"):
        run_perfsim._load_group2_dft_boundaries(path, {3720})
    payload["cases"][0]["adjacent_failed_snr_db"] = -7.0
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="0.25 dB lower"):
        run_perfsim._load_group2_dft_boundaries(path, {3704})


def test_group_2_required_snr_uses_selected_mcs_and_matching_search_boundaries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "mcs-zero-boundaries.json"
    payload = {
        "schema": "lls.group2-required-snr-search.v2",
        "configuration": {
            "srs_channel_estimator": "mmse",
            "tber_reduction": "worst-ue",
            "mcs": 0,
        },
        "cases": [
            {
                "case_id": 7704,
                "mcs": 0,
                "authored_mcs": 10,
                "status": "bounded",
                "required_snr_db": -9.0,
                "adjacent_failed_snr_db": -9.25,
            }
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    captured: list[tuple[tuple[run_perfsim.PerformanceTask, ...], object]] = []
    monkeypatch.setattr(
        run_perfsim,
        "_execute",
        lambda plan, args: captured.append((plan, args)) or 0,
    )
    command = [
        "--test-group",
        "2",
        "--campaign",
        "required-snr",
        "--case",
        "7704",
        "--srs-channel-estimator",
        "mmse",
        "--required-snr-mcs",
        "0",
        "--group2-boundaries-json",
        str(path),
    ]
    assert run_perfsim_cli.main(command) == 0
    assert len(captured[0][0]) == 1
    assert captured[0][0][0].required_snr_db == -9.0
    assert captured[0][1].required_snr_mcs == 0

    payload["configuration"]["mcs"] = 1
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(SystemExit, match="2"):
        run_perfsim_cli.main(command)
    with pytest.raises(SystemExit, match="2"):
        run_perfsim_cli.main(command[:-2])


def test_group_2_mcs_override_reaches_both_channel_configs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aerial_lls.pdsch.catalogs import performance as pdsch_catalog
    from aerial_lls.pusch.catalogs.performance import pusch_performance_case

    pusch_config = pusch_performance_case(7704).config(mcs_index=0)
    assert {pdu.coding.mcs_index for pdu in pusch_config.pusch} == {0}
    assert {pdu.coding.mcs_table for pdu in pusch_config.pusch} == {1}

    captured: list[object] = []

    def capture_sweep(template: object, *_args: object, **_kwargs: object) -> tuple[()]:
        captured.append(template)
        return ()

    monkeypatch.setattr(pdsch_catalog, "run_pdsch_performance_sweep", capture_sweep)
    pdsch_catalog.pdsch_performance_case(3704).run(mcs_index=0, device="cpu")
    assert {pdu.mcsIndex for pdu in captured[0].pdsch} == {0}
    assert {pdu.mcsTable for pdu in captured[0].pdsch} == {1}


def test_rkhs_cli_is_scoped_to_group_3_measurement_campaigns(
    capsys: pytest.CaptureFixture[str],
) -> None:
    args = [
        "--test-group",
        "3",
        "--campaign",
        "estimation-error",
        "--pusch-channel-estimator",
        "rkhs",
        "--dry-run",
    ]
    assert run_perfsim_cli.main(args) == 0
    assert "7911" in capsys.readouterr().out

    assert (
        run_perfsim_cli.main(
            [
                "--test-group",
                "3",
                "--campaign",
                "post-sinr",
                "--pusch-channel-estimator",
                "rkhs",
                "--dry-run",
            ]
        )
        == 0
    )

    assert (
        run_perfsim_cli.main(
            [
                "--test-group",
                "3",
                "--campaign",
                "mcs-search",
                "--pusch-channel-estimator",
                "rkhs",
                "--dry-run",
            ]
        )
        == 0
    )
    assert "estimator=RKHS" in capsys.readouterr().out

    with pytest.raises(SystemExit):
        run_perfsim_cli.main(
            [
                "--test-group",
                "3",
                "--campaign",
                "mcs-search",
                "--perfect-channel",
                "--pusch-channel-estimator",
                "rkhs",
                "--dry-run",
            ]
        )

    assert (
        run_perfsim_cli.main(
            [
                "--test-group",
                "3",
                "--campaign",
                "required-snr",
                "--pusch-channel-estimator",
                "rkhs",
                "--dry-run",
            ]
        )
        == 0
    )
    assert "estimator=rkhs" in capsys.readouterr().out


def test_group_2_rkhs_srs_override_is_scoped_and_reaches_config() -> None:
    from aerial_lls.pusch.catalogs.performance import pusch_performance_case
    from aerial_lls.runtime import ExecutionPolicy, ObservationKind, ObservationSpec

    task = next(
        task
        for task in run_perfsim.build_plan(test_group=2, frame_override=1)
        if task.case_id == 7704
    )
    plan = performance_campaign.performance_campaign_plan(
        (task,),
        execution_policy=ExecutionPolicy(device="cpu"),
        observation=ObservationSpec(kinds=(ObservationKind.PERFORMANCE,)),
        srs_channel_estimator=1,
    )
    assert plan.items[0].resolved.srs_channel_estimator == 1
    case = pusch_performance_case(7704)
    assert case.config().srs.algorithm.estimator == 0
    assert case.config(srs_channel_estimator=1).srs.algorithm.estimator == 1

    assert (
        run_perfsim_cli.main(
            [
                "--test-group",
                "2",
                "--campaign",
                "required-snr",
                "--srs-channel-estimator",
                "rkhs",
                "--backend",
                "original",
                "--dry-run",
            ]
        )
        == 0
    )
    assert (
        run_perfsim_cli.main(
            [
                "--test-group",
                "2",
                "--campaign",
                "required-snr",
                "--srs-channel-estimator",
                "rkhs",
                "--backend",
                "graph",
                "--require-graph",
                "--dry-run",
            ]
        )
        == 0
    )
    with pytest.raises(SystemExit):
        run_perfsim_cli.main(
            [
                "--test-group",
                "3",
                "--campaign",
                "required-snr",
                "--srs-channel-estimator",
                "rkhs",
                "--backend",
                "original",
                "--dry-run",
            ]
        )


@pytest.mark.parametrize("case_id, estimator", [(7704, 3), (7911, 1)])
def test_pusch_srs_estimator_override_rejects_invalid_use(
    case_id: int,
    estimator: int,
) -> None:
    from aerial_lls.pusch.catalogs.performance import pusch_performance_case

    with pytest.raises(ValueError, match="SRS estimator"):
        pusch_performance_case(case_id).config(srs_channel_estimator=estimator)


def test_group2_qualified_snr_offsets_rebase_to_catalog() -> None:
    from aerial_lls.regression.performance_campaign import _catalog_snr_offsets

    assert _catalog_snr_offsets(-7.5, -6.5, (0.0, -0.25)) == (-1.0, -1.25)
    assert _catalog_snr_offsets(-6.5, -6.5, (0.0, -0.25)) == (0.0, -0.25)


@pytest.mark.parametrize("case_id, estimator", [(3704, 3), (3001, 1)])
def test_pdsch_srs_estimator_override_rejects_invalid_use(
    case_id: int,
    estimator: int,
) -> None:
    from aerial_lls.pdsch.catalogs.performance import pdsch_performance_case

    with pytest.raises(ValueError, match="SRS estimator"):
        pdsch_performance_case(case_id).run(srs_channel_estimator=estimator)


def test_group_3_rkhs_override_reaches_campaign_request() -> None:
    from aerial_lls.runtime import ExecutionPolicy, ObservationKind, ObservationSpec

    task = next(
        task
        for task in run_perfsim.build_plan(test_group=3, frame_override=1)
        if task.case_id == 7911
    )
    plan = performance_campaign.performance_campaign_plan(
        (task,),
        execution_policy=ExecutionPolicy(device="cpu"),
        observation=ObservationSpec(kinds=(ObservationKind.PERFORMANCE,)),
        pusch_channel_estimator=2,
    )

    assert plan.items[0].resolved.pusch_channel_estimator == 2


def test_estimation_error_campaign_is_exclusive_to_group_3() -> None:
    with pytest.raises(SystemExit):
        run_perfsim_cli.main(
            [
                "--test-group",
                "2",
                "--campaign",
                "estimation-error",
                "--dry-run",
            ]
        )


def test_group_3_required_boundaries_match_characterized_points() -> None:
    boundaries = group3_mcs_search.GROUP3_REQUIRED_BOUNDARIES

    assert set(boundaries) == set(range(7911, 7919))
    assert sum(map(len, boundaries.values())) == 75
    assert group3_mcs_search.GROUP3_REQUIRED_MCS == (
        0,
        3,
        6,
        9,
        12,
        15,
        18,
        21,
        24,
        27,
    )
    assert boundaries[7911] == (
        (0, -9.25),
        (3, -4.0),
        (6, 0.5),
        (9, 3.0),
        (12, 5.75),
        (15, 8.25),
        (18, 11.25),
        (21, 14.0),
        (24, 17.0),
        (27, 20.75),
    )
    assert boundaries[7916][-3:] == (
        (21, 20.75),
        (24, 24.5),
        (27, 29.75),
    )
    assert boundaries[7917][-3:] == (
        (15, 19.0),
        (18, 31.75),
        (21, 38.0),
    )
    assert boundaries[7918][-3:] == (
        (15, 16.0),
        (18, 20.5),
        (21, 25.0),
    )

    rkhs = group3_mcs_search.group3_required_boundaries("rkhs")
    assert sum(map(len, rkhs.values())) == 75
    assert rkhs[7911][0] == (0, -11.75)
    assert rkhs[7916][-1] == (27, 29.50)
    assert rkhs[7918][-1] == (21, 22.50)
    assert all(
        tuple(mcs for mcs, _snr in rkhs[case_id]) == tuple(mcs for mcs, _snr in points)
        for case_id, points in boundaries.items()
    )


def test_group_3_required_boundary_uses_strict_inequalities() -> None:
    qualifies = group3_mcs_search.required_boundary_passes

    assert qualifies(0.299, 0.301)
    assert not qualifies(0.300, 0.301)
    assert not qualifies(0.299, 0.300)


def test_group_3_downward_snr_search_brackets_then_refines() -> None:
    visited: list[float] = []

    def evaluate(snr_db: float) -> dict[str, float]:
        visited.append(snr_db)
        return {"snr_db": snr_db, "tber": 0.2 if snr_db >= 1.5 else 0.3}

    outcome = group3_mcs_search.search_snr_downward(
        evaluate,
        starting_snr_db=2.0,
    )

    assert visited == [2.0, 1.0, 1.5, 1.25]
    assert outcome["status"] == "qualified"
    assert outcome["qualified_snr_db"] == 1.5
    assert outcome["lower_snr_db"] == 1.25
    assert outcome["lower_tber"] == 0.3


def test_group_3_downward_snr_search_reports_failed_start() -> None:
    outcome = group3_mcs_search.search_snr_downward(
        lambda snr_db: {"snr_db": snr_db, "tber": 0.3},
        starting_snr_db=2.0,
    )

    assert outcome["status"] == "starting_point_failed"
    assert len(outcome["trials"]) == 1


def test_group_3_upward_snr_search_recovers_failed_start() -> None:
    visited: list[float] = []

    def evaluate(snr_db: float) -> dict[str, float]:
        visited.append(snr_db)
        return {"snr_db": snr_db, "tber": 0.2 if snr_db >= 1.5 else 0.3}

    outcome = group3_mcs_search.search_snr_upward(
        evaluate,
        starting_snr_db=0.0,
    )

    assert visited == [0.0, 1.0, 2.0, 1.5, 1.25]
    assert outcome["status"] == "qualified"
    assert outcome["qualified_snr_db"] == 1.5
    assert outcome["lower_snr_db"] == 1.25


def test_group_3_upward_snr_search_reuses_passing_start() -> None:
    visited: list[float] = []

    def evaluate(snr_db: float) -> dict[str, float]:
        visited.append(snr_db)
        return {"snr_db": snr_db, "tber": 0.2 if snr_db >= 1.5 else 0.3}

    outcome = group3_mcs_search.search_snr_upward(
        evaluate,
        starting_snr_db=2.0,
    )

    assert visited == [2.0, 1.0, 1.5, 1.25]
    assert len(outcome["trials"]) == len(visited)
    assert outcome["qualified_snr_db"] == 1.5


def test_group_3_rkhs_search_can_recover_above_mmse_boundary() -> None:
    assert (
        group3_mcs_search._select_snr_search(2, None)
        is group3_mcs_search.search_snr_upward
    )
    assert (
        group3_mcs_search._select_snr_search(1, None)
        is group3_mcs_search.search_snr_downward
    )


def test_group_3_rkhs_snr_search_dry_run(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert (
        run_perfsim_cli.main(
            [
                "--test-group",
                "3",
                "--campaign",
                "snr-search",
                "--pusch-channel-estimator",
                "rkhs",
                "--result-json",
                "/tmp/group3-rkhs-boundaries.json",
                "--dry-run",
            ]
        )
        == 0
    )

    assert "75 boundaries" in capsys.readouterr().out


def test_group_3_perfect_channel_required_uses_matching_search(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    boundaries = group3_mcs_search.GROUP3_REQUIRED_BOUNDARIES
    path = tmp_path / "perfect-boundaries.json"
    path.write_text(
        json.dumps(
            {
                "schema": "lls.group3-snr-search.v1",
                "configuration": {"channel_knowledge": "perfect"},
                "cases": [
                    {
                        "case_id": case_id,
                        "boundaries": [
                            {
                                "mcs": mcs,
                                "status": "qualified",
                                "qualified_snr_db": snr_db,
                            }
                            for mcs, snr_db in points
                        ],
                    }
                    for case_id, points in boundaries.items()
                ],
            }
        )
    )
    assert (
        run_perfsim_cli.main(
            [
                "--test-group",
                "3",
                "--campaign",
                "snr-search",
                "--perfect-channel",
                "--result-json",
                str(tmp_path / "search.json"),
                "--dry-run",
            ]
        )
        == 0
    )
    assert "Group 3 perfect SNR search" in capsys.readouterr().out

    assert (
        run_perfsim_cli.main(
            [
                "--test-group",
                "3",
                "--campaign",
                "required-snr",
                "--perfect-channel",
                "--group3-boundaries-json",
                str(path),
                "--dry-run",
            ]
        )
        == 0
    )
    assert "estimator=perfect" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        run_perfsim_cli.main(
            [
                "--test-group",
                "3",
                "--campaign",
                "required-snr",
                "--pusch-channel-estimator",
                "dft",
                "--group3-boundaries-json",
                str(path),
                "--dry-run",
            ]
        )


def test_group_3_required_dry_run_lists_75_boundaries(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert (
        run_perfsim_cli.main(
            [
                "--test-group",
                "3",
                "--campaign",
                "required-snr",
                "--dry-run",
            ]
        )
        == 0
    )

    output = capsys.readouterr().out
    assert "Planned simulations: 150 (75 boundaries)" in output
    assert "7911   0        -9.25     -9.50" in output
    assert "7911   6         0.50      0.25" in output
    assert "7916  24        24.50     24.25" in output
    assert "7916  27        29.75     29.50" in output
    assert "7917  24" not in output
    assert "7918  24" not in output

    assert (
        run_perfsim_cli.main(
            [
                "--test-group",
                "3",
                "--campaign",
                "required-snr",
                "--pusch-channel-estimator",
                "rkhs",
                "--dry-run",
            ]
        )
        == 0
    )
    rkhs_output = capsys.readouterr().out
    assert "estimator=rkhs" in rkhs_output
    assert "7911   0       -11.75    -12.00" in rkhs_output


def test_group_3_fixed_offset_does_not_expand_default_snr_range() -> None:
    plan = run_perfsim.build_plan(test_group=3)
    args = run_perfsim_cli._parser().parse_args(
        [
            "--test-group",
            "3",
            "--campaign",
            "fixed-offset",
            "--snr-offset",
            "6",
        ]
    )

    tasks, offsets = run_perfsim._family_campaign_points(plan, args)

    assert tasks == plan
    assert offsets is None


def test_group_2_pdsch_task_projects_transport_block_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task = run_perfsim.build_plan(
        test_group=2,
        channels=("pdsch",),
        cases=frozenset({3703}),
        frame_override=1,
    )[0]
    point = SimpleNamespace(
        transport_blocks=20,
        transport_block_errors=5,
        tber=0.25,
        per_user_transport_blocks=(20,),
        per_user_transport_block_errors=(5,),
    )
    case = SimpleNamespace(
        row=SimpleNamespace(required_snr_db=task.required_snr_db),
        run=lambda **_kwargs: SimpleNamespace(points=(point,)),
    )
    monkeypatch.setattr(
        performance_campaign, "pdsch_performance_case", lambda _case: case
    )

    result = run_perfsim._run_task(
        task,
        {
            "device": "cpu",
            "fidelity": "fast",
            "precision": "fp32",
            "noise_backend": "torch",
            "torch_threads": 1,
            "snr_offset": 0.0,
            "version": "38.104.v16.4",
            "legacy_slot_channel": False,
        },
    )

    assert (result.trials, result.errors, result.error_rate) == (20, 5, 0.25)
    assert result.passed


def test_group_1_accepts_case_filters_without_other_channels() -> None:
    plan = run_perfsim.build_plan(
        test_group=1,
        channels=("pusch",),
        cases=frozenset({7004, 7013}),
        frame_override=1,
    )

    assert {task.case_id for task in plan} == {7004, 7013}
    assert {task.channel for task in plan} == {"pusch"}


def test_unified_cli_defaults_to_graph_fast_torch_fp32_four_workers() -> None:
    args = run_perfsim_cli._parser().parse_args([])

    assert args.backend == "graph"
    assert args.fidelity == "fast"
    assert args.precision == "fp32"
    assert args.noise_backend == "torch"
    assert args.workers == 4
    assert args.gpu_ids == "least-loaded"


@pytest.mark.parametrize("test_group", (2, 3, 4))
def test_required_snr_replaces_required_for_non_conformance_groups(
    test_group: int,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert (
        run_perfsim_cli.main(
            [
                "--test-group",
                str(test_group),
                "--campaign",
                "required-snr",
                "--dry-run",
            ]
        )
        == 0
    )
    capsys.readouterr()

    with pytest.raises(SystemExit):
        run_perfsim_cli.main(
            [
                "--test-group",
                str(test_group),
                "--campaign",
                "required",
                "--dry-run",
            ]
        )


def test_required_campaign_reports_family_channel_and_campaign_wall_times(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    task = run_perfsim.build_plan(
        test_group=1,
        channels=("pusch",),
        cases=frozenset({7004}),
        frame_override=1,
    )[0]
    point = run_perfsim.PerformanceResult(
        task=task,
        trials=20,
        errors=0,
        error_rate=0.0,
        runtime_seconds=2.0,
        accepted=True,
    )
    envelope = performance_campaign.PerformanceSweepResult((point,), (0.0,))
    record = performance_campaign.PerformanceReportRecord(
        stage="family-1",
        channel="pusch",
        case_id=task.case_id,
        result=envelope,
        accepted=(True,),
    )
    work = SimpleNamespace(
        stage="family-1",
        channel="pusch",
        value=envelope,
        observations=(("performance-result", record),),
        status="PASS",
        error=None,
        output="",
        runtime_seconds=2.0,
        timing=WorkTiming(
            submitted_at_seconds=0.0,
            execution_started_at_seconds=1.0,
            execution_completed_at_seconds=3.0,
            result_received_at_seconds=3.5,
            observation_completed_at_seconds=4.0,
        ),
    )

    class Scheduler:
        def __init__(self, workers: int, **_kwargs: object) -> None:
            del workers

        def __enter__(self):
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def run(self, _plan: object) -> object:
            return SimpleNamespace(work=(work,), elapsed_seconds=4.2)

    import aerial_lls.regression.campaign as campaign_module

    monkeypatch.setattr(campaign_module, "CampaignScheduler", Scheduler)
    monkeypatch.setattr(run_perfsim, "configure_gpu_ids", lambda *_args, **_kwargs: ())
    args = run_perfsim_cli._parser().parse_args(
        [
            "--test-group",
            "1",
            "--case",
            "7004",
            "--frames",
            "1",
            "--device",
            "cpu",
            "--workers",
            "1",
            "--backend",
            "original",
        ]
    )

    assert run_perfsim._execute((task,), args) == 0
    output = capsys.readouterr().out
    assert "Family 1 complete" in output and "wall time = " in output
    assert "scheduler = 4.200 seconds" in output
    assert "Channel accumulated family timing summary:" in output
    assert "Sequential family wall time is " in output
    assert "scheduler time is 4.200 seconds." in output


def test_group_3_result_table_reports_measurement_errors(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    task = run_perfsim.build_plan(
        test_group=3,
        cases=frozenset({7911}),
    )[0]
    details = run_perfsim.PerformanceMeasurements(
        snr_db=20.0,
        cfo_error_hz=3.843,
        timing_error_microseconds=0.001,
        sinr_measurement_db=0.274,
        post_eq_sinr_measurement_db=6.296,
        dmrs_evm_post_eq_sinr_db=6.125,
        data_evm_post_eq_sinr_db=5.875,
        sinr_error_db=0.274,
        post_eq_sinr_error_db=0.275,
        channel_estimation_nmse_db=-11.753,
    )
    point = run_perfsim.PerformanceResult(
        task=task,
        trials=1,
        errors=0,
        error_rate=0.0,
        runtime_seconds=5.501,
        details=details,
        accepted=True,
    )
    envelope = performance_campaign.PerformanceSweepResult((point,), (0.0,))
    record = performance_campaign.PerformanceReportRecord(
        stage="family-23",
        channel="pusch",
        case_id=task.case_id,
        result=envelope,
        accepted=(True,),
    )
    work = SimpleNamespace(
        stage="family-23",
        channel="pusch",
        value=envelope,
        observations=(("performance-result", record),),
        status="PASS",
        error=None,
        output="",
        runtime_seconds=5.501,
        timing=WorkTiming(
            submitted_at_seconds=0.0,
            execution_started_at_seconds=0.0,
            execution_completed_at_seconds=5.501,
            result_received_at_seconds=5.501,
            observation_completed_at_seconds=5.501,
        ),
    )

    class Scheduler:
        def __init__(self, workers: int, **_kwargs: object) -> None:
            del workers

        def __enter__(self):
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def run(self, _plan: object) -> object:
            return SimpleNamespace(work=(work,), elapsed_seconds=5.501)

    import aerial_lls.regression.campaign as campaign_module

    monkeypatch.setattr(campaign_module, "CampaignScheduler", Scheduler)
    monkeypatch.setattr(run_perfsim, "configure_gpu_ids", lambda *_args, **_kwargs: ())
    args = run_perfsim_cli._parser().parse_args(
        [
            "--test-group",
            "3",
            "--campaign",
            "estimation-error",
            "--case",
            "7911",
            "--device",
            "cpu",
            "--workers",
            "1",
            "--backend",
            "original",
            "--result-json",
            str(tmp_path / "estimation-error.json"),
        ]
    )

    assert run_perfsim._execute((task,), args) == 0
    output = capsys.readouterr().out
    assert (
        "ID TC   Channel             SNR      cfo_err  timing_err  snr_meas  "
        "sinr_err  post_eq_snr_meas  post_eq_snr_err  "
        "dmrs_evm_post_eq_sinr  data_evm_post_eq_sinr  chest_err" in output
    )
    assert "23 7911 AWGN" in output
    assert "pusch" not in output.split("ID TC", 1)[1].split("Family 23 complete", 1)[0]
    assert "Metric" not in output
    assert "Target" not in output
    assert "Trials" not in output
    assert "Errors" not in output
    assert "Rate Verdict" not in output
    assert "20.000" in output
    assert "3.843" in output
    assert "0.001" in output
    assert "0.274" in output
    assert "6.296" in output
    assert "6.125" in output
    assert "5.875" in output
    assert "0.275" in output
    assert "-11.753" in output
    payload = json.loads((tmp_path / "estimation-error.json").read_text())
    assert payload["schema"] == "lls.group3-estimation-error.v1"
    assert payload["configuration"]["pusch_channel_estimator"] == "mmse"
    assert payload["cases"][0]["case_id"] == 7911
    assert payload["cases"][0]["points"][0]["snr_db"] == 20.0
    assert payload["cases"][0]["points"][0]["channel_estimation_nmse_db"] == -11.753
    assert payload["summary"] == {
        "total_points": 1,
        "passed": 1,
        "failed": 0,
        "case_errors": 0,
    }


def test_required_campaign_runs_families_sequentially_in_one_scheduler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    authored = run_perfsim.build_plan(test_group=2, frame_override=1)
    tasks = tuple(
        next(task for task in authored if task.family_id == family_id)
        for family_id in (21, 22)
    )
    built: list[tuple[int, ...]] = []
    executed: list[tuple[int, ...]] = []
    entered = 0

    def build_campaign(selected, **_kwargs: object):
        family_ids = tuple(dict.fromkeys(task.family_id for task in selected))
        built.append(family_ids)
        return tuple(selected)

    class Scheduler:
        def __init__(self, workers: int, **_kwargs: object) -> None:
            del workers

        def __enter__(self):
            nonlocal entered
            entered += 1
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def run(self, selected) -> object:
            family_ids = tuple(dict.fromkeys(task.family_id for task in selected))
            executed.append(family_ids)
            work = []
            for task in selected:
                point = run_perfsim.PerformanceResult(
                    task=task,
                    trials=20,
                    errors=0,
                    error_rate=0.0,
                    runtime_seconds=0.1,
                    accepted=True,
                )
                envelope = performance_campaign.PerformanceSweepResult((point,), (0.0,))
                record = performance_campaign.PerformanceReportRecord(
                    stage=f"family-{task.family_id}",
                    channel=task.channel,
                    case_id=task.case_id,
                    result=envelope,
                    accepted=(True,),
                )
                work.append(
                    SimpleNamespace(
                        stage=f"family-{task.family_id}",
                        channel=task.channel,
                        value=envelope,
                        observations=(("performance-result", record),),
                        status="PASS",
                        error=None,
                        output="",
                        runtime_seconds=0.1,
                        timing=WorkTiming(
                            submitted_at_seconds=0.0,
                            execution_started_at_seconds=0.0,
                            execution_completed_at_seconds=0.1,
                            result_received_at_seconds=0.1,
                            observation_completed_at_seconds=0.1,
                        ),
                    )
                )
            return SimpleNamespace(work=tuple(work), elapsed_seconds=0.1)

    import aerial_lls.regression.campaign as campaign_module

    monkeypatch.setattr(campaign_module, "CampaignScheduler", Scheduler)
    monkeypatch.setattr(
        performance_campaign, "performance_campaign_plan", build_campaign
    )
    monkeypatch.setattr(run_perfsim, "configure_gpu_ids", lambda *_args, **_kwargs: ())
    args = run_perfsim_cli._parser().parse_args(
        [
            "--test-group",
            "2",
            "--campaign",
            "fixed-offset",
            "--frames",
            "1",
            "--device",
            "cpu",
            "--workers",
            "2",
            "--backend",
            "original",
        ]
    )

    assert run_perfsim._execute(tasks, args) == 0
    assert entered == 1
    assert built == [(21,), (22,)]
    assert executed == [(21,), (22,)]


def test_group_1_margin_regression_dry_run_uses_conformance_cases(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert (
        run_perfsim_cli.main(
            [
                "--test-group",
                "1",
                "--campaign",
                "margin-regression",
                "--dry-run",
            ]
        )
        == 0
    )

    output = capsys.readouterr().out
    assert "Planned simulations: 37" in output
    assert "Margin regression points" in output
    assert all(str(case) in output for case in (7004, 7005, 7006, 7012, 7013))
    assert all(str(case) in output for case in (7051, 6003, 5003))


def test_group_2_margin_regression_has_reference_points_for_both_families(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert (
        run_perfsim_cli.main(
            [
                "--test-group",
                "2",
                "--campaign",
                "margin-regression",
                "--dry-run",
            ]
        )
        == 0
    )

    output = capsys.readouterr().out
    assert "Planned simulations: 28" in output
    assert "21 pusch   7703" in output
    assert "22 pdsch   3703" in output
    assert "0.00, -0.50, -0.25" in output


def test_group_1_defaults_to_continuous_slot_channel() -> None:
    parser = run_perfsim_cli._parser()

    assert not parser.parse_args(["--test-group", "1"]).legacy_slot_channel
    assert parser.parse_args(
        [
            "--test-group",
            "1",
            "--legacy-slot-channel",
        ]
    ).legacy_slot_channel


def test_group_2_combines_with_channel_and_case_filters() -> None:
    plan = run_perfsim.build_plan(
        test_group=2,
        channels=("pdsch",),
        cases=frozenset({3703, 3704, 3711}),
        frame_override=1,
    )

    assert {task.case_id for task in plan} == {3703, 3704, 3711}
    assert {task.channel for task in plan} == {"pdsch"}


def test_test_group_camel_case_cli_alias(capsys: pytest.CaptureFixture[str]) -> None:
    assert (
        run_perfsim_cli.main(["--testGroup", "1", "--channel", "pusch", "--dry-run"])
        == 0
    )
    output = capsys.readouterr().out
    assert "7004" in output and "7013" in output
    assert "7001" not in output and "Planned simulations: 11" in output


def test_group_3_dry_run_lists_only_mode_10_cases(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert (
        run_perfsim_cli.main(
            [
                "--test-group",
                "3",
                "--campaign",
                "estimation-error",
                "--dry-run",
            ]
        )
        == 0
    )

    output = capsys.readouterr().out
    assert "23 pusch   7911" in output
    assert "23 pusch   7918" in output
    assert "7901" not in output
    assert "Planned simulations: 8" in output


def test_statistical_frames_account_for_trials_generated_per_frame() -> None:
    plan = run_perfsim.build_plan(test_group=1)

    assert len(plan) == 37
    assert all(task.frames > 0 for task in plan)
    assert {task.channel for task in plan} == {"pusch", "pucch", "prach"}


def test_group_2_statistical_frames_account_for_mmimo_user_count() -> None:
    plan = run_perfsim.build_plan(test_group=2)
    indexed = {(task.channel, task.case_id): task for task in plan}

    assert indexed[("pusch", 7703)].frames == 12
    assert indexed[("pusch", 7719)].frames == 6
    assert indexed[("pusch", 7735)].frames == 2
    assert indexed[("pdsch", 3703)].frames == 12
    assert indexed[("pdsch", 3719)].frames == 6
    assert indexed[("pdsch", 3735)].frames == 2
    assert indexed[("pdsch", 3751)].frames == 1


def test_selected_frame_plan_matches_documented_group_1_campaign() -> None:
    plan = run_perfsim.build_plan(test_group=1, frame_plan="selected")
    indexed = {
        (task.family_id, task.channel, task.case_id): task.frames for task in plan
    }

    assert len(plan) == 37
    assert indexed[(1, "pusch", 7004)] == 2
    assert indexed[(1, "pusch", 7005)] == 2
    assert indexed[(1, "pusch", 7006)] == 2
    assert indexed[(1, "pusch", 7012)] == 2
    assert indexed[(1, "pusch", 7013)] == 2
    assert indexed[(19, "prach", 5003)] == 959
    assert indexed[(20, "prach", 5003)] == 100


def test_explicit_frame_overrides_take_precedence_over_selected_plan() -> None:
    plan = run_perfsim.build_plan(
        frame_plan="selected",
        frame_override=7,
        family_frame_overrides={1: 11},
    )

    assert {task.frames for task in plan if task.family_id == 1} == {11}
    assert {task.frames for task in plan if task.family_id != 1} == {7}


def test_dry_run_filters_cases_without_starting_cuda(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert (
        run_perfsim_cli.main(["--channel", "pusch", "--case", "7004-7005", "--dry-run"])
        == 0
    )
    output = capsys.readouterr().out
    assert "7004" in output
    assert "7005" in output
    assert "7006" not in output
    assert "Planned simulations: 2" in output


def test_family_ids_are_printed_and_selectable(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert run_perfsim_cli.main(["--family", "1", "--dry-run"]) == 0
    output = capsys.readouterr().out
    assert "ID Channel" in output
    assert " 1 pusch   7004" in output
    assert " 1 pusch   7013" in output
    assert "7051" not in output


def test_per_family_frame_overrides_take_precedence() -> None:
    plan = run_perfsim.build_plan(
        frame_override=7,
        family_frame_overrides={1: 11},
    )
    assert {task.frames for task in plan if task.family_id == 1} == {11}
    assert {task.frames for task in plan if task.family_id != 1} == {7}


def test_output_log_alias_and_family_overrides_are_in_dry_run(
    tmp_path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "perfsim.log"
    assert (
        run_perfsim_cli.main(
            [
                "--family",
                "1",
                "--family-frames",
                "1=7",
                "--output-log",
                str(output),
                "--dry-run",
            ]
        )
        == 0
    )
    text = output.read_text(encoding="utf-8")
    assert "pusch   7004" in text and "7" in text
    assert "pusch   7013" in text and "7" in text
    assert capsys.readouterr().out == text


def test_completed_baseline_log_is_reusable_for_margin_search(tmp_path) -> None:
    plan = run_perfsim.build_plan(
        channels=("pusch",), cases=frozenset({7004}), frame_override=12
    )
    baseline_log = tmp_path / "baseline.log"
    baseline_log.write_text(
        "ID Channel TC   Metric       Target       Trials     Errors         Rate Verdict\n"
        " 1 pusch   7004 TBER              0.3          120         36          0.3 PASS\n",
        encoding="utf-8",
    )

    results = run_perfsim.read_baseline_results(baseline_log, plan)

    result = results[(1, "pusch", 7004)]
    assert result.passed
    assert result.error_rate == 0.3
    assert result.snr_offset_db == 0.0


def test_incomplete_baseline_log_fails_closed(tmp_path) -> None:
    plan = run_perfsim.build_plan(
        channels=("pusch",), cases=frozenset({7004}), frame_override=1
    )
    baseline_log = tmp_path / "baseline.log"
    baseline_log.write_text("run interrupted\n", encoding="utf-8")

    with pytest.raises(ValueError, match="baseline log is incomplete"):
        run_perfsim.read_baseline_results(baseline_log, plan)


def test_snr_boundary_interpolation_and_margin_sign() -> None:
    task = run_perfsim.build_plan(
        channels=("pusch",), cases=frozenset({7004}), frame_override=1
    )[0]
    failed = run_perfsim.PerformanceResult(
        task=task, trials=100, errors=40, error_rate=0.4, snr_offset_db=-0.50
    )
    passed = run_perfsim.PerformanceResult(
        task=task, trials=100, errors=20, error_rate=0.2, snr_offset_db=-0.25
    )

    boundary = run_perfsim._interpolate_boundary(failed, passed)
    result = run_perfsim.SnrMarginResult(
        task=task,
        baseline=passed,
        failed_point=failed,
        passed_point=passed,
        boundary_offset_db=boundary,
    )

    assert boundary == pytest.approx(-0.375)
    assert result.margin_db == pytest.approx(0.375)


def test_snr_refinement_bisects_until_fine_grid_points_are_adjacent() -> None:
    task = run_perfsim.build_plan(
        channels=("pusch",), cases=frozenset({7004}), frame_override=1
    )[0]
    failed = run_perfsim.PerformanceResult(
        task=task, trials=100, errors=40, error_rate=0.4, snr_offset_db=-3.0
    )
    passed = run_perfsim.PerformanceResult(
        task=task, trials=100, errors=20, error_rate=0.2, snr_offset_db=-2.0
    )

    assert run_perfsim._refinement_offset(failed, passed, 0.25) == -2.5
    failed = run_perfsim.PerformanceResult(
        task=task, trials=100, errors=40, error_rate=0.4, snr_offset_db=-2.5
    )
    assert run_perfsim._refinement_offset(failed, passed, 0.25) == -2.25
    passed = run_perfsim.PerformanceResult(
        task=task, trials=100, errors=20, error_rate=0.2, snr_offset_db=-2.25
    )
    assert run_perfsim._refinement_offset(failed, passed, 0.25) is None


@pytest.mark.parametrize(
    ("baseline_rate", "verdict", "boundary", "expected_offsets", "margin"),
    (
        (0.2, "PASS", -2.375, [-1.0, -2.0, -3.0, -2.5, -2.25], "+2.375"),
        (0.4, "FAIL", 2.375, [1.0, 2.0, 3.0, 2.5, 2.25], "-2.375"),
    ),
)
def test_margin_search_uses_coarse_then_fine_offsets(
    baseline_rate: float,
    verdict: str,
    boundary: float,
    expected_offsets: list[float],
    margin: str,
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    plan = run_perfsim.build_plan(
        channels=("pusch",), cases=frozenset({7004}), frame_override=1
    )
    baseline_log = tmp_path / "baseline.log"
    baseline_log.write_text(
        "ID Channel TC   Metric       Target       Trials     Errors         Rate Verdict\n"
        f" 1 pusch   7004 TBER              0.3           10          "
        f"{round(10 * baseline_rate)}          {baseline_rate} {verdict}\n",
        encoding="utf-8",
    )
    args = run_perfsim_cli._parser().parse_args(
        [
            "--snr-margin-from-log",
            str(baseline_log),
            "--channel",
            "pusch",
            "--case",
            "7004",
            "--frames",
            "1",
            "--device",
            "cpu",
            "--workers",
            "1",
        ]
    )
    observed_offsets: list[float] = []

    def fake_execute_performance_wave(
        tasks, _args, *, device, offsets: dict, identity, scheduler
    ):
        del device, identity, scheduler
        selected_offsets = offsets
        outcomes = []
        for task in tasks:
            offset = float(
                selected_offsets[(task.family_id, task.channel, task.case_id)]
            )
            observed_offsets.append(offset)
            rate = 0.4 if offset < boundary else 0.2
            outcomes.append(
                (
                    run_perfsim.PerformanceResult(
                        task=task,
                        trials=10,
                        errors=round(10 * rate),
                        error_rate=rate,
                        snr_offset_db=offset,
                        runtime_seconds=1.0,
                    ),
                    "",
                )
            )
        return outcomes

    monkeypatch.setattr(run_perfsim, "configure_gpu_ids", lambda *args, **kwargs: ())
    monkeypatch.setattr(
        run_perfsim, "_execute_performance_wave", fake_execute_performance_wave
    )

    assert run_perfsim._execute_snr_margin(plan, args) == 0
    assert observed_offsets == expected_offsets
    output = capsys.readouterr().out
    assert "1 dB coarse / 0.25 dB fine" in output
    assert margin in output
    assert "Family 1 margin search complete: 1 case(s)" in output


def test_snr_margin_report_uses_requested_columns(
    capsys: pytest.CaptureFixture[str],
) -> None:
    task = run_perfsim.build_plan(
        test_group=1,
        channels=("pusch",),
        cases=frozenset({7004}),
        frame_override=12,
    )[0]
    baseline = run_perfsim.PerformanceResult(
        task=task, trials=120, errors=12, error_rate=0.1
    )
    failed = run_perfsim.PerformanceResult(
        task=task, trials=120, errors=40, error_rate=1 / 3, snr_offset_db=-0.5
    )
    passed = run_perfsim.PerformanceResult(
        task=task, trials=120, errors=20, error_rate=1 / 6, snr_offset_db=-0.25
    )
    margin = run_perfsim.SnrMarginResult(
        task=task,
        baseline=baseline,
        failed_point=failed,
        passed_point=passed,
        boundary_offset_db=-0.375,
        runtime_seconds=4.25,
    )

    run_perfsim._print_snr_margin_report([margin])

    output = capsys.readouterr().out
    assert all(
        column in output
        for column in (
            "Family ID",
            "Case",
            "Channel/family",
            "Required SNR",
            "Required error rate",
            "Measured error rate",
            "SNR Margin",
            "Frames",
            "Runtime",
        )
    )
    assert "pusch data detection" in output
    assert "-5.800" in output
    assert "+0.375" in output
    assert "4.250" in output


@pytest.mark.parametrize(
    "arguments",
    (
        ["--confidence", "1"],
        ["--relative-half-width", "0"],
        ["--frames", "0"],
        ["--case", "7013-7004"],
        ["--family-frames", "1:7"],
        ["--family-frames", "1=7", "--family-frames", "1=10"],
        ["--test-group", "6"],
    ),
)
def test_invalid_statistical_or_selection_arguments_fail_closed(
    arguments: list[str],
) -> None:
    with pytest.raises(SystemExit) as failure:
        run_perfsim_cli.main([*arguments, "--dry-run"])
    assert failure.value.code == 2
