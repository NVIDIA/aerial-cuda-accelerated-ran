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

"""Tests for the performance margin-report generator."""

from __future__ import annotations

import pytest

import aerial_lls.regression.applications.performance.run_perfsim as run_perfsim
import aerial_lls.regression.applications.reporting.generate_group2_perfsim_report as report
import aerial_lls.test.generate_group2_perfsim_report as report_cli


def _result(rate: float, offset: float) -> run_perfsim.PerformanceResult:
    task = run_perfsim.build_plan(
        test_group=1,
        channels=("pusch",),
        cases=frozenset({7004}),
        frame_override=1,
    )[0]
    return run_perfsim.PerformanceResult(
        task,
        trials=100,
        errors=round(rate * 100),
        error_rate=rate,
        snr_offset_db=offset,
    )


def test_three_points_interpolate_margin() -> None:
    points = (_result(0.20, 0.0), _result(0.25, -0.25), _result(0.40, -0.50))

    assert (
        report.derive_margin_text(points, reference_margin_db=0.375)
        == "+0.333 (delta -0.042)"
    )


def test_three_points_report_bound_without_crossing() -> None:
    points = (_result(0.20, 0.0), _result(0.22, -0.25), _result(0.25, -0.50))

    assert (
        report.derive_margin_text(points, reference_margin_db=0.375)
        == ">+0.500 (reference +0.375)"
    )


@pytest.mark.parametrize(
    ("margin", "expected"),
    (
        (2.021, (-2.25, -2.0)),
        (2.000, (-2.25, -2.0)),
        (0.629, (-0.75, -0.5)),
        (-0.375, (0.25, 0.5)),
    ),
)
def test_regression_offsets_bracket_reference_margin(
    margin: float, expected: tuple[float, float]
) -> None:
    assert report.regression_offsets(margin, 0.25) == expected


def test_update_group2_doc_replaces_complete_document(tmp_path) -> None:
    doc = tmp_path / "performance_simulation_report.md"
    doc.write_text("obsolete content\n", encoding="utf-8")
    baseline = _result(0.20, 0.0)
    row = report.Group2CaseReport(baseline, "+0.333", 1.25)

    report.update_group2_doc(
        doc,
        (row,),
        output_log=tmp_path / "run.log",
        step_db=0.25,
        skipped_families=frozenset({6, 7, 9, 10, 12, 15, 20}),
    )

    text = doc.read_text(encoding="utf-8")
    assert text.startswith("# Performance Simulation Report\n")
    assert "obsolete content" not in text
    assert "## 1. Performance group" in text
    assert "## 2. Group 1 method" in text
    assert text.index("## 3. Reproduce") < text.index("## 4. Results")
    assert "aerial_lls.test.run_perfsim" in text
    assert "aerial_lls.test.generate_group2_perfsim_report" not in text
    assert "| 1 | 7004 | PUSCH data detection" in text
    assert "+0.333" in text


def test_cli_defaults_to_requested_runtime_and_skips() -> None:
    args = report_cli._parser().parse_args(["--output-log", "run.log"])

    assert args.workers == 4
    assert args.fidelity == "fast"
    assert args.precision == "fp32"
    assert args.noise_backend == "torch"
    assert args.backend == "graph"
    assert args.doc == report.Path("docs/archive/performance_simulation_report.md")
    assert frozenset(args.skip_margin_family) == frozenset(
        {
            6,
            7,
            9,
            10,
            12,
            15,
            20,
        }
    )


def test_margin_campaign_uses_continuous_slot_channel(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    captured: list[dict[str, object]] = []

    def fake_run_points(*_args: object, **kwargs: object) -> tuple[object, ...]:
        captured.append(kwargs["runtime"])  # type: ignore[arg-type]
        raise RuntimeError("runtime captured")

    monkeypatch.setattr(report, "_run_points", fake_run_points)
    args = report_cli._parser().parse_args(
        [
            "--output-log",
            str(tmp_path / "run.log"),
            "--case-id",
            "7004",
            "--frames",
            "1",
            "--required-only",
            "--device",
            "cpu",
            "--backend",
            "original",
        ]
    )

    with pytest.raises(RuntimeError, match="runtime captured"):
        report.execute(args)

    assert captured[0]["legacy_slot_channel"] is False


def test_regression_grid_rejects_step_change(tmp_path) -> None:
    args = report_cli._parser().parse_args(
        [
            "--output-log",
            str(tmp_path / "run.log"),
            "--snr-step",
            "0.5",
            "--dry-run",
        ]
    )

    with pytest.raises(ValueError, match="fixed at 0.25"):
        report.execute(args)


def test_reference_catalog_covers_every_margin_enabled_group_1_case() -> None:
    plan = run_perfsim.build_plan(test_group=1, frame_override=1)
    eligible = {
        (task.family_id, task.channel, task.case_id)
        for task in plan
        if task.family_id not in report.DEFAULT_MARGIN_SKIP_FAMILIES
        and task.family_id not in report.SNR_INVARIANT_FAMILIES
    }

    assert eligible <= set(report.REFERENCE_MARGINS_DB)


def test_margin_requires_at_least_three_points() -> None:
    with pytest.raises(ValueError, match="at least three"):
        report.derive_margin_text((_result(0.20, 0.0),), reference_margin_db=0.375)


def test_extended_points_use_adjacent_crossing() -> None:
    points = (
        _result(0.20, 0.0),
        _result(0.21, -0.25),
        _result(0.22, -0.50),
        _result(0.40, -0.75),
    )

    assert (
        report.derive_margin_text(points, reference_margin_db=0.375)
        == "+0.611 (delta +0.236)"
    )


def test_next_margin_offset_extends_fixed_grid_until_crossing() -> None:
    points = (_result(0.20, 0.0), _result(0.22, -0.25), _result(0.25, -0.50))

    assert report._next_margin_offset(points, step_db=0.25, limit_db=10.0) == -0.75
    assert (
        report._next_margin_offset(
            points + (_result(0.40, -0.75),), step_db=0.25, limit_db=10.0
        )
        is None
    )


def test_dry_run_prints_complete_group_1_plan(
    capsys: pytest.CaptureFixture[str], tmp_path
) -> None:
    assert (
        report_cli.main(["--output-log", str(tmp_path / "unused.log"), "--dry-run"])
        == 0
    )

    output = capsys.readouterr().out
    assert "Planned simulations: 37" in output
    assert "Margin regression points" in output
    assert " 1 pusch   7004           +2.021  0.00, -2.25, -2.00" in output
