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

"""Common CLI validation and archive rendering without radio execution."""

import json

import pytest

from ._fixtures import make_srs_archive


def test_snr_range_includes_both_endpoints_and_rejects_invalid_grid():
    from aerial_lls.chest_model.cli import parse_snr

    assert parse_snr(["-6:6:30"]) == (-6, 0, 6, 12, 18, 24, 30)
    assert parse_snr(["-6", "0", "3"]) == (-6, 0, 3)
    for values in (["0:0:6"], ["6:1:0"], ["nan"], ["0:2:3"]):
        with pytest.raises(ValueError):
            parse_snr(values)


def test_replot_only_reads_saved_data(tmp_path, monkeypatch):
    from aerial_lls.chest_model import campaign, cli

    _, _, result = make_srs_archive()
    source = tmp_path / "saved.json"
    source.write_text(json.dumps(result))
    destination = tmp_path / "replot"
    monkeypatch.setattr(
        campaign,
        "run_campaign",
        lambda *a, **kw: pytest.fail("simulation during replot"),
    )
    assert cli.main(["--replot", str(source), "--output-dir", str(destination)]) == 0
    assert json.loads((destination / "results.json").read_text()) == result
    assert (destination / "nmse.png").stat().st_size > 1000


def test_cli_preflights_output_before_simulation(tmp_path, monkeypatch):
    from aerial_lls.chest_model import cli
    from aerial_lls.chest_model.measurement import CampaignMeasurement

    (tmp_path / "results.json").write_text("keep")
    monkeypatch.setattr(
        CampaignMeasurement,
        "__enter__",
        lambda *a, **kw: pytest.fail("simulation despite collision"),
    )
    with pytest.raises(SystemExit) as failure:
        cli.main(
            [
                "--families",
                "dmrs",
                "--bs-rx",
                "4",
                "--channel-model",
                "awgn",
                "--output-dir",
                str(tmp_path),
            ]
        )
    assert failure.value.code == 2
    assert (tmp_path / "results.json").read_text() == "keep"


@pytest.mark.parametrize(
    "options",
    [
        ["--layers", "2"],
        ["--plan"],
        ["--resume"],
        ["--devices", "cuda:0"],
        ["--chunk-size", "1"],
        ["--families", "dmrs"],
    ],
)
def test_replot_rejects_conflicting_simulation_flags(tmp_path, options):
    from aerial_lls.chest_model.cli import main

    with pytest.raises(SystemExit) as failure:
        main(["--replot", "saved.json", *options, "--output-dir", str(tmp_path)])
    assert failure.value.code == 2


def test_plan_does_not_start_simulation(monkeypatch, capsys):
    from aerial_lls.chest_model import campaign, cli

    monkeypatch.setattr(
        campaign, "run_campaign", lambda *a, **kw: pytest.fail("simulation during plan")
    )
    assert (
        cli.main(
            [
                "--plan",
                "--families",
                "dmrs",
                "--bs-rx",
                "4",
                "--layers",
                "1",
                "--dmrs-estimators",
                "dft",
                "--dmrs-patterns",
                "2",
            ]
        )
        == 0
    )
    plan = json.loads(capsys.readouterr().out)
    assert plan["manifest"]["curve_count"] == 1
    assert plan["curves"][0]["family"] == "dmrs"


def test_saved_summary_replots_without_claiming_raw_archive(tmp_path, monkeypatch):
    from aerial_lls.chest_model import campaign, cli
    from aerial_lls.chest_model.artifacts import write_results

    _, _, result = make_srs_archive()
    original = write_results(result, tmp_path / "original")
    monkeypatch.setattr(
        campaign,
        "run_campaign",
        lambda *a, **kw: pytest.fail("simulation during summary replay"),
    )
    target = tmp_path / "replot-summary"
    assert (
        cli.main(
            [
                "--replot",
                str(original["summary"]),
                "--summary",
                "--output-dir",
                str(target),
            ]
        )
        == 0
    )
    assert json.loads((target / "summary.json").read_text())["summary_only"] is True
    assert not (target / "results.json").exists()
    assert (target / "nmse.svg").stat().st_size > 1000
