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

"""Campaign coverage, native signal paths, and resumable scientific outputs."""

import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch


def test_default_plan_covers_three_measurement_families_without_sampling() -> None:
    from aerial_lls.chest_model.config import CampaignConfig

    config = CampaignConfig()
    curves = config.curve_coordinates()
    assert Counter(c["family"] for c in curves) == {
        "srs": 63,
        "dmrs": 126,
        "csirs": 12,
    }
    assert len({json.dumps(c, sort_keys=True) for c in curves}) == 201
    assert len(config.groups()) == 47
    assert config.snr_db == (-10, -5, 0, 5, 10, 15, 20, 25, 30)
    assert {c["family"] for c in curves} == {"srs", "dmrs", "csirs"}


@pytest.mark.parametrize(
    "changes",
    [
        {"snr_db": (0.0, 0.0)},
        {"snr_db": (float("nan"),)},
        {"drops": 0},
        {"drops": True},
        {"seed": -1},
        {"bs_rx": (12,)},
        {"ue_rx": (3,)},
        {"csirs_bs_tx": (8,)},
        {"families": ()},
        {"families": ("unknown",)},
        {"resource_blocks": 3},
        {"resource_blocks": 276},
        {"speed_kmph": -1.0},
        {"bootstrap_replicates": 1},
        {"dmrs_patterns": ((2, 3),)},
        {"dmrs_estimators": ("mmse",)},
        {"families": ("pdsch-dmrs",), "ue_rx": (1,), "layers": (2,)},
    ],
)
def test_invalid_campaign_cannot_start(changes: dict[str, Any]) -> None:
    from aerial_lls.chest_model.config import CampaignConfig

    with pytest.raises(ValueError):
        CampaignConfig(**changes)


def test_complex_interpolation_and_actual_data_mask() -> None:
    from aerial_lls.chest_model.measurement import data_energies, interpolate

    t = torch.arange(14, dtype=torch.float64)
    channel = (2 + 0.1 * t) + 1j * (0.3 - 0.04 * t)
    samples = channel[[2, 11]].reshape(2, 1, 1, 1)
    actual = interpolate(samples, (2, 11)).reshape(14)
    torch.testing.assert_close(actual, channel[t.clamp(2, 11).long()])
    samples = torch.ones((2, 1, 1, 12), dtype=torch.complex64)
    truth = torch.ones((1, 1, 12, 14), dtype=torch.complex64)
    truth[..., 0] = 2
    mask = torch.zeros((12, 14), dtype=torch.bool)
    mask[1, 0] = mask[3, 6] = True
    error, reference = data_energies(samples, (2, 11), truth, mask)
    assert error.item() == 1 and reference.item() == 5


@pytest.mark.parametrize("family,expected", [("srs", 1), ("dmrs", 9), ("csirs", 1)])
def test_native_family_records_power_truth_and_sampling(
    family: str, expected: int
) -> None:
    from aerial_lls.chest_model.config import CampaignConfig
    from aerial_lls.chest_model.measurement import CampaignMeasurement

    config = CampaignConfig(
        families=(family,),
        bs_rx=(4,),
        ue_rx=(2,),
        csirs_bs_tx=(4,),
        layers=(1,),
        cyclic_shifts=(1,),
        srs_estimators=("mmse",),
        drops=2,
        snr_db=(0.0, 20.0),
        resource_blocks=272 if family == "srs" else 4,
        bootstrap_replicates=32,
    )
    with CampaignMeasurement(config, config.groups()[0], "cpu") as measurement:
        first, metadata = measurement.evaluate(0)
        again, _ = measurement.evaluate(0)
        changed, _ = measurement.evaluate(1)
        assert measurement.profiles()
    assert first == again
    assert len(first) == expected * 2
    assert first != changed
    assert metadata["drop"] == 0
    for row in first:
        assert row["reference_energy"] > 0 and row["error_energy"] >= 0
        assert row["received_pilot_power"] == pytest.approx(1.0, abs=1e-5)
        assert row["pilot_sample_count"] > 0
        if family.endswith("dmrs"):
            assert row["data_reference_energy"] > 0
            assert row["data_sample_count"] > 0
        if family in ("pdsch-dmrs", "csirs"):
            assert row["clean_nmse_linear"] < 1e-10
    low, high = first[0], first[1]
    assert high["error_energy"] < low["error_energy"]
    assert low["measured_noise_power"] / high["measured_noise_power"] == pytest.approx(
        100.0, rel=1e-5
    )
    if family == "csirs":
        for row in first:
            assert row["error_energy"] / row["reference_energy"] == pytest.approx(
                row["measured_noise_power"], rel=1e-5
            )


def test_campaign_json_resume_and_configuration_protection(tmp_path: Path) -> None:
    from aerial_lls.chest_model.campaign import run_campaign
    from aerial_lls.chest_model.config import CampaignConfig

    config = CampaignConfig(
        families=("dmrs", "csirs"),
        bs_rx=(4,),
        dmrs_estimators=("dft",),
        ue_rx=(1,),
        csirs_bs_tx=(4,),
        layers=(1,),
        dmrs_patterns=((2,),),
        resource_blocks=4,
        drops=2,
        snr_db=(0.0, 20.0),
        bootstrap_replicates=32,
    )
    paths = run_campaign(config, tmp_path, devices=("cpu",), chunk_size=1)
    result = json.loads(paths["json"].read_text())
    summary = json.loads(paths["summary"].read_text())
    assert len(result["tables"]) == 2
    assert result["manifest"]["speed_kmph"] == 3.0
    assert result["manifest"]["symbols_per_slot"] == 14
    assert result["manifest"]["snr_reference"] == "received"
    assert result["profiles"] and result["channel_drops"]
    for table, small in zip(result["tables"], summary["tables"], strict=True):
        assert table["coordinates"] == small["coordinates"]
        for point, small_point in zip(table["points"], small["points"], strict=True):
            rows = point["per_drop"]
            assert [row["drop"] for row in rows] == [0, 1]
            assert "per_drop" not in small_point
            ratio = sum(r["error_energy"] for r in rows) / sum(
                r["reference_energy"] for r in rows
            )
            assert point["statistics"]["aggregate_nmse_linear"] == pytest.approx(ratio)
            assert (
                point["statistics"]["aggregate_uncertainty"]["bootstrap_ci_95_linear"]
                is not None
            )
    checkpoints = sorted((tmp_path / "checkpoints").glob("*.json"))
    times = [p.stat().st_mtime_ns for p in checkpoints]
    paths[
        "json"
    ].unlink()  # A publication interruption must not redraw completed drops.
    resumed = run_campaign(
        config, tmp_path, devices=("cpu",), chunk_size=1, resume=True
    )
    assert json.loads(resumed["json"].read_text())["tables"] == result["tables"]
    assert times == [p.stat().st_mtime_ns for p in checkpoints]
    with pytest.raises(FileExistsError):
        run_campaign(config, tmp_path, devices=("cpu",), chunk_size=1)
    with pytest.raises(ValueError, match="mismatch"):
        run_campaign(
            replace(config, seed=2),
            tmp_path,
            devices=("cpu",),
            chunk_size=1,
            resume=True,
        )
    with pytest.raises(ValueError, match="mismatch"):
        run_campaign(config, tmp_path, devices=("cpu",), chunk_size=2, resume=True)
    bad = json.loads(checkpoints[0].read_text())
    bad["rows"][0]["error_energy"] = -1
    checkpoints[0].write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        run_campaign(config, tmp_path, devices=("cpu",), chunk_size=1, resume=True)


def test_selected_ul_curves_reuse_channel_and_noise_from_full_group() -> None:
    from aerial_lls.chest_model.config import CampaignConfig
    from aerial_lls.chest_model.measurement import CampaignMeasurement

    config = CampaignConfig(
        families=("dmrs",),
        bs_rx=(4,),
        layers=(1,),
        resource_blocks=4,
        drops=1,
        snr_db=(0.0, 20.0),
    )
    with CampaignMeasurement(config, config.groups()[0], "cpu") as measurement:
        complete, _ = measurement.evaluate(0)
    subset = replace(
        config, snr_db=(20.0,), dmrs_estimators=("dft",), dmrs_patterns=((2, 11),)
    )
    with CampaignMeasurement(subset, subset.groups()[0], "cpu") as measurement:
        selected, _ = measurement.evaluate(0)
    assert selected[0] == next(
        r for r in complete if r["key"] == selected[0]["key"] and r["snr_db"] == 20.0
    )


def test_plan_cli_reports_matrix_without_running_estimators(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from aerial_lls.chest_model.cli import main

    assert main(["--plan"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["manifest"]["curve_count"] == len(plan["curves"]) == 201
    assert plan["manifest"]["snr_db"] == [
        -10.0,
        -5.0,
        0.0,
        5.0,
        10.0,
        15.0,
        20.0,
        25.0,
        30.0,
    ]


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("family", ["srs", "dmrs", "csirs"])
def test_graph_replays_match_eager_with_new_channels(family: str) -> None:
    from aerial_lls.chest_model.config import CampaignConfig
    from aerial_lls.chest_model.measurement import CampaignMeasurement

    config = CampaignConfig(
        families=(family,),
        bs_rx=(8,),
        ue_rx=(4,),
        csirs_bs_tx=(64,),
        layers=(2,),
        cyclic_shifts=(2,),
        dmrs_patterns=((2, 11),),
        drops=2,
        snr_db=(-5.0, 20.0),
        resource_blocks=272 if family == "srs" else 4,
    )
    with CampaignMeasurement(config, config.groups()[0], "cuda:0") as measurement:
        expected = [measurement.evaluate(drop)[0] for drop in range(2)]
    with CampaignMeasurement(
        replace(config, estimator_backend="graph"), config.groups()[0], "cuda:0"
    ) as measurement:
        actual = [measurement.evaluate(drop)[0] for drop in range(2)]
    for eager_rows, graph_rows in zip(expected, actual, strict=True):
        for eager, graph in zip(eager_rows, graph_rows, strict=True):
            assert eager["key"] == graph["key"]
            for key in (
                "error_energy",
                "reference_energy",
                "data_error_energy",
                "data_reference_energy",
            ):
                if key in eager:
                    assert graph[key] == pytest.approx(eager[key], rel=2e-4, abs=1e-8)


def test_parallel_worker_failure_exits_with_undrained_task_queue(
    tmp_path: Path,
) -> None:
    """A worker exception must propagate even with thousands of pending chunks."""
    import os
    import subprocess
    import sys

    import aerial_lls

    helper = tmp_path / "failed_worker.py"
    helper.write_text("""
from pathlib import Path
from aerial_lls.chest_model.campaign import _parallel_jobs
from aerial_lls.chest_model.config import CampaignConfig

if __name__ == "__main__":
    config = CampaignConfig(families=("dmrs",), bs_rx=(4,), layers=(1,), drops=2000)
    group = config.groups()[0]
    jobs = [(group, i, i+1) for i in range(config.drops)]
    try:
        _parallel_jobs(("cpu", "cpu"), config, {"implementation_sha256": {}}, Path("."), jobs, None)
    except RuntimeError as error:
        if "source mismatch" not in str(error):
            raise
        print("worker error propagated", flush=True)
        raise SystemExit(7)
""")
    environment = dict(
        os.environ, PYTHONPATH=str(Path(aerial_lls.__file__).resolve().parent.parent)
    )
    completed = subprocess.run(
        [sys.executable, str(helper)],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert completed.returncode == 7, completed.stderr
    assert "worker error propagated" in completed.stdout
