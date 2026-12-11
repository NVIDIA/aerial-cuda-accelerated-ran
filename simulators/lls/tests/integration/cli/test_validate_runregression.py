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

"""Focused tests for the LLS validate_runregression port."""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import subprocess
import sys
import tomllib
from pathlib import Path

import h5py
import numpy as np
import pytest

from aerial_lls.fronthaul.compression import bfw_bfp_compress, oran_compress
from aerial_lls.test.validate_runregression import main
from aerial_lls.validation import compare_h5, compare_yaml, pusch_bler_report
from tests._paths import PROJECT_ROOT

ROOT = PROJECT_ROOT
VALIDATION_ROOT = ROOT / "src" / "aerial_lls" / "validation"


def _write_h5(path: Path, value: np.ndarray) -> None:
    with h5py.File(path, "w") as stream:
        stream.create_dataset("X_tf", data=value)


def _digest(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).view(np.uint8)).hexdigest()


def test_validation_uses_only_owned_or_approved_dependencies() -> None:
    approved = sys.stdlib_module_names | {
        "aerial_lls",
        "h5py",
        "numpy",
        "torch",
        "yaml",
    }
    for path in VALIDATION_ROOT.glob("*.py"):
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(
                    alias.name.split(".", 1)[0] in approved for alias in node.names
                )
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                assert node.module.split(".", 1)[0] in approved


def test_h5_comparator_preserves_exact_and_failure_contract(tmp_path: Path) -> None:
    reference = tmp_path / "reference.h5"
    candidate = tmp_path / "candidate.h5"
    values = np.arange(16, dtype=np.float32).reshape(4, 4)
    _write_h5(reference, values)
    _write_h5(candidate, values)
    stats, issues = compare_h5.compare_h5_files(reference, candidate)
    assert stats.failures == 0
    assert not issues

    changed = values.copy()
    changed[0, 0] = 100
    _write_h5(candidate, changed)
    stats, issues = compare_h5.compare_h5_files(reference, candidate)
    assert stats.failures == 1
    assert issues


def test_yaml_comparator_preserves_structural_and_numeric_contract(
    tmp_path: Path,
) -> None:
    reference = tmp_path / "reference.yaml"
    candidate = tmp_path / "candidate.yaml"
    reference.write_text("carrier:\n  mu: 1\n  gain: 1.0\n")
    candidate.write_text(reference.read_text())
    assert not compare_yaml.compare_yaml_files(reference, candidate)
    candidate.write_text("carrier:\n  mu: 2\n  gain: 1.0\n")
    assert compare_yaml.compare_yaml_files(reference, candidate)


def test_validate_runregression_exact_gentv_cli(tmp_path: Path) -> None:
    reference = tmp_path / "reference"
    candidate = tmp_path / "candidate"
    reference.mkdir()
    candidate.mkdir()
    name = "TVnr_7201_PUSCH_gNB_CUPHY_s0p0.h5"
    values = np.arange(12, dtype=np.float32).reshape(3, 4)
    _write_h5(reference / name, values)
    _write_h5(candidate / name, values)
    output = tmp_path / "validation.csv"
    markdown = tmp_path / "validation.md"

    result = main(
        [
            "--mode",
            "gentv",
            "--fidelity",
            "exact",
            "--reference",
            str(reference),
            "--candidate",
            str(candidate),
            "--workers",
            "1",
            "--output",
            str(output),
            "--markdown-output",
            str(markdown),
            "--no-progress",
        ]
    )
    assert result == 0
    with output.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows and rows[0]["status"] == "PASS"
    assert "Overall result: **PASS**" in markdown.read_text()


def test_validate_runregression_strict_dtype_flags_storage_type(
    tmp_path: Path,
) -> None:
    reference = tmp_path / "reference"
    candidate = tmp_path / "candidate"
    reference.mkdir()
    candidate.mkdir()
    name = "TVnr_DLMIX_12232_gNB_FAPI_s0.h5"
    for root, scalar_dtype, fields in (
        (reference, np.float64, (("a", "<u4"), ("b", "<u4"))),
        (candidate, np.int16, (("b", "<u4"), ("a", "<u4"))),
    ):
        with h5py.File(root / name, "w") as stream:
            stream["num_TRX_beamforming"] = np.asarray([[64]], dtype=scalar_dtype)
            pdu = np.zeros(1, dtype=list(fields))
            pdu["a"], pdu["b"] = 1, 2
            stream["PDU1"] = pdu

    def run(*extra: str) -> tuple[int, list[dict[str, str]]]:
        output = tmp_path / "validation.csv"
        result = main(
            [
                "--mode",
                "gentv",
                "--fidelity",
                "exact",
                "--reference",
                str(reference),
                "--candidate",
                str(candidate),
                "--workers",
                "2",
                "--output",
                str(output),
                "--no-progress",
                *extra,
            ]
        )
        with output.open(newline="") as stream:
            return result, list(csv.DictReader(stream))

    result, rows = run()
    assert result == 0 and rows[0]["status"] == "PASS"

    result, rows = run("--strict-dtype")
    assert result == 1 and rows[0]["status"] == "FAIL"
    assert rows[0]["failures"] == "1"
    assert "num_TRX_beamforming: dtype mismatch float64 != int16" in rows[0]["detail"]
    assert "PDU1" not in rows[0]["detail"]


def test_strict_dtype_requires_gentv_mode(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        main(
            [
                "--mode",
                "performance",
                "--fidelity",
                "exact",
                "--reference",
                str(tmp_path / "ref.txt"),
                "--candidate",
                str(tmp_path / "cand.txt"),
                "--output",
                str(tmp_path / "out.csv"),
                "--strict-dtype",
            ]
        )


def test_exact_validation_rejects_empty_tv_evidence(tmp_path: Path) -> None:
    reference, candidate = tmp_path / "reference", tmp_path / "candidate"
    reference.mkdir()
    candidate.mkdir()
    with pytest.raises(SystemExit) as error:
        main(
            [
                "--mode",
                "gentv",
                "--fidelity",
                "exact",
                "--reference",
                str(reference),
                "--candidate",
                str(candidate),
                "--workers",
                "1",
                "--output",
                str(tmp_path / "comparison.csv"),
                "--no-progress",
            ]
        )
    assert error.value.code != 0


def test_exact_performance_cli_rejects_summary_only_reports(tmp_path: Path) -> None:
    reference, candidate = tmp_path / "reference.txt", tmp_path / "candidate.txt"
    text = "Run performance simulation\nTest PUSCH BLER with AWGN channel:\nTotal TC = 10, PASS = 10, FAIL = 0\n"
    reference.write_text(text)
    candidate.write_text(text)
    assert (
        main(
            [
                "--mode",
                "performance",
                "--fidelity",
                "exact",
                "--reference",
                str(reference),
                "--candidate",
                str(candidate),
                "--output",
                str(tmp_path / "comparison.csv"),
            ]
        )
        == 1
    )


def test_performance_cli_requires_bler_companion_for_declared_calibration(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    reference, candidate = tmp_path / "reference", tmp_path / "candidate"
    text = (
        "Test PUSCH BLER with AWGN channel:\n"
        + "\n".join(
            f"{case} 1 FRC AWGN 4 0.0 0.0 0 0.0 80 0 0.000 20 0 0.000 0.000 0.000 1 0.0 0.1 0.2"
            for case in (7950, 7977, 7985, 7990)
        )
        + "\nTotal TC = 4, PASS = 4, FAIL = 0\n"
    )
    for root in (reference, candidate):
        root.mkdir()
        (root / "refPerf.txt").write_text(text)
    assert (
        main(
            [
                "--mode",
                "performance",
                "--fidelity",
                "exact",
                "--reference",
                str(reference),
                "--candidate",
                str(candidate),
                "--output",
                str(tmp_path / "comparison.csv"),
            ]
        )
        == 1
    )
    output = capsys.readouterr().out
    assert "Ordinary performance comparison: PASS" in output
    assert "missing reference report:" in output and "refPuschBler.txt" in output


def test_explicit_qualification_inventory_rejects_shared_missing_artifacts(
    tmp_path: Path,
) -> None:
    reference, candidate = tmp_path / "reference", tmp_path / "candidate"
    for root in (reference, candidate):
        root.mkdir()
        _write_h5(root / "TVnr_7201_PUSCH_gNB_CUPHY_s0p0.h5", np.arange(4))
    assert (
        main(
            [
                "--mode",
                "gentv",
                "--fidelity",
                "exact",
                "--acceptance-level",
                "1",
                "--reference",
                str(reference),
                "--candidate",
                str(candidate),
                "--output",
                str(tmp_path / "comparison.csv"),
                "--no-progress",
            ]
        )
        == 1
    )


def test_cli_name_and_lls_bler_backends_are_exposed() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert project["project"]["scripts"]["validate_runregression"] == (
        "aerial_lls.test.validate_runregression:main"
    )
    assert {"lls-exact", "lls-fast"} <= set(pusch_bler_report.CROSSING_LIMITS)


def test_bler_validator_preserves_authored_quarter_db_offsets() -> None:
    assert pusch_bler_report.SWEEPS[7977] == (-0.25, 0.0, 0.25)
    assert pusch_bler_report.REPORTED_SWEEPS[7977] == (-0.2, 0.0, 0.2)


def test_python_module_cli_invokes_main() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "aerial_lls.test.validate_runregression", "--help"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert "--reference REFERENCE" in result.stdout


def test_compression_projections_match_frozen_lls_outputs() -> None:
    rng = np.random.default_rng(7201)
    grid = (
        rng.standard_normal((24, 2, 2)) + 1j * rng.standard_normal((24, 2, 2))
    ) * 100
    downlink, fp16_downlink = oran_compress(grid, 0)
    uplink, fp16_uplink = oran_compress(grid, 1)
    assert [_digest(value) for value in downlink] == [
        "18f813fa6fc174672823577841e207afccc902b33a6f99a370d08c6396d31122",
        "579c9f6fc932747fd6a6eebb3c7e85a289fdaad2d8c97b74554b6e558a203b32",
    ]
    assert [_digest(value) for value in uplink] == [
        "d058ab662ad8d97968029a2b531ee79117e6976dfbaa036e2c2420d1f28f63a1",
        "3228042727a6d483d14ba9874ebf17d29a65c6dedc2941e1c276853190546111",
    ]
    assert (
        _digest(fp16_downlink)
        == _digest(fp16_uplink)
        == ("c702d1f946a17addca6ff409d2ca95a50473f64a6543e9eae4d4f5d754d10b87")
    )

    beam_weights = rng.standard_normal((4, 3, 2)) + 1j * rng.standard_normal((4, 3, 2))
    compressed = bfw_bfp_compress(
        beam_weights=beam_weights,
        width=9,
        beta=1024.0,
        receive_antennas=4,
        layers=3,
        prg_count=2,
    )
    assert compressed.shape == (10, 2, 3)
    assert _digest(compressed) == (
        "622b5686bb4f2377a9a26afcbef29cee932a4543cda9babf5caf8894f9d6e477"
    )


def test_validator_source_map_pins_lls_revision() -> None:
    source_map = (
        ROOT
        / "tests"
        / "fixtures"
        / "governance"
        / "validate_runregression_source_map.json"
    )
    value = json.loads(source_map.read_text())
    assert value["source_revision"] == "1a26deb20912426e54fdc8609f6808eabc72c711"
    assert value["cli_name"] == "validate_runregression"
    assert len(value["ported_files"]) == 9
