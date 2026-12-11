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

"""SRS reports retain explicit point identity without changing measurement policy."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from aerial_lls.validation.performance_report import compare, parse_report

_PREFIX = "8001 17 1 1 1 13 63 3 0 4 1 3 0 1"
_HEADER = "TC# rnti Nap nSym Nrep sym0 cfgIdx seqId bwIdx cmbSz cmbOffset cs SNR det SNRoffset snrErrDb toErrUs hestErrDb"


def _write_srs_report(path: Path, rows: list[str], *, header: bool = True) -> Path:
    lines = ["Test SRS detection:"]
    if header:
        lines.append(_HEADER)
    lines.extend(rows)
    lines.append(f"Total TC = {len(rows)}, PASS = {len(rows)}, FAIL = 0")
    path.write_text("\n".join(lines) + "\n")
    return path


def test_explicit_srs_sweep_preserves_distinct_points(tmp_path: Path) -> None:
    path = _write_srs_report(
        tmp_path / "sweep.txt",
        [_PREFIX + " 0.0 1.1 0.07 -4.8", _PREFIX + " 1.0 0.9 0.05 -6.0"],
    )
    group = parse_report(path)[0]
    assert set(group.rows) == {8001, (8001, "1.0")}
    assert group.rows[8001][-3:] == ("1.1", "0.07", "-4.8")
    assert compare(path, path) == []


def test_zero_offset_retains_current_single_point_comparison(tmp_path: Path) -> None:
    old = _write_srs_report(
        tmp_path / "current.txt", [_PREFIX + " 1.1 0.07 -4.8"], header=False
    )
    new = _write_srs_report(tmp_path / "explicit.txt", [_PREFIX + " 0.0 1.1 0.07 -4.8"])
    assert compare(old, new) == []
    assert parse_report(old)[0].rows == parse_report(new)[0].rows


@pytest.mark.parametrize("offsets", [("1", "1.0"), ("0", "-0.0")])
def test_numerically_duplicate_offsets_reject(
    tmp_path: Path, offsets: tuple[str, str]
) -> None:
    path = _write_srs_report(
        tmp_path / "duplicate.txt",
        [_PREFIX + f" {offset} 1.1 0.07 -4.8" for offset in offsets],
    )
    with pytest.raises(ValueError, match="duplicate case"):
        parse_report(path)


@pytest.mark.parametrize("offset", ["nan", "inf", "-inf", "not-an-offset"])
def test_invalid_offsets_reject(tmp_path: Path, offset: str) -> None:
    path = _write_srs_report(
        tmp_path / "invalid.txt", [_PREFIX + f" {offset} 1.1 0.07 -4.8"]
    )
    with pytest.raises(ValueError, match="finite|numeric"):
        parse_report(path)


@pytest.mark.parametrize("header", [False, True])
def test_explicit_headerless_and_headered_rows_match(
    tmp_path: Path, header: bool
) -> None:
    path = _write_srs_report(
        tmp_path / "point.txt", [_PREFIX + " 0.25 1.1 0.07 -4.8"], header=header
    )
    assert set(parse_report(path)[0].rows) == {(8001, "0.25")}


@pytest.mark.parametrize("change", ["missing", "changed-offset", "changed-detection"])
def test_sweep_point_comparison_remains_strict(tmp_path: Path, change: str) -> None:
    rows = [_PREFIX + " 0.0 1.1 0.07 -4.8", _PREFIX + " 1.0 0.9 0.05 -6.0"]
    reference = _write_srs_report(tmp_path / "reference.txt", rows)
    candidate_rows = rows.copy()
    if change == "missing":
        candidate_rows.pop()
    elif change == "changed-offset":
        candidate_rows[1] = _PREFIX + " 2.0 0.9 0.05 -6.0"
    else:
        candidate_rows[1] = _PREFIX.removesuffix("1") + "0 1.0 0.9 0.05 -6.0"
    candidate = _write_srs_report(tmp_path / "candidate.txt", candidate_rows)
    issues = compare(reference, candidate)
    if change == "changed-detection":
        assert any("SNRoffset 1.0" in issue for issue in issues)
    else:
        assert any(
            "missing cases" in issue and "(8001, '1.0')" in issue for issue in issues
        )
        if change == "changed-offset":
            assert any(
                "extra cases" in issue and "(8001, '2.0')" in issue for issue in issues
            )


def test_explicit_header_cannot_hide_truncated_point(tmp_path: Path) -> None:
    path = _write_srs_report(tmp_path / "truncated.txt", [_PREFIX + " 0.0 1.1 0.07"])
    with pytest.raises(ValueError, match="malformed|offset"):
        parse_report(path)


@pytest.mark.parametrize(
    ("header", "row"),
    [
        (_HEADER.replace(" SNRoffset", ""), _PREFIX + " 1.1 0.07 -4.8 999"),
        (_HEADER.replace("snrErrDb", "SNRoffset"), _PREFIX + " 0.0 1.1 0.07 -4.8"),
        (_HEADER.replace(" SNRoffset", ""), _PREFIX + " 0.0 1.1 0.07 -4.8"),
        (_HEADER.replace(" SNRoffset", " unexpected"), _PREFIX + " 0.0 1.1 0.07 -4.8"),
        (
            _HEADER.replace("det SNRoffset", "SNRoffset det"),
            _PREFIX + " 0.0 1.1 0.07 -4.8",
        ),
    ],
)
def test_present_srs_header_must_match_point_schema(
    tmp_path: Path, header: str, row: str
) -> None:
    path = _write_srs_report(tmp_path / "malformed-header.txt", [row])
    path.write_text(path.read_text().replace(_HEADER, header))
    with pytest.raises(ValueError, match="malformed SRS"):
        parse_report(path)


def test_current_header_retains_single_point_schema(tmp_path: Path) -> None:
    path = _write_srs_report(
        tmp_path / "current-header.txt", [_PREFIX + " 1.1 0.07 -4.8"]
    )
    path.write_text(
        path.read_text().replace(_HEADER, _HEADER.replace(" SNRoffset", ""))
    )
    assert set(parse_report(path)[0].rows) == {8001}


def test_sweep_summary_counts_points(tmp_path: Path) -> None:
    path = _write_srs_report(
        tmp_path / "wrong-total.txt",
        [_PREFIX + " 0.0 1.1 0.07 -4.8", _PREFIX + " 1.0 0.9 0.05 -6.0"],
    )
    path.write_text(
        path.read_text().replace("Total TC = 2, PASS = 2", "Total TC = 1, PASS = 1")
    )
    with pytest.raises(ValueError, match="summary total"):
        parse_report(path)


def test_supported_srs_cli_sweep_is_valid_report_evidence(tmp_path: Path) -> None:
    path = tmp_path / "cli-sweep.txt"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "aerial_lls.test.testPerformance_srs",
            "8001",
            "--frames",
            "1",
            "--snr-offset",
            "0",
            "1",
            "--workers",
            "1",
            "--device",
            "cpu",
            "--execution",
            "exact",
            "--precision",
            "fp64",
            "--noise-backend",
            "threefry",
            "--torch-threads",
            "1",
            "--output",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    header = next(
        line for line in path.read_text().splitlines() if line.startswith("TC#")
    )
    assert header.split() == _HEADER.split()
    group = parse_report(path)[0]
    assert set(group.rows) == {8001, (8001, "1.0")}
    assert group.rows[8001][-3:] == ("1.1", "0.07", "-4.8")
    assert group.rows[(8001, "1.0")][-3:] == ("0.9", "0.05", "-6.0")


def test_regression_srs_worker_and_header_form_a_parseable_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from aerial_lls.regression.runRegression import (
        _print_ordinary_performance_header,
        _run_ordinary_performance_case,
    )

    _print_ordinary_performance_header("srs", ("AWGN",))
    result, _, _ = _run_ordinary_performance_case(
        "srs",
        8001,
        dict(
            frames=1,
            channel="AWGN",
            device="cpu",
            fidelity="exact",
            precision="fp64",
            noise_backend="threefry",
            torch_threads=1,
        ),
    )
    assert result == 0
    path = tmp_path / "regression-srs.txt"
    path.write_text(capsys.readouterr().out + "Total TC = 1, PASS = 1, FAIL = 0\n")
    assert set(parse_report(path)[0].rows) == {8001}
