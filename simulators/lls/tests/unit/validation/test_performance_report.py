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

"""Unit tests for semantic runRegression performance comparison."""

from pathlib import Path

import pytest

from aerial_lls.validation.performance_report import (
    _approved_difference_reason,
    compare,
    parse_report,
)

_PUSCH_HEADER = "TC# Nframe FRC Chan rxAnt SNR SNRoffset CFO delay nCB errCB CBer nTB errTB TBer CSI1 CSI2 CFOerr delayErr SINRerr postEqErr"
_PUSCH_ROW = (
    "7001 1 FRC AWGN 4 -2.8 0.0 0 0.0 80 0 0.000 20 0 0.000 0.000 0.000 1 0.0 0.1 0.2"
)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "Run performance simulation\nTest PUSCH data detection performance:\nTotal TC = 10, PASS = 10, FAIL = 0\n",
    ],
)
def test_performance_comparison_rejects_empty_evidence(
    tmp_path: Path, text: str
) -> None:
    reference, candidate = tmp_path / "reference.txt", tmp_path / "candidate.txt"
    reference.write_text(text)
    candidate.write_text(text)
    with pytest.raises(ValueError, match="evidence|rows"):
        compare(reference, candidate)


@pytest.mark.parametrize(
    "row",
    [
        _PUSCH_ROW.rsplit(" ", 1)[0],
        _PUSCH_ROW.replace("80 0", "invalid 0"),
        _PUSCH_ROW.replace("80 0", "nan 0"),
        _PUSCH_ROW.replace("80 0", "80.5 0"),
        _PUSCH_ROW.replace("80 0", "80 -1"),
    ],
)
def test_performance_parser_rejects_malformed_numeric_rows(
    tmp_path: Path, row: str
) -> None:
    path = tmp_path / "report.txt"
    path.write_text(
        "Test PUSCH data detection performance:\n" + _PUSCH_HEADER + "\n" + row + "\n"
    )
    with pytest.raises(ValueError, match="row"):
        parse_report(path)


@pytest.mark.parametrize(
    "summary",
    [
        "Total TC = 2, PASS = 2, FAIL = 0",
        "Total TC = 1, PASS = 2, FAIL = 0",
        "Total TC = broken",
    ],
)
def test_performance_summary_requires_declared_case_evidence(
    tmp_path: Path, summary: str
) -> None:
    path = tmp_path / "report.txt"
    path.write_text(
        "Test PUSCH data detection performance:\n"
        + _PUSCH_HEADER
        + "\n"
        + _PUSCH_ROW
        + "\n"
        + summary
        + "\n"
    )
    with pytest.raises(ValueError, match="summary|total"):
        parse_report(path)


def test_performance_parser_preserves_sweeps_repeated_headings_and_diagnostics(
    tmp_path: Path,
) -> None:
    path = tmp_path / "report.txt"
    heading = "Test PUSCH data detection performance:\n"
    path.write_text(
        "Run performance simulation\n"
        + heading
        + _PUSCH_HEADER
        + "\n"
        + "\x00"
        + _PUSCH_ROW
        + " nan\n"
        + _PUSCH_ROW.replace("-2.8 0.0", "-1.8 1.0")
        + " nan\n"
        + "Diagnostic: selected estimator\nTotal TC = 1, PASS = 1, FAIL = 0\n"
        + heading
        + _PUSCH_HEADER
        + "\n"
        + _PUSCH_ROW.replace("7001", "7002")
        + "\n"
        + "Total TC = 1, PASS = 1, FAIL = 0\n"
    )
    groups = parse_report(path)
    assert len(groups) == 2
    assert set(groups[0].rows) == {(7001, "0.0"), (7001, "1.0")}
    assert set(groups[1].rows) == {(7002, "0.0")}
    path.write_text(_PUSCH_HEADER + "\n" + _PUSCH_ROW + "\n")
    assert set(parse_report(path)[0].rows) == {(7001, "0.0")}


def test_performance_cli_reports_malformed_evidence_without_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from aerial_lls.validation.performance_report import main

    report = tmp_path / "report.txt"
    report.write_text(
        "Test PUSCH data detection performance:\n"
        + _PUSCH_ROW
        + "\nTotal TC = broken\n"
    )
    assert main(["--reference", str(report), "--candidate", str(report)]) == 1
    assert "FAIL" in capsys.readouterr().out


def test_direct_report_header_detects_malformed_first_row(tmp_path: Path) -> None:
    path = tmp_path / "report.txt"
    path.write_text(
        _PUSCH_HEADER + "\n" + _PUSCH_ROW.rsplit(" ", 1)[0] + "\n" + _PUSCH_ROW + "\n"
    )
    with pytest.raises(ValueError, match="row"):
        parse_report(path)


@pytest.mark.parametrize(
    "malformed", ["7002 broken row", "7002 not-a-number " + " ".join(["bad"] * 19)]
)
@pytest.mark.parametrize(
    "header", [_PUSCH_HEADER, "Test PUSCH data detection performance:"]
)
def test_malformed_case_rows_cannot_hide_behind_a_valid_summary(
    tmp_path: Path,
    malformed: str,
    header: str,
) -> None:
    """Reject malformed case evidence even when surviving rows fit the summary."""
    path = tmp_path / "report.txt"
    path.write_text(
        header
        + "\n"
        + _PUSCH_ROW
        + "\n"
        + malformed
        + "\nTotal TC = 1, PASS = 1, FAIL = 0\n"
    )
    with pytest.raises(ValueError, match="row"):
        parse_report(path)


def test_direct_pucch_report_uses_authored_snr_offset_column(tmp_path: Path) -> None:
    path = tmp_path / "report.txt"
    header = "TC# Nframe mu PRB Chan rxAnt nSym SNR SNRoffset CFO delay total error Perr taErr snrErr"
    row = "6013 1 1 273 TDLC300 2 1 9.2 0.0 200 0.0 1000 1 0.0010 0.0 0.0"
    path.write_text(
        header + "\n" + row + "\n" + row.replace("9.2 0.0", "9.2 1.0") + "\n"
    )
    assert set(parse_report(path)[0].rows) == {(6013, "0.0"), (6013, "1.0")}


@pytest.mark.parametrize("case", ["7002x", "-7002", "7002.5", "missing"])
def test_performance_parser_rejects_malformed_case_identifiers(
    tmp_path: Path, case: str
) -> None:
    path = tmp_path / "report.txt"
    path.write_text(
        _PUSCH_HEADER
        + "\n"
        + _PUSCH_ROW
        + "\n"
        + _PUSCH_ROW.replace("7001", case)
        + "\n"
    )
    with pytest.raises(ValueError, match="row|case"):
        parse_report(path)


def test_headerless_report_rejects_truncated_first_numerical_row(
    tmp_path: Path,
) -> None:
    path = tmp_path / "report.txt"
    path.write_text(_PUSCH_ROW.rsplit(" ", 1)[0] + "\n" + _PUSCH_ROW + "\n")
    with pytest.raises(ValueError, match="row"):
        parse_report(path)


@pytest.mark.parametrize(
    "index,value",
    [(1, "nan"), (5, "inf"), (9, "80.0"), (11, "nan"), (14, "nan"), (14, "-0.01")],
)
def test_performance_parser_rejects_invalid_required_values(
    tmp_path: Path, index: int, value: str
) -> None:
    fields = _PUSCH_ROW.split()
    fields[index] = value
    path = tmp_path / "report.txt"
    path.write_text(_PUSCH_HEADER + "\n" + " ".join(fields) + "\n")
    with pytest.raises(ValueError, match="row"):
        parse_report(path)


def test_performance_parser_preserves_inactive_nan_and_numeric_diagnostics(
    tmp_path: Path,
) -> None:
    fields = _PUSCH_ROW.split()
    fields[0] = "7051"
    for index in (9, 10, 12, 13):
        fields[index] = "0"
    for index in (11, 14, 15, 16, 17, 18, 19, 20):
        fields[index] = "nan"
    fields[15] = "0.000"
    path = tmp_path / "report.txt"
    path.write_text(
        _PUSCH_HEADER
        + "\n"
        + " ".join(fields)
        + "\n1 workers active\n10000 workers active\n3.5 seconds elapsed\n3000 seconds elapsed\n1/10 tasks completed\n10% complete\n"
    )
    assert set(parse_report(path)[0].rows) == {(7051, "0.0")}


@pytest.mark.parametrize("rate", ["0.000", "nan"])
def test_ordinary_data_report_requires_observations(tmp_path: Path, rate: str) -> None:
    fields = _PUSCH_ROW.split()
    for index in (9, 10, 12, 13):
        fields[index] = "0"
    fields[11] = fields[14] = rate
    path = tmp_path / "report.txt"
    path.write_text(_PUSCH_HEADER + "\n" + " ".join(fields) + "\n")
    with pytest.raises(ValueError, match="observations|row"):
        parse_report(path)


@pytest.mark.parametrize(
    "case,index",
    [(7051, 15), (7053, 16), (7911, 17), (7911, 18), (7911, 19), (7911, 20)],
)
def test_zero_tb_cases_require_their_active_measurements(
    tmp_path: Path, case: int, index: int
) -> None:
    fields = _PUSCH_ROW.split()
    fields[0] = str(case)
    for counter in (9, 10, 12, 13):
        fields[counter] = "0"
    fields[11] = fields[14] = "nan"
    fields[index] = "nan"
    path = tmp_path / "report.txt"
    path.write_text(_PUSCH_HEADER + "\n" + " ".join(fields) + "\n")
    with pytest.raises(ValueError, match="row"):
        parse_report(path)


def test_measurement_report_keeps_zero_transport_block_semantics(
    tmp_path: Path,
) -> None:
    fields = _PUSCH_ROW.split()
    fields[0] = "7911"
    for counter in (9, 10, 12, 13):
        fields[counter] = "0"
    for rate in (11, 14, 15, 16):
        fields[rate] = "nan"
    path = tmp_path / "report.txt"
    path.write_text(_PUSCH_HEADER + "\n" + " ".join(fields) + "\n")
    assert set(parse_report(path)[0].rows) == {(7911, "0.0")}


@pytest.mark.parametrize(
    "family,row",
    [
        ("PDSCH", "3704 1 FRC AWGN 4 0.0 0.0 0 0.0 0 0 0.0 0 0 0.0"),
        ("PUCCH", "6013 1 1 273 TDLC300 2 1 9.2 0.0 200 0.0 0 0 0.0 0.0 0.0"),
        ("PRACH", "5001 1 0 0 0 0 0 2 273 AWGN 0 1 0.0 0.0 0 0 0"),
    ],
)
def test_other_detection_reports_require_observations(
    tmp_path: Path, family: str, row: str
) -> None:
    path = tmp_path / "report.txt"
    path.write_text(f"Test {family} performance:\n{row}\n")
    with pytest.raises(ValueError, match="observations|row"):
        parse_report(path)


def test_srs_missed_detection_remains_valid_evidence(tmp_path: Path) -> None:
    path = tmp_path / "report.txt"
    path.write_text(
        "Test SRS detection:\n8001 1 1 1 1 0 0 0 0 2 0 0 0.0 0 nan nan nan\n"
    )
    assert set(parse_report(path)[0].rows) == {8001}


@pytest.mark.parametrize("diagnostics", ["0.0 0.0 0.0", "nan nan nan"])
def test_headerless_srs_rows_use_the_srs_schema(
    tmp_path: Path, diagnostics: str
) -> None:
    """Numeric comb sizes identify SRS rows without inventing an SNRoffset key."""
    path = tmp_path / "report.txt"
    path.write_text(f"8001 1 1 1 1 0 0 0 0 2 0 0 0.0 0 {diagnostics}\n")
    groups = parse_report(path)
    assert len(groups) == 1
    assert groups[0].heading == "Test SRS data detection performance:"
    assert set(groups[0].rows) == {8001}


def test_headerless_prach_rows_keep_the_prach_schema(tmp_path: Path) -> None:
    """The textual channel column keeps a same-width PRACH row distinct."""
    path = tmp_path / "report.txt"
    path.write_text("5001 1 0 0 0 0 0 2 273 AWGN 0 1 0.0 0.0 100 0 0\n")
    groups = parse_report(path)
    assert len(groups) == 1
    assert groups[0].heading == "Test PRACH data detection performance:"
    assert set(groups[0].rows) == {(5001, "0")}


def _pucch_row(errors: int, rate: str) -> tuple[str, ...]:
    return (
        "6013",
        "1",
        "1",
        "273",
        "TDLC300-100-Low",
        "2",
        "1",
        "9.2",
        "0.0",
        "200",
        "0.0",
        "1000",
        str(errors),
        rate,
    )


def test_pucch_deterministic_count_difference_is_not_approved() -> None:
    assert (
        _approved_difference_reason(
            heading="Test PUCCH format-0 ACK false detection with UCI multiplexing:",
            case=6013,
            expected=_pucch_row(1, "0.0010"),
            actual=_pucch_row(7, "0.0070"),
        )
        is None
    )


def test_pucch_threshold_regression_is_not_approved() -> None:
    assert (
        _approved_difference_reason(
            heading="Test PUCCH format-0 ACK false detection with UCI multiplexing:",
            case=6013,
            expected=_pucch_row(1, "0.0010"),
            actual=_pucch_row(20, "0.0200"),
        )
        is None
    )


def _mmimo_row(
    cb_errors: int, cb_rate: str, tb_errors: int = 9, *, case: int = 7702
) -> tuple[str, ...]:
    return (
        str(case),
        "1",
        "G-FR1-A4-28",
        "AWGN",
        "4",
        "-3.2",
        "0.0",
        "0",
        "0.0",
        "440",
        str(cb_errors),
        cb_rate,
        "20",
        str(tb_errors),
        f"{tb_errors / 20:.3f}",
        "0.000",
        "0.000",
    )


def test_mmimo_two_code_block_decoder_boundary_is_approved() -> None:
    reason = _approved_difference_reason(
        heading="Test mMIMO SRS/BFW/PUSCH performance:",
        case=7702,
        expected=_mmimo_row(12, "0.027"),
        actual=_mmimo_row(10, "0.023"),
    )
    assert reason == "measured mMIMO decoder edge within two-CB boundary"


def test_mmimo_cb_difference_is_approved_when_tb_outcome_matches() -> None:
    assert (
        _approved_difference_reason(
            heading="Test mMIMO SRS/BFW/PUSCH performance:",
            case=7704,
            expected=_mmimo_row(12, "0.027", case=7704),
            actual=_mmimo_row(25, "0.057", case=7704),
        )
        == "CB difference accepted because TB outcomes match"
    )


def test_pdsch_cb_difference_is_approved_when_tb_outcome_matches() -> None:
    expected = (
        "3704",
        "1",
        "FRC",
        "CHANNEL",
        "4",
        "0.0",
        "0.0",
        "0",
        "0.0",
        "480",
        "9",
        "0.019",
        "20",
        "6",
        "0.300",
    )
    actual = expected[:10] + ("37", "0.077") + expected[12:]
    assert (
        _approved_difference_reason(
            heading="Test mMIMO SRS/BFW/PDSCH performance:",
            case=3704,
            expected=expected,
            actual=actual,
        )
        == "CB difference accepted because TB outcomes match"
    )


def test_mmimo_transport_block_difference_is_not_approved() -> None:
    assert (
        _approved_difference_reason(
            heading="Test mMIMO SRS/BFW/PUSCH performance:",
            case=7702,
            expected=_mmimo_row(12, "0.027"),
            actual=_mmimo_row(10, "0.023", tb_errors=10),
        )
        is None
    )


@pytest.mark.parametrize(
    ("heading", "case", "expected", "actual"),
    (
        (
            "Test mMIMO SRS/BFW/PUSCH performance:",
            7702,
            ("440", "12", "0.027", "20", "9", "0.450", "0.000", "0.000"),
            ("440", "7", "0.016", "20", "7", "0.350", "0.000", "0.000"),
        ),
        (
            "Test mMIMO SRS/BFW/PUSCH performance:",
            7704,
            ("440", "221", "0.502", "20", "11", "0.550", "0.000", "0.000"),
            ("440", "182", "0.414", "20", "13", "0.650", "0.000", "0.000"),
        ),
        (
            "Test mMIMO SRS/BFW/PUSCH performance:",
            7718,
            ("440", "13", "0.030", "40", "13", "0.325", "0.000", "0.000"),
            ("440", "16", "0.036", "40", "14", "0.350", "0.000", "0.000"),
        ),
        (
            "Test mMIMO SRS/BFW/PDSCH performance:",
            3702,
            ("480", "9", "0.019", "20", "6", "0.300"),
            ("480", "8", "0.017", "20", "8", "0.400"),
        ),
        (
            "Test mMIMO SRS/BFW/PDSCH performance:",
            3702,
            ("480", "9", "0.019", "20", "6", "0.300"),
            ("480", "7", "0.015", "20", "7", "0.350"),
        ),
        (
            "Test mMIMO SRS/BFW/PDSCH performance:",
            3720,
            ("480", "0", "0.000", "40", "0", "0.000"),
            ("480", "4", "0.008", "40", "4", "0.100"),
        ),
    ),
)
def test_measured_fast_mmimo_outcomes_are_approved(
    heading: str,
    case: int,
    expected: tuple[str, ...],
    actual: tuple[str, ...],
) -> None:
    prefix = (str(case), "1", "FRC", "CHANNEL", "4", "0.0", "0.0", "0", "0.0")
    assert (
        _approved_difference_reason(
            heading=heading,
            case=case,
            expected=prefix + expected,
            actual=prefix + actual,
        )
        == "approved LLS fast mMIMO statistical outcome"
    )


def test_distinct_lls_fast_mmimo_outcomes_are_approved() -> None:
    prefix = ("3702", "1", "FRC", "CHANNEL", "4", "-4.6", "0.0", "0", "0.0")
    assert (
        _approved_difference_reason(
            heading="Test mMIMO SRS/BFW/PDSCH performance:",
            case=3702,
            expected=prefix + ("480", "8", "0.017", "20", "8", "0.400"),
            actual=prefix + ("480", "7", "0.015", "20", "7", "0.350"),
        )
        == "approved LLS fast mMIMO statistical outcome"
    )


def test_fast_mmimo_approval_rejects_unmeasured_outcome() -> None:
    prefix = ("3720", "1", "FRC", "CHANNEL", "4", "0.0", "0.0", "0", "0.0")
    assert (
        _approved_difference_reason(
            heading="Test mMIMO SRS/BFW/PDSCH performance:",
            case=3720,
            expected=prefix + ("480", "0", "0.000", "40", "0", "0.000"),
            actual=prefix + ("480", "5", "0.010", "40", "5", "0.125"),
        )
        is None
    )
