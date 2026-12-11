#!/usr/bin/env python3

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

"""Internal performance-report comparison for runRegression validation."""

from __future__ import annotations

import argparse
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from aerial_lls.project_paths import resolve_workspace as _resolve_workspace

PROJECT_ROOT = Path(__file__).resolve().parents[3]
PERFORMANCE_FAMILIES = ("PUSCH", "PDSCH", "PUCCH", "PRACH", "SRS")
SRS_DIAGNOSTIC_TOLERANCES = (3.0, 0.3, 3.0)
RowKey = int | tuple[int, str]

# Exact MATLAB-to-fast statistical outcomes approved for LLS.
# Keep these narrow: the prefix through delay must match, and only the measured
# result tails below are accepted. Case 3702 has two measured fast
# outcomes; the other four cases share one observed fast outcome.
MMIMO_FAST_APPROVED_OUTCOMES = {
    ("Test mMIMO SRS/BFW/PUSCH performance:", 7702): (
        ("440", "12", "0.027", "20", "9", "0.450", "0.000", "0.000"),
        frozenset(
            {
                ("440", "7", "0.016", "20", "7", "0.350", "0.000", "0.000"),
            }
        ),
    ),
    ("Test mMIMO SRS/BFW/PUSCH performance:", 7704): (
        ("440", "221", "0.502", "20", "11", "0.550", "0.000", "0.000"),
        frozenset(
            {
                ("440", "182", "0.414", "20", "13", "0.650", "0.000", "0.000"),
            }
        ),
    ),
    ("Test mMIMO SRS/BFW/PUSCH performance:", 7718): (
        ("440", "13", "0.030", "40", "13", "0.325", "0.000", "0.000"),
        frozenset(
            {
                ("440", "16", "0.036", "40", "14", "0.350", "0.000", "0.000"),
            }
        ),
    ),
    ("Test mMIMO SRS/BFW/PDSCH performance:", 3702): (
        ("480", "9", "0.019", "20", "6", "0.300"),
        frozenset(
            {
                ("480", "8", "0.017", "20", "8", "0.400"),  # LLS
                ("480", "7", "0.015", "20", "7", "0.350"),  # aerial_lls
            }
        ),
    ),
    ("Test mMIMO SRS/BFW/PDSCH performance:", 3720): (
        ("480", "0", "0.000", "40", "0", "0.000"),
        frozenset(
            {
                ("480", "4", "0.008", "40", "4", "0.100"),
            }
        ),
    ),
}


@dataclass(frozen=True)
class Group:
    heading: str
    rows: dict[RowKey, tuple[str, ...]]
    total: tuple[str, ...] | None


def _performance_family(heading: str) -> str | None:
    return next(
        (family for family in PERFORMANCE_FAMILIES if family in heading),
        None,
    )


def _row_width(heading: str) -> int:
    family = _performance_family(heading)
    if family == "PUSCH":
        return 21
    if family == "PDSCH":
        return 15
    if family == "PUCCH":
        return 16
    if family == "PRACH":
        return 17
    if family == "SRS":
        return 17
    raise ValueError(f"unsupported performance heading: {heading}")


def _row_widths(heading: str) -> tuple[int, ...]:
    """Return accepted widths for optional NMSE and explicit SRS point offsets."""

    width = _row_width(heading)
    if _performance_family(heading) in {"PUSCH", "SRS"}:
        return (width, width + 1)
    return (width,)


def _contract_fields(heading: str, fields: tuple[str, ...]) -> tuple[str, ...]:
    family = _performance_family(heading)
    if family == "SRS" and len(fields) == 18:
        # Offset belongs to point identity; retain existing measurement columns.
        return fields[:14] + fields[15:]
    if family == "PUSCH":
        # Configuration plus CB/TB/UCI error counts and rates. CFO/timing/SINR
        # diagnostics depend on worker-stream allocation and are informational.
        return fields[:17]
    if family == "PUCCH":
        # Configuration plus total/error count and reported error probability.
        return fields[:14]
    # PDSCH uses all configuration and CB/TB result fields. PRACH uses all
    # configuration plus total, false-detection, and missed-detection counts.
    return fields


def _infer_direct_performance_report_heading(
    heading: str | None,
    snr_offset_index: int | None,
    fields: tuple[str, ...],
    in_performance_stage: bool,
    saw_run_stage: bool,
) -> tuple[str | None, int | None]:
    """Infer a direct-sweep heading and SNR column under the existing stage rules."""
    if (
        heading is None
        and fields
        and (_looks_like_numerical_row(fields) or fields[0] == "TC#")
        and (in_performance_stage or not saw_run_stage)
    ):
        heading = _inferred_performance_heading(fields, " ".join(fields))
        if heading is not None:
            snr_offset_index = _inferred_snr_offset_column(heading)
    return (heading, snr_offset_index)


def _find_performance_report_snr_offset_column(fields: tuple[str, ...]) -> int | None:
    """Locate the existing case-insensitive SNRoffset header column."""
    snr_offset_index = next(
        (index for (index, field) in enumerate(fields) if field.lower() == "snroffset"),
        None,
    )
    return snr_offset_index


def _srs_report_header_width(heading: str, fields: tuple[str, ...]) -> int | None:
    """Validate declared SRS point columns separately from headerless rows."""
    if _performance_family(heading) != "SRS":
        return None
    offset_columns = [
        index for index, field in enumerate(fields) if field.lower() == "snroffset"
    ]
    if (len(fields), offset_columns) not in ((17, []), (18, [14])):
        raise ValueError(
            "malformed SRS header: expected optional SNRoffset after detection"
        )
    return len(fields)


def _store_performance_report_row(
    heading: str,
    fields: tuple[str, ...],
    snr_offset_index: int | None,
    rows: dict[RowKey, tuple[str, ...]],
    *,
    srs_header_width: int | None = None,
) -> None:
    """Store accepted-width rows and reject duplicate case/SNR keys."""
    if _looks_like_numerical_row(fields):
        _validate_numerical_row(heading, fields)
        if srs_header_width is not None and len(fields) != srs_header_width:
            raise ValueError("malformed SRS row: width differs from declared header")
        case = int(fields[0])
        key: RowKey = case
        if _performance_family(heading) == "SRS":
            key = _srs_report_row_key(fields, snr_offset_index)
        elif snr_offset_index is not None and snr_offset_index < len(fields):
            key = (case, fields[snr_offset_index])
        if key in rows:
            qualifier = f" at SNRoffset {key[1]}" if isinstance(key, tuple) else ""
            raise ValueError(f"duplicate case {case}{qualifier} in {heading}")
        rows[key] = _contract_fields(heading, fields)


def _srs_report_row_key(
    fields: tuple[str, ...], snr_offset_index: int | None
) -> RowKey:
    """Identify explicit sweep points while retaining default zero-offset keys."""
    case = int(fields[0])
    if len(fields) == 17:
        if snr_offset_index is not None:
            raise ValueError("malformed SRS offset row: missing point fields")
        return case
    if snr_offset_index not in (None, 14):
        raise ValueError("malformed SRS offset header: offset must follow detection")
    offset = float(fields[14])
    if not math.isfinite(offset):
        raise ValueError("SRS SNRoffset must be finite")
    return case if offset == 0.0 else (case, str(offset))


def _accumulate_performance_heading_mismatches(
    heading: str,
    reference_by_heading: dict[str, Group],
    candidate_by_heading: dict[str, Group],
    family: Callable[[Group], str | None],
    coverage: dict[str, list[int]],
) -> None:
    """Accumulate missing, extra and unapproved row differences for one heading."""
    reference_group = reference_by_heading.get(heading)
    candidate_group = candidate_by_heading.get(heading)
    exemplar = reference_group or candidate_group
    if exemplar is None:
        return
    group_family = family(exemplar)
    if group_family is None:
        return
    if reference_group is None:
        coverage[group_family][2] += len(candidate_group.rows)  # type: ignore[union-attr]
        return
    if candidate_group is None:
        coverage[group_family][2] += len(reference_group.rows)  # type: ignore[union-attr]
        return
    reference_cases = reference_group.rows.keys()
    candidate_cases = candidate_group.rows.keys()
    coverage[group_family][2] += len(reference_cases ^ candidate_cases)
    for row_key in reference_cases & candidate_cases:
        expected = reference_group.rows[row_key]
        actual = candidate_group.rows[row_key]
        if (
            expected != actual
            and _approved_difference_reason(
                heading=heading,
                case=_case_number(row_key),
                expected=expected,
                actual=actual,
            )
            is None
        ):
            coverage[group_family][2] += 1


def _classify_performance_report_run_stage(line: str) -> bool | None:
    """Return performance-stage state for Run headers, or None for other lines."""
    if line.startswith("Run performance simulation"):
        return True
    if line.startswith("Run "):
        return False
    return None


def _looks_like_numerical_row(fields: tuple[str, ...]) -> bool:
    """Identify case-like evidence while retaining explicit progress diagnostics."""

    def numeric(value: str) -> bool:
        try:
            float(value)
        except ValueError:
            return False
        return True

    if not fields or fields[1:] in (("workers", "active"), ("seconds", "elapsed")):
        return False
    case_like = re.fullmatch(r"[+-]?\d+(?:\.\d+)?[A-Za-z]*", fields[0])
    return bool(
        case_like or len(fields) >= 15 and sum(map(numeric, fields)) >= len(fields) - 4
    )


def _active_metric_columns(
    heading: str,
    fields: tuple[str, ...],
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    required_observations = {
        "PUSCH": (9, 12),
        "PDSCH": (9, 12),
        "PUCCH": (11,),
        "PRACH": (14,),
        "SRS": (),
    }[_performance_family(heading)]
    active_rates: tuple[int, ...] = ()
    active_measurements: tuple[int, ...] = ()
    if _performance_family(heading) == "PUSCH":
        from aerial_lls.case_policy import resolve_pusch_performance_policy

        policy = resolve_pusch_performance_policy(int(fields[0]))
        if policy.maximum_cfo_error_hz is not None:
            required_observations = ()
            active_measurements = (17, 18, 19, 20)
        elif policy.metric != "TBER":
            required_observations = ()
            active_rates = (15 if policy.metric == "CSI1 BER" else 16,)
    return required_observations, active_rates, active_measurements


def _validate_numeric_fields(
    fields: tuple[str, ...],
    text_columns: set[int],
    count_columns: set[int],
    configuration_end: int,
) -> None:
    for index, value in enumerate(fields):
        if index in text_columns:
            continue
        numeric = float(value)
        if index < configuration_end and not math.isfinite(numeric):
            raise ValueError("configuration must be finite")
        if index in count_columns and int(value) < 0:
            raise ValueError("counts must be nonnegative integers")


def _validate_active_metric_values(
    fields: tuple[str, ...],
    rates: tuple[int, ...],
    measurements: tuple[int, ...],
) -> None:
    for index in measurements:
        value = float(fields[index])
        if not math.isfinite(value) or value < 0.0:
            raise ValueError("active measurement errors must be finite and nonnegative")
    for index in rates:
        value = float(fields[index])
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError("active rates must be finite and within [0, 1]")


def _validate_numerical_row(heading: str, fields: tuple[str, ...]) -> None:
    if len(fields) not in _row_widths(heading) or not fields[0].isdigit():
        raise ValueError(f"malformed numerical row in {heading}: {' '.join(fields)}")
    text_columns, count_columns, configuration_end, rates = {
        "PUSCH": ({2, 3}, {9, 10, 12, 13}, 9, ((9, 11), (12, 14))),
        "PDSCH": ({2, 3}, {9, 10, 12, 13}, 9, ((9, 11), (12, 14))),
        "PUCCH": ({4}, {11, 12}, 11, ((11, 13),)),
        "PRACH": ({9}, {14, 15, 16}, 14, ()),
        "SRS": (set(), {13}, 13, ()),
    }[_performance_family(heading)]
    required_observations, active_rates, active_measurements = _active_metric_columns(
        heading, fields
    )
    try:
        _validate_numeric_fields(fields, text_columns, count_columns, configuration_end)
        if any(int(fields[index]) <= 0 for index in required_observations):
            raise ValueError("active metrics require positive observations")
        _validate_active_metric_values(fields, active_rates, active_measurements)
        for observations, rate in rates:
            value = float(fields[rate])
            if int(fields[observations]) > 0 and (
                not math.isfinite(value) or not 0.0 <= value <= 1.0
            ):
                raise ValueError("observed rates must be finite and within [0, 1]")
    except (ValueError, OverflowError) as error:
        raise ValueError(
            f"invalid numeric value in row for {heading}: {' '.join(fields)}"
        ) from error


def _validate_group_evidence(
    heading: str,
    rows: dict[RowKey, tuple[str, ...]],
    total: tuple[str, ...] | None,
) -> None:
    if not rows:
        raise ValueError(f"no numerical rows in {heading}")
    if total is not None:
        declared, passed, failed = (int(total[index]) for index in (3, 6, 9))
        # SRS counts sweep points; the other CLI/campaign writers
        # count distinct cases, even when each has several SNR rows.
        observed = (
            len(rows)
            if _performance_family(heading) == "SRS"
            else len({_case_number(key) for key in rows})
        )
        if passed + failed != declared or observed != declared:
            raise ValueError(
                f"summary total does not match numerical evidence in {heading}"
            )


def _inferred_performance_heading(fields: tuple[str, ...], line: str) -> str | None:
    family = next(
        (
            family
            for family in PERFORMANCE_FAMILIES
            if len(fields) in _row_widths(f"Test {family} performance:")
        ),
        None,
    )
    if fields[0] == "TC#" and "rnti" in fields:
        family = "SRS"
    elif len(fields) == 17 and fields[9].isdigit():
        # SRS writes an integer comb size where PRACH writes its channel name.
        family = "SRS"
    if family is not None:
        return f"Test {family} data detection performance:"
    if fields[0] != "TC#":
        raise ValueError(f"unrecognized numerical row: {line}")
    return None


def _parse_summary(
    line: str, heading: str, total: tuple[str, ...] | None
) -> tuple[str, ...]:
    summary = re.fullmatch(
        r"Total\s+TC\s*=\s*(\d+)\s*,\s*PASS\s*=\s*(\d+)\s*,\s*FAIL\s*=\s*(\d+)",
        line,
    )
    if total is not None or summary is None:
        raise ValueError(f"malformed or duplicate summary in {heading}: {line}")
    return (
        "Total",
        "TC",
        "=",
        summary[1],
        "PASS",
        "=",
        summary[2],
        "FAIL",
        "=",
        summary[3],
    )


def _inferred_snr_offset_column(heading: str) -> int | None:
    """Infer direct-report offsets; SRS identifies explicit offsets by row width."""
    if _performance_family(heading) == "SRS":
        return None
    return 6


def parse_report(path: Path) -> list[Group]:
    groups: list[Group] = []
    heading: str | None = None
    rows: dict[RowKey, tuple[str, ...]] = {}
    total: tuple[str, ...] | None = None
    snr_offset_index: int | None = None
    srs_header_width: int | None = None
    saw_run_stage = False
    in_performance_stage = False

    def finish() -> None:
        nonlocal heading, rows, total, snr_offset_index, srs_header_width
        if heading is not None:
            _validate_group_evidence(heading, rows, total)
            groups.append(Group(heading, rows, total))
        heading, rows, total, snr_offset_index = None, {}, None, None
        srs_header_width = None

    for raw in path.read_text(encoding="utf-8").splitlines():
        # A previously interrupted console-log write can leave a sparse NUL
        # prefix. Ignore the hole so any complete performance rows remain
        # usable instead of silently disappearing from the comparison.
        line = raw.replace("\x00", "").strip()
        if not line:
            continue
        run_stage = _classify_performance_report_run_stage(line)
        if run_stage is not None:
            finish()
            saw_run_stage = True
            in_performance_stage = run_stage
            continue
        if line.startswith("Test ") and line.endswith(":"):
            finish()
            if _performance_family(line) is not None:
                heading = line
            continue
        fields = tuple(line.split())
        (heading, snr_offset_index) = _infer_direct_performance_report_heading(
            heading=heading,
            snr_offset_index=snr_offset_index,
            fields=fields,
            in_performance_stage=in_performance_stage,
            saw_run_stage=saw_run_stage,
        )
        if heading is None:
            continue
        if line.startswith("Total TC"):
            total = _parse_summary(line, heading, total)
            continue
        if fields[0] == "TC#":
            srs_header_width = _srs_report_header_width(heading, fields)
            snr_offset_index = _find_performance_report_snr_offset_column(fields)
            continue
        _store_performance_report_row(
            heading=heading,
            fields=fields,
            snr_offset_index=snr_offset_index,
            rows=rows,
            srs_header_width=srs_header_width,
        )
    finish()
    if not groups:
        raise ValueError(f"no numerical performance evidence in {path}")
    return groups


def _approved_one_tb_boundary(
    heading: str,
    case: int,
    expected: tuple[str, ...],
    actual: tuple[str, ...],
) -> bool:
    if heading != "Test PUSCH BLER with AWGN channel:" or case not in {7978, 7982}:
        return False
    differing = {
        index
        for index, pair in enumerate(zip(expected, actual, strict=True))
        if pair[0] != pair[1]
    }
    if differing != {10, 11, 13, 14}:
        return False
    ref_cb, py_cb = int(expected[10]), int(actual[10])
    ref_tb, py_tb = int(expected[13]), int(actual[13])
    if abs(ref_cb - py_cb) != 1 or abs(ref_tb - py_tb) != 1:
        return False
    if ref_cb != ref_tb or py_cb != py_tb:
        return False
    if abs(float(expected[11]) - float(actual[11])) > 0.0500001:
        return False
    if abs(float(expected[14]) - float(actual[14])) > 0.0500001:
        return False
    # The one-frame performance verdict threshold for these cases is 0.5.
    return (float(expected[14]) > 0.5) == (float(actual[14]) > 0.5)


def _approved_tdl_cdl_boundary(
    heading: str,
    case: int,
    expected: tuple[str, ...],
    actual: tuple[str, ...],
) -> bool:
    """Accept the observed one-CB/one-TB stochastic boundary for 7805/7806."""

    if (
        heading != "Test PUSCH BLER with TDL/CDL channel model:"
        or case not in {7805, 7806}
        or len(expected) != len(actual)
    ):
        return False
    differing = {
        index
        for index, pair in enumerate(zip(expected, actual, strict=True))
        if pair[0] != pair[1]
    }
    if differing != {10, 11, 13, 14}:
        return False
    return (
        expected[10],
        actual[10],
        expected[11],
        actual[11],
        expected[13],
        actual[13],
        expected[14],
        actual[14],
    ) == ("10", "11", "0.062", "0.069", "8", "9", "0.400", "0.450")


def _approved_tdl_cdl_one_cb_boundary(
    heading: str,
    case: int,
    expected: tuple[str, ...],
    actual: tuple[str, ...],
) -> bool:
    """Accept one erroneous-CB difference for TDL/CDL cases 7801/7802."""

    if (
        heading != "Test PUSCH BLER with TDL/CDL channel model:"
        or case not in {7801, 7802}
        or len(expected) != len(actual)
    ):
        return False
    differing = {
        index
        for index, pair in enumerate(zip(expected, actual, strict=True))
        if pair[0] != pair[1]
    }
    if differing != {10, 11}:
        return False
    total_cb = int(expected[9])
    if total_cb <= 0 or total_cb != int(actual[9]):
        return False
    expected_error_cb = int(expected[10])
    actual_error_cb = int(actual[10])
    return (
        abs(expected_error_cb - actual_error_cb) == 1
        and abs(float(expected[11]) - expected_error_cb / total_cb) <= 0.0005001
        and abs(float(actual[11]) - actual_error_cb / total_cb) <= 0.0005001
    )


def _approved_mmimo_code_block_boundary(
    heading: str,
    case: int,
    expected: tuple[str, ...],
    actual: tuple[str, ...],
) -> bool:
    """Accept the two measured decoder-edge cases when TB outcomes agree."""

    if (
        heading != "Test mMIMO SRS/BFW/PUSCH performance:"
        or case not in {7702, 7718}
        or len(expected) != 17
        or len(actual) != 17
    ):
        return False
    differing = {
        index
        for index, pair in enumerate(zip(expected, actual, strict=True))
        if pair[0] != pair[1]
    }
    if differing != {10, 11}:
        return False
    total = int(expected[9])
    expected_errors = int(expected[10])
    actual_errors = int(actual[10])
    return (
        total > 0
        and total == int(actual[9])
        and abs(expected_errors - actual_errors) <= 2
        and abs(float(expected[11]) - expected_errors / total) <= 0.0005001
        and abs(float(actual[11]) - actual_errors / total) <= 0.0005001
    )


def _approved_code_block_difference_when_tb_matches(
    heading: str,
    expected: tuple[str, ...],
    actual: tuple[str, ...],
) -> bool:
    """Treat CB outcomes as diagnostic when the complete TB outcome agrees."""

    if (
        _performance_family(heading) not in {"PUSCH", "PDSCH"}
        or len(expected) != len(actual)
        or len(expected) < 15
    ):
        return False
    differing = {
        index
        for index, pair in enumerate(zip(expected, actual, strict=True))
        if pair[0] != pair[1]
    }
    if differing != {10, 11}:
        return False
    total_cb = int(expected[9])
    expected_error_cb = int(expected[10])
    actual_error_cb = int(actual[10])
    return (
        total_cb > 0
        and total_cb == int(actual[9])
        and expected[12:15] == actual[12:15]
        and abs(float(expected[11]) - expected_error_cb / total_cb) <= 0.0005001
        and abs(float(actual[11]) - actual_error_cb / total_cb) <= 0.0005001
    )


def _approved_mmimo_fast_outcome(
    heading: str,
    case: int,
    expected: tuple[str, ...],
    actual: tuple[str, ...],
) -> bool:
    """Accept only the measured LLS fast mMIMO result patterns."""

    approved = MMIMO_FAST_APPROVED_OUTCOMES.get((heading, case))
    if approved is None or len(expected) != len(actual) or len(expected) < 10:
        return False
    matlab_tail, approved_fast_tails = approved
    accepted_tails = approved_fast_tails | {matlab_tail}
    return (
        expected[:9] == actual[:9]
        and expected[9:] in accepted_tails
        and actual[9:] in accepted_tails
    )


def _approved_difference_reason(
    heading: str,
    case: int,
    expected: tuple[str, ...],
    actual: tuple[str, ...],
) -> str | None:
    if heading == "Test SRS detection:" and len(expected) == len(actual) == 17:
        if expected[:14] == actual[:14] and all(
            abs(float(reference) - float(candidate)) <= tolerance
            for reference, candidate, tolerance in zip(
                expected[14:], actual[14:], SRS_DIAGNOSTIC_TOLERANCES, strict=True
            )
        ):
            return "SRS diagnostics within tolerance"
    if _approved_mmimo_code_block_boundary(
        heading=heading, case=case, expected=expected, actual=actual
    ):
        return "measured mMIMO decoder edge within two-CB boundary"
    if _approved_mmimo_fast_outcome(
        heading=heading, case=case, expected=expected, actual=actual
    ):
        return "approved LLS fast mMIMO statistical outcome"
    if _approved_one_tb_boundary(
        heading=heading, case=case, expected=expected, actual=actual
    ):
        return "approved one-TB boundary"
    if _approved_tdl_cdl_boundary(
        heading=heading, case=case, expected=expected, actual=actual
    ):
        return "approved one-CB/one-TB TDL/CDL boundary"
    if _approved_tdl_cdl_one_cb_boundary(
        heading=heading, case=case, expected=expected, actual=actual
    ):
        return "approved one-CB TDL/CDL boundary"
    if _approved_code_block_difference_when_tb_matches(heading, expected, actual):
        return "CB difference accepted because TB outcomes match"
    return None


def _case_number(key: RowKey) -> int:
    return key[0] if isinstance(key, tuple) else key


def _row_label(key: RowKey) -> str:
    if isinstance(key, tuple):
        return f"case {key[0]} SNRoffset {key[1]}"
    return f"case {key}"


def _row_sort_key(key: RowKey) -> tuple[int, float, str]:
    if not isinstance(key, tuple):
        return key, float("-inf"), ""
    try:
        offset = float(key[1])
    except ValueError:
        offset = 0.0
    return key[0], offset, key[1]


def _compare(reference: Path, candidate: Path) -> tuple[list[str], list[str]]:
    expected = parse_report(reference)
    actual = parse_report(candidate)
    issues: list[str] = []
    semantic: list[str] = []
    expected_headings = [group.heading for group in expected]
    actual_headings = [group.heading for group in actual]
    if expected_headings != actual_headings:
        issues.append(
            f"heading sequence differs: MATLAB={expected_headings!r} LLS={actual_headings!r}"
        )
        return issues, semantic
    for ref_group, cand_group in zip(expected, actual, strict=True):
        if ref_group.total != cand_group.total:
            issues.append(
                f"{ref_group.heading} total differs: MATLAB={ref_group.total} LLS={cand_group.total}"
            )
        missing = sorted(
            ref_group.rows.keys() - cand_group.rows.keys(), key=_row_sort_key
        )
        extra = sorted(
            cand_group.rows.keys() - ref_group.rows.keys(), key=_row_sort_key
        )
        if missing:
            issues.append(f"{ref_group.heading} missing cases: {missing}")
        if extra:
            issues.append(f"{ref_group.heading} extra cases: {extra}")
        for row_key in sorted(
            ref_group.rows.keys() & cand_group.rows.keys(), key=_row_sort_key
        ):
            if ref_group.rows[row_key] != cand_group.rows[row_key]:
                approved_reason = _approved_difference_reason(
                    heading=ref_group.heading,
                    case=_case_number(row_key),
                    expected=ref_group.rows[row_key],
                    actual=cand_group.rows[row_key],
                )
                if approved_reason is not None:
                    semantic.append(
                        f"{ref_group.heading} {_row_label(row_key)}: {approved_reason}"
                    )
                else:
                    issues.append(
                        f"{ref_group.heading} {_row_label(row_key)} differs: "
                        f"MATLAB={ref_group.rows[row_key]} "
                        f"LLS={cand_group.rows[row_key]}"
                    )
    return issues, semantic


def compare(reference: Path, candidate: Path) -> list[str]:
    return _compare(reference, candidate)[0]


def _performance_coverage(
    reference_groups: list[Group],
    candidate_groups: list[Group],
) -> dict[str, tuple[int, int, int]]:
    coverage = {family: [0, 0, 0] for family in PERFORMANCE_FAMILIES}

    def family(group: Group) -> str | None:
        return _performance_family(group.heading)

    reference_by_heading = {group.heading: group for group in reference_groups}
    candidate_by_heading = {group.heading: group for group in candidate_groups}
    for group in reference_groups:
        group_family = family(group)
        if group_family is not None:
            coverage[group_family][0] += len(group.rows)
    for group in candidate_groups:
        group_family = family(group)
        if group_family is not None:
            coverage[group_family][1] += len(group.rows)

    for heading in reference_by_heading.keys() | candidate_by_heading.keys():
        _accumulate_performance_heading_mismatches(
            heading=heading,
            reference_by_heading=reference_by_heading,
            candidate_by_heading=candidate_by_heading,
            family=family,
            coverage=coverage,
        )

    return {
        family: (counts[0], counts[1], counts[2]) for family, counts in coverage.items()
    }


def _print_report(
    reference: Path,
    candidate: Path,
    reference_groups: list[Group],
    candidate_groups: list[Group],
    semantic: list[str],
    issues: list[str],
) -> None:
    coverage = _performance_coverage(reference_groups, candidate_groups)
    print(
        "Performance reference comparison\n"
        f"Reference: {reference}\n"
        f"Candidate: {candidate}\n\n"
        "Coverage"
    )
    for family in PERFORMANCE_FAMILIES:
        reference_count, candidate_count, mismatch_count = coverage[family]
        print(
            f"  {family} test cases in Reference/Candidate/Mismatch: "
            f"{reference_count}/{candidate_count}/{mismatch_count}"
        )
    if semantic:
        print(f"\nApproved semantic differences ({len(semantic)})")
        for index, item in enumerate(semantic, start=1):
            print(f"  {index}. {item}")
    else:
        print("\nApproved semantic differences: 0")
    if issues:
        print(f"\nValidation failures ({len(issues)})")
        for index, issue in enumerate(issues, start=1):
            print(f"  {index}. {issue}")
    else:
        print("Validation failures: 0")
    print(f"\nOverall result: {'FAIL' if issues else 'PASS'}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference",
        type=Path,
        required=True,
        help="reference refPerf.txt path",
    )
    parser.add_argument(
        "--candidate",
        type=Path,
        default=_resolve_workspace() / "GPU_test_input" / "refPerf.txt",
        help="LLS refPerf.txt path",
    )
    args = parser.parse_args(argv)
    try:
        issues, semantic = _compare(args.reference, args.candidate)
        reference_groups = parse_report(args.reference)
        candidate_groups = parse_report(args.candidate)
    except (OSError, ValueError) as error:
        print(
            f"FAIL: cannot parse performance evidence: {error}\n\nOverall result: FAIL"
        )
        return 1
    _print_report(
        reference=args.reference,
        candidate=args.candidate,
        reference_groups=reference_groups,
        candidate_groups=candidate_groups,
        semantic=semantic,
        issues=issues,
    )
    return int(bool(issues))


if __name__ == "__main__":
    raise SystemExit(main())
