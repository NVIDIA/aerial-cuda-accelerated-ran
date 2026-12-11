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

"""Validate targeted PUSCH BLER curves against a MATLAB reference diary."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from .performance_report import _performance_family, parse_report

SWEEPS = {
    7950: (-0.2, 0.0, 0.2),
    7977: (-0.25, 0.0, 0.25),
    7985: (-2.0, 0.0, 2.0),
    7990: (-1.0, 2.0, 5.0),
}
# The legacy PUSCH report ABI renders SNR offsets with one decimal.  Keep the
# authored offsets above for interpolation, but compare rows using their
# serialized keys (notably +/-0.25 dB becomes +/-0.2 dB).
REPORTED_SWEEPS = {
    case: tuple(float(f"{offset:.1f}") for offset in offsets)
    for case, offsets in SWEEPS.items()
}
AWGN_CASES = frozenset({7950, 7977})
TARGET_TBER = 0.30
EXPECTED_NFRAME = 10
EXPECTED_TBS = 200
POINTWISE_TBER_TOLERANCE = 0.10
CROSSING_LIMITS = {
    "lls": (0.10, 0.10),
    "lls-exact": (0.10, 0.10),
    "lls-fast": (0.25, 0.50),
}


@dataclass(frozen=True)
class Point:
    nframe: int
    transport_blocks: int
    tber: float


def _points(path: Path) -> dict[tuple[int, float], Point]:
    points: dict[tuple[int, float], Point] = {}
    for group in parse_report(path):
        if _performance_family(group.heading) != "PUSCH":
            continue
        for key, fields in group.rows.items():
            if not isinstance(key, tuple) or int(fields[0]) not in SWEEPS:
                continue
            case = int(fields[0])
            raw_offset = float(fields[6])
            normalized_offset = raw_offset
            for configured, reported in zip(
                SWEEPS[case], REPORTED_SWEEPS[case], strict=True
            ):
                if raw_offset in (configured, reported):
                    normalized_offset = reported
                    break
            normalized = (case, normalized_offset)
            if normalized in points:
                raise ValueError(f"duplicate PUSCH BLER point {normalized}")
            points[normalized] = Point(
                nframe=int(fields[1]),
                transport_blocks=int(fields[12]),
                tber=float(fields[14]),
            )
    return points


def _crossing(offsets: tuple[float, ...], tbers: tuple[float, ...]) -> float | None:
    if any(right > left for left, right in zip(tbers, tbers[1:])):
        return None
    for index in range(len(offsets) - 1):
        left, right = tbers[index : index + 2]
        if left >= TARGET_TBER >= right:
            if left == right:
                return offsets[index]
            fraction = (left - TARGET_TBER) / (left - right)
            return offsets[index] + fraction * (offsets[index + 1] - offsets[index])
    return None


def _validate_pusch_bler_report_inventories(
    reference_points: dict[tuple[int, float], Point],
    candidate_points: dict[tuple[int, float], Point],
    backend: str,
    required_points: set[tuple[int, float]],
    issues: list[str],
) -> None:
    """Check required BLER points and authored frame and transport-block counts."""
    for label, points in (("MATLAB", reference_points), (backend, candidate_points)):
        missing = sorted(required_points - points.keys())
        extra = sorted(points.keys() - required_points)
        if missing:
            issues.append(f"{label} missing points: {missing}")
        if extra:
            issues.append(f"{label} extra points: {extra}")
        for key in sorted(required_points & points.keys()):
            point = points[key]
            if point.nframe != EXPECTED_NFRAME:
                issues.append(f"{label} {key} nFrame={point.nframe}, expected 10")
            if point.transport_blocks != EXPECTED_TBS:
                issues.append(
                    f"{label} {key} nTB={point.transport_blocks}, expected 200"
                )


def compare(reference: Path, candidate: Path, backend: str) -> list[str]:
    expected = _points(reference)
    actual = _points(candidate)
    required = {
        (case, offset)
        for case, offsets in REPORTED_SWEEPS.items()
        for offset in offsets
    }
    issues: list[str] = []
    _validate_pusch_bler_report_inventories(
        reference_points=expected,
        candidate_points=actual,
        backend=backend,
        required_points=required,
        issues=issues,
    )
    for key in sorted(required & expected.keys() & actual.keys()):
        difference = abs(expected[key].tber - actual[key].tber)
        if difference > POINTWISE_TBER_TOLERANCE + 1e-12:
            issues.append(
                f"{backend} {key} TBER difference={difference:.3f}, limit=0.100"
            )
    for case, offsets in SWEEPS.items():
        reported_offsets = REPORTED_SWEEPS[case]
        if not all(
            (case, offset) in expected and (case, offset) in actual
            for offset in reported_offsets
        ):
            continue
        reference_crossing = _crossing(
            offsets,
            tuple(expected[(case, offset)].tber for offset in reported_offsets),
        )
        candidate_crossing = _crossing(
            offsets,
            tuple(actual[(case, offset)].tber for offset in reported_offsets),
        )
        if reference_crossing is None:
            issues.append(
                f"MATLAB case {case} is non-monotonic or does not bracket 0.30"
            )
            continue
        if candidate_crossing is None:
            issues.append(
                f"{backend} case {case} is non-monotonic or does not bracket 0.30"
            )
            continue
        awgn_limit, fading_limit = CROSSING_LIMITS[backend]
        limit = awgn_limit if case in AWGN_CASES else fading_limit
        shift = abs(reference_crossing - candidate_crossing)
        if shift > limit + 1e-12:
            issues.append(
                f"{backend} case {case} crossing shift={shift:.3f} dB, "
                f"limit={limit:.2f} dB"
            )
    return issues


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--backend", choices=tuple(CROSSING_LIMITS), required=True)
    args = parser.parse_args(argv)
    try:
        issues = compare(args.reference, args.candidate, args.backend)
    except (OSError, ValueError) as error:
        issues = [f"cannot parse PUSCH BLER reports: {error}"]
    print(
        "PUSCH BLER statistical comparison\n"
        f"Reference: {args.reference}\nCandidate: {args.candidate}\n"
        f"Backend: {args.backend}\nCurves/points/TBs: 4/12/2400"
    )
    if issues:
        for index, issue in enumerate(issues, start=1):
            print(f"  {index}. {issue}")
    print(f"Overall result: {'FAIL' if issues else 'PASS'}")
    return 1 if issues else 0


if __name__ == "__main__":
    raise SystemExit(main())
