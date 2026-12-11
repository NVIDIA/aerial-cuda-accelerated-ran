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

"""Compare MATLAB and LLS YAML TVs using exact structure and scalar semantics."""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

EXACT_FLOAT_RTOL = 1e-4
EXACT_FLOAT_ATOL = 0.0


@dataclass(frozen=True)
class CompareIssue:
    path: str
    reason: str


def compare_yaml_files(
    reference: str | Path,
    candidate: str | Path,
    *,
    rms_rtol: float | None = EXACT_FLOAT_RTOL,
    rms_atol: float | None = EXACT_FLOAT_ATOL,
) -> list[CompareIssue]:
    yaml = _import_yaml()
    reference_text = Path(reference).read_text(encoding="utf-8")
    candidate_text = Path(candidate).read_text(encoding="utf-8")
    if reference_text == candidate_text:
        return []

    # CSafeLoader implements the same safe YAML schema as SafeLoader through
    # LibYAML.  The generated TV files contain large scalar sequences, for
    # which the C implementation is substantially faster.  Keep the Python
    # loader fallback for PyYAML installations built without LibYAML.
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    reference_data = yaml.load(reference_text, Loader=loader)
    candidate_data = yaml.load(candidate_text, Loader=loader)

    issues: list[CompareIssue] = []
    _compare_value(
        reference=reference_data,
        candidate=candidate_data,
        path="$",
        issues=issues,
        rms_rtol=rms_rtol,
        rms_atol=rms_atol,
    )
    return issues


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="MATLAB golden YAML TV")
    parser.add_argument("candidate", type=Path, help="LLS generated YAML TV")
    args = parser.parse_args(argv)

    issues = compare_yaml_files(args.reference, args.candidate)
    if not issues:
        print("exact_match=PASS")
        return 0
    for issue in issues:
        print(f"{issue.path}: {issue.reason}")
    return 1


def _compare_scalar(
    reference: Any,
    candidate: Any,
    path: str,
    issues: list[CompareIssue],
    rms_rtol: float | None,
    rms_atol: float | None,
) -> None:
    """Compare scalar values with the existing NaN, infinity and floating RMS rules."""
    if isinstance(reference, float) and math.isnan(reference):
        if not math.isnan(candidate):
            issues.append(
                CompareIssue(path, f"value mismatch {reference!r} != {candidate!r}")
            )
        return
    if (
        isinstance(reference, float)
        and rms_rtol is not None
        and (rms_atol is not None)
        and math.isfinite(reference)
        and math.isfinite(candidate)
    ):
        rms_abs = abs(candidate - reference)
        rms_rel = (
            rms_abs / abs(reference)
            if abs(reference) > float.fromhex("0x1.0p-1022")
            else 0.0
            if rms_abs == 0.0
            else math.inf
        )
        if rms_rel <= rms_rtol or rms_abs <= rms_atol:
            return
    if reference != candidate:
        issues.append(
            CompareIssue(path, f"value mismatch {reference!r} != {candidate!r}")
        )


def _compare_value(
    reference: Any,
    candidate: Any,
    path: str,
    issues: list[CompareIssue],
    *,
    rms_rtol: float | None = None,
    rms_atol: float | None = None,
) -> None:
    if type(reference) is not type(candidate):
        issues.append(
            CompareIssue(
                path,
                f"type mismatch {type(reference).__name__} != {type(candidate).__name__}",
            )
        )
        return

    if isinstance(reference, dict):
        _compare_mapping(
            reference=reference,
            candidate=candidate,
            path=path,
            issues=issues,
            rms_rtol=rms_rtol,
            rms_atol=rms_atol,
        )
        return
    if isinstance(reference, list):
        if len(reference) != len(candidate):
            issues.append(
                CompareIssue(
                    path, f"length mismatch {len(reference)} != {len(candidate)}"
                )
            )
            return
        for index, (ref_item, cand_item) in enumerate(
            zip(reference, candidate, strict=True)
        ):
            _compare_value(
                reference=ref_item,
                candidate=cand_item,
                path=f"{path}[{index}]",
                issues=issues,
                rms_rtol=rms_rtol,
                rms_atol=rms_atol,
            )
        return
    return _compare_scalar(
        reference=reference,
        candidate=candidate,
        path=path,
        issues=issues,
        rms_rtol=rms_rtol,
        rms_atol=rms_atol,
    )


def _compare_mapping(
    reference: dict[Any, Any],
    candidate: dict[Any, Any],
    path: str,
    issues: list[CompareIssue],
    *,
    rms_rtol: float | None = None,
    rms_atol: float | None = None,
) -> None:
    unmatched_candidate_keys = list(candidate)
    no_match = object()
    for ref_key, ref_value in reference.items():
        matching_key = next(
            (
                cand_key
                for cand_key in unmatched_candidate_keys
                if type(ref_key) is type(cand_key) and ref_key == cand_key
            ),
            no_match,
        )
        key_path = f"{path}.{ref_key}"
        if matching_key is no_match:
            issues.append(CompareIssue(key_path, "missing key in candidate"))
            continue
        unmatched_candidate_keys.remove(matching_key)
        _compare_value(
            reference=ref_value,
            candidate=candidate[matching_key],
            path=key_path,
            issues=issues,
            rms_rtol=rms_rtol,
            rms_atol=rms_atol,
        )

    for candidate_key in unmatched_candidate_keys:
        issues.append(CompareIssue(f"{path}.{candidate_key}", "extra key in candidate"))


def _import_yaml() -> Any:
    try:
        import yaml  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install pyyaml to compare YAML TVs") from exc
    return yaml


if __name__ == "__main__":
    raise SystemExit(main())
