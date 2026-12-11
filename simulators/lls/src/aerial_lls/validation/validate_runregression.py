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

"""Validate one runRegression output stage at exact or fast fidelity."""

from __future__ import annotations

import csv
import io
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from . import artifact_compare
from .acceptance_manifest import (
    load_level1_acceptance_manifest,
    validate_acceptance_inventory,
)
from .runregression_validation import (
    CheckResult,
    _fast_performance_diagnostic,
    _pusch_bler_check,
    _report_check,
    _requires_pusch_bler,
    _Tee,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _overall_label(mode: str, fidelity: str, results: list[CheckResult]) -> str:
    if any(result.return_code for result in results):
        return "FAIL"
    if mode == "performance" and fidelity == "fast":
        return "DIAGNOSTIC PASS (statistical equivalence not evaluated)"
    return "PASS"


def _write_summary_csv(
    path: Path,
    *,
    mode: str,
    fidelity: str,
    reference: Path,
    candidate: Path,
    results: list[CheckResult],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=(
                "mode",
                "fidelity",
                "check",
                "status",
                "reference",
                "candidate",
            ),
        )
        writer.writeheader()
        for result in results:
            writer.writerow(
                {
                    "mode": mode,
                    "fidelity": fidelity,
                    "check": result.name,
                    "status": result.status,
                    "reference": reference,
                    "candidate": candidate,
                }
            )
    path.chmod(0o644)


def _write_summary_markdown(
    path: Path,
    *,
    mode: str,
    fidelity: str,
    reference: Path,
    candidate: Path,
    results: list[CheckResult],
    details: str,
) -> None:
    overall = _overall_label(mode, fidelity, results)
    lines = [
        "# runRegression validation report",
        "",
        f"- Mode: `{mode}`",
        f"- Fidelity: `{fidelity}`",
        f"- Reference: `{reference}`",
        f"- Candidate: `{candidate}`",
        "",
        "## Summary",
        "",
        "| Check | Status |",
        "|---|---|",
        *(f"| {result.name} | {result.status} |" for result in results),
        "",
        f"Overall result: **{overall}**",
        "",
        "## Details",
        "",
        "```text",
        details.rstrip(),
        "```",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    path.chmod(0o644)


def _print_summary(mode: str, fidelity: str, results: list[CheckResult]) -> None:
    print("\nUnified runRegression validation summary")
    print(f"Mode: {mode}")
    print(f"Fidelity: {fidelity}")
    for result in results:
        print(f"{result.name}: {result.status}")
    print(f"Overall result: {_overall_label(mode, fidelity, results)}")


def _performance_inputs(
    reference: Path,
    candidate: Path,
) -> list[tuple[str, Path, Path, bool]]:
    """Resolve directory defaults or one explicitly selected report pair."""

    if reference.is_dir() and candidate.is_dir():
        return [
            (
                "Ordinary performance",
                reference / "refPerf.txt",
                candidate / "refPerf.txt",
                False,
            ),
            (
                "mMIMO performance",
                reference / "refMmimoPerf.txt",
                candidate / "refMmimoPerf.txt",
                True,
            ),
        ]
    if reference.is_file() and candidate.is_file():
        return [("Performance report", reference, candidate, False)]
    if reference.exists() or candidate.exists():
        raise ValueError(
            "performance reference and candidate must both be directories or both be files"
        )
    raise ValueError(
        "performance reference and candidate do not exist; provide two directories or two files"
    )


def _run_exact_gentv(
    reference: Path,
    candidate: Path,
    *,
    workers: int,
    output: Path,
    markdown_output: Path,
    show_progress: bool,
    fidelity: str = "exact",
    rms_rtol: float | None = None,
    rms_atol: float | None = None,
    acceptance_level: int | None = None,
    strict_dtype: bool = False,
) -> int:
    if acceptance_level is not None:
        manifest = load_level1_acceptance_manifest()
        issues = (
            *validate_acceptance_inventory(reference, manifest),
            *validate_acceptance_inventory(candidate, manifest),
        )
        if issues:
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=("root", "kind", "artifact"))
                writer.writeheader()
                for issue in issues:
                    writer.writerow(
                        {
                            "root": issue.root,
                            "kind": issue.kind,
                            "artifact": issue.detail,
                        }
                    )
            preview = issues[:100]
            markdown_output.parent.mkdir(parents=True, exist_ok=True)
            markdown_output.write_text(
                "# runRegression validation report\n\n"
                f"- Mode: `gentv`\n- Fidelity: `{fidelity}`\n"
                f"- Acceptance level: `{acceptance_level}`\n\n"
                "Overall result: **FAIL**\n\n"
                "## Fail-closed acceptance inventory\n\n"
                + "\n".join(
                    f"- `{issue.root}`: {issue.kind} `{issue.detail}`"
                    for issue in preview
                )
                + (
                    f"\n- ... {len(issues) - len(preview)} additional issues; "
                    "see the CSV."
                    if len(issues) > len(preview)
                    else ""
                )
                + "\n",
                encoding="utf-8",
            )
            print(
                "FAIL: canonical Level-1 inventory mismatch: "
                f"{len(issues)} missing/unexpected artifacts"
            )
            return 1
    arguments = [
        "--reference",
        str(reference),
        "--candidate",
        str(candidate),
        "--workers",
        str(workers),
        "--kind",
        "all",
        "--output",
        str(output),
        "--markdown-output",
        str(markdown_output),
    ]
    if not show_progress:
        arguments.append("--no-progress")
    if rms_rtol is not None:
        arguments.extend(("--rms-rtol", str(rms_rtol)))
    if rms_atol is not None:
        arguments.extend(("--rms-atol", str(rms_atol)))
    if strict_dtype:
        arguments.append("--strict-dtype")
    return_code = artifact_compare.main(arguments)
    if markdown_output.is_file():
        detailed_report = markdown_output.read_text(encoding="utf-8")
        metadata = (
            "# runRegression validation report\n\n"
            "- Mode: `gentv`\n"
            f"- Fidelity: `{fidelity}`\n"
            f"- Reference: `{reference}`\n"
            f"- Candidate: `{candidate}`\n\n"
            f"Overall result: **{'FAIL' if return_code else 'PASS'}**\n\n"
            "## Detailed artifact comparison\n\n"
        )
        markdown_output.write_text(metadata + detailed_report, encoding="utf-8")
        markdown_output.chmod(0o644)
    return return_code


def _run_summary_mode(
    mode: str,
    fidelity: str,
    reference: Path,
    candidate: Path,
    *,
    workers: int,
    output: Path,
    markdown_output: Path,
) -> int:
    capture = io.StringIO()
    terminal_stdout = sys.stdout
    terminal_stderr = sys.stderr
    performance_inputs = (
        _performance_inputs(reference, candidate) if mode == "performance" else []
    )
    with (
        redirect_stdout(_Tee(terminal_stdout, capture)),
        redirect_stderr(_Tee(terminal_stderr, capture)),
    ):
        if fidelity == "exact":
            results = [
                _report_check(
                    f"{name} comparison",
                    reference_report,
                    candidate_report,
                    optional_when_both_absent=optional,
                )
                for name, reference_report, candidate_report, optional in performance_inputs
            ]
        else:
            results = [
                _fast_performance_diagnostic(
                    f"{name} diagnostic",
                    reference_report,
                    candidate_report,
                    optional_when_both_absent=optional,
                )
                for name, reference_report, candidate_report, optional in performance_inputs
            ]
        if mode == "performance" and reference.is_dir() and candidate.is_dir():
            required = _requires_pusch_bler(
                reference / "refPerf.txt"
            ) or _requires_pusch_bler(candidate / "refPerf.txt")
            results.append(
                _pusch_bler_check(
                    "PUSCH BLER performance calibration",
                    reference / "refPuschBler.txt",
                    candidate / "refPuschBler.txt",
                    backend="lls-exact" if fidelity == "exact" else "lls-fast",
                    optional_when_both_absent=not required,
                )
            )
        _print_summary(mode, fidelity, results)

    _write_summary_csv(
        output,
        mode=mode,
        fidelity=fidelity,
        reference=reference,
        candidate=candidate,
        results=results,
    )
    _write_summary_markdown(
        markdown_output,
        mode=mode,
        fidelity=fidelity,
        reference=reference,
        candidate=candidate,
        results=results,
        details=capture.getvalue(),
    )
    return int(any(result.return_code for result in results))
