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

"""Shared implementation for the unified runRegression validator."""

from __future__ import annotations

import argparse
import csv
import io
import re
import sys
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
from pathlib import Path

from aerial_lls.project_paths import resolve_workspace as _resolve_workspace
from aerial_lls.regression import output as _command_output

from . import artifact_compare, performance_report, pusch_bler_report

PROJECT_ROOT = Path(__file__).resolve().parents[3]


_Tee = _command_output.Tee


@dataclass(frozen=True)
class CheckResult:
    name: str
    status: str
    return_code: int


@dataclass(frozen=True)
class RuntimeSummary:
    groups: dict[str, float]
    total_seconds: float | None
    total_source: str


ELAPSED_PATTERN = re.compile(r"^Elapsed time is\s+([0-9]+(?:\.[0-9]+)?)\s+seconds\.$")
PERFORMANCE_STAGE_PATTERN = re.compile(
    r"^(PUSCH|PDSCH|PUCCH|PRACH)\s+performance\s+"
    r"(?:PASS|FAIL)\s+([0-9]+(?:\.[0-9]+)?)\b"
)
PROGRESS_PATTERN = re.compile(r"^\[\s*\d+/\d+\s+\d+(?:\.\d+)?%\]")
SECTION_RULE = "=" * 72
COMBINED_SUMMARY_TITLE = "Combined reference-validation summary"


def _heading(name: str) -> None:
    print(f"\n{'=' * 72}\n{name}\n{'=' * 72}")


def _report_check(
    name: str,
    reference: Path,
    candidate: Path,
    *,
    optional_when_both_absent: bool = False,
) -> CheckResult:
    _heading(name)
    reference_exists = reference.is_file()
    candidate_exists = candidate.is_file()
    if optional_when_both_absent and not reference_exists and not candidate_exists:
        print(
            f"Reference: {reference}\n"
            f"Candidate: {candidate}\n\n"
            "Overall result: SKIP (not selected by this profile)"
        )
        return CheckResult(name, "SKIP", 0)

    missing = []
    if not reference_exists:
        missing.append(f"missing reference report: {reference}")
    if not candidate_exists:
        missing.append(f"missing candidate report: {candidate}")
    if missing:
        for issue in missing:
            print(f"FAIL: {issue}")
        print("\nOverall result: FAIL")
        return CheckResult(name, "FAIL", 1)

    return_code = performance_report.main(
        [
            "--reference",
            str(reference),
            "--candidate",
            str(candidate),
        ]
    )
    _print_runtime_comparison(reference, candidate)
    return CheckResult(name, "FAIL" if return_code else "PASS", return_code)


def _pusch_bler_check(
    name: str,
    reference: Path,
    candidate: Path,
    *,
    backend: str,
    optional_when_both_absent: bool = True,
) -> CheckResult:
    """Run the multi-frame PUSCH BLER calibration gate."""

    _heading(name)
    reference_exists = reference.is_file()
    candidate_exists = candidate.is_file()
    if optional_when_both_absent and not reference_exists and not candidate_exists:
        print(
            f"Reference: {reference}\nCandidate: {candidate}\n\n"
            "Overall result: SKIP (not selected by this profile)"
        )
        return CheckResult(name, "SKIP", 0)
    missing = []
    if not reference_exists:
        missing.append(f"missing reference report: {reference}")
    if not candidate_exists:
        missing.append(f"missing candidate report: {candidate}")
    if missing:
        for issue in missing:
            print(f"FAIL: {issue}")
        print("\nOverall result: FAIL")
        return CheckResult(name, "FAIL", 1)
    return_code = pusch_bler_report.main(
        [
            "--reference",
            str(reference),
            "--candidate",
            str(candidate),
            "--backend",
            backend,
        ]
    )
    _print_runtime_comparison(reference, candidate)
    return CheckResult(name, "FAIL" if return_code else "PASS", return_code)


def _requires_pusch_bler(report: Path) -> bool:
    """Recognize a Level-1 ordinary report from its four calibration cases."""

    if not report.is_file():
        return False
    try:
        groups = performance_report.parse_report(report)
    except (OSError, ValueError):
        return False
    cases = {
        int(fields[0])
        for group in groups
        if performance_report._performance_family(group.heading) == "PUSCH"
        for fields in group.rows.values()
    }
    return set(pusch_bler_report.SWEEPS).issubset(cases)


def _performance_inventory_issues(
    reference_groups: list[performance_report.Group],
    candidate_groups: list[performance_report.Group],
) -> list[str]:
    """Check the exact report structure required before statistical analysis."""

    issues: list[str] = []
    reference_headings = [group.heading for group in reference_groups]
    candidate_headings = [group.heading for group in candidate_groups]
    if reference_headings != candidate_headings:
        issues.append(
            f"heading sequence differs: reference={reference_headings!r} "
            f"candidate={candidate_headings!r}"
        )
        return issues
    for reference_group, candidate_group in zip(
        reference_groups, candidate_groups, strict=True
    ):
        missing = sorted(reference_group.rows.keys() - candidate_group.rows.keys())
        extra = sorted(candidate_group.rows.keys() - reference_group.rows.keys())
        if missing:
            issues.append(f"{reference_group.heading} missing cases: {missing}")
        if extra:
            issues.append(f"{reference_group.heading} extra cases: {extra}")
    return issues


def _print_fast_performance_coverage_and_differences(
    reference: Path,
    candidate: Path,
    coverage: dict[str, tuple[int, int, int]],
    approved: list[str],
    exact_issues: list[str],
) -> None:
    """Print fast-performance coverage, approved differences and bounded exact-row diagnostics."""
    print(
        f"Fast performance diagnostic\nReference: {reference}\nCandidate: {candidate}\n\nCoverage"
    )
    for family in performance_report.PERFORMANCE_FAMILIES:
        (reference_count, candidate_count, mismatch_count) = coverage[family]
        print(
            f"  {family} test cases in Reference/Candidate/Exact-row mismatch: {reference_count}/{candidate_count}/{mismatch_count}"
        )
    if approved:
        print(f"\nApproved exact-mode semantic differences ({len(approved)})")
        for index, detail in enumerate(approved, start=1):
            print(f"  {index}. {detail}")
    else:
        print("\nApproved exact-mode semantic differences: 0")
    if exact_issues:
        print(f"\nExact-row diagnostic differences ({len(exact_issues)})")
        for index, detail in enumerate(exact_issues[:20], start=1):
            print(f"  {index}. {detail}")
        if len(exact_issues) > 20:
            print(f"  ... {len(exact_issues) - 20} more")
    else:
        print("Exact-row diagnostic differences: 0")


def _fast_performance_diagnostic(
    name: str,
    reference: Path,
    candidate: Path,
    *,
    optional_when_both_absent: bool = False,
) -> CheckResult:
    """Report fast performance coverage without claiming one-frame parity."""

    _heading(name)
    reference_exists = reference.is_file()
    candidate_exists = candidate.is_file()
    if not reference_exists and not candidate_exists:
        qualifier = "not selected by this profile"
        if not optional_when_both_absent:
            qualifier = "no performance reports in this TV-only profile"
        print(
            f"Reference: {reference}\n"
            f"Candidate: {candidate}\n\n"
            f"Statistical result: SKIP ({qualifier})"
        )
        return CheckResult(name, "SKIP", 0)
    missing: list[str] = []
    if not reference_exists:
        missing.append(f"missing reference report: {reference}")
    if not candidate_exists:
        missing.append(f"missing candidate report: {candidate}")
    if missing:
        for issue in missing:
            print(f"FAIL: {issue}")
        print("\nStatistical result: FAIL")
        return CheckResult(name, "FAIL", 1)

    try:
        reference_groups = performance_report.parse_report(reference)
        candidate_groups = performance_report.parse_report(candidate)
        exact_issues, approved = performance_report._compare(reference, candidate)
    except (OSError, ValueError) as error:
        print(f"FAIL: cannot parse performance reports: {error}")
        print("\nStatistical result: FAIL")
        return CheckResult(name, "FAIL", 1)

    coverage = performance_report._performance_coverage(
        reference_groups, candidate_groups
    )
    inventory_issues = _performance_inventory_issues(reference_groups, candidate_groups)
    _print_fast_performance_coverage_and_differences(
        reference=reference,
        candidate=candidate,
        coverage=coverage,
        approved=approved,
        exact_issues=exact_issues,
    )
    if inventory_issues:
        print(f"\nInventory failures ({len(inventory_issues)})")
        for index, detail in enumerate(inventory_issues, start=1):
            print(f"  {index}. {detail}")
        print("\nStatistical result: FAIL")
        return CheckResult(name, "FAIL", 1)

    print(
        "\nStatistical result: INSUFFICIENT EVIDENCE\n"
        "Reason: this combined report records exact-row diagnostics and runtime, "
        "but does not infer statistical equivalence from a one-frame diary."
    )
    _print_runtime_comparison(
        reference,
        candidate,
        comparison_name="exact reference vs fast candidate",
        reference_name="Exact",
        candidate_name="Fast",
    )
    return CheckResult(name, "TIMING ONLY", 0)


def _write_fast_summary_csv(
    path: Path,
    reference: Path,
    candidate: Path,
    results: list[CheckResult],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=("check", "status", "reference", "candidate"),
        )
        writer.writeheader()
        for result in results:
            writer.writerow(
                {
                    "check": result.name,
                    "status": result.status,
                    "reference": reference,
                    "candidate": candidate,
                }
            )
    path.chmod(0o644)


def run_checks(
    reference: Path,
    candidate: Path,
    *,
    workers: int,
    output: Path,
    markdown_output: Path | None = None,
    show_progress: bool = True,
    mode: str = "exact",
) -> list[CheckResult]:
    if mode == "fast":
        _heading("TV semantic/numerical comparison")
        detail_output = output.with_name(f"{output.stem}_tv_details{output.suffix}")
        detail_markdown = output.with_name(f"{output.stem}_tv_details.md")
        tv_args = [
            "--reference",
            str(reference),
            "--candidate",
            str(candidate),
            "--workers",
            str(workers),
            "--output",
            str(detail_output),
            "--markdown-output",
            str(detail_markdown),
            "--rms-rtol",
            "0.001",
            "--rms-atol",
            "1e-7",
        ]
        if not show_progress:
            tv_args.append("--no-progress")
        tv_return_code = artifact_compare.main(tv_args)
        _print_runtime_values(
            _tv_generation_runtime(reference),
            _tv_generation_runtime(candidate),
            show_source=True,
            comparison_name="exact reference vs fast candidate",
            reference_name="Exact",
            candidate_name="Fast",
        )
        results = [
            CheckResult(
                "TV semantic/numerical comparison",
                "FAIL" if tv_return_code else "PASS",
                tv_return_code,
            ),
            _fast_performance_diagnostic(
                "Ordinary performance diagnostic",
                reference / "refPerf.txt",
                candidate / "refPerf.txt",
            ),
            _fast_performance_diagnostic(
                "mMIMO performance diagnostic",
                reference / "refMmimoPerf.txt",
                candidate / "refMmimoPerf.txt",
                optional_when_both_absent=True,
            ),
        ]
        required = _requires_pusch_bler(
            reference / "refPerf.txt"
        ) or _requires_pusch_bler(candidate / "refPerf.txt")
        results.append(
            _pusch_bler_check(
                "PUSCH BLER performance calibration",
                reference / "refPuschBler.txt",
                candidate / "refPuschBler.txt",
                backend="lls-fast",
                optional_when_both_absent=not required,
            )
        )
        _write_fast_summary_csv(
            path=output, reference=reference, candidate=candidate, results=results
        )
        return results

    _heading("TV artifact comparison")
    tv_args = [
        "--reference",
        str(reference),
        "--candidate",
        str(candidate),
        "--workers",
        str(workers),
        "--output",
        str(output),
    ]
    if markdown_output is not None:
        tv_args.extend(("--markdown-output", str(markdown_output)))
    if not show_progress:
        tv_args.append("--no-progress")
    tv_return_code = artifact_compare.main(tv_args)
    _print_runtime_values(
        _tv_generation_runtime(reference),
        _tv_generation_runtime(candidate),
        show_source=True,
    )
    results = [
        CheckResult(
            "TV artifact comparison",
            "FAIL" if tv_return_code else "PASS",
            tv_return_code,
        )
    ]
    results.append(
        _report_check(
            "Ordinary performance comparison",
            reference / "refPerf.txt",
            candidate / "refPerf.txt",
        )
    )
    results.append(
        _report_check(
            "mMIMO performance comparison",
            reference / "refMmimoPerf.txt",
            candidate / "refMmimoPerf.txt",
            optional_when_both_absent=True,
        )
    )
    required = _requires_pusch_bler(reference / "refPerf.txt") or _requires_pusch_bler(
        candidate / "refPerf.txt"
    )
    results.append(
        _pusch_bler_check(
            "PUSCH BLER performance calibration",
            reference / "refPuschBler.txt",
            candidate / "refPuschBler.txt",
            backend="lls-exact",
            optional_when_both_absent=not required,
        )
    )
    return results


def _print_summary(results: list[CheckResult], *, mode: str = "exact") -> None:
    _heading("Combined reference-validation summary")
    print(f"Validation mode: {mode.upper()}")
    for result in results:
        print(f"{result.name}: {result.status}")
    overall_failed = any(result.return_code for result in results)
    if mode == "fast":
        statistical_statuses = {
            result.status for result in results if "performance" in result.name.lower()
        }
        statistical_result = (
            "FAIL"
            if "FAIL" in statistical_statuses
            else "INSUFFICIENT EVIDENCE"
            if "TIMING ONLY" in statistical_statuses
            else "NOT EVALUATED"
        )
        print(f"\nFast statistical result: {statistical_result}")
        print(f"Overall result: {'FAIL' if overall_failed else 'FAST TV PASS'}")
        return
    print(f"\nOverall result: {'FAIL' if overall_failed else 'PASS'}")


def _runtime_summary(path: Path) -> RuntimeSummary:
    if not path.is_file():
        return RuntimeSummary({}, None, "unavailable")
    heading: str | None = None
    groups: dict[str, float] = {}
    elapsed_values: list[float] = []
    unified_performance_stages: list[float] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        stage_match = PERFORMANCE_STAGE_PATTERN.match(line)
        if stage_match is not None:
            unified_performance_stages.append(float(stage_match.group(2)))
        if line.startswith("Test ") and line.endswith(":"):
            heading = line
            continue
        match = ELAPSED_PATTERN.fullmatch(line)
        if match is None:
            continue
        seconds = float(match.group(1))
        elapsed_values.append(seconds)
        if heading is not None and heading not in groups:
            groups[heading] = seconds
    if unified_performance_stages:
        return RuntimeSummary(
            groups,
            sum(unified_performance_stages),
            "sum of unified performance stages",
        )
    if not elapsed_values:
        return RuntimeSummary(groups, None, "unavailable")
    if len(elapsed_values) == 1:
        return RuntimeSummary(groups, elapsed_values[0], "single reported runtime")

    component_values = elapsed_values[:-1]
    reported_total = elapsed_values[-1]
    # MATLAB's testPerformance_genRf uses an unscoped tic/toc around functions
    # that also call tic/toc. The nested calls reset the outer stopwatch, so the
    # final value can be smaller than an individual component. In that case the
    # component sum is the only valid total available in refPerf.txt.
    if reported_total < max(component_values):
        return RuntimeSummary(
            groups,
            sum(component_values),
            "sum of components; invalid trailing aggregate ignored",
        )
    return RuntimeSummary(groups, reported_total, "reported aggregate")


def _format_seconds(seconds: float | None) -> str:
    return "N/A" if seconds is None else f"{seconds:.3f}"


def _speedup(reference_seconds: float | None, candidate_seconds: float | None) -> str:
    if reference_seconds is None or candidate_seconds is None or candidate_seconds <= 0:
        return "N/A"
    return f"{reference_seconds / candidate_seconds:.2f}x"


def _saved_seconds(
    reference_seconds: float | None,
    candidate_seconds: float | None,
) -> str:
    if reference_seconds is None or candidate_seconds is None:
        return "N/A"
    return f"{reference_seconds - candidate_seconds:.3f}"


def _print_runtime_comparison(
    reference: Path,
    candidate: Path,
    *,
    comparison_name: str = "MATLAB reference vs aerial_lls candidate",
    reference_name: str = "MATLAB",
    candidate_name: str = "aerial_lls",
) -> None:
    reference_runtime = _runtime_summary(reference)
    candidate_runtime = _runtime_summary(candidate)
    _print_runtime_values(
        reference_runtime,
        candidate_runtime,
        comparison_name=comparison_name,
        reference_name=reference_name,
        candidate_name=candidate_name,
    )


def _print_runtime_values(
    reference_runtime: RuntimeSummary,
    candidate_runtime: RuntimeSummary,
    *,
    show_source: bool = False,
    comparison_name: str = "MATLAB reference vs aerial_lls candidate",
    reference_name: str = "MATLAB",
    candidate_name: str = "aerial_lls",
) -> None:
    print(f"\nTotal runtime comparison ({comparison_name})")
    print(
        f"{reference_name} (s)={_format_seconds(reference_runtime.total_seconds)} | "
        f"{candidate_name} (s)={_format_seconds(candidate_runtime.total_seconds)} | "
        "speedup="
        f"{_speedup(reference_runtime.total_seconds, candidate_runtime.total_seconds)} | "
        "time saved (s)="
        f"{_saved_seconds(reference_runtime.total_seconds, candidate_runtime.total_seconds)}"
    )
    if show_source and (
        reference_runtime.total_source != "reported aggregate"
        or candidate_runtime.total_source != "reported aggregate"
    ):
        print(
            "Runtime source: "
            f"{reference_name}={reference_runtime.total_source}; "
            f"{candidate_name}={candidate_runtime.total_source}"
        )


def _tv_generation_runtime(root: Path) -> RuntimeSummary:
    """Estimate channel-TV generation time from persisted artifact mtimes."""

    timestamps: list[tuple[str, float]] = []
    if not root.is_dir():
        return RuntimeSummary({}, None, "unavailable")
    for artifact in root.iterdir():
        if not artifact.is_file():
            continue
        is_case_config = bool(re.fullmatch(r"Cfg_\d+\.yaml", artifact.name))
        is_case_tv = _case_id_for_runtime(artifact.name) is not None
        if not is_case_config and not is_case_tv:
            continue
        try:
            timestamps.append((artifact.name, artifact.stat().st_mtime))
        except OSError:
            continue
    if len(timestamps) < 2:
        return RuntimeSummary({}, None, "artifact timestamp span unavailable")
    # Every coverage level begins channel generation with SSB case 1001. Some
    # orchestration tests also emit numerically named TVs before that stage, so
    # anchor the span at Cfg_1001 rather than using the directory-wide minimum.
    anchor = next(
        (timestamp for name, timestamp in timestamps if name == "Cfg_1001.yaml"),
        min(timestamp for _name, timestamp in timestamps),
    )
    stage_timestamps = [
        timestamp for _name, timestamp in timestamps if timestamp >= anchor
    ]
    return RuntimeSummary(
        {},
        max(stage_timestamps) - anchor,
        "channel-artifact timestamp span (estimate)",
    )


def _case_id_for_runtime(name: str) -> int | None:
    match = re.search(
        r"(?:TVnrPUSCH_HARQ\d+_|TVnr_(?:ULMIX_)?)(\d{3,5})_",
        name,
    )
    return int(match.group(1)) if match else None


def write_console_output(path: Path, output: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(output, encoding="utf-8")
    path.chmod(0o644)


def _advance_fast_diagnostic_section(
    line: str, section: str | None
) -> tuple[str | None, bool]:
    """Return the next suppression section and whether its current line is hidden."""
    if section == "h5_dtype":
        if line.startswith("Total runtime comparison (") or line == SECTION_RULE:
            return (None, False)
        return (section, True)
    if section == "exact_rows":
        if (
            line.startswith("Inventory failures")
            or line.startswith("Statistical result:")
            or line.startswith("Total runtime comparison (")
            or (line == SECTION_RULE)
        ):
            return (None, False)
        return (section, True)
    return (section, False)


def _strip_fast_markdown_diagnostics(lines: list[str]) -> list[str]:
    """Hide verbose fast diagnostics while retaining their gate result."""

    filtered: list[str] = []
    skip_section: str | None = None
    for line in lines:
        skip_section, skip_line = _advance_fast_diagnostic_section(line, skip_section)
        if skip_line:
            continue

        if line.startswith("H5 unapproved dtype mismatches:") or line.startswith(
            "H5 approved negligible-imaginary real/complex dtype differences:"
        ):
            continue
        if line.startswith("H5 dtype mismatches ("):
            skip_section = "h5_dtype"
            continue
        if line.startswith("Exact-row diagnostic differences ("):
            skip_section = "exact_rows"
            continue
        if line == "Exact-row diagnostic differences: 0":
            continue
        filtered.append(line)
    return filtered


def _markdown_console_output(output: str, *, mode: str = "exact") -> str:
    """Remove transient progress and move the combined result to the top."""

    lines = [line for line in output.splitlines() if not PROGRESS_PATTERN.match(line)]
    if mode == "fast":
        lines = _strip_fast_markdown_diagnostics(lines)
    try:
        title_index = lines.index(COMBINED_SUMMARY_TITLE)
    except ValueError:
        return "\n".join(lines).strip() + "\n"

    summary_start = title_index
    if title_index > 0 and lines[title_index - 1] == SECTION_RULE:
        summary_start -= 1
    summary_end = len(lines)
    for index in range(title_index + 2, len(lines) - 2):
        if (
            lines[index] == SECTION_RULE
            and lines[index + 1]
            and lines[index + 2] == SECTION_RULE
        ):
            summary_end = index
            break

    summary = lines[summary_start:summary_end]
    body = lines[:summary_start] + lines[summary_end:]
    while summary and not summary[0]:
        summary.pop(0)
    while summary and not summary[-1]:
        summary.pop()
    while body and not body[0]:
        body.pop(0)
    while body and not body[-1]:
        body.pop()
    return "\n".join([*summary, "", *body]) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("exact", "fast"),
        default="exact",
        help=(
            "exact runs frozen-reference TV/performance checks; fast runs the "
            "semantic TV gate with floating/complex RMS relaxation and "
            "timing-only performance diagnostics"
        ),
    )
    parser.add_argument(
        "--reference",
        type=Path,
        required=True,
        help="reference TV directory",
    )
    parser.add_argument(
        "--candidate",
        type=Path,
        default=_resolve_workspace() / "GPU_test_input",
        help="candidate TV directory",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="number of TV artifact-comparison workers (default: 4)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="comparison CSV output path (default selected from --mode)",
    )
    parser.add_argument(
        "--markdown-output",
        type=Path,
        help="combined comparison Markdown output path",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="suppress TV artifact progress and timing output",
    )
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be at least 1")

    output = args.output or _resolve_workspace() / "validation" / (
        "fast_mode_comparison.csv"
        if args.mode == "fast"
        else "runregression_genref_comparison.csv"
    )
    markdown_output = args.markdown_output or output.with_suffix(".md")
    console_output = io.StringIO()
    terminal_stdout = sys.stdout
    terminal_stderr = sys.stderr
    return_code = 1
    try:
        with (
            redirect_stdout(_Tee(terminal_stdout, console_output)),
            redirect_stderr(_Tee(terminal_stderr, console_output)),
        ):
            results = run_checks(
                args.reference,
                args.candidate,
                workers=args.workers,
                output=output,
                markdown_output=markdown_output,
                show_progress=not args.no_progress,
                mode=args.mode,
            )
            _print_summary(results, mode=args.mode)
            return_code = int(any(result.return_code for result in results))
    finally:
        write_console_output(
            markdown_output,
            _markdown_console_output(console_output.getvalue(), mode=args.mode),
        )
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
