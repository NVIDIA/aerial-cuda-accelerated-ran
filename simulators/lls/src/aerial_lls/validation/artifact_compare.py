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

"""Internal artifact comparison for the unified runRegression validator."""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
import sys as sys
import time
from collections.abc import Callable as _Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from pathlib import Path

from aerial_lls.project_paths import resolve_workspace as _resolve_workspace

from .compare_h5 import CompareOptions, compare_h5_files
from .compare_options import (
    PUCCH_COMPARE_OPTIONS,
)
from .compare_options import (
    dlmix_compare_options as dlmix_options,
)
from .compare_options import (
    ulmix_compare_options as ulmix_options,
)
from .compare_yaml import (
    EXACT_FLOAT_ATOL,
    EXACT_FLOAT_RTOL,
    compare_yaml_files,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CSV_FIELDS = (
    "artifact",
    "kind",
    "reference_set",
    "status",
    "datasets",
    "exact",
    "tolerant",
    "semantic",
    "failures",
    "detail",
)
MARKDOWN_PREVIEW_LIMIT = 100
INITIAL_PROGRESS_PERCENTAGES = range(1, 11)
REMAINING_PROGRESS_PERCENTAGES = range(20, 101, 10)
MIN_PARALLEL_BATCH_BYTES = 4 * 1024 * 1024
MAX_PARALLEL_BATCH_BYTES = 128 * 1024 * 1024
TARGET_BATCHES_PER_WORKER = 8


@dataclass(frozen=True)
class ArtifactInventory:
    reference: frozenset[str]
    candidate: frozenset[str]

    @property
    def reference_missing_from_candidate(self) -> frozenset[str]:
        return self.reference - self.candidate

    @property
    def candidate_missing_from_reference(self) -> frozenset[str]:
        return self.candidate - self.reference


def artifact_inventory(
    reference_root: Path,
    candidate_root: Path,
    suffixes: frozenset[str] = frozenset({".yaml", ".h5"}),
) -> ArtifactInventory:
    def names(root: Path) -> frozenset[str]:
        return frozenset(
            path.name
            for path in root.iterdir()
            if path.is_file() and path.suffix in suffixes
        )

    reference, candidate = names(reference_root), names(candidate_root)
    if not reference or not candidate:
        raise ValueError(
            "selected artifact evidence must be nonempty in both directories"
        )
    return ArtifactInventory(reference, candidate)


def _case_id(name: str) -> int | None:
    match = re.search(
        r"(?:TVnrPUSCH_HARQ\d+_|(?:disabled_)?TVnr_(?:(?:DL|UL)MIX_)?)(\d{3,5})_",
        name,
    )
    return int(match.group(1)) if match else None


def _pusch_options(case: int | None) -> CompareOptions:
    defaults = CompareOptions()
    absolute = defaults.absolute_rms_tolerances
    n_cov_absolute = {
        7201: (("reference_nCov0", 6.2e-9),),
        7251: (("reference_nCov0", 1.5e-8),),
        7258: (("reference_nCov0", 1.5e-8),),
        7273: (("reference_nCov0", 7.8e-9),),
        7297: (("reference_nCov1", 8.4e-9),),
        7346: (("reference_nCov0", 1.1e-8),),
        7373: (("reference_nCov0", 7.0e-8),),
        7420: (("reference_nCov0", 1.4e-8),),
        7501: (("reference_nCov0", 4.9e-9),),
        7599: (("reference_nCov0", 1.0e-20),),
        7623: (("reference_nCov0", 5.6e-9),),
        7713: (("reference_nCov0", 1.3e-8), ("reference_nCov1", 1.0e-8)),
        7800: (("reference_nCov0", 1.3e-8),),
        7964: (("reference_nCov0", 4.6e-9),),
        7155: (("reference_nCov0", 1.0e-8),),
    }.get(case, ())
    absolute = (*n_cov_absolute, *absolute)
    if case == 7324:
        absolute = (("reference_eqOutLLRs0", 1.7e-4), *absolute)
    if case in {7295, 7964}:
        cfo_absolute = 1.3e-5 if case == 7295 else 1.8e-5
        absolute = (
            ("reference_cfoEstHz0", cfo_absolute),
            ("reference_cfoEstHzPerUe", cfo_absolute),
            (r"re:PDU\d+\.cfoEstHz", cfo_absolute),
            *absolute,
        )
    if case == 7123:
        absolute = (("reference_ChEst_w_delay_est_delay_mean0", 2.1e-9), *absolute)
    if case == 7155:
        absolute = (("reference_Eq_coef0", 4.0e-5), *absolute)
    if case == 7373:
        absolute = (
            ("reference_ChEst_w_delay_est_delay_mean0", 1.0e-8),
            ("reference_cfoAngle", 2.0e-9),
            ("reference_cfoAngle0", 2.0e-9),
            ("reference_cfoEstHz0", 5.4e-5),
            ("reference_cfoEstHzPerUe", 5.4e-5),
            (r"re:PDU\d+\.cfoEstHz", 5.4e-5),
            *absolute,
        )
    if case in {7044, 7046, 7366, 7559}:
        absolute = (
            ("re:reference_rsrpdB(?:_ehq)?", 3e-7),
            *absolute,
        )
    eq_coef_absolute = {
        7416: 1.6e-6,
        7954: 7.1e-5,
        7955: 8e-9,
    }.get(case)
    if eq_coef_absolute is not None:
        absolute = (("reference_Eq_coef0", eq_coef_absolute), *absolute)
    delay_mean_absolute = {
        # CUDA parity can leave a sub-nanosecond numerical residue in this
        # analytically near-zero channel-estimator diagnostic.
        7868: 5e-10,
        7954: 5e-19,
        7955: 5e-19,
    }.get(case)
    if delay_mean_absolute is not None:
        absolute = (
            ("reference_ChEst_w_delay_est_delay_mean0", delay_mean_absolute),
            *absolute,
        )
    return CompareOptions(
        rms_rtol=7e-4 if case == 7373 else 1e-4,
        absolute_rms_tolerances=absolute,
        fp16_projection_pairs=(("X_ULPIA_input_fp16", "X_ULPIA_input"),),
        matlab_hdf5_fp16_datasets=("DBT_real", "DBT_imag"),
        allow_failed_decode_output_variance=True,
        allow_rkhs_basis_equivalence=case == 7374,
        numerically_real_complex_patterns=(r"reference_Ree\d+", r"reference_nCov\d+"),
        numeric_integer_tolerances=((r"IND\d+\.sinrdB(?:_ehq)?", 1e-4),)
        if case == 7800
        else (),
    )


def _named_tv_compare_options(
    artifact_name: str, case_id: int | None
) -> CompareOptions:
    """Resolve legacy TV-name conventions and SRS/BFW projection comparison rules."""
    if artifact_name.startswith("TV_cuphy_U09-"):
        return CompareOptions(
            rms_rtol=1e-4,
            adjacent_fp16_dataset_patterns=(r"reference_(?:harq|csi1|csi2)LLRs\d+",),
            numerically_real_complex_patterns=(r"reference_Ree\d+",),
        )
    if artifact_name.startswith(("TV_cuphy_U08-", "TV_cuphy_U14-")):
        return _pusch_options(case_id)
    if artifact_name.startswith("HARQ_MIX_UL_"):
        # runSim_multiSlot's UL aggregate contains PUSCH decoder outputs.  As
        # with the channel-specific PUSCH TVs, payload bits have no contract
        # for a PDU that reports tbErr on both sides.
        return _pusch_options(case_id)
    if artifact_name.startswith("UciOnPusch_pcap_example_PUSCH_"):
        # Extracted PCAP UCI LLRs cross an explicit FP16 storage boundary.
        # Optimized accumulation can select the adjacent FP16 bin for a sparse
        # set of values without changing any hard-bit decision.
        return replace(
            _pusch_options(case_id),
            adjacent_fp16_dataset_patterns=(r"reference_(?:harq|csi1|csi2)LLRs\d+",),
        )
    if "_PUSCH_" in artifact_name:
        return _pusch_options(case_id)
    if "SRS" in artifact_name.upper() or (
        case_id is not None and 8000 <= case_id < 9000
    ):
        return CompareOptions(rms_rtol=1e-4, allow_srs_hest_projection_equivalence=True)
    if (
        "_BFW_" in artifact_name
        or artifact_name.startswith("bfw2_TV_")
        or (case_id is not None and 9000 <= case_id < 10000)
    ):
        return CompareOptions(
            rms_rtol=1e-4, allow_bfw_compression_projection_equivalence=True
        )
    return CompareOptions(rms_rtol=1e-4)


def _exact_compare_options(name: str) -> CompareOptions:
    case = _case_id(name)
    if name == "cuPhyChEstCoeffs.h5":
        return CompareOptions(
            rms_rtol=1e-4,
            allow_rkhs_basis_equivalence=True,
        )
    if "DLMIX" in name and case is not None:
        return dlmix_options(name)
    if "ULMIX" in name and case is not None:
        return ulmix_options(name, case)
    if case is not None and 500 <= case < 1000:
        return ulmix_options(name, case)
    if case is not None and case < 500:
        return dlmix_options(name)
    if case is not None and 6000 <= case < 7000:
        return PUCCH_COMPARE_OPTIONS
    if "_PDSCH_" in name and "_CUPHY_" in name:
        return CompareOptions(
            rms_rtol=1e-4,
            matlab_hdf5_fp16_datasets=("Xtf",),
        )
    if case is not None and 7000 <= case < 8000:
        return _pusch_options(case)
    return _named_tv_compare_options(name, case)


def _compare_options(
    name: str,
    *,
    rms_rtol: float | None = None,
    rms_atol: float | None = None,
    strict_dtype: bool = False,
) -> CompareOptions:
    """Return exact semantic rules with optional global floating RMS relaxation."""

    options = _exact_compare_options(name)
    return replace(
        options,
        rms_rtol=options.rms_rtol if rms_rtol is None else rms_rtol,
        zero_ref_atol=options.zero_ref_atol if rms_atol is None else rms_atol,
        strict_dtype=options.strict_dtype or strict_dtype,
    )


def _detail(issues: object) -> str:
    return "; ".join(f"{issue.path}: {issue.reason}" for issue in issues)  # type: ignore[attr-defined]


def _format_duration(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, remaining_seconds = divmod(int(round(seconds)), 60)
    if minutes < 60:
        return f"{minutes}m {remaining_seconds:02d}s"
    hours, remaining_minutes = divmod(minutes, 60)
    return f"{hours}h {remaining_minutes:02d}m {remaining_seconds:02d}s"


def _progress_checkpoints(total: int) -> frozenset[int]:
    if total <= 0:
        return frozenset()
    return frozenset(
        math.ceil(total * percent / 100)
        for percent in (
            *INITIAL_PROGRESS_PERCENTAGES,
            *REMAINING_PROGRESS_PERCENTAGES,
        )
    )


def _artifact_category(name: str) -> str:
    suffix = Path(name).suffix.lower()
    if suffix == ".yaml":
        return "yaml"
    if suffix == ".h5" and "FAPI" in name.upper():
        return "fapi"
    if suffix == ".h5":
        return "cuphy"
    raise ValueError(f"unsupported artifact type: {name}")


def _category_coverage(
    inventory: ArtifactInventory,
    rows: list[dict[str, object]],
) -> dict[str, tuple[int, int, int]]:
    """Return reference, candidate, and mismatching artifact counts by kind."""

    mismatches = set(inventory.reference_missing_from_candidate)
    mismatches.update(inventory.candidate_missing_from_reference)
    mismatches.update(str(row["artifact"]) for row in rows if row["status"] == "FAIL")
    return {
        category: (
            sum(_artifact_category(name) == category for name in inventory.reference),
            sum(_artifact_category(name) == category for name in inventory.candidate),
            sum(_artifact_category(name) == category for name in mismatches),
        )
        for category in ("yaml", "cuphy", "fapi")
    }


def _validate_candidate(
    reference_root: Path,
    candidate: Path,
    rms_rtol: float | None = None,
    rms_atol: float | None = None,
    strict_dtype: bool = False,
) -> dict[str, object]:
    reference = reference_root / candidate.name
    row: dict[str, object] = {
        "artifact": candidate.name,
        "kind": candidate.suffix.removeprefix(".").upper(),
        "reference_set": "current" if reference.is_file() else "missing",
        "status": "FAIL",
        "datasets": "",
        "exact": "",
        "tolerant": "",
        "semantic": "",
        "failures": 1,
        "detail": "",
    }
    if not reference.is_file():
        row["detail"] = "missing MATLAB reference"
    elif candidate.suffix == ".yaml":
        issues = compare_yaml_files(
            reference,
            candidate,
            rms_rtol=EXACT_FLOAT_RTOL if rms_rtol is None else rms_rtol,
            rms_atol=EXACT_FLOAT_ATOL if rms_atol is None else rms_atol,
        )
        row.update(
            failures=len(issues),
            detail=_detail(issues),
            status="PASS" if not issues else "FAIL",
        )
    else:
        stats, issues = compare_h5_files(
            reference,
            candidate,
            _compare_options(
                candidate.name,
                rms_rtol=rms_rtol,
                rms_atol=rms_atol,
                strict_dtype=strict_dtype,
            ),
        )
        row.update(
            datasets=stats.datasets,
            exact=stats.exact,
            tolerant=stats.tolerant,
            semantic=stats.semantic,
            failures=stats.failures,
            detail=_detail(issues),
            status="PASS" if not stats.failures else "FAIL",
        )
    return row


def _estimated_comparison_bytes(reference_root: Path, candidate: Path) -> int:
    """Estimate comparison work from the two artifact sizes."""

    reference = reference_root / candidate.name
    try:
        candidate_bytes = candidate.stat().st_size
    except OSError:
        candidate_bytes = 0
    try:
        reference_bytes = reference.stat().st_size
    except OSError:
        reference_bytes = 0
    return candidate_bytes + reference_bytes


def _comparison_batches(
    reference_root: Path,
    candidates: list[Path],
    workers: int,
) -> list[tuple[Path, ...]]:
    """Create size-aware batches with enough tasks to balance all workers."""

    if not candidates:
        return []
    weighted = sorted(
        (
            (_estimated_comparison_bytes(reference_root, candidate), candidate)
            for candidate in candidates
        ),
        key=lambda item: (-item[0], item[1].name),
    )
    total_bytes = sum(size for size, _candidate in weighted)
    target_batches = max(1, min(len(candidates), workers * TARGET_BATCHES_PER_WORKER))
    target_bytes = max(
        MIN_PARALLEL_BATCH_BYTES,
        min(
            MAX_PARALLEL_BATCH_BYTES,
            math.ceil(total_bytes / target_batches),
        ),
    )
    max_items = max(1, math.ceil(len(candidates) / target_batches))

    batches: list[tuple[Path, ...]] = []
    batch: list[Path] = []
    batch_bytes = 0
    for size, candidate in weighted:
        if batch and (batch_bytes + size > target_bytes or len(batch) >= max_items):
            batches.append(tuple(batch))
            batch = []
            batch_bytes = 0
        batch.append(candidate)
        batch_bytes += size
    if batch:
        batches.append(tuple(batch))
    return batches


def _validate_batch(
    reference_root: Path,
    candidates: tuple[Path, ...],
    rms_rtol: float | None,
    rms_atol: float | None,
    strict_dtype: bool = False,
) -> list[dict[str, object]]:
    return [
        _validate_candidate(
            reference_root=reference_root,
            candidate=candidate,
            rms_rtol=rms_rtol,
            rms_atol=rms_atol,
            strict_dtype=strict_dtype,
        )
        for candidate in candidates
    ]


def _compare_candidate_artifact_batches(
    reference_root: Path,
    candidate_paths: list[Path],
    worker_count: int,
    rms_rtol: float | None,
    rms_atol: float | None,
    record_result: _Callable[[int, dict[str, object]], None],
    strict_dtype: bool = False,
) -> None:
    """Compare candidate artifacts serially or in process batches and record completed rows."""
    if worker_count == 1:
        for candidate_index, candidate in enumerate(candidate_paths, start=1):
            record_result(
                candidate_index,
                _validate_candidate(
                    reference_root=reference_root,
                    candidate=candidate,
                    rms_rtol=rms_rtol,
                    rms_atol=rms_atol,
                    strict_dtype=strict_dtype,
                ),
            )
    else:
        comparison_batches = _comparison_batches(
            reference_root, candidate_paths, worker_count
        )
        with ProcessPoolExecutor(max_workers=worker_count) as executor:
            comparison_futures = [
                executor.submit(
                    _validate_batch,
                    reference_root,
                    batch,
                    rms_rtol,
                    rms_atol,
                    strict_dtype,
                )
                for batch in comparison_batches
            ]
            completed_count = 0
            for completed_future in as_completed(comparison_futures):
                for row in completed_future.result():
                    completed_count += 1
                    record_result(completed_count, row)


def validate(
    reference_root: Path,
    candidate_root: Path,
    suffixes: frozenset[str] = frozenset({".yaml", ".h5"}),
    *,
    show_progress: bool = False,
    workers: int = 1,
    rms_rtol: float | None = None,
    rms_atol: float | None = None,
    strict_dtype: bool = False,
) -> list[dict[str, object]]:
    if workers < 1:
        raise ValueError("workers must be at least 1")
    candidates = sorted(
        path
        for path in candidate_root.iterdir()
        if path.is_file() and path.suffix in suffixes
    )
    started = time.perf_counter()
    total = len(candidates)
    width = max(1, len(str(total)))
    progress_checkpoints = _progress_checkpoints(total)
    batch_started = started
    batch_passed = 0
    batch_failed = 0
    if show_progress and not candidates:
        print("No candidate YAML/H5 artifacts found.", flush=True)

    rows_by_name: dict[str, dict[str, object]] = {}

    def record(index: int, row: dict[str, object]) -> None:
        nonlocal batch_started, batch_passed, batch_failed
        rows_by_name[str(row["artifact"])] = row
        batch_passed += int(row["status"] == "PASS")
        batch_failed += int(row["status"] == "FAIL")
        if show_progress and index in progress_checkpoints:
            now = time.perf_counter()
            batch_seconds = now - batch_started
            elapsed_seconds = now - started
            eta_seconds = elapsed_seconds / index * (total - index)
            percent = 100.0 * index / total
            print(
                f"[{index:{width}d}/{total} {percent:5.1f}%] "
                f"batch_pass={batch_passed} batch_fail={batch_failed} "
                f"| batch={_format_duration(batch_seconds)} "
                f"| elapsed={_format_duration(elapsed_seconds)} "
                f"| ETA={_format_duration(eta_seconds)}",
                flush=True,
            )
            batch_started = now
            batch_passed = 0
            batch_failed = 0

    _compare_candidate_artifact_batches(
        reference_root=reference_root,
        candidate_paths=candidates,
        worker_count=workers,
        rms_rtol=rms_rtol,
        rms_atol=rms_atol,
        record_result=record,
        strict_dtype=strict_dtype,
    )

    return [rows_by_name[candidate.name] for candidate in candidates]


def _markdown_cell(value: object) -> str:
    return str(value).replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def write_markdown_report(
    path: Path,
    csv_path: Path,
    reference_root: Path,
    candidate_root: Path,
    rows: list[dict[str, object]],
    *,
    inventory: ArtifactInventory | None = None,
    preview_limit: int = MARKDOWN_PREVIEW_LIMIT,
) -> None:
    """Write a bounded human-readable companion to the complete CSV report."""

    failed = [row for row in rows if row["status"] == "FAIL"]
    passing = [row for row in rows if row["status"] == "PASS"]
    preview = failed + passing[:preview_limit]
    if inventory is None:
        candidate_names = frozenset(str(row["artifact"]) for row in rows)
        inventory = ArtifactInventory(candidate_names, candidate_names)
    coverage = _category_coverage(inventory, rows)
    csv_link = Path(os.path.relpath(csv_path, start=path.parent)).as_posix()
    lines = [
        "# Regression TV comparison",
        "",
        f"- CSV results: [{csv_path.name}]({csv_link})",
        f"- MATLAB reference: `{reference_root}`",
        f"- LLS candidate: `{candidate_root}`",
        f"- Scope: YAML/H5 artifact inventory in both directories; detailed comparisons for all {len(rows)} candidate artifacts",
        "",
        "## Summary",
        "",
        "| TV kind | Reference | Candidate | Mismatch |",
        "|---|---:|---:|---:|",
        f"| Yaml | {coverage['yaml'][0]} | {coverage['yaml'][1]} | {coverage['yaml'][2]} |",
        f"| cuPHY | {coverage['cuphy'][0]} | {coverage['cuphy'][1]} | {coverage['cuphy'][2]} |",
        f"| FAPI | {coverage['fapi'][0]} | {coverage['fapi'][1]} | {coverage['fapi'][2]} |",
        "",
        "## Failures",
        "",
    ]
    if failed:
        lines.extend(
            f"- `{_markdown_cell(row['artifact'])}`: {_markdown_cell(row['detail'])}"
            for row in failed
        )
    else:
        lines.append("None.")
    lines.extend(
        [
            "",
            "## Artifact preview",
            "",
            f"Showing all {len(failed)} failing artifacts and the first "
            f"{min(len(passing), preview_limit)} passing artifacts. "
            "Use the CSV for the complete result set.",
            "",
            "| Artifact | Kind | Reference | Status | Datasets | Exact | Tolerant | Semantic | Failures | Detail |",
            "|---|---|---|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in preview:
        lines.append(
            "| " + " | ".join(_markdown_cell(row[field]) for field in CSV_FIELDS) + " |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    path.chmod(0o644)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference",
        type=Path,
        required=True,
        help="reference TV directory",
    )
    parser.add_argument(
        "--candidate", type=Path, default=_resolve_workspace() / "GPU_test_input"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="number of artifact-comparison worker processes (default: 4)",
    )
    parser.add_argument("--kind", choices=("all", "yaml", "h5"), default="all")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--markdown-output",
        type=Path,
        help="Markdown preview path (default: --output with an .md suffix)",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="suppress per-artifact progress and timing output",
    )
    parser.add_argument(
        "--rms-rtol",
        type=float,
        default=None,
        help="override the exact policy's relative RMS limit for floating/complex data",
    )
    parser.add_argument(
        "--rms-atol",
        type=float,
        default=None,
        help="add a global absolute RMS fallback for floating/complex data",
    )
    parser.add_argument(
        "--strict-dtype",
        action="store_true",
        help=(
            "fail H5 datasets whose storage dtype differs from the reference; "
            "compound members are matched by name, not field order"
        ),
    )
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.rms_rtol is not None and args.rms_rtol < 0:
        parser.error("--rms-rtol must be nonnegative")
    if args.rms_atol is not None and args.rms_atol < 0:
        parser.error("--rms-atol must be nonnegative")

    suffixes = {
        "all": frozenset({".yaml", ".h5"}),
        "yaml": frozenset({".yaml"}),
        "h5": frozenset({".h5"}),
    }[args.kind]

    try:
        inventory = artifact_inventory(args.reference, args.candidate, suffixes)
        rows = validate(
            args.reference,
            args.candidate,
            suffixes,
            show_progress=not args.no_progress,
            workers=args.workers,
            rms_rtol=args.rms_rtol,
            rms_atol=args.rms_atol,
            strict_dtype=args.strict_dtype,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    args.output.chmod(0o644)
    markdown_output = args.markdown_output or args.output.with_suffix(".md")
    write_markdown_report(
        path=markdown_output,
        csv_path=args.output,
        reference_root=args.reference,
        candidate_root=args.candidate,
        rows=rows,
        inventory=inventory,
    )

    failed = [row for row in rows if row["status"] == "FAIL"]
    coverage = _category_coverage(inventory, rows)
    for row in failed:
        print(f"FAIL {row['artifact']}: {row['detail']}")
    for name in sorted(inventory.reference_missing_from_candidate):
        print(f"FAIL {name}: missing LLS candidate")
    failed_total = sum(category[2] for category in coverage.values())
    print(
        "TV generation reference comparison\n"
        f"Reference: {args.reference}\n"
        f"Candidate: {args.candidate}\n\n"
        "Coverage\n"
        "  Yaml TVs in Reference/Candidate/Mismatch: "
        f"{coverage['yaml'][0]}/{coverage['yaml'][1]}/{coverage['yaml'][2]}\n"
        "  cuPHY TVs in Reference/Candidate/Mismatch: "
        f"{coverage['cuphy'][0]}/{coverage['cuphy'][1]}/{coverage['cuphy'][2]}\n"
        "  FAPI TVs in Reference/Candidate/Mismatch: "
        f"{coverage['fapi'][0]}/{coverage['fapi'][1]}/{coverage['fapi'][2]}\n\n"
        f"Overall result: {'FAIL' if failed_total else 'PASS'}"
    )
    return int(bool(failed_total))


if __name__ == "__main__":
    raise SystemExit(main())
