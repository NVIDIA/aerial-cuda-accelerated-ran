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

"""Command parsing and dispatch for aerial_lls.validation.validate_runregression."""

from __future__ import annotations

import argparse
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    import aerial_lls.validation.validate_runregression as _service

    parser = argparse.ArgumentParser(description=_service.__doc__)
    parser.add_argument(
        "--mode",
        required=True,
        choices=("gentv", "performance"),
        help="compare generated TVs or performance reports",
    )
    parser.add_argument(
        "--fidelity",
        required=True,
        choices=("exact", "fast", "numerical-fast"),
        help=(
            "exact parity or fast semantic parity with relaxed floating/complex "
            "RMS limits; numerical-fast is a compatibility alias for fast GenTV"
        ),
    )
    parser.add_argument(
        "--reference",
        required=True,
        type=Path,
        help=(
            "reference GPU_test_input directory, or performance report file "
            "when --mode performance"
        ),
    )
    parser.add_argument(
        "--candidate",
        required=True,
        type=Path,
        help=(
            "candidate GPU_test_input directory, or performance report file "
            "when --mode performance"
        ),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="number of GenTV comparison workers; unused for performance (default: 4)",
    )
    parser.add_argument("--output", required=True, type=Path, help="CSV output path")
    parser.add_argument(
        "--markdown-output",
        type=Path,
        help="Markdown output path (default: --output with an .md suffix)",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="suppress exact GenTV artifact progress",
    )
    parser.add_argument(
        "--numeric-rms-rtol",
        type=float,
        default=1e-3,
        help="numerical-fast relative RMS acceptance threshold (default: 1e-3)",
    )
    parser.add_argument(
        "--numeric-zero-atol",
        type=float,
        default=1e-7,
        help="numerical-fast absolute RMS threshold near zero (default: 1e-7)",
    )
    parser.add_argument(
        "--acceptance-level",
        type=int,
        choices=(1,),
        help=(
            "fail closed against the packaged canonical campaign inventory "
            "before comparing artifacts"
        ),
    )
    parser.add_argument(
        "--strict-dtype",
        action="store_true",
        help=(
            "GenTV only: fail H5 datasets whose storage dtype differs from the "
            "reference; compound members are matched by name, not field order"
        ),
    )
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.numeric_rms_rtol < 0 or args.numeric_zero_atol < 0:
        parser.error("numerical-fast tolerances must be nonnegative")
    if args.fidelity == "numerical-fast" and args.mode != "gentv":
        parser.error("--fidelity numerical-fast is supported only with --mode gentv")
    if args.acceptance_level is not None and args.mode != "gentv":
        parser.error("--acceptance-level is supported only with --mode gentv")
    if args.strict_dtype and args.mode != "gentv":
        parser.error("--strict-dtype is supported only with --mode gentv")
    markdown_output = args.markdown_output or args.output.with_suffix(".md")

    if args.mode == "gentv" and args.fidelity == "exact":
        return _service._run_exact_gentv(
            args.reference,
            args.candidate,
            workers=args.workers,
            output=args.output,
            markdown_output=markdown_output,
            show_progress=not args.no_progress,
            acceptance_level=args.acceptance_level,
            strict_dtype=args.strict_dtype,
        )
    if args.mode == "gentv" and args.fidelity in ("fast", "numerical-fast"):
        return _service._run_exact_gentv(
            args.reference,
            args.candidate,
            workers=args.workers,
            output=args.output,
            markdown_output=markdown_output,
            show_progress=not args.no_progress,
            fidelity="fast",
            rms_rtol=args.numeric_rms_rtol,
            rms_atol=args.numeric_zero_atol,
            acceptance_level=args.acceptance_level,
            strict_dtype=args.strict_dtype,
        )
    try:
        return _service._run_summary_mode(
            mode=args.mode,
            fidelity=args.fidelity,
            reference=args.reference,
            candidate=args.candidate,
            workers=args.workers,
            output=args.output,
            markdown_output=markdown_output,
        )
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
