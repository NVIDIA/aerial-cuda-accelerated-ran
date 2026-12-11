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

"""Command parsing and dispatch for aerial_lls.regression.applications.performance.testPerformance_pusch."""

from __future__ import annotations

import argparse
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from aerial_lls.regression.applications.performance.testPerformance_pusch import (
        testPerformance_pusch as testPerformance_pusch,
    )


def _normalize_cli_argv(argv: list[str] | None) -> list[str]:
    """Fold an unquoted comma/space SNR list into one argparse value."""

    raw = list(sys.argv[1:] if argv is None else argv)
    normalized: list[str] = []
    index = 0
    while index < len(raw):
        token = raw[index]
        if token != "--snr-offset":
            normalized.append(token)
            index += 1
            continue
        values: list[str] = []
        index += 1
        while (
            index < len(raw) and not raw[index].startswith("--") and raw[index] != "-h"
        ):
            values.append(raw[index])
            index += 1
        normalized.append(f"--snr-offset={' '.join(values)}")
    return normalized


def _parser() -> argparse.ArgumentParser:
    import aerial_lls.regression.applications.performance.testPerformance_pusch as _service

    parser = argparse.ArgumentParser()
    parser.add_argument("caseSet", nargs="*", default=None)
    parser.add_argument("--mode", type=int, default=0)
    parser.add_argument("--frames", type=_service._positive_integer, default=1)
    parser.add_argument("--snr-offset", default="0")
    parser.add_argument("--snr-db-margin", type=float, default=None, metavar="RATE")
    parser.add_argument("--snr-margin-tber", type=float, default=None, metavar="RATE")
    parser.add_argument("--rel-num", type=int, default=10000)
    parser.add_argument("--workers", type=_service._positive_integer, default=1)
    parser.add_argument(
        "--gpu-ids",
        metavar="LIST|auto",
        help=(
            "comma-separated GPU IDs assigned round-robin to case/SNR "
            "workers, or auto to select up to --workers visible GPUs"
        ),
    )
    parser.add_argument("--device")
    parser.add_argument("--execution", dest="fidelity", choices=("exact", "fast"))
    parser.add_argument("--precision", choices=("fp32", "fp64"))
    parser.add_argument(
        "--noise-backend", choices=("auto", "threefry", "torch"), default="auto"
    )
    parser.add_argument("--torch-threads", type=_service._positive_integer, default=1)
    parser.add_argument(
        "--legacy-slot-channel",
        action="store_true",
        help="reproduce LLS/MATLAB per-slot TDL state and CFO reset behavior",
    )
    parser.add_argument("--output", type=Path)
    return parser


def _resolve(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> argparse.Namespace:
    import aerial_lls.regression.applications.performance.testPerformance_pusch as _service

    try:
        args.case_set = _service._parse_cases(list(args.caseSet or []), args.mode)
    except ValueError as error:
        parser.error(str(error))
    try:
        args.snr_offsets = _service._parse_snr_offsets(args.snr_offset)
        args.margin_target = _service.resolve_margin_target(
            args.snr_db_margin, args.snr_margin_tber
        )
        args.margin_target = _service.validate_margin_request(
            args.margin_target, args.snr_offsets
        )
    except ValueError as error:
        parser.error(str(error))
    try:
        args.device, gpu_ids = _service.resolve_cli_device(
            args.device, args.gpu_ids, workers=args.workers
        )
    except ValueError as error:
        parser.error(str(error))
    args.fidelity = args.fidelity or "exact"
    if args.precision is None:
        args.precision = "fp32" if args.fidelity == "fast" else "fp64"
    if args.noise_backend == "auto":
        args.noise_backend = "torch" if args.fidelity == "fast" else "threefry"
    return args


def main(argv: list[str] | None = None) -> int:
    import aerial_lls.regression.applications.performance.testPerformance_pusch as _service

    parser = _parser()
    args = _resolve(parser, parser.parse_args(_normalize_cli_argv(argv)))
    if args.output is None:
        return _service._run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as log:
        with (
            redirect_stdout(_service._Tee(sys.stdout, log)),
            redirect_stderr(_service._Tee(sys.stderr, log)),
        ):
            return _service._run(args)


def __getattr__(name: str):
    if name == "testPerformance_pusch":
        from aerial_lls.regression.applications.performance.testPerformance_pusch import (
            testPerformance_pusch as value,
        )

        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["main", "testPerformance_pusch"]


if __name__ == "__main__":
    raise SystemExit(main())
