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

"""Command parsing and dispatch for aerial_lls.regression.applications.gentv.testCompGenTV_pdsch."""

from __future__ import annotations

import argparse
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from aerial_lls.regression.applications.gentv.testCompGenTV_pdsch import (
        testCompGenTV_pdsch as testCompGenTV_pdsch,
    )


def _parser() -> argparse.ArgumentParser:
    import aerial_lls.regression.applications.gentv.testCompGenTV_pdsch as _service

    parser = argparse.ArgumentParser(description=_service.__doc__)
    parser.add_argument("caseSet", nargs="*", default=None)
    parser.add_argument(
        "--mode", choices=("genTV", "testCompliance", "both"), default=None
    )
    parser.add_argument("--subset", nargs=2, type=int, default=[0, 1])
    parser.add_argument("--rel-num", type=int, default=10000)
    parser.add_argument("--workers", type=_service._positive_integer, default=1)
    _service.add_gpu_cli_arguments(parser)
    parser.add_argument(
        "--compliance-backend", choices=("none", "matlab"), default="none"
    )
    parser.add_argument(
        "--selector-context",
        choices=("numeric", "full", "compact"),
        default=None,
    )
    parser.add_argument("--device")
    parser.add_argument(
        "--execution", dest="fidelity", choices=("exact", "fast"), default=None
    )
    parser.add_argument("--precision", choices=("fp32", "fp64"), default=None)
    parser.add_argument(
        "--noise-backend", choices=("auto", "threefry", "torch"), default=None
    )
    parser.add_argument("--torch-threads", type=_service._positive_integer, default=1)
    parser.add_argument("--output-root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path)
    return parser


def _resolve_arguments(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> argparse.Namespace:
    import aerial_lls.regression.applications.gentv.testCompGenTV_pdsch as _service

    tokens = list(args.caseSet or [])
    legacy_mode = None
    if len(tokens) > 1 and tokens[-1] in {"both", "genTV", "testCompliance"}:
        legacy_mode = tokens.pop()
    selector_source = " ".join(tokens) if tokens else "full"
    try:
        args.caseSet = _service._parse_case_selection(tokens)
    except ValueError as error:
        parser.error(str(error))
    args.mode = args.mode or legacy_mode or "genTV"
    args.fidelity = args.fidelity or "exact"
    args.precision = args.precision or ("fp32" if args.fidelity == "fast" else "fp64")
    args.noise_backend = args.noise_backend or (
        "torch" if args.fidelity == "fast" else "threefry"
    )
    if args.noise_backend == "auto":
        args.noise_backend = "torch" if args.fidelity == "fast" else "threefry"
    args.caseSetLabel = " ".join(tokens) if tokens else "full"
    args.selector_context = _service.selector_context(
        selector_source, args.selector_context
    )
    return args


def main(argv: list[str] | None = None) -> int:
    import aerial_lls.regression.applications.gentv.testCompGenTV_pdsch as _service

    parser = _parser()
    args = _resolve_arguments(parser, parser.parse_args(argv))
    try:
        _service.configure_gpu_cli_arguments(args)
    except ValueError as error:
        parser.error(str(error))

    def run() -> int:
        result = _service._execute(args)
        return int(bool(result[1] or result[3]))

    if args.output is None:
        return run()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as log:
        with (
            redirect_stdout(_service._Tee(sys.stdout, log)),
            redirect_stderr(_service._Tee(sys.stderr, log)),
        ):
            return run()


def __getattr__(name: str):
    if name == "testCompGenTV_pdsch":
        from aerial_lls.regression.applications.gentv.testCompGenTV_pdsch import (
            testCompGenTV_pdsch as value,
        )

        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["main", "testCompGenTV_pdsch"]


if __name__ == "__main__":
    raise SystemExit(main())
