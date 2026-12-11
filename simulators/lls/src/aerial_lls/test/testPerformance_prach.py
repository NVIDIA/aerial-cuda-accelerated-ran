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

"""Command parsing and dispatch for aerial_lls.regression.applications.performance.testPerformance_prach."""

from __future__ import annotations

import argparse
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import TYPE_CHECKING

from aerial_lls.test.testPerformance_pusch import _normalize_cli_argv

if TYPE_CHECKING:
    from aerial_lls.regression.applications.performance.testPerformance_prach import (
        testPerformance_prach as testPerformance_prach,
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run aerial_lls PRACH performance simulations."
    )
    parser.add_argument("caseSet", nargs="*", default=None)
    parser.add_argument("--frames", type=int, default=1)
    parser.add_argument("--snr-offset", default="0")
    parser.add_argument("--false-detection", type=int, choices=(0, 1), default=0)
    parser.add_argument("--snr-db-margin", type=float, default=None)
    parser.add_argument("--rel-num", type=int, default=10000)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--snr-batch-size", choices=("auto", "1", "2", "4"), default="auto"
    )
    parser.add_argument("--gpu-ids", metavar="LIST|auto")
    parser.add_argument("--device")
    parser.add_argument("--execution", dest="fidelity", choices=("exact", "fast"))
    parser.add_argument("--precision", choices=("fp32", "fp64"))
    parser.add_argument(
        "--noise-backend", choices=("auto", "threefry", "torch"), default="auto"
    )
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--output", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    import aerial_lls.regression.applications.performance.testPerformance_prach as _service

    parser = _parser()
    args = parser.parse_args(_normalize_cli_argv(argv))
    if args.output is None:
        return _service._main(args, parser)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as log:
        with (
            redirect_stdout(_service._Tee(sys.stdout, log)),
            redirect_stderr(_service._Tee(sys.stderr, log)),
        ):
            return _service._main(args, parser)


def __getattr__(name: str):
    if name == "testPerformance_prach":
        from aerial_lls.regression.applications.performance.testPerformance_prach import (
            testPerformance_prach as value,
        )

        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["main", "testPerformance_prach"]


if __name__ == "__main__":
    raise SystemExit(main())
