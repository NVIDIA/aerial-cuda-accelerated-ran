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

"""Command parsing and dispatch for aerial_lls.regression.applications.performance.tune_prach_thr0."""

from __future__ import annotations

import argparse
import sys
import traceback
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path


def _parser() -> argparse.ArgumentParser:
    import aerial_lls.regression.applications.performance.tune_prach_thr0 as _service

    parser = argparse.ArgumentParser(description=_service.__doc__)
    parser.add_argument("--miss-frames", type=int, default=959)
    parser.add_argument("--false-frames", type=int, default=951)
    parser.add_argument("--threshold-min", type=float, default=1.0)
    parser.add_argument("--threshold-max", type=float, default=14.0)
    parser.add_argument("--threshold-step", type=float, default=0.1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--gpu-ids", default="auto")
    parser.add_argument("--device")
    parser.add_argument(
        "--execution", dest="fidelity", choices=("exact", "fast"), default="fast"
    )
    parser.add_argument("--precision", choices=("fp32", "fp64"), default="fp32")
    parser.add_argument(
        "--noise-backend", choices=("threefry", "torch"), default="torch"
    )
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--output-log", type=Path)
    parser.add_argument("--output-json", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    import aerial_lls.regression.applications.performance.tune_prach_thr0 as _service

    parser = _parser()
    args = parser.parse_args(argv)
    if args.output_log is None:
        return _service._main(args, parser)
    args.output_log.parent.mkdir(parents=True, exist_ok=True)
    with args.output_log.open("w", encoding="utf-8", buffering=1) as log:
        with (
            redirect_stdout(_service._Tee(sys.stdout, log)),
            redirect_stderr(_service._Tee(sys.stderr, log)),
        ):
            try:
                return _service._main(args, parser)
            except Exception:
                traceback.print_exc()
                return 1


if __name__ == "__main__":
    raise SystemExit(main())
