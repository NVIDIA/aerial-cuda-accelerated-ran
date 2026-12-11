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

"""Command parsing and dispatch for aerial_lls.regression.applications.gentv.testCompGenTV_bfw."""

from __future__ import annotations

import argparse
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from aerial_lls.regression.applications.gentv.testCompGenTV_bfw import (
        testCompGenTV_bfw as testCompGenTV_bfw,
    )


def main(argv=None):
    import aerial_lls.regression.applications.gentv.testCompGenTV_bfw as _service

    parser = argparse.ArgumentParser(description=_service.__doc__)
    parser.add_argument("caseSet", nargs="*")
    parser.add_argument("--mode", choices=("genTV",), default="genTV")
    parser.add_argument("--subset", nargs=2, type=int, default=(0, 1))
    parser.add_argument("--workers", type=int, default=1)
    _service.add_gpu_cli_arguments(parser)
    parser.add_argument("--device")
    parser.add_argument(
        "--execution", dest="fidelity", choices=("exact", "fast"), default="exact"
    )
    parser.add_argument("--precision", choices=("fp32", "fp64"), default="fp64")
    parser.add_argument(
        "--noise-backend", choices=("auto", "threefry", "torch"), default="threefry"
    )
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--output-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--dependency-tv-dir",
        type=Path,
        help="accepted LLS SRS or ULMIX GPU_test_input directory",
    )
    parser.add_argument(
        "--expand-dependencies",
        action="store_true",
        help="generate combined SRS/ULMIX and load-only BFW dependencies like LLS",
    )
    parser.add_argument(
        "--target-snr-db",
        type=float,
        nargs="+",
        help="DL target SNR: one scalar or one value per UE in stable UE order",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        _service.configure_gpu_cli_arguments(args)
    except ValueError as error:
        parser.error(str(error))
    args.label = " ".join(args.caseSet) if args.caseSet else "full"
    args.caseSet = _service._parse(args.caseSet)
    args.noise_backend = (
        "threefry" if args.noise_backend == "auto" else args.noise_backend
    )
    run = lambda: int(bool(sum(_service._execute(args)[1::2])))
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
    if name == "testCompGenTV_bfw":
        from aerial_lls.regression.applications.gentv.testCompGenTV_bfw import (
            testCompGenTV_bfw as value,
        )

        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["main", "testCompGenTV_bfw"]


if __name__ == "__main__":
    raise SystemExit(main())
