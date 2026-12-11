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

"""Command parsing and dispatch for aerial_lls.regression.applications.gentv.testCompGenTV_dlmix."""

from __future__ import annotations

import argparse
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from aerial_lls.regression.applications.gentv.testCompGenTV_dlmix import (
        testCompGenTV_dlmix as testCompGenTV_dlmix,
    )


def main(argv: list[str] | None = None) -> int:
    import aerial_lls.regression.applications.gentv.testCompGenTV_dlmix as _service

    parser = argparse.ArgumentParser(description=_service.__doc__)
    parser.add_argument("cases", nargs="*", default=["full"])
    parser.add_argument(
        "--mode",
        choices=("both", "genTV", "genCfg", "testCompliance"),
        default="genTV",
    )
    parser.add_argument("--subset", nargs=2, type=int, default=(0, 1))
    parser.add_argument("--rel-num", type=int, default=10000)
    parser.add_argument("--vary-prb-num", type=int, default=-1)
    parser.add_argument("--workers", type=int, default=1)
    _service.add_gpu_cli_arguments(parser)
    parser.add_argument("--perf-pattern")
    parser.add_argument(
        "--selector-context",
        choices=("numeric", "full", "compact"),
        default=None,
        help="override the selector branch retained from the case selection",
    )
    parser.add_argument("--device")
    parser.add_argument(
        "--execution", dest="fidelity", choices=("exact", "fast"), default="exact"
    )
    parser.add_argument("--precision", choices=("fp32", "fp64"), default="fp64")
    parser.add_argument(
        "--noise-backend",
        choices=("auto", "threefry", "torch"),
        default="threefry",
    )
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--output-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--enable-ue-tv",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="enable UE TV emission (disabled by default, as in LLS)",
    )
    parser.add_argument(
        "--enable-ue-rx",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=("override UE RX; symbolic full defaults to enabled for cuPHY TVs"),
    )
    parser.add_argument(
        "--generate-yaml",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="enable resolved YAML emission (disabled by default, as in LLS)",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("workers must be a positive integer")
    try:
        _service.configure_gpu_cli_arguments(args)
    except ValueError as error:
        parser.error(str(error))

    def run() -> None:
        case_set: object = args.cases
        if len(args.cases) == 1 and args.cases[0] in {"full", "compact"}:
            case_set = args.cases[0]
        try:
            result = _service.testCompGenTV_dlmix(
                case_set,
                args.mode,
                args.subset,
                args.rel_num,
                args.vary_prb_num,
                selectorContext=args.selector_context,
                workers=args.workers,
                output_root=args.output_root,
                _device=args.device,
                _fidelity=args.fidelity,
                _precision=args.precision,
                _noise_backend=args.noise_backend,
                _torch_threads=args.torch_threads,
                _perf_pattern=args.perf_pattern,
                _generate_ue_tv=args.enable_ue_tv,
                _enable_ue_rx=args.enable_ue_rx,
                _generate_yaml=args.generate_yaml,
            )
        except (ValueError, RuntimeError) as error:
            parser.error(str(error))
        if args.mode == "genCfg":
            print(
                f"DLMIX configuration export: cases={result[0]} "
                f"output={args.output_root}"
            )

    if args.output is None:
        run()
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as log:
            with (
                redirect_stdout(_service._Tee(sys.stdout, log)),
                redirect_stderr(_service._Tee(sys.stderr, log)),
            ):
                run()
    return 0


def __getattr__(name: str):
    if name == "testCompGenTV_dlmix":
        from aerial_lls.regression.applications.gentv.testCompGenTV_dlmix import (
            testCompGenTV_dlmix as value,
        )

        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["main", "testCompGenTV_dlmix"]


if __name__ == "__main__":
    raise SystemExit(main())
