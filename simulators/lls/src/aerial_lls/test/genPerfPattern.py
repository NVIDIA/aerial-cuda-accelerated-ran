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

"""Command parsing and dispatch for aerial_lls.regression.launch_patterns.genPerfPattern."""

from __future__ import annotations

import argparse
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    import aerial_lls.regression.launch_patterns.genPerfPattern as _service

    parser = argparse.ArgumentParser(description=_service.__doc__)
    parser.add_argument("case_set", nargs="*")
    parser.add_argument("--mode", choices=("genTV", "genCfg", "both"), default="genTV")
    parser.add_argument("--channel", action="append", dest="channels")
    parser.add_argument("--no-exec", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--native-threads", type=int, default=1)
    parser.add_argument("--gpu-ids", default="auto")
    parser.add_argument("--workdir", type=Path)
    parser.add_argument("--device")
    parser.add_argument(
        "--execution", dest="fidelity", choices=("exact", "fast"), default="exact"
    )
    parser.add_argument("--precision", choices=("fp32", "fp64"), default="fp64")
    parser.add_argument(
        "--noise-backend", choices=("auto", "threefry", "torch"), default="threefry"
    )
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        case_set = _service._parse_cli_case_set(args.case_set)
        channels = [
            name
            for value in (args.channels or ["allChannels"])
            for name in value.split(",")
            if name
        ]
        gpu_ids = _service.configure_gpu_ids(args.gpu_ids, workers=args.workers)
        device = args.device or (f"cuda:{gpu_ids[0]}" if gpu_ids else "cuda:0")
        if args.mode == "genTV" and (
            args.fidelity != "exact"
            or args.precision != "fp64"
            or args.noise_backend not in {"auto", "threefry"}
        ):
            raise ValueError("PERF-pattern GenTV requires exact/fp64/Threefry")
    except (TypeError, ValueError) as error:
        parser.error(str(error))

    def run() -> None:
        try:
            _service.genPerfPattern(
                case_set,
                channels,
                int(not args.no_exec),
                workers=args.workers,
                mode=args.mode,
                native_threads=args.native_threads,
                workdir=args.workdir,
                device=device,
                fidelity=args.fidelity,
                precision=args.precision,
                noise_backend=(
                    "threefry" if args.noise_backend == "auto" else args.noise_backend
                ),
                torch_threads=args.torch_threads,
                gpu_ids=gpu_ids,
            )
        except (RuntimeError, TypeError, ValueError) as error:
            parser.error(str(error))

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


if __name__ == "__main__":
    raise SystemExit(main())
