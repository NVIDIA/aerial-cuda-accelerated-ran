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

"""Command parsing and dispatch for aerial_lls.regression.applications.performance.testPerformance_pucch."""

from __future__ import annotations

import argparse
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from aerial_lls.regression.applications.performance.testPerformance_pucch import (
        testPerformance_pucch as testPerformance_pucch,
    )


def main(argv=None):
    import aerial_lls.regression.applications.performance.testPerformance_pucch as _service

    parser = argparse.ArgumentParser(description=_service.__doc__)
    parser.add_argument("caseSet", nargs="*")
    parser.add_argument("--format", type=int, choices=(0, 1, 2, 3), default=1)
    parser.add_argument("--mode", type=int, default=2)
    parser.add_argument("--frames", type=int, default=1)
    parser.add_argument("--snr-offset", default="0")
    parser.add_argument("--rel-num", type=int, default=10000)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--gpu-ids", default="auto")
    parser.add_argument("--device")
    parser.add_argument(
        "--execution", dest="fidelity", choices=("exact", "fast"), default="fast"
    )
    parser.add_argument("--precision", choices=("fp32", "fp64"))
    parser.add_argument(
        "--noise-backend", choices=("auto", "threefry", "torch"), default="auto"
    )
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument(
        "--legacy-slot-channel",
        action="store_true",
        help="reproduce LLS/MATLAB per-slot TDL state and CFO reset behavior",
    )
    parser.add_argument("--test-version", default="38.104.v16.4")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    args.device, _ids = _service.resolve_cli_device(
        args.device, args.gpu_ids, workers=args.workers
    )
    args.precision = args.precision or ("fp32" if args.fidelity == "fast" else "fp64")
    args.noise_backend = (
        ("torch" if args.fidelity == "fast" else "threefry")
        if args.noise_backend == "auto"
        else args.noise_backend
    )
    try:
        cases = _service._parse_cases(
            case_set=args.caseSet or "full",
            fmt=args.format,
            mode=args.mode,
            version=args.test_version,
        )
        offsets = _service._offsets(args.snr_offset)
    except ValueError as error:
        parser.error(str(error))
    run = lambda: _service._execute(
        cases,
        offsets,
        frames=args.frames,
        fmt=args.format,
        mode=args.mode,
        workers=args.workers,
        device=args.device,
        fidelity=args.fidelity,
        precision=args.precision,
        noise_backend=args.noise_backend,
        torch_threads=args.torch_threads,
        legacy_slot_channel=args.legacy_slot_channel,
        version=args.test_version,
    )[1]
    if args.output is None:
        return int(bool(run()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as log:
        with (
            redirect_stdout(_service._Tee(sys.stdout, log)),
            redirect_stderr(_service._Tee(sys.stderr, log)),
        ):
            return int(bool(run()))


def __getattr__(name: str):
    if name == "testPerformance_pucch":
        from aerial_lls.regression.applications.performance.testPerformance_pucch import (
            testPerformance_pucch as value,
        )

        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["main", "testPerformance_pucch"]


if __name__ == "__main__":
    raise SystemExit(main())
