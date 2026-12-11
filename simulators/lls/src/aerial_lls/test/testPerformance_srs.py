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

"""Command parsing and dispatch for aerial_lls.regression.applications.performance.testPerformance_srs."""

from __future__ import annotations

import argparse
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from aerial_lls.regression.applications.performance.testPerformance_srs import (
        testPerformance_srs as testPerformance_srs,
    )


def main(argv=None):
    import aerial_lls.regression.applications.performance.testPerformance_srs as _service

    parser = argparse.ArgumentParser(description=_service.__doc__)
    parser.add_argument("caseSet", nargs="*")
    parser.add_argument("--channel", default="AWGN")
    parser.add_argument("--frames", type=int, default=1)
    parser.add_argument("--snr-offset", nargs="+", type=float, default=[0.0])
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
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    args.device, _ids = _service.resolve_cli_device(
        args.device, args.gpu_ids, workers=args.workers
    )
    cases = _service._parse(args.caseSet or "full")
    run = lambda: _service.testPerformance_srs(
        caseSet=cases,
        chanType=args.channel,
        N_frame=args.frames,
        SNR_offset=args.snr_offset,
        workers=args.workers,
        _device=args.device,
        _fidelity=args.fidelity,
        _precision=args.precision,
        _noise_backend=args.noise_backend,
        _torch_threads=args.torch_threads,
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
    if name == "testPerformance_srs":
        from aerial_lls.regression.applications.performance.testPerformance_srs import (
            testPerformance_srs as value,
        )

        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["main", "testPerformance_srs"]


if __name__ == "__main__":
    raise SystemExit(main())
