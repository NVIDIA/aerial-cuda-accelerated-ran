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

"""Generate the full native SRS/DMRS/CSI-RS curve campaign, or print its plan."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from .artifacts import write_results
from .config import FAMILIES, CampaignConfig
from .results import read_result


def parse_snr(values: list[str]) -> tuple[float, ...]:
    """Parse explicit dB values or an inclusive start:step:stop range."""
    if len(values) == 1 and ":" in values[0]:
        parts = values[0].split(":")
        if len(parts) != 3:
            raise ValueError("SNR range must be start:step:stop")
        start, step, stop = map(float, parts)
        if (
            not all(map(math.isfinite, (start, step, stop)))
            or step <= 0
            or stop < start
        ):
            raise ValueError("SNR range needs finite start <= stop and positive step")
        intervals = (stop - start) / step
        if not math.isfinite(intervals) or not math.isclose(
            intervals, round(intervals), abs_tol=1e-9
        ):
            raise ValueError("SNR range must include its stop coordinate exactly")
        if intervals > 10000:
            raise ValueError("SNR range exceeds 10001 points")
        resolved = tuple(start + step * index for index in range(round(intervals) + 1))
    else:
        resolved = tuple(map(float, values))
    if (
        not resolved
        or not all(map(math.isfinite, resolved))
        or len(set(resolved)) != len(resolved)
    ):
        raise ValueError("SNR coordinates must be finite, nonempty and unique")
    return resolved


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--plan",
        action="store_true",
        help="print exact curve coordinates without simulation",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--replot",
        type=Path,
        help="render a saved canonical full result or summary without simulation",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--summary",
        action="store_true",
        help="the replot input is an explicitly marked summary",
    )
    parser.add_argument("--channel-model")
    parser.add_argument("--precision", choices=("fp32", "fp64"))
    parser.add_argument("--slots-per-drop", type=int)
    parser.add_argument("--snr-reference", choices=("received", "transmit"))
    parser.add_argument("--backend", choices=("torch", "gpu3gppchan"))
    parser.add_argument(
        "--devices",
        nargs="+",
        default=["cpu"],
        help="cpu, or CUDA devices such as cuda:0 cuda:1",
    )
    parser.add_argument(
        "--chunk-size", type=int, default=25, help="independent drops per checkpoint"
    )
    parser.add_argument("--families", nargs="+", choices=FAMILIES)
    parser.add_argument("--bs-rx", nargs="+", type=int)
    parser.add_argument("--ue-rx", nargs="+", type=int)
    parser.add_argument("--csirs-bs-tx", nargs="+", type=int)
    parser.add_argument("--layers", nargs="+", type=int)
    parser.add_argument("--cyclic-shifts", nargs="+", type=int)
    parser.add_argument("--srs-estimators", nargs="+")
    parser.add_argument("--dmrs-estimators", dest="dmrs_estimators", nargs="+")
    parser.add_argument(
        "--dmrs-patterns", nargs="+", help="zero-based patterns: 2 2,11 2,7,11"
    )
    parser.add_argument(
        "--snr", nargs="+", help="explicit values or --snr=-10:5:30 (default)"
    )
    parser.add_argument("--drops", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--speed-kmph", type=float)
    parser.add_argument("--resource-blocks", type=int)
    parser.add_argument("--bootstrap-replicates", type=int)
    parser.add_argument("--estimator-backend", choices=("eager", "graph"))
    return parser


def _options(args: argparse.Namespace):
    excluded = {
        "output_dir",
        "plan",
        "resume",
        "devices",
        "chunk_size",
        "replot",
        "overwrite",
        "summary",
    }
    options = {
        k: v for k, v in vars(args).items() if k not in excluded and v is not None
    }
    for name in (
        "families",
        "bs_rx",
        "ue_rx",
        "csirs_bs_tx",
        "layers",
        "cyclic_shifts",
        "srs_estimators",
        "dmrs_estimators",
    ):
        if name in options:
            options[name] = tuple(options[name])
    if "snr" in options:
        options["snr_db"] = parse_snr(options.pop("snr"))
    if "dmrs_patterns" in options:
        options["dmrs_patterns"] = tuple(
            tuple(map(int, s.split(","))) for s in options["dmrs_patterns"]
        )
    return options


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        options = _options(args)
        if args.replot is not None:
            if (
                options
                or args.plan
                or args.resume
                or args.devices != ["cpu"]
                or args.chunk_size != 25
            ):
                parser.error("--replot cannot be combined with simulation options")
            if args.output_dir is None:
                parser.error("--output-dir is required for replotting")
            paths = write_results(
                read_result(args.replot, summary=args.summary),
                args.output_dir,
                overwrite=args.overwrite,
                summary=args.summary,
            )
            print(
                f"Results: {paths.get('json', paths['summary'])}\nCurves: {paths['png']}"
            )
            return 0
        if args.summary:
            parser.error("--summary requires --replot")
        if args.overwrite:
            parser.error(
                "--overwrite is for replotting; use --resume or a new campaign directory"
            )
        config = CampaignConfig(**options)
        if args.plan:
            print(
                json.dumps(
                    dict(manifest=config.manifest(), curves=config.curve_coordinates()),
                    indent=2,
                    allow_nan=False,
                )
            )
            return 0
        if args.output_dir is None:
            parser.error("--output-dir is required unless --plan is selected")
        from .campaign import run_campaign

        paths = run_campaign(
            config,
            args.output_dir,
            devices=tuple(args.devices),
            chunk_size=args.chunk_size,
            resume=args.resume,
            progress=lambda message: print(message, file=sys.stderr, flush=True),
        )
    except (ValueError, OSError, ImportError, RuntimeError) as error:
        parser.error(str(error))
    print(f"Results: {paths['json']}\nAggregate tables: {paths['summary']}")
    if "runtime" in paths:
        print(f"Runtime calibration: {paths['runtime']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
