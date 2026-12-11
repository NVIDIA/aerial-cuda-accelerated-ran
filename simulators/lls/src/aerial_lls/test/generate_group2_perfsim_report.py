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

"""Command parsing and dispatch for aerial_lls.regression.applications.reporting.generate_group2_perfsim_report."""

from __future__ import annotations

import argparse
import sys
import traceback
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path


def _parser() -> argparse.ArgumentParser:
    import aerial_lls.regression.applications.reporting.generate_group2_perfsim_report as _service

    parser = argparse.ArgumentParser(description=_service.__doc__)
    parser.add_argument(
        "--test-group",
        type=int,
        choices=tuple(sorted(_service.run_perfsim.TEST_GROUP_CASES)),
        default=1,
        help="performance group to report (default: 1)",
    )
    parser.add_argument(
        "--channel",
        dest="channels",
        action="append",
        choices=("pusch", "pucch", "prach", "pdsch"),
        help="restrict the report to a channel (repeatable)",
    )
    parser.add_argument("--output-log", type=Path, required=True)
    parser.add_argument("--result-json", type=Path)
    parser.add_argument(
        "--doc",
        type=Path,
        default=Path("docs/archive/performance_simulation_report.md"),
        help="generated performance-group Markdown document",
    )
    parser.add_argument(
        "--snr-step",
        type=float,
        default=0.25,
        metavar="DB",
        help="fixed regression grid spacing (must remain 0.25 dB)",
    )
    parser.add_argument(
        "--snr-margin-limit",
        type=float,
        default=10.0,
        metavar="DB",
        help="maximum absolute offset used while extending a stale bracket",
    )
    parser.add_argument("--frames", type=int)
    parser.add_argument(
        "--family-id",
        action="append",
        type=int,
        help="run only the selected performance family (repeatable)",
    )
    parser.add_argument(
        "--case-id",
        action="append",
        type=int,
        help="run only the selected performance case (repeatable)",
    )
    parser.add_argument(
        "--family-frames",
        action="append",
        metavar="ID=FRAMES",
        help="override frames for a family; Family 19 defaults to 959",
    )
    parser.add_argument(
        "--skip-margin-family",
        action="append",
        type=int,
        default=sorted(_service.DEFAULT_MARGIN_SKIP_FAMILIES),
        metavar="ID",
        help="skip additional margin points (default: 6,7,9,10,12,15,20)",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--gpu-ids", default="least-loaded")
    parser.add_argument("--device")
    parser.add_argument(
        "--execution",
        dest="fidelity",
        choices=("exact", "fast"),
        default="fast",
    )
    parser.add_argument("--precision", choices=("fp32", "fp64"), default="fp32")
    parser.add_argument(
        "--noise-backend",
        choices=("threefry", "torch"),
        default="torch",
    )
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument(
        "--backend",
        choices=("original", "prepared", "graph", "auto"),
        default="graph",
        help="optimization backend (default: graph)",
    )
    parser.add_argument("--graph-warmup", type=int, default=1)
    parser.add_argument("--plan-cache-mib", type=int, default=1024)
    parser.add_argument("--require-graph", action="store_true")
    parser.add_argument(
        "--required-only",
        action="store_true",
        help="run only the authored required-SNR point",
    )
    parser.add_argument("--report-backend-decisions", action="store_true")
    parser.add_argument(
        "--test-version",
        choices=("38.104.v16.4", "38.141-1", "38.141-1.v15.14"),
        default="38.104.v16.4",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    import aerial_lls.regression.applications.reporting.generate_group2_perfsim_report as _service

    parser = _parser()
    args = parser.parse_args(argv)
    if args.dry_run:
        try:
            return _service.execute(args)
        except ValueError as error:
            parser.error(str(error))
    args.output_log.parent.mkdir(parents=True, exist_ok=True)
    with args.output_log.open("w", encoding="utf-8", buffering=1) as log:
        with (
            redirect_stdout(_service._Tee(sys.stdout, log)),
            redirect_stderr(_service._Tee(sys.stderr, log)),
        ):
            try:
                return _service.execute(args)
            except Exception:
                traceback.print_exc()
                return 1


if __name__ == "__main__":
    raise SystemExit(main())
