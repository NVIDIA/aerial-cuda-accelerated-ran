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

"""Command parsing and dispatch for aerial_lls.regression.applications.performance.run_perfsim."""

from __future__ import annotations

import argparse
import sys
import traceback
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path


def _parser() -> argparse.ArgumentParser:
    import aerial_lls.regression.applications.performance.run_perfsim as _service

    parser = argparse.ArgumentParser(description=_service.__doc__)
    parser.add_argument(
        "--level",
        type=int,
        choices=(0, 1, 2),
        help="run the Table 2 campaign suite: 0=all, 1=Sections 4/7 and MMSE 5.1/6.1-6.4, 2=Sections 4/7",
    )
    parser.add_argument(
        "--level-output-dir",
        type=Path,
        help="directory for per-campaign logs and JSON (default: unique temporary directory)",
    )
    parser.add_argument(
        "--test-group",
        "--testGroup",
        dest="test_group",
        type=int,
        choices=tuple(_service.TEST_GROUP_CASES),
        default=1,
        help=(
            "case group: 1=Release-16 gNB conformance, "
            "2=CDLA Mode 7 (required: estimated channel with 20-slot SRS; "
            "other campaigns: full known/estimated 1- and 20-slot set), "
            "3=PUSCH Mode-10 UL measurement accuracy, "
            "4=PUSCH Mode-11 AWGN BLER boundary qualification"
        ),
    )
    parser.add_argument(
        "--campaign",
        choices=(
            "required",
            "required-snr",
            "estimation-error",
            "fixed-offset",
            "margin-regression",
            "adaptive-margin",
            "mcs-search",
            "required-mcs",
            "post-sinr",
            "post-snr",
            "snr-search",
            "srs-nmse",
        ),
        default=None,
        help=(
            "SNR campaign to run (default: required for Group 1; "
            "required-snr for Groups 2-4)"
        ),
    )
    parser.add_argument(
        "--channel",
        action="append",
        choices=("pusch", "pucch", "prach", "pdsch"),
        help="channel to run; repeat to select multiple (default: all)",
    )
    parser.add_argument(
        "--case",
        action="append",
        help="case ID, comma list, or inclusive range",
    )
    parser.add_argument(
        "--family",
        action="append",
        help="test-family ID, comma list, or inclusive range",
    )
    parser.add_argument(
        "--frame-plan",
        choices=("statistical", "selected"),
        default="statistical",
        help=(
            "frame-count plan: statistical confidence plan (default) or "
            "documented selected ten-error plan"
        ),
    )
    parser.add_argument("--frames", type=int, help="override recommended frames")
    parser.add_argument(
        "--pusch-allocation-prbs",
        type=int,
        metavar="PRBS",
        help="Group-3 estimation-error/post-SINR allocation width; keep the carrier grid and BWP",
    )
    parser.add_argument(
        "--family-frames",
        action="append",
        metavar="ID=FRAMES",
        help="override frames for one family; repeat for multiple families",
    )
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--relative-half-width", type=float, default=0.20)
    parser.add_argument("--snr-offset", type=float, default=0.0)
    parser.add_argument(
        "--mcs-snr-db",
        action="append",
        nargs="+",
        metavar="DB",
        help=(
            "absolute SNR points for MCS search, post-SNR, or SRS NMSE; accept comma-separated "
            "values or repeat the option (default: -6:6:30 dB)"
        ),
    )
    parser.add_argument(
        "--mcs-scope",
        choices=("per-ue", "ue-group"),
        default="per-ue",
        help=(
            "Group-2 MCS-search scope: independent per-UE bounds (default) "
            "or one common MCS accepted only when every UE passes"
        ),
    )
    parser.add_argument(
        "--snr-step",
        type=float,
        default=0.25,
        metavar="DB",
        help="fixed margin-regression grid spacing (default: 0.25 dB)",
    )
    parser.add_argument(
        "--snr-margin-from-log",
        type=Path,
        metavar="BASELINE_LOG",
        help=(
            "continue a completed zero-offset run with an adaptive per-case "
            "SNR-margin search"
        ),
    )
    parser.add_argument(
        "--snr-margin-step",
        type=float,
        default=0.25,
        metavar="DB",
        help="fine SNR resolution for margin search (default: 0.25 dB)",
    )
    parser.add_argument(
        "--snr-margin-coarse-step",
        type=float,
        default=1.0,
        metavar="DB",
        help="initial SNR-offset increment for bracketing (default: 1 dB)",
    )
    parser.add_argument(
        "--snr-margin-limit",
        type=float,
        default=10.0,
        metavar="DB",
        help="maximum absolute offset searched (default: 10 dB)",
    )
    parser.add_argument(
        "--snr-search-mcs",
        type=int,
        choices=range(28),
        metavar="MCS",
        help=("override the authored table-2 MCS for a Group-2 required-SNR search"),
    )
    parser.add_argument(
        "--required-snr-mcs",
        type=int,
        choices=range(28),
        metavar="MCS",
        help=(
            "table-2 MCS for Group-2 required-SNR qualification; MCS other "
            "than the authored 10 requires --group2-boundaries-json"
        ),
    )
    parser.add_argument(
        "--snr-search-tber-reduction",
        choices=("worst-ue", "mean-ue"),
        default="worst-ue",
        help=(
            "Group-2 required-SNR acceptance reduction across per-UE TBERs "
            "(default: worst-ue)"
        ),
    )
    parser.add_argument(
        "--skip-margin-family",
        action="append",
        type=int,
        default=[6, 7, 9, 10, 12, 15, 20],
        metavar="ID",
        help="skip fixed margin points for a family (repeatable)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="parallel performance workers (default: 4)",
    )
    parser.add_argument(
        "--gpu-ids",
        metavar="LIST|auto|least-loaded",
        default="least-loaded",
        help=(
            "worker GPU IDs; least-loaded samples utilization and free memory "
            "and selects four eligible GPUs for the default four workers "
            "(default: least-loaded)"
        ),
    )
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
        "--srs-channel-estimator",
        choices=tuple(_service.SRS_ESTIMATOR_SELECTORS),
        help="SRS estimator for Group-2 required-SNR, SNR-search, or post-SNR cases (default: MMSE)",
    )
    parser.add_argument("--report-backend-decisions", action="store_true")
    parser.add_argument(
        "--perfect-channel",
        action="store_true",
        help=(
            "use the TC7992 genie channel/equalizer profile for Group 3 "
            "MCS search, SNR search, or required-SNR qualification"
        ),
    )
    parser.add_argument(
        "--post-sinr-channel",
        choices=("both", "estimated", "perfect"),
        default="estimated",
        help=(
            "Group 3 post-SINR channel profiles (default: estimated); run "
            "perfect once, independently of the estimated-channel estimator"
        ),
    )
    parser.add_argument(
        "--pusch-channel-estimator",
        choices=(*_service.PUSCH_ESTIMATOR_SELECTORS, "perfect"),
        default=None,
        help=(
            "Group-3 PUSCH estimator: MMSE (default), RKHS, DFT, or perfect; "
            "perfect selects the perfect-channel profile for required-SNR, "
            "MCS search, required-MCS, SNR search, or post-SINR"
        ),
    )
    parser.add_argument(
        "--group3-boundaries-json",
        type=Path,
        help="optional DFT or perfect-channel SNR-search result overriding stored Group 3 boundaries",
    )
    parser.add_argument(
        "--group2-boundaries-json",
        type=Path,
        help="matching Group-2 SNR-search result for required-SNR qualification",
    )
    parser.add_argument(
        "--legacy-slot-channel",
        action="store_true",
        help=(
            "opt into LLS/MATLAB per-slot TDL resets; the default, including "
            "test group 2, is the physically continuous channel model"
        ),
    )
    parser.add_argument(
        "--test-version",
        choices=("38.104.v16.4", "38.141-1", "38.141-1.v15.14"),
        default="38.104.v16.4",
    )
    parser.add_argument("--dry-run", action="store_true", help="print the plan only")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument(
        "--output",
        "--output-log",
        dest="output",
        type=Path,
        help="record the complete command output for later analysis",
    )
    parser.add_argument(
        "--result-json",
        type=Path,
        help=(
            "write campaign results as JSON; Group 3 required-MCS and Group 4 "
            "required-SNR read choices or boundaries from completed search JSON"
        ),
    )
    parser.add_argument(
        "--qualification-json",
        type=Path,
        help="Group 3 required-MCS qualification output (default: alongside the search JSON)",
    )
    parser.add_argument(
        "--update-doc",
        type=Path,
        help="replace a generated performance-results Markdown document",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    import aerial_lls.regression.applications.performance.run_perfsim as _service

    parser = _parser()
    args = parser.parse_args(argv)
    args._raw_argv = sys.argv[1:] if argv is None else argv
    if args.level is None and args.level_output_dir is not None:
        parser.error("--level-output-dir requires --level")
    run = _service._main if args.level is None else _service._run_level
    if args.level is None and args.campaign == "required-mcs":
        from aerial_lls.test.verify_group3_mcs import main as verifier

        def run_required_mcs(
            arguments: argparse.Namespace, command_parser: argparse.ArgumentParser
        ) -> int:
            return _service._main(
                arguments, command_parser, required_mcs_verifier=verifier
            )

        run = run_required_mcs
    if args.output is None:
        return run(args, parser)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", buffering=1) as log:
        with (
            redirect_stdout(_service._Tee(sys.stdout, log)),
            redirect_stderr(_service._Tee(sys.stderr, log)),
        ):
            try:
                return run(args, parser)
            except Exception:
                traceback.print_exc()
                return 1


if __name__ == "__main__":
    raise SystemExit(main())
