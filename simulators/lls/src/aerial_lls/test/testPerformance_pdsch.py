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

"""Command parsing and dispatch for aerial_lls.regression.applications.performance.testPerformance_pdsch."""

from __future__ import annotations

import argparse
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from aerial_lls.regression.applications.performance.testPerformance_pdsch import (
        testPerformance_pdsch as testPerformance_pdsch,
    )


def _normalize_cli_argv(argv):
    """Fold an unquoted, comma-separated SNR list into one argparse value."""

    raw = list(sys.argv[1:] if argv is None else argv)
    normalized = []
    index = 0
    while index < len(raw):
        token = raw[index]
        if token != "--snr-offset":
            normalized.append(token)
            index += 1
            continue
        values = []
        index += 1
        while (
            index < len(raw) and not raw[index].startswith("--") and raw[index] != "-h"
        ):
            values.append(raw[index])
            index += 1
        normalized.append(f"--snr-offset={' '.join(values)}")
    return normalized


def main(argv=None) -> int:
    import aerial_lls.regression.applications.performance.testPerformance_pdsch as _service

    parser = argparse.ArgumentParser(
        description="Run LLS PDSCH performance simulations.",
    )
    parser.add_argument(
        "caseSet",
        nargs="*",
        default=None,
        help="case number(s), inclusive range(s), or full/compact/selected",
    )
    parser.add_argument("--mode", type=int, default=0, help="PDSCH test mode")
    parser.add_argument("--frames", type=int, default=1, help="number of frames")
    parser.add_argument(
        "--snr-offset",
        default="0",
        help="one or more comma- or space-separated SNR offsets",
    )
    parser.add_argument(
        "--snr-db-margin",
        type=float,
        default=None,
        metavar="RATE",
        help="print an SNR dB margin report at the target error rate",
    )
    parser.add_argument(
        "--snr-margin-tber",
        type=float,
        default=None,
        metavar="RATE",
        help="legacy alias for --snr-db-margin",
    )
    parser.add_argument("--rel-num", type=int, default=10000)
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="parallel workers for independent test cases",
    )
    parser.add_argument(
        "--gpu-ids",
        metavar="LIST|auto",
        help=(
            "comma-separated GPU IDs assigned round-robin to case workers, "
            "or auto to select up to --workers visible GPUs"
        ),
    )
    _service.add_runtime_arguments(parser)
    _service.add_console_output_argument(parser)
    args = parser.parse_args(_normalize_cli_argv(argv))
    try:
        args.device, gpu_ids = _service.resolve_cli_device(
            args.device, args.gpu_ids, workers=args.workers
        )
    except ValueError as error:
        parser.error(str(error))
    with _service.console_output_log(args.output):
        runtime = _service.runtime_config_from_namespace(args, workload="performance")
        with runtime.activated():
            try:
                case_set = _service._parse_case_set(args.caseSet or "selected")
                snr_offsets = _service._parse_snr_offsets(args.snr_offset)
                margin_offsets = (
                    snr_offsets if isinstance(snr_offsets, list) else [snr_offsets]
                )
                margin_target = _service.resolve_margin_target(
                    args.snr_db_margin, args.snr_margin_tber
                )
                _service._validate_snr_margin_request(
                    target=margin_target,
                    pdsch_mode=args.mode,
                    batch_mode=0,
                    offsets=margin_offsets,
                )
            except ValueError as error:
                parser.error(str(error))

            kwargs = {
                "relNum": args.rel_num,
                "workers": args.workers,
                "_worker_runtime": {
                    "device": str(runtime.device),
                    "fidelity": runtime.fidelity,
                    "precision": runtime.precision,
                    "noise_backend": runtime.noise_backend,
                    "torch_threads": runtime.torch_threads,
                    "backend": runtime.backend,
                    "graph_scope": runtime.graph_scope,
                    "graph_warmup": runtime.graph_warmup,
                    "plan_cache_mib": runtime.plan_cache_mib,
                    "require_graph": runtime.require_graph,
                    "report_backend_decisions": (runtime.report_backend_decisions),
                },
            }
            if args.snr_db_margin is not None:
                kwargs["snr_db_margin"] = margin_target
            elif args.snr_margin_tber is not None:
                kwargs["snr_margin_tber"] = margin_target
            total, failed, *_ = _service.testPerformance_pdsch(
                case_set, snr_offsets, args.frames, args.mode, **kwargs
            )
    return int(failed or total == 0)


def __getattr__(name: str):
    if name == "testPerformance_pdsch":
        from aerial_lls.regression.applications.performance.testPerformance_pdsch import (
            testPerformance_pdsch as value,
        )

        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["main", "testPerformance_pdsch"]


if __name__ == "__main__":
    raise SystemExit(main())
