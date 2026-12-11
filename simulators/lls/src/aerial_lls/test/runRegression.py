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

"""Command parsing and dispatch for aerial_lls.regression.runRegression."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import NotRequired, TypedDict


class _RegressionOptions(TypedDict):
    """Keyword arguments passed to the reusable regression service."""

    channels: list[str] | tuple[str, ...] | str
    mode: str
    workers: int
    native_threads: int
    workdir: str | Path | None
    dependency_tv_dir: str | Path | None
    runtime_configs: Mapping[str, object] | argparse.Namespace | None
    backend: str
    graph_scope: str
    graph_warmup: int
    plan_cache_mib: int
    require_graph: bool
    report_backend_decisions: bool
    legacy_slot_channel: bool
    performance_groups: NotRequired[list[str] | tuple[str, ...] | str]
    performance_runtime_configs: NotRequired[Mapping[str, object] | None]


def _parser() -> argparse.ArgumentParser:
    import aerial_lls.regression.runRegression as _service

    parser = argparse.ArgumentParser(
        description="Run selected aerial_lls channel regression stages."
    )
    parser.add_argument("--level", type=int, default=3, choices=(0, 1, 2, 3))
    parser.add_argument(
        "--channel", action="append", default=None, metavar="NAME[,NAME...]"
    )
    parser.add_argument(
        "--mode",
        type=str.lower,
        default="all",
        choices=("all", "gentv", "compliance", "performance"),
    )
    parser.add_argument(
        "--performance-group",
        action="append",
        default=None,
        metavar="NAME[,NAME...]",
        help=(
            "performance subset: normal, bler, mmimo, or all; repeat or use "
            "commas (default: all)"
        ),
    )
    parser.add_argument(
        "--workers",
        type=_service._positive_integer,
        default=8,
        metavar="N",
        help="parallel channel/performance case workers (default: 8)",
    )
    parser.add_argument(
        "--native-threads",
        type=_service._positive_integer,
        default=1,
        metavar="N",
        help="native numerical threads per worker (default: 1)",
    )
    parser.add_argument(
        "--contexts-per-gpu",
        type=_service._positive_integer,
        default=2,
        metavar="N",
        help=("explicit maximum long-lived worker contexts per GPU (default: 2)"),
    )
    parser.add_argument(
        "--gpu-ids",
        metavar="LIST|auto|least-loaded",
        default="least-loaded",
        help=(
            "comma-separated GPU IDs assigned round-robin to case workers, "
            "auto to select up to --workers visible GPUs, or least-loaded "
            "to select the GPU count required by workers/context density "
            "(default: four least-loaded GPUs for 8 workers at 2 contexts/GPU)"
        ),
    )
    parser.add_argument("--workdir", type=Path)
    parser.add_argument(
        "--dependency-tv-dir",
        type=Path,
        help="accepted SRS/ULMIX TV directory required by combined BFW cases",
    )
    parser.add_argument("--device")
    parser.add_argument(
        "--execution", dest="fidelity", choices=("exact", "fast"), default="fast"
    )
    parser.add_argument("--precision", choices=("fp32", "fp64"))
    parser.add_argument(
        "--noise-backend",
        choices=("auto", "threefry", "torch"),
        default="auto",
    )
    parser.add_argument("--torch-threads", type=_service._positive_integer, default=1)
    channel_model = parser.add_mutually_exclusive_group()
    channel_model.add_argument(
        "--legacy-slot-channel",
        dest="legacy_slot_channel",
        action="store_true",
        help=(
            "reproduce LLS/MATLAB per-slot TDL state and CFO reset behavior "
            "for PUSCH and PUCCH performance cases (default)"
        ),
    )
    channel_model.add_argument(
        "--continuous-slot-channel",
        dest="legacy_slot_channel",
        action="store_false",
        help=(
            "use physically continuous TDL state and CFO phase across slots "
            "for PUSCH and PUCCH performance cases"
        ),
    )
    parser.set_defaults(legacy_slot_channel=True)
    parser.add_argument(
        "--backend",
        choices=("original", "prepared", "graph", "auto"),
        default="original",
        help=(
            "original, prepared eager, forced CUDA graph, or automatic "
            "selection (default: original)"
        ),
    )
    parser.add_argument("--graph-scope", choices=("stage", "slot"), default="stage")
    parser.add_argument("--graph-warmup", type=int, default=3, metavar="N")
    parser.add_argument(
        "--plan-cache-mib", type=_service._positive_integer, default=1024, metavar="N"
    )
    parser.add_argument("--require-graph", action="store_true")
    parser.add_argument("--report-backend-decisions", action="store_true")
    parser.add_argument("--output", type=Path)
    return parser


def _performance_cli_runtime_config(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> argparse.Namespace:
    """Resolve one performance runtime policy using the existing precision and noise lane rules."""
    precision = args.precision
    noise_backend = args.noise_backend
    if args.fidelity == "exact":
        precision = precision or "fp64"
        if noise_backend == "auto":
            noise_backend = "threefry"
        if precision != "fp64" or noise_backend != "threefry":
            parser.error("the parity lane requires fp64 and Threefry noise")
    else:
        if precision is None:
            precision = "fp64"
        if noise_backend == "auto":
            noise_backend = "threefry"
        if (precision, noise_backend) not in {
            ("fp32", "torch"),
            ("fp32", "threefry"),
            ("fp64", "threefry"),
        }:
            parser.error(
                "the performance lane requires fp32 with Torch or Threefry, or fp64 with Threefry noise"
            )
    return argparse.Namespace(
        device=args.device,
        fidelity=args.fidelity,
        precision=precision,
        noise_backend=noise_backend,
        torch_threads=args.torch_threads,
        backend=args.backend,
        graph_scope=args.graph_scope,
        graph_warmup=args.graph_warmup,
        plan_cache_mib=args.plan_cache_mib,
        require_graph=args.require_graph,
        report_backend_decisions=args.report_backend_decisions,
    )


def _tv_cli_runtime_config(
    parser: argparse.ArgumentParser, args: argparse.Namespace, selected_mode: str
) -> argparse.Namespace:
    """Resolve a non-performance runtime policy and retain exact TV/compliance lane validation."""
    precision = args.precision or "fp64"
    noise_backend = args.noise_backend
    if noise_backend == "auto":
        noise_backend = "threefry"
    if selected_mode in ("gentv", "compliance") and (
        precision != "fp64" or noise_backend != "threefry"
    ):
        parser.error(
            "GenTV/compliance/PERF-pattern TV generation requires fp64 and Threefry noise"
        )
    return argparse.Namespace(
        device=args.device,
        fidelity=args.fidelity,
        precision=precision,
        noise_backend=noise_backend,
        torch_threads=args.torch_threads,
        backend=args.backend,
        graph_scope=args.graph_scope,
        graph_warmup=args.graph_warmup,
        plan_cache_mib=args.plan_cache_mib,
        require_graph=args.require_graph,
        report_backend_decisions=args.report_backend_decisions,
    )


def _resolve_cli(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    import aerial_lls.regression.runRegression as _service

    try:
        _service.validate_workers(args.workers)
        _service.validate_native_threads(args.native_threads)
        _service._normalize_channels(args.channel or ["all"])
        performance_groups = _service._normalize_performance_groups(
            args.performance_group or ["all"]
        )
        args.device, gpu_ids = _service.resolve_cli_device(
            args.device,
            args.gpu_ids,
            workers=args.workers,
            contexts_per_gpu=args.contexts_per_gpu,
        )
        if args.graph_warmup < 0:
            raise ValueError("graph warmup must be non-negative")
        if args.require_graph and args.backend not in ("graph", "auto"):
            raise ValueError("--require-graph requires --backend graph or auto")
    except (TypeError, ValueError) as error:
        parser.error(str(error))
    if args.device == "cpu" and args.require_graph:
        parser.error("--require-graph is unavailable with --device cpu")
    if args.device == "cpu" and args.backend == "graph":
        parser.error("--backend graph is unavailable with --device cpu")
    args.workdir = _service._resolve_workspace(args.workdir)
    selected_modes = _service._selected_modes(args.mode)

    runtime_configs: dict[str, argparse.Namespace] = {}
    performance_runtime_configs: dict[str, argparse.Namespace] = {}
    for selected_mode in selected_modes:
        if selected_mode == "performance":
            for group in performance_groups:
                performance_runtime_configs[group] = _performance_cli_runtime_config(
                    parser, args
                )
            runtime_configs[selected_mode] = performance_runtime_configs[
                performance_groups[0]
            ]
            continue
        runtime_configs[selected_mode] = _tv_cli_runtime_config(
            parser, args, selected_mode
        )

    args.runtime_configs = runtime_configs
    args.performance_groups = performance_groups
    args.performance_runtime_configs = performance_runtime_configs
    args.selected_gpu_ids = gpu_ids
    first_policy = runtime_configs[selected_modes[0]]
    args.precision = first_policy.precision
    args.noise_backend = first_policy.noise_backend


def main(argv: list[str] | None = None) -> int:
    import aerial_lls.regression.runRegression as _service

    parser = _parser()
    args = parser.parse_args(argv)
    _resolve_cli(parser, args)

    def execute() -> int:
        if args.selected_gpu_ids and args.gpu_ids.strip().lower() == "least-loaded":
            print(
                "Least-loaded GPU selection: "
                + ",".join(map(str, args.selected_gpu_ids))
            )
        options = _RegressionOptions(
            channels=args.channel or ["all"],
            mode=args.mode,
            workers=args.workers,
            native_threads=args.native_threads,
            workdir=args.workdir,
            dependency_tv_dir=args.dependency_tv_dir,
            runtime_configs=args.runtime_configs,
            backend=args.backend,
            graph_scope=args.graph_scope,
            graph_warmup=args.graph_warmup,
            plan_cache_mib=args.plan_cache_mib,
            require_graph=args.require_graph,
            report_backend_decisions=args.report_backend_decisions,
            legacy_slot_channel=args.legacy_slot_channel,
        )
        if "performance" in _service._selected_modes(args.mode):
            options.update(
                performance_groups=args.performance_groups,
                performance_runtime_configs=args.performance_runtime_configs,
            )
        result = _service.runRegression(args.level, **options)
        return int(not result.passed)

    if args.output is None:
        return execute()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as log:
        with (
            redirect_stdout(_service._Tee(sys.stdout, log)),
            redirect_stderr(_service._Tee(sys.stderr, log)),
        ):
            return execute()


if __name__ == "__main__":
    raise SystemExit(main())
