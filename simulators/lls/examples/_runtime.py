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

"""Shared runtime-policy arguments for aerial_lls catalog examples."""

from __future__ import annotations

import argparse

from aerial_lls.runtime import ExecutionPolicy


def add_runtime_arguments(
    parser: argparse.ArgumentParser,
    *,
    workload: str,
) -> None:
    """Add direct ``ExecutionPolicy`` options with workload-aware defaults."""

    if workload not in {"gentv", "performance"}:
        raise ValueError(f"unsupported example workload: {workload!r}")
    performance = workload == "performance"
    parser.add_argument(
        "--execution",
        choices=("exact", "fast"),
        default="fast" if performance else "exact",
    )
    parser.add_argument(
        "--precision",
        choices=("fp32", "fp64"),
        default="fp32" if performance else "fp64",
    )
    parser.add_argument(
        "--noise-backend",
        choices=("auto", "threefry", "torch"),
        default="torch" if performance else "threefry",
    )
    parser.add_argument(
        "--execution-mode",
        choices=("auto", "eager", "graph"),
        default="auto",
        help="direct ExecutionPolicy mode (default: auto)",
    )
    parser.add_argument("--torch-threads", type=int, default=1)


def policy_from_args(args: argparse.Namespace) -> ExecutionPolicy:
    """Build the direct public runtime policy selected by an example CLI."""

    return ExecutionPolicy(
        device=args.device,
        fidelity=args.execution,
        precision=args.precision,
        noise_backend=args.noise_backend,
        mode=args.execution_mode,
        torch_threads=args.torch_threads,
    )


def add_scenario_runtime_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the runtime options accepted directly by ``Scenario.run``."""

    parser.add_argument("--execution", choices=("exact", "fast"), default="exact")
    parser.add_argument("--precision", choices=("fp32", "fp64"), default="fp64")
    parser.add_argument(
        "--noise-backend",
        choices=("auto", "threefry", "torch"),
        default="threefry",
    )


def scenario_run_kwargs(args: argparse.Namespace) -> dict[str, str]:
    """Return keyword arguments accepted by the public ``Scenario.run`` API."""

    return {
        "device": args.device,
        "fidelity": args.execution,
        "precision": args.precision,
        "noise_backend": args.noise_backend,
    }


__all__ = [
    "add_runtime_arguments",
    "add_scenario_runtime_arguments",
    "policy_from_args",
    "scenario_run_kwargs",
]
