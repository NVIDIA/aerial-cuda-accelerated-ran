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

"""Shared parsing helpers for the canonical RUNSIM commands."""

from __future__ import annotations

import argparse
import os
from contextlib import contextmanager
from pathlib import Path
from threading import RLock
from typing import Generator

from aerial_lls.regression.output import Tee as Tee
from aerial_lls.runtime import ExecutionPolicy
from aerial_lls.runtime.numerical_policy import RuntimeConfig

_WORKING_DIRECTORY_LOCK = RLock()


@contextmanager
def working_directory(path: Path | None) -> Generator[Path, None, None]:
    # The translated configuration readers still resolve a small number of
    # assets relative to CWD. Until those leaf readers accept an explicit
    # root, make the compatibility boundary process-exclusive and reversible.
    with _WORKING_DIRECTORY_LOCK:
        destination = Path.cwd() if path is None else path.expanduser().resolve()
        destination.mkdir(parents=True, exist_ok=True)
        previous = Path.cwd()
        os.chdir(destination)
        try:
            yield destination
        finally:
            os.chdir(previous)


def execution_policy(args: argparse.Namespace) -> ExecutionPolicy:
    runtime = RuntimeConfig.create(
        device=args.device,
        fidelity=args.fidelity,
        precision=args.precision,
        noise_backend=args.noise_backend,
        torch_threads=args.torch_threads,
        workload="gentv",
    )
    return ExecutionPolicy(
        device=str(getattr(runtime, "device", args.device)),
        fidelity=getattr(runtime, "fidelity", args.fidelity),
        precision=getattr(runtime, "precision", args.precision),
        noise_backend=getattr(runtime, "noise_backend", args.noise_backend),
        torch_threads=int(getattr(runtime, "torch_threads", args.torch_threads)),
    )


def add_runtime_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--workdir", type=Path)
    parser.add_argument("--device", default="cuda:0")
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
    parser.add_argument("--output", type=Path)


__all__ = [
    "Tee",
    "add_runtime_arguments",
    "execution_policy",
    "working_directory",
]
