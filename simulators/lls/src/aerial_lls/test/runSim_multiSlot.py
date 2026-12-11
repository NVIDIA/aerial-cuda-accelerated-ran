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

"""Run an LLS YAML multi-slot schedule in aerial_lls."""

from __future__ import annotations

import argparse
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from aerial_lls.regression.runsim_application import (
        runSim_multiSlot as runSim_multiSlot,
    )


def main(argv: list[str] | None = None) -> int:
    import aerial_lls.regression.runsim_application as _service
    from aerial_lls.test._runsim_command import (
        Tee,
        add_runtime_arguments,
        execution_policy,
        working_directory,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("schedule", type=Path)
    parser.add_argument("--tv-name")
    add_runtime_arguments(parser)
    args = parser.parse_args(argv)
    if args.torch_threads < 1:
        parser.error("--torch-threads must be positive")
    policy = execution_policy(args)

    def invoke() -> tuple[int, list[Any], list[Any], Any]:
        return _service.runSim_multiSlot(args.schedule, args.tv_name, _policy=policy)

    with working_directory(args.workdir):
        if args.output is None:
            return int(bool(invoke()[0]))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as stream:
            tee = Tee(sys.stdout, stream)
            with redirect_stdout(tee), redirect_stderr(tee):
                return int(bool(invoke()[0]))


def __getattr__(name: str):
    if name == "runSim_multiSlot":
        from aerial_lls.regression.runsim_application import runSim_multiSlot as value

        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["main", "runSim_multiSlot"]


if __name__ == "__main__":
    raise SystemExit(main())
