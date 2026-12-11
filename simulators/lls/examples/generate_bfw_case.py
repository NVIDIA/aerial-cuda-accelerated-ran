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

"""Generate one aerial_lls BFW case through the typed real-time catalog."""

from __future__ import annotations

import argparse
from pathlib import Path

from _runtime import add_runtime_arguments, policy_from_args

from aerial_lls.bfw.catalogs.gentv import bfw_gentv_case


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate one typed aerial_lls BFW GenTV case."
    )
    parser.add_argument("case", type=int, nargs="?", default=9000)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument(
        "--dependency-tv-dir",
        type=Path,
        help="accepted SRS/ULMIX GPU_test_input directory for a combined case",
    )
    add_runtime_arguments(parser, workload="gentv")
    args = parser.parse_args(argv)

    case = bfw_gentv_case(args.case)
    output_root = args.output_root or Path(f"/tmp/aerial_lls/bfw_{case.case_id}")
    execution = case.run(
        policy=policy_from_args(args),
        dependency_tv_dir=args.dependency_tv_dir,
    )
    artifacts = case.emit_tv(execution, output_root)

    print(
        f"TC{case.case_id}: passed={int(execution.passed)} "
        f"placements={execution.accepted.placements}"
    )
    for path in artifacts.paths:
        print(path)
    return int(not execution.passed)


if __name__ == "__main__":
    raise SystemExit(main())
