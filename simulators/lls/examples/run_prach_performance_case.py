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

"""Run one typed aerial_lls PRACH performance case and SNR sweep."""

from __future__ import annotations

import argparse

from _runtime import add_runtime_arguments, policy_from_args

from aerial_lls.prach.catalogs.performance import prach_performance_case


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run one typed aerial_lls PRACH performance case."
    )
    parser.add_argument("case", type=int, nargs="?", default=5001)
    parser.add_argument("--frames", type=int, default=1)
    parser.add_argument("--snr-offset", type=float, nargs="+", default=[0.0])
    parser.add_argument(
        "--false-detection",
        type=int,
        choices=(0, 1),
        default=0,
        help="run false-detection (1) rather than miss-detection (0)",
    )
    parser.add_argument("--device", default="cuda:0")
    add_runtime_arguments(parser, workload="performance")
    args = parser.parse_args(argv)

    case = prach_performance_case(args.case)
    result = case.run(
        frames=args.frames,
        snr_offsets_db=args.snr_offset,
        false_detection=bool(args.false_detection),
        policy=policy_from_args(args),
    )
    mode = "false-detection" if result.false_detection else "miss-detection"
    for point in result.points:
        print(
            f"TC{point.case_id} mode={mode} SNR={point.snr_db:.2f} dB "
            f"total={int(point.total_count.item())} "
            f"false={int(point.false_count.item())} "
            f"miss={int(point.miss_count.item())} "
            f"PFD={float(point.pfd.item()):.6g} "
            f"PMD={float(point.pmd.item()):.6g}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
