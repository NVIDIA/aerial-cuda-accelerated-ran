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

"""Run one typed aerial_lls PUCCH performance case and SNR sweep."""

from __future__ import annotations

import argparse

from _runtime import add_runtime_arguments, policy_from_args

from aerial_lls.pucch.catalogs.performance import pucch_performance_case


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run one typed aerial_lls PUCCH performance case."
    )
    parser.add_argument("case", type=int, nargs="?", default=6211)
    parser.add_argument("--format", type=int, choices=(0, 1, 2, 3), default=2)
    parser.add_argument("--mode", type=int, default=4)
    parser.add_argument("--frames", type=int, default=1)
    parser.add_argument("--snr-offset", type=float, nargs="+", default=[0.0])
    parser.add_argument("--device", default="cuda:0")
    add_runtime_arguments(parser, workload="performance")
    args = parser.parse_args(argv)

    case = pucch_performance_case(
        args.case, format_type=args.format, test_mode=args.mode
    )
    result = case.run(
        frames=args.frames,
        snr_offsets_db=args.snr_offset,
        policy=policy_from_args(args),
    )
    for point in result.points:
        accepted = point.accepted
        print(
            f"TC{point.case_id} format={case.format_type} mode={case.test_mode} "
            f"SNR={point.snr_db:.2f} dB total={accepted.total} "
            f"errors={accepted.errors} Perr={point.error_rate:.6g}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
