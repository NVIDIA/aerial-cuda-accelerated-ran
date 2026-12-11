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

"""Run one PDSCH performance case through the typed statistical API."""

from __future__ import annotations

import argparse

from _runtime import add_runtime_arguments, policy_from_args

from aerial_lls.pdsch.catalogs.performance import pdsch_performance_case


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run one aerial_lls PDSCH performance case."
    )
    parser.add_argument("case", type=int, nargs="?", default=3001)
    parser.add_argument("--frames", type=int, default=1)
    parser.add_argument("--snr-offset", type=float, nargs="+", default=[0.0])
    parser.add_argument("--device", default="cuda:0")
    add_runtime_arguments(parser, workload="performance")
    args = parser.parse_args(argv)

    result = pdsch_performance_case(args.case).run(
        frames=args.frames,
        snr_offsets_db=tuple(args.snr_offset),
        policy=policy_from_args(args),
    )
    for point in result.points:
        print(
            f"TC{point.case_id}: snr={point.snr_db:.3f} "
            f"offset={point.snr_offset_db:+.3f} "
            f"cber={point.cber:.6g} tber={point.tber:.6g}"
        )
    return int(not result.passed)


if __name__ == "__main__":
    raise SystemExit(main())
