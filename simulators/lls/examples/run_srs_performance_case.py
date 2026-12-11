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

"""Run one typed aerial_lls SRS performance case and SNR sweep."""

from __future__ import annotations

import argparse

from _runtime import add_runtime_arguments, policy_from_args

from aerial_lls.srs.performance import run_srs_performance_sweep


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run one typed aerial_lls SRS performance case."
    )
    parser.add_argument("case", type=int, nargs="?", default=8001)
    parser.add_argument("--frames", type=int, default=1)
    parser.add_argument("--snr-offset", type=float, nargs="+", default=[0.0])
    parser.add_argument("--channel", default="AWGN")
    parser.add_argument("--device", default="cuda:0")
    add_runtime_arguments(parser, workload="performance")
    args = parser.parse_args(argv)

    points = run_srs_performance_sweep(
        args.case,
        tuple(args.snr_offset),
        frames=args.frames,
        channel_type=args.channel,
        policy=policy_from_args(args),
    )
    for point in points:
        print(
            f"TC{args.case} channel={args.channel} "
            f"offset={point.offset_db:+.2f} dB frames={args.frames} "
            f"detected={int(point.detected)} "
            f"SNR-RMSE={point.snr_error_db:.6g} dB "
            f"timing-RMSE={point.timing_error_microseconds:.6g} us "
            f"Hest-error={point.hest_error_db:.6g} dB"
        )
    return int(any(not point.detected for point in points))


if __name__ == "__main__":
    raise SystemExit(main())
