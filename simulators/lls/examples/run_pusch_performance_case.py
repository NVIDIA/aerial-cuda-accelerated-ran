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

"""Run one typed aerial_lls PUSCH performance case and SNR sweep."""

from __future__ import annotations

import argparse

from _runtime import add_runtime_arguments, policy_from_args

from aerial_lls.pusch.catalogs.performance import pusch_performance_case


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run one typed aerial_lls PUSCH performance case."
    )
    parser.add_argument("case", type=int, nargs="?", default=7001)
    parser.add_argument("--frames", type=int, default=1)
    parser.add_argument("--snr-offset", type=float, nargs="+", default=[0.0])
    parser.add_argument("--device", default="cuda:0")
    add_runtime_arguments(parser, workload="performance")
    args = parser.parse_args(argv)

    case = pusch_performance_case(args.case)
    result = case.run(
        frames=args.frames,
        snr_offsets_db=args.snr_offset,
        policy=policy_from_args(args),
    )
    acceptance = case.acceptance
    failed = False
    for point in result.points:
        point_failed = acceptance.failed(point)
        failed = failed or point_failed
        if acceptance.maximum_cfo_error_hz is not None:
            metrics = (
                f"CFO-error={float(point.cfo_error_hz.item()):.6g} Hz "
                f"timing-error={float(point.timing_error_microseconds.item()):.6g} us "
                f"SINR-error={float(point.sinr_error_db.item()):.6g} dB "
                f"post-EQ-SINR-error="
                f"{float(point.post_eq_sinr_error_db.item()):.6g} dB"
            )
        else:
            metric = {
                "TBER": point.tber,
                "CSI1 BER": point.csi1_ber,
                "CSI2 BER": point.csi2_ber,
            }[acceptance.metric]
            metrics = (
                f"{acceptance.metric}={float(metric.item()):.6g} "
                f"limit={acceptance.maximum_error_rate:.6g}"
            )
        print(
            f"TC{point.case_id} SNR={point.snr_db:.2f} dB "
            f"{metrics} passed={int(not point_failed)}"
        )
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
