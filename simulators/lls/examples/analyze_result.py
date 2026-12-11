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

"""Inspect metrics and tensor locations through aerial_lls's common analysis API."""

from __future__ import annotations

import argparse

from _runtime import add_scenario_runtime_arguments, scenario_run_kwargs

from aerial_lls.pusch.catalogs.gentv import pusch_gentv_case


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run one PUSCH case and inspect its common result analysis."
    )
    parser.add_argument("case", type=int, nargs="?", default=7201)
    parser.add_argument("--device", default="cuda:0")
    add_scenario_runtime_arguments(parser)
    args = parser.parse_args(argv)

    result = pusch_gentv_case(args.case).scenario.run(**scenario_run_kwargs(args))
    for analysis in result.analysis:
        print(f"channel={analysis.channel}")
        for name, metric in analysis.metric_map.items():
            print(
                f"metric {name}={metric.materialize()} producer_device={metric.device}"
            )
        for view in analysis.received_iq:
            print(
                f"IQ {view.name}: shape={tuple(view.shape)} "
                f"dtype={view.dtype} device={view.device}"
            )
        for view in analysis.channel_estimates:
            print(
                f"Hest {view.name}: shape={tuple(view.shape)} "
                f"dtype={view.dtype} device={view.device}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
