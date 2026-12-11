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

"""Run a standalone DL case or accepted mixed-downlink slot."""

from __future__ import annotations

import argparse

from _runtime import add_scenario_runtime_arguments, scenario_run_kwargs

from aerial_lls import Scenario


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run one typed aerial_lls downlink Scenario."
    )
    parser.add_argument("channel", choices=("ssb", "pdcch", "pdsch", "csirs", "dlmix"))
    parser.add_argument("case", type=int)
    parser.add_argument("--device", default="cuda:0")
    add_scenario_runtime_arguments(parser)
    args = parser.parse_args(argv)

    scenario = Scenario.from_case(args.channel, args.case)
    result = scenario.run(**scenario_run_kwargs(args))
    print(
        f"TC{args.case}: slots={len(result.execution_slots)} "
        f"allocations={len(result.allocations)}"
    )
    for allocation in result.allocations:
        print(
            f"{allocation.allocation_id}: channel={allocation.channel} "
            f"ue={allocation.ue_id}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
