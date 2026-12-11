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

"""Run a two-slot PUSCH HARQ schedule in one state-owning session."""

from __future__ import annotations

import argparse

from _runtime import add_scenario_runtime_arguments, scenario_run_kwargs

from aerial_lls import Carrier, Grid, Pusch, Scenario


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run a contiguous two-slot aerial_lls PUSCH HARQ scenario."
    )
    parser.add_argument("--device", default="cuda:0")
    add_scenario_runtime_arguments(parser)
    args = parser.parse_args(argv)

    common = {
        "rnti": 1,
        "mcs": 1,
        "mcs_table": 1,
        "prb": range(273),
        "layers": 1,
        "harq_process_id": 0,
    }
    scenario = Scenario(
        carrier=Carrier(mu=1, n_id_cell=0),
        grid=Grid(n_re=3276, n_sym=14, n_ant=4, fft_size=4096),
        channels=(
            Pusch(
                **common,
                allocation_id="pusch-new-data",
                slot_offset=0,
                new_data_indicator=1,
                redundancy_version=0,
            ),
            Pusch(
                **common,
                allocation_id="pusch-retransmission",
                slot_offset=1,
                new_data_indicator=0,
                redundancy_version=2,
            ),
        ),
    )
    result = scenario.run(**scenario_run_kwargs(args))
    print(f"slots={len(result.execution_slots)} allocations={len(result.allocations)}")
    for slot in result.execution_slots:
        allocation = slot.allocations[0]
        print(
            f"slot={slot.slot_index} allocation={allocation.allocation_id} "
            f"channel={allocation.channel}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
