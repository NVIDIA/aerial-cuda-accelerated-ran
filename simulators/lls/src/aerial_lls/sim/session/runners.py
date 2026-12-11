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

"""Public direct runners over behavior-validated prepared workflows."""

from __future__ import annotations

import torch

from aerial_lls.runtime import ExecutionPolicy
from aerial_lls.sim.topology.entities import RadioLink

from ..errors import UnsupportedExecutionModeError
from ..result import PuschResult, pusch_result_from_workflow
from ..topology.channels import Pusch
from ..topology.config import Carrier, Grid
from ..topology.mapping import resolve_pusch_config
from .session import SimulationSession


def run_pusch_slot(
    pusch: Pusch,
    carrier: Carrier,
    *,
    grid: Grid | None = None,
    tb_payload: torch.Tensor | None = None,
    device: torch.device | str = "cuda:0",
    fidelity: str = "exact",
    precision: str = "fp64",
    radio_link: RadioLink | None = None,
    gnb_antennas: int | None = None,
) -> PuschResult:
    """Run the accepted single-slot PUSCH workflow on the selected device."""

    selected_grid = Grid() if grid is None else grid
    selected_device = torch.device(device)
    if fidelity != "exact" or precision != "fp64":
        raise UnsupportedExecutionModeError(
            "TC7201 requires fidelity='exact' and precision='fp64'"
        )
    config = resolve_pusch_config(
        pusch,
        carrier,
        selected_grid,
        radio_link=radio_link,
        gnb_antennas=gnb_antennas,
    )
    policy = ExecutionPolicy(
        device=str(selected_device), fidelity="exact", precision="fp64"
    )
    with SimulationSession(policy) as session:
        execution = session.run_pusch(config, tb_payload)
        return pusch_result_from_workflow(config, execution.accepted)


__all__ = ["run_pusch_slot"]
