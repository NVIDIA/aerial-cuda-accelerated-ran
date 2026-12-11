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

"""Complete translation of ``nr_matlab/config/updateAlgFlag.m``."""

from __future__ import annotations

from typing import Any as _Any


def _derive_pusch_additional_dmrs_positions(pusch_configuration: _Any) -> float:
    """Derive the existing additional-DMRS-position count, including adjacent-symbol pairing."""
    dmrs_symbol_indices = [
        symbol_index
        for symbol_index, enabled in enumerate(pusch_configuration.DmrsSymbPos)
        if enabled
    ]
    dmrs_symbol_count = len(dmrs_symbol_indices)
    if dmrs_symbol_count > 1:
        if dmrs_symbol_indices[0] == dmrs_symbol_indices[1] - 1:
            additional_positions = dmrs_symbol_count / 2 - 1
        else:
            additional_positions = dmrs_symbol_count - 1
    else:
        additional_positions = 0
    return additional_positions


def updateAlgFlag(SysPar):
    if "pusch" not in SysPar:
        return SysPar

    for pusch in SysPar.pusch:
        add_pos = _derive_pusch_additional_dmrs_positions(pusch)

        number_of_layers = pusch.nrOfLayers
        if add_pos == 0 or number_of_layers > 4:
            SysPar.SimCtrl.alg.TdiMode = 0
            SysPar.SimCtrl.alg.enableCfoEstimation = 0
            SysPar.SimCtrl.alg.enableCfoCorrection = 0
            SysPar.SimCtrl.alg.enableWeightedAverageCfo = 0
            SysPar.SimCtrl.alg.enableToEstimation = 0

        if "enable_static_dynamic_beamforming" not in SysPar.SimCtrl:
            SysPar.SimCtrl.enable_static_dynamic_beamforming = 0
        if SysPar.SimCtrl.enable_static_dynamic_beamforming:
            SysPar.SimCtrl.alg.enableIrc = 1
        if number_of_layers > 4 or (
            SysPar.carrier.Nant_gNB > 8
            and not SysPar.SimCtrl.enable_static_dynamic_beamforming
        ):
            SysPar.SimCtrl.alg.enableIrc = 0
    return SysPar
