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

"""Real PDSCH maps and messages share one PDU compression description."""

from __future__ import annotations

import importlib

import numpy as np
import pytest

from aerial_lls.interop.matlab.structure import struct

fronthaul = importlib.import_module("aerial_lls.fronthaul.genFhMsgParams")


def _fronthaul_inputs(allocation, cdm_groups, modulation):
    carrier = struct(N_sc=48, N_grid_size_mu=4, numTxPort=2)
    dmrs_symbols = [0] * 14
    dmrs_symbols[2] = 1
    pdu = struct(
        type="pdsch",
        resourceAlloc=allocation,
        rbBitmap=[0b1011],
        rbStart=0,
        BWPStart=0,
        rbSize=4,
        StartSymbolIndex=2,
        NrOfSymbols=2,
        DmrsSymbPos=dmrs_symbols,
        qamModOrder=modulation,
        numDmrsCdmGrpsNoData=cdm_groups,
        powerControlOffset=8,
        powerControlOffsetSS=1,
        dmrsPorts=[0, 0, 0, 0, 0, 0, 1, 1],
    )
    remap = np.zeros((48, 14))
    remap[12:18, 3] = 1
    return [pdu], struct(), carrier, remap


@pytest.mark.parametrize("allocation", [0, 1])
@pytest.mark.parametrize("cdm_groups", [1, 2])
@pytest.mark.parametrize("modulation", [2, 6])
def test_map_and_message_consumers_borrow_pdu_compression(
    monkeypatch, allocation, cdm_groups, modulation
):
    inputs = _fronthaul_inputs(allocation, cdm_groups, modulation)
    observed = []
    scalers = []
    owner = fronthaul._add_pdsch_messages

    def add_messages(**kwargs):
        scalers.append(kwargs["qamScaler"])
        return owner(**kwargs)

    monkeypatch.setattr(fronthaul, "_add_pdsch_messages", add_messages)
    names = (
        "_populate_pdsch_dmrs_resource_map",
        "_append_pdsch_dmrs_fronthaul_messages",
        "_populate_pdsch_data_resource_map",
        "_append_pdsch_data_fronthaul_messages",
    )

    def instrument(function):
        def observe(**kwargs):
            compression = kwargs["compression"]
            assert compression.qam_scalers is scalers[0]
            if observed:
                assert compression is observed[0]
            observed.append(compression)
            return function(**kwargs)

        return observe

    for name in names:
        monkeypatch.setattr(fronthaul, name, instrument(getattr(fronthaul, name)))
    messages, maps, _modulation_list = fronthaul.genFhMsgParams(*inputs)
    assert len(observed) == 8  # data/DMRS map/message calls for each of two ports
    assert messages
    allocated = [0, 1, 3] if allocation == 0 else [0, 1, 2, 3]
    for rb in allocated:
        for port in [0, 1]:
            assert maps[rb][2][port]["nMask"] == (2 if cdm_groups == 1 else 1)
            assert maps[rb][3][port]["udIqWidth"] == modulation // 2
    assert all(message.numPrbc > 0 for message in messages)
