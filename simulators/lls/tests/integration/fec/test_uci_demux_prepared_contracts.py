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

"""Prepared CPU/CUDA and NumPy execution preserve the part0/part2 routing contracts."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from aerial_lls.common.gold import build_Gold_sequence
from aerial_lls.pusch.compute_uciOnPuschMux_descriptor import (
    compute_uciOnPuschMux_descriptor,
)
from aerial_lls.pusch.uciUlschDemuxDescram_part0 import (
    prepare_uci_demux_part0_state,
    uciUlschDemuxDescram_part0,
    uciUlschDemuxDescram_part0_torch,
)
from aerial_lls.pusch.uciUlschDemuxDescram_part2 import (
    prepare_uci_demux_part2_state,
    uciUlschDemuxDescram_part2,
    uciUlschDemuxDescram_part2_torch,
)


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)]
)
@pytest.mark.parametrize(
    "control",
    [
        (0, 0, 4, 4, 4, 32, 2, 1),
        (1, 2, 4, 4, 4, 32, 2, 1),
        (2, 4, 4, 4, 4, 32, 2, 1),
        (3, 6, 4, 4, 4, 32, 2, 1),
        (3, 30, 4, 4, 4, 32, 2, 1),
        (1, 2, 4, 4, 4, 32, 1, 1),
        (1, 2, 4, 4, 4, 32, 1, 0),
        (1, 2, 4, 0, 0, 0, 2, 1),
    ],
)
def test_prepared_demux_preserves_numpy_routes_and_dynamic_sch_growth(device, control):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    n_harq, harq, reserved, csi1, csi2, sch, cdm, data = control
    descriptor = compute_uciOnPuschMux_descriptor(
        nPrb=1,
        nDataSym=2,
        symIdx_data=[2, 3],
        symIdx_dmrs=[1],
        nl=1,
        Qm=2,
        G_harq=harq,
        G_harq_rvd=reserved,
        G_csi1=csi1,
        G_csi2=csi2,
        G_sch=sch,
        nHarqBits=n_harq,
        N_id=17,
        n_rnti=23,
        numDmrsCdmGrpsNoData=cdm,
        isDataPresent=data,
    )
    length = 72 if cdm == 1 else 48
    values = (np.arange(length, dtype=np.float64) * 7 - 23) / 4
    csi_payload = 1 if n_harq == 1 else 2
    expected0 = uciUlschDemuxDescram_part0(
        harq_LLR_descr=np.zeros(descriptor.G_harq),
        csi1_LLR_descr=np.zeros(csi1),
        ulsch_LLR_descr=np.zeros(sch),
        eqOutLLRs=values,
        nBitsHarq=n_harq,
        nBitsCsi1=csi_payload,
        uciOnPuschDeMuxDescr=descriptor,
        numDmrsCdmGrpsNoData=cdm,
        isDataPresent=data,
    )
    expected2 = uciUlschDemuxDescram_part2(
        csi2_LLR_descr=np.zeros(csi2),
        ulsch_LLR_descr=np.zeros(sch),
        eqOutLLRs=values,
        uciOnPuschDeMuxDescr=descriptor,
        nBitsCsi2=csi_payload,
        numDmrsCdmGrpsNoData=cdm,
        isDataPresent=data,
    )
    state0 = prepare_uci_demux_part0_state(
        input_length=length,
        nBitsHarq=n_harq,
        nBitsCsi1=csi_payload,
        uciOnPuschDeMuxDescr=descriptor,
        numDmrsCdmGrpsNoData=cdm,
        harq_length=descriptor.G_harq,
        csi1_length=csi1,
        ulsch_length=sch,
        device=device,
    )
    state2 = prepare_uci_demux_part2_state(
        input_length=length,
        nBitsCsi2=csi_payload,
        uciOnPuschDeMuxDescr=descriptor,
        numDmrsCdmGrpsNoData=cdm,
        csi2_length=csi2,
        ulsch_length=sch,
        device=device,
    )
    source = torch.as_tensor(values, device=device)
    actual0 = uciUlschDemuxDescram_part0_torch(source, state0)
    actual2 = uciUlschDemuxDescram_part2_torch(source, state2)
    for actual, expected in zip(
        (*actual0, *actual2), (*expected0, *expected2), strict=True
    ):
        assert str(actual.device) == device and actual.dtype == torch.float64
        np.testing.assert_array_equal(actual.cpu().numpy(), expected)


@pytest.mark.parametrize("csi1_payload", (1, 2))
def test_csi1_assigned_resource_also_writes_sch_without_data(csi1_payload):
    # Every data RE is assigned CSI1. Part0 still writes SCH for each RE,
    # even when data is absent and its requested buffer length is zero.
    def grid(count, stride=1):
        return SimpleNamespace(nRes=count, ReStride=stride, rmBufferOffset=0)

    descriptor = SimpleNamespace(
        nBitsPerRe=2,
        nResPerSym=2,
        nDataSym=1,
        nDmrsSym=1,
        symIdx_data=[1],
        symIdx_dmrs=[0],
        n_rnti=17,
        N_id=23,
        qam=2,
        nl=1,
        harqPunctFlag=0,
        G_harq=0,
        harqReGrids=[grid(0), grid(0)],
        rvdHarqReGrids=[grid(0), grid(0)],
        csi1ReGrids=[grid(0), grid(2)],
        schReGrids=[grid(0, 2), grid(2)],
    )
    values = np.array([2.0, 3.0, 5.0, 7.0])
    signs = 1 - 2 * build_Gold_sequence(17 * 2**15 + 23, 4).astype(np.int16).reshape(-1)
    csi_signs = np.repeat(signs[::2], 2) if csi1_payload == 1 else signs
    expected = (np.empty(0), values * csi_signs, values * signs)
    numpy_outputs = uciUlschDemuxDescram_part0(
        np.empty(0),
        np.empty(0),
        np.empty(0),
        values,
        0,
        csi1_payload,
        descriptor,
        2,
        0,
    )
    state = prepare_uci_demux_part0_state(
        values.size,
        0,
        csi1_payload,
        descriptor,
        2,
        device="cpu",
    )
    torch_outputs = uciUlschDemuxDescram_part0_torch(torch.from_numpy(values), state)
    for numpy_value, torch_value, expected_value in zip(
        numpy_outputs, torch_outputs, expected, strict=True
    ):
        np.testing.assert_array_equal(numpy_value[:, 0], expected_value)
        np.testing.assert_array_equal(torch_value[:, 0].numpy(), expected_value)
