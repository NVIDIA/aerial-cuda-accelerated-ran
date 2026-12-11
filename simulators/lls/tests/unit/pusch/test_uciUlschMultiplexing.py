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

"""NumPy/device multiplexing and wide host-route index contracts."""

import numpy as np
import pytest
import torch

from aerial_lls.pusch.uciUlschMultiplexing import uciUlschMultiplexing


def _arguments(control):
    harq, reserved, csi1, csi2, sch, cdm, data = control
    payloads = [
        ((np.arange(n) * 7 + index) % 2).astype(np.int16)
        for index, n in enumerate((harq, csi1, csi2, sch))
    ]
    return [
        harq,
        reserved,
        csi1,
        csi2,
        sch,
        *payloads,
        3,
        [2, 3],
        [1],
        1,
        1,
        2,
        1,
        cdm,
        data,
    ]


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)]
)
@pytest.mark.parametrize(
    "control",
    [
        (6, 0, 4, 4, 34, 2, 1),
        (2, 4, 4, 4, 40, 2, 1),
        (2, 4, 4, 4, 52, 1, 1),
        (2, 4, 44, 0, 0, 2, 0),
    ],
)
def test_device_multiplexing_preserves_numpy_codeword_and_all_index_fields(
    device, control
):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    arguments = _arguments(control)
    expected, expected_indices = uciUlschMultiplexing(*arguments)
    for position in range(5, 9):
        arguments[position] = torch.as_tensor(
            arguments[position], device=device, dtype=torch.uint8
        )
    actual, indices = uciUlschMultiplexing(*arguments)
    assert str(actual.device) == device and actual.dtype == torch.uint8
    np.testing.assert_array_equal(actual.cpu().numpy(), expected)
    assert set(indices) == {
        "ackInd",
        "csi1Ind",
        "ackRvdCsi2Ind",
        "csi2Ind",
        "ackRvdUlschInd",
        "ulschInd",
    }
    for name in expected_indices:
        assert indices[name].dtype == expected_indices[name].dtype
        np.testing.assert_array_equal(indices[name], expected_indices[name])


def test_host_route_labels_above_int16_limit_preserve_source_order():
    count = 37440
    empty = np.empty(0, dtype=np.int64)
    route, indices = uciUlschMultiplexing(
        G_harq=0,
        G_harq_rvd=0,
        G_csi1=0,
        G_csi2=0,
        G=count,
        g_harq=empty,
        g_csi1=empty,
        g_csi2=empty,
        g_ulsch=np.arange(1, count + 1, dtype=np.int64),
        nPuschSym=14,
        dataSymLoc_array=[i for i in range(1, 15) if i != 3],
        dmrsSymLoc_array=[3],
        nPrb=30,
        Nl=2,
        Qm=4,
        startSym=1,
        numDmrsCdmGrpsNoData=2,
        isDataPresent=1,
        _route_mode=True,
    )
    assert route.dtype == np.int64 and route.max() > np.iinfo(np.int16).max
    np.testing.assert_array_equal(route.reshape(-1), np.arange(1, count + 1))
    np.testing.assert_array_equal(indices.ulschInd.reshape(-1), np.arange(1, count + 1))
