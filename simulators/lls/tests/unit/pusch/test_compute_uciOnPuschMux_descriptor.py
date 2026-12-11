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

"""Frozen small-grid UCI allocation descriptor and cuPHY schema contracts."""

import hashlib
import json

import pytest

from aerial_lls.pusch.compute_uciOnPuschMux_descriptor import (
    compute_uciOnPuschMux_descriptor,
)


@pytest.mark.parametrize(
    "control, expected_sha256",
    [
        (
            (0, 0, 4, 4, 4, 32, 2, 1),
            "c921439216109bbb8c11f17e750e03589ce7e71877e69d9726ceac2760e255ce",
        ),
        (
            (1, 2, 4, 4, 4, 32, 2, 1),
            "8737635158e645ffe1fbf1cf081e83029e48b361b5b2d3fa63883254a0d066c6",
        ),
        (
            (2, 4, 4, 4, 4, 32, 2, 1),
            "c921439216109bbb8c11f17e750e03589ce7e71877e69d9726ceac2760e255ce",
        ),
        (
            (3, 6, 4, 4, 4, 32, 2, 1),
            "c8f18bdd2a6508e9f2758df30e8dfeb15a5cf90139196054e01a5fd382512199",
        ),
        (
            (3, 30, 4, 4, 4, 32, 2, 1),
            "54cbf2dc1c365021fb48d337f4513f32292030fcb277f08ff781ad412556f997",
        ),
        (
            (1, 2, 4, 4, 4, 32, 1, 1),
            "ecd542177dc1281747baa627281e5d266ac8a792886c00b6b1af7ece15b51729",
        ),
        (
            (1, 2, 4, 4, 4, 32, 1, 0),
            "8737635158e645ffe1fbf1cf081e83029e48b361b5b2d3fa63883254a0d066c6",
        ),
        (
            (1, 2, 4, 0, 0, 0, 2, 1),
            "59ec88e08ad45854748f26e1f989dd77a8112ae777af2f15c0cd2bbba6a9868c",
        ),
    ],
)
def test_uci_descriptor_preserves_harq_csi_and_dmrs_resource_grids(
    control, expected_sha256
):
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
    assert len(descriptor) == 17
    assert descriptor.symIdx_data == [2, 3] and descriptor.symIdx_dmrs == [1]
    assert descriptor.N_id == 17 and descriptor.n_rnti == 23
    assert descriptor.nBitsPerRe == 2 and descriptor.nResPerSym == 12
    assert descriptor.harqPunctFlag == int(n_harq <= 2)
    assert descriptor.G_harq == (reserved if n_harq == 0 else harq)
    if cdm == 1 and data:
        assert descriptor.schReGrids[0].nRes == 6
        assert descriptor.schReGrids[0].ReStride == 2
    encoded = json.dumps(descriptor, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(encoded).hexdigest() == expected_sha256
