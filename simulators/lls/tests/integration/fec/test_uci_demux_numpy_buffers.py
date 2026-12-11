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

"""NumPy demux preserves caller-visible buffer mutation, growth and aliasing."""

import hashlib
import importlib

import numpy as np
import pytest

from aerial_lls.pusch.compute_uciOnPuschMux_descriptor import (
    compute_uciOnPuschMux_descriptor,
)


@pytest.mark.parametrize(
    "part, oversized, expected_aliases, expected_shapes, expected_sha256",
    [
        (
            0,
            False,
            [False, False, False],
            [[2, 1], [4, 1], [40, 1]],
            "f6d85b5c65b8a17405e3294c4f7a51e8aa9061a84a5c81258ada2845ae3107eb",
        ),
        (
            0,
            True,
            [True, True, True],
            [[8, 1], [8, 1], [100, 1]],
            "0ad5eb0d8391f6feb75768d5505e620500207ab6fb0fe278e110bc49765bb891",
        ),
        (
            2,
            False,
            [True, False],
            [[5, 1], [40, 1]],
            "fcb340ce09482e18fd41b3db90e9a0ee31ad523baf894ac0f2183350fee35360",
        ),
        (
            2,
            True,
            [True, True],
            [[6, 1], [100, 1]],
            "cca79feb19de705d1463b306bfa1846175411960a6b62fcf7f7543bb94f29177",
        ),
    ],
)
def test_numpy_demux_retains_initial_buffers_and_grows_only_returned_arrays(
    part,
    oversized,
    expected_aliases,
    expected_shapes,
    expected_sha256,
):
    module = importlib.import_module(
        f"aerial_lls.pusch.uciUlschDemuxDescram_part{part}"
    )
    descriptor = compute_uciOnPuschMux_descriptor(
        nPrb=1,
        nDataSym=2,
        symIdx_data=[2, 3],
        symIdx_dmrs=[1],
        nl=1,
        Qm=2,
        G_harq=2,
        G_harq_rvd=4,
        G_csi1=4,
        G_csi2=4,
        G_sch=32,
        nHarqBits=1,
        N_id=17,
        n_rnti=23,
        numDmrsCdmGrpsNoData=2,
        isDataPresent=1,
    )
    values = (np.arange(48, dtype=np.float64) * 7 - 23) / 4
    if part == 0:
        buffers = [
            np.full(8 if oversized else 1, 11.0),
            np.full(8 if oversized else 1, 13.0),
            np.full(100 if oversized else 1, 17.0),
        ]
        output = module.uciUlschDemuxDescram_part0(
            *buffers, values, 1, 1, descriptor, 2, 1
        )
    else:
        buffers = [
            np.full(6 if oversized else 5, 19.0),
            np.full(100 if oversized else 1, 23.0),
        ]
        output = module.uciUlschDemuxDescram_part2(
            *buffers, values, descriptor, 1, 2, 1
        )
    assert [list(value.shape) for value in output] == expected_shapes
    assert [
        np.shares_memory(a, b) for a, b in zip(output, buffers, strict=True)
    ] == expected_aliases
    digest = hashlib.sha256()
    for value in (*output, *buffers):
        digest.update(str(value.dtype).encode())
        digest.update(str(value.shape).encode())
        digest.update(value.tobytes())
    assert digest.hexdigest() == expected_sha256
