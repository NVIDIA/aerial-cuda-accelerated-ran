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

"""Complete translation of ``fhComp/oranDecompress.m``."""

import numpy as np


def oranDecompress(cSamples_uint8, iqWidth, Nprb, Nsym, Nant, beta_scale, doPermute=1):
    raw = np.asarray(cSamples_uint8, dtype=np.uint8).reshape(-1, order="F")
    re_per_prb = 12
    block_size = iqWidth * 2 * re_per_prb // 8 + 1
    n_prb = raw.size // block_size
    output = np.zeros(n_prb * re_per_prb, dtype=complex)
    for index in range(n_prb):
        block = raw[index * block_size : (index + 1) * block_size]
        exponent = int(block[0])
        bits = "".join(f"{int(x):08b}" for x in block[1:])
        values = np.array(
            [int(bits[i : i + iqWidth], 2) for i in range(0, len(bits), iqWidth)]
        )
        values = (
            np.where(values >= 2 ** (iqWidth - 1), values - 2**iqWidth, values)
            * 2**exponent
        )
        output[index * 12 : (index + 1) * 12] = values[0::2] + 1j * values[1::2]
    if doPermute:
        output = output.reshape((Nprb * 12, Nant, Nsym), order="F").transpose(0, 2, 1)
    else:
        output = output.reshape((Nprb * 12, Nsym, Nant), order="F")
    return beta_scale * output
