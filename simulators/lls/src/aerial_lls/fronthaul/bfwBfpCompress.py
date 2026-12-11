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

"""Complete translation of ``fhComp/bfwBfpCompress.m``."""

import numpy as np


def bfwBfpCompress(bfw, compressBitWidth, beta, nRxAnt, nLayers, nPrbGrpBfw):
    ordered = np.transpose(np.asarray(bfw), (0, 2, 1))
    samples = (beta * ordered).reshape(-1, order="F")
    packed = bfw_bfp_compress(
        ucSamples=samples,
        iqWidth=compressBitWidth,
        nSampPerBatch=nRxAnt,
        nBatch=nPrbGrpBfw * nLayers,
    )
    size = compressBitWidth * 2 * nRxAnt // 8 + 1
    return packed.reshape((size, nPrbGrpBfw, nLayers), order="F")


def bfw_bfp_compress(ucSamples, iqWidth, nSampPerBatch, nBatch):
    values = np.floor(
        np.vstack((np.real(ucSamples), np.imag(ucSamples))).T.reshape(-1)
    ).astype(np.int64)
    batches = values.reshape((2 * nSampPerBatch, nBatch), order="F")
    maxima = np.maximum(np.max(batches, axis=0), np.abs(np.min(batches, axis=0)) - 1)
    maxima = np.maximum(maxima, 1)
    exponent = np.maximum(np.floor(np.log2(maxima) + 1).astype(int) - iqWidth + 1, 0)
    shifted = batches * np.power(2.0, -exponent)
    # MATLAB dec2bin floors its non-integer input.  The two's-complement
    # offset is applied before that floor, which matters for negative values
    # whenever exponent scaling leaves a fractional remainder.
    unsigned = np.floor(shifted + (shifted < 0) * 2**iqWidth).astype(np.int64)
    output = []
    for batch in range(nBatch):
        bits = f"{int(exponent[batch]):08b}" + "".join(
            f"{int(x):0{iqWidth}b}" for x in unsigned[:, batch]
        )
        output.extend(int(bits[i : i + 8], 2) for i in range(0, len(bits), 8))
    return np.asarray(output, dtype=np.uint8)
