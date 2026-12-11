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

"""Reference SRS channel-estimation kernel for compatibility TVs."""

import numpy as np

_PERMUTATION = np.asarray(
    [
        [1, 1, 1, 1],
        [1, -1j, -1, 1j],
        [1, -1, 1, -1],
        [1, 1j, -1, -1j],
    ],
    dtype=np.complex128,
)


def srs_ChEst_kernel(
    freqBlockIdx,
    gnbAntIdx,
    symIdx,
    y,
    Hest,
    W,
    nPrbPerThreadBlock,
    N_zc,
    q,
    delaySpread,
):
    block = int(freqBlockIdx)
    antenna = int(gnbAntIdx)
    symbol = int(symIdx)
    n_prb_block = int(nPrbPerThreadBlock)
    prb0 = block * n_prb_block
    idx0 = 3 * prb0
    n_f_in = n_prb_block * 3
    n_f_out = n_prb_block // 2
    frequency = 12 * prb0 + np.arange(12 * n_prb_block)
    yk = np.asarray(y)[frequency, symbol, antenna]

    indices = idx0 + np.arange(n_f_in, dtype=np.float64)
    zc_indices = np.mod(indices, int(N_zc))
    phase = 0.4 * float(delaySpread) * 30e3 * 4 * indices + int(q) / (
        2 * int(N_zc)
    ) * zc_indices * (zc_indices + 1)
    s_in = np.exp(2j * np.pi * phase)
    s_in_phase = 2j * np.pi * phase

    s_out = np.zeros((n_f_out, 4), dtype=np.complex128)
    for comb_offset in range(4):
        output_indices = 12 * prb0 + np.arange(12, 12 * n_prb_block, 24) - comb_offset
        output_phase = -0.4 * float(delaySpread) * 30e3 * output_indices
        s_out[:, comb_offset] = np.exp(2j * np.pi * output_phase)

    yk = yk.reshape((4, n_f_in), order="F").T
    yk *= s_in[:, None]
    yk_permuted = np.zeros((n_f_in, 4, 4), dtype=np.complex128)
    repetition = n_f_in // 4
    for cyclic_shift in range(4):
        sequence = np.tile(_PERMUTATION[:, cyclic_shift], repetition)
        for comb_offset in range(4):
            yk_permuted[:, cyclic_shift, comb_offset] = sequence * yk[:, comb_offset]

    estimated = np.zeros((n_f_out, 4, 4), dtype=np.complex128)
    for cyclic_shift in range(4):
        for comb_offset in range(4):
            estimated[:, cyclic_shift, comb_offset] = (
                W[:, :, comb_offset] @ yk_permuted[:, cyclic_shift, comb_offset]
            )
    pre_unshift = estimated.copy()
    estimated *= s_out[:, None, :]
    post_unshift = estimated.copy()
    output_frequency = prb0 // 2 + np.arange(n_f_out)
    for comb_offset in range(4):
        user = 4 * symbol + comb_offset
        Hest[output_frequency, :, antenna, user] = estimated[:, :, comb_offset]
    return Hest, s_in, s_in_phase, yk_permuted, pre_unshift, s_out, post_unshift


__all__ = ["srs_ChEst_kernel"]
