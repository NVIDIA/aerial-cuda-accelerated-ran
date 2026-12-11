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

"""Reference SRS channel estimation for compatibility TVs."""

import numpy as np

from aerial_lls.interop.matlab.structure import struct

from .srs_ChEst_kernel import srs_ChEst_kernel


def srs_ChEst_main(y, W, cuphySRSpar):
    n_gnb = int(cuphySRSpar.Lgnb)
    n_users = int(cuphySRSpar.nUe)
    n_prb = int(cuphySRSpar.nPrb)
    n_symbols = int(cuphySRSpar.nSym)
    n_prb_block = int(cuphySRSpar.nPrbPerThreadBlock)
    n_blocks = n_prb // n_prb_block
    estimate = np.zeros((n_prb // 2, 4, n_gnb, n_users), dtype=np.complex128)
    s_in = np.zeros((n_prb * 3, 1), dtype=np.complex128)
    s_in_phase = np.zeros((n_prb * 3, 1), dtype=np.complex128)
    yk_permuted = np.zeros((n_prb_block * 3, n_blocks, 4, 4), dtype=np.complex128)
    pre_unshift = np.zeros((n_prb_block // 2, n_blocks, 4, 4), dtype=np.complex128)
    s_out = np.zeros((n_blocks * (n_prb_block // 2), 4), dtype=np.complex128)
    post_unshift = np.zeros_like(pre_unshift)
    debug_antenna = 17
    for symbol in range(n_symbols):
        for antenna in range(n_gnb):
            for block in range(n_blocks):
                (
                    estimate,
                    block_s_in,
                    block_phase,
                    block_yk,
                    block_pre,
                    block_s_out,
                    block_post,
                ) = srs_ChEst_kernel(
                    freqBlockIdx=block,
                    gnbAntIdx=antenna,
                    symIdx=symbol,
                    y=y,
                    Hest=estimate,
                    W=W,
                    nPrbPerThreadBlock=n_prb_block,
                    N_zc=cuphySRSpar.N_zc,
                    q=cuphySRSpar.q,
                    delaySpread=cuphySRSpar.delaySpread,
                )
                if symbol == 1 and antenna == debug_antenna:
                    start = block * n_prb_block * 3
                    stop = start + n_prb_block * 3
                    s_in[start:stop, 0] = block_s_in
                    s_in_phase[start:stop, 0] = block_phase
                    yk_permuted[:, block, :, :] = block_yk
                    pre_unshift[:, block, :, :] = block_pre
                    out_start = block * (n_prb_block // 2)
                    out_stop = out_start + n_prb_block // 2
                    s_out[out_start:out_stop, :] = block_s_out
                    post_unshift[:, block, :, :] = block_post
    return estimate, struct(
        s_in=s_in,
        s_in_phase=s_in_phase,
        yk_perm=yk_permuted,
        Hest_preUnshift=pre_unshift,
        s_out=s_out,
        Hest_postUnshift=post_unshift,
    )


__all__ = ["srs_ChEst_main"]
