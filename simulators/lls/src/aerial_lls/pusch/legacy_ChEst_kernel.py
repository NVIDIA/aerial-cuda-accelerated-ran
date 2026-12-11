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

"""Line-by-line translation of ``nr_matlab/pxsch/legacy_ChEst_kernel.m``."""

from __future__ import annotations

import numpy as np


def legacy_ChEst_kernel(
    H_est,
    Y,
    table,
    r_dmrs,
    ChEst_par,
    nl,
    portIdx,
    n_scid,
    symIdx_dmrs,
    Nt_dmrs,
    nPrb,
    startPrb,
    s,
    s_grid,
):
    del Nt_dmrs, nPrb, startPrb
    W = np.asarray(ChEst_par.W)
    startPrb_dmrs = int(ChEst_par.startPrb_dmrs)
    nPrb_dmrs = int(ChEst_par.nPrb_dmrs)
    startPrb_est = int(ChEst_par.startPrb_est)
    nPrb_est = int(ChEst_par.nPrb_est)

    ports = np.asarray(portIdx, dtype=np.uint8).reshape(-1) - 1
    fOCC_cfg = ports & 1
    grid_cfg = (ports & 2) >> 1
    tOCC_cfg = (ports & 4) >> 2
    maxLength = len(symIdx_dmrs)
    nGrids = int(nl)
    gridIdx = np.arange(nGrids)

    Nf_dmrs = nPrb_dmrs * 6
    global_dmrs_idx = 12 * (startPrb_dmrs - 1) + 2 * np.arange(Nf_dmrs)
    global_est_idx = np.arange(
        12 * (startPrb_est - 1),
        12 * (startPrb_est + nPrb_est - 1),
    )
    global_scram_idx = 6 * (startPrb_dmrs - 1) + np.arange(Nf_dmrs)
    global_shift_idx = np.arange(
        12 * (startPrb_est - 1),
        12 * (startPrb_est + nPrb_est - 1) + 1,
    )
    sym_idx = np.asarray(symIdx_dmrs, dtype=int).reshape(-1)[:maxLength] - 1

    fOCC = np.ones((Nf_dmrs,), dtype=np.float64)
    fOCC[1::2] = -1
    Y_local = np.zeros((Nf_dmrs, maxLength, nGrids), dtype=np.complex128)
    for idx_grid in range(nGrids):
        Y_local[:, :, idx_grid] = Y[
            np.ix_(global_dmrs_idx + gridIdx[idx_grid], sym_idx)
        ]

    for idx_grid in range(nGrids):
        scid = int(
            np.asarray(n_scid).reshape(-1)[
                min(idx_grid, len(np.asarray(n_scid).reshape(-1)) - 1)
            ]
        )
        d = np.asarray(r_dmrs)[np.ix_(global_scram_idx, sym_idx, [scid])][:, :, 0]
        for idx_symbol in range(maxLength):
            Y_local[:, idx_symbol, idx_grid] *= (
                np.asarray(s_grid)[global_scram_idx] * d[:, idx_symbol]
            )

    Y_local2 = np.zeros((Nf_dmrs, nl), dtype=np.complex128)
    for idx_layer in range(nl):
        grid = int(grid_cfg[idx_layer] % nGrids)
        if maxLength == 1:
            Y_local2[:, idx_layer] = Y_local[:, 0, grid]
        elif tOCC_cfg[idx_layer] == 0:
            Y_local2[:, idx_layer] = (Y_local[:, 0, grid] + Y_local[:, 1, grid]) / 2
        else:
            Y_local2[:, idx_layer] = (Y_local[:, 0, grid] - Y_local[:, 1, grid]) / 2
        if fOCC_cfg[idx_layer] == 1:
            Y_local2[:, idx_layer] *= fOCC

    H_est_local = W @ Y_local2
    H_est_local *= np.asarray(s)[global_shift_idx, np.newaxis]
    for idx_layer in range(nl):
        if grid_cfg[idx_layer] == 0:
            H_est[global_est_idx, idx_layer] = H_est_local[1:, idx_layer]
        else:
            H_est[global_est_idx, idx_layer] = H_est_local[:-1, idx_layer]
    return H_est
