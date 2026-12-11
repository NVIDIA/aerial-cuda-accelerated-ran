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

"""Line-by-line translation seed for ``nr_matlab/standalone/standalone_uci_polar/compBitTypesKernel.m``."""

from __future__ import annotations

from aerial_lls.fec.polar.constants import Q_N_MAX

_I_FWD = (
    (-1, -1, 1, 1),
    (-1, -1, 1, 2),
    (-1, -1, 1, 3),
    (1, 3, 5, 5),
    (5, 5, 1, 4),
    (-1, -1, 1, 6),
    (-1, -1, 1, 7),
    (-1, -1, 1, 8),
    (-1, -1, 1, 9),
    (1, 9, 17, 17),
    (17, 17, 1, 10),
    (1, 10, 17, 18),
    (17, 18, 1, 11),
    (1, 11, 17, 19),
    (17, 19, 1, 12),
    (1, 12, 17, 20),
    (17, 20, 1, 13),
    (1, 13, 17, 21),
    (17, 21, 1, 14),
    (1, 14, 17, 22),
    (17, 22, 1, 15),
    (1, 15, 17, 23),
    (17, 23, 1, 16),
    (-1, -1, 1, 24),
    (-1, -1, 1, 25),
    (-1, -1, 1, 26),
    (-1, -1, 1, 27),
    (1, 27, 29, 29),
    (29, 29, 1, 28),
    (-1, -1, 1, 30),
    (-1, -1, 1, 31),
    (-1, -1, 1, 32),
)

I_FWD = _I_FWD

_I_BWD = (
    (-1, -1, 32, 32),
    (-1, -1, 31, 32),
    (-1, -1, 30, 32),
    (30, 32, 28, 28),
    (28, 28, 29, 32),
    (-1, -1, 27, 32),
    (-1, -1, 26, 32),
    (-1, -1, 25, 32),
    (-1, -1, 24, 32),
    (24, 32, 16, 16),
    (16, 16, 23, 32),
    (23, 32, 15, 16),
    (15, 16, 22, 32),
    (22, 32, 14, 16),
    (14, 16, 21, 32),
    (21, 32, 13, 16),
    (13, 16, 20, 32),
    (20, 32, 12, 16),
    (12, 16, 19, 32),
    (19, 32, 11, 16),
    (11, 16, 18, 32),
    (18, 32, 10, 16),
    (10, 16, 17, 32),
    (-1, -1, 9, 32),
    (-1, -1, 8, 32),
    (-1, -1, 7, 32),
    (-1, -1, 6, 32),
    (6, 32, 4, 4),
    (4, 4, 5, 32),
    (-1, -1, 3, 32),
    (-1, -1, 2, 32),
    (-1, -1, 1, 32),
)

I_BWD = _I_BWD


def _build_polar_codeword_tree_types(cwBitTypes, N, n, np):
    """Populate polar-tree leaves and propagate rate-zero, rate-one and mixed node types."""
    cwTreeTypes = np.zeros(2 * N - 2, dtype=np.uint8)
    for subTreeIdx in range(N):
        cwTreeTypes = setType(
            cwTypes=cwTreeTypes,
            node_type=int(cwBitTypes[subTreeIdx, 0]),
            subTreeIdx=subTreeIdx,
            idxStage=0,
            n=n,
        )
    for stage in range(1, n):
        for subTreeIdx in range(2 ** (n - stage)):
            type0 = getType(
                cwTypes=cwTreeTypes, subTreeIdx=2 * subTreeIdx, idxStage=stage - 1, n=n
            )
            type1 = getType(
                cwTypes=cwTreeTypes,
                subTreeIdx=2 * subTreeIdx + 1,
                idxStage=stage - 1,
                n=n,
            )
            if type0 == 0 and type1 == 0:
                node_type = 0
            elif type0 == 1 and type1 == 1:
                node_type = 1
            else:
                node_type = 3
            cwTreeTypes = setType(
                cwTypes=cwTreeTypes,
                node_type=node_type,
                subTreeIdx=subTreeIdx,
                idxStage=stage,
                n=n,
            )
    return cwTreeTypes


def compBitTypesKernel(polarUciSegPrms, *, return_tree=False):
    np = _import_numpy()
    E = int(polarUciSegPrms.E_cw)
    K = int(polarUciSegPrms.K_cw)
    N = int(polarUciSegPrms.N_cw)
    cwBitTypes = np.zeros(N, dtype=np.uint8)

    n_pc = 0
    wmFlag = 0
    if 18 <= K <= 25:
        n_pc = 3
        wmFlag = 1 if (E - K + 3) > 192 else 0

    if (K + n_pc) > E:
        if K > E:
            K = E
        else:
            n_pc = E - K

    Q_0N = [q for q in Q_N_MAX if q < N]
    Q_FN_temp = _forbidden_indices(E, K, N)
    forbidden = set(Q_FN_temp)
    Q_IN_tmp = [q for q in Q_0N if q not in forbidden]
    Q_IN = Q_IN_tmp[-(K + n_pc) :]
    cwBitTypes[Q_IN] = 1

    for pc_idx in Q_IN[: max(n_pc - wmFlag, 0)]:
        cwBitTypes[pc_idx] = 2

    if wmFlag:
        wmArray = _weight_metric_array(N)
        minWm = float("inf")
        minWmIdx = 0
        for relIdx in range(n_pc, K):
            bitIdx = Q_IN[relIdx]
            bitIdxWm = wmArray[bitIdx]
            if bitIdxWm <= minWm:
                minWm = bitIdxWm
                minWmIdx = bitIdx
        cwBitTypes[minWmIdx] = 2

    cwBitTypes = cwBitTypes.reshape(-1, 1)
    if not return_tree:
        # MATLAB callers requesting one output receive only cwBitTypes.
        return cwBitTypes

    n = int(polarUciSegPrms.n_cw)
    cwTreeTypes = _build_polar_codeword_tree_types(
        cwBitTypes=cwBitTypes, N=N, n=n, np=np
    )

    return cwBitTypes, cwTreeTypes.reshape(-1, 1)


def getType(cwTypes, subTreeIdx, idxStage, n) -> int:
    """Translate MATLAB's file-local polar-tree type accessor."""

    exponent = int(n) - 1 - int(idxStage)
    index = 2 ** (exponent + 1) - 2 + int(subTreeIdx)
    return int(cwTypes[index])


def setType(cwTypes, node_type, subTreeIdx, idxStage, n):
    """Translate MATLAB's file-local polar-tree type mutator."""

    exponent = int(n) - 1 - int(idxStage)
    index = 2 ** (exponent + 1) - 2 + int(subTreeIdx)
    cwTypes[index] = int(node_type)
    return cwTypes


def _forbidden_indices(E, K, N):
    if E >= N:
        return []
    np = _import_numpy()
    block_size = N // 32
    n_blocks = (N - E) // block_size
    remainder = (N - E) - n_blocks * block_size
    if K / E <= 7 / 16:
        interval = I_FWD[n_blocks]
        interval_1_start = block_size * (interval[0] - 1)
        interval_1_end = block_size * interval[1] - 1
        interval_2_start = block_size * (interval[2] - 1)
        interval_2_end = block_size * interval[3] - 1 + remainder
        if E >= 3 * N / 4:
            interval_3_end = int(np.ceil(3 * N / 4 - E / 2)) - 1
        else:
            interval_3_end = int(np.ceil(9 * N / 16 - E / 4)) - 1
        return [
            *range(interval_1_start, interval_1_end + 1),
            *range(interval_2_start, interval_2_end + 1),
            *range(0, interval_3_end + 1),
        ]

    interval = I_BWD[n_blocks]
    interval_1_start = block_size * (interval[0] - 1)
    interval_1_end = block_size * interval[1] - 1
    interval_2_start = block_size * interval[2] - remainder
    interval_2_end = block_size * interval[3] - 1
    return [
        *range(interval_1_start, interval_1_end + 1),
        *range(interval_2_start, interval_2_end + 1),
    ]


def _weight_metric_array(N):
    return [bin(idx).count("1") for idx in range(N)]


def _import_numpy():
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Install numpy to run native polar bit type derivation"
        ) from exc
    return np
