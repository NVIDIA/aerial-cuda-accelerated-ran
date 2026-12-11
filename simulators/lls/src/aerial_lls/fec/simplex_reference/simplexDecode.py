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

"""Line-by-line translation seed for ``nr_matlab/standalone/standalone_simplex/simplexDecode.m``."""

from __future__ import annotations

from typing import Any


def _accumulate_one_bit_simplex_llrs(
    inLLRs: Any, E: int, Qm: int
) -> tuple[float, float, int]:
    """Accumulate the one-bit correlation and power in the original scalar order."""
    totalPwr = 0.0
    counter = 0
    sumLLR = 0.0
    if Qm == 1 or Qm == 2:
        for bitIdx in range(E):
            sumLLR += inLLRs[bitIdx]
            totalPwr += inLLRs[bitIdx] ** 2
            counter += 1
    else:
        for bitIdx in range(E):
            temp = (bitIdx + 1) % Qm
            if temp == 1 or temp == 2:
                sumLLR += inLLRs[bitIdx]
                totalPwr += inLLRs[bitIdx] ** 2
                counter += 1
    return (sumLLR, totalPwr, counter)


def _accumulate_two_bit_simplex_llrs(
    inLLRs: Any, E: int, Qm: int
) -> tuple[float, float, float, float, int]:
    """Accumulate the three two-bit correlations and sampled power in scalar order."""
    totalPwr = 0.0
    counter = 0
    c0Sum = 0.0
    c1Sum = 0.0
    c2Sum = 0.0
    if Qm == 1:
        for bitIdx in range(E):
            temp = (bitIdx + 1) % 3
            if temp == 1:
                c0Sum += inLLRs[bitIdx]
            elif temp == 2:
                c1Sum += inLLRs[bitIdx]
            else:
                c2Sum += inLLRs[bitIdx]
            totalPwr += inLLRs[bitIdx] ** 2
            counter += 1
    else:
        for rmQamIdx in range(E // Qm):
            cwQamIdx = rmQamIdx % 3
            if cwQamIdx == 0:
                c0Sum += inLLRs[rmQamIdx * Qm]
                c1Sum += inLLRs[rmQamIdx * Qm + 1]
            elif cwQamIdx == 1:
                c2Sum += inLLRs[rmQamIdx * Qm]
                c0Sum += inLLRs[rmQamIdx * Qm + 1]
            else:
                c1Sum += inLLRs[rmQamIdx * Qm]
                c2Sum += inLLRs[rmQamIdx * Qm + 1]
            totalPwr += (
                abs(inLLRs[rmQamIdx * Qm]) ** 2 + abs(inLLRs[rmQamIdx * Qm + 1]) ** 2
            )
            counter += 2
    return (c0Sum, c1Sum, c2Sum, totalPwr, counter)


def simplexDecode(inLLRs: Any, K: int, E: int, Qm: int):
    np = _import_numpy()
    inLLRs = np.asarray(inLLRs, dtype=np.float64).reshape(-1)
    K = int(K)
    E = int(E)
    Qm = int(Qm)
    if inLLRs.size != E:
        raise ValueError(
            "Invalid input: the length of input LLR sequence does not match with the provided sequence length E"
        )
    if Qm not in (1, 2, 4, 6, 8):
        raise ValueError(
            "Invalid input: Modulation order Qm must be in {1, 2, 4, 6, 8}"
        )
    if K not in (1, 2):
        raise ValueError(
            "Invalid input: Simplex code only applies to 1-bit or 2-bit information"
        )
    out = np.zeros((1, K), dtype=np.uint8)
    if K == 1:
        (sumLLR, totalPwr, counter) = _accumulate_one_bit_simplex_llrs(inLLRs, E, Qm)
        if sumLLR < 0:
            out[0, 0] = 1
        confLevel = (
            abs(sumLLR) / counter / np.sqrt(totalPwr / counter)
            if counter and totalPwr
            else 0.0
        )
    else:
        (c0Sum, c1Sum, c2Sum, totalPwr, counter) = _accumulate_two_bit_simplex_llrs(
            inLLRs, E, Qm
        )
        cw = np.asarray([[0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=np.uint8)
        costs = np.zeros(4, dtype=np.float64)
        for cwIdx in range(4):
            costs[cwIdx] = (
                cw[cwIdx, 0] * c0Sum + cw[cwIdx, 1] * c1Sum + cw[cwIdx, 2] * c2Sum
            )
        minCwIdx = int(np.argmin(costs))
        minCost = costs[minCwIdx] - np.max(costs)
        confLevel = (
            -minCost / counter / np.sqrt(totalPwr / counter) * 3 / 2
            if counter and totalPwr
            else 0.0
        )
        out = cw[minCwIdx, :2].reshape(1, 2)
    return (out, confLevel)


def _import_numpy() -> Any:
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install numpy to run native simplex decode") from exc
    return np
