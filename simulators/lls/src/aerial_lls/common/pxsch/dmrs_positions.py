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

"""Shared PDSCH/PUSCH DMRS symbol-position derivation."""

from __future__ import annotations


def findDmrsSymbPos(sym0, nSym, dmrs0, maxLen, addPos, dlul, mappingType):
    """Return the MATLAB-style 14-entry DMRS symbol bitmap."""

    if dlul not in ["DL", "UL"]:
        raise ValueError("dlul is not supported")

    if mappingType == "typeA":
        ld = sym0 + nSym
        L1 = 11
        table1 = {
            1: [[], [], [], []],
            2: [[], [], [], []],
            3: [[dmrs0], [dmrs0], [dmrs0], [dmrs0]],
            4: [[dmrs0], [dmrs0], [dmrs0], [dmrs0]],
            5: [[dmrs0], [dmrs0], [dmrs0], [dmrs0]],
            6: [[dmrs0], [dmrs0], [dmrs0], [dmrs0]],
            7: [[dmrs0], [dmrs0], [dmrs0], [dmrs0]],
            8: [[dmrs0], [dmrs0, 7], [dmrs0, 7], [dmrs0, 7]],
            9: [[dmrs0], [dmrs0, 7], [dmrs0, 7], [dmrs0, 7]],
            10: [[dmrs0], [dmrs0, 9], [dmrs0, 6, 9], [dmrs0, 6, 9]],
            11: [[dmrs0], [dmrs0, 9], [dmrs0, 6, 9], [dmrs0, 6, 9]],
            12: [[dmrs0], [dmrs0, 9], [dmrs0, 6, 9], [dmrs0, 5, 8, 11]],
            13: [[dmrs0], [dmrs0, L1], [dmrs0, 7, L1], [dmrs0, 5, 8, 11]],
            14: [[dmrs0], [dmrs0, L1], [dmrs0, 7, L1], [dmrs0, 5, 8, 11]],
        }
        table2 = {
            1: [[], []],
            2: [[], []],
            3: [[], []],
            4: [[dmrs0], [dmrs0]],
            5: [[dmrs0], [dmrs0]],
            6: [[dmrs0], [dmrs0]],
            7: [[dmrs0], [dmrs0]],
            8: [[dmrs0], [dmrs0]],
            9: [[dmrs0], [dmrs0]],
            10: [[dmrs0], [dmrs0, 8]],
            11: [[dmrs0], [dmrs0, 8]],
            12: [[dmrs0], [dmrs0, 8]],
            13: [[dmrs0], [dmrs0, 10]],
            14: [[dmrs0], [dmrs0, 10]],
        }
        if dlul == "UL":
            table1 = {
                1: [[], [], [], []],
                2: [[], [], [], []],
                3: [[], [], [], []],
                4: [[dmrs0], [dmrs0], [dmrs0], [dmrs0]],
                5: [[dmrs0], [dmrs0], [dmrs0], [dmrs0]],
                6: [[dmrs0], [dmrs0], [dmrs0], [dmrs0]],
                7: [[dmrs0], [dmrs0], [dmrs0], [dmrs0]],
                8: [[dmrs0], [dmrs0, 7], [dmrs0, 7], [dmrs0, 7]],
                9: [[dmrs0], [dmrs0, 7], [dmrs0, 7], [dmrs0, 7]],
                10: [[dmrs0], [dmrs0, 9], [dmrs0, 6, 9], [dmrs0, 6, 9]],
                11: [[dmrs0], [dmrs0, 9], [dmrs0, 6, 9], [dmrs0, 6, 9]],
                12: [[dmrs0], [dmrs0, 9], [dmrs0, 6, 9], [dmrs0, 5, 8, 11]],
                13: [[dmrs0], [dmrs0, 11], [dmrs0, 7, 11], [dmrs0, 5, 8, 11]],
                14: [[dmrs0], [dmrs0, 11], [dmrs0, 7, 11], [dmrs0, 5, 8, 11]],
            }
    elif mappingType == "typeB":
        dmrs0 = sym0
        ld = nSym
        table1 = {
            1: [[], [], [], []],
            2: [[dmrs0], [dmrs0], [dmrs0], [dmrs0]],
            3: [[dmrs0], [dmrs0], [dmrs0], [dmrs0]],
            4: [[dmrs0], [dmrs0], [dmrs0], [dmrs0]],
            5: [[dmrs0], [dmrs0, dmrs0 + 4], [dmrs0, dmrs0 + 4], [dmrs0, dmrs0 + 4]],
            6: [[dmrs0], [dmrs0, dmrs0 + 4], [dmrs0, dmrs0 + 4], [dmrs0, dmrs0 + 4]],
            7: [[dmrs0], [dmrs0, dmrs0 + 4], [dmrs0, dmrs0 + 4], [dmrs0, dmrs0 + 4]],
            8: [
                [dmrs0],
                [dmrs0, dmrs0 + 6],
                [dmrs0, dmrs0 + 3, dmrs0 + 6],
                [dmrs0, dmrs0 + 3, dmrs0 + 6],
            ],
            9: [
                [dmrs0],
                [dmrs0, dmrs0 + 7],
                [dmrs0, dmrs0 + 4, dmrs0 + 7],
                [dmrs0, dmrs0 + 4, dmrs0 + 7],
            ],
            10: [
                [dmrs0],
                [dmrs0, dmrs0 + 7],
                [dmrs0, dmrs0 + 4, dmrs0 + 7],
                [dmrs0, dmrs0 + 4, dmrs0 + 7],
            ],
            11: [
                [dmrs0],
                [dmrs0, dmrs0 + 8],
                [dmrs0, dmrs0 + 4, dmrs0 + 8],
                [dmrs0, dmrs0 + 3, dmrs0 + 6, dmrs0 + 9],
            ],
            12: [
                [dmrs0],
                [dmrs0, dmrs0 + 9],
                [dmrs0, dmrs0 + 5, dmrs0 + 9],
                [dmrs0, dmrs0 + 3, dmrs0 + 6, dmrs0 + 9],
            ],
            13: [
                [dmrs0],
                [dmrs0, dmrs0 + 9],
                [dmrs0, dmrs0 + 5, dmrs0 + 9],
                [dmrs0, dmrs0 + 3, dmrs0 + 6, dmrs0 + 9],
            ],
            14: [[], [], [], []],
        }
        table2 = {
            1: [[], []],
            2: [[], []],
            3: [[], []],
            4: [[], []],
            5: [[dmrs0], [dmrs0]],
            6: [[dmrs0], [dmrs0]],
            7: [[dmrs0], [dmrs0]],
            8: [[dmrs0], [dmrs0, dmrs0 + 5]],
            9: [[dmrs0], [dmrs0, dmrs0 + 5]],
            10: [[dmrs0], [dmrs0, dmrs0 + 7]],
            11: [[dmrs0], [dmrs0, dmrs0 + 7]],
            12: [[dmrs0], [dmrs0, dmrs0 + 8]],
            13: [[dmrs0], [dmrs0, dmrs0 + 8]],
            14: [[], []],
        }
        if dlul == "UL":
            table1 = {
                1: [[dmrs0], [dmrs0], [dmrs0], [dmrs0]],
                2: [[dmrs0], [dmrs0], [dmrs0], [dmrs0]],
                3: [[dmrs0], [dmrs0], [dmrs0], [dmrs0]],
                4: [[dmrs0], [dmrs0], [dmrs0], [dmrs0]],
                5: [
                    [dmrs0],
                    [dmrs0, dmrs0 + 4],
                    [dmrs0, dmrs0 + 4],
                    [dmrs0, dmrs0 + 4],
                ],
                6: [
                    [dmrs0],
                    [dmrs0, dmrs0 + 4],
                    [dmrs0, dmrs0 + 4],
                    [dmrs0, dmrs0 + 4],
                ],
                7: [
                    [dmrs0],
                    [dmrs0, dmrs0 + 4],
                    [dmrs0, dmrs0 + 4],
                    [dmrs0, dmrs0 + 4],
                ],
                8: [
                    [dmrs0],
                    [dmrs0, dmrs0 + 6],
                    [dmrs0, dmrs0 + 3, dmrs0 + 6],
                    [dmrs0, dmrs0 + 3, dmrs0 + 6],
                ],
                9: [
                    [dmrs0],
                    [dmrs0, dmrs0 + 6],
                    [dmrs0, dmrs0 + 3, dmrs0 + 6],
                    [dmrs0, dmrs0 + 3, dmrs0 + 6],
                ],
                10: [
                    [dmrs0],
                    [dmrs0, dmrs0 + 8],
                    [dmrs0, dmrs0 + 4, dmrs0 + 8],
                    [dmrs0, dmrs0 + 3, dmrs0 + 6, dmrs0 + 9],
                ],
                11: [
                    [dmrs0],
                    [dmrs0, dmrs0 + 8],
                    [dmrs0, dmrs0 + 4, dmrs0 + 8],
                    [dmrs0, dmrs0 + 3, dmrs0 + 6, dmrs0 + 9],
                ],
                12: [
                    [dmrs0],
                    [dmrs0, dmrs0 + 10],
                    [dmrs0, dmrs0 + 5, dmrs0 + 10],
                    [dmrs0, dmrs0 + 3, dmrs0 + 6, dmrs0 + 9],
                ],
                13: [
                    [dmrs0],
                    [dmrs0, dmrs0 + 10],
                    [dmrs0, dmrs0 + 5, dmrs0 + 10],
                    [dmrs0, dmrs0 + 3, dmrs0 + 6, dmrs0 + 9],
                ],
                14: [
                    [dmrs0],
                    [dmrs0, dmrs0 + 10],
                    [dmrs0, dmrs0 + 5, dmrs0 + 10],
                    [dmrs0, dmrs0 + 3, dmrs0 + 6, dmrs0 + 9],
                ],
            }
            table2 = {
                1: [[], []],
                2: [[], []],
                3: [[], []],
                4: [[], []],
                5: [[dmrs0], [dmrs0]],
                6: [[dmrs0], [dmrs0]],
                7: [[dmrs0], [dmrs0]],
                8: [[dmrs0], [dmrs0, dmrs0 + 5]],
                9: [[dmrs0], [dmrs0, dmrs0 + 5]],
                10: [[dmrs0], [dmrs0, dmrs0 + 7]],
                11: [[dmrs0], [dmrs0, dmrs0 + 7]],
                12: [[dmrs0], [dmrs0, dmrs0 + 9]],
                13: [[dmrs0], [dmrs0, dmrs0 + 9]],
                14: [[dmrs0], [dmrs0, dmrs0 + 9]],
            }
    else:
        raise ValueError("mapping type is not supported")

    if ld not in table1:
        return [0] * 14
    if maxLen == 1:
        idx = table1[ld][addPos]
        extra = []
    else:
        idx = table2[ld][addPos]
        extra = [pos + 1 for pos in idx]

    DmrsSymbPos = [0] * 14
    for pos in [*idx, *extra]:
        if 0 <= pos < 14:
            DmrsSymbPos[pos] = 1
    return DmrsSymbPos
