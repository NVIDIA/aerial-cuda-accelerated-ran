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

"""Line-by-line translation of ``ssb/pbch_payload_coding.m``."""

from __future__ import annotations

import numpy as np

from aerial_lls.common.gold import build_Gold_sequence

G = np.asarray(
    [
        16,
        23,
        18,
        17,
        8,
        30,
        10,
        6,
        24,
        7,
        0,
        5,
        3,
        2,
        1,
        4,
        9,
        11,
        12,
        13,
        14,
        15,
        19,
        20,
        21,
        22,
        25,
        26,
        27,
        28,
        29,
        31,
    ],
    dtype=np.int64,
)


def _interleave_pbch_payload(
    payload_bits: np.ndarray, max_ssb_blocks: int
) -> tuple[np.ndarray, np.ndarray]:
    """Interleave PBCH payload bits and mark the positions excluded from scrambling."""
    scrambling_exclusion_mask = np.zeros(32, dtype=bool)
    interleaved_bits = np.zeros(32, dtype=np.uint8)
    (
        sfn_bit_index,
        half_frame_bit_index,
        ssb_block_bit_index,
        other_payload_bit_index,
    ) = (0, 10, 11, 14)
    for payload_bit_index in range(32):
        if 24 <= payload_bit_index < 28:
            interleaved_bits[G[sfn_bit_index]] = payload_bits[payload_bit_index]
            if payload_bit_index in (25, 26):
                scrambling_exclusion_mask[G[sfn_bit_index]] = True
            sfn_bit_index += 1
        elif payload_bit_index == 28:
            interleaved_bits[G[half_frame_bit_index]] = payload_bits[payload_bit_index]
            scrambling_exclusion_mask[G[half_frame_bit_index]] = True
        elif 29 <= payload_bit_index <= 31:
            interleaved_bits[G[ssb_block_bit_index]] = payload_bits[payload_bit_index]
            if int(max_ssb_blocks) == 64:
                scrambling_exclusion_mask[G[ssb_block_bit_index]] = True
            ssb_block_bit_index += 1
        elif payload_bit_index == 0 or payload_bit_index >= 7:
            interleaved_bits[G[other_payload_bit_index]] = payload_bits[
                payload_bit_index
            ]
            other_payload_bit_index += 1
        else:
            interleaved_bits[G[sfn_bit_index]] = payload_bits[payload_bit_index]
            sfn_bit_index += 1
    return (interleaved_bits, scrambling_exclusion_mask)


def pbch_payload_coding(x, SFN, n_hf, block_idx, N_id, L_max, k_SSB):
    payload = np.asarray([int(bit) for bit in f"{int(x):024b}"], dtype=np.uint8)
    sfn_bits = np.asarray([int(bit) for bit in f"{int(SFN):04b}"], dtype=np.uint8)[-4:]
    if int(L_max) == 64:
        block_bits = np.asarray(
            [int(bit) for bit in f"{int(block_idx):06b}"], dtype=np.uint8
        )[-6:-3]
        extra = block_bits
        m = 26
    elif int(L_max) in (4, 8):
        extra = np.asarray([int(int(k_SSB) >= 16), 0, 0], dtype=np.uint8)
        m = 29
    else:
        raise ValueError("L_max is not supported")
    a_bar = np.concatenate((payload, sfn_bits, [int(n_hf)], extra))

    v = int(sfn_bits[-3]) * 2 + int(sfn_bits[-2])
    gold = np.asarray(
        build_Gold_sequence(int(N_id), v * m + 32), dtype=np.uint8
    ).reshape(-1)[v * m :]
    output, no_scramble = _interleave_pbch_payload(a_bar, L_max)

    gold_index = 0
    for index in range(32):
        if not no_scramble[index]:
            output[index] ^= gold[gold_index]
            gold_index += 1
    return output
