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

"""Project-owned BCH decoder replacing MATLAB 5G Toolbox ``nrBCHDecode``."""

from __future__ import annotations

import numpy as np

from aerial_lls.common.gold import build_Gold_sequence
from aerial_lls.fec.crc import add_CRC_LUT
from aerial_lls.fec.polar.constants import P_IL_MAX
from aerial_lls.fec.polar.control import _information_positions, _rate_recover
from aerial_lls.fec.polar.decoder import _sc_decode
from aerial_lls.ssb.pbch_payload_coding import G


def bchDecoder(cdBlk, L, Lssb, NcellID):
    llrs = np.asarray(cdBlk, dtype=np.float64).reshape(-1)
    list_size = int(L)
    if list_size < 1 or list_size & (list_size - 1):
        raise ValueError("L must be a positive power of two")
    l_ssb = int(Lssb)
    if l_ssb not in (4, 8, 64):
        raise ValueError("Lssb must be 4, 8, or 64")
    cell_id = int(NcellID)
    if not 0 <= cell_id <= 1007:
        raise ValueError("NcellID must be in the range 0-1007")
    if llrs.size < 512:
        raise ValueError("BCH coded block must contain at least 512 LLRs")

    k, n, e = 56, 512, llrs.size
    recovered = _rate_recover(llrs=llrs, N=n, K=k, E=e)
    info_positions = _information_positions(n, k, e)
    fast_candidate = _polar_sc_decode(recovered, info_positions)
    if _crc_passes(fast_candidate):
        decoded_candidate = fast_candidate
        error = 0
    else:
        candidates, metrics = _polar_scl_decode(recovered, info_positions, list_size)
        decoded = np.column_stack([_input_deinterleave(item) for item in candidates.T])
        passing = np.flatnonzero(
            [_crc_passes(decoded[:, path]) for path in range(decoded.shape[1])]
        )
        if passing.size:
            selected = int(passing[np.argmin(metrics[passing])])
            error = 0
        else:
            selected = int(np.argmin(metrics))
            error = 1
        decoded_candidate = decoded[:, selected]
    scrambled = decoded_candidate[:32].astype(np.uint8)

    if error:
        a_bar = np.zeros(32, dtype=np.uint8)
    else:
        a_bar = _decode_pbch_payload(scrambled, l_ssb, cell_id)
    transport = a_bar[:24].reshape(-1, 1)
    sfn4lsb = a_bar[24:28].reshape(-1, 1)
    hrf = int(a_bar[28])
    offset = a_bar[29:32].reshape(-1, 1) if l_ssb == 64 else int(a_bar[29])
    return scrambled.reshape(-1, 1), error, transport, sfn4lsb, hrf, offset


def _polar_sc_decode(channel_llrs, information_positions):
    information_mask = np.zeros(len(channel_llrs), dtype=bool)
    information_mask[information_positions] = True
    decisions, _partial_sums = _sc_decode(channel_llrs, information_mask)
    return _input_deinterleave(decisions[information_positions])


def _crc_passes(decoded):
    decoded = np.asarray(decoded, dtype=np.uint8).reshape(-1)
    _with_crc, expected = add_CRC_LUT(decoded[:32], "24C")
    return np.array_equal(decoded[32:], np.asarray(expected, dtype=np.uint8))


def _polar_scl_decode(channel_llrs, information_positions, list_size):
    n = len(channel_llrs)
    is_information = np.zeros(n, dtype=bool)
    is_information[information_positions] = True
    decisions = np.zeros((n, 1), dtype=np.uint8)
    metrics = np.zeros(1, dtype=np.float64)
    for bit_index in range(n):
        bit_llrs = np.asarray(
            [
                _sc_bit_llr(channel_llrs, decisions[:, path], bit_index)
                for path in range(decisions.shape[1])
            ]
        )
        if not is_information[bit_index]:
            metrics += np.abs(bit_llrs) * (bit_llrs < 0)
            continue
        path_count = decisions.shape[1]
        children = np.repeat(decisions, 2, axis=1)
        children[bit_index, 1::2] = 1
        child_metrics = np.empty(2 * path_count, dtype=np.float64)
        child_metrics[0::2] = metrics + np.abs(bit_llrs) * (bit_llrs < 0)
        child_metrics[1::2] = metrics + np.abs(bit_llrs) * (bit_llrs >= 0)
        order = np.argsort(child_metrics, kind="stable")[:list_size]
        decisions = children[:, order]
        metrics = child_metrics[order]
    return decisions[information_positions, :], metrics


def _sc_bit_llr(alpha, decisions, bit_index):
    alpha = np.asarray(alpha, dtype=np.float64).reshape(-1)
    if alpha.size == 1:
        return float(alpha[0])
    half = alpha.size // 2
    alpha0, alpha1 = alpha[:half], alpha[half:]
    if bit_index < half:
        child = (
            np.sign(alpha0)
            * np.sign(alpha1)
            * np.minimum(np.abs(alpha0), np.abs(alpha1))
        )
        return _sc_bit_llr(child, decisions[:half], bit_index)
    left_codeword = _polar_transform(decisions[:half])
    child = (1 - 2 * left_codeword.astype(np.int8)) * alpha0 + alpha1
    return _sc_bit_llr(child, decisions[half:], bit_index - half)


def _polar_transform(source):
    codeword = np.asarray(source, dtype=np.uint8).reshape(-1).copy()
    stage_count = int(np.log2(codeword.size))
    for stage in range(stage_count):
        step = 2**stage
        for start in range(0, codeword.size, 2 * step):
            codeword[start : start + step] ^= codeword[start + step : start + 2 * step]
    return codeword


def _input_deinterleave(interleaved):
    k = len(interleaved)
    pi = np.asarray(
        [value - (164 - k) for value in P_IL_MAX if value >= 164 - k],
        dtype=np.int64,
    )
    decoded = np.zeros(k, dtype=np.uint8)
    decoded[pi] = np.asarray(interleaved, dtype=np.uint8)
    return decoded


def _decode_pbch_payload(scrambled, l_ssb, cell_id):
    v = 2 * int(scrambled[G[7]]) + int(scrambled[G[8]])
    is_scrambled = np.ones(32, dtype=bool)
    j_sfn, j_hrf, j_ssb = 0, 10, 11
    for index in range(32):
        if (0 < index <= 6) or (24 <= index <= 27):
            if index in (25, 26):
                is_scrambled[G[j_sfn]] = False
            j_sfn += 1
        elif index == 28:
            is_scrambled[G[j_hrf]] = False
        elif index >= 29:
            if l_ssb == 64:
                is_scrambled[G[j_ssb]] = False
            j_ssb += 1
    m = 26 if l_ssb == 64 else 29
    gold = np.asarray(
        build_Gold_sequence(cell_id, (v + 1) * m), dtype=np.uint8
    ).reshape(-1)[v * m :]
    sequence = np.zeros(32, dtype=np.uint8)
    sequence[is_scrambled] = gold
    interleaved = np.bitwise_xor(scrambled, sequence)
    a_bar = np.zeros(32, dtype=np.uint8)
    j_sfn, j_hrf, j_ssb, j_other = 0, 10, 11, 14
    for index in range(32):
        if (0 < index <= 6) or (24 <= index <= 27):
            a_bar[index] = interleaved[G[j_sfn]]
            j_sfn += 1
        elif index == 28:
            a_bar[index] = interleaved[G[j_hrf]]
        elif index >= 29:
            a_bar[index] = interleaved[G[j_ssb]]
            j_ssb += 1
        else:
            a_bar[index] = interleaved[G[j_other]]
            j_other += 1
    return a_bar
