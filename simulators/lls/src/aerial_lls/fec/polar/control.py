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

"""Project-owned counterpart of MATLAB ``dciDecode``."""

from __future__ import annotations

import math

import numpy as np

from aerial_lls.fec.crc import add_CRC_LUT
from aerial_lls.fec.polar.constants import (
    P_IL_MAX,
    Q_N_MAX,
    P,
)
from aerial_lls.fec.polar.decoder import _sc_decode


def dciDecode(dcicw, A: int, L: int = 8, rnti: int = 0):
    """Decode a rate-matched DCI polar codeword and validate CRC24C.

    The decoder mirrors the project-owned MATLAB implementation: it attempts
    a fast deterministic SC decode first, then uses CRC-aided SCL decoding if
    the SC candidate fails its RNTI-unmasked CRC.
    """

    payload_size = int(A)
    list_size = int(L)
    rnti = int(rnti)
    if not 1 <= payload_size <= 140:
        raise ValueError("A must be in the range 1-140")
    if list_size < 1 or list_size & (list_size - 1):
        raise ValueError("L must be a positive power of two")
    if not 0 <= rnti <= 65535:
        raise ValueError("rnti must be in the range 0-65535")

    k_bits = payload_size + 24
    rate_matched_llrs = np.asarray(dcicw, dtype=np.float64).reshape(-1)
    if rate_matched_llrs.size == 0 or not np.all(np.isfinite(rate_matched_llrs)):
        raise ValueError("dcicw must be a nonempty vector of finite LLRs")
    e_bits = rate_matched_llrs.size
    if k_bits > e_bits:
        raise ValueError(f"The DCI payload plus CRC ({k_bits} bits) exceeds E={e_bits}")

    n_bits = _codeblock_size(k_bits, e_bits)
    encoded_llrs = _rate_recover(llrs=rate_matched_llrs, N=n_bits, K=k_bits, E=e_bits)
    info_positions = _information_positions(n_bits, k_bits, e_bits)
    info_mask = np.zeros(n_bits, dtype=bool)
    info_mask[info_positions] = True
    u_hat, _beta = _sc_decode(encoded_llrs, info_mask)
    fast_candidate = u_hat[info_positions]
    payload, crc_passed = _decode_candidate(fast_candidate, payload_size, rnti)
    if crc_passed:
        return payload.reshape(-1, 1), 0

    candidates, path_metrics = _polar_scl_decode(
        encoded_llrs, info_positions, list_size
    )
    candidate_payloads = []
    passing_paths = []
    for path_index in range(candidates.shape[1]):
        candidate_payload, passed = _decode_candidate(
            candidates[:, path_index], payload_size, rnti
        )
        candidate_payloads.append(candidate_payload)
        if passed:
            passing_paths.append(path_index)

    if passing_paths:
        passing = np.asarray(passing_paths, dtype=np.int64)
        selected = int(passing[np.argmin(path_metrics[passing])])
        crc_error = 0
    else:
        selected = int(np.argmin(path_metrics))
        crc_error = 1
    return candidate_payloads[selected].reshape(-1, 1), crc_error


def _codeblock_size(K: int, E: int) -> int:
    ceil_log_e = math.ceil(math.log2(E))
    if E <= (9 / 8) * 2 ** (ceil_log_e - 1) and K / E < 9 / 16:
        n1 = ceil_log_e - 1
    else:
        n1 = ceil_log_e
    n2 = math.ceil(math.log2(K / (1 / 8)))
    return 2 ** max(min(n1, n2, 9), 5)


def _subblock_indices(N: int):
    return np.asarray(
        [P[(32 * index) // N] * (N // 32) + index % (N // 32) for index in range(N)],
        dtype=np.int64,
    )


def _rate_recover(llrs, N: int, K: int, E: int):
    y_llrs = np.zeros(N, dtype=np.float64)
    if E >= N:
        for index, value in enumerate(llrs):
            y_llrs[index % N] += value
    elif K / E <= 7 / 16:
        y_llrs[N - E :] = llrs
    else:
        y_llrs[:E] = llrs
        y_llrs[E:] = np.inf
    encoded_llrs = np.empty(N, dtype=np.float64)
    encoded_llrs[_subblock_indices(N)] = y_llrs
    return encoded_llrs


def _information_positions(N: int, K: int, E: int):
    q_0n = [value for value in Q_N_MAX if value < N]
    forbidden: list[int] = []
    if E < N:
        indices = _subblock_indices(N).tolist()
        if K / E <= 7 / 16:
            forbidden.extend(indices[: N - E])
            if E >= 3 * N / 4:
                forbidden.extend(range(math.ceil(3 * N / 4 - E / 2)))
            else:
                forbidden.extend(range(math.ceil(9 * N / 16 - E / 4)))
        else:
            forbidden.extend(indices[E:])
    forbidden_set = set(forbidden)
    candidates = [value for value in q_0n if value not in forbidden_set]
    if len(candidates) < K:
        raise ValueError(f"Unable to select {K} DCI polar information positions")
    return np.sort(np.asarray(candidates[-K:], dtype=np.int64))


def _decode_candidate(interleaved, payload_size: int, rnti: int):
    k_bits = len(interleaved)
    pi_il = np.asarray(
        [value - (164 - k_bits) for value in P_IL_MAX if value >= 164 - k_bits],
        dtype=np.int64,
    )
    if pi_il.size != k_bits:
        raise ValueError("Invalid DCI polar input-interleaver table")
    decoded = np.empty(k_bits, dtype=np.uint8)
    decoded[pi_il] = np.asarray(interleaved, dtype=np.uint8)
    payload = decoded[:payload_size]
    received_crc = decoded[payload_size:].copy()
    rnti_bits_msb_first = np.asarray(
        [(rnti >> bit) & 1 for bit in range(15, -1, -1)], dtype=np.uint8
    )
    received_crc[-16:] ^= rnti_bits_msb_first
    _with_crc, expected_crc = add_CRC_LUT(
        np.concatenate((np.ones(24, dtype=np.uint8), payload)), "24C"
    )
    passed = np.array_equal(received_crc, np.asarray(expected_crc, dtype=np.uint8))
    return payload, passed


def _polar_scl_decode(channel_llrs, information_positions, list_size: int):
    n_bits = len(channel_llrs)
    is_information = np.zeros(n_bits, dtype=bool)
    is_information[information_positions] = True
    decisions = np.zeros((n_bits, 1), dtype=np.uint8)
    path_metrics = np.zeros(1, dtype=np.float64)
    for bit_index in range(n_bits):
        bit_llrs = np.asarray(
            [
                _sc_bit_llr(channel_llrs, decisions[:, path], bit_index)
                for path in range(decisions.shape[1])
            ]
        )
        if not is_information[bit_index]:
            path_metrics += np.abs(bit_llrs) * (bit_llrs < 0)
            continue
        path_count = decisions.shape[1]
        children = np.repeat(decisions, 2, axis=1)
        children[bit_index, 1::2] = 1
        child_metrics = np.empty(2 * path_count, dtype=np.float64)
        child_metrics[0::2] = path_metrics + np.abs(bit_llrs) * (bit_llrs < 0)
        child_metrics[1::2] = path_metrics + np.abs(bit_llrs) * (bit_llrs >= 0)
        order = np.argsort(child_metrics, kind="stable")[:list_size]
        decisions = children[:, order]
        path_metrics = child_metrics[order]
    return decisions[information_positions, :], path_metrics


def _sc_bit_llr(alpha, decisions, bit_index: int):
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
    for stage in range(int(np.log2(codeword.size))):
        step = 2**stage
        for start in range(0, codeword.size, 2 * step):
            codeword[start : start + step] ^= codeword[start + step : start + 2 * step]
    return codeword
