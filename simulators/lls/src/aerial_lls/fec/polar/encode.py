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

"""Line-to-line translation of ``nr_matlab/shared/polar_encode.m``."""

from __future__ import annotations

import math

import numpy as np
import torch

from aerial_lls.fec.polar.constants import (
    P_IL_MAX,
    Q_N_MAX,
    P,
)


def _select_polar_information_positions(
    E: int, K: int, N: int
) -> tuple[np.ndarray, np.ndarray]:
    """Select reliable information positions while respecting rate-matching exclusions."""
    q_0n = [value for value in Q_N_MAX if value < N]
    forbidden: list[int] = []
    if E < N:
        j = [P[32 * index // N] * (N // 32) + index % (N // 32) for index in range(N)]
        if K / E <= 7 / 16:
            forbidden.extend(j[: N - E])
            if E >= 3 * N / 4:
                forbidden.extend(range(math.ceil(3 * N / 4 - E / 2)))
            else:
                forbidden.extend(range(math.ceil(9 * N / 16 - E / 4)))
        else:
            forbidden.extend(j[E:])
    forbidden_set = set(forbidden)
    q_in_tmp = [value for value in q_0n if value not in forbidden_set]
    q_in = np.asarray(q_in_tmp[-K:], dtype=np.int64)
    q_in_sorted = np.sort(q_in)
    return (q_in, q_in_sorted)


def _apply_polar_encoding_butterflies(
    n: int, N: int, encoded: np.ndarray | torch.Tensor, tensor_path: bool
) -> None:
    """Apply each polar butterfly in place in the original stage and block order."""
    for stage in range(n):
        stride = 2**stage
        for start in range(0, N, 2 * stride):
            encoded[start : start + stride] = (
                torch.bitwise_xor(
                    encoded[start : start + stride],
                    encoded[start + stride : start + 2 * stride],
                )
                if tensor_path
                else np.bitwise_xor(
                    encoded[start : start + stride],
                    encoded[start + stride : start + 2 * stride],
                )
            )


def polar_encode(c, K: int, E: int, return_debug: bool = False):
    """Encode one downlink polar code block using 38.212 ordering."""

    K = int(K)
    E = int(E)
    tensor_path = isinstance(c, torch.Tensor)
    source = (
        torch.as_tensor(c, dtype=torch.uint8, device=c.device).reshape(-1)[:K]
        if tensor_path
        else np.asarray(c, dtype=np.uint8).reshape(-1)[:K]
    )
    source_size = source.numel() if tensor_path else source.size
    if source_size != K:
        raise ValueError(f"polar_encode expected K={K} bits, got {source_size}")

    ceil_log_e = math.ceil(math.log2(E))
    if E <= (9 / 8) * 2 ** (ceil_log_e - 1) and K / E < 9 / 16:
        n1 = ceil_log_e - 1
    else:
        n1 = ceil_log_e
    n2 = math.ceil(math.log2(K / (1 / 8)))
    n = max(min(n1, n2, 9), 5)
    N = 2**n

    pi_il = np.asarray(
        [value - (164 - K) for value in P_IL_MAX if value >= 164 - K],
        dtype=np.int64,
    )
    if pi_il.size != K:
        raise AssertionError("invalid downlink polar interleaver")
    if tensor_path:
        pi_il_index = torch.as_tensor(pi_il, dtype=torch.long, device=source.device)
        interleaved = source.index_select(0, pi_il_index)
    else:
        interleaved = source[pi_il]

    q_in, q_in_sorted = _select_polar_information_positions(E, K, N)
    u = (
        torch.zeros(N, dtype=torch.uint8, device=source.device)
        if tensor_path
        else np.zeros(N, dtype=np.uint8)
    )
    # MATLAB assigns through a logical mask. Logical indexing walks the
    # selected codeword positions in ascending numeric order, not in the
    # reliability-sequence order retained by Q_IN.
    if tensor_path:
        q_index = torch.as_tensor(q_in_sorted, dtype=torch.long, device=source.device)
        u.index_copy_(0, q_index, interleaved)
    else:
        u[q_in_sorted] = interleaved

    encoded = u.clone() if tensor_path else u.copy()
    _apply_polar_encoding_butterflies(
        n=n, N=N, encoded=encoded, tensor_path=tensor_path
    )

    if not return_debug:
        return encoded.reshape(-1, 1), N

    c_idx_to_cp_idx = np.empty(K, dtype=np.int64)
    for cp_idx, c_idx in enumerate(pi_il):
        c_idx_to_cp_idx[c_idx] = cp_idx
    debug = {
        "c": source.clone() if tensor_path else source.copy(),
        "cpIdx2cIdx": pi_il,
        "cIdx2cpIdx": c_idx_to_cp_idx,
        "c_prime": interleaved.clone() if tensor_path else interleaved.copy(),
        "Q_IN": q_in,
        "cpIdx2uIdx": q_in_sorted,
        "u": u,
    }
    debug["cIdx2uIdx"] = debug["cpIdx2uIdx"][c_idx_to_cp_idx]
    return encoded.reshape(-1, 1), N, debug
