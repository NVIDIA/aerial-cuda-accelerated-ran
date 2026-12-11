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

"""Line-by-line translation of ``PucchF34UciMultiplexing.m``."""

from __future__ import annotations

import numpy as np
import torch


def _layout(n_sym, n_dmrs):
    key = (int(n_sym), int(n_dmrs))
    layouts = {
        (4, 1): ([0, 2, 3], [[0, 2], [3]]),
        (4, 2): ([1, 3], [[1, 3]]),
        (5, 2): ([1, 2, 4], [[1, 2, 4]]),
        (6, 2): ([0, 2, 3, 5], [[0, 2, 3, 5]]),
        (7, 2): ([0, 2, 3, 5, 6], [[0, 2, 3, 5], [6]]),
        (8, 2): ([0, 2, 3, 4, 6, 7], [[0, 2, 4, 6], [3, 7]]),
        (9, 2): ([0, 2, 3, 4, 5, 7, 8], [[0, 2, 5, 7], [3, 4, 8]]),
        (10, 2): ([0, 1, 3, 4, 5, 6, 8, 9], [[1, 3, 6, 8], [0, 4, 5, 9]]),
        (10, 4): ([0, 2, 4, 5, 7, 9], [[0, 2, 4, 5, 7, 9]]),
        (11, 2): ([0, 1, 3, 4, 5, 6, 8, 9, 10], [[1, 3, 6, 8], [0, 4, 5, 9], [10]]),
        (11, 4): ([0, 2, 4, 5, 7, 8, 10], [[0, 2, 4, 5, 7, 8, 10]]),
        (12, 2): (
            [0, 1, 3, 4, 5, 6, 7, 9, 10, 11],
            [[1, 3, 7, 9], [0, 4, 6, 10], [5, 11]],
        ),
        (12, 4): ([0, 2, 3, 5, 6, 8, 9, 11], [[0, 2, 3, 5, 6, 8, 9, 11]]),
        (13, 2): (
            [0, 1, 3, 4, 5, 6, 7, 8, 10, 11, 12],
            [[1, 3, 8, 10], [0, 4, 7, 11], [5, 6, 12]],
        ),
        (13, 4): ([0, 2, 3, 5, 6, 8, 9, 10, 12], [[0, 2, 3, 5, 6, 8, 10, 12], [9]]),
        (14, 2): (
            [0, 1, 2, 4, 5, 6, 7, 8, 9, 11, 12, 13],
            [[2, 4, 9, 11], [1, 5, 8, 12], [0, 6, 7, 13]],
        ),
        (14, 4): (
            [0, 2, 3, 4, 6, 7, 9, 10, 11, 13],
            [[0, 2, 4, 6, 7, 9, 11, 13], [3, 10]],
        ),
    }
    if key not in layouts:
        raise ValueError(f"unsupported PUCCH allocation {key}")
    return layouts[key]


def _sequence_mask(nSym, nSym_dmrs, pi2Bpsk, nSymUci, E_seq1):
    symbols, sets = _layout(nSym, nSym_dmrs)
    q_m = 1 if int(pi2Bpsk) else 2
    cumulative = np.cumsum([len(group) for group in sets])
    target = int(E_seq1)
    j = int(np.flatnonzero(cumulative * int(nSymUci) * q_m >= target)[0])
    prior = set(value for group in sets[:j] for value in group)
    boundary = set(sets[j])
    previous = 0 if j == 0 else cumulative[j - 1]
    n_bar = (target - previous * int(nSymUci) * q_m) // (len(sets[j]) * q_m)
    remainder = ((target - previous * int(nSymUci) * q_m) // q_m) % len(sets[j])
    mask = np.zeros((len(symbols), int(nSymUci), q_m), dtype=bool)
    for row, symbol in enumerate(symbols):
        if symbol in prior:
            mask[row, :, :] = True
        elif symbol in boundary:
            gamma = int(remainder > 0)
            remainder -= 1
            mask[row, : n_bar + gamma, :] = True
    return mask


def PucchF34UciMultiplexing(
    nSym, nSym_dmrs, pi2Bpsk, nSymUci, E_seq1, E_seq2, UciSeq1, UciSeq2
):
    mask = _sequence_mask(
        nSym=nSym, nSym_dmrs=nSym_dmrs, pi2Bpsk=pi2Bpsk, nSymUci=nSymUci, E_seq1=E_seq1
    )
    if isinstance(UciSeq1, torch.Tensor) or isinstance(UciSeq2, torch.Tensor):
        source = UciSeq1 if isinstance(UciSeq1, torch.Tensor) else UciSeq2
        device = source.device
        one = torch.as_tensor(UciSeq1, dtype=torch.uint8, device=device).reshape(-1)
        two = torch.as_tensor(UciSeq2, dtype=torch.uint8, device=device).reshape(-1)
        selector = torch.as_tensor(mask.reshape(-1), dtype=torch.bool, device=device)
        output = torch.empty(selector.numel(), dtype=torch.uint8, device=device)
        output[selector] = one[: int(E_seq1)]
        output[~selector] = two[: int(E_seq2)]
        return output
    grid = np.empty(
        mask.shape,
        dtype=np.asarray(UciSeq1).dtype if int(E_seq1) else np.asarray(UciSeq2).dtype,
    )
    flat = grid.reshape(-1)
    selector = mask.reshape(-1)
    flat[selector] = np.asarray(UciSeq1).reshape(-1)[: int(E_seq1)]
    flat[~selector] = np.asarray(UciSeq2).reshape(-1)[: int(E_seq2)]
    return flat


__all__ = ["PucchF34UciMultiplexing"]
