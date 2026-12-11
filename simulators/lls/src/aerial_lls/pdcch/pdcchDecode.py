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

"""Project-owned counterpart of MATLAB ``pdcchDecode``."""

from __future__ import annotations

import numpy as np
import torch

from aerial_lls.common.gold import build_Gold_sequence, build_Gold_sequence_torch


def pdcchDecode(symbols, n_id: int, rnti: int):
    """Soft-demodulate and descramble PDCCH QPSK symbols.

    Positive LLR values represent bit zero, matching the convention consumed
    by :func:`dciDecode` and the project-owned MATLAB implementation.
    """

    tensor_path = isinstance(symbols, torch.Tensor)
    received = (
        symbols.to(torch.complex128).reshape(-1)
        if tensor_path
        else np.asarray(symbols, dtype=np.complex128).reshape(-1)
    )
    finite = (
        torch.all(torch.isfinite(received))
        if tensor_path
        else np.all(np.isfinite(received))
    )
    if not bool(finite):
        raise ValueError("symbols must contain finite values")
    n_id = int(n_id)
    rnti = int(rnti)
    if not 0 <= n_id <= 65535:
        raise ValueError("n_id must be in the range 0-65535")
    if not 0 <= rnti <= 65535:
        raise ValueError("rnti must be in the range 0-65535")

    if tensor_path:
        llrs = torch.empty(
            2 * received.numel(), dtype=torch.float64, device=received.device
        )
        llrs[0::2] = received.real
        llrs[1::2] = received.imag
        c_init = (rnti * 2**16 + n_id) % 2**31
        sequence = (
            build_Gold_sequence_torch(c_init, llrs.numel(), device=received.device)
            .to(torch.int8)
            .reshape(-1)
        )
        llrs *= 1 - 2 * sequence
        return llrs.reshape(-1, 1)
    llrs = np.empty(2 * received.size, dtype=np.float64)
    llrs[0::2] = received.real
    llrs[1::2] = received.imag
    c_init = (rnti * 2**16 + n_id) % 2**31
    sequence = np.asarray(
        build_Gold_sequence(c_init, llrs.size), dtype=np.uint8
    ).reshape(-1)
    llrs *= 1 - 2 * sequence.astype(np.int8)
    return llrs.reshape(-1, 1)
