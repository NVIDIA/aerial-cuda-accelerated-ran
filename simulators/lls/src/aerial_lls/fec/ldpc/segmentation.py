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

"""Shared LDPC transport-block code-block segmentation."""

from __future__ import annotations

from typing import Any

import torch

from aerial_lls.fec.crc import add_CRC_batch_torch, add_CRC_LUT
from aerial_lls.runtime.numerical_policy import resolve_device


def code_block_segment(
    TbBits: Any, C: int, K: int, F: int, K_prime: int, crc_table: Any | None = None
):
    if isinstance(TbBits, torch.Tensor):
        return code_block_segment_torch(TbBits=TbBits, C=C, K=K, F=F, K_prime=K_prime)
    np = _import_numpy()
    K = int(K)
    C = int(C)
    F = int(F)
    K_prime = int(K_prime)

    TbBits = np.asarray(TbBits, dtype=np.int16).reshape(-1)
    TbCbs = np.zeros((K, C), dtype=np.int16)

    if C == 1:
        TbCbs[: K - F, 0] = TbBits
        TbCbs[K_prime:, 0] = -1
    else:
        TbCbs[: K_prime - 24, :] = TbBits.reshape(K_prime - 24, C, order="F")
        for c in range(C):
            block_crc, _crc = add_CRC_LUT(TbCbs[: K_prime - 24, c], "24B", crc_table)
            TbCbs[:K_prime, c] = np.asarray(block_crc, dtype=np.int16)
        TbCbs[K_prime:, :] = -1

    return TbCbs


def code_block_segment_torch(
    TbBits: Any, C: int, K: int, F: int, K_prime: int, *, device=None
) -> torch.Tensor:
    target = (
        TbBits.device
        if isinstance(TbBits, torch.Tensor) and device is None
        else resolve_device(device)
    )
    blocks, k, filler, k_prime = int(C), int(K), int(F), int(K_prime)
    bits = torch.as_tensor(TbBits, dtype=torch.int16, device=target).reshape(-1)
    result = torch.zeros((k, blocks), dtype=torch.int16, device=target)
    if blocks == 1:
        result[: k - filler, 0] = bits
        result[k_prime:, 0] = -1
    else:
        payloads = bits.reshape(blocks, k_prime - 24).transpose(0, 1)
        attached, _crc = add_CRC_batch_torch(payloads, "24B", device=target)
        result[:k_prime] = attached.to(torch.int16)
        result[k_prime:, :] = -1
    return result


def _import_numpy() -> Any:
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Install numpy to run native PDSCH code-block segmentation"
        ) from exc
    return np


__all__ = ["code_block_segment", "code_block_segment_torch"]
