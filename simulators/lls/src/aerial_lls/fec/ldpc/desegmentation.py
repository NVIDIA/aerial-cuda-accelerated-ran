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

"""Shared LDPC code-block desegmentation."""

from __future__ import annotations

from typing import Any

import torch

from aerial_lls.fec.crc import CRC_decode, CRC_decode_torch
from aerial_lls.runtime.numerical_policy import resolve_device


def block_desegment(TbCbs_est: Any, C: int, K_prime: int, table: Any | None = None):
    if isinstance(TbCbs_est, torch.Tensor):
        return block_desegment_torch(TbCbs_est, C, K_prime)
    np = _import_numpy()
    C = int(C)
    K_prime = int(K_prime)
    TbCbs_est = np.asarray(TbCbs_est, dtype=np.int16)
    if TbCbs_est.ndim == 1:
        TbCbs_est = TbCbs_est.reshape(-1, C, order="F")

    if C == 1:
        TbCrc_est = np.zeros((K_prime, 1), dtype=np.int16)
    else:
        TbCrc_est = np.zeros((K_prime - 24, C), dtype=np.int16)

    cbErr = np.zeros((C, 1), dtype=np.int16)

    TbCbs_est = TbCbs_est[:K_prime, :]

    if C > 1:
        for c in range(C):
            TbCrc_est[:, c : c + 1], cbErr[c, 0] = CRC_decode(
                TbCbs_est[:, c], "24B", table
            )
    else:
        TbCrc_est = TbCbs_est

    TbCrc_est = TbCrc_est.reshape(-1, 1, order="F")
    return TbCrc_est, cbErr


def block_desegment_torch(
    TbCbs_est: Any, C: int, K_prime: int, *, device=None
) -> tuple[torch.Tensor, torch.Tensor]:
    target = (
        TbCbs_est.device
        if isinstance(TbCbs_est, torch.Tensor) and device is None
        else resolve_device(device)
    )
    blocks, k_prime = int(C), int(K_prime)
    values = torch.as_tensor(TbCbs_est, dtype=torch.int16, device=target)
    if values.ndim == 1:
        values = values.reshape(blocks, -1).transpose(0, 1)
    values = values[:k_prime]
    errors = torch.zeros((blocks, 1), dtype=torch.int16, device=target)
    if blocks == 1:
        decoded = values
    else:
        payloads: list[torch.Tensor] = []
        for block in range(blocks):
            payload, error = CRC_decode_torch(
                values[:, block], "24B", device=target, error_as_tensor=True
            )
            payloads.append(payload.reshape(-1).to(torch.int16))
            errors[block, 0] = error
        decoded = torch.stack(payloads, dim=1)
    return decoded.transpose(0, 1).reshape(-1, 1), errors


def _import_numpy() -> Any:
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Install numpy to run native PUSCH block desegmentation"
        ) from exc
    return np


__all__ = ["block_desegment", "block_desegment_torch"]
