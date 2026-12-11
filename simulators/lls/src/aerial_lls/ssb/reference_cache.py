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

"""Worker-local SSB reference banks for NumPy and Torch consumers."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch
from numpy.typing import NDArray

from aerial_lls.runtime.device_constants import device_resource


@lru_cache(maxsize=1)
def pss_bank_numpy() -> NDArray[np.generic]:
    from aerial_lls.ssb.gen_pss import gen_pss

    bank = np.stack([gen_pss(index) for index in range(3)]).astype(np.int8)
    bank.setflags(write=False)
    return bank


@lru_cache(maxsize=3)
def sss_bank_numpy(n_id2: int) -> NDArray[np.generic]:
    from aerial_lls.ssb.gen_sss import gen_sss

    bank = np.stack([gen_sss(index, int(n_id2)) for index in range(336)]).astype(
        np.int8
    )
    bank.setflags(write=False)
    return bank


@lru_cache(maxsize=256)
def dmrs_bank_numpy(n_id: int) -> NDArray[np.generic]:
    from aerial_lls.ssb.gen_pbch_dmrs import gen_pbch_dmrs

    bank = np.stack(
        [np.asarray(gen_pbch_dmrs(index, int(n_id))).reshape(-1) for index in range(8)]
    )
    bank.setflags(write=False)
    return bank


def _pss_bank_torch(device_key: str, dtype: torch.dtype) -> torch.Tensor:
    key = (str(device_key), dtype)
    return device_resource(
        "ssb:pss-bank",
        key,
        lambda: torch.as_tensor(
            pss_bank_numpy().copy(), device=torch.device(device_key)
        ).to(dtype),
        family="ssb",
        kind="device-reference",
    )


def _sss_bank_torch(n_id2: int, device_key: str, dtype: torch.dtype) -> torch.Tensor:
    key = (int(n_id2), str(device_key), dtype)
    return device_resource(
        "ssb:sss-bank",
        key,
        lambda: torch.as_tensor(
            sss_bank_numpy(int(n_id2)).copy(), device=torch.device(device_key)
        ).to(dtype),
        family="ssb",
        kind="device-reference",
    )


def _dmrs_bank_torch(n_id: int, device_key: str, dtype: torch.dtype) -> torch.Tensor:
    key = (int(n_id), str(device_key), dtype)
    return device_resource(
        "ssb:dmrs-bank",
        key,
        lambda: torch.as_tensor(
            dmrs_bank_numpy(int(n_id)).copy(), device=torch.device(device_key)
        ).to(dtype),
        family="ssb",
        kind="device-reference",
    )


def pss_bank_torch(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return _pss_bank_torch(str(device), dtype)


def sss_bank_torch(
    n_id2: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    return _sss_bank_torch(int(n_id2), str(device), dtype)


def dmrs_bank_torch(
    n_id: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    return _dmrs_bank_torch(int(n_id), str(device), dtype)


def _indices_torch(n_id: int, device_key: str) -> tuple[torch.Tensor, ...]:
    key = (int(n_id), str(device_key))
    return device_resource(
        "ssb:mapping-indices",
        key,
        lambda: _build_indices_torch(*key),
        family="ssb",
        kind="device-index",
    )


def _build_indices_torch(n_id: int, device_key: str) -> tuple[torch.Tensor, ...]:
    from aerial_lls.ssb.genSsbIdx import genSsbIdx

    indices = genSsbIdx(int(n_id))
    device = torch.device(device_key)
    return tuple(
        torch.as_tensor(getattr(indices, name), dtype=torch.long, device=device)
        for name in ("qam_idx", "dmrs_idx", "pss_idx", "sss_idx")
    )


def indices_torch(n_id: int, device: torch.device) -> tuple[torch.Tensor, ...]:
    return _indices_torch(int(n_id), str(device))


__all__ = [
    "dmrs_bank_numpy",
    "dmrs_bank_torch",
    "indices_torch",
    "pss_bank_numpy",
    "pss_bank_torch",
    "sss_bank_numpy",
    "sss_bank_torch",
]
