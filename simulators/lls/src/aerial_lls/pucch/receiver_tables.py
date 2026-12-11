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

"""Prepare LLS PUCCH receiver interpolation filters once."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch


@dataclass(frozen=True, slots=True)
class PucchReceiverTables:
    f1_frequency: torch.Tensor
    f1_center: torch.Tensor
    f1_noise: torch.Tensor
    f1_noise_dimension: int
    f2_frequency: tuple[torch.Tensor, ...]
    f3_frequency: tuple[torch.Tensor, ...]


def _pf2(prbs: int, numerology: int) -> np.ndarray:
    spread = (4.69, 2.34, 1.17, 0.59, 0.29)[numerology] * 1e-6
    center = 0.45 * spread
    spacing = 15e3 * 2**numerology
    frequency = spacing * np.arange(12 * prbs, dtype=float)
    dmrs = spacing * (np.arange(0, 12 * prbs, 3, dtype=float) + 1)
    shift = np.exp(-2j * np.pi * center * frequency)
    dmrs_shift = np.exp(-2j * np.pi * center * dmrs)
    kernel = (
        dmrs_shift[:, None]
        * dmrs_shift[None, :].conj()
        * np.sinc((dmrs[:, None] - dmrs[None, :]) * spread)
    )
    cross = (
        shift[:, None]
        * dmrs_shift[None, :].conj()
        * np.sinc((frequency[:, None] - dmrs[None, :]) * spread)
    )
    return cross @ np.linalg.inv(kernel + 10 ** (-1.5) * np.eye(4 * prbs))


def _pf3(prbs: int, numerology: int) -> np.ndarray:
    spread = (4.69, 2.34, 1.17, 0.59, 0.29)[numerology] * 1e-6
    center = 0.45 * spread
    spacing = 15e3 * 2**numerology
    frequency = spacing * np.arange(12 * prbs, dtype=float)
    shift = np.exp(-2j * np.pi * center * frequency)
    kernel = (
        shift[:, None]
        * shift[None, :].conj()
        * np.sinc((frequency[:, None] - frequency[None, :]) * spread)
    )
    return kernel @ np.linalg.inv(kernel + 10 ** (-1.5) * np.eye(12 * prbs))


@lru_cache(maxsize=8)
def _numpy_tables(numerology: int):
    spacing = 15e3 * 2**numerology
    frequency = np.arange(12, dtype=float) * spacing
    covariance = np.sinc(2e-6 * (frequency[:, None] - frequency[None, :]))
    total = np.zeros((12, 12), dtype=complex)
    for shift in (0, 2, 4, 6, 8, 10):
        sequence = np.exp(-2j * np.pi * frequency * (shift / spacing / 12))
        total += sequence[:, None] * sequence[None, :].conj() * covariance
    f1 = covariance @ np.linalg.pinv(total + 10 * np.eye(12))
    center = np.exp(2j * np.pi * frequency * (2e-6 - 1e-6) / 2)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    noise = eigenvectors[:, order][:, 4:12].conj().T
    return (
        f1,
        center,
        noise,
        tuple(_pf2(i, numerology) for i in range(1, 5)),
        tuple(_pf3(i, numerology) for i in range(1, 5)),
    )


def prepare_receiver_tables(
    numerology: int, *, device: torch.device, dtype: torch.dtype
) -> PucchReceiverTables:
    values = _numpy_tables(int(numerology))
    convert = lambda value: torch.as_tensor(value, dtype=dtype, device=device)
    return PucchReceiverTables(
        f1_frequency=convert(values[0]),
        f1_center=convert(values[1]),
        f1_noise=convert(values[2]),
        f1_noise_dimension=8,
        f2_frequency=tuple(convert(value) for value in values[3]),
        f3_frequency=tuple(convert(value) for value in values[4]),
    )


__all__ = ["PucchReceiverTables", "prepare_receiver_tables"]
