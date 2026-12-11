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

"""Shared PDSCH/PUSCH DMRS sequence generation."""

from __future__ import annotations

import math
from typing import Any

import torch

from aerial_lls.common.gold import build_Gold_sequence, build_Gold_sequence_torch
from aerial_lls.common.pxsch.frequency_scrambling import build_freq_scrambling_sequence
from aerial_lls.runtime.device_constants import device_resource
from aerial_lls.runtime.numerical_policy import active_dtype_policy, resolve_device


def gen_dmrs_sym(slotNumber: int, Nf: int, Nt: int, N_dmrs_id: int):
    np = _import_numpy()
    r_dmrs = np.zeros((Nf // 2, Nt, 2), dtype=np.complex128)
    scrSeq = np.zeros((Nf, Nt, 2), dtype=np.uint8)
    for n_scid in range(2):
        for t in range(1, Nt + 1):
            c_init = (
                2**17 * (slotNumber * Nt + t) * (2 * N_dmrs_id + 1)
                + 2 * N_dmrs_id
                + n_scid
            )
            c_init = c_init % 2**31
            c = build_Gold_sequence(c_init, Nf)
            scrSeq[:, t - 1, n_scid] = c.reshape(-1)
            r_dmrs[:, t - 1, n_scid] = build_freq_scrambling_sequence(
                c, Nf // 2
            ).reshape(-1)
    return r_dmrs, scrSeq


def gen_dmrs_sym_torch(
    slotNumber: int,
    Nf: int,
    Nt: int,
    N_dmrs_id: int,
    *,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate the two PUSCH DMRS scrambling lanes directly in Torch."""

    target = resolve_device(device)
    complex_dtype = active_dtype_policy().complex
    real_dtype = torch.float64 if complex_dtype == torch.complex128 else torch.float32
    r_dmrs = torch.zeros((int(Nf) // 2, int(Nt), 2), dtype=complex_dtype, device=target)
    sequences = torch.zeros((int(Nf), int(Nt), 2), dtype=torch.uint8, device=target)
    for n_scid in range(2):
        for symbol in range(1, int(Nt) + 1):
            c_init = (
                2**17 * (int(slotNumber) * int(Nt) + symbol) * (2 * int(N_dmrs_id) + 1)
                + 2 * int(N_dmrs_id)
                + n_scid
            ) % 2**31
            sequence = build_Gold_sequence_torch(
                c_init, int(Nf), device=target
            ).reshape(-1)
            pairs = sequence.reshape(-1, 2).to(real_dtype)
            symbols = torch.complex(1.0 - 2.0 * pairs[:, 0], 1.0 - 2.0 * pairs[:, 1])
            sequences[:, symbol - 1, n_scid] = sequence
            r_dmrs[:, symbol - 1, n_scid] = math.sqrt(0.5) * symbols.to(complex_dtype)
    return r_dmrs, sequences


def cached_gen_dmrs_sym_torch(
    slotNumber: int,
    Nf: int,
    Nt: int,
    N_dmrs_id: int,
    *,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a process-local read-only PUSCH DMRS reference.

    PUSCH generation and detection request the same reference in immediate
    succession.  The device and active complex dtype are part of the key so
    exact and fast execution never share incompatible tensors.
    """

    target = resolve_device(device)
    dtype_key = str(active_dtype_policy().complex)
    return _cached_gen_dmrs_sym_torch(
        slot_number=int(slotNumber),
        n_frequency=int(Nf),
        n_symbols=int(Nt),
        dmrs_identity=int(N_dmrs_id),
        device_key=str(target),
        dtype_key=dtype_key,
    )


def _cached_gen_dmrs_sym_torch(
    slot_number: int,
    n_frequency: int,
    n_symbols: int,
    dmrs_identity: int,
    device_key: str,
    dtype_key: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    key = (slot_number, n_frequency, n_symbols, dmrs_identity, device_key, dtype_key)
    return device_resource(
        "pusch:dmrs-symbols",
        key,
        lambda: gen_dmrs_sym_torch(
            slotNumber=slot_number,
            Nf=n_frequency,
            Nt=n_symbols,
            N_dmrs_id=dmrs_identity,
            device=device_key,
        ),
        family="pusch",
        kind="device-reference",
    )


def _import_numpy() -> Any:
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Install numpy to run native DMRS symbol generation"
        ) from exc
    return np


__all__ = ["cached_gen_dmrs_sym_torch", "gen_dmrs_sym", "gen_dmrs_sym_torch"]
