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

"""Line-by-line translation seed for ``nr_matlab/pxsch/scramble_uci_pusch.m``."""

from __future__ import annotations

import torch

from aerial_lls.common.gold import build_Gold_sequence, build_Gold_sequence_torch
from aerial_lls.runtime.numerical_policy import resolve_device


def scramble_uci_pusch(in_bits, E, nRNTI, nID):
    if isinstance(in_bits, torch.Tensor):
        return scramble_uci_pusch_torch(in_bits=in_bits, E=E, nRNTI=nRNTI, nID=nID)
    np = _import_numpy()
    E = int(E)
    in_bits = np.asarray(in_bits, dtype=np.int16).reshape(-1)
    c_init = int(nRNTI) * 2**15 + int(nID)
    if E < 4:
        c = build_Gold_sequence(c_init, 4).reshape(-1)
    else:
        c = build_Gold_sequence(c_init, E).reshape(-1)
    out = np.zeros(E, dtype=np.uint8)
    for bitIdx in range(E):
        bitTemp = int(in_bits[bitIdx])
        if bitTemp == -1:
            out[bitIdx] = 1
        elif bitTemp == -2:
            out[bitIdx] = out[bitIdx - 1]
        else:
            out[bitIdx] = (bitTemp + int(c[bitIdx])) % 2
    return out.reshape(-1, 1)


def scramble_uci_pusch_torch(
    in_bits,
    E,
    nRNTI,
    nID,
    *,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Scramble UCI multiplexing sentinels without a device-to-host copy."""

    target = (
        in_bits.device
        if isinstance(in_bits, torch.Tensor) and device is None
        else resolve_device(device)
    )
    length = int(E)
    bits = torch.as_tensor(in_bits, dtype=torch.int16, device=target).reshape(-1)[
        :length
    ]
    sequence_length = max(length, 4)
    sequence = build_Gold_sequence_torch(
        int(nRNTI) * 2**15 + int(nID), sequence_length, device=target
    ).reshape(-1)[:length]
    output = torch.remainder(bits + sequence.to(torch.int16), 2).to(torch.uint8)
    output = torch.where(bits == -1, torch.ones_like(output), output)

    # The -2 placeholder repeats the immediately preceding scrambled bit.  A
    # cumulative index makes runs of placeholders deterministic and avoids a
    # Python scalar loop.
    if torch.any(bits == -2):
        positions = torch.arange(length, dtype=torch.int64, device=target)
        sources = torch.where(bits != -2, positions, torch.full_like(positions, -1))
        sources = torch.cummax(sources, dim=0).values
        if bool(torch.any(sources < 0)):
            raise ValueError("UCI repeat placeholder cannot be the first encoded bit")
        output = torch.where(bits == -2, output[sources], output)
    return output.reshape(-1, 1)


def _import_numpy():
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install numpy to run native PUSCH UCI scrambling") from exc
    return np


__all__ = ["scramble_uci_pusch", "scramble_uci_pusch_torch"]
