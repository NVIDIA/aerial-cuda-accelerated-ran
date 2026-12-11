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

"""GPU-resident PRACH Zadoff-Chu sequence generation."""

from __future__ import annotations

import math

import numpy as np
import torch

from aerial_lls.prach.findZcPar import _type_a_parameters as _legacy_type_a_parameters
from aerial_lls.prach.findZcPar import _type_b_parameters as _legacy_type_b_parameters
from aerial_lls.prach.tables import PrachDerivedConfig, PrachTables


def find_du(root_index: int, length: int) -> tuple[int, int]:
    """Return 38.211 distance ``d_u`` and modular inverse ``q``."""

    u = int(root_index)
    n = int(length)
    q = pow(u, -1, n)
    return min(q, n - q), q


def _type_a_parameters(d_u: int, length: int, n_cs: int):
    parameters = _legacy_type_a_parameters(d_u, length, n_cs)
    if parameters is None:
        return None
    return (
        parameters["n_shift"],
        parameters["d_start"],
        parameters["starts"],
        parameters["counts"],
    )


def _type_b_parameters(d_u: int, length: int, n_cs: int):
    parameters = _legacy_type_b_parameters(d_u, length, n_cs)
    if parameters is None:
        return None
    return (
        parameters["n_shift"],
        parameters["d_start"],
        parameters["starts"],
        parameters["counts"],
    )


def _restricted_shift(v: int, n_cs: int, parameters, message: str) -> int:
    n_shift, d_start, starts, counts = parameters
    first, second, third = (*counts, 0, 0)[:3]
    if v <= first - 1:
        if n_shift == 0:
            raise ValueError(message)
        return d_start * (v // n_shift) + (v % n_shift) * n_cs
    if v <= first + second - 1:
        return starts[0] + (v - first) * n_cs
    if v <= first + second + third - 1:
        return starts[1] + (v - first - second) * n_cs
    raise ValueError(message)


def _search_restricted_prach_root(
    preamble_index: int,
    logical_root_index: int,
    length: int,
    restricted_set: int,
    n_cs: int,
    logical_roots: np.ndarray,
) -> tuple[int, int, bool, tuple[int, int, tuple[int, ...], tuple[int, ...]] | None]:
    """Search restricted-set roots in order until the requested preamble is reached."""
    v = 0
    in_range = True
    parameters = None
    counter = 0
    for _ in range(length):
        root = int(logical_roots[logical_root_index])
        (d_u, _) = find_du(root, length)
        parameters = (
            _type_a_parameters(d_u, length, n_cs)
            if restricted_set == 1
            else _type_b_parameters(d_u, length, n_cs)
        )
        in_range = parameters is not None
        if in_range:
            count_cs = sum(parameters[3])
            counter += count_cs
            if counter - 1 >= preamble_index:
                v = preamble_index - (counter - count_cs)
                break
        else:
            counter += 1
            if counter - 1 >= preamble_index:
                break
        logical_root_index = (logical_root_index + 1) % (length - 1)
    return (logical_root_index, v, in_range, parameters)


def find_zc_parameters(
    preamble_index: int,
    root_sequence_index: int,
    length: int,
    restricted_set: int,
    n_cs: int,
    logical_roots: np.ndarray,
) -> tuple[int, int]:
    """Port all unrestricted, restricted-A, and restricted-B branches."""
    preamble = int(preamble_index)
    logical = int(root_sequence_index)
    length = int(length)
    restricted = int(restricted_set)
    n_cs = int(n_cs)
    roots = np.asarray(logical_roots).reshape(-1, order="F")
    v = 0
    in_range = True
    parameters = None
    if restricted == 0:
        if n_cs == 0:
            logical = (logical + preamble) % (length - 1)
        else:
            count_cs = length // n_cs
            if count_cs == 0:
                raise ValueError("N_CS exceeds L_RA")
            root_offset = preamble // count_cs
            logical = (logical + root_offset) % (length - 1)
            v = preamble - root_offset * count_cs
    elif restricted in (1, 2):
        (logical, v, in_range, parameters) = _search_restricted_prach_root(
            preamble_index=preamble,
            logical_root_index=logical,
            length=length,
            restricted_set=restricted,
            n_cs=n_cs,
            logical_roots=roots,
        )
    else:
        raise ValueError(f"unsupported PRACH restricted set {restricted}")
    root = int(roots[logical])
    if restricted == 0:
        shift = 0 if n_cs == 0 else v * n_cs
    elif not in_range:
        shift = 0
    elif restricted == 1:
        shift = _restricted_shift(
            v=v,
            n_cs=n_cs,
            parameters=parameters,
            message="restricted-A v is out of range",
        )
    else:
        shift = _restricted_shift(
            v=v,
            n_cs=n_cs,
            parameters=parameters,
            message="restricted-B v is out of range",
        )
    return (root, int(shift))


def generate_zc_preamble(
    length: int,
    cyclic_shift: int,
    root_index: int,
    *,
    device: torch.device | str,
    dtype: torch.dtype = torch.complex128,
) -> torch.Tensor:
    real_dtype = torch.float64 if dtype == torch.complex128 else torch.float32
    indices = torch.arange(length, dtype=real_dtype, device=device)
    root = torch.exp(
        -1j * torch.pi * int(root_index) * indices * (indices + 1) / int(length)
    )
    _, q = find_du(int(root_index), int(length))
    frequency_indices = torch.arange(length, dtype=torch.long, device=device)
    sequence = torch.conj(root[(q * frequency_indices + int(cyclic_shift)) % length])
    sequence = (
        torch.sum(root)
        * root[int(cyclic_shift) % length]
        * sequence
        / math.sqrt(length)
    )
    return sequence.to(dtype)


def generate_prach_grid(
    derived: PrachDerivedConfig,
    occasion,
    tables: PrachTables,
    *,
    device: torch.device | str,
    dtype: torch.dtype = torch.complex128,
) -> tuple[torch.Tensor, int, int, int]:
    roots = tables.roots_839 if derived.l_ra == 839 else tables.roots_139
    root, shift = find_zc_parameters(
        preamble_index=occasion.preamble_index,
        root_sequence_index=occasion.root_sequence_index,
        length=derived.l_ra,
        restricted_set=occasion.restricted_set,
        n_cs=derived.n_cs,
        logical_roots=roots,
    )
    # LLS's cuPHY B4 generator stores Nrep=11, repeats 11 times, and leaves
    # the twelfth duration segment zero in the fixed 12*L_RA grid.
    stored_repetitions = 11 if derived.preamble_format == "B4" else derived.n_rep
    sequence = generate_zc_preamble(
        derived.l_ra, shift, root, device=device, dtype=dtype
    )
    output = torch.zeros((derived.grid_length, 1), dtype=dtype, device=device)
    tiled = sequence.repeat(stored_repetitions)
    output[: tiled.numel(), 0] = tiled
    return output, root, shift, stored_repetitions


__all__ = [
    "find_du",
    "find_zc_parameters",
    "generate_prach_grid",
    "generate_zc_preamble",
]
