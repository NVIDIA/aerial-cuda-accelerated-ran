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

"""Torch-native LDPC de-rate matching with reusable prepared layouts."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch

from aerial_lls.runtime.layout import flatten_fortran
from aerial_lls.runtime.numerical_policy import resolve_device

from .rate_matching import _rate_match_lengths, _starting_offset


@dataclass(frozen=True)
class PreparedDeratePass:
    source_positions: torch.Tensor
    destination_positions: torch.Tensor

    def to(self, device: torch.device | str) -> "PreparedDeratePass":
        target = torch.device(device)
        return PreparedDeratePass(
            self.source_positions.to(target), self.destination_positions.to(target)
        )


@dataclass(frozen=True)
class PreparedDerateMatchState:
    """Static deinterleave and circular-accumulation layout."""

    passes: tuple[PreparedDeratePass, ...]
    filler_positions: torch.Tensor
    filler_value: torch.Tensor
    indices: torch.Tensor
    sizes: torch.Tensor
    n: int
    blocks: int
    input_length: int
    n_v_parity: int

    def to(self, device: torch.device | str) -> "PreparedDerateMatchState":
        target = torch.device(device)
        return PreparedDerateMatchState(
            passes=tuple(item.to(target) for item in self.passes),
            filler_positions=self.filler_positions.to(target),
            filler_value=self.filler_value.to(target),
            indices=self.indices.to(target),
            sizes=self.sizes.to(target),
            n=self.n,
            blocks=self.blocks,
            input_length=self.input_length,
            n_v_parity=self.n_v_parity,
        )


def derate_match(
    LLR_demap: Any,
    BGN: int,
    C: int,
    qam: int,
    K: int,
    F: int,
    K_prime: int,
    Zc: int,
    nl: int,
    N_data: int,
    rvIdx: int,
    Nref: int,
    G: int,
    *,
    prepared: PreparedDerateMatchState | None = None,
):
    input_is_tensor = isinstance(LLR_demap, torch.Tensor)
    result = derate_match_torch(
        llr_values=LLR_demap,
        BGN=BGN,
        C=C,
        qam=qam,
        K=K,
        F=F,
        K_prime=K_prime,
        Zc=Zc,
        nl=nl,
        N_data=N_data,
        rvIdx=rvIdx,
        Nref=Nref,
        G=G,
        prepared=prepared,
    )
    if input_is_tensor:
        return result
    return (
        result[0].detach().cpu().numpy().copy(),
        result[1],
        result[2].detach().cpu().numpy().copy(),
        result[3].detach().cpu().numpy().copy(),
    )


def prepare_derate_match_state(
    BGN: int,
    C: int,
    qam: int,
    K: int,
    F: int,
    K_prime: int,
    Zc: int,
    nl: int,
    N_data: int,
    rvIdx: int,
    Nref: int,
    G: int,
    *,
    device: torch.device | str | None = None,
) -> PreparedDerateMatchState:
    """Prepare static deinterleaving and repeated-buffer accumulation indices."""

    del N_data
    bgn, blocks, modulation_order = int(BGN), int(C), int(qam)
    lifting_size = int(Zc)
    lengths = _rate_match_lengths(C=blocks, qam=modulation_order, nl=int(nl), G=int(G))
    expected = sum(lengths)
    n = lifting_size * (66 if bgn == 1 else 50)
    n_cb = min(n, int(Nref)) if int(Nref) > 0 else n
    k0 = _starting_offset(BGN=bgn, rv_idx=int(rvIdx), n_cb=n_cb, zc=lifting_size)
    circular = torch.remainder(k0 + torch.arange(n_cb, dtype=torch.int64), n_cb)
    valid = circular[
        (circular < (int(K_prime) - 2 * lifting_size))
        | (circular >= (int(K) - 2 * lifting_size))
    ]
    if valid.numel() == 0 and expected:
        raise ValueError("de-rate-matching circular buffer contains only filler bits")

    max_length = max(lengths, default=0)
    indices = torch.zeros((max_length, blocks), dtype=torch.int64)
    pass_sources: list[list[torch.Tensor]] = []
    pass_destinations: list[list[torch.Tensor]] = []
    cursor = 0
    for block, length in enumerate(lengths):
        deinterleave = (
            torch.arange(length, dtype=torch.int64)
            .reshape(-1, modulation_order)
            .transpose(0, 1)
            .reshape(-1)
            + cursor
        )
        selected = valid[torch.arange(length, dtype=torch.int64) % valid.numel()]
        indices[:length, block] = selected + 1
        for pass_index, start in enumerate(range(0, length, valid.numel())):
            stop = min(start + valid.numel(), length)
            while len(pass_sources) <= pass_index:
                pass_sources.append([])
                pass_destinations.append([])
            pass_sources[pass_index].append(deinterleave[start:stop])
            pass_destinations[pass_index].append(selected[start:stop] * blocks + block)
        cursor += length

    target = resolve_device(device)
    passes = tuple(
        PreparedDeratePass(torch.cat(src).to(target), torch.cat(dst).to(target))
        for src, dst in zip(pass_sources, pass_destinations, strict=True)
    )
    filler_rows = torch.arange(
        int(K_prime) - 2 * lifting_size,
        int(K) - 2 * lifting_size,
        dtype=torch.int64,
    )
    filler_positions = (
        filler_rows[:, None] * blocks + torch.arange(blocks, dtype=torch.int64)[None, :]
    ).reshape(-1)
    indices = indices + 2 * lifting_size - 1

    max_parity_nodes = 46 if bgn == 1 else 42
    n_llr_per_cb = min(int(G) // blocks + k0, n)
    n_systematic = int(K) - int(F) - 2 * lifting_size
    n_parity = n_llr_per_cb - n_systematic
    n_v_parity = max(4, min(math.ceil(n_parity / lifting_size), max_parity_nodes))
    return PreparedDerateMatchState(
        passes=passes,
        filler_positions=filler_positions.to(target),
        filler_value=torch.full((), 10000.0, dtype=torch.float64, device=target),
        indices=indices.to(target),
        sizes=torch.tensor(lengths, dtype=torch.int64, device=target).reshape(-1, 1),
        n=n,
        blocks=blocks,
        input_length=expected,
        n_v_parity=n_v_parity,
    )


def derate_match_prepared_torch(
    llr_values: Any,
    state: PreparedDerateMatchState,
    *,
    dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, int, torch.Tensor, torch.Tensor]:
    """Execute de-rate matching without rebuilding configuration tensors."""

    target = state.indices.device
    selected_dtype = dtype
    if selected_dtype is None:
        selected_dtype = (
            llr_values.dtype
            if isinstance(llr_values, torch.Tensor) and llr_values.is_floating_point()
            else torch.float64
        )
    llrs = flatten_fortran(
        torch.as_tensor(llr_values, dtype=selected_dtype, device=target)
    )
    if llrs.numel() != state.input_length:
        raise ValueError(
            f"LLR input length {llrs.numel()} does not match G={state.input_length}"
        )
    output = torch.zeros(state.n * state.blocks, dtype=selected_dtype, device=target)
    for item in state.passes:
        output.index_add_(0, item.destination_positions, llrs[item.source_positions])
        output.clamp_(-10000, 10000)
    output[state.filler_positions] = state.filler_value.to(output.dtype)
    output.clamp_(-10000, 10000)
    return (
        output.reshape(state.n, state.blocks),
        state.n_v_parity,
        state.indices,
        state.sizes,
    )


def derate_match_torch(
    llr_values: Any,
    BGN: int,
    C: int,
    qam: int,
    K: int,
    F: int,
    K_prime: int,
    Zc: int,
    nl: int,
    N_data: int,
    rvIdx: int,
    Nref: int,
    G: int,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
    prepared: PreparedDerateMatchState | None = None,
) -> tuple[torch.Tensor, int, torch.Tensor, torch.Tensor]:
    target = (
        llr_values.device
        if isinstance(llr_values, torch.Tensor) and device is None
        else resolve_device(device)
    )
    if prepared is None:
        prepared = prepare_derate_match_state(
            BGN=BGN,
            C=C,
            qam=qam,
            K=K,
            F=F,
            K_prime=K_prime,
            Zc=Zc,
            nl=nl,
            N_data=N_data,
            rvIdx=rvIdx,
            Nref=Nref,
            G=G,
            device=target,
        )
    elif prepared.indices.device != target:
        prepared = prepared.to(target)
    return derate_match_prepared_torch(llr_values, prepared, dtype=dtype)


__all__ = [
    "PreparedDerateMatchState",
    "PreparedDeratePass",
    "derate_match",
    "derate_match_prepared_torch",
    "derate_match_torch",
    "prepare_derate_match_state",
]
