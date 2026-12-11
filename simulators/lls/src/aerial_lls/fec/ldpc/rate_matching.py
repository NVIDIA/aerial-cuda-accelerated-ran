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

"""Shared LDPC rate matching with reusable prepared layouts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from aerial_lls.runtime.device_constants import device_resource
from aerial_lls.runtime.numerical_policy import resolve_device


@dataclass(frozen=True)
class PreparedRateMatchState:
    """Static gather layout for one LDPC rate-matching configuration."""

    source_rows: torch.Tensor
    source_columns: torch.Tensor
    coded_rows: int
    blocks: int
    output_length: int

    def to(self, device: torch.device | str) -> "PreparedRateMatchState":
        target = torch.device(device)
        return PreparedRateMatchState(
            source_rows=self.source_rows.to(target),
            source_columns=self.source_columns.to(target),
            coded_rows=self.coded_rows,
            blocks=self.blocks,
            output_length=self.output_length,
        )


def rate_match(
    TbCodedCbs: Any,
    C: int,
    qam: int,
    nl: int,
    N_data_used: int,
    rvIdx: int,
    BGN: int,
    Zc: int,
    Nref: int,
    G: int,
    *,
    filler_range: tuple[int, int] | None = None,
):
    input_is_tensor = isinstance(TbCodedCbs, torch.Tensor)
    result = rate_match_torch(
        coded_blocks=TbCodedCbs,
        C=C,
        qam=qam,
        nl=nl,
        N_data_used=N_data_used,
        rvIdx=rvIdx,
        BGN=BGN,
        Zc=Zc,
        Nref=Nref,
        G=G,
        filler_range=filler_range,
    )
    if input_is_tensor:
        return result
    return result.detach().cpu().numpy().copy()


def prepare_rate_match_state(
    coded_blocks: Any,
    C: int,
    qam: int,
    nl: int,
    N_data_used: int,
    rvIdx: int,
    BGN: int,
    Zc: int,
    Nref: int,
    G: int,
    *,
    device: torch.device | str | None = None,
    filler_range: tuple[int, int] | None = None,
) -> PreparedRateMatchState:
    """Prepare all RV, filler, repetition, and interleaving indices once."""

    del N_data_used
    blocks = int(C)
    modulation_order = int(qam)
    if not hasattr(coded_blocks, "shape") or len(coded_blocks.shape) != 2:
        raise ValueError("coded block matrix must be two-dimensional")
    coded_rows = int(coded_blocks.shape[0])
    coded_columns = int(coded_blocks.shape[1])
    if coded_columns != blocks:
        raise ValueError("coded block matrix must have C columns")
    target = resolve_device(device)
    if filler_range is not None:
        start, stop = (int(value) for value in filler_range)
        if not 0 <= start <= stop <= coded_rows:
            raise ValueError("filler range lies outside the coded block matrix")
        return _cached_rate_match_state(
            coded_rows=coded_rows,
            blocks=blocks,
            modulation_order=modulation_order,
            layers=int(nl),
            rv_idx=int(rvIdx),
            bgn=int(BGN),
            lifting_size=int(Zc),
            nref=int(Nref),
            output_length=int(G),
            filler_start=start,
            filler_stop=stop,
            device_key=str(target),
        )

    # Compatibility fallback for callers that do not provide the known filler
    # interval. This path intentionally remains outside the optimized TX chain.
    coded = torch.as_tensor(coded_blocks, dtype=torch.int16, device="cpu")
    lengths = _rate_match_lengths(C=blocks, qam=modulation_order, nl=int(nl), G=int(G))
    n_cb = min(coded.shape[0], int(Nref)) if int(Nref) > 0 else coded.shape[0]
    k0 = _starting_offset(BGN=int(BGN), rv_idx=int(rvIdx), n_cb=int(n_cb), zc=int(Zc))
    circular = torch.remainder(k0 + torch.arange(n_cb, dtype=torch.int64), n_cb)

    rows: list[torch.Tensor] = []
    columns: list[torch.Tensor] = []
    for block, length in enumerate(lengths):
        valid = circular[coded[circular, block] != -1]
        if valid.numel() == 0 and length:
            raise ValueError("rate-matching circular buffer contains only filler bits")
        selected = valid[torch.arange(length, dtype=torch.int64) % valid.numel()]
        selected = selected.reshape(modulation_order, -1).transpose(0, 1).reshape(-1)
        rows.append(selected)
        columns.append(torch.full((length,), block, dtype=torch.int64))

    return PreparedRateMatchState(
        source_rows=torch.cat(rows).to(target),
        source_columns=torch.cat(columns).to(target),
        coded_rows=int(coded.shape[0]),
        blocks=blocks,
        output_length=sum(lengths),
    )


def rate_match_prepared_torch(
    coded_blocks: Any,
    state: PreparedRateMatchState,
) -> torch.Tensor:
    """Execute rate matching using only device-resident tensor operations."""

    target = state.source_rows.device
    coded = torch.as_tensor(coded_blocks, dtype=torch.int16, device=target)
    if tuple(coded.shape) != (state.coded_rows, state.blocks):
        raise ValueError(
            f"coded block matrix shape {tuple(coded.shape)} does not match "
            f"prepared shape {(state.coded_rows, state.blocks)}"
        )
    return coded[state.source_rows, state.source_columns].reshape(-1, 1)


def rate_match_torch(
    coded_blocks: Any,
    C: int,
    qam: int,
    nl: int,
    N_data_used: int,
    rvIdx: int,
    BGN: int,
    Zc: int,
    Nref: int,
    G: int,
    *,
    device: torch.device | str | None = None,
    prepared: PreparedRateMatchState | None = None,
    filler_range: tuple[int, int] | None = None,
) -> torch.Tensor:
    target = (
        coded_blocks.device
        if isinstance(coded_blocks, torch.Tensor) and device is None
        else resolve_device(device)
    )
    if prepared is None:
        prepared = prepare_rate_match_state(
            coded_blocks=coded_blocks,
            C=C,
            qam=qam,
            nl=nl,
            N_data_used=N_data_used,
            rvIdx=rvIdx,
            BGN=BGN,
            Zc=Zc,
            Nref=Nref,
            G=G,
            device=target,
            filler_range=filler_range,
        )
    elif prepared.source_rows.device != target:
        prepared = prepared.to(target)
    return rate_match_prepared_torch(coded_blocks, prepared)


def _cached_rate_match_state(
    coded_rows: int,
    blocks: int,
    modulation_order: int,
    layers: int,
    rv_idx: int,
    bgn: int,
    lifting_size: int,
    nref: int,
    output_length: int,
    filler_start: int,
    filler_stop: int,
    device_key: str,
) -> PreparedRateMatchState:
    key = (
        coded_rows,
        blocks,
        modulation_order,
        layers,
        rv_idx,
        bgn,
        lifting_size,
        nref,
        output_length,
        filler_start,
        filler_stop,
        device_key,
    )
    return device_resource(
        "ldpc:rate-match-state",
        key,
        lambda: _build_rate_match_state(*key),
        family="ldpc",
        kind="device-plan",
        estimated_peak_bytes=2 * int(output_length) * 8,
    )


def _build_rate_match_state(
    coded_rows: int,
    blocks: int,
    modulation_order: int,
    layers: int,
    rv_idx: int,
    bgn: int,
    lifting_size: int,
    nref: int,
    output_length: int,
    filler_start: int,
    filler_stop: int,
    device_key: str,
) -> PreparedRateMatchState:
    lengths = _rate_match_lengths(
        C=blocks, qam=modulation_order, nl=layers, G=output_length
    )
    n_cb = min(coded_rows, nref) if nref > 0 else coded_rows
    k0 = _starting_offset(BGN=bgn, rv_idx=rv_idx, n_cb=n_cb, zc=lifting_size)
    circular = torch.remainder(k0 + torch.arange(n_cb, dtype=torch.int64), n_cb)
    valid = circular[(circular < filler_start) | (circular >= filler_stop)]
    if valid.numel() == 0 and output_length:
        raise ValueError("rate-matching circular buffer contains only filler bits")
    rows: list[torch.Tensor] = []
    columns: list[torch.Tensor] = []
    for block, length in enumerate(lengths):
        selected = valid[torch.arange(length, dtype=torch.int64) % valid.numel()]
        selected = selected.reshape(modulation_order, -1).transpose(0, 1).reshape(-1)
        rows.append(selected)
        columns.append(torch.full((length,), block, dtype=torch.int64))
    target = torch.device(device_key)
    return PreparedRateMatchState(
        source_rows=torch.cat(rows).to(target),
        source_columns=torch.cat(columns).to(target),
        coded_rows=coded_rows,
        blocks=blocks,
        output_length=sum(lengths),
    )


def _rate_match_lengths(C: int, qam: int, nl: int, G: int) -> tuple[int, ...]:
    split = C - ((G // (nl * qam)) % C)
    low = nl * qam * (G // (C * nl * qam))
    high = nl * qam * ((G + C * nl * qam - 1) // (C * nl * qam))
    return tuple(low if block < split else high for block in range(C))


def _starting_offset(BGN: int, rv_idx: int, n_cb: int, zc: int) -> int:
    try:
        denominator, offsets = {
            1: (66, (0, 17, 33, 56)),
            2: (50, (0, 13, 25, 43)),
        }[BGN]
    except KeyError as exc:
        raise ValueError("BGN is not supported...") from exc
    if rv_idx not in range(4):
        raise ValueError("rv is not supported...")
    return (offsets[rv_idx] * n_cb // (denominator * zc)) * zc


__all__ = [
    "PreparedRateMatchState",
    "prepare_rate_match_state",
    "rate_match",
    "rate_match_prepared_torch",
    "rate_match_torch",
]
