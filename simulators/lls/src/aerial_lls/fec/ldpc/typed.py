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

"""LLS LDPC segmentation, encoding, and rate matching."""

from __future__ import annotations

import hashlib
import json
import math
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
import torch

from aerial_lls.fec.crc import add_crc_batch
from aerial_lls.package_data import resource_path
from aerial_lls.runtime.device_constants import device_resource
from aerial_lls.runtime.resources import active_runtime_resources

_MIN_SUM_NORMALIZATION_BG1 = (
    0.0,
    0.0,
    0.0,
    0.0,
    0.79,
    0.77,
    0.75,
    0.73,
    0.75,
    0.70,
    0.67,
    0.68,
    0.67,
    0.67,
    0.68,
    0.66,
    0.65,
    0.66,
    0.64,
    0.65,
    0.65,
    0.65,
    0.65,
    0.66,
    0.66,
    0.66,
    0.66,
    0.66,
    0.66,
    0.67,
    0.66,
    0.65,
    0.64,
    0.63,
    0.63,
    0.63,
    0.63,
    0.63,
    0.62,
    0.63,
    0.63,
    0.64,
    0.63,
    0.63,
    0.63,
    0.62,
    0.63,
)

_MIN_SUM_NORMALIZATION_BG2 = (
    0.0,
    0.0,
    0.0,
    0.0,
    0.86,
    0.84,
    0.80,
    0.77,
    0.75,
    0.75,
    0.74,
    0.74,
    0.74,
    0.73,
    0.73,
    0.73,
    0.73,
    0.72,
    0.70,
    0.71,
    0.71,
    0.71,
    0.71,
    0.70,
    0.69,
    0.70,
    0.70,
    0.70,
    0.70,
    0.70,
    0.70,
    0.70,
    0.70,
    0.68,
    0.67,
    0.67,
    0.68,
    0.69,
    0.69,
    0.69,
    0.69,
    0.69,
    0.69,
)


@dataclass(frozen=True, slots=True)
class TannerGraph:
    check_count: int
    variable_count: int
    systematic_count: int
    neighbor_counts: np.ndarray
    neighbor_indices: np.ndarray
    neighbor_shifts: np.ndarray


@dataclass(frozen=True, slots=True)
class LdpcDecoderState:
    neighbor_indices: tuple[torch.Tensor, ...]
    roll_forward: tuple[torch.Tensor, ...]
    roll_backward: tuple[torch.Tensor, ...]
    lifting_size: int
    check_count: int


_LDPC_GRAPH_CACHE_LIMIT = 32
_LDPC_GRAPH_CACHE: OrderedDict[tuple[object, ...], _LdpcCudaGraphRunner] = OrderedDict()
_LDPC_GRAPH_FAILURES: set[tuple[object, ...]] = set()
_TANNER_DEVICE_CACHE: OrderedDict[
    tuple[object, ...],
    tuple[TannerGraph, tuple[tuple[torch.Tensor, torch.Tensor], ...]],
] = OrderedDict()
_TANNER_SIGNATURE_CACHE: OrderedDict[int, tuple[TannerGraph, tuple[object, ...]]] = (
    OrderedDict()
)
_RATE_MATCH_DEVICE_CACHE: OrderedDict[
    tuple[object, ...], tuple[torch.Tensor, torch.Tensor]
] = OrderedDict()
_DERATE_DEVICE_CACHE: OrderedDict[
    tuple[object, ...],
    tuple[
        tuple[torch.Tensor, ...], tuple[torch.Tensor, ...], torch.Tensor, torch.Tensor
    ],
] = OrderedDict()


def segment_code_blocks(
    transport_with_crc: Any,
    blocks: int,
    block_size: int,
    filler_bits: int,
    block_payload_size: int,
) -> torch.Tensor:
    bits = torch.as_tensor(transport_with_crc, dtype=torch.int16).reshape(-1)
    result = torch.zeros(
        (int(block_size), int(blocks)), dtype=torch.int16, device=bits.device
    )
    if int(blocks) == 1:
        result[: int(block_size) - int(filler_bits), 0] = bits
        result[int(block_payload_size) :, 0] = -1
    else:
        payloads = bits.reshape(int(blocks), int(block_payload_size) - 24).transpose(
            0, 1
        )
        result[: int(block_payload_size)] = add_crc_batch(
            payloads.to(torch.uint8), "24B"
        ).to(torch.int16)
        result[int(block_payload_size) :, :] = -1
    return result


def encode_ldpc(
    code_blocks: Any,
    *,
    blocks: int,
    block_size: int,
    filler_bits: int,
    base_graph: int,
    lifting_set_index: int,
    lifting_size: int,
) -> torch.Tensor:
    graph = _load_tanner(int(base_graph), int(lifting_set_index), int(lifting_size))
    values = torch.as_tensor(code_blocks, dtype=torch.int16)
    device = values.device
    values = (
        values.reshape(int(block_size), int(blocks))
        .transpose(0, 1)
        .reshape(int(blocks), graph.systematic_count, int(lifting_size))
        .permute(2, 1, 0)
        .clone()
    )
    values[values == -1] = 0
    coded = torch.zeros(
        (int(lifting_size), graph.variable_count, int(blocks)),
        dtype=torch.int16,
        device=device,
    )
    coded[:, : graph.systematic_count] = values
    initial = _compute_checks(coded, graph, range(4))
    parity = torch.zeros_like(initial)
    if int(base_graph) == 1 and int(lifting_set_index) == 7:
        parity[:, 0] = torch.roll(initial.sum(dim=1), 105 % int(lifting_size), dims=0)
        parity[:, 1] = initial[:, 0] + parity[:, 0]
        parity[:, 3] = initial[:, 3] + parity[:, 0]
        parity[:, 2] = initial[:, 2] + parity[:, 3]
    elif int(base_graph) == 1:
        parity[:, 0] = initial.sum(dim=1)
        parity[:, 1] = initial[:, 0] + torch.roll(parity[:, 0], -1, dims=0)
        parity[:, 2] = initial[:, 1] + parity[:, 0] + parity[:, 1]
        parity[:, 3] = initial[:, 2] + parity[:, 2]
    elif int(lifting_set_index) in (4, 8):
        parity[:, 0] = initial.sum(dim=1)
        parity[:, 1] = initial[:, 0] + torch.roll(parity[:, 0], -1, dims=0)
        parity[:, 2] = initial[:, 1] + parity[:, 1]
        parity[:, 3] = initial[:, 2] + parity[:, 0] + parity[:, 2]
    else:
        parity[:, 0] = torch.roll(initial.sum(dim=1), 1, dims=0)
        parity[:, 1] = initial[:, 0] + parity[:, 0]
        parity[:, 2] = initial[:, 1] + parity[:, 1]
        parity[:, 3] = initial[:, 3] + parity[:, 0]
    coded[:, graph.systematic_count : graph.systematic_count + 4] = parity
    coded[:, graph.systematic_count + 4 :] = _compute_checks(
        coded, graph, range(4, graph.check_count)
    )
    coded = torch.remainder(coded, 2)
    matrix = coded.permute(2, 1, 0).reshape(int(blocks), -1).transpose(0, 1)
    matrix[int(block_size) - int(filler_bits) : int(block_size)] = -1
    return matrix[2 * int(lifting_size) :]


def _compute_checks(
    coded: torch.Tensor, graph: TannerGraph, checks: range
) -> torch.Tensor:
    rows: list[torch.Tensor] = []
    device_rows = _tanner_device_rows(graph, coded.device)
    for check in checks:
        indices, shifts = device_rows[check]
        gathered = coded.index_select(1, indices)
        source_rows = (
            torch.arange(coded.shape[0], device=coded.device)[:, None] + shifts[None, :]
        ) % coded.shape[0]
        rows.append(
            gathered.gather(
                0, source_rows[:, :, None].expand(-1, -1, coded.shape[2])
            ).sum(dim=1)
        )
    return torch.stack(rows, dim=1).to(torch.int16)


def _tanner_device_rows(
    graph: TannerGraph, device: torch.device
) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    identity = id(graph)
    signature_entry = _TANNER_SIGNATURE_CACHE.get(identity)
    if signature_entry is not None and signature_entry[0] is graph:
        _TANNER_SIGNATURE_CACHE.move_to_end(identity)
        structural_key = signature_entry[1]
    else:
        structural_key = _tanner_structural_key(graph)
        _TANNER_SIGNATURE_CACHE[identity] = (graph, structural_key)
        while len(_TANNER_SIGNATURE_CACHE) > 32:
            _TANNER_SIGNATURE_CACHE.popitem(last=False)
    key = (*structural_key, str(device))
    resources = active_runtime_resources()
    if resources is not None:
        cached = resources.get_or_create(
            f"ldpc:tanner:{key!r}",
            lambda: (graph, _build_tanner_device_rows(graph, device)),
            kind="device-constant",
            family="ldpc",
        )
        return cached[1]
    cached = _TANNER_DEVICE_CACHE.get(key)
    if cached is not None:
        _TANNER_DEVICE_CACHE.move_to_end(key)
        return cached[1]
    value = _build_tanner_device_rows(graph, device)
    _TANNER_DEVICE_CACHE[key] = (graph, value)
    while len(_TANNER_DEVICE_CACHE) > 32:
        _TANNER_DEVICE_CACHE.popitem(last=False)
    return value


def _tanner_structural_key(graph: TannerGraph) -> tuple[object, ...]:
    digest = hashlib.sha256()
    for values in (
        graph.neighbor_counts,
        graph.neighbor_indices,
        graph.neighbor_shifts,
    ):
        digest.update(str(values.shape).encode("utf-8"))
        digest.update(str(values.dtype).encode("utf-8"))
        digest.update(values.tobytes())
    return (
        graph.check_count,
        graph.variable_count,
        graph.systematic_count,
        digest.hexdigest(),
    )


def _build_tanner_device_rows(
    graph: TannerGraph, device: torch.device
) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    rows = []
    for check in range(graph.check_count):
        count = int(graph.neighbor_counts[check])
        rows.append(
            (
                torch.as_tensor(
                    graph.neighbor_indices[check][:count],
                    dtype=torch.int64,
                    device=device,
                )
                - 1,
                torch.as_tensor(
                    graph.neighbor_shifts[check][:count],
                    dtype=torch.int64,
                    device=device,
                ),
            )
        )
    return tuple(rows)


@lru_cache(maxsize=8)
def _load_tanner(
    base_graph: int, lifting_set_index: int, lifting_size: int
) -> TannerGraph:
    path = resource_path(f"tanner_bg{base_graph}.json")
    raw = json.loads(path.read_text())
    shifts = np.asarray(
        [
            np.asarray(row, dtype=np.int64)
            for row in raw[f"NeighborPermutations_LS{lifting_set_index}"]
        ],
        dtype=object,
    )
    for index in range(len(shifts)):
        shifts[index] = np.mod(shifts[index], int(lifting_size))
    return TannerGraph(
        check_count=46 if int(base_graph) == 1 else 42,
        variable_count=68 if int(base_graph) == 1 else 52,
        systematic_count=22 if int(base_graph) == 1 else 10,
        neighbor_counts=np.asarray(raw["numNeighbors"], dtype=np.int64),
        neighbor_indices=np.asarray(
            [np.asarray(row, dtype=np.int64) for row in raw["NeighborIndicies"]],
            dtype=object,
        ),
        neighbor_shifts=shifts,
    )


def rate_match(
    coded_blocks: Any,
    *,
    blocks: int,
    modulation_order: int,
    layers: int,
    redundancy_version: int,
    base_graph: int,
    lifting_size: int,
    nref: int,
    output_length: int,
    filler_range: tuple[int, int],
) -> torch.Tensor:
    coded = torch.as_tensor(coded_blocks, dtype=torch.int16)
    lengths = _rate_match_lengths(
        blocks=int(blocks),
        modulation_order=int(modulation_order),
        layers=int(layers),
        total=int(output_length),
    )
    n_cb = min(coded.shape[0], int(nref)) if int(nref) > 0 else coded.shape[0]
    k0 = _starting_offset(
        base_graph=int(base_graph),
        rv=int(redundancy_version),
        n_cb=int(n_cb),
        lifting_size=int(lifting_size),
    )
    filler_start, filler_stop = filler_range
    rows, columns = _rate_match_device_indices(
        n_cb=n_cb,
        k0=k0,
        filler_start=int(filler_start),
        filler_stop=int(filler_stop),
        lengths=lengths,
        modulation_order=int(modulation_order),
        device=coded.device,
    )
    return coded[rows, columns].reshape(-1, 1)


def _rate_match_device_indices(
    n_cb: int,
    k0: int,
    filler_start: int,
    filler_stop: int,
    lengths: tuple[int, ...],
    modulation_order: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    key = (n_cb, k0, filler_start, filler_stop, lengths, modulation_order, str(device))
    resources = active_runtime_resources()
    if resources is not None:
        return resources.get_or_create(
            f"ldpc:rate-match:{key!r}",
            lambda: _build_rate_match_device_indices(
                n_cb=n_cb,
                k0=k0,
                filler_start=filler_start,
                filler_stop=filler_stop,
                lengths=lengths,
                modulation_order=modulation_order,
                device=device,
            ),
            kind="device-index",
            family="ldpc",
        )
    cached = _RATE_MATCH_DEVICE_CACHE.get(key)
    if cached is not None:
        _RATE_MATCH_DEVICE_CACHE.move_to_end(key)
        return cached
    value = _build_rate_match_device_indices(
        n_cb=n_cb,
        k0=k0,
        filler_start=filler_start,
        filler_stop=filler_stop,
        lengths=lengths,
        modulation_order=modulation_order,
        device=device,
    )
    _RATE_MATCH_DEVICE_CACHE[key] = value
    while len(_RATE_MATCH_DEVICE_CACHE) > 32:
        _RATE_MATCH_DEVICE_CACHE.popitem(last=False)
    return value


def _build_rate_match_device_indices(
    n_cb: int,
    k0: int,
    filler_start: int,
    filler_stop: int,
    lengths: tuple[int, ...],
    modulation_order: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    circular = np.remainder(k0 + np.arange(n_cb, dtype=np.int64), n_cb)
    valid = circular[(circular < filler_start) | (circular >= filler_stop)]
    rows = []
    columns = []
    for block, length in enumerate(lengths):
        selected = valid[np.arange(length, dtype=np.int64) % valid.size]
        selected = selected.reshape(modulation_order, -1).T.reshape(-1)
        rows.append(selected)
        columns.append(np.full(length, block, dtype=np.int64))
    value = (
        torch.as_tensor(np.concatenate(rows), dtype=torch.int64, device=device),
        torch.as_tensor(np.concatenate(columns), dtype=torch.int64, device=device),
    )
    return value


def _rate_match_lengths(
    blocks: int, modulation_order: int, layers: int, total: int
) -> tuple[int, ...]:
    split = blocks - ((total // (layers * modulation_order)) % blocks)
    low = layers * modulation_order * (total // (blocks * layers * modulation_order))
    high = (
        layers
        * modulation_order
        * (
            (total + blocks * layers * modulation_order - 1)
            // (blocks * layers * modulation_order)
        )
    )
    return tuple(low if block < split else high for block in range(blocks))


def _starting_offset(base_graph: int, rv: int, n_cb: int, lifting_size: int) -> int:
    denominator, offsets = {
        1: (66, (0, 17, 33, 56)),
        2: (50, (0, 13, 25, 43)),
    }[base_graph]
    return (offsets[rv] * n_cb // (denominator * lifting_size)) * lifting_size


def _derate_device_indices(
    *,
    n_cb: int,
    k0: int,
    filler_start: int,
    filler_stop: int,
    lengths: tuple[int, ...],
    modulation_order: int,
    lifting_size: int,
    device: torch.device,
) -> tuple[
    tuple[torch.Tensor, ...], tuple[torch.Tensor, ...], torch.Tensor, torch.Tensor
]:
    """Prepare the fixed inverse-rate-match gather topology before capture."""

    key = (
        n_cb,
        k0,
        filler_start,
        filler_stop,
        lengths,
        modulation_order,
        lifting_size,
        str(device),
    )
    resources = active_runtime_resources()
    if resources is not None:
        return resources.get_or_create(
            f"ldpc:derate:{key!r}",
            lambda: _build_derate_device_indices(
                n_cb=n_cb,
                k0=k0,
                filler_start=filler_start,
                filler_stop=filler_stop,
                lengths=lengths,
                modulation_order=modulation_order,
                lifting_size=lifting_size,
                device=device,
            ),
            kind="device-index",
            family="ldpc",
        )
    cached = _DERATE_DEVICE_CACHE.get(key)
    if cached is not None:
        _DERATE_DEVICE_CACHE.move_to_end(key)
        return cached
    result = _build_derate_device_indices(
        n_cb=n_cb,
        k0=k0,
        filler_start=filler_start,
        filler_stop=filler_stop,
        lengths=lengths,
        modulation_order=modulation_order,
        lifting_size=lifting_size,
        device=device,
    )
    _DERATE_DEVICE_CACHE[key] = result
    while len(_DERATE_DEVICE_CACHE) > 32:
        _DERATE_DEVICE_CACHE.popitem(last=False)
    return result


def _build_derate_device_indices(
    *,
    n_cb: int,
    k0: int,
    filler_start: int,
    filler_stop: int,
    lengths: tuple[int, ...],
    modulation_order: int,
    lifting_size: int,
    device: torch.device,
) -> tuple[
    tuple[torch.Tensor, ...],
    tuple[torch.Tensor, ...],
    torch.Tensor,
    torch.Tensor,
]:
    circular = np.remainder(k0 + np.arange(n_cb, dtype=np.int64), n_cb)
    valid = circular[(circular < filler_start) | (circular >= filler_stop)]
    selected_values: list[torch.Tensor] = []
    source_values: list[torch.Tensor] = []
    indices = np.zeros((max(lengths), len(lengths)), dtype=np.int64)
    cursor = 0
    for block, length in enumerate(lengths):
        source = (
            np.arange(length, dtype=np.int64)
            .reshape(-1, modulation_order)
            .T.reshape(-1)
            + cursor
        )
        selected = valid[np.arange(length, dtype=np.int64) % valid.size]
        source_values.append(torch.as_tensor(source, dtype=torch.int64, device=device))
        selected_values.append(
            torch.as_tensor(selected, dtype=torch.int64, device=device)
        )
        indices[:length, block] = selected + 2 * lifting_size
        cursor += length
    result = (
        tuple(source_values),
        tuple(selected_values),
        torch.as_tensor(indices, dtype=torch.int64, device=device),
        torch.as_tensor(lengths, dtype=torch.int64, device=device).reshape(-1, 1),
    )
    return result


def derate_match(
    llrs: torch.Tensor,
    *,
    blocks: int,
    modulation_order: int,
    layers: int,
    base_graph: int,
    block_size: int,
    filler_bits: int,
    block_payload_size: int,
    lifting_size: int,
    redundancy_version: int,
    nref: int,
    output_length: int,
) -> tuple[torch.Tensor, int, torch.Tensor, torch.Tensor]:
    """GPU-native inverse of LLS rate matching for the TC7201 decoder."""

    values = torch.as_tensor(llrs).reshape(-1)
    device = values.device
    lengths = _rate_match_lengths(
        blocks=blocks,
        modulation_order=modulation_order,
        layers=layers,
        total=output_length,
    )
    n = lifting_size * (66 if base_graph == 1 else 50)
    n_cb = min(n, nref) if nref > 0 else n
    k0 = _starting_offset(
        base_graph=base_graph,
        rv=redundancy_version,
        n_cb=n_cb,
        lifting_size=lifting_size,
    )
    filler_start = block_payload_size - 2 * lifting_size
    filler_stop = block_size - 2 * lifting_size
    sources, selected_values, indices, sizes = _derate_device_indices(
        n_cb=n_cb,
        k0=k0,
        filler_start=filler_start,
        filler_stop=filler_stop,
        lengths=lengths,
        modulation_order=modulation_order,
        lifting_size=lifting_size,
        device=device,
    )
    recovered = torch.zeros((n, blocks), dtype=values.dtype, device=device)
    for block, (source, selected) in enumerate(
        zip(sources, selected_values, strict=True)
    ):
        recovered[:, block].index_add_(0, selected, values[source])
    recovered[filler_start:filler_stop] = 10000.0
    parity_nodes = ldpc_parity_nodes(
        blocks=blocks,
        base_graph=base_graph,
        block_size=block_size,
        filler_bits=filler_bits,
        lifting_size=lifting_size,
        redundancy_version=redundancy_version,
        nref=nref,
        output_length=output_length,
    )
    return recovered, parity_nodes, indices, sizes


def ldpc_parity_nodes(
    *,
    blocks: int,
    base_graph: int,
    block_size: int,
    filler_bits: int,
    lifting_size: int,
    redundancy_version: int,
    nref: int,
    output_length: int,
) -> int:
    """Derive the slot-invariant decoder topology before numerical execution."""

    n = lifting_size * (66 if base_graph == 1 else 50)
    n_cb = min(n, nref) if nref > 0 else n
    k0 = _starting_offset(
        base_graph=base_graph,
        rv=redundancy_version,
        n_cb=n_cb,
        lifting_size=lifting_size,
    )
    llrs_per_block = min(output_length // blocks + k0, n)
    systematic = block_size - filler_bits - 2 * lifting_size
    parity = llrs_per_block - systematic
    maximum_parity = 46 if base_graph == 1 else 42
    return max(4, min(math.ceil(parity / lifting_size), maximum_parity))


def prepare_ldpc_decoder(
    *,
    base_graph: int,
    lifting_set_index: int,
    lifting_size: int,
    parity_nodes: int,
    device: torch.device | str,
) -> LdpcDecoderState:
    """Resolve an immutable decoder topology from the cross-plan cache."""

    return _prepare_ldpc_decoder_cached(
        base_graph=int(base_graph),
        lifting_set_index=int(lifting_set_index),
        lifting_size=int(lifting_size),
        parity_nodes=int(parity_nodes),
        device_key=str(torch.device(device)),
    )


def _prepare_ldpc_decoder_cached(
    base_graph: int,
    lifting_set_index: int,
    lifting_size: int,
    parity_nodes: int,
    device_key: str,
) -> LdpcDecoderState:
    key = (base_graph, lifting_set_index, lifting_size, parity_nodes, device_key)
    return device_resource(
        "ldpc:decoder-state",
        key,
        lambda: _build_ldpc_decoder_state(*key),
        family="ldpc",
        kind="device-plan",
    )


def _build_ldpc_decoder_state(
    base_graph: int,
    lifting_set_index: int,
    lifting_size: int,
    parity_nodes: int,
    device_key: str,
) -> LdpcDecoderState:
    graph = _load_tanner(base_graph, lifting_set_index, lifting_size)
    target = torch.device(device_key)
    base = torch.arange(lifting_size, dtype=torch.int64, device=target)[:, None]
    indices: list[torch.Tensor] = []
    forward: list[torch.Tensor] = []
    backward: list[torch.Tensor] = []
    for check in range(parity_nodes):
        count = int(graph.neighbor_counts[check])
        index = (
            torch.as_tensor(
                graph.neighbor_indices[check][:count], dtype=torch.int64, device=target
            )
            - 1
        )
        shift = torch.as_tensor(
            graph.neighbor_shifts[check][:count], dtype=torch.int64, device=target
        )
        indices.append(index)
        forward.append((base - shift[None, :]) % lifting_size)
        backward.append((base + shift[None, :]) % lifting_size)
    return LdpcDecoderState(
        neighbor_indices=tuple(indices),
        roll_forward=tuple(forward),
        roll_backward=tuple(backward),
        lifting_size=lifting_size,
        check_count=parity_nodes,
    )


def decode_ldpc(
    recovered_llrs: torch.Tensor,
    state: LdpcDecoderState,
    *,
    maximum_iterations: int,
    base_graph: int,
    fast: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """LLS layered normalized min-sum decoder, batched on the live device."""

    return _decode_ldpc_with_options(
        recovered_llrs,
        state,
        maximum_iterations=maximum_iterations,
        base_graph=base_graph,
        fast=fast,
        decoder_options=None,
        code_block_payload_size=0,
        crc_name="16",
    )


def _decode_ldpc_with_options(
    recovered_llrs: torch.Tensor,
    state: LdpcDecoderState,
    *,
    maximum_iterations: int,
    base_graph: int,
    fast: bool = False,
    decoder_options: Any,
    code_block_payload_size: int,
    crc_name: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep fixed-iteration batching; selected stopping uses shared eager logic."""

    from .decoder import PreparedLdpcState, _msa_layering_torch, _validate_ldpc_options

    if decoder_options is not None:
        _validate_ldpc_options(decoder_options)
    selected = decoder_options is not None and bool(decoder_options.early_term)
    if selected and (maximum_iterations < 1 or code_block_payload_size < 1):
        raise ValueError(
            "selected LDPC stopping requires positive iterations and payload size"
        )
    if selected and recovered_llrs.is_cuda and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("LDPC early termination requires eager execution")

    zc = state.lifting_size
    blocks = recovered_llrs.shape[1]
    n_v = (22 if base_graph == 1 else 10) + state.check_count
    stacked = torch.cat(
        (
            torch.zeros(
                (2 * zc, blocks),
                dtype=recovered_llrs.dtype,
                device=recovered_llrs.device,
            ),
            recovered_llrs[: zc * (n_v - 2)],
        ),
        dim=0,
    )
    app = stacked.transpose(0, 1).reshape(blocks, n_v, zc).permute(2, 1, 0)
    alpha = _ldpc_normalization(base_graph, state.check_count)
    if selected:
        systematic = 22 if base_graph == 1 else 10
        prepared = PreparedLdpcState(
            state.neighbor_indices,
            tuple(roll[0] for roll in state.roll_backward),
            state.roll_forward,
            state.roll_backward,
            systematic,
            n_v,
            state.check_count,
            zc,
        )
        decoded = torch.empty(
            (systematic * zc, blocks), dtype=torch.uint8, device=app.device
        )
        iterations = torch.empty((blocks, 1), dtype=torch.int64, device=app.device)
        for block in range(blocks):
            estimate, count, _ = _msa_layering_torch(
                app[:, :, block],
                state.check_count,
                alpha,
                maximum_iterations,
                prepared,
                decoder_options.early_term,
                decoder_options.early_algorithm,
                decoder_options.consecutive_iterations,
                decoder_options.safeet_bad_threshold,
                code_block_payload_size,
                base_graph,
                crc_name,
            )
            decoded[:, block] = (
                estimate[:, :systematic].transpose(0, 1).reshape(-1).to(torch.uint8)
            )
            iterations[block, 0].fill_(count)
        return decoded, iterations
    batch_size = _ldpc_decode_batch_size(app, state)
    estimates = torch.empty_like(app)
    for start in range(0, blocks, batch_size):
        stop = min(start + batch_size, blocks)
        batch = app[:, :, start:stop]
        estimate = (
            _decode_ldpc_cuda_graph(
                llrs=batch,
                alpha=alpha,
                maximum_iterations=maximum_iterations,
                state=state,
            )
            if fast and batch.is_cuda
            else _decode_ldpc_batch(
                llrs=batch,
                alpha=alpha,
                maximum_iterations=maximum_iterations,
                state=state,
                fast=fast,
            )
        )
        # CUDA-graph runners intentionally expose one static output buffer.
        # Consume it before replaying the same graph for the next code-block
        # group, exactly as LLS does, or all equal-shaped list entries alias
        # the final replay.
        estimates[:, :, start:stop] = estimate
    app = estimates
    systematic_nodes = 22 if base_graph == 1 else 10
    decoded = (app[:, :systematic_nodes] <= 0).to(torch.uint8)
    decoded = decoded.permute(2, 1, 0).reshape(blocks, -1).transpose(0, 1)
    iterations = torch.full(
        (blocks, 1), maximum_iterations, dtype=torch.int64, device=app.device
    )
    return decoded, iterations


def reset_ldpc_cuda_graph_cache() -> None:
    """Release process-local fast-decoder graphs and capture failures."""

    _LDPC_GRAPH_CACHE.clear()
    _LDPC_GRAPH_FAILURES.clear()


def _ldpc_decode_batch_size(llr_grid: torch.Tensor, state: LdpcDecoderState) -> int:
    """Apply LLS's bounded-batch rule (about 128 MiB of temporaries)."""

    message_bytes = (
        state.lifting_size * state.check_count * 19 * llr_grid.element_size()
    )
    estimated_bytes_per_block = max(1, 4 * message_bytes)
    return max(1, min(16, (128 * 1024**2) // estimated_bytes_per_block))


def _decode_ldpc_batch(
    llrs: torch.Tensor,
    alpha: float,
    maximum_iterations: int,
    state: LdpcDecoderState,
    *,
    fast: bool,
) -> torch.Tensor:
    """Decode a bounded group using LLS's layered min-sum tensor body."""

    app = llrs.clone()
    blocks = int(llrs.shape[2])
    c2v = torch.zeros(
        (state.lifting_size, state.check_count, 19, blocks),
        dtype=llrs.dtype,
        device=llrs.device,
    )
    columns = tuple(
        torch.arange(index.numel(), device=llrs.device)[None, :]
        for index in state.neighbor_indices
    )
    neighbors = tuple(column[:, :, None] for column in columns)
    for _ in range(maximum_iterations):
        for check in range(state.check_count):
            index = state.neighbor_indices[check]
            count = index.numel()
            values = app.index_select(1, index) - alpha * c2v[:, check, :count]
            rolled = values[state.roll_backward[check], columns[check]]
            magnitudes = torch.abs(rolled)
            signs = torch.where(
                rolled < 0, -torch.ones_like(rolled), torch.ones_like(rolled)
            )
            if fast:
                minima, minima_indices = torch.topk(
                    magnitudes, 2, dim=1, largest=False, sorted=True
                )
                minimum = minima[:, 0]
                second = minima[:, 1]
                minimum_index = minima_indices[:, 0]
            else:
                minimum, minimum_index = torch.min(magnitudes, dim=1)
                masked = magnitudes.clone()
                masked.scatter_(1, minimum_index[:, None], torch.inf)
                second = torch.min(masked, dim=1).values
            sign_product = torch.prod(signs, dim=1)
            output_magnitude = torch.where(
                minimum_index[:, None] == neighbors[check],
                second[:, None],
                minimum[:, None],
            )
            messages = output_magnitude * sign_product[:, None] * signs
            updated = messages[state.roll_forward[check], columns[check]]
            c2v[:, check, :count] = updated
            variable_messages = magnitudes * signs
            app[:, index] = (
                variable_messages[state.roll_forward[check], columns[check]]
                + alpha * updated
            )
    return app


@dataclass(slots=True)
class _LdpcCudaGraphRunner:
    graph: torch.cuda.CUDAGraph
    static_input: torch.Tensor
    static_output: torch.Tensor
    state: LdpcDecoderState

    def run(self, values: torch.Tensor) -> torch.Tensor:
        with torch.cuda.device(values.device):
            self.static_input.copy_(values)
            self.graph.replay()
        return self.static_output


def _decode_ldpc_cuda_graph(
    llrs: torch.Tensor,
    alpha: float,
    maximum_iterations: int,
    state: LdpcDecoderState,
) -> torch.Tensor:
    """Replay LLS's fixed-shape fast LDPC graph on the selected GPU."""

    if torch.cuda.is_current_stream_capturing():
        return _decode_ldpc_batch(
            llrs=llrs,
            alpha=alpha,
            maximum_iterations=maximum_iterations,
            state=state,
            fast=True,
        )
    key = (
        str(llrs.device),
        str(llrs.dtype),
        tuple(llrs.shape),
        float(alpha),
        int(maximum_iterations),
        id(state),
    )
    if key in _LDPC_GRAPH_FAILURES:
        return _decode_ldpc_batch(
            llrs=llrs,
            alpha=alpha,
            maximum_iterations=maximum_iterations,
            state=state,
            fast=True,
        )
    resources = active_runtime_resources()
    if resources is not None:
        try:
            runner = resources.get_or_create(
                f"ldpc:typed-graph:{key!r}",
                lambda: _build_typed_ldpc_graph_runner(
                    llrs=llrs,
                    alpha=alpha,
                    maximum_iterations=maximum_iterations,
                    state=state,
                ),
                kind="cuda-graph",
                family="ldpc",
                estimated_peak_bytes=(int(llrs.numel() * llrs.element_size()) * 8),
            )
        except RuntimeError:
            _LDPC_GRAPH_FAILURES.add(key)
            return _decode_ldpc_batch(
                llrs=llrs,
                alpha=alpha,
                maximum_iterations=maximum_iterations,
                state=state,
                fast=True,
            )
        return runner.run(llrs)
    runner = _LDPC_GRAPH_CACHE.get(key)
    if runner is None:
        try:
            runner = _build_typed_ldpc_graph_runner(
                llrs=llrs,
                alpha=alpha,
                maximum_iterations=maximum_iterations,
                state=state,
            )
        except RuntimeError:
            _LDPC_GRAPH_FAILURES.add(key)
            return _decode_ldpc_batch(
                llrs=llrs,
                alpha=alpha,
                maximum_iterations=maximum_iterations,
                state=state,
                fast=True,
            )
        _LDPC_GRAPH_CACHE[key] = runner
        _LDPC_GRAPH_CACHE.move_to_end(key)
        while len(_LDPC_GRAPH_CACHE) > _LDPC_GRAPH_CACHE_LIMIT:
            _LDPC_GRAPH_CACHE.popitem(last=False)
    else:
        _LDPC_GRAPH_CACHE.move_to_end(key)
    return runner.run(llrs)


def _build_typed_ldpc_graph_runner(
    llrs: torch.Tensor,
    alpha: float,
    maximum_iterations: int,
    state: LdpcDecoderState,
) -> _LdpcCudaGraphRunner:
    with torch.cuda.device(llrs.device):
        static_input = torch.empty_like(llrs)
        static_input.copy_(llrs)
        resources = active_runtime_resources()
        warmup_stream = (
            resources.get_or_create(
                f"ldpc:warmup-stream:{llrs.device}",
                lambda: torch.cuda.Stream(device=llrs.device),
                kind="preparation-stream",
                family="ldpc",
            )
            if resources is not None
            else torch.cuda.Stream(device=llrs.device)
        )
        warmup_stream.wait_stream(torch.cuda.current_stream(llrs.device))
        with torch.cuda.stream(warmup_stream):
            for _ in range(2):
                _decode_ldpc_batch(
                    llrs=static_input,
                    alpha=alpha,
                    maximum_iterations=maximum_iterations,
                    state=state,
                    fast=True,
                )
        torch.cuda.current_stream(llrs.device).wait_stream(warmup_stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, capture_error_mode="thread_local"):
            static_output = _decode_ldpc_batch(
                llrs=static_input,
                alpha=alpha,
                maximum_iterations=maximum_iterations,
                state=state,
                fast=True,
            )
    return _LdpcCudaGraphRunner(
        graph=graph, static_input=static_input, static_output=static_output, state=state
    )


def _ldpc_normalization(base_graph: int, parity_nodes: int) -> float:
    table = (
        _MIN_SUM_NORMALIZATION_BG1
        if int(base_graph) == 1
        else _MIN_SUM_NORMALIZATION_BG2
        if int(base_graph) == 2
        else None
    )
    if table is None:
        raise ValueError("unsupported LDPC base graph")
    if not 4 <= int(parity_nodes) < len(table):
        raise ValueError("LDPC parity-node count is outside the LLS table")
    return table[int(parity_nodes)]
