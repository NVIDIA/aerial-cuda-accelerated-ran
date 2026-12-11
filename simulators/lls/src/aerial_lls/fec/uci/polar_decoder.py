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

"""Shared GPU-resident CRC-aided SCL decoder for UCI Polar codewords.

The fast-tree list decoder follows LLS's ``polar_decoder_torch``.  Its
prepared state also inverts aerial_lls's UCI encoder mapping directly, keeping the
channel deinterleave and polar de-rate matching consistent by construction.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from aerial_lls.fec.crc import add_crc, add_crc_batch

from .polar import (
    PolarUciParameters,
    _channel_interleaver_indices,
    derive_polar_uci_parameters,
)
from .polar_bit_types import compBitTypesKernel
from .polar_constants import P


@dataclass(frozen=True, slots=True)
class PreparedPolarDecoderState:
    tree_types: tuple[int, ...]
    leaf_mask: torch.Tensor
    leaf_indices: torch.Tensor
    n_bits: int

    def to(self, device: torch.device | str) -> "PreparedPolarDecoderState":
        return PreparedPolarDecoderState(
            tree_types=self.tree_types,
            leaf_mask=self.leaf_mask.to(torch.device(device)),
            leaf_indices=self.leaf_indices.to(torch.device(device)),
            n_bits=self.n_bits,
        )


@dataclass(frozen=True, slots=True)
class PreparedUciPolarDecoderState:
    parameters: PolarUciParameters
    channel_destinations: torch.Tensor
    rate_destinations: torch.Tensor
    subblock_destinations: torch.Tensor
    decoder: PreparedPolarDecoderState
    rate_method: str

    def to(self, device: torch.device | str) -> "PreparedUciPolarDecoderState":
        target = torch.device(device)
        return PreparedUciPolarDecoderState(
            parameters=self.parameters,
            channel_destinations=self.channel_destinations.to(target),
            rate_destinations=self.rate_destinations.to(target),
            subblock_destinations=self.subblock_destinations.to(target),
            decoder=self.decoder.to(target),
            rate_method=self.rate_method,
        )


def prepare_uci_polar_decoder(
    payload_bits: int,
    encoded_bits: int,
    *,
    device: torch.device | str,
) -> PreparedUciPolarDecoderState:
    """Prepare immutable UCI polar RX descriptors on ``device``."""

    parameters = derive_polar_uci_parameters(payload_bits, encoded_bits)
    target = torch.device(device)
    channel_destinations = torch.as_tensor(
        _channel_interleaver_indices(parameters.E_cw),
        dtype=torch.int64,
        device=target,
    )
    if parameters.E_cw >= parameters.N_cw:
        rate_destinations = (
            torch.arange(parameters.E_cw, device=target) % parameters.N_cw
        )
        rate_method = "repeat"
    elif parameters.K_cw / parameters.E_cw <= 7 / 16:
        rate_destinations = torch.arange(
            parameters.N_cw - parameters.E_cw,
            parameters.N_cw,
            dtype=torch.int64,
            device=target,
        )
        rate_method = "puncture"
    else:
        rate_destinations = torch.arange(
            parameters.E_cw, dtype=torch.int64, device=target
        )
        rate_method = "shorten"
    block_size = parameters.N_cw // 32
    permutation = torch.as_tensor(P, dtype=torch.int64, device=target)
    offsets = torch.arange(block_size, device=target)
    subblock_destinations = (permutation[:, None] * block_size + offsets).reshape(-1)
    _bit_types, tree_types = compBitTypesKernel(parameters, return_tree=True)
    return PreparedUciPolarDecoderState(
        parameters=parameters,
        channel_destinations=channel_destinations,
        rate_destinations=rate_destinations,
        subblock_destinations=subblock_destinations,
        decoder=prepare_polar_decoder_state(tree_types, parameters.N_cw, device=target),
        rate_method=rate_method,
    )


def decode_uci_polar(
    llrs: torch.Tensor,
    payload_bits: int,
    encoded_bits: int,
    *,
    list_length: int = 8,
    prepared: PreparedUciPolarDecoderState | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode a UCI polar segment and return payload plus CRC error flag."""

    values = torch.as_tensor(llrs).reshape(-1)
    target = values.device
    if values.numel() != int(encoded_bits):
        raise ValueError(f"Expected {int(encoded_bits)} UCI LLRs, got {values.numel()}")
    if prepared is None:
        prepared = prepare_uci_polar_decoder(payload_bits, encoded_bits, device=target)
    elif prepared.channel_destinations.device != target:
        prepared = prepared.to(target)
    parameters = prepared.parameters
    if parameters.nCbs * parameters.E_cw != values.numel():
        raise ValueError("Prepared UCI polar dimensions do not match the LLRs")

    block_payloads: list[torch.Tensor] = []
    block_errors: list[torch.Tensor] = []
    for block in range(parameters.nCbs):
        channel_llrs = values[block * parameters.E_cw : (block + 1) * parameters.E_cw]
        rate_llrs = torch.empty_like(channel_llrs)
        rate_llrs.index_copy_(0, prepared.channel_destinations, channel_llrs)
        if prepared.rate_method == "puncture":
            subblock_llrs = torch.zeros(
                parameters.N_cw, dtype=values.dtype, device=target
            )
            subblock_llrs.index_copy_(0, prepared.rate_destinations, rate_llrs)
        elif prepared.rate_method == "shorten":
            subblock_llrs = torch.full(
                (parameters.N_cw,),
                20.0,
                dtype=values.dtype,
                device=target,
            )
            subblock_llrs.index_copy_(0, prepared.rate_destinations, rate_llrs)
        else:
            subblock_llrs = torch.zeros(
                parameters.N_cw, dtype=values.dtype, device=target
            )
            subblock_llrs.index_add_(0, prepared.rate_destinations, rate_llrs)
        codeword_llrs = torch.empty_like(subblock_llrs)
        codeword_llrs.index_copy_(0, prepared.subblock_destinations, subblock_llrs)
        codeword_llrs.clamp_(-100, 100)
        payload, error = polar_decode_scl(
            list_length=list_length,
            information_bits=parameters.K_cw,
            codeword_bits=parameters.N_cw,
            crc_bits=parameters.nCrcBits,
            llrs=codeword_llrs,
            prepared=prepared.decoder,
        )
        block_payloads.append(payload.reshape(-1))
        block_errors.append(error)

    if parameters.nCbs == 1:
        estimate = block_payloads[0]
    else:
        half = parameters.A_seg // 2
        estimate = torch.cat(
            (
                block_payloads[0][
                    parameters.zeroInsertFlag : parameters.zeroInsertFlag + half
                ],
                block_payloads[1][: parameters.A_seg - half],
            )
        )
    error_flag = torch.stack(block_errors).to(torch.bool).any().to(torch.uint8)
    return estimate.reshape(-1, 1), error_flag


def decode_uci_polar_batch(
    llrs: torch.Tensor,
    payload_bits: int,
    encoded_bits: int,
    *,
    list_length: int = 8,
    prepared: PreparedUciPolarDecoderState | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode independent, equal-sized UCI segments as one GPU batch.

    The batch dimension amortizes the many small list-decoder operations that
    otherwise dominate multi-UE PUCCH performance runs.  It preserves one
    independent SCL path list and CRC decision per input row.
    """

    values = torch.as_tensor(llrs)
    if values.ndim != 2 or values.shape[1] != int(encoded_bits):
        raise ValueError(
            "Expected batched UCI LLRs shaped "
            f"[batch, {int(encoded_bits)}], got {tuple(values.shape)}"
        )
    target = values.device
    if prepared is None:
        prepared = prepare_uci_polar_decoder(payload_bits, encoded_bits, device=target)
    elif prepared.channel_destinations.device != target:
        prepared = prepared.to(target)
    parameters = prepared.parameters
    if parameters.nCbs != 1:
        # PUCCH F2/F3 performance cases use one code block.  Retain the
        # general scalar implementation for the segmented PUSCH UCI path.
        payloads, errors = zip(
            *(
                decode_uci_polar(
                    row,
                    payload_bits,
                    encoded_bits,
                    list_length=list_length,
                    prepared=prepared,
                )
                for row in values
            ),
            strict=True,
        )
        return (
            torch.stack([value.reshape(-1) for value in payloads]),
            torch.stack(errors),
        )

    rate_llrs = torch.empty_like(values)
    rate_llrs.index_copy_(1, prepared.channel_destinations, values)
    if prepared.rate_method == "puncture":
        subblock_llrs = torch.zeros(
            (values.shape[0], parameters.N_cw),
            dtype=values.dtype,
            device=target,
        )
        subblock_llrs.index_copy_(1, prepared.rate_destinations, rate_llrs)
    elif prepared.rate_method == "shorten":
        subblock_llrs = torch.full(
            (values.shape[0], parameters.N_cw),
            20.0,
            dtype=values.dtype,
            device=target,
        )
        subblock_llrs.index_copy_(1, prepared.rate_destinations, rate_llrs)
    else:
        subblock_llrs = torch.zeros(
            (values.shape[0], parameters.N_cw),
            dtype=values.dtype,
            device=target,
        )
        subblock_llrs.index_add_(1, prepared.rate_destinations, rate_llrs)
    codeword_llrs = torch.empty_like(subblock_llrs)
    codeword_llrs.index_copy_(1, prepared.subblock_destinations, subblock_llrs)
    codeword_llrs.clamp_(-100, 100)
    return polar_decode_scl_batch(
        list_length=list_length,
        information_bits=parameters.K_cw,
        codeword_bits=parameters.N_cw,
        crc_bits=parameters.nCrcBits,
        llrs=codeword_llrs,
        prepared=prepared.decoder,
    )


class _CodewordTree:
    def __init__(
        self,
        n_bits: int,
        list_length: int,
        tree_types: tuple[int, ...],
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.N = int(n_bits)
        self.n = self.N.bit_length()
        self.L = int(list_length)
        self.est = torch.zeros((self.L, self.N - 1), dtype=torch.uint8, device=device)
        self.llr = torch.zeros((self.L, 2 * self.N - 1), dtype=dtype, device=device)
        self.types = tree_types

    @staticmethod
    def _slice(stage: int) -> slice:
        return slice(2**stage - 1, 2 ** (stage + 1) - 1)

    def set_llr(
        self, path: int | torch.Tensor, stage: int, values: torch.Tensor
    ) -> None:
        self.llr[path, self._slice(stage)] = values

    def get_llr(self, path: int | torch.Tensor, stage: int) -> torch.Tensor:
        return self.llr[path, self._slice(stage)]

    def set_est(
        self, path: int | torch.Tensor, stage: int, values: torch.Tensor
    ) -> None:
        self.est[path, self._slice(stage)] = values

    def get_est(self, path: int | torch.Tensor, stage: int) -> torch.Tensor:
        return self.est[path, self._slice(stage)]

    def get_type(self, subtree: int, stage: int) -> int:
        exponent = self.n - 2 - int(stage)
        return self.types[2 ** (exponent + 1) - 2 + int(subtree)]

    def combine_h(
        self, stage: int, lower_est: torch.Tensor, upper_path: int | torch.Tensor
    ) -> torch.Tensor:
        upper_est = self.get_est(upper_path, stage - 1)
        _unused_half = 2 ** (stage - 1)
        if upper_est.ndim == 1:
            return torch.cat((torch.bitwise_xor(upper_est, lower_est), lower_est))[
                : 2**stage
            ]
        lower_paths = lower_est.transpose(0, 1)
        return torch.cat(
            (torch.bitwise_xor(upper_est, lower_paths), lower_paths), dim=1
        ).transpose(0, 1)[: 2**stage]

    def update_f(self, path: int | torch.Tensor, stage: int) -> None:
        parent = self.get_llr(path, stage + 1)
        half = 2**stage
        upper, lower = parent[..., :half], parent[..., half:]
        self.set_llr(
            path,
            stage,
            torch.sign(upper)
            * torch.sign(lower)
            * torch.minimum(torch.abs(upper), torch.abs(lower)),
        )

    def update_g(
        self,
        path: int | torch.Tensor,
        stage: int,
        upper_est: torch.Tensor,
        parent_path: int | torch.Tensor,
    ) -> None:
        parent = self.get_llr(parent_path, stage + 1)
        half = 2**stage
        estimates = upper_est.to(parent.dtype)
        if parent.ndim > 1 and estimates.ndim > 1:
            estimates = estimates.transpose(0, 1)
        self.set_llr(
            path,
            stage,
            (1 - 2 * estimates) * parent[..., :half] + parent[..., half:],
        )


class _BatchedCodewordTree:
    """SCL working tree with independent batch and path dimensions."""

    def __init__(
        self,
        batch: int,
        n_bits: int,
        list_length: int,
        tree_types: tuple[int, ...],
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.batch = int(batch)
        self.N = int(n_bits)
        self.n = self.N.bit_length()
        self.L = int(list_length)
        self.est = torch.zeros(
            (self.batch, self.L, self.N - 1),
            dtype=torch.uint8,
            device=device,
        )
        self.llr = torch.zeros(
            (self.batch, self.L, 2 * self.N - 1),
            dtype=dtype,
            device=device,
        )
        self.types = tree_types

    @staticmethod
    def _slice(stage: int) -> slice:
        return slice(2**stage - 1, 2 ** (stage + 1) - 1)

    def _batch_indices(self, paths: torch.Tensor) -> torch.Tensor:
        return torch.arange(self.batch, device=paths.device)[:, None]

    def set_llr(self, paths: torch.Tensor, stage: int, values: torch.Tensor) -> None:
        self.llr[self._batch_indices(paths), paths, self._slice(stage)] = values

    def get_llr(self, paths: torch.Tensor, stage: int) -> torch.Tensor:
        return self.llr[self._batch_indices(paths), paths, self._slice(stage)]

    def set_est(self, paths: torch.Tensor, stage: int, values: torch.Tensor) -> None:
        self.est[self._batch_indices(paths), paths, self._slice(stage)] = values

    def get_est(self, paths: torch.Tensor, stage: int) -> torch.Tensor:
        return self.est[self._batch_indices(paths), paths, self._slice(stage)]

    def get_type(self, subtree: int, stage: int) -> int:
        exponent = self.n - 2 - int(stage)
        return self.types[2 ** (exponent + 1) - 2 + int(subtree)]

    def combine_h(
        self,
        stage: int,
        lower_est: torch.Tensor,
        upper_paths: torch.Tensor,
    ) -> torch.Tensor:
        upper = self.get_est(upper_paths, stage - 1)
        lower = lower_est.transpose(1, 2)
        return torch.cat((torch.bitwise_xor(upper, lower), lower), dim=2).transpose(
            1, 2
        )

    def update_f(self, paths: torch.Tensor, stage: int) -> None:
        parent = self.get_llr(paths, stage + 1)
        half = 2**stage
        upper, lower = parent[..., :half], parent[..., half:]
        values = (
            torch.sign(upper)
            * torch.sign(lower)
            * torch.minimum(torch.abs(upper), torch.abs(lower))
        )
        self.set_llr(paths, stage, values)

    def update_g(
        self,
        paths: torch.Tensor,
        stage: int,
        upper_est: torch.Tensor,
        parent_paths: torch.Tensor,
    ) -> None:
        parent = self.get_llr(parent_paths, stage + 1)
        half = 2**stage
        estimates = upper_est.transpose(1, 2).to(parent.dtype)
        self.set_llr(
            paths,
            stage,
            (1 - 2 * estimates) * parent[..., :half] + parent[..., half:],
        )


def prepare_polar_decoder_state(
    tree_types: object,
    n_bits: int,
    *,
    device: torch.device | str,
) -> PreparedPolarDecoderState:
    values = torch.as_tensor(tree_types, dtype=torch.uint8).reshape(-1).cpu()
    if values.numel() == int(n_bits):
        leaf_types = values.clone()
        normalized = _tree_types_from_leaves(leaf_types)
    elif values.numel() == 2 * int(n_bits) - 2:
        normalized = values
        leaf_types = values[int(n_bits) - 2 : 2 * int(n_bits) - 2]
    else:
        raise ValueError(
            f"Expected {int(n_bits)} leaf types or {2 * int(n_bits) - 2} "
            f"tree types, got {values.numel()}"
        )
    target = torch.device(device)
    return PreparedPolarDecoderState(
        tree_types=tuple(int(value) for value in normalized.tolist()),
        leaf_mask=(leaf_types == 1).to(device=target),
        leaf_indices=torch.nonzero(leaf_types == 1, as_tuple=False)
        .reshape(-1)
        .to(target),
        n_bits=int(n_bits),
    )


def _decode_polar_scl_node(
    n_paths: int,
    tree: _CodewordTree,
    path_metrics: torch.Tensor,
    stage: int,
    subtree: int,
    live_limit: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Decode one fast-tree node and return candidates, ancestry, metrics and path count."""
    node_type = tree.get_type(subtree, stage)
    if node_type == 0:
        (current_est, parent_pointers, path_metrics) = _decode_rate_zero(
            n_paths=n_paths, tree=tree, path_metrics=path_metrics, stage=stage
        )
    elif node_type in (1, 2) and stage == 0:
        (current_est, parent_pointers, path_metrics, n_paths) = _decode_leaf(
            n_paths=n_paths,
            tree=tree,
            list_length=live_limit,
            path_metrics=path_metrics,
        )
    elif node_type == 1:
        (current_est, parent_pointers, path_metrics, n_paths) = _decode_rate_one(
            n_paths=n_paths,
            tree=tree,
            list_length=live_limit,
            path_metrics=path_metrics,
            stage=stage,
        )
    else:
        raise RuntimeError(f"Unexpected polar node type {node_type} at stage {stage}")
    return (current_est, parent_pointers, path_metrics, n_paths)


def _decode_polar_scl_batch_node(
    n_paths: int,
    tree: _BatchedCodewordTree,
    path_metrics: torch.Tensor,
    stage: int,
    subtree: int,
    live_limit: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Decode one fast-tree node and return candidates, ancestry, metrics and path count."""
    node_type = tree.get_type(subtree, stage)
    if node_type == 0:
        (current_est, parent_pointers, path_metrics) = _decode_rate_zero_batch(
            n_paths=n_paths, tree=tree, path_metrics=path_metrics, stage=stage
        )
    elif node_type in (1, 2) and stage == 0:
        (current_est, parent_pointers, path_metrics, n_paths) = _decode_leaf_batch(
            n_paths=n_paths,
            tree=tree,
            list_length=live_limit,
            path_metrics=path_metrics,
        )
    elif node_type == 1:
        (current_est, parent_pointers, path_metrics, n_paths) = _decode_rate_one_batch(
            n_paths=n_paths,
            tree=tree,
            list_length=live_limit,
            path_metrics=path_metrics,
            stage=stage,
        )
    else:
        raise RuntimeError(f"Unexpected polar node type {node_type} at stage {stage}")
    return (current_est, parent_pointers, path_metrics, n_paths)


def polar_decode_scl(
    list_length: int,
    information_bits: int,
    codeword_bits: int,
    crc_bits: int,
    llrs: torch.Tensor,
    *,
    prepared: PreparedPolarDecoderState,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode one codeword with LLS's fast-tree CRC-aided SCL algorithm."""

    live_limit = int(list_length)
    k_bits = int(information_bits)
    n_bits = int(codeword_bits)
    n_crc = int(crc_bits)
    values = torch.as_tensor(llrs).reshape(-1)
    target = values.device
    if live_limit < 1:
        raise ValueError("list_length must be positive")
    if values.numel() != n_bits:
        raise ValueError(f"Expected {n_bits} codeword LLRs, got {values.numel()}")
    if prepared.leaf_mask.device != target:
        prepared = prepared.to(target)

    tree = _CodewordTree(
        n_bits=n_bits,
        list_length=live_limit,
        tree_types=prepared.tree_types,
        device=target,
        dtype=values.dtype,
    )
    final_stage = n_bits.bit_length() - 1
    tree.set_llr(0, final_stage, values)
    stage, subtree = final_stage, 0
    while stage > -1:
        stage -= 1
        tree.update_f(0, stage)
        if tree.get_type(subtree, stage) != 3:
            break

    path_metrics = torch.zeros(live_limit, dtype=values.dtype, device=target)
    n_paths = 1
    pointers = torch.zeros((live_limit, final_stage), dtype=torch.int64, device=target)
    bit_index = -1
    current_est: torch.Tensor | None = None
    parent_pointers: torch.Tensor | None = None
    while bit_index < n_bits - 1:
        current_est, parent_pointers, path_metrics, n_paths = _decode_polar_scl_node(
            n_paths=n_paths,
            tree=tree,
            path_metrics=path_metrics,
            stage=stage,
            subtree=subtree,
            live_limit=live_limit,
        )
        bit_index += 2**stage
        if bit_index == n_bits - 1:
            break
        depth = _least_significant_one(bit_index + 1)
        combined = torch.zeros((2**depth, n_paths), dtype=torch.uint8, device=target)
        combined[: 2**stage] = current_est[:, :n_paths]
        while stage < depth:
            next_combined = torch.zeros(
                (2 ** (stage + 1), n_paths),
                dtype=torch.uint8,
                device=target,
            )
            paths = torch.arange(n_paths, device=target)
            next_combined[:, :n_paths] = tree.combine_h(
                stage + 1,
                combined[: 2**stage, :n_paths],
                parent_pointers[:n_paths],
            )
            combined[: 2 ** (stage + 1)] = next_combined
            stage += 1
            subtree //= 2
            parent_pointers = pointers[parent_pointers, stage - 1]
        subtree += 1
        paths = torch.arange(n_paths, device=target)
        tree.update_g(
            path=paths,
            stage=stage,
            upper_est=combined[:, :n_paths],
            parent_path=parent_pointers[:n_paths],
        )
        while stage > -1:
            if tree.get_type(subtree, stage) != 3:
                break
            stage -= 1
            subtree *= 2
            tree.update_f(paths, stage)
        tree.set_est(paths, depth, combined[:, :n_paths].transpose(0, 1))
        pointers[:n_paths, depth] = parent_pointers

    if current_est is None or parent_pointers is None:
        raise RuntimeError("Polar decoder did not produce a candidate")
    bit_estimates = torch.zeros((n_bits, n_paths), dtype=torch.uint8, device=target)
    start = n_bits - 2**stage
    paths = torch.arange(n_paths, device=target)
    bit_estimates[start:, :n_paths] = _xor_butterfly_batch(
        current_est[:, :n_paths].transpose(0, 1), stage
    ).transpose(0, 1)
    for rebuild_stage in range(stage, final_stage):
        start = n_bits - 2 ** (rebuild_stage + 1)
        stop = start + 2**rebuild_stage
        estimates = tree.get_est(parent_pointers[:n_paths], rebuild_stage)
        bit_estimates[start:stop, :n_paths] = _xor_butterfly_batch(
            estimates, rebuild_stage
        ).transpose(0, 1)
        parent_pointers = pointers[parent_pointers, rebuild_stage]

    data_estimates = bit_estimates.index_select(0, prepared.leaf_indices[:k_bits])
    payloads: list[torch.Tensor] = []
    crc_errors: list[torch.Tensor] = []
    for path in range(n_paths):
        payload, error = _decode_crc(data_estimates[:, path], n_crc)
        payloads.append(payload)
        crc_errors.append(error)
    payload_matrix = torch.stack(payloads, dim=1)
    error_vector = torch.stack(crc_errors).to(torch.bool)
    penalized = torch.where(
        error_vector,
        torch.full_like(path_metrics[:n_paths], torch.inf),
        path_metrics[:n_paths],
    )
    selected = torch.argmin(penalized)
    return (
        payload_matrix.index_select(1, selected.reshape(1)).reshape(-1, 1),
        error_vector.index_select(0, selected.reshape(1)).reshape(()).to(torch.uint8),
    )


def polar_decode_scl_batch(
    list_length: int,
    information_bits: int,
    codeword_bits: int,
    crc_bits: int,
    llrs: torch.Tensor,
    *,
    prepared: PreparedPolarDecoderState,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched form of :func:`polar_decode_scl` for equal-sized codewords."""

    values = torch.as_tensor(llrs)
    if values.ndim != 2 or values.shape[1] != int(codeword_bits):
        raise ValueError(
            f"Expected [batch, {int(codeword_bits)}] codeword LLRs, "
            f"got {tuple(values.shape)}"
        )
    live_limit = int(list_length)
    k_bits = int(information_bits)
    n_bits = int(codeword_bits)
    n_crc = int(crc_bits)
    target = values.device
    batch = values.shape[0]
    if live_limit < 1:
        raise ValueError("list_length must be positive")
    if prepared.leaf_mask.device != target:
        prepared = prepared.to(target)

    tree = _BatchedCodewordTree(
        batch=batch,
        n_bits=n_bits,
        list_length=live_limit,
        tree_types=prepared.tree_types,
        device=target,
        dtype=values.dtype,
    )
    final_stage = n_bits.bit_length() - 1
    initial_paths = torch.zeros((batch, 1), dtype=torch.int64, device=target)
    tree.set_llr(initial_paths, final_stage, values[:, None, :])
    stage, subtree = final_stage, 0
    while stage > -1:
        stage -= 1
        tree.update_f(initial_paths, stage)
        if tree.get_type(subtree, stage) != 3:
            break

    path_metrics = torch.zeros((batch, live_limit), dtype=values.dtype, device=target)
    n_paths = 1
    pointers = torch.zeros(
        (batch, live_limit, final_stage),
        dtype=torch.int64,
        device=target,
    )
    bit_index = -1
    current_est: torch.Tensor | None = None
    parent_pointers: torch.Tensor | None = None
    while bit_index < n_bits - 1:
        current_est, parent_pointers, path_metrics, n_paths = (
            _decode_polar_scl_batch_node(
                n_paths=n_paths,
                tree=tree,
                path_metrics=path_metrics,
                stage=stage,
                subtree=subtree,
                live_limit=live_limit,
            )
        )
        bit_index += 2**stage
        if bit_index == n_bits - 1:
            break
        depth = _least_significant_one(bit_index + 1)
        combined = torch.zeros(
            (batch, 2**depth, n_paths),
            dtype=torch.uint8,
            device=target,
        )
        combined[:, : 2**stage] = current_est[:, :, :n_paths]
        while stage < depth:
            combined[:, : 2 ** (stage + 1)] = tree.combine_h(
                stage + 1,
                combined[:, : 2**stage, :n_paths],
                parent_pointers[:, :n_paths],
            )
            stage += 1
            subtree //= 2
            parent_pointers = torch.gather(
                pointers[:, :, stage - 1], 1, parent_pointers
            )
        subtree += 1
        paths = torch.arange(n_paths, device=target)[None, :].expand(batch, -1)
        tree.update_g(
            paths=paths,
            stage=stage,
            upper_est=combined[:, :, :n_paths],
            parent_paths=parent_pointers[:, :n_paths],
        )
        while stage > -1:
            if tree.get_type(subtree, stage) != 3:
                break
            stage -= 1
            subtree *= 2
            tree.update_f(paths, stage)
        tree.set_est(
            paths,
            depth,
            combined[:, :, :n_paths].transpose(1, 2),
        )
        pointers[:, :n_paths, depth] = parent_pointers

    if current_est is None or parent_pointers is None:
        raise RuntimeError("Polar decoder did not produce a candidate")
    bit_estimates = torch.zeros(
        (batch, n_bits, n_paths), dtype=torch.uint8, device=target
    )
    start = n_bits - 2**stage
    bit_estimates[:, start:, :n_paths] = (
        _xor_butterfly_batch(
            current_est[:, :, :n_paths].transpose(1, 2).reshape(batch * n_paths, -1),
            stage,
        )
        .reshape(batch, n_paths, -1)
        .transpose(1, 2)
    )
    for rebuild_stage in range(stage, final_stage):
        start = n_bits - 2 ** (rebuild_stage + 1)
        stop = start + 2**rebuild_stage
        estimates = tree.get_est(parent_pointers, rebuild_stage)
        bit_estimates[:, start:stop, :n_paths] = (
            _xor_butterfly_batch(estimates.reshape(batch * n_paths, -1), rebuild_stage)
            .reshape(batch, n_paths, -1)
            .transpose(1, 2)
        )
        parent_pointers = torch.gather(
            pointers[:, :, rebuild_stage], 1, parent_pointers
        )

    data = bit_estimates.index_select(1, prepared.leaf_indices[:k_bits])
    payload = data[:, :-n_crc, :]
    received_crc = data[:, -n_crc:, :].permute(0, 2, 1)
    flat_payload = payload.permute(1, 0, 2).reshape(payload.shape[1], batch * n_paths)
    expected_crc = add_crc_batch(flat_payload, str(n_crc))[-n_crc:]
    expected_crc = expected_crc.reshape(n_crc, batch, n_paths).permute(1, 2, 0)
    crc_errors = torch.any(received_crc != expected_crc, dim=2)
    penalized = torch.where(
        crc_errors,
        torch.full_like(path_metrics[:, :n_paths], torch.inf),
        path_metrics[:, :n_paths],
    )
    selected = torch.argmin(penalized, dim=1)
    rows = torch.arange(batch, device=target)
    payloads = payload.permute(0, 2, 1)[rows, selected]
    errors = crc_errors[rows, selected].to(torch.uint8)
    return payloads, errors


def _decode_rate_zero_batch(
    n_paths: int,
    tree: _BatchedCodewordTree,
    path_metrics: torch.Tensor,
    stage: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch = path_metrics.shape[0]
    paths = torch.arange(n_paths, device=path_metrics.device)[None, :].expand(batch, -1)
    llr = tree.get_llr(paths, stage)
    metrics = path_metrics.clone()
    metrics[:, :n_paths] += torch.where(
        llr < 0, torch.abs(llr), torch.zeros_like(llr)
    ).sum(dim=2)
    estimates = torch.zeros(
        (batch, 2**stage, n_paths),
        dtype=torch.uint8,
        device=path_metrics.device,
    )
    return estimates, paths, metrics


def _decode_leaf_batch(
    n_paths: int,
    tree: _BatchedCodewordTree,
    list_length: int,
    path_metrics: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    batch = path_metrics.shape[0]
    paths = torch.arange(n_paths, device=path_metrics.device)[None, :].expand(batch, -1)
    llr = tree.get_llr(paths, 0)[..., 0]
    magnitude = torch.abs(llr)
    expected_one = llr < 0
    zero = torch.zeros_like(magnitude)
    child = torch.stack(
        (
            path_metrics[:, :n_paths] + torch.where(expected_one, magnitude, zero),
            path_metrics[:, :n_paths] + torch.where(expected_one, zero, magnitude),
        ),
        dim=1,
    ).reshape(batch, -1)
    parents = torch.arange(n_paths, device=path_metrics.device).repeat(2)
    parents = parents[None, :].expand(batch, -1)
    estimates = torch.cat(
        (
            torch.zeros(
                (batch, n_paths),
                dtype=torch.uint8,
                device=path_metrics.device,
            ),
            torch.ones(
                (batch, n_paths),
                dtype=torch.uint8,
                device=path_metrics.device,
            ),
        ),
        dim=1,
    )[:, None, :]
    keep = min(2 * n_paths, list_length)
    if 2 * n_paths > list_length:
        selected = torch.argsort(child, dim=1, stable=True)[:, :keep]
        child = torch.gather(child, 1, selected)
        parents = torch.gather(parents, 1, selected)
        estimates = torch.gather(estimates, 2, selected[:, None, :])
    return estimates, parents, _store_metrics_batch(path_metrics, child), keep


def _decode_rate_one_batch(
    n_paths: int,
    tree: _BatchedCodewordTree,
    list_length: int,
    path_metrics: torch.Tensor,
    stage: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    batch = path_metrics.shape[0]
    width = 2**stage
    paths = torch.arange(n_paths, device=path_metrics.device)[None, :].expand(batch, -1)
    llr = tree.get_llr(paths, stage)
    maximum_likelihood = torch.logical_not(llr > 0).to(torch.uint8)
    order = torch.argsort(torch.abs(llr), dim=2, stable=True)
    first, second = order[:, :, 0], order[:, :, 1]
    candidates = maximum_likelihood[:, :, None, :].expand(-1, -1, 4, -1).clone()
    batch_rows = torch.arange(batch, device=path_metrics.device)[:, None]
    path_rows = torch.arange(n_paths, device=path_metrics.device)[None, :]
    candidates[batch_rows, path_rows, 1, first] ^= 1
    candidates[batch_rows, path_rows, 2, second] ^= 1
    candidates[batch_rows, path_rows, 3, first] ^= 1
    candidates[batch_rows, path_rows, 3, second] ^= 1
    first_cost = torch.gather(llr.abs(), 2, first[..., None])[..., 0]
    second_cost = torch.gather(llr.abs(), 2, second[..., None])[..., 0]
    child = torch.stack(
        (
            path_metrics[:, :n_paths],
            path_metrics[:, :n_paths] + first_cost,
            path_metrics[:, :n_paths] + second_cost,
            path_metrics[:, :n_paths] + first_cost + second_cost,
        ),
        dim=1,
    ).reshape(batch, -1)
    flat_candidates = (
        candidates.permute(0, 2, 1, 3).reshape(batch, -1, width).transpose(1, 2)
    )
    parents = torch.arange(n_paths, device=path_metrics.device).repeat(4)
    parents = parents[None, :].expand(batch, -1)
    keep = min(4 * n_paths, list_length)
    if 4 * n_paths > list_length:
        selected = torch.argsort(child, dim=1, stable=True)[:, :keep]
        child = torch.gather(child, 1, selected)
        parents = torch.remainder(selected, n_paths).to(torch.int64)
        flat_candidates = torch.gather(
            flat_candidates, 2, selected[:, None, :].expand(-1, width, -1)
        )
    return (
        flat_candidates,
        parents,
        _store_metrics_batch(path_metrics, child),
        keep,
    )


def _store_metrics_batch(storage: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    result = storage.clone()
    result[:, : values.shape[1]] = values
    return result


def _decode_rate_zero(
    n_paths: int,
    tree: _CodewordTree,
    path_metrics: torch.Tensor,
    stage: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    estimates = torch.zeros(
        (2**stage, n_paths), dtype=torch.uint8, device=path_metrics.device
    )
    parents = torch.arange(n_paths, dtype=torch.int64, device=path_metrics.device)
    metrics = path_metrics.clone()
    paths = torch.arange(n_paths, device=path_metrics.device)
    llr = tree.get_llr(paths, stage)
    metrics[:n_paths] += torch.where(
        llr < 0, torch.abs(llr), torch.zeros_like(llr)
    ).sum(dim=1)
    return estimates, parents, metrics


def _decode_leaf(
    n_paths: int,
    tree: _CodewordTree,
    list_length: int,
    path_metrics: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    paths = torch.arange(n_paths, device=path_metrics.device)
    llr = tree.get_llr(paths, 0)[:, 0]
    magnitude = torch.abs(llr)
    expected_one = llr < 0
    zero = torch.zeros_like(magnitude)
    child = torch.stack(
        (
            path_metrics[:n_paths] + torch.where(expected_one, magnitude, zero),
            path_metrics[:n_paths] + torch.where(expected_one, zero, magnitude),
        ),
        dim=1,
    )
    flat = child.transpose(0, 1).reshape(-1)
    parents = torch.arange(n_paths, device=path_metrics.device).repeat(2)
    estimates = torch.cat(
        (
            torch.zeros(n_paths, dtype=torch.uint8, device=path_metrics.device),
            torch.ones(n_paths, dtype=torch.uint8, device=path_metrics.device),
        )
    ).reshape(1, -1)
    keep = min(2 * n_paths, list_length)
    if 2 * n_paths > list_length:
        selected = torch.argsort(flat, stable=True)[:keep]
        flat = flat[selected]
        parents = parents[selected]
        estimates = estimates[:, selected]
    return estimates, parents, _store_metrics(path_metrics, flat), keep


def _decode_rate_one(
    n_paths: int,
    tree: _CodewordTree,
    list_length: int,
    path_metrics: torch.Tensor,
    stage: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    width = 2**stage
    paths = torch.arange(n_paths, device=path_metrics.device)
    llr = tree.get_llr(paths, stage)
    maximum_likelihood = torch.logical_not(llr > 0).to(torch.uint8)
    order = torch.argsort(torch.abs(llr), dim=1, stable=True)
    first, second = order[:, 0], order[:, 1]
    candidates = maximum_likelihood[:, None, :].expand(-1, 4, -1).clone()
    rows = torch.arange(n_paths, device=path_metrics.device)
    candidates[rows, 1, first] ^= 1
    candidates[rows, 2, second] ^= 1
    candidates[rows, 3, first] ^= 1
    candidates[rows, 3, second] ^= 1
    first_cost = torch.abs(llr[rows, first])
    second_cost = torch.abs(llr[rows, second])
    child = torch.stack(
        (
            path_metrics[:n_paths],
            path_metrics[:n_paths] + first_cost,
            path_metrics[:n_paths] + second_cost,
            path_metrics[:n_paths] + first_cost + second_cost,
        ),
        dim=1,
    )
    flat = child.transpose(0, 1).reshape(-1)
    flat_candidates = candidates.permute(1, 0, 2).reshape(-1, width).transpose(0, 1)
    parents = torch.arange(n_paths, device=path_metrics.device).repeat(4)
    keep = min(4 * n_paths, list_length)
    if 4 * n_paths > list_length:
        selected = torch.argsort(flat, stable=True)[:keep]
        flat = flat[selected]
        flat_candidates = flat_candidates[:, selected]
        parents = torch.remainder(selected, n_paths).to(torch.int64)
    return flat_candidates, parents, _store_metrics(path_metrics, flat), keep


def _store_metrics(storage: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    result = storage.clone()
    result[: values.numel()] = values
    return result


def _xor_butterfly_batch(values: torch.Tensor, stage: int) -> torch.Tensor:
    """Apply the polar inverse transform to independent rows on the GPU."""

    result = values.to(torch.uint8).clone()
    for depth in range(stage, 0, -1):
        stride = 2 ** (depth - 1)
        blocks = result.reshape(result.shape[0], -1, 2**depth)
        blocks[..., :stride] ^= blocks[..., stride:]
    return result


def _decode_crc(
    values: torch.Tensor, crc_bits: int
) -> tuple[torch.Tensor, torch.Tensor]:
    bits = torch.as_tensor(values, dtype=torch.uint8).reshape(-1)
    payload, received = bits[:-crc_bits], bits[-crc_bits:]
    _attached, expected = add_crc(payload, str(crc_bits))
    return payload, torch.any(received != expected).to(torch.uint8)


def _tree_types_from_leaves(leaves: torch.Tensor) -> torch.Tensor:
    n_bits = leaves.numel()
    log_n = n_bits.bit_length() - 1
    tree_types = torch.zeros(2 * n_bits - 2, dtype=torch.uint8)

    def offset(stage: int) -> int:
        exponent = log_n - 1 - stage
        return 2 ** (exponent + 1) - 2

    tree_types[offset(0) : offset(0) + n_bits] = leaves
    for stage in range(1, log_n):
        previous = offset(stage - 1)
        current = offset(stage)
        count = 2 ** (log_n - stage)
        for subtree in range(count):
            upper = int(tree_types[previous + 2 * subtree])
            lower = int(tree_types[previous + 2 * subtree + 1])
            tree_types[current + subtree] = (
                0
                if upper == 0 and lower == 0
                else 1
                if upper == 1 and lower == 1
                else 3
            )
    return tree_types


def _least_significant_one(value: int) -> int:
    return (int(value) & -int(value)).bit_length() - 1


__all__ = [
    "PreparedPolarDecoderState",
    "PreparedUciPolarDecoderState",
    "decode_uci_polar",
    "decode_uci_polar_batch",
    "polar_decode_scl",
    "polar_decode_scl_batch",
    "prepare_polar_decoder_state",
    "prepare_uci_polar_decoder",
]
