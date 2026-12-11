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

"""CRC-aided successive-cancellation list decoder for UCI polar codewords.

This is a direct NumPy translation of the fast-tree decoder under
``nr_matlab/standalone/standalone_uci_polar/polar_decoder``.  In particular,
``L`` is the number of live paths; it must not be collapsed to a single SC
path because the CRC-aided path selection is part of the receiver algorithm.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from aerial_lls.fec.crc import add_CRC_torch
from aerial_lls.fec.polar.crc import add_CRC
from aerial_lls.runtime.numerical_policy import resolve_device


@dataclass(frozen=True)
class PreparedPolarDecoderState:
    tree_types: tuple[int, ...]
    leaf_mask: torch.Tensor
    n_bits: int

    def to(self, device):
        return PreparedPolarDecoderState(
            self.tree_types, self.leaf_mask.to(torch.device(device)), self.n_bits
        )


def prepare_polar_decoder_state(cwTreeTypes, n_bits, *, device=None):
    tree_types, leaf_types = _normalize_tree_types(cwTreeTypes, int(n_bits))
    target = resolve_device(device)
    return PreparedPolarDecoderState(
        tuple(int(value) for value in tree_types),
        torch.as_tensor(leaf_types == 1, dtype=torch.bool, device=target),
        int(n_bits),
    )


class _CwTreeTorch:
    def __init__(self, n_bits, list_length, tree_types, device, dtype) -> None:
        self.N = int(n_bits)
        self.n = self.N.bit_length()
        self.L = int(list_length)
        self.est = torch.zeros((self.L, self.N - 1), dtype=torch.uint8, device=device)
        self.llr = torch.zeros((self.L, 2 * self.N - 1), dtype=dtype, device=device)
        self.types = tree_types

    @staticmethod
    def _cw_slice(stage):
        return slice(2**stage - 1, 2 ** (stage + 1) - 1)

    def set_llr(self, path, stage, values) -> None:
        self.llr[path, self._cw_slice(stage)] = values

    def get_llr(self, path, stage):
        return self.llr[path, self._cw_slice(stage)].clone()

    def set_est(self, path, stage, values) -> None:
        self.est[path, self._cw_slice(stage)] = values

    def get_est(self, path, stage):
        return self.est[path, self._cw_slice(stage)].clone()

    def get_type(self, subtree, stage):
        exponent = self.n - 2 - int(stage)
        return self.types[2 ** (exponent + 1) - 2 + int(subtree)]

    def combine_h(self, stage, lower_est, upper_path):
        upper_est = self.get_est(upper_path, stage - 1)
        _unused_half = 2 ** (stage - 1)
        return torch.cat((torch.bitwise_xor(upper_est, lower_est), lower_est))[
            : 2**stage
        ]

    def update_f(self, path, stage) -> None:
        parent = self.get_llr(path, stage + 1)
        half = 2**stage
        upper, lower = parent[:half], parent[half:]
        self.set_llr(
            path,
            stage,
            torch.sign(upper)
            * torch.sign(lower)
            * torch.minimum(torch.abs(upper), torch.abs(lower)),
        )

    def update_g(self, path, stage, upper_est, parent_path) -> None:
        parent = self.get_llr(parent_path, stage + 1)
        half = 2**stage
        self.set_llr(
            path,
            stage,
            (1 - 2 * upper_est.to(parent.dtype)) * parent[:half] + parent[half:],
        )


class _CwTree:
    """Translated storage and F/G/H operations from ``cwTree_class.m``."""

    def __init__(self, n_bits: int, list_length: int, tree_types: Any) -> None:
        np = _import_numpy()
        self.N = int(n_bits)
        self.n = self.N.bit_length()
        self.L = int(list_length)
        self.est = np.zeros((self.L, self.N - 1), dtype=np.uint8)
        self.llr = np.zeros((self.L, 2 * self.N - 1), dtype=np.float64)
        self.types = np.asarray(tree_types, dtype=np.uint8).reshape(-1)

    @staticmethod
    def _cw_slice(stage: int) -> slice:
        start = 2**stage - 1
        return slice(start, 2 ** (stage + 1) - 1)

    def set_llr(self, path: int, stage: int, values: Any) -> None:
        self.llr[path, self._cw_slice(stage)] = values

    def get_llr(self, path: int, stage: int):
        return self.llr[path, self._cw_slice(stage)].copy()

    def set_est(self, path: int, stage: int, values: Any) -> None:
        self.est[path, self._cw_slice(stage)] = values

    def get_est(self, path: int, stage: int):
        return self.est[path, self._cw_slice(stage)].copy()

    def get_type(self, subtree: int, stage: int) -> int:
        exponent = self.n - 2 - int(stage)
        index = 2 ** (exponent + 1) - 2 + int(subtree)
        return int(self.types[index])

    def combine_h(self, stage: int, lower_est: Any, upper_path: int):
        np = _import_numpy()
        upper_est = self.get_est(upper_path, stage - 1)
        result = np.zeros(2**stage, dtype=np.uint8)
        half = 2 ** (stage - 1)
        result[:half] = np.bitwise_xor(upper_est, lower_est)
        result[half:] = lower_est
        return result

    def update_f(self, path: int, stage: int) -> None:
        np = _import_numpy()
        parent = self.get_llr(path, stage + 1)
        half = 2**stage
        upper = parent[:half]
        lower = parent[half:]
        value = (
            np.sign(upper) * np.sign(lower) * np.minimum(np.abs(upper), np.abs(lower))
        )
        self.set_llr(path, stage, value)

    def update_g(self, path: int, stage: int, upper_est: Any, parent_path: int) -> None:
        parent = self.get_llr(parent_path, stage + 1)
        half = 2**stage
        upper = parent[:half]
        lower = parent[half:]
        value = (1 - 2 * _as_int_bits(upper_est)) * upper + lower
        self.set_llr(path, stage, value)


def _decode_polar_tree_node(
    tree: _CwTree,
    subtree: int,
    stage: int,
    list_length: int,
    n_paths: int,
    path_metrics: Any,
) -> tuple[Any, Any, Any, int]:
    """Decode one fast-tree node while retaining the surviving path order."""
    node_type = tree.get_type(subtree, stage)
    if node_type == 0:
        (current_est, parent_pointers, path_metrics) = _decode_rate_zero(
            n_paths=n_paths, tree=tree, path_metrics=path_metrics, stage=stage
        )
    elif node_type in (1, 2) and stage == 0:
        (current_est, parent_pointers, path_metrics, n_paths) = _decode_leaf(
            n_paths=n_paths,
            tree=tree,
            list_length=list_length,
            path_metrics=path_metrics,
        )
    elif node_type == 1:
        (current_est, parent_pointers, path_metrics, n_paths) = _decode_rate_one(
            n_paths=n_paths,
            tree=tree,
            list_length=list_length,
            path_metrics=path_metrics,
            stage=stage,
        )
    else:
        raise RuntimeError(f"Unexpected polar node type {node_type} at stage {stage}")
    return (current_est, parent_pointers, path_metrics, n_paths)


def _advance_polar_tree_traversal(
    bit_index: int,
    np: Any,
    n_paths: int,
    current_est: Any,
    tree: _CwTree,
    pointers: Any,
    stage: int,
    subtree: int,
    parent_pointers: Any,
) -> tuple[int, int, Any]:
    """Combine completed estimates and advance to the next decodable subtree."""
    depth = _least_significant_one(bit_index + 1)
    combined = np.zeros((2**depth, n_paths), dtype=np.uint8)
    combined[: 2**stage, :] = current_est[:, :n_paths]
    while stage < depth:
        next_combined = np.zeros((2 ** (stage + 1), n_paths), dtype=np.uint8)
        for path in range(n_paths):
            next_combined[:, path] = tree.combine_h(
                stage + 1, combined[: 2**stage, path], int(parent_pointers[path])
            )
        combined[: 2 ** (stage + 1), :] = next_combined
        stage += 1
        subtree //= 2
        parent_pointers = pointers[parent_pointers, stage - 1]
    subtree += 1
    for path in range(n_paths):
        tree.update_g(path, stage, combined[:, path], int(parent_pointers[path]))
    while stage > -1:
        if tree.get_type(subtree, stage) != 3:
            break
        stage -= 1
        subtree *= 2
        for path in range(n_paths):
            tree.update_f(path, stage)
    for path in range(n_paths):
        tree.set_est(path, depth, combined[:, path])
    pointers[:n_paths, depth] = parent_pointers
    return (stage, subtree, parent_pointers)


def _decode_polar_tree_node_torch(
    tree: _CwTreeTorch,
    subtree: int,
    stage: int,
    list_length: int,
    n_paths: int,
    path_metrics: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Decode one fast-tree node while retaining the surviving path order."""
    node_type = tree.get_type(subtree, stage)
    if node_type == 0:
        (current_est, parent_pointers, path_metrics) = _decode_rate_zero_torch(
            n_paths=n_paths, tree=tree, path_metrics=path_metrics, stage=stage
        )
    elif node_type in (1, 2) and stage == 0:
        (current_est, parent_pointers, path_metrics, n_paths) = _decode_leaf_torch(
            n_paths=n_paths,
            tree=tree,
            list_length=list_length,
            path_metrics=path_metrics,
        )
    elif node_type == 1:
        (current_est, parent_pointers, path_metrics, n_paths) = _decode_rate_one_torch(
            n_paths=n_paths,
            tree=tree,
            list_length=list_length,
            path_metrics=path_metrics,
            stage=stage,
        )
    else:
        raise RuntimeError(f"Unexpected polar node type {node_type} at stage {stage}")
    return (current_est, parent_pointers, path_metrics, n_paths)


def _advance_polar_tree_traversal_torch(
    bit_index: int,
    n_paths: int,
    target: torch.device,
    current_est: torch.Tensor,
    tree: _CwTreeTorch,
    pointers: torch.Tensor,
    stage: int,
    subtree: int,
    parent_pointers: torch.Tensor,
) -> tuple[int, int, torch.Tensor]:
    """Combine completed estimates and advance to the next decodable subtree."""
    depth = _least_significant_one(bit_index + 1)
    combined = torch.zeros((2**depth, n_paths), dtype=torch.uint8, device=target)
    combined[: 2**stage] = current_est[:, :n_paths]
    while stage < depth:
        next_combined = torch.zeros(
            (2 ** (stage + 1), n_paths), dtype=torch.uint8, device=target
        )
        for path in range(n_paths):
            next_combined[:, path] = tree.combine_h(
                stage + 1, combined[: 2**stage, path], parent_pointers[path]
            )
        combined[: 2 ** (stage + 1)] = next_combined
        stage += 1
        subtree //= 2
        parent_pointers = pointers[parent_pointers, stage - 1]
    subtree += 1
    for path in range(n_paths):
        tree.update_g(path, stage, combined[:, path], parent_pointers[path])
    while stage > -1:
        if tree.get_type(subtree, stage) != 3:
            break
        stage -= 1
        subtree *= 2
        for path in range(n_paths):
            tree.update_f(path, stage)
    for path in range(n_paths):
        tree.set_est(path, depth, combined[:, path])
    pointers[:n_paths, depth] = parent_pointers
    return (stage, subtree, parent_pointers)


def polar_decoder(L: int, K: int, N: int, nCrcBits: int, LLR_cw: Any, cwTreeTypes: Any):
    """Decode one polar codeword with MATLAB-equivalent CRC-aided SCL."""

    np = _import_numpy()
    list_length = int(L)
    k_bits = int(K)
    n_bits = int(N)
    n_crc = int(nCrcBits)
    if list_length < 1:
        raise ValueError("L must be positive")
    if n_bits < 2 or n_bits & (n_bits - 1):
        raise ValueError("N must be a power of two greater than one")

    input_llrs = np.asarray(LLR_cw, dtype=np.float64).reshape(-1)
    if input_llrs.size != n_bits:
        raise ValueError(f"Expected {n_bits} codeword LLRs, got {input_llrs.size}")

    tree_types, leaf_types = _normalize_tree_types(cwTreeTypes, n_bits)
    tree = _CwTree(n_bits, list_length, tree_types)
    final_stage = n_bits.bit_length() - 1
    tree.set_llr(0, final_stage, input_llrs)

    stage = final_stage
    subtree = 0
    while stage > -1:
        stage -= 1
        tree.update_f(0, stage)
        if tree.get_type(subtree, stage) != 3:
            break

    path_metrics = np.zeros(list_length, dtype=np.float64)
    n_paths = 1
    pointers = np.zeros((list_length, final_stage), dtype=np.int64)
    bit_index = -1
    current_est = None
    parent_pointers = None

    while bit_index < n_bits - 1:
        current_est, parent_pointers, path_metrics, n_paths = _decode_polar_tree_node(
            tree=tree,
            subtree=subtree,
            stage=stage,
            list_length=list_length,
            n_paths=n_paths,
            path_metrics=path_metrics,
        )

        bit_index += 2**stage
        if bit_index == n_bits - 1:
            break

        stage, subtree, parent_pointers = _advance_polar_tree_traversal(
            bit_index=bit_index,
            np=np,
            n_paths=n_paths,
            current_est=current_est,
            tree=tree,
            pointers=pointers,
            stage=stage,
            subtree=subtree,
            parent_pointers=parent_pointers,
        )

    if current_est is None or parent_pointers is None:
        raise RuntimeError("Polar decoder did not produce a candidate")

    bit_estimates = np.zeros((n_bits, n_paths), dtype=np.uint8)
    start = n_bits - 2**stage
    for path in range(n_paths):
        bit_estimates[start:, path] = _xor_butterfly(current_est[:, path], stage)

    first_stage = stage
    for rebuild_stage in range(first_stage, final_stage):
        start = n_bits - 2 ** (rebuild_stage + 1)
        stop = start + 2**rebuild_stage
        for path in range(n_paths):
            estimate = tree.get_est(int(parent_pointers[path]), rebuild_stage)
            bit_estimates[start:stop, path] = _xor_butterfly(estimate, rebuild_stage)
        parent_pointers = pointers[parent_pointers, rebuild_stage]

    data_estimates = bit_estimates[leaf_types == 1, :]
    if data_estimates.shape[0] < k_bits:
        raise RuntimeError(
            f"Polar tree exposes {data_estimates.shape[0]} information bits, expected {k_bits}"
        )
    data_estimates = data_estimates[:k_bits, :]

    crc_errors = np.ones(n_paths, dtype=np.uint8)
    payloads = []
    for path in range(n_paths):
        payload, crc_error = CRC_decode_polar(data_estimates[:, path], str(n_crc))
        payloads.append(np.asarray(payload, dtype=np.uint8).reshape(-1))
        crc_errors[path] = crc_error

    penalized_metrics = path_metrics[:n_paths].copy()
    penalized_metrics[crc_errors != 0] = np.inf
    selected = int(np.argmin(penalized_metrics))
    return payloads[selected].reshape(-1, 1), int(crc_errors[selected])


def polar_decoder_torch(
    L: int,
    K: int,
    N: int,
    nCrcBits: int,
    LLR_cw: Any,
    cwTreeTypes: Any | None = None,
    *,
    prepared: PreparedPolarDecoderState | None = None,
    device=None,
):
    """Native Torch equivalent of the CRC-aided SCL UCI decoder."""

    list_length, k_bits, n_bits, n_crc = int(L), int(K), int(N), int(nCrcBits)
    target = (
        LLR_cw.device
        if isinstance(LLR_cw, torch.Tensor) and device is None
        else resolve_device(device)
    )
    input_llrs = torch.as_tensor(LLR_cw, dtype=torch.float64, device=target).reshape(-1)
    if input_llrs.numel() != n_bits:
        raise ValueError(f"Expected {n_bits} codeword LLRs, got {input_llrs.numel()}")
    if prepared is None:
        prepared = prepare_polar_decoder_state(cwTreeTypes, n_bits, device=target)
    elif prepared.leaf_mask.device != target:
        prepared = prepared.to(target)
    tree = _CwTreeTorch(
        n_bits=n_bits,
        list_length=list_length,
        tree_types=prepared.tree_types,
        device=target,
        dtype=input_llrs.dtype,
    )
    final_stage = n_bits.bit_length() - 1
    tree.set_llr(0, final_stage, input_llrs)
    stage, subtree = final_stage, 0
    while stage > -1:
        stage -= 1
        tree.update_f(0, stage)
        if tree.get_type(subtree, stage) != 3:
            break

    path_metrics = torch.zeros(list_length, dtype=input_llrs.dtype, device=target)
    n_paths = 1
    pointers = torch.zeros((list_length, final_stage), dtype=torch.int64, device=target)
    bit_index = -1
    current_est = None
    parent_pointers = None
    while bit_index < n_bits - 1:
        current_est, parent_pointers, path_metrics, n_paths = (
            _decode_polar_tree_node_torch(
                tree=tree,
                subtree=subtree,
                stage=stage,
                list_length=list_length,
                n_paths=n_paths,
                path_metrics=path_metrics,
            )
        )
        bit_index += 2**stage
        if bit_index == n_bits - 1:
            break
        stage, subtree, parent_pointers = _advance_polar_tree_traversal_torch(
            bit_index=bit_index,
            n_paths=n_paths,
            target=target,
            current_est=current_est,
            tree=tree,
            pointers=pointers,
            stage=stage,
            subtree=subtree,
            parent_pointers=parent_pointers,
        )

    if current_est is None or parent_pointers is None:
        raise RuntimeError("Polar decoder did not produce a candidate")
    bit_estimates = torch.zeros((n_bits, n_paths), dtype=torch.uint8, device=target)
    start = n_bits - 2**stage
    for path in range(n_paths):
        bit_estimates[start:, path] = _xor_butterfly_torch(current_est[:, path], stage)
    for rebuild_stage in range(stage, final_stage):
        start = n_bits - 2 ** (rebuild_stage + 1)
        stop = start + 2**rebuild_stage
        for path in range(n_paths):
            estimate = tree.get_est(parent_pointers[path], rebuild_stage)
            bit_estimates[start:stop, path] = _xor_butterfly_torch(
                estimate, rebuild_stage
            )
        parent_pointers = pointers[parent_pointers, rebuild_stage]
    data_estimates = bit_estimates[prepared.leaf_mask, :][:k_bits]
    payloads = []
    crc_errors = []
    for path in range(n_paths):
        payload, error = CRC_decode_polar_torch(data_estimates[:, path], str(n_crc))
        payloads.append(payload.reshape(-1))
        crc_errors.append(error)
    payload_matrix = torch.stack(payloads, dim=1)
    error_vector = torch.stack(crc_errors).to(torch.bool)
    penalized = torch.where(
        error_vector,
        torch.full_like(path_metrics[:n_paths], torch.inf),
        path_metrics[:n_paths],
    )
    selected = torch.argmin(penalized)
    return payload_matrix[:, selected].reshape(-1, 1), error_vector[selected].to(
        torch.uint8
    )


def _decode_rate_zero_torch(n_paths, tree, path_metrics, stage):
    estimates = torch.zeros(
        (2**stage, n_paths), dtype=torch.uint8, device=path_metrics.device
    )
    parents = torch.arange(n_paths, dtype=torch.int64, device=path_metrics.device)
    metrics = path_metrics.clone()
    for path in range(n_paths):
        llr = tree.get_llr(path, stage)
        metrics[path] += torch.abs(llr[llr < 0]).sum()
    return estimates, parents, metrics


def _decode_leaf_torch(n_paths, tree, list_length, path_metrics):
    child = torch.zeros(
        (n_paths, 2), dtype=path_metrics.dtype, device=path_metrics.device
    )
    for path in range(n_paths):
        llr = tree.get_llr(path, 0)[0]
        magnitude = torch.abs(llr)
        expected_one = llr < 0
        child[path, 0] = path_metrics[path] + torch.where(expected_one, magnitude, 0)
        child[path, 1] = path_metrics[path] + torch.where(expected_one, 0, magnitude)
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
        flat, parents, estimates = (
            flat[selected],
            parents[selected],
            estimates[:, selected],
        )
    return estimates, parents, _store_metrics_torch(path_metrics, flat), keep


def _decode_rate_one_torch(n_paths, tree, list_length, path_metrics, stage):
    width = 2**stage
    child = torch.zeros(
        (n_paths, 4), dtype=path_metrics.dtype, device=path_metrics.device
    )
    candidates = torch.zeros(
        (width, n_paths, 4), dtype=torch.uint8, device=path_metrics.device
    )
    for path in range(n_paths):
        llr = tree.get_llr(path, stage)
        maximum_likelihood = torch.logical_not(llr > 0).to(torch.uint8)
        order = torch.argsort(torch.abs(llr), stable=True)
        first, second = order[0], order[1]
        candidates[:, path, :] = maximum_likelihood[:, None]
        candidates[first, path, 1] ^= 1
        candidates[second, path, 2] ^= 1
        candidates[first, path, 3] ^= 1
        candidates[second, path, 3] ^= 1
        child[path, 0] = path_metrics[path]
        child[path, 1] = path_metrics[path] + torch.abs(llr[first])
        child[path, 2] = path_metrics[path] + torch.abs(llr[second])
        child[path, 3] = (
            path_metrics[path] + torch.abs(llr[first]) + torch.abs(llr[second])
        )
    flat = child.transpose(0, 1).reshape(-1)
    flat_candidates = candidates.permute(2, 1, 0).reshape(-1, width).transpose(0, 1)
    parents = torch.arange(n_paths, device=path_metrics.device).repeat(4)
    keep = min(4 * n_paths, list_length)
    if 4 * n_paths > list_length:
        selected = torch.argsort(flat, stable=True)[:keep]
        flat = flat[selected]
        flat_candidates = flat_candidates[:, selected]
        parents = torch.remainder(selected, list_length).to(torch.int64)
    return flat_candidates, parents, _store_metrics_torch(path_metrics, flat), keep


def _store_metrics_torch(storage, values):
    result = storage.clone()
    result[: values.numel()] = values
    return result


def _xor_butterfly_torch(values, stage):
    result = values.to(torch.uint8).reshape(-1).clone()
    for depth in range(stage, 0, -1):
        stride = 2 ** (depth - 1)
        blocks = result.reshape(-1, 2**depth)
        blocks[:, :stride] ^= blocks[:, stride:]
    return result


def CRC_decode_polar_torch(values, crcstr):
    widths = {"24A": 24, "24B": 24, "24C": 24, "16": 16, "11": 11, "6": 6}
    width = widths[str(crcstr)]
    bits = torch.as_tensor(values, dtype=torch.uint8).reshape(-1)
    payload, received = bits[:-width], bits[-width:]
    _attached, expected = add_CRC_torch(payload, str(crcstr), device=bits.device)
    return payload.reshape(-1, 1), torch.any(received != expected).to(torch.uint8)


def _decode_rate_zero(n_paths: int, tree: _CwTree, path_metrics: Any, stage: int):
    np = _import_numpy()
    estimates = np.zeros((2**stage, n_paths), dtype=np.uint8)
    parents = np.arange(n_paths, dtype=np.int64)
    metrics = path_metrics.copy()
    for path in range(n_paths):
        llr = tree.get_llr(path, stage)
        metrics[path] += np.sum(np.abs(llr[llr < 0]))
    return estimates, parents, metrics


def _decode_leaf(n_paths: int, tree: _CwTree, list_length: int, path_metrics: Any):
    np = _import_numpy()
    child_metrics = np.zeros((n_paths, 2), dtype=np.float64)
    for path in range(n_paths):
        llr = float(tree.get_llr(path, 0)[0])
        expected = 0 if llr >= 0 else 1
        child_metrics[path, 0] = path_metrics[path] + (abs(llr) if expected != 0 else 0)
        child_metrics[path, 1] = path_metrics[path] + (abs(llr) if expected != 1 else 0)

    flat_metrics = child_metrics.reshape(-1, order="F")
    parents = np.tile(np.arange(n_paths, dtype=np.int64), 2)
    estimates = np.concatenate(
        (np.zeros(n_paths, dtype=np.uint8), np.ones(n_paths, dtype=np.uint8))
    ).reshape(1, -1)
    keep = min(2 * n_paths, list_length)
    if 2 * n_paths > list_length:
        selected = np.argsort(flat_metrics, kind="stable")[:keep]
        flat_metrics = flat_metrics[selected]
        parents = parents[selected]
        estimates = estimates[:, selected]
    return estimates, parents, _store_metrics(path_metrics, flat_metrics), keep


def _decode_rate_one(
    n_paths: int, tree: _CwTree, list_length: int, path_metrics: Any, stage: int
):
    np = _import_numpy()
    width = 2**stage
    child_metrics = np.zeros((n_paths, 4), dtype=np.float64)
    candidates = np.zeros((width, n_paths, 4), dtype=np.uint8)

    for path in range(n_paths):
        llr = tree.get_llr(path, stage)
        maximum_likelihood = np.logical_not(llr > 0).astype(np.uint8)
        reliability_order = np.argsort(np.abs(llr), kind="stable")
        first = int(reliability_order[0])
        second = int(reliability_order[1])
        candidates[:, path, :] = maximum_likelihood[:, None]
        candidates[first, path, 1] ^= 1
        candidates[second, path, 2] ^= 1
        candidates[first, path, 3] ^= 1
        candidates[second, path, 3] ^= 1
        child_metrics[path, 0] = path_metrics[path]
        child_metrics[path, 1] = path_metrics[path] + abs(llr[first])
        child_metrics[path, 2] = path_metrics[path] + abs(llr[second])
        child_metrics[path, 3] = path_metrics[path] + abs(llr[first]) + abs(llr[second])

    flat_metrics = child_metrics.reshape(-1, order="F")
    flat_candidates = candidates.reshape((width, 4 * n_paths), order="F")
    parents = np.tile(np.arange(n_paths, dtype=np.int64), 4)
    keep = min(4 * n_paths, list_length)
    if 4 * n_paths > list_length:
        selected = np.argsort(flat_metrics, kind="stable")[:keep]
        flat_metrics = flat_metrics[selected]
        flat_candidates = flat_candidates[:, selected]
        # R1_decoder.m maps the retained column index modulo the configured
        # list length, not modulo the number of paths that entered this node.
        # The distinction is observable when n_paths < L < 4*n_paths.
        parents = np.mod(selected, list_length).astype(np.int64)
    return flat_candidates, parents, _store_metrics(path_metrics, flat_metrics), keep


def _store_metrics(storage: Any, values: Any):
    result = storage.copy()
    result[: len(values)] = values
    return result


def _normalize_tree_types(types: Any, n_bits: int):
    np = _import_numpy()
    values = np.asarray(types, dtype=np.uint8).reshape(-1)
    if values.size == n_bits:
        leaf_types = values.copy()
        tree_types = _tree_types_from_leaves(leaf_types)
        return tree_types, leaf_types
    if values.size != 2 * n_bits - 2:
        raise ValueError(
            f"Expected {n_bits} leaf types or {2 * n_bits - 2} tree types, got {values.size}"
        )
    leaf_offset = n_bits - 2
    return values.copy(), values[leaf_offset : leaf_offset + n_bits].copy()


def _tree_types_from_leaves(leaf_types: Any):
    np = _import_numpy()
    leaves = np.asarray(leaf_types, dtype=np.uint8).reshape(-1)
    n_bits = leaves.size
    log_n = n_bits.bit_length() - 1
    tree_types = np.zeros(2 * n_bits - 2, dtype=np.uint8)

    def type_offset(stage: int) -> int:
        exponent = log_n - 1 - stage
        return 2 ** (exponent + 1) - 2

    tree_types[type_offset(0) : type_offset(0) + n_bits] = leaves
    for stage in range(1, log_n):
        previous = type_offset(stage - 1)
        current = type_offset(stage)
        count = 2 ** (log_n - stage)
        for subtree in range(count):
            upper = tree_types[previous + 2 * subtree]
            lower = tree_types[previous + 2 * subtree + 1]
            if upper == 0 and lower == 0:
                tree_types[current + subtree] = 0
            elif upper == 1 and lower == 1:
                tree_types[current + subtree] = 1
            else:
                tree_types[current + subtree] = 3
    return tree_types


def _least_significant_one(value: int) -> int:
    return (int(value) & -int(value)).bit_length() - 1


def _xor_butterfly(values: Any, stage: int):
    np = _import_numpy()
    result = np.asarray(values, dtype=np.uint8).reshape(-1).copy()
    for depth in range(stage, 0, -1):
        stride = 2 ** (depth - 1)
        for index in range(result.size):
            if index % (2**depth) < stride:
                result[index] ^= result[index + stride]
    return result


def _as_int_bits(values: Any):
    np = _import_numpy()
    return np.asarray(values, dtype=np.int16)


def CRC_decode_polar(Y: Any, crcstr: str):
    np = _import_numpy()
    Y = np.asarray(Y, dtype=np.uint8).reshape(-1)
    ncrc = {"24A": 24, "24B": 24, "24C": 24, "16": 16, "11": 11, "6": 6}[str(crcstr)]
    crc1 = Y[-ncrc:]
    X = Y[:-ncrc]
    _with_crc, crc2 = add_CRC(X, str(crcstr))
    crc2 = np.asarray(crc2, dtype=np.uint8).reshape(-1)
    error = int(np.sum(np.abs(crc1.astype(np.int16) - crc2.astype(np.int16))) > 0)
    return X.reshape(-1, 1), error


def _sc_decode(llr: Any, info_mask: Any):
    """Retain the SC helper used independently by the PDCCH/PBCH decoders."""

    np = _import_numpy()
    llr = np.asarray(llr, dtype=np.float64).reshape(-1)
    info_mask = np.asarray(info_mask, dtype=bool).reshape(-1)
    if llr.size == 1:
        bit = np.uint8(1 if (info_mask[0] and llr[0] < 0) else 0)
        return np.asarray([bit], dtype=np.uint8), np.asarray([bit], dtype=np.uint8)
    half = llr.size // 2
    left_llr = _sc_f(llr[:half], llr[half:])
    left_u, left_beta = _sc_decode(left_llr, info_mask[:half])
    right_llr = _sc_g(llr[:half], llr[half:], left_beta)
    right_u, right_beta = _sc_decode(right_llr, info_mask[half:])
    beta = np.concatenate((np.bitwise_xor(left_beta, right_beta), right_beta)).astype(
        np.uint8
    )
    return np.concatenate((left_u, right_u)).astype(np.uint8), beta


def _sc_f(upper: Any, lower: Any):
    np = _import_numpy()
    return np.sign(upper) * np.sign(lower) * np.minimum(np.abs(upper), np.abs(lower))


def _sc_g(upper: Any, lower: Any, upper_estimate: Any):
    return lower + (1 - 2 * _as_int_bits(upper_estimate)) * upper


def _import_numpy() -> Any:
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install numpy to run UCI polar decoding") from exc
    return np
