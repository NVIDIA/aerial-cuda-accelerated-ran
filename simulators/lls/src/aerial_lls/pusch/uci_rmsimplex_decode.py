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

"""Small-payload UCI decode helpers used by PUSCH RX."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import torch

from aerial_lls.fec.polar.uci_reference.uciSegPolarDecode import (
    PreparedUciPolarState,
    prepare_uci_polar_state,
    uciSegPolarDecode,
    uciSegPolarDecode_torch,
)
from aerial_lls.fec.simplex import FecRmObj
from aerial_lls.fec.simplex import G as RM_GENERATOR
from aerial_lls.fec.simplex_reference.simplexDecode import simplexDecode
from aerial_lls.runtime.device_constants import device_resource
from aerial_lls.runtime.numerical_policy import active_dtype_policy, resolve_device


@dataclass(frozen=True)
class PreparedUciDecoderState:
    payloads: torch.Tensor | None
    signs: torch.Tensor | None
    polar: PreparedUciPolarState | None
    K: int
    E: int
    Qm: int
    list_length: int

    def to(self, device):
        target = torch.device(device)
        return PreparedUciDecoderState(
            payloads=None if self.payloads is None else self.payloads.to(target),
            signs=None if self.signs is None else self.signs.to(target),
            polar=None if self.polar is None else self.polar.to(target),
            K=self.K,
            E=self.E,
            Qm=self.Qm,
            list_length=self.list_length,
        )


def prepare_uci_decoder_state(K, E, Qm, listLength=8, *, device=None):
    return _prepare_uci_decoder_state_cached(
        k_bits=int(K),
        encoded=int(E),
        qam=int(Qm),
        listLength=int(listLength),
        device_key=str(resolve_device(device)),
        dtype_key=str(active_dtype_policy().real),
    )


def _prepare_uci_decoder_state_cached(
    k_bits, encoded, qam, listLength, device_key, dtype_key
):
    key = (k_bits, encoded, qam, listLength, device_key, dtype_key)
    return device_resource(
        "pusch:uci-decoder-state",
        key,
        lambda: _build_uci_decoder_state(*key),
        family="pusch",
        kind="device-plan",
    )


def _build_uci_decoder_state(k_bits, encoded, qam, listLength, device_key, dtype_key):
    np = _import_numpy()
    target = torch.device(device_key)
    real_dtype = getattr(torch, dtype_key.removeprefix("torch."))
    if k_bits <= 0 or encoded <= 0 or k_bits <= 2:
        return PreparedUciDecoderState(
            payloads=None,
            signs=None,
            polar=None,
            K=k_bits,
            E=encoded,
            Qm=qam,
            list_length=listLength,
        )
    if k_bits <= 11:
        values = np.arange(1 << k_bits, dtype=np.uint32)
        shifts = np.arange(k_bits - 1, -1, -1, dtype=np.uint32)
        payloads = ((values[:, None] >> shifts[None, :]) & 1).astype(np.uint8)
        # FecRmObj repeats its 32-bit RM basis for E > 32.  Construct every
        # candidate codeword in one matrix operation instead of invoking the
        # scalar encoder 2**K times.  Row order remains the binary payload
        # order used by the maximum-likelihood decoder.
        generator = np.asarray(RM_GENERATOR, dtype=np.uint8)[:, :k_bits]
        base_codewords = (payloads @ generator.T) & 1
        codewords = base_codewords[:, np.arange(encoded) % 32]
        return PreparedUciDecoderState(
            payloads=torch.as_tensor(payloads, dtype=torch.uint8, device=target),
            signs=torch.as_tensor(
                1.0 - 2.0 * codewords, dtype=real_dtype, device=target
            ),
            polar=None,
            K=k_bits,
            E=encoded,
            Qm=qam,
            list_length=listLength,
        )
    if k_bits <= 16 and listLength > 1:
        generator = np.asarray(_small_polar_generator(k_bits, encoded), dtype=np.uint8)
        values = np.arange(1 << k_bits, dtype=np.uint32)
        shifts = np.arange(k_bits - 1, -1, -1, dtype=np.uint32)
        payloads = ((values[:, None] >> shifts[None, :]) & 1).astype(np.uint8)
        codewords = (payloads @ generator) & 1
        return PreparedUciDecoderState(
            payloads=torch.as_tensor(payloads, dtype=torch.uint8, device=target),
            signs=torch.as_tensor(
                1.0 - 2.0 * codewords, dtype=real_dtype, device=target
            ),
            polar=None,
            K=k_bits,
            E=encoded,
            Qm=qam,
            list_length=listLength,
        )
    return PreparedUciDecoderState(
        payloads=None,
        signs=None,
        polar=prepare_uci_polar_state(k_bits, encoded, device=target),
        K=k_bits,
        E=encoded,
        Qm=qam,
        list_length=listLength,
    )


def uci_rmsimplex_decode(inLLRs: Any, K: int, E: int, Qm: int, listLength: int = 8):
    np = _import_numpy()
    K = int(K)
    E = int(E)
    Qm = int(Qm)
    inLLRs = np.asarray(inLLRs, dtype=np.float64).reshape(-1)
    if K <= 0 or E <= 0:
        return np.zeros((0, 1), dtype=np.uint8), 0.0
    if K <= 2:
        bits, confLevel = simplexDecode(inLLRs=inLLRs, K=K, E=E, Qm=Qm)
        return np.asarray(bits, dtype=np.uint8).reshape(-1, 1), float(confLevel)
    if K <= 11:
        best_bits = np.zeros(K, dtype=np.uint8)
        best_metric = -np.inf
        second_metric = -np.inf
        fecEnc = FecRmObj(1, E, K)
        for val in range(1 << K):
            bits = np.asarray(
                [(val >> bit) & 1 for bit in range(K - 1, -1, -1)], dtype=np.uint8
            )
            cw = np.asarray(fecEnc(bits.reshape(-1, 1)), dtype=np.float64).reshape(-1)
            metric = float(np.sum(inLLRs * (1 - 2 * cw)))
            if metric > best_metric:
                second_metric = best_metric
                best_metric = metric
                best_bits = bits
            elif metric > second_metric:
                second_metric = metric
        confLevel = (
            best_metric - second_metric if np.isfinite(second_metric) else best_metric
        )
        return best_bits.reshape(-1, 1), float(confLevel)
    if K <= 16 and int(listLength) > 1:
        return _maximum_likelihood_small_polar(inLLRs, K, E), 1.0
    bits, crcErrorFlag, _interBuffers = uciSegPolarDecode(
        A_seg=K, E_seg=E, listLength=int(listLength), uciSegLLRs=inLLRs
    )
    return np.asarray(bits, dtype=np.uint8).reshape(-1, 1), float(1 - int(crcErrorFlag))


def uci_rmsimplex_decode_torch(
    inLLRs: Any,
    K: int,
    E: int,
    Qm: int,
    listLength: int = 8,
    *,
    prepared: PreparedUciDecoderState | None = None,
    device=None,
):
    target = (
        inLLRs.device
        if isinstance(inLLRs, torch.Tensor) and device is None
        else resolve_device(device)
    )
    k_bits, encoded, qam = int(K), int(E), int(Qm)
    llrs = torch.as_tensor(
        inLLRs, dtype=active_dtype_policy().real, device=target
    ).reshape(-1)
    if k_bits <= 0 or encoded <= 0:
        return torch.zeros((0, 1), dtype=torch.uint8, device=target), torch.zeros(
            (), dtype=llrs.dtype, device=target
        )
    if llrs.numel() != encoded:
        raise ValueError(f"Expected {encoded} UCI LLRs, got {llrs.numel()}")
    if k_bits <= 2:
        return _simplex_decode_torch(llrs=llrs, K=k_bits, E=encoded, Qm=qam)
    if prepared is None:
        prepared = prepare_uci_decoder_state(
            K=k_bits, E=encoded, Qm=qam, listLength=listLength, device=target
        )
    elif (prepared.signs is not None and prepared.signs.device != target) or (
        prepared.polar is not None and prepared.polar.source.device != target
    ):
        prepared = prepared.to(target)
    if prepared.signs is not None:
        metrics = prepared.signs.to(llrs.dtype) @ llrs
        order = torch.argsort(metrics, descending=True, stable=True)
        best = order[0]
        if k_bits > 11:
            confidence = torch.ones((), dtype=llrs.dtype, device=target)
        else:
            confidence = (
                metrics[best] - metrics[order[1]]
                if order.numel() > 1
                else metrics[best]
            )
        return prepared.payloads[best].reshape(-1, 1), confidence
    bits, crc_error, _buffers = uciSegPolarDecode_torch(
        A_seg=k_bits,
        E_seg=encoded,
        listLength=listLength,
        uciSegLLRs=llrs,
        prepared=prepared.polar,
    )
    return bits, 1.0 - crc_error.to(llrs.dtype)


def _simplex_decode_torch(llrs, K, E, Qm):
    if K == 1:
        indices = torch.arange(E, device=llrs.device)
        mask = torch.ones(E, dtype=torch.bool, device=llrs.device)
        if Qm > 2:
            position = torch.remainder(indices + 1, Qm)
            mask = (position == 1) | (position == 2)
        selected = llrs[mask]
        total = selected.square().sum()
        count = selected.numel()
        summed = selected.sum()
        bit = (summed < 0).to(torch.uint8).reshape(1, 1)
        confidence = torch.where(
            total > 0,
            (torch.abs(summed) / count) / torch.sqrt(total / count),
            torch.zeros((), dtype=llrs.dtype, device=llrs.device),
        )
        return bit, confidence
    if Qm == 1:
        positions = torch.remainder(torch.arange(E, device=llrs.device) + 1, 3)
        sums = torch.stack(
            (
                llrs[positions == 1].sum(),
                llrs[positions == 2].sum(),
                llrs[positions == 0].sum(),
            )
        )
        selected = llrs
    else:
        pairs = llrs[: (E // Qm) * Qm].reshape(-1, Qm)[:, :2]
        groups = torch.remainder(torch.arange(pairs.shape[0], device=llrs.device), 3)
        sums = torch.stack(
            (
                pairs[groups == 0, 0].sum() + pairs[groups == 1, 1].sum(),
                pairs[groups == 0, 1].sum() + pairs[groups == 2, 0].sum(),
                pairs[groups == 1, 0].sum() + pairs[groups == 2, 1].sum(),
            )
        )
        selected = pairs.reshape(-1)
    codewords = torch.tensor(
        ((0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0)),
        dtype=llrs.dtype,
        device=llrs.device,
    )
    costs = codewords @ sums
    choice = torch.argmin(costs)
    bits = codewords[choice, :2].to(torch.uint8).reshape(-1, 1)
    count = selected.numel()
    total = selected.square().sum()
    confidence = torch.where(
        total > 0,
        (torch.max(costs) - costs[choice]) / count / torch.sqrt(total / count) * 1.5,
        torch.zeros((), dtype=llrs.dtype, device=llrs.device),
    )
    return bits, confidence


def _maximum_likelihood_small_polar(in_llrs, payload_size, encoded_size):
    """Exact small-payload equivalent of MATLAB's CA-SCL selection."""
    np = _import_numpy()
    generator = np.asarray(
        _small_polar_generator(int(payload_size), int(encoded_size)), dtype=np.uint8
    )
    values = np.arange(1 << int(payload_size), dtype=np.uint32)
    shifts = np.arange(int(payload_size) - 1, -1, -1, dtype=np.uint32)
    payloads = ((values[:, None] >> shifts[None, :]) & 1).astype(np.uint8)
    codewords = (payloads @ generator) & 1
    metrics = (1.0 - 2.0 * codewords.astype(np.float64)) @ np.asarray(
        in_llrs, dtype=np.float64
    ).reshape(-1)
    return payloads[int(np.argmax(metrics))].reshape(-1, 1)


@lru_cache(maxsize=32)
def _small_polar_generator(payload_size, encoded_size):
    np = _import_numpy()
    from aerial_lls.fec.polar.uci_reference.uciSegPolarEncode import uciSegPolarEncode

    generator = np.zeros((payload_size, encoded_size), dtype=np.uint8)
    for bit_index in range(payload_size):
        basis = np.zeros((payload_size, 1), dtype=np.uint8)
        basis[bit_index, 0] = 1
        generator[bit_index, :] = np.asarray(
            uciSegPolarEncode(payload_size, encoded_size, basis), dtype=np.uint8
        ).reshape(-1)
    return tuple(tuple(int(value) for value in row) for row in generator)


def _import_numpy() -> Any:
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Install numpy to run PUSCH UCI small-payload decode"
        ) from exc
    return np
