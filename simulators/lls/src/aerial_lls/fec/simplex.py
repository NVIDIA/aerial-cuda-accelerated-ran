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

"""Translation of the Reed-Muller encoder/decoder in ``pucch/FecRmObj.m``."""

from __future__ import annotations

import torch

G = [
    [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1],
    [1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1],
    [1, 0, 0, 1, 0, 0, 1, 0, 1, 1, 1],
    [1, 0, 1, 1, 0, 0, 0, 0, 1, 0, 1],
    [1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1],
    [1, 1, 0, 0, 1, 0, 1, 1, 1, 0, 1],
    [1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1],
    [1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 1],
    [1, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1],
    [1, 0, 1, 1, 1, 0, 1, 0, 0, 1, 1],
    [1, 0, 1, 0, 0, 1, 1, 1, 0, 1, 1],
    [1, 1, 1, 0, 0, 1, 1, 0, 1, 0, 1],
    [1, 0, 0, 1, 0, 1, 0, 1, 1, 1, 1],
    [1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1],
    [1, 0, 0, 0, 1, 1, 0, 1, 0, 0, 1],
    [1, 1, 0, 0, 1, 1, 1, 1, 0, 1, 1],
    [1, 1, 1, 0, 1, 1, 1, 0, 0, 1, 0],
    [1, 0, 0, 1, 1, 1, 0, 0, 1, 0, 0],
    [1, 1, 0, 1, 1, 1, 1, 1, 0, 0, 0],
    [1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0],
    [1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1],
    [1, 1, 0, 1, 0, 0, 0, 0, 0, 1, 1],
    [1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 1],
    [1, 1, 1, 0, 1, 0, 0, 0, 1, 1, 1],
    [1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 0],
    [1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 1],
    [1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0],
    [1, 1, 1, 1, 0, 1, 0, 1, 1, 1, 0],
    [1, 0, 1, 0, 1, 1, 1, 0, 1, 0, 0],
    [1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
]


class FecRmObj:
    def __init__(self, encoderMode, E, K) -> None:
        self.encoderMode = bool(encoderMode)
        self.E = int(E)
        self.K = int(K)
        self.N = 32
        self._generator = None
        self._codewords = None

    def __call__(self, x):
        if self.encoderMode:
            return self.encode(x)
        return self.decode(x)

    def _setup(self) -> None:
        """Mirror ``setupImpl`` and build all length-M codewords once."""
        np = _import_numpy()
        if not 0 <= self.K <= 11:
            raise ValueError("K must be between 0 and 11")
        if self.E <= 0:
            raise ValueError("E must be positive")

        length = min(self.E, self.N)
        self._generator = np.asarray(G, dtype=np.int16)[:length, : self.K]
        values = np.arange(1 << self.K, dtype=np.uint16)
        shifts = np.arange(self.K - 1, -1, -1, dtype=np.uint16)
        messages = ((values[:, np.newaxis] >> shifts) & 1).astype(np.int16)
        self._codewords = np.mod(messages @ self._generator.T, 2).astype(np.int16)

    def encode(self, x):
        if isinstance(x, torch.Tensor):
            source = x.to(torch.int16).reshape(-1, 1)
            if source.shape[0] != self.K:
                raise ValueError(
                    f"Expected {self.K} information bits, got {source.shape[0]}"
                )
            generator = torch.as_tensor(G, dtype=torch.int16, device=source.device)[
                : min(self.E, self.N), : self.K
            ]
            base = torch.remainder(
                torch.sum(generator[:, :, None] * source[None, :, :], dim=1), 2
            ).to(torch.int16)
            if self.E <= 32:
                return base
            return base[torch.arange(self.E, device=source.device) % 32]
        np = _import_numpy()
        x = np.asarray(x, dtype=np.int16).reshape(-1, 1)
        if x.shape[0] != self.K:
            raise ValueError(f"Expected {self.K} information bits, got {x.shape[0]}")
        if self._generator is None:
            self._setup()
        G_mat = self._generator
        if self.E <= 32:
            return np.mod(G_mat @ x, 2).astype(np.int16)

        y = np.zeros((self.E, 1), dtype=np.int16)
        y[:32, :] = np.mod(G_mat @ x, 2)
        for bitIdx in range(32, self.E):
            IdxTemp = bitIdx % 32
            y[bitIdx, 0] = y[IdxTemp, 0]
        return y

    def _decode_torch_llrs(
        self, llrs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode Torch Reed–Muller LLRs with the existing rate matching and DTX metric."""
        received = llrs.reshape(-1)
        if received.numel() != self.E:
            raise ValueError(f"Expected {self.E} LLRs, got {received.numel()}")
        if self._codewords is None:
            self._setup()
        codewords = torch.as_tensor(
            self._codewords, dtype=received.dtype, device=received.device
        )
        dtx_mode = bool(_sim_ctrl().alg.dtxModePf2)
        codewords = 1 - 2 * codewords if dtx_mode else codewords
        if self.E <= self.N:
            metrics = codewords @ received
        else:
            derate = torch.zeros(self.N, dtype=received.dtype, device=received.device)
            derate.index_add_(
                0, torch.arange(self.E, device=received.device) % self.N, received
            )
            metrics = codewords @ derate
        message_index = torch.argmax(metrics) if dtx_mode else torch.argmin(metrics)
        shifts = torch.arange(self.K - 1, -1, -1, device=received.device)
        bits = (
            torch.bitwise_and(torch.bitwise_right_shift(message_index, shifts), 1)
            .to(torch.uint8)
            .reshape(-1, 1)
        )
        confidence = (
            (metrics[message_index] / self.E).square()
            / torch.mean(torch.abs(received).square())
            if dtx_mode
            else torch.ones((), dtype=received.dtype, device=received.device)
        )
        return (bits, confidence)

    def decode(self, r):
        """Maximum-likelihood decode LLRs and return ``(bits, confidence)``."""
        if isinstance(r, torch.Tensor):
            return self._decode_torch_llrs(r)
        np = _import_numpy()
        received = np.asarray(r).reshape(-1)
        if received.size != self.E:
            raise ValueError(f"Expected {self.E} LLRs, got {received.size}")
        if self._codewords is None:
            self._setup()

        dtx_mode = bool(_sim_ctrl().alg.dtxModePf2)
        codewords = 1 - 2 * self._codewords if dtx_mode else self._codewords
        if self.E <= self.N:
            metrics = codewords @ received
        else:
            derate_matched = received[: self.N].copy()
            for bit_index in range(self.N, self.E):
                derate_matched[bit_index % self.N] += received[bit_index]
            metrics = codewords @ derate_matched

        if dtx_mode:
            message_index = int(np.argmax(metrics))
            maximum = metrics[message_index]
            confidence = np.divide(
                np.square(maximum / self.E),
                np.mean(np.square(np.abs(received))),
            )
        else:
            message_index = int(np.argmin(metrics))
            confidence = 1.0

        bits = np.asarray(
            [int(bit) for bit in format(message_index, f"0{self.K}b")],
            dtype=np.uint8,
        ).reshape(-1, 1)
        return bits, float(confidence)

    def reset(self):
        """Match the intentionally empty MATLAB ``resetImpl`` method."""


def _sim_ctrl():
    from aerial_lls.runtime.configuration_context import SimCtrl

    if SimCtrl is None:
        raise RuntimeError("Global SimCtrl has not been initialized")
    return SimCtrl


def _import_numpy():
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install numpy to run native RM encoding/decoding") from exc
    return np
