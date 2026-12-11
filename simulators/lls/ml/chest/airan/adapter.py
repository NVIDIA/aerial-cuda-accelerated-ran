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

"""Bind the ML channel estimator to the lls channel-estimation interface."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import torch

from aerial_lls.pusch.config import PuschCaseConfig

from .bundle import (
    ENGINES,
    QAT_SPEC,
    EngineUnavailable,
    ModelBundle,
    cuda_unavailable_reason,
    read_bundle,
)
from .estimator import MlChannelEstimator, routing_rejections


class MlChestDeviceFallbackWarning(RuntimeWarning):
    """A DMRS position falls back to MMSE because no CUDA device is available."""


class MlChestBackendFallbackWarning(RuntimeWarning):
    """The requested backend cannot run here; the ``qat_spec`` backend is used."""


@dataclass(frozen=True, slots=True)
class BackendRecord:
    """Estimator outcome: model backend, ``"mmse"``, or ``"builtin:<selector>"``."""

    requested: str
    used: str
    reason: str | None = None
    detail: str | None = None


class EstimatorModel:
    """Caller-owned ML channel estimator exposing plain bound callables.

    Pass :meth:`estimate` as the channel estimator. Positions outside the
    model's routing rules return None to use the case's built-in estimator.
    Without a CUDA device every position uses its configured built-in,
    which raises unless ``allow_mmse_fallback`` is set.  An
    ``mxkn`` backend that cannot be built here (no nvcc, or a failed build)
    runs ``qat_spec`` with a warning, or raises when ``strict`` is set.
    """

    def __init__(
        self,
        model: str | Path | None = None,
        *,
        backend: str = QAT_SPEC,
        device: str | torch.device = "cuda:0",
        strict: bool = False,
        allow_mmse_fallback: bool = False,
    ) -> None:
        if backend not in ENGINES:
            raise ValueError(
                f"unknown ML channel-estimator backend {backend!r}; use {ENGINES}"
            )
        self.bundle: ModelBundle = read_bundle(model)
        self.backend = backend
        self.device = torch.device(device)
        self.strict = bool(strict)
        self.allow_mmse_fallback = bool(allow_mmse_fallback)
        self.records: list[BackendRecord] = []
        self._estimator: MlChannelEstimator | None = None
        self._fallback_reason: str | None = None

    def _prepare(self) -> None:
        if self._estimator is None:
            try:
                self._estimator = MlChannelEstimator(
                    self.bundle, device=self.device, backend=self.backend
                )
            except EngineUnavailable as error:
                if self.strict:
                    raise
                self._fallback_reason = str(error)
                warnings.warn(
                    f"ML channel estimator {self.bundle.name}: backend {self.backend} "
                    f"is unavailable, using {QAT_SPEC}: {error}",
                    MlChestBackendFallbackWarning,
                    stacklevel=3,
                )
                self._estimator = MlChannelEstimator(
                    self.bundle, device=self.device, backend=QAT_SPEC
                )
        estimator = self._estimator
        if estimator.backend != self.backend:
            self.records.append(
                BackendRecord(self.backend, estimator.backend, self._fallback_reason)
            )
        elif estimator.backend == QAT_SPEC:
            self.records.append(BackendRecord(self.backend, QAT_SPEC))
        else:
            network = estimator.network
            self.records.append(
                BackendRecord(
                    self.backend,
                    estimator.backend,
                    detail=f"sm_{network.arch}, bit-exact expected: "
                    f"{network.bit_exact_expected}",
                )
            )

    def estimate(
        self, ls_pilots: torch.Tensor, *, config: PuschCaseConfig
    ) -> torch.Tensor | None:
        """Return the ``[n_rx, n_layers, n_subcarriers]`` estimate of one DMRS position.

        Args:
            ls_pilots: Read-only complex LS pilots ``[6 * n_prb, n_layers, n_rx]``.
            config: Resolved case scoped to that DMRS position.

        Returns:
            Physical-scale channel estimate on the pilots' device and dtype,
            or None to use the configured built-in estimator.

        Raises:
            RuntimeError: No CUDA device is available and built-in fallback is not allowed.
            EngineUnavailable: The requested backend cannot run and strict is set.
        """
        reasons = routing_rejections(
            config,
            self.bundle,
            device=ls_pilots.device,
            dmrs_occasions=max(
                len(config.dmrs.symbols),
                config.allocation.symbol_count - len(config.allocation.data_symbols),
            )
            // config.dmrs.max_length,
        )
        if reasons:
            no_cuda = cuda_unavailable_reason(ls_pilots.device) is not None
            selector = config.receiver.channel_estimator
            used = "mmse" if selector in (0, 1) else f"builtin:{selector}"
            label = "MMSE" if used == "mmse" else f"built-in selector {selector}"
            message = (
                f"ML channel estimator {self.bundle.name} falls back to {label}: "
                + ", ".join(reasons)
            )
            if no_cuda and not self.allow_mmse_fallback:
                raise RuntimeError(
                    f"{message}; set allow_mmse_fallback=True to permit the built-in fallback"
                )
            self.records.append(BackendRecord(self.backend, used, ", ".join(reasons)))
            warnings.warn(
                message,
                MlChestDeviceFallbackWarning if no_cuda else RuntimeWarning,
                stacklevel=2,
            )
            return None
        self._prepare()
        assert self._estimator is not None
        estimate = self._estimator.run(
            ls_pilots,
            ports=tuple(port - 1 for port in config.dmrs.port_indices),
            start_prb_one_based=config.allocation.start_prb_one_based,
            n_subcarriers=config.carrier.subcarriers,
        )
        return estimate.to(ls_pilots.device)

    @property
    def used_backend(self) -> str:
        """Model backends, or configured built-in outcomes when no model ran."""
        used = {record.used for record in self.records}
        return ",".join(sorted((used & set(ENGINES)) or used)) or "mmse"


__all__ = [
    "BackendRecord",
    "EstimatorModel",
    "MlChestBackendFallbackWarning",
    "MlChestDeviceFallbackWarning",
]
