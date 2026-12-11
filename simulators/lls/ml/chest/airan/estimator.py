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

"""ML replacement for the PUSCH MMSE filtering stage.

The wrapper consumes the per-layer least-squares pilots produced by
:class:`aerial_lls.pusch.channel_estimator.PuschChannelEstimator` (after DMRS
descrambling, time-domain OCC and the port's frequency-domain OCC sign) and
returns an estimate with the same layout and scale as the MMSE filter.  Pre-
and post-processing use the single-symbol tensor contract (version 5):
one sample per layer and DMRS position with all receive antennas
jointly, the smallest plan whose routing ceiling covers the allocation, the
band at the plan window's centred offset rounded down to a whole PRB with
type-aware CDM edge-pair / SIMO-FDM replicate padding, a 1/sqrt(2) input
scale and RMS normalization over the whole padded window, an inclusive key
mask that excludes the band's edge rows, and a x2 Catmull-Rom midpoint
upsample onto the port's comb with the stencil clamped to the band.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from .bundle import (
    MXKN,
    QAT_SPEC,
    InputContract,
    ModelBundle,
    Plan,
    cuda_unavailable_reason,
    load_network,
    read_bundle,
    vendor_module,
)

if TYPE_CHECKING:
    from aerial_lls.pusch.config import PuschCaseConfig

from .padding import cdm_layers, source_rows

PILOTS_PER_PRB = 6


def select_plan(contract: InputContract, n_prb: int) -> Plan | None:
    """Smallest plan whose routing ceiling covers ``n_prb``; ``None`` if none does."""

    for plan in contract.plans:
        if n_prb <= plan.routing_max_prb:
            return plan
    return None


def routing_rejections(
    config: PuschCaseConfig,
    bundle: ModelBundle,
    *,
    device: torch.device | str | None = None,
    dmrs_occasions: int | None = None,
) -> tuple[str, ...]:
    """Reasons ``config`` must use the configured built-in; empty when the model applies.

    ``device`` is the device the estimate would run on; the backend is
    CUDA-only, so any other device is a fallback reason.  ``None`` skips the
    device check.  ``dmrs_occasions`` is the UE group's DMRS position count
    in the slot; ``None`` counts the positions of ``config.dmrs.symbols``.
    """

    rules = bundle.routing
    reasons = []
    if config.allocation.layers > rules.max_layers:
        reasons.append(f"layers {config.allocation.layers} > {rules.max_layers}")
    if config.channel.output_antennas not in rules.rx_antennas:
        reasons.append(f"rx antennas {config.channel.output_antennas}")
    occasions = (
        len(config.dmrs.symbols) // config.dmrs.max_length
        if dmrs_occasions is None
        else dmrs_occasions
    )
    if occasions > rules.max_dmrs_occasions:
        reasons.append(f"DMRS occasions {occasions} > {rules.max_dmrs_occasions}")
    if config.dmrs.max_length not in rules.max_length:
        reasons.append(f"DMRS maxLength {config.dmrs.max_length}")
    if config.dmrs.configuration_type not in rules.configuration_type:
        reasons.append(f"DMRS configuration type {config.dmrs.configuration_type}")
    n_prb = config.allocation.rb_size
    if not rules.min_prb <= n_prb <= rules.max_prb or (
        select_plan(bundle.input, n_prb) is None
    ):
        reasons.append(f"{n_prb} PRBs")
    if config.transform_precoding and not rules.transform_precoding:
        reasons.append("transform precoding")
    if config.per_prg_channel_estimation_enabled and not rules.per_prg:
        reasons.append("per-PRG channel estimation")
    if device is not None:
        reason = cuda_unavailable_reason(device)
        if reason is not None:
            reasons.append(reason)
    return tuple(reasons)


def window_start(frequency_extent: int, n_pilots: int) -> int:
    """First plan-window row of the band: the centred offset rounded down to a whole PRB.

    Whole-PRB alignment keeps the even/odd CDM pilot phase for odd PRB counts;
    any padding remainder goes on the right.
    """

    return (frequency_extent - n_pilots) // (2 * PILOTS_PER_PRB) * PILOTS_PER_PRB


def key_bounds(
    contract: InputContract, frequency_extent: int, n_pilots: int
) -> tuple[int, int]:
    """Inclusive valid key rows ``(vlo, vhi)``; ``(F, -1)`` is the empty mask."""

    if n_pilots <= contract.empty_mask_max_pilots:
        return frequency_extent, -1
    start = window_start(frequency_extent, n_pilots)
    return start + 1, start + n_pilots - 2


@dataclass(frozen=True, slots=True)
class NetworkInput:
    """One DMRS position's model input in the cuPHY contract layout.

    ``x`` is FP16 ``[B][F][8]`` (Re rx0..3, Im rx0..3), ``vlo``/``vhi`` the
    inclusive int64 ``[B]`` key bounds, ``norm`` the FP32 ``[B]`` RMS factor
    and ``start`` the band's first window row; one sample per layer.
    """

    x: torch.Tensor
    vlo: torch.Tensor
    vhi: torch.Tensor
    norm: torch.Tensor
    start: int
    plan: Plan


def network_input(
    pilots: torch.Tensor,
    contract: InputContract,
    *,
    ports: tuple[int, ...] | None = None,
) -> NetworkInput:
    """Map LS pilots onto the model window; omitted ports select SIMO/FDM padding."""

    n_pilots, n_layers, n_rx = pilots.shape
    if n_rx != contract.rx_antennas:
        raise ValueError(
            f"model expects {contract.rx_antennas} rx antennas, got {n_rx}"
        )
    if n_pilots == 0 or n_pilots % PILOTS_PER_PRB:
        raise ValueError(f"{n_pilots} pilots are not a whole number of PRBs")
    plan = select_plan(contract, n_pilots // PILOTS_PER_PRB)
    if plan is None:
        raise ValueError(f"no plan covers {n_pilots // PILOTS_PER_PRB} PRBs")
    extent = plan.frequency_extent
    start = window_start(extent, n_pilots)
    values = torch.view_as_real(pilots.to(torch.complex64)).permute(1, 0, 2, 3)
    signal = torch.cat((values[..., 0], values[..., 1]), dim=-1)
    if ports is not None and len(ports) != n_layers:
        raise ValueError("one DMRS port per layer is required")
    cdm = (
        torch.zeros(n_layers, dtype=torch.bool, device=pilots.device)
        if ports is None
        else cdm_layers(ports, pilots.device)
    )
    rows = source_rows(n_pilots, start, extent, cdm, contract.padding)
    padded = signal[torch.arange(n_layers, device=pilots.device)[:, None], rows]
    scale = torch.tensor(contract.input_scale, dtype=torch.float32)
    z = padded * scale
    norm = torch.sqrt(z.square().sum(dim=(1, 2)) / (n_rx * extent))
    inverse = 1 / (norm + contract.normalization_eps)
    x = (padded * (scale * inverse)[:, None, None]).to(torch.float16)
    vlo, vhi = key_bounds(contract, extent, n_pilots)
    return NetworkInput(
        x=x,
        vlo=torch.full((n_layers,), vlo, dtype=torch.int64, device=pilots.device),
        vhi=torch.full((n_layers,), vhi, dtype=torch.int64, device=pilots.device),
        norm=norm,
        start=start,
        plan=plan,
    )


def restore_output(
    output: torch.Tensor,
    norm: torch.Tensor,
    *,
    start: int,
    n_pilots: int,
) -> torch.Tensor:
    """Crop FP16 ``[B][F][2 * n_rx]`` output to the band as complex ``[B][n_rx][n_pilots]``."""

    band = output[:, start : start + n_pilots].float()
    n_rx = band.shape[-1] // 2
    denoised = torch.complex(band[..., :n_rx], band[..., n_rx:]) * norm[:, None, None]
    return denoised.transpose(1, 2)


def _catmull_rom_x2(pilots: torch.Tensor, parity: int) -> torch.Tensor:
    """Interleave pilots with Catmull-Rom midpoints onto a two-comb grid."""

    n = pilots.shape[-1]
    index = torch.arange(n, device=pilots.device)

    def at(offset: int) -> torch.Tensor:
        return pilots[..., (index + offset).clamp(0, n - 1)]

    output = pilots.new_zeros((*pilots.shape[:-1], 2 * n))
    if parity == 0:
        midpoints = (9 * (at(0) + at(1)) - (at(-1) + at(2))) / 16
        output[..., 0::2] = pilots
        output[..., 1::2] = midpoints
    else:
        midpoints = (9 * (at(-1) + at(0)) - (at(-2) + at(1))) / 16
        if n > 1:
            midpoints[..., 0] = midpoints[..., 1]
        output[..., 0::2] = midpoints
        output[..., 1::2] = pilots
    return output


class MlChannelEstimator:
    """Prepared ML stage-2 estimator for one bundle on one CUDA device.

    ``backend`` selects how the model executes: ``qat_spec`` (default) runs
    the vendored PyTorch QAT spec behind the lls wrapper above; ``mxkn`` runs
    ai-ran's emulation of the CUDA chain behind the F10 wrapper, and raises
    :class:`~.bundle.EngineUnavailable` when it cannot be
    built here.
    """

    backend: str = QAT_SPEC

    def __init__(
        self,
        bundle: ModelBundle | str | Path | None = None,
        *,
        device: torch.device | str,
        backend: str = QAT_SPEC,
    ) -> None:
        self.bundle = bundle if isinstance(bundle, ModelBundle) else read_bundle(bundle)
        self.backend = backend
        engine = vendor_module(self.bundle, backend)
        self.network = load_network(self.bundle, device, backend)
        self.device = self.network.device
        self._run_network: Callable[..., torch.Tensor] | None = (
            engine.run if backend == QAT_SPEC else None
        )
        self._estimate: Callable[..., torch.Tensor] | None = (
            engine.estimate if backend == MXKN else None
        )

    def network_input(
        self, pilots: torch.Tensor, *, ports: tuple[int, ...] | None = None
    ) -> NetworkInput:
        return network_input(pilots.to(self.device), self.bundle.input, ports=ports)

    def forward(self, prepared: NetworkInput) -> torch.Tensor:
        """Run the model on a prepared input; returns FP16 ``[B][F][8]``."""

        if self._run_network is None:
            raise NotImplementedError(
                f"the {self.backend} backend runs through run() only"
            )
        output = self._run_network(
            self.network,
            prepared.x.transpose(1, 2).contiguous(),
            prepared.vlo,
            prepared.vhi,
        )
        return output.transpose(1, 2)

    @torch.no_grad()
    def run(
        self,
        pilots: torch.Tensor,
        *,
        ports: tuple[int, ...],
        start_prb_one_based: int,
        n_subcarriers: int,
    ) -> torch.Tensor:
        """Return the ``(n_rx, n_layers, n_subcarriers)`` channel estimate.

        ``pilots`` holds one DMRS position's LS estimate on the allocation's
        comb-relative pilot tones, ``(6 * n_prb, n_layers, n_rx)``; ``ports``
        are zero-based DMRS port indices, one per layer.  The estimate keeps
        the LS pilot scale: unlike the MMSE filter, the cuPHY ML wrapper
        applies no sqrt(2) with one CDM group without data.
        """

        n_pilots, n_layers, n_rx = pilots.shape
        if len(ports) != n_layers:
            raise ValueError("one DMRS port per layer is required")
        if self.backend == MXKN:
            return self._run_mxkn(
                pilots,
                ports=ports,
                start_prb_one_based=start_prb_one_based,
                n_subcarriers=n_subcarriers,
            )
        prepared = self.network_input(pilots, ports=ports)
        denoised = restore_output(
            self.forward(prepared),
            prepared.norm,
            start=prepared.start,
            n_pilots=n_pilots,
        )
        estimate = torch.zeros(
            (n_rx, n_layers, n_subcarriers),
            dtype=pilots.dtype,
            device=self.device,
        )
        first = 12 * (start_prb_one_based - 1)
        for layer, port in enumerate(ports):
            upsampled = _catmull_rom_x2(denoised[layer], (port >> 1) & 1)
            estimate[:, layer, first : first + 2 * n_pilots] = upsampled.to(
                pilots.dtype
            )
        return estimate

    def _run_mxkn(
        self,
        pilots: torch.Tensor,
        *,
        ports: tuple[int, ...],
        start_prb_one_based: int,
        n_subcarriers: int,
    ) -> torch.Tensor:
        n_pilots, n_layers, n_rx = pilots.shape
        if n_rx != self.bundle.input.rx_antennas:
            raise ValueError(
                f"model expects {self.bundle.input.rx_antennas} rx antennas, got {n_rx}"
            )
        if n_pilots == 0 or n_pilots % PILOTS_PER_PRB:
            raise ValueError(f"{n_pilots} pilots are not a whole number of PRBs")
        plan = select_plan(self.bundle.input, n_pilots // PILOTS_PER_PRB)
        if plan is None:
            raise ValueError(f"no plan covers {n_pilots // PILOTS_PER_PRB} PRBs")
        odd = torch.tensor([(port >> 1) & 1 for port in ports], dtype=torch.int64)
        assert self._estimate is not None
        full = self._estimate(
            self.network,
            pilots.to(self.device).permute(1, 0, 2),
            plan.frequency_extent,
            odd,
            padding=self.bundle.input.padding,
            cdm=cdm_layers(ports, self.device),
        )
        estimate = torch.zeros(
            (n_rx, n_layers, n_subcarriers), dtype=pilots.dtype, device=self.device
        )
        first = 12 * (start_prb_one_based - 1)
        estimate[:, :, first : first + 2 * n_pilots] = full.permute(1, 0, 2).to(
            pilots.dtype
        )
        return estimate


__all__ = [
    "MlChannelEstimator",
    "NetworkInput",
    "key_bounds",
    "network_input",
    "restore_output",
    "routing_rejections",
    "select_plan",
    "window_start",
]
