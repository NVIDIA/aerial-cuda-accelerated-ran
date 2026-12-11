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

"""GPU SRS correlation, timing, SNR, and channel-estimate stage."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import torch

from aerial_lls.channel import reshape_fortran
from aerial_lls.runtime.graph_completion import _defer_graph_result
from aerial_lls.runtime.numerical_policy import active_optimization_backend
from aerial_lls.srs.tables import bandwidth_resource_blocks

from .config import SrsCarrierConfig, SrsPduConfig
from .transmitter import SrsTransmitResult


@dataclass(frozen=True, slots=True)
class SrsDetection:
    pdu: SrsPduConfig
    timing_offset_us: torch.Tensor
    channel_estimate: torch.Tensor
    resource_blocks_per_estimate: int
    wideband_snr_db: torch.Tensor
    resource_block_snr_db: torch.Tensor
    rssi_db: torch.Tensor
    antenna_rssi_db: torch.Tensor

    @property
    def detected(self) -> bool:
        return (
            bool(torch.isfinite(self.rssi_db).item())
            and float(self.rssi_db.item()) > -100
        )


def _estimate_srs_resource_block_channels(
    symbol_count: int,
    antenna_count: int,
    port_count: int,
    despread_channels: torch.Tensor,
    timing_rotation: torch.Tensor,
    estimate_count: int,
    elements_per_estimate: int,
    channel_estimates: torch.Tensor,
    signal_powers: torch.Tensor,
    noise_powers: torch.Tensor,
) -> None:
    """Fill resource-block SRS channel, signal-power and noise-power estimates."""
    for symbol in range(symbol_count):
        for antenna in range(antenna_count):
            for port in range(port_count):
                channel_blocks = (
                    despread_channels[:, symbol, antenna, port] * timing_rotation
                )[: estimate_count * elements_per_estimate].reshape(
                    estimate_count, elements_per_estimate
                )
                channel_estimates[:, symbol, antenna, port] = torch.mean(
                    channel_blocks, dim=1
                )
                if elements_per_estimate > 2:
                    local_average = (
                        channel_blocks[:, :-2]
                        + channel_blocks[:, 1:-1]
                        + channel_blocks[:, 2:]
                    ) / 3
                    local_difference = local_average - channel_blocks[:, 1:-1]
                    signal_powers[:, symbol, antenna, port] = torch.mean(
                        torch.abs(local_average) ** 2, dim=1
                    )
                    noise_powers[:, symbol, antenna, port] = (
                        torch.mean(torch.abs(local_difference) ** 2, dim=1) * 1.5
                    )


def _materialize_srs_detection(
    result: SrsDetection, power: torch.Tensor
) -> SrsDetection:
    """Retain MATLAB's zero-on-no-signal integer at the host boundary."""
    n_rb = result.resource_blocks_per_estimate if bool((power > 0).item()) else 0
    return replace(result, resource_blocks_per_estimate=n_rb)


def _complete_srs_detection(result: SrsDetection, power: torch.Tensor) -> SrsDetection:
    if _defer_graph_result(result, lambda: _materialize_srs_detection(result, power)):
        return result
    if power.is_cuda and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("SRS integer metadata requires CudaGraphRunner completion")
    return _materialize_srs_detection(result, power)


def detect_srs(
    received: torch.Tensor, reference: SrsTransmitResult, carrier: SrsCarrierConfig
) -> SrsDetection:
    """Detect SRS while keeping all estimates on GPU."""
    pdu = reference.pdu
    n_ant = received.shape[2]
    n_port = pdu.antenna_ports
    n_sym = pdu.symbols
    length = reference.frequencies[0].numel()
    dtype = received.dtype
    real_dtype = received.real.dtype
    xcor = torch.zeros(
        (length, n_sym, n_ant, n_port), dtype=dtype, device=received.device
    )
    for symbol_offset in range(n_sym):
        for port in range(n_port):
            plan_index = symbol_offset * n_port + port
            frequency = reference.frequencies[plan_index]
            sequence = reference.sequences[plan_index]
            xcor[:, symbol_offset, :, port] = (
                torch.conj(sequence)[:, None]
                * received[frequency, pdu.start_symbol + symbol_offset, :]
            )
    ant_power = torch.mean(torch.abs(xcor) ** 2, dim=(0, 1, 3))
    ant_rssi = torch.where(
        ant_power == 0, torch.full_like(ant_power, -100), 10 * torch.log10(ant_power)
    )
    power = torch.mean(ant_power)
    rssi = torch.where(
        power == 0, torch.full_like(power, -100), 10 * torch.log10(power)
    )
    reduced = length // n_port
    hest3 = torch.zeros(
        (reduced, n_sym, n_ant, n_port), dtype=dtype, device=received.device
    )
    products = []
    for sym in range(n_sym):
        for ant in range(n_ant):
            arranged = reshape_fortran(xcor[:, sym, ant, :], (n_port, length))
            averaged = reshape_fortran(torch.mean(arranged, dim=0), (reduced, n_port))
            hest3[:, sym, ant, :] = averaged
            if reduced > 1:
                products.append(
                    torch.sum(averaged[1:, :] * torch.conj(averaged[:-1, :]), dim=0)
                )
    phase = (
        torch.angle(torch.sum(torch.stack(products)))
        if products
        else torch.zeros((), dtype=real_dtype, device=received.device)
    )
    re_distance = pdu.comb_size * n_port
    n_rb = 4 if re_distance >= 16 else 2
    re_per = n_rb * 12 // pdu.comb_size // n_port
    n_est = reduced // re_per
    hest = torch.zeros(
        (n_est, n_sym, n_ant, n_port), dtype=dtype, device=received.device
    )
    ps = torch.zeros(hest.shape, dtype=real_dtype, device=received.device)
    pn = torch.zeros_like(ps)
    rotation = torch.exp(
        -1j * phase * torch.arange(reduced, dtype=real_dtype, device=received.device)
    )
    _estimate_srs_resource_block_channels(
        symbol_count=n_sym,
        antenna_count=n_ant,
        port_count=n_port,
        despread_channels=hest3,
        timing_rotation=rotation,
        estimate_count=n_est,
        elements_per_estimate=re_per,
        channel_estimates=hest,
        signal_powers=ps,
        noise_powers=pn,
    )
    eps = torch.finfo(real_dtype).tiny
    wide = 10 * torch.log10(
        torch.clamp(torch.mean(ps), min=eps) / torch.clamp(torch.mean(pn), min=eps)
    ) - 10 * math.log10(n_port)
    rb = 10 * torch.log10(
        torch.clamp(torch.mean(ps, dim=(2, 3)), min=eps)
        / torch.clamp(torch.mean(pn, dim=(2, 3)), min=eps)
    ) - 10 * math.log10(n_port)
    m_srs = bandwidth_resource_blocks(pdu.configuration_index, pdu.bandwidth_index)
    rb = reshape_fortran(
        torch.repeat_interleave(reshape_fortran(rb, (rb.numel(),)), n_rb),
        (m_srs, n_sym),
    )
    delay = (
        -phase
        / (2 * torch.pi)
        / (carrier.subcarrier_spacing_hz * n_port * pdu.comb_size)
        * 1000000.0
    )
    if active_optimization_backend() in ("graph", "auto"):
        valid = power > 0
        delay = torch.where(valid, delay, torch.zeros_like(delay))
        hest = torch.where(valid, hest, torch.zeros_like(hest))
        wide = torch.where(valid, wide, torch.full_like(wide, -100))
        rb = torch.where(valid, rb, torch.full_like(rb, -100))
    elif not bool((power > 0).item()):
        delay = torch.zeros_like(delay)
        hest.zero_()
        n_rb = 0
        wide = torch.full_like(wide, -100)
        rb = torch.full_like(rb, -100)
    result = SrsDetection(
        pdu=pdu,
        timing_offset_us=delay,
        channel_estimate=hest,
        resource_blocks_per_estimate=n_rb,
        wideband_snr_db=wide,
        resource_block_snr_db=rb,
        rssi_db=rssi,
        antenna_rssi_db=ant_rssi,
    )
    if active_optimization_backend() in ("graph", "auto"):
        return _complete_srs_detection(result, power)
    return result


__all__ = ["SrsDetection", "detect_srs"]
