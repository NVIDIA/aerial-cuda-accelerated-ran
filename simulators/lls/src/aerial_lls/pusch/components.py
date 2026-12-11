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

"""Prepared Phase-1 PUSCH component owners.

The classes in this module own numerical responsibilities while the session
owns their lifetime through the shared plan cache.  They intentionally remain
small: algorithms stay in the accepted aerial_lls primitives and no component owns
another cache or device context.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch

from aerial_lls.channel import (
    add_awgn,
    add_awgn_interference,
    apply_flat_channel,
    apply_tdl_channel,
    apply_time_impairments,
)
from aerial_lls.channel.awgn import reshape_fortran
from aerial_lls.common import ofdm_demodulate
from aerial_lls.fec.ldpc import LdpcDecoderState
from aerial_lls.fronthaul import FronthaulEndpointBinding, FronthaulTransfer
from aerial_lls.runtime import ThreefryStream

from .channel_estimator import PuschChannelEstimator
from .config import PuschCaseConfig, TdlChannelConfig
from .group_receiver import PuschGroupRxFrontend, receive_pusch_group
from .plan import PuschTxPlan
from .receiver import PuschRxResult, receive_pusch
from .transmitter import PuschTxResult
from .uci import PuschUciRoute


def _invoke_owner(
    component: object,
    operation_name: str,
    operation: Callable[..., object],
    /,
    *args: object,
    **kwargs: object,
) -> object:
    """Enter a session-attached runtime owner without coupling PUSCH to sim."""

    attached = getattr(component, "_lls_runtime_owner", None)
    runtime = getattr(attached, "runtime", None)
    signature_key = getattr(attached, "signature_key", "")
    if runtime is None or not signature_key:
        return operation(*args, **kwargs)
    owner_operation = getattr(runtime, operation_name, None)
    if callable(owner_operation):
        return owner_operation(signature_key, component, operation, *args, **kwargs)
    return runtime.invoke(
        signature_key,
        component,
        operation_name,
        operation,
        *args,
        **kwargs,
    )


@dataclass(frozen=True, slots=True)
class PuschLinkSignal:
    clean: torch.Tensor
    time_domain: bool


@dataclass(frozen=True, slots=True)
class PuschRuReceive:
    clean_grid: torch.Tensor
    noise_grid: torch.Tensor
    raw_grid: torch.Tensor
    raw_prach_grid: torch.Tensor


class PuschUeHighPhy:
    """UE-owned prepared PUSCH TX pipeline."""

    def __init__(self, transmitter: PuschTxPlan) -> None:
        self.pipeline = transmitter

    def prepare(self) -> None:
        self.pipeline.prepare()

    def transmit(self, payload: torch.Tensor) -> PuschTxResult:
        return _invoke_owner(self, "transmit", self.pipeline.run, payload)  # type: ignore[return-value]

    def reset(self) -> None:
        self.pipeline.reset()


class PuschUeLowPhy:
    """UE-owned low-PHY projection of the prepared TX output."""

    def transmit(self, transmit: PuschTxResult) -> torch.Tensor:
        return _invoke_owner(
            self,
            "transmit",
            lambda: transmit.time_waveform,
        )  # type: ignore[return-value]


class PuschRadioLink:
    """Physical-UE directional channel plan and prepared channel truth."""

    def __init__(
        self,
        config: PuschCaseConfig,
        channel_matrix: torch.Tensor,
    ) -> None:
        self.config = config
        self.channel_matrix = channel_matrix

    def propagate(self, transmit: PuschTxResult) -> PuschLinkSignal:
        return _invoke_owner(self, "propagate", self._propagate, transmit)  # type: ignore[return-value]

    def _propagate(self, transmit: PuschTxResult) -> PuschLinkSignal:
        channel = self.config.channel
        carrier = self.config.carrier
        if channel.time_domain:
            if isinstance(channel, TdlChannelConfig):
                clean = apply_tdl_channel(
                    transmit.time_waveform,
                    self.channel_matrix,
                    channel,
                    slot_index=carrier.slot_index,
                )
            else:
                clean = apply_flat_channel(
                    transmit.time_waveform,
                    self.channel_matrix,
                    gain=channel.gain,
                )
                clean = apply_time_impairments(
                    clean,
                    delay_seconds=channel.delay_seconds,
                    cfo_hz=channel.cfo_hz,
                    sample_period_seconds=channel.sample_period_seconds,
                )
            return PuschLinkSignal(clean, True)
        return PuschLinkSignal(
            apply_flat_channel(
                transmit.resource_grid,
                self.channel_matrix,
                gain=channel.gain,
            ),
            False,
        )


def apply_force_receive_value(
    raw: torch.Tensor,
    stream: ThreefryStream,
    mode: int,
) -> torch.Tensor:
    """Apply LLS's post-AWGN forced-receive negative-TV control."""

    if mode == 0:
        return raw
    if mode == 1:
        return torch.full_like(raw, 65504.0 + 65504.0j)
    if mode == 2:
        return torch.full_like(raw, -65504.0 - 65504.0j)
    count = raw.numel()
    real = reshape_fortran(stream.rand(count), tuple(raw.shape))
    imag = reshape_fortran(stream.rand(count), tuple(raw.shape))
    if mode == 3:
        real = (real >= 0.5).to(real.dtype) * 2.0 - 1.0
        imag = (imag >= 0.5).to(imag.dtype) * 2.0 - 1.0
    elif mode == 4:
        real = real * 2.0 - 1.0
        imag = imag * 2.0 - 1.0
    else:
        raise ValueError(f"unsupported forceRxVal mode {mode}")
    return torch.complex(real * 65504.0, imag * 65504.0).to(raw.dtype)


class PuschPhyRu:
    """RU-owned UL low-PHY, shared noise, and auxiliary PRACH preparation."""

    PRACH_SUBCARRIERS = 1668

    def __init__(self, config: PuschCaseConfig, *, complex_dtype: torch.dtype) -> None:
        self.config = config
        self.complex_dtype = complex_dtype

    def receive(
        self,
        link: PuschLinkSignal,
        stream: ThreefryStream,
    ) -> PuschRuReceive:
        return _invoke_owner(self, "receive", self._receive, link, stream)  # type: ignore[return-value]

    def _receive(
        self,
        link: PuschLinkSignal,
        stream: ThreefryStream,
    ) -> PuschRuReceive:
        config = self.config
        channel = config.channel
        carrier = config.carrier
        _noise, raw = add_awgn(link.clean, channel.snr_db, stream)
        if config.interference is not None:
            _interference, raw = add_awgn_interference(raw, config.interference, stream)
        if link.time_domain:
            demodulation = {
                "subcarriers": carrier.subcarriers,
                "symbols_per_slot": carrier.symbols_per_slot,
                "fft_size": carrier.fft_size,
                "cp_long": carrier.cp_long,
                "cp_short": carrier.cp_short,
                "numerology": carrier.numerology,
                "slot_index": carrier.slot_index,
            }
            clean_grid = ofdm_demodulate(link.clean, **demodulation)
            raw_grid = ofdm_demodulate(raw, **demodulation)
            raw_prach = torch.zeros(
                (self.PRACH_SUBCARRIERS, channel.output_antennas),
                dtype=self.complex_dtype,
                device=raw.device,
            )
        else:
            clean_grid = link.clean
            raw_grid = raw
            empty_prach = torch.zeros(
                (self.PRACH_SUBCARRIERS, channel.output_antennas),
                dtype=self.complex_dtype,
                device=raw.device,
            )
            _prach_noise, raw_prach = add_awgn(
                empty_prach,
                channel.snr_db,
                stream,
                draw_site="prach.awgn.noise",
            )
        raw_grid = apply_force_receive_value(
            raw_grid, stream, config.force_receive_value
        )
        return PuschRuReceive(
            clean_grid=clean_grid,
            noise_grid=raw_grid - clean_grid,
            raw_grid=raw_grid,
            raw_prach_grid=raw_prach,
        )


class PuschFronthaulEndpoint:
    """One logical frequency-domain fronthaul endpoint."""

    def __init__(self, side: str) -> None:
        if side not in {"ru", "du"}:
            raise ValueError("PUSCH fronthaul endpoint side must be ru or du")
        self.side = side
        self.binding = FronthaulEndpointBinding(
            association_id="fh-du-0-ru-0",
            du_endpoint_id="du-0",
            ru_endpoint_id="ru-0",
            cell_id="cell-0",
        )

    def project(
        self, receive_grid: torch.Tensor | FronthaulTransfer
    ) -> FronthaulTransfer | torch.Tensor:
        def projection() -> FronthaulTransfer | torch.Tensor:
            if self.side == "ru":
                if not isinstance(receive_grid, torch.Tensor):
                    raise TypeError("RU endpoint requires a tensor product")
                axes = (
                    ("subcarrier", "symbol", "antenna")
                    if receive_grid.ndim == 3
                    else tuple(f"axis-{index}" for index in range(receive_grid.ndim))
                )
                return FronthaulTransfer.logical_identity(
                    receive_grid,
                    direction="ul",
                    association_id=self.binding.association_id,
                    source_endpoint_id=self.binding.ru_endpoint_id,
                    destination_endpoint_id=self.binding.du_endpoint_id,
                    axes=axes,
                )
            if not isinstance(receive_grid, FronthaulTransfer):
                raise TypeError("DU endpoint requires a fronthaul transfer")
            receive_grid.validate_for(self.binding)
            return receive_grid.tensor

        return _invoke_owner(self, "project", projection)  # type: ignore[return-value]


class PuschLogicalFronthaulTransport:
    """Phase-1 in-process identity transport retaining GPU tensor identity."""

    def transfer(self, receive_grid: FronthaulTransfer) -> FronthaulTransfer:
        binding = FronthaulEndpointBinding(
            association_id="fh-du-0-ru-0",
            du_endpoint_id="du-0",
            ru_endpoint_id="ru-0",
            cell_id="cell-0",
        )
        receive_grid.validate_for(binding)
        return _invoke_owner(self, "transfer", lambda: receive_grid)  # type: ignore[return-value]


Receiver = Callable[..., PuschRxResult]


class PuschPhyDu:
    """DU-owned prepared PUSCH receiver pipeline."""

    def __init__(self, receiver: Receiver) -> None:
        self.pipeline = receiver

    def receive(
        self,
        receive_grid: torch.Tensor,
        transmit: PuschTxResult,
        *,
        harq_llr_buffer: torch.Tensor | None = None,
    ) -> PuschRxResult:
        return _invoke_owner(
            self,
            "receive",
            self.pipeline,
            receive_grid,
            transmit,
            harq_llr_buffer=harq_llr_buffer,
        )  # type: ignore[return-value]


@dataclass(frozen=True, slots=True)
class PuschRxUserContext:
    config: PuschCaseConfig
    transmit: PuschTxResult
    estimators: tuple[PuschChannelEstimator, ...]
    harq_llr_buffer: torch.Tensor | None
    uci_route: PuschUciRoute | None
    ldpc_decoder: LdpcDecoderState | None


class PuschGroupedPhyDu:
    """DU-owned individual/grouped receiver mode for one scheduled slot."""

    def __init__(
        self,
        group_estimators: dict[int, tuple[PuschChannelEstimator, ...]],
        *,
        fast_decoder: bool,
    ) -> None:
        self.group_estimators = group_estimators
        self.fast_decoder = fast_decoder

    def receive(
        self,
        raw_grid: torch.Tensor,
        users: tuple[PuschRxUserContext, ...],
        *,
        input_projected: bool = False,
    ) -> tuple[tuple[PuschRxResult, ...], tuple[PuschGroupRxFrontend, ...]]:
        return _invoke_owner(
            self,
            "receive",
            self._receive,
            raw_grid,
            users,
            input_projected=input_projected,
        )  # type: ignore[return-value]

    def _receive(
        self,
        raw_grid: torch.Tensor,
        users: tuple[PuschRxUserContext, ...],
        *,
        input_projected: bool = False,
    ) -> tuple[tuple[PuschRxResult, ...], tuple[PuschGroupRxFrontend, ...]]:
        grouped: dict[int, list[int]] = {}
        for index, user in enumerate(users):
            grouped.setdefault(user.config.ue_group_index, []).append(index)
        receivers: dict[int, PuschRxResult] = {}
        frontends = []
        for group_index, indices in grouped.items():
            if len(indices) == 1:
                index = indices[0]
                user = users[index]
                receivers[index] = receive_pusch(
                    config=user.config,
                    raw_receive_grid=raw_grid,
                    dmrs_sequence=user.transmit.trace["dmrs_sequence"],
                    channel_estimators=user.estimators,
                    harq_llr_buffer=user.harq_llr_buffer,
                    uci_route=user.uci_route,
                    ldpc_decoder=user.ldpc_decoder,
                    fast_decoder=self.fast_decoder,
                    input_projected=input_projected,
                )
                continue
            estimators = self.group_estimators.get(group_index)
            if estimators is None:
                raise RuntimeError("joint PUSCH group was not prepared")
            group_users = tuple(users[index] for index in indices)
            group_receivers, frontend = receive_pusch_group(
                configs=tuple(user.config for user in group_users),
                raw_receive_grid=raw_grid,
                dmrs_sequence=group_users[0].transmit.trace["dmrs_sequence"],
                channel_estimators=estimators,
                user_indices=tuple(indices),
                harq_llr_buffers=tuple(user.harq_llr_buffer for user in group_users),
                uci_routes=tuple(user.uci_route for user in group_users),
                ldpc_decoders=tuple(user.ldpc_decoder for user in group_users),
                fast_decoder=self.fast_decoder,
                input_projected=input_projected,
            )
            frontends.append(frontend)
            receivers.update(zip(indices, group_receivers, strict=True))
        return (
            tuple(receivers[index] for index in range(len(users))),
            tuple(frontends),
        )


class PuschCallableComponent:
    """Small owner used by workflows whose per-slot configuration is dynamic."""

    def __init__(self, role: str) -> None:
        self.role = role

    def execute(
        self,
        operation: Callable[..., object],
        /,
        *args: object,
        **kwargs: object,
    ) -> object:
        return _invoke_owner(self, "execute", operation, *args, **kwargs)


@dataclass(frozen=True, slots=True)
class PuschComponentGraph:
    ue_high_phy: PuschUeHighPhy
    ue_low_phy: PuschUeLowPhy
    radio_link: PuschRadioLink
    phy_ru: PuschPhyRu
    ru_fronthaul: PuschFronthaulEndpoint
    transport: PuschLogicalFronthaulTransport
    du_fronthaul: PuschFronthaulEndpoint
    phy_du: PuschPhyDu


__all__ = [
    "PuschComponentGraph",
    "PuschCallableComponent",
    "PuschFronthaulEndpoint",
    "PuschGroupedPhyDu",
    "PuschLinkSignal",
    "PuschLogicalFronthaulTransport",
    "PuschPhyDu",
    "PuschPhyRu",
    "PuschRadioLink",
    "PuschRuReceive",
    "PuschRxUserContext",
    "PuschUeHighPhy",
    "PuschUeLowPhy",
    "apply_force_receive_value",
]
