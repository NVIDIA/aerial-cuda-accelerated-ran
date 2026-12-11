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

"""Prepared GPU-native PUSCH GenTV TX/channel/RX composition."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import torch

from aerial_lls.channel import (
    add_awgn as add_awgn,
)
from aerial_lls.channel import (
    add_awgn_interference as add_awgn_interference,
)
from aerial_lls.channel import (
    add_awgn_torch as add_awgn_torch,
)
from aerial_lls.channel import (
    apply_flat_channel as apply_flat_channel,
)
from aerial_lls.channel import (
    apply_tdl_channel as apply_tdl_channel,
)
from aerial_lls.channel import (
    apply_time_impairments as apply_time_impairments,
)
from aerial_lls.channel import (
    complex_fp16nv,
    derive_channel_matrix,
    derive_tdl_matrix,
)
from aerial_lls.channel.awgn import reshape_fortran
from aerial_lls.common import ofdm_demodulate as ofdm_demodulate
from aerial_lls.fec.ldpc import (
    LdpcDecoderState,
    ldpc_parity_nodes,
    prepare_ldpc_decoder,
)
from aerial_lls.fec.uci import (
    PreparedUciPolarDecoderState,
    prepare_uci_polar_decoder,
)
from aerial_lls.runtime import (
    CudaGraphRunner,
    DeviceContext,
    ExecutionPolicy,
    PreparedPlan,
    RuntimeTelemetry,
    ThreefryStream,
    numerical_stage,
    rng_draw_site,
)
from aerial_lls.runtime.numerical_policy import (
    active_graph_warmup,
    active_optimization_backend,
)

from .channel_estimator import PuschChannelEstimator
from .components import (
    PuschComponentGraph,
    PuschFronthaulEndpoint,
    PuschGroupedPhyDu,
    PuschLinkSignal,
    PuschLogicalFronthaulTransport,
    PuschPhyDu,
    PuschPhyRu,
    PuschRadioLink,
    PuschRxUserContext,
    PuschUeHighPhy,
    PuschUeLowPhy,
)
from .config import (
    AwgnChannelConfig,
    CdlChannelConfig,
    PuschCaseConfig,
    TdlChannelConfig,
)
from .group_receiver import (
    PuschGroupRxFrontend,
    joint_group_config,
)
from .group_receiver import (
    receive_pusch_group as receive_pusch_group,
)
from .plan import PuschTxPlan
from .receiver import (
    PuschRxResult,
    _detector_receive_interfaces,
    project_receive_grid,
    receive_pusch,
)
from .transmitter import PuschTxResult
from .uci import (
    PuschUciRoute,
    apply_csi_rank_bits,
    configured_receiver_csi2_bit_length,
    effective_harq_ack_bit_length,
    prepare_uci_route,
    uci_route_key,
)


@dataclass(frozen=True, slots=True)
class PuschCaseResult:
    payload: torch.Tensor
    transmit: PuschTxResult
    channel_matrix: torch.Tensor
    clean_receive_grid: torch.Tensor
    channel_noise: torch.Tensor
    raw_receive_grid: torch.Tensor
    raw_prach_grid: torch.Tensor
    receiver: PuschRxResult
    rng_final_offset: torch.Tensor
    harq_payload: torch.Tensor | None = None
    csi1_payload: torch.Tensor | None = None
    csi2_payload: torch.Tensor | None = None
    # Static/dynamic UL beamforming keeps the physical FH-port grid in the
    # generated TV while the detector consumes a smaller stream-domain view.
    physical_receive_grid: torch.Tensor | None = None

    @property
    def analysis(self):
        from aerial_lls.sim.analysis import analyze_result

        return analyze_result(self, channel="pusch")


@dataclass(frozen=True, slots=True)
class PuschMultiUeResult:
    """One shared UL receive grid and one decoded result per scheduled PDU."""

    users: tuple[PuschCaseResult, ...]
    clean_receive_grid: torch.Tensor
    channel_noise: torch.Tensor
    raw_receive_grid: torch.Tensor
    raw_prach_grid: torch.Tensor
    rng_final_offset: torch.Tensor
    group_frontends: tuple[PuschGroupRxFrontend, ...] = ()
    static_beam_table: torch.Tensor | None = None

    @property
    def analysis(self):
        from aerial_lls.sim.analysis import analyze_result

        return analyze_result(self, channel="pusch")


@dataclass(frozen=True, slots=True)
class PuschSharedTransmit:
    """One prepared PUSCH TX result inside a shared mixed-slot stream."""

    payload: torch.Tensor
    transmit: PuschTxResult
    harq_payload: torch.Tensor | None
    csi1_payload: torch.Tensor | None
    csi2_payload: torch.Tensor | None


def _apply_ul_receive_beamforming(
    noisy: torch.Tensor,
    clean: torch.Tensor,
    configs: tuple[PuschCaseConfig, ...],
    channel_matrices: tuple[torch.Tensor, ...],
    *,
    srs_channel_estimates: tuple[torch.Tensor, ...] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply LLS's genie- or SRS-state per-PRG UL receive beamformer."""

    grids = prepare_ul_receive_beamforming(
        noisy=noisy,
        clean=clean,
        configs=configs,
        channel_matrices=channel_matrices,
        srs_channel_estimates=srs_channel_estimates,
    )
    return grids.logical_raw, grids.logical_clean


@dataclass(frozen=True, slots=True)
class PuschReceiveGrids:
    """Physical and logical views produced by shared UL receive beamforming."""

    physical_raw: torch.Tensor
    physical_clean: torch.Tensor
    logical_raw: torch.Tensor
    logical_clean: torch.Tensor
    ru_entry_fp16_applied: bool = False


@dataclass(frozen=True, slots=True)
class _PreparedUlReceiveBeamformingGroup:
    mask_flat: torch.Tensor
    weights: torch.Tensor
    input_antenna_counts: tuple[int, ...]
    port_counts: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class _PreparedUlReceiveBeamforming:
    shape: tuple[int, int, int]
    fp16_algorithm: int
    output_ports: int
    groups: tuple[_PreparedUlReceiveBeamformingGroup, ...]


def _append_ul_receive_beamforming_prg_groups(
    reference: torch.Tensor,
    configs: tuple[PuschCaseConfig, ...],
    channel_matrices: tuple[torch.Tensor, ...],
    srs_channel_estimates: tuple[torch.Tensor, ...] | None,
    indices: list[int],
    subcarriers: int,
    symbols: int,
    prepared_groups: list[_PreparedUlReceiveBeamformingGroup],
) -> None:
    """Prepare and append each PRG beamformer for one scheduled UE group."""
    group_first = configs[indices[0]]
    symbol_start = group_first.allocation.start_symbol_one_based - 1
    symbol_stop = symbol_start + group_first.allocation.symbol_count
    prg_size = (
        group_first.prg_size
        if srs_channel_estimates is not None
        else group_first.allocation.rb_size
    )
    rb_first = group_first.allocation.rb_start
    rb_last = rb_first + group_first.allocation.rb_size
    for prg_rb in range(rb_first, rb_last, prg_size):
        rb_count = min(prg_size, rb_last - prg_rb)
        mask = torch.zeros(
            (subcarriers, symbols), dtype=torch.bool, device=reference.device
        )
        mask[prg_rb * 12 : (prg_rb + rb_count) * 12, symbol_start:symbol_stop] = True
        if srs_channel_estimates is None:
            channels = [channel_matrices[index].T for index in indices]
        else:
            estimate_index = (prg_rb - rb_first) // prg_size
            channels = []
            for index in indices:
                estimate = srs_channel_estimates[index]
                if estimate.ndim != 4:
                    raise ValueError(
                        "SRS channel estimate must be PRG x symbol x antenna x port"
                    )
                channels.append(estimate[min(estimate_index, estimate.shape[0] - 1), 0])
        input_antenna_counts = tuple(channel.shape[1] for channel in channels)
        packed = torch.cat(channels, dim=1)
        hermitian = packed.conj().T
        gram = hermitian @ packed
        regularizer = torch.finfo(gram.real.dtype).eps
        gram = gram + regularizer * torch.eye(
            gram.shape[0], dtype=gram.dtype, device=gram.device
        )
        weights = torch.linalg.solve(gram, hermitian)
        prepared_groups.append(
            _PreparedUlReceiveBeamformingGroup(
                mask_flat=mask.T.reshape(-1),
                weights=weights,
                input_antenna_counts=input_antenna_counts,
                port_counts=tuple(
                    len(configs[index].dmrs.port_indices) for index in indices
                ),
            )
        )


def _prepare_ul_receive_beamforming(
    reference: torch.Tensor,
    configs: tuple[PuschCaseConfig, ...],
    channel_matrices: tuple[torch.Tensor, ...],
    *,
    srs_channel_estimates: tuple[torch.Tensor, ...] | None = None,
) -> _PreparedUlReceiveBeamforming | None:
    """Prepare slot-stable UL receive-beamforming masks and ZF weights."""

    if len(configs) != len(channel_matrices):
        raise ValueError("UL receive-beamforming inputs do not align")
    first = configs[0]
    if not first.ul_receive_beamforming_enabled:
        return None
    if any(
        not config.ul_receive_beamforming_enabled
        or config.cell_config_ports != first.cell_config_ports
        for config in configs[1:]
    ):
        raise ValueError("UL receive-beamforming controls must match")
    if srs_channel_estimates is not None and len(srs_channel_estimates) != len(configs):
        raise ValueError("SRS estimate inventory does not match PUSCH PDUs")

    subcarriers, symbols, antennas = reference.shape
    grouped: dict[int, list[int]] = {}
    for index, config in enumerate(configs):
        grouped.setdefault(config.ue_group_index, []).append(index)
    prepared_groups = []
    for indices in grouped.values():
        _append_ul_receive_beamforming_prg_groups(
            reference=reference,
            configs=configs,
            channel_matrices=channel_matrices,
            srs_channel_estimates=srs_channel_estimates,
            indices=indices,
            subcarriers=subcarriers,
            symbols=symbols,
            prepared_groups=prepared_groups,
        )
    return _PreparedUlReceiveBeamforming(
        shape=(subcarriers, symbols, antennas),
        fp16_algorithm=first.channel.fp16_algorithm,
        output_ports=first.cell_config_ports,
        groups=tuple(prepared_groups),
    )


def _apply_prepared_ul_receive_beamforming(
    noisy: torch.Tensor,
    clean: torch.Tensor,
    prepared: _PreparedUlReceiveBeamforming,
) -> PuschReceiveGrids:
    """Apply cached UL receive-beamforming weights to one new slot."""

    if noisy.shape != prepared.shape or clean.shape != prepared.shape:
        raise ValueError("cached UL receive beamformer does not match the receive grid")
    noisy = complex_fp16nv(noisy, prepared.fp16_algorithm).to(noisy.dtype)
    clean = complex_fp16nv(clean, prepared.fp16_algorithm).to(clean.dtype)
    subcarriers, symbols, antennas = prepared.shape
    noisy_flat = noisy.permute(1, 0, 2).reshape(-1, antennas).clone()
    clean_flat = clean.permute(1, 0, 2).reshape(-1, antennas).clone()
    for group in prepared.groups:
        source_noisy = noisy_flat[group.mask_flat].clone()
        source_clean = clean_flat[group.mask_flat].clone()
        antenna_offset = 0
        port_offset = 0
        for input_antenna_count, port_count in zip(
            group.input_antenna_counts, group.port_counts, strict=True
        ):
            ue_weights = group.weights[
                antenna_offset : antenna_offset + port_count, :
            ].T
            noisy_flat[group.mask_flat, port_offset : port_offset + port_count] = (
                source_noisy @ ue_weights
            )
            clean_flat[group.mask_flat, port_offset : port_offset + port_count] = (
                source_clean @ ue_weights
            )
            antenna_offset += input_antenna_count
            port_offset += port_count
    physical_raw = noisy_flat.reshape(symbols, subcarriers, antennas).permute(1, 0, 2)
    physical_clean = clean_flat.reshape(symbols, subcarriers, antennas).permute(1, 0, 2)
    return PuschReceiveGrids(
        physical_raw=physical_raw,
        physical_clean=physical_clean,
        logical_raw=physical_raw[..., : prepared.output_ports],
        logical_clean=physical_clean[..., : prepared.output_ports],
        ru_entry_fp16_applied=True,
    )


def _ul_receive_beamforming_key(
    reference: torch.Tensor,
    srs_channel_estimates: tuple[torch.Tensor, ...] | None,
) -> tuple[object, ...]:
    estimates = (
        ()
        if srs_channel_estimates is None
        else tuple(
            (value.data_ptr(), tuple(value.shape), value.dtype)
            for value in srs_channel_estimates
        )
    )
    return (tuple(reference.shape), reference.dtype, reference.device, estimates)


def prepare_ul_receive_beamforming(
    noisy: torch.Tensor,
    clean: torch.Tensor,
    configs: tuple[PuschCaseConfig, ...],
    channel_matrices: tuple[torch.Tensor, ...],
    *,
    srs_channel_estimates: tuple[torch.Tensor, ...] | None = None,
) -> PuschReceiveGrids:
    """Build LLS's shared physical grid and logical PUSCH stream view."""
    prepared = _prepare_ul_receive_beamforming(
        noisy,
        configs,
        channel_matrices,
        srs_channel_estimates=srs_channel_estimates,
    )
    if prepared is None:
        return PuschReceiveGrids(
            physical_raw=noisy,
            physical_clean=clean,
            logical_raw=noisy,
            logical_clean=clean,
        )
    return _apply_prepared_ul_receive_beamforming(noisy, clean, prepared)


class PuschCasePlan(PreparedPlan[torch.Tensor | None, PuschCaseResult]):
    """Own immutable resolved-case state and compose numerical stages on CUDA."""

    PRACH_SUBCARRIERS = 1668
    # Backward-compatible shape for the original four-Rx TC7201 plan. New
    # cases size the antenna dimension from their resolved channel config.
    PRACH_SHAPE = (PRACH_SUBCARRIERS, 4)

    def __init__(
        self,
        config: PuschCaseConfig,
        policy: ExecutionPolicy,
        *,
        context: DeviceContext | None = None,
        telemetry: RuntimeTelemetry | None = None,
        prepared_uci_route: PuschUciRoute | None = None,
        reuse_prepared_uci_route: bool = False,
        ext_estimate_func: Callable[..., torch.Tensor | None] | None = None,
    ) -> None:
        """Configure a prepared PUSCH case and its receiver.

        Args:
            config: Resolved PUSCH case configuration.
            policy: Device, precision, fidelity, and execution policy.
            context: Execution context; None creates one from policy.
            telemetry: Optional runtime measurements and counters.
            prepared_uci_route: Optional previously prepared UCI route.
            reuse_prepared_uci_route: Reuse the supplied UCI route.
            ext_estimate_func: Optional ``estimate(ls_pilots, *, config)``
                callback following the PuschChannelEstimator contract, called
                once per DMRS position. Uses Python execution and disables
                graph capture; explicit graph execution is rejected. None
                retains the configured built-in estimator and graph policy.
        """
        if policy.fidelity == "exact" and policy.precision != "fp64":
            raise ValueError("exact PUSCH workflow requires fp64")
        resolved_context = context or DeviceContext.create(policy, create_stream=True)
        super().__init__(policy, context=resolved_context, telemetry=telemetry)
        self.config = config
        self._ext_estimate_func = ext_estimate_func
        self._transmitter = PuschTxPlan(
            config,
            policy,
            context=self.context,
            telemetry=self.telemetry,
            prepared_uci_route=prepared_uci_route,
            reuse_prepared_uci_route=reuse_prepared_uci_route,
        )
        self._rng: ThreefryStream | None = None
        self._channel_matrix: torch.Tensor | None = None
        self._channel_estimator: PuschChannelEstimator | None = None
        self._channel_estimators: tuple[PuschChannelEstimator, ...] = ()
        self._uci_route: PuschUciRoute | None = None
        self._receiver_uci_route: PuschUciRoute | None = None
        self._harq_polar_decoder: PreparedUciPolarDecoderState | None = None
        self._csi1_polar_decoder: PreparedUciPolarDecoderState | None = None
        self._csi2_polar_decoder: PreparedUciPolarDecoderState | None = None
        self._prepared_uci_route = prepared_uci_route
        self._reuse_prepared_uci_route = bool(reuse_prepared_uci_route)
        self._ldpc_decoder: LdpcDecoderState | None = None
        self._ldpc_decoders: dict[int, LdpcDecoderState] = {}
        self._components: PuschComponentGraph | None = None
        self._receive_beamforming_key: tuple[object, ...] | None = None
        self._receive_beamforming: _PreparedUlReceiveBeamforming | None = None
        self._rx_graphs: dict[tuple[object, ...], CudaGraphRunner[PuschRxResult]] = {}

    @property
    def graph_supported(self) -> bool:
        return self.context.device.type == "cuda" and not self.graph_blockers

    @property
    def graph_blockers(self) -> tuple[str, ...]:
        blockers = (
            ("LDPC early termination requires eager execution",)
            if self.config.receiver.ldpc_early_termination_enabled
            else ()
        )
        if self._ext_estimate_func is not None:
            blockers += ("custom channel estimator requires Python execution",)
        return blockers

    def _detector_config(self) -> PuschCaseConfig:
        if not (
            self.config.static_dynamic_beamforming_enabled
            or self.config.ul_receive_beamforming_enabled
        ):
            return self.config
        interfaces = _detector_receive_interfaces(self.config)
        return replace(
            self.config,
            channel=replace(self.config.channel, output_antennas=interfaces),
        )

    def _prepare_channel_matrix(self) -> None:
        """Prepare the existing AWGN, TDL or CDL spatial channel matrix and RNG state."""
        if isinstance(self.config.channel, TdlChannelConfig):
            self._channel_matrix = derive_tdl_matrix(
                self.config.channel,
                device=self.context.device,
                dtype=self.policy.complex_dtype,
            )
        elif isinstance(self.config.channel, CdlChannelConfig):
            # Mixed-slot CDL transport owns the time-varying realization.
            # This spatial seed matrix is retained for SRS/PUSCH identity and
            # the known-channel beamforming path.
            stream = ThreefryStream(
                self.config.channel.rng_seed, device=self.context.device
            )
            stream.seek(self.config.channel.payload_rng_offset)
            phases = reshape_fortran(
                stream.rand(
                    self.config.channel.input_antennas
                    * self.config.channel.output_antennas
                ),
                (
                    self.config.channel.input_antennas,
                    self.config.channel.output_antennas,
                ),
            ).to(self.policy.real_dtype)
            self._channel_matrix = torch.polar(
                torch.ones_like(phases), 2 * torch.pi * phases
            ).to(self.policy.complex_dtype)
        else:
            self._channel_matrix = derive_channel_matrix(
                self.config.channel,
                device=self.context.device,
                dtype=self.policy.complex_dtype,
            )

    def _prepare(self) -> None:
        if self.graph_blockers and self.policy.mode in ("graph", "cuda_graph"):
            raise RuntimeError(self.graph_blockers[0])
        self._transmitter.prepare()
        self._rng = ThreefryStream(
            self.config.channel.rng_seed, device=self.context.device
        )
        self._prepare_channel_matrix()
        groups = tuple(
            tuple(
                self.config.dmrs.symbols[
                    position : position + self.config.dmrs.max_length
                ]
            )
            for position in range(
                0, len(self.config.dmrs.symbols), self.config.dmrs.max_length
            )
        )
        if not groups or len(groups) > self.config.dmrs.additional_position + 1:
            raise ValueError("DMRS symbols do not match maxLength/addPos")
        detector_config = self._detector_config()
        self._channel_estimators = tuple(
            PuschChannelEstimator(
                replace(
                    detector_config,
                    dmrs=replace(detector_config.dmrs, symbols=symbols),
                ),
                device=self.context.device,
                complex_dtype=self.policy.complex_dtype,
                fast=self.policy.fidelity == "fast",
                ext_estimate_func=self._ext_estimate_func,
            )
            for symbols in groups
        )
        self._channel_estimator = self._channel_estimators[0]
        self._uci_route = (
            self._prepared_uci_route
            if self._reuse_prepared_uci_route
            else prepare_uci_route(self.config, device=self.context.device)
        )
        receiver_csi2_bits = configured_receiver_csi2_bit_length(self.config)
        self._receiver_uci_route = (
            self._uci_route
            if receiver_csi2_bits == self.config.csi_part2_bit_length
            else prepare_uci_route(
                replace(self.config, csi_part2_bit_length=receiver_csi2_bits),
                device=self.context.device,
            )
        )
        receiver_route = self._receiver_uci_route
        if receiver_route is not None:
            harq_bits = effective_harq_ack_bit_length(self.config)
            csi1_bits = int(self.config.csi_part1_bit_length)
            if harq_bits >= 12:
                self._harq_polar_decoder = prepare_uci_polar_decoder(
                    harq_bits,
                    int(receiver_route.harq_indices.numel()),
                    device=self.context.device,
                )
            if csi1_bits >= 12:
                self._csi1_polar_decoder = prepare_uci_polar_decoder(
                    csi1_bits,
                    int(receiver_route.csi1_indices.numel()),
                    device=self.context.device,
                )
            if receiver_csi2_bits >= 12:
                self._csi2_polar_decoder = prepare_uci_polar_decoder(
                    receiver_csi2_bits,
                    int(receiver_route.csi2_indices.numel()),
                    device=self.context.device,
                )
        coding = self.config.coding
        if self.config.pdu_bitmap & 1:
            self._ldpc_decoder = self._prepare_ldpc_decoder_for_rv(
                coding.redundancy_version
            )
            self._ldpc_decoders[coding.redundancy_version] = self._ldpc_decoder
        carrier = self.config.carrier
        grid_shape = (
            carrier.subcarriers,
            carrier.symbols_per_slot,
            self.config.channel.output_antennas,
        )
        self.workspace.reserve(
            "payload", (self.config.coding.transport_block_size,), dtype=torch.uint8
        )
        for name in ("clean_receive", "channel_noise", "raw_receive"):
            self.workspace.reserve(name, grid_shape, dtype=self.policy.complex_dtype)
        self.workspace.reserve(
            "raw_prach",
            (self.PRACH_SUBCARRIERS, self.config.channel.output_antennas),
            dtype=self.policy.complex_dtype,
        )
        self.workspace.reserve(
            "channel_matrix",
            tuple(self._channel_matrix.shape),
            dtype=self.policy.complex_dtype,
        ).copy_(self._channel_matrix)
        self.workspace.reserve("rng_final_offset", (), dtype=torch.int64)
        effective_harq = effective_harq_ack_bit_length(self.config)
        if effective_harq:
            self.workspace.reserve(
                "harq_payload",
                (effective_harq,),
                dtype=torch.uint8,
            )
        if self.config.csi_part1_bit_length:
            self.workspace.reserve(
                "csi1_payload",
                (self.config.csi_part1_bit_length,),
                dtype=torch.uint8,
            )
        if self.config.csi_part2_bit_length:
            self.workspace.reserve(
                "csi2_payload",
                (self.config.csi_part2_bit_length,),
                dtype=torch.uint8,
            )
        self._components = PuschComponentGraph(
            ue_high_phy=PuschUeHighPhy(self._transmitter),
            ue_low_phy=PuschUeLowPhy(),
            radio_link=PuschRadioLink(self.config, self._channel_matrix),
            phy_ru=PuschPhyRu(self.config, complex_dtype=self.policy.complex_dtype),
            ru_fronthaul=PuschFronthaulEndpoint("ru"),
            transport=PuschLogicalFronthaulTransport(),
            du_fronthaul=PuschFronthaulEndpoint("du"),
            phy_du=PuschPhyDu(self._receive),
        )

    @property
    def components(self) -> PuschComponentGraph:
        if self._components is None:
            raise RuntimeError("workflow was not prepared")
        return self._components

    def _transmit(
        self,
        inputs: torch.Tensor | None,
        *,
        shared_stream: ThreefryStream | None = None,
        reset_data_seed: bool = True,
    ) -> tuple[
        ThreefryStream,
        torch.Tensor,
        PuschTxResult,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        """Generate one UE payload/UCI and execute its prepared GPU TX."""

        if self._rng is None:
            raise RuntimeError("workflow was not prepared")
        stream = self._rng if shared_stream is None else shared_stream
        data_present = bool(int(self.config.pdu_bitmap) & 1)
        if data_present and reset_data_seed:
            stream.reset(self.config.channel.rng_seed)
        elif shared_stream is None:
            # LLS's initSysPar has already consumed the default 24-bit SSB
            # MIB and 45-bit PDCCH payload, followed by the UL and DL channel
            # initialization draws. UEtransmitter only resets for UL-SCH.
            channel = self.config.channel
            offset = (
                channel.payload_rng_offset
                if isinstance(channel, TdlChannelConfig)
                else channel.matrix_rng_offset
                + (
                    0
                    if isinstance(channel, AwgnChannelConfig)
                    and channel.channel_type == "P2P"
                    else 2 * channel.input_antennas * channel.output_antennas
                )
            )
            stream.seek(offset)
        with rng_draw_site("pusch.payload"):
            generated_payload = (
                stream.payload_bits(self.config.coding.transport_block_size)
                if data_present
                else torch.zeros(
                    self.config.coding.transport_block_size,
                    dtype=torch.uint8,
                    device=self.context.device,
                )
            )
        payload = (
            generated_payload
            if inputs is None
            else torch.as_tensor(
                inputs, dtype=torch.uint8, device=self.context.device
            ).reshape(-1)
        )
        if payload.numel() != self.config.coding.transport_block_size:
            raise ValueError("PUSCH payload length is invalid")
        payload = self.workspace.copy_from("payload", payload)
        reported_payload = (
            payload
            if data_present
            else torch.empty(0, dtype=torch.uint8, device=self.context.device)
        )
        harq_payload = None
        effective_harq = effective_harq_ack_bit_length(self.config)
        if effective_harq:
            configured_harq = int(self.config.harq_ack_bit_length)
            with rng_draw_site("pusch.uci.harq_ack"):
                harq_payload = self.workspace.copy_from(
                    "harq_payload",
                    torch.cat(
                        (
                            stream.payload_bits(configured_harq),
                            torch.zeros(
                                effective_harq - configured_harq,
                                dtype=torch.uint8,
                                device=self.context.device,
                            ),
                        )
                    ),
                )
        csi1_payload = None
        if self.config.csi_part1_bit_length:
            with rng_draw_site("pusch.uci.csi_part1"):
                csi1_payload = self.workspace.copy_from(
                    "csi1_payload",
                    apply_csi_rank_bits(
                        stream.payload_bits(self.config.csi_part1_bit_length),
                        self.config,
                    ),
                )
        csi2_payload = None
        if self.config.csi_part2_bit_length:
            with rng_draw_site("pusch.uci.csi_part2"):
                csi2_payload = self.workspace.copy_from(
                    "csi2_payload",
                    stream.payload_bits(self.config.csi_part2_bit_length),
                )
        self._transmitter.set_uci_payloads(harq_payload, csi1_payload, csi2_payload)
        transmit = self.components.ue_high_phy.transmit(payload)
        return (
            stream,
            reported_payload,
            transmit,
            harq_payload,
            csi1_payload,
            csi2_payload,
        )

    @property
    def channel_matrix(self) -> torch.Tensor:
        """Return the prepared physical-UE channel matrix on CUDA."""

        if self._channel_matrix is None:
            raise RuntimeError("workflow was not prepared")
        return self._channel_matrix

    def transmit_with_stream(
        self,
        stream: ThreefryStream,
        payload: torch.Tensor | None = None,
        *,
        reset_data_seed: bool = True,
    ) -> PuschSharedTransmit:
        """Execute only PUSCH TX using the slot-authoritative stream."""

        values = self._transmit(
            payload,
            shared_stream=stream,
            reset_data_seed=reset_data_seed,
        )
        return PuschSharedTransmit(*values[1:])

    def transmit_payload(
        self,
        payload: torch.Tensor,
        *,
        harq_payload: torch.Tensor | None = None,
        csi1_payload: torch.Tensor | None = None,
        csi2_payload: torch.Tensor | None = None,
    ) -> PuschSharedTransmit:
        """Transmit caller-materialized RUNSIM payloads through the native TX.

        RUNSIM owns MATLAB-compatible payload/RNG ordering.  Once those bits
        are materialized, coding, modulation, DMRS generation, and resource
        mapping belong exclusively to the channel plan.
        """

        if not self.prepared:
            raise RuntimeError("PUSCH plan must be prepared before transmit")
        self._transmitter.set_uci_payloads(harq_payload, csi1_payload, csi2_payload)
        value = torch.as_tensor(
            payload, dtype=torch.uint8, device=self.context.device
        ).reshape(-1)
        data_present = bool(int(self.config.pdu_bitmap) & 1)
        if data_present:
            transmit_value = value
        else:
            if value.numel():
                raise ValueError("UCI-only PUSCH must not carry a UL-SCH payload")
            # The native transmitter uses the resolved coding workspace as
            # the zero-filled UL-SCH placeholder before UCI multiplexing.
            # Keep the externally reported payload empty, matching LLS.
            transmit_value = torch.zeros(
                self.config.coding.transport_block_size,
                dtype=torch.uint8,
                device=self.context.device,
            )
        transmitted = self._transmitter.run(transmit_value)
        return PuschSharedTransmit(
            payload=value,
            transmit=transmitted,
            harq_payload=harq_payload,
            csi1_payload=csi1_payload,
            csi2_payload=csi2_payload,
        )

    def _prepare_ldpc_decoder_for_rv(self, rv: int) -> LdpcDecoderState:
        """Prepare the current coding topology for one redundancy version."""
        coding = self.config.coding
        parity_nodes = ldpc_parity_nodes(
            blocks=coding.code_blocks,
            base_graph=coding.base_graph,
            block_size=coding.code_block_size,
            filler_bits=coding.filler_bits,
            lifting_size=coding.lifting_size,
            redundancy_version=rv,
            nref=coding.nref,
            output_length=(
                coding.rate_matched_bits
                if self._uci_route is None
                else self._uci_route.ulsch_rate_matched_bits
            ),
        )
        return prepare_ldpc_decoder(
            base_graph=coding.base_graph,
            lifting_set_index=coding.lifting_set_index,
            lifting_size=coding.lifting_size,
            parity_nodes=parity_nodes,
            device=self.context.device,
        )

    def configure_redundancy_version(self, redundancy_version: int) -> None:
        """Select one prepared-compatible auto-HARQ redundancy version."""

        rv = int(redundancy_version)
        if rv == self.config.coding.redundancy_version:
            return
        self.config = replace(
            self.config,
            coding=replace(self.config.coding, redundancy_version=rv),
        )
        self._transmitter.config = self.config
        decoder = self._ldpc_decoders.get(rv)
        if decoder is None and self.config.pdu_bitmap & 1:
            decoder = self._prepare_ldpc_decoder_for_rv(rv)
            self._ldpc_decoders[rv] = decoder
        self._ldpc_decoder = decoder

    def configure_slot(self, frame_slot_index: int) -> None:
        """Advance slot-dependent transmitter references for performance runs."""

        self._transmitter.configure_slot(frame_slot_index)
        self.config = self._transmitter.config

    def receive_shared(
        self,
        transmitted: PuschSharedTransmit,
        *,
        clean: torch.Tensor,
        raw: torch.Tensor,
        raw_prach: torch.Tensor,
        rng_final_offset: torch.Tensor,
        physical_receive_grid: torch.Tensor | None = None,
        harq_llr_buffer: torch.Tensor | None = None,
        srs_channel_estimate: torch.Tensor | None = None,
        input_projected: bool = False,
    ) -> PuschCaseResult:
        """Run one PUSCH RX against an already composed ULMIX grid."""

        if self._channel_estimator is None:
            raise RuntimeError("workflow was not prepared")
        if self.config.ul_receive_beamforming_enabled:
            estimates = (
                (srs_channel_estimate,) if srs_channel_estimate is not None else None
            )
            key = _ul_receive_beamforming_key(raw, estimates)
            if self._receive_beamforming_key != key:
                self._receive_beamforming = _prepare_ul_receive_beamforming(
                    raw,
                    (self.config,),
                    (self.channel_matrix,),
                    srs_channel_estimates=estimates,
                )
                self._receive_beamforming_key = key
            if self._receive_beamforming is None:
                raise RuntimeError("UL receive beamformer was not prepared")
            grids = _apply_prepared_ul_receive_beamforming(
                raw, clean, self._receive_beamforming
            )
            raw, clean = grids.logical_raw, grids.logical_clean
        receiver = receive_pusch(
            config=self._detector_config(),
            raw_receive_grid=raw,
            dmrs_sequence=transmitted.transmit.trace["dmrs_sequence"],
            channel_estimators=self._channel_estimators,
            harq_llr_buffer=harq_llr_buffer,
            uci_route=self._uci_route,
            ldpc_decoder=self._ldpc_decoder,
            fast_decoder=self.policy.fidelity == "fast",
            input_projected=input_projected,
        )
        return PuschCaseResult(
            payload=transmitted.payload,
            transmit=transmitted.transmit,
            channel_matrix=self.channel_matrix,
            clean_receive_grid=clean,
            channel_noise=raw - clean,
            raw_receive_grid=raw,
            raw_prach_grid=raw_prach,
            receiver=receiver,
            rng_final_offset=rng_final_offset.clone(),
            harq_payload=transmitted.harq_payload,
            csi1_payload=transmitted.csi1_payload,
            csi2_payload=transmitted.csi2_payload,
            physical_receive_grid=physical_receive_grid,
        )

    def _receive(
        self,
        raw: torch.Tensor,
        transmit: PuschTxResult,
        *,
        harq_llr_buffer: torch.Tensor | None = None,
    ) -> PuschRxResult:
        if self._channel_estimator is None:
            raise RuntimeError("workflow was not prepared")
        dmrs = transmit.trace["dmrs_sequence"]
        graph_backend = (
            active_optimization_backend() in ("graph", "auto")
            and isinstance(raw, torch.Tensor)
            and raw.is_cuda
            and not self.config.receiver.ldpc_early_termination_enabled
            and self._ext_estimate_func is None
        )
        csi2_override = (
            configured_receiver_csi2_bit_length(self.config) if graph_backend else None
        )
        receiver_route = (
            getattr(self, "_receiver_uci_route", None)
            if graph_backend
            else self._uci_route
        )

        def receive(values: dict[str, torch.Tensor]) -> PuschRxResult:
            return receive_pusch(
                config=self._detector_config(),
                raw_receive_grid=values["raw"],
                dmrs_sequence=values["dmrs"],
                channel_estimators=self._channel_estimators,
                harq_llr_buffer=(
                    values["harq"] if harq_llr_buffer is not None else None
                ),
                uci_route=receiver_route,
                ldpc_decoder=getattr(self, "_ldpc_decoder", None),
                fast_decoder=(
                    getattr(getattr(self, "policy", None), "fidelity", "exact")
                    == "fast"
                ),
                effective_csi2_bits_override=csi2_override,
                harq_polar_decoder=getattr(self, "_harq_polar_decoder", None),
                csi1_polar_decoder=getattr(self, "_csi1_polar_decoder", None),
                csi2_polar_decoder=getattr(self, "_csi2_polar_decoder", None),
            )

        if not graph_backend:
            return receive({"raw": raw, "dmrs": dmrs, "harq": harq_llr_buffer})
        empty = torch.empty(0, dtype=raw.real.dtype, device=raw.device)
        values = {
            "raw": raw,
            "dmrs": dmrs,
            "harq": harq_llr_buffer if harq_llr_buffer is not None else empty,
        }
        key = (
            tuple(raw.shape),
            str(raw.dtype),
            self.config.coding.redundancy_version,
            tuple(values["harq"].shape),
        )
        runner = self._rx_graphs.get(key)
        if runner is None:
            runner = CudaGraphRunner(
                receive,
                telemetry=self.telemetry,
                warmup=active_graph_warmup(),
                allow_fallback=False,
                stream=self.context.stream,
            )
            self._rx_graphs[key] = runner
        return runner(values)

    def _run(self, inputs: torch.Tensor | None) -> PuschCaseResult:
        if (
            self._rng is None
            or self._channel_matrix is None
            or self._channel_estimator is None
        ):
            raise RuntimeError("workflow was not prepared")
        tx_timing = self.telemetry.begin_device_timing(
            "pusch.tx_seconds", self.context.device
        )
        (
            stream,
            reported_payload,
            transmit,
            harq_payload,
            csi1_payload,
            csi2_payload,
        ) = self._transmit(inputs)
        numerical_stage("stage.ue_phy")
        self.telemetry.end_device_timing(tx_timing)
        link_timing = self.telemetry.begin_device_timing(
            "pusch.link_seconds", self.context.device
        )
        self.components.ue_low_phy.transmit(transmit)
        link = self.components.radio_link.propagate(transmit)
        with rng_draw_site("pusch.force_receive_value"):
            ru_receive = self.components.phy_ru.receive(link, stream)
        clean = ru_receive.clean_grid
        noise = ru_receive.noise_grid
        raw = ru_receive.raw_grid
        raw_prach = ru_receive.raw_prach_grid
        clean = self.workspace.copy_from("clean_receive", clean)
        noise = self.workspace.copy_from("channel_noise", noise)
        raw = self.workspace.copy_from("raw_receive", raw)
        raw_prach = self.workspace.copy_from("raw_prach", raw_prach)
        self.telemetry.end_device_timing(link_timing)
        numerical_stage("stage.radio_link")
        numerical_stage("stage.phy_ru")
        ru_product = self.components.ru_fronthaul.project(raw)
        transported = self.components.transport.transfer(ru_product)
        du_product = self.components.du_fronthaul.project(transported)
        numerical_stage("stage.fronthaul")
        rx_timing = self.telemetry.begin_device_timing(
            "pusch.rx_seconds", self.context.device
        )
        receiver = self.components.phy_du.receive(du_product, transmit)
        self.telemetry.end_device_timing(rx_timing)
        numerical_stage("stage.phy_du")
        final_offset = self.workspace.copy_from("rng_final_offset", stream.offset)
        physical_receive_grid = (
            project_receive_grid(self.config, raw)
            if self.config.static_dynamic_beamforming_enabled
            else None
        )
        return PuschCaseResult(
            payload=reported_payload,
            transmit=transmit,
            channel_matrix=self.workspace.tensor("channel_matrix"),
            clean_receive_grid=clean,
            channel_noise=noise,
            raw_receive_grid=raw,
            raw_prach_grid=raw_prach,
            receiver=receiver,
            rng_final_offset=final_offset,
            harq_payload=harq_payload,
            csi1_payload=csi1_payload,
            csi2_payload=csi2_payload,
            physical_receive_grid=physical_receive_grid,
        )

    def _reset(self) -> None:
        for runner in self._rx_graphs.values():
            runner.reset()
        self._rx_graphs.clear()
        self._transmitter.reset()
        self._rng = None
        self._channel_matrix = None
        self._channel_estimator = None
        self._channel_estimators = ()
        self._uci_route = None
        self._receiver_uci_route = None
        self._harq_polar_decoder = None
        self._csi1_polar_decoder = None
        self._csi2_polar_decoder = None
        self._ldpc_decoder = None
        self._ldpc_decoders = {}
        self._components = None
        self._receive_beamforming_key = None
        self._receive_beamforming = None


class PuschMultiUePlan(PreparedPlan[None, PuschMultiUeResult]):
    """Compose LLS multi-UE TX/channel/shared-noise/RX on CUDA."""

    def __init__(
        self,
        configs: tuple[PuschCaseConfig, ...],
        policy: ExecutionPolicy,
        *,
        noise_rng_seed: int | None = None,
        absolute_channel_offsets: bool = False,
        harq_llr_buffers: tuple[torch.Tensor | None, ...] | None = None,
        context: DeviceContext | None = None,
        telemetry: RuntimeTelemetry | None = None,
        ext_estimate_func: Callable[..., torch.Tensor | None] | None = None,
    ) -> None:
        """Configure a prepared multi-UE PUSCH slot.

        Args:
            ext_estimate_func: Optional ``estimate(ls_pilots, *, config)`` callback
                for every PDU and joint UE-group estimator. A returned tensor
                replaces the estimate; None selects the configured built-in.
        """
        if len(configs) < 2:
            raise ValueError("multi-UE PUSCH requires at least two configurations")
        if policy.fidelity == "exact" and policy.precision != "fp64":
            raise ValueError("exact multi-UE PUSCH requires fp64")
        first = configs[0]
        if any(config.carrier != first.carrier for config in configs[1:]):
            raise ValueError("multi-UE PUSCH configurations must share one carrier")
        if any(
            type(config.channel) is not type(first.channel) for config in configs[1:]
        ):
            raise ValueError(
                "multi-UE PUSCH configurations must share a channel family"
            )
        if any(config.interference != first.interference for config in configs[1:]):
            raise ValueError("multi-UE PUSCH configurations must share interference")
        if any(
            config.force_receive_zero or config.force_receive_value
            for config in configs
        ):
            raise NotImplementedError("multi-UE forced receive inputs are not migrated")
        resolved_context = context or DeviceContext.create(policy, create_stream=True)
        super().__init__(policy, context=resolved_context, telemetry=telemetry)
        self.configs = configs
        self._ext_estimate_func = ext_estimate_func
        self._noise_rng_seed = noise_rng_seed
        self._absolute_channel_offsets = bool(absolute_channel_offsets)
        self._harq_llr_buffers = (
            harq_llr_buffers if harq_llr_buffers is not None else (None,) * len(configs)
        )
        if len(self._harq_llr_buffers) != len(configs):
            raise ValueError("multi-UE HARQ buffer count does not match PDU count")
        self._plans: tuple[PuschCasePlan, ...] = ()
        self._group_estimators: dict[int, tuple[PuschChannelEstimator, ...]] = {}
        self._phy_du_owner: PuschGroupedPhyDu | None = None
        self._receive_beamforming_key: tuple[object, ...] | None = None
        self._receive_beamforming: _PreparedUlReceiveBeamforming | None = None

    @property
    def graph_supported(self) -> bool:
        return self.context.device.type == "cuda" and not self.graph_blockers

    @property
    def graph_blockers(self) -> tuple[str, ...]:
        blockers = (
            ("LDPC early termination requires eager execution",)
            if any(
                config.receiver.ldpc_early_termination_enabled
                for config in self.configs
            )
            else ()
        )
        if self._ext_estimate_func is not None:
            blockers += ("custom channel estimator requires Python execution",)
        return blockers

    def _prepare(self) -> None:
        if self.graph_blockers and self.policy.mode in ("graph", "cuda_graph"):
            raise RuntimeError(self.graph_blockers[0])
        # LLS allocates UL channels per physical UE, not per PUSCH PDU.
        # Most multi-PDU cases have one PDU per UE, but TC7713 deliberately
        # assigns two disjoint-FDM PDUs to UE 0.  Both therefore traverse the
        # same Chan_UL[0] realization even though they belong to different
        # user groups.
        physical_ues = {
            ue_index: position
            for position, ue_index in enumerate(
                dict.fromkeys(config.ue_index for config in self.configs)
            )
        }
        matrix_offsets = self._physical_ue_matrix_offsets()
        plans: list[PuschCasePlan] = []
        route_cache: dict[tuple[object, ...], PuschUciRoute | None] = {}
        for source in self.configs:
            channel_index = physical_ues[source.ue_index]
            channel = self._channel_with_rng_offsets(
                source, channel_index, matrix_offsets[source.ue_index]
            )
            reuse_route = self.policy.fidelity == "fast"
            route = None
            if reuse_route:
                route_key = uci_route_key(source)
                if route_key not in route_cache:
                    route_cache[route_key] = prepare_uci_route(
                        source, device=self.context.device
                    )
                route = route_cache[route_key]
            plan = PuschCasePlan(
                replace(source, channel=channel),
                self.policy,
                context=self.context,
                telemetry=self.telemetry,
                prepared_uci_route=route,
                reuse_prepared_uci_route=reuse_route,
                ext_estimate_func=self._ext_estimate_func,
            )
            plan.prepare()
            plans.append(plan)
        self._plans = tuple(plans)
        grouped: dict[int, list[PuschCaseConfig]] = {}
        for plan in self._plans:
            grouped.setdefault(plan.config.ue_group_index, []).append(
                plan._detector_config()
            )
        for group_index, members in grouped.items():
            if len(members) == 1:
                continue
            joint = joint_group_config(tuple(members))
            self._group_estimators[group_index] = tuple(
                PuschChannelEstimator(
                    replace(
                        joint,
                        dmrs=replace(
                            joint.dmrs,
                            symbols=joint.dmrs.symbols[
                                position : position + joint.dmrs.max_length
                            ],
                        ),
                    ),
                    device=self.context.device,
                    complex_dtype=self.policy.complex_dtype,
                    fast=self.policy.fidelity == "fast",
                    ext_estimate_func=self._ext_estimate_func,
                )
                for position in range(0, len(joint.dmrs.symbols), joint.dmrs.max_length)
            )
        self._phy_du_owner = PuschGroupedPhyDu(
            self._group_estimators,
            fast_decoder=self.policy.fidelity == "fast",
        )

    def _physical_ue_matrix_offsets(self) -> dict[int, int]:
        """Assign one matrix RNG span per physical UE, skipping identity links."""
        first = self.configs[0]
        matrix_stride = 2 * (
            first.channel.input_antennas * first.channel.output_antennas
        )
        matrix_offsets: dict[int, int] = {}
        matrix_offset = 0
        for source in self.configs:
            if source.ue_index not in matrix_offsets:
                matrix_offsets[source.ue_index] = matrix_offset
                if not (
                    isinstance(source.channel, AwgnChannelConfig)
                    and source.channel.channel_type == "P2P"
                ):
                    matrix_offset += matrix_stride
        return matrix_offsets

    def _channel_with_rng_offsets(
        self, source: PuschCaseConfig, channel_index: int, matrix_offset: int
    ) -> AwgnChannelConfig | TdlChannelConfig | CdlChannelConfig:
        """Apply physical-UE RNG offsets unless the slot already resolved them."""
        channel = source.channel
        if self._absolute_channel_offsets:
            return channel
        if isinstance(channel, TdlChannelConfig):
            phase_stride = 2 * channel.phase_uniform_count
            channel = replace(
                channel,
                ul_phase_rng_offset=(
                    channel.ul_phase_rng_offset + channel_index * phase_stride
                ),
                dl_phase_rng_offset=(
                    channel.dl_phase_rng_offset + channel_index * phase_stride
                ),
                payload_rng_offset=(
                    channel.payload_rng_offset + channel_index * phase_stride
                ),
            )
        else:
            channel = replace(
                channel,
                matrix_rng_offset=channel.matrix_rng_offset + matrix_offset,
            )
        return channel

    @property
    def phy_du_component(self) -> PuschGroupedPhyDu:
        if self._phy_du_owner is None:
            raise RuntimeError("workflow was not prepared")
        return self._phy_du_owner

    @property
    def user_plans(self) -> tuple[PuschCasePlan, ...]:
        """Prepared per-PDU plans used by a containing mixed-slot plan."""

        if not self._plans:
            raise RuntimeError("workflow was not prepared")
        return self._plans

    def configure_harq(
        self,
        redundancy_versions: tuple[int, ...],
        llr_buffers: tuple[torch.Tensor | None, ...],
    ) -> None:
        """Update per-UE auto-HARQ state without rebuilding shared PHY state."""

        if len(redundancy_versions) != len(self._plans):
            raise ValueError("HARQ redundancy-version inventory does not match")
        if len(llr_buffers) != len(self._plans):
            raise ValueError("HARQ LLR-buffer inventory does not match")
        for plan, rv in zip(self._plans, redundancy_versions, strict=True):
            plan.configure_redundancy_version(rv)
        self.configs = tuple(plan.config for plan in self._plans)
        self._harq_llr_buffers = llr_buffers

    def configure_slot(self, frame_slot_index: int) -> None:
        """Advance every scheduled PUSCH PDU to the same frame slot."""

        for plan in self._plans:
            plan.configure_slot(frame_slot_index)
        self.configs = tuple(plan.config for plan in self._plans)

    def prepare_receive_grids(
        self,
        raw: torch.Tensor,
        clean: torch.Tensor,
        *,
        srs_channel_estimates: tuple[torch.Tensor, ...] | None = None,
    ) -> PuschReceiveGrids:
        """Apply the slot-shared LLS UL receive-beamforming boundary."""

        if not self._plans:
            raise RuntimeError("workflow was not prepared")
        key = _ul_receive_beamforming_key(raw, srs_channel_estimates)
        if self._receive_beamforming_key != key:
            self._receive_beamforming = _prepare_ul_receive_beamforming(
                raw,
                self.configs,
                tuple(plan.channel_matrix for plan in self._plans),
                srs_channel_estimates=srs_channel_estimates,
            )
            self._receive_beamforming_key = key
        if self._receive_beamforming is None:
            return PuschReceiveGrids(
                physical_raw=raw,
                physical_clean=clean,
                logical_raw=raw,
                logical_clean=clean,
            )
        return _apply_prepared_ul_receive_beamforming(
            raw, clean, self._receive_beamforming
        )

    def receive_shared(
        self,
        transmitted: tuple[PuschSharedTransmit, ...],
        *,
        clean: torch.Tensor,
        raw: torch.Tensor,
        raw_prach: torch.Tensor,
        rng_final_offset: torch.Tensor,
        srs_channel_estimates: tuple[torch.Tensor, ...] | None = None,
        receive_grids: PuschReceiveGrids | None = None,
        input_projected: bool = False,
    ) -> PuschMultiUeResult:
        """Run grouped PUSCH RX after shared ULMIX link/RU composition."""

        if len(transmitted) != len(self._plans):
            raise ValueError("PUSCH mixed TX inventory does not match its PDUs")
        grids = receive_grids or self.prepare_receive_grids(
            raw, clean, srs_channel_estimates=srs_channel_estimates
        )
        physical_receive_grid = grids.logical_raw
        raw_grid, clean_grid = grids.logical_raw, grids.logical_clean
        receiver_values, group_frontends = self.phy_du_component.receive(
            raw_grid,
            tuple(
                PuschRxUserContext(
                    config=plan._detector_config(),
                    transmit=value.transmit,
                    estimators=plan._channel_estimators,
                    harq_llr_buffer=self._harq_llr_buffers[index],
                    uci_route=plan._uci_route,
                    ldpc_decoder=plan._ldpc_decoder,
                )
                for index, (plan, value) in enumerate(
                    zip(self._plans, transmitted, strict=True)
                )
            ),
            input_projected=input_projected,
        )
        users = tuple(
            PuschCaseResult(
                payload=value.payload,
                transmit=value.transmit,
                channel_matrix=plan.channel_matrix,
                clean_receive_grid=clean_grid,
                channel_noise=raw_grid - clean_grid,
                raw_receive_grid=raw_grid,
                raw_prach_grid=raw_prach,
                receiver=receiver_values[index],
                rng_final_offset=rng_final_offset.clone(),
                harq_payload=value.harq_payload,
                csi1_payload=value.csi1_payload,
                csi2_payload=value.csi2_payload,
                physical_receive_grid=(
                    physical_receive_grid
                    if self.configs[0].static_dynamic_beamforming_enabled
                    else None
                ),
            )
            for index, (plan, value) in enumerate(
                zip(self._plans, transmitted, strict=True)
            )
        )
        return PuschMultiUeResult(
            users=users,
            clean_receive_grid=clean_grid,
            channel_noise=raw_grid - clean_grid,
            raw_receive_grid=raw_grid,
            raw_prach_grid=raw_prach,
            rng_final_offset=rng_final_offset.clone(),
            group_frontends=tuple(group_frontends),
        )

    def _run(self, inputs: None) -> PuschMultiUeResult:
        if inputs is not None:
            raise ValueError("multi-UE explicit payload input is not implemented")
        if not self._plans:
            raise RuntimeError("workflow was not prepared")
        # UEtransmitter consumes one MATLAB global Threefry stream. UL-SCH
        # resets it per data PDU, while a UCI-only PDU inherits the state left
        # by channel initialization or the preceding UE.
        shared_stream = ThreefryStream(
            self.configs[0].channel.rng_seed, device=self.context.device
        )
        initial_offsets = []
        for plan in self._plans:
            configured_channel = plan.config.channel
            initial_offsets.append(
                configured_channel.payload_rng_offset
                if isinstance(configured_channel, TdlChannelConfig)
                else configured_channel.matrix_rng_offset
                + (
                    0
                    if isinstance(configured_channel, AwgnChannelConfig)
                    and configured_channel.channel_type == "P2P"
                    else 2
                    * configured_channel.input_antennas
                    * configured_channel.output_antennas
                )
            )
        shared_stream.seek(max(initial_offsets))
        prepared = [
            plan._transmit(None, shared_stream=shared_stream) for plan in self._plans
        ]
        numerical_stage("stage.ue_phy")
        clean: torch.Tensor | None = None
        for plan, values in zip(self._plans, prepared, strict=True):
            transmit = values[2]
            plan.components.ue_low_phy.transmit(transmit)
            current = plan.components.radio_link.propagate(transmit).clean
            clean = current if clean is None else clean + current
        assert clean is not None
        noise_stream = prepared[-1][0]
        if self._noise_rng_seed is not None:
            # Auto-HARQ reuses each UE's scheduled payload and resets the
            # shared MATLAB stream at the final UE's per-slot seed before
            # adding the common UL noise realization.
            noise_stream.reset(self._noise_rng_seed)
        # LLS selects the shared AWGN SNR from Chan_UL[0], while the stream
        # continues from the final UE transmitter's explicit RNG reset.
        channel = self._plans[0].config.channel
        ru_receive = self._plans[0].components.phy_ru.receive(
            PuschLinkSignal(clean, channel.time_domain), noise_stream
        )
        clean_grid = ru_receive.clean_grid
        raw_grid = ru_receive.raw_grid
        raw_prach = ru_receive.raw_prach_grid
        raw_grid, clean_grid = _apply_ul_receive_beamforming(
            noisy=raw_grid,
            clean=clean_grid,
            configs=self.configs,
            channel_matrices=tuple(plan._channel_matrix for plan in self._plans),
        )
        channel_noise = raw_grid - clean_grid
        final_offset = noise_stream.offset.clone()
        numerical_stage("stage.radio_link")
        numerical_stage("stage.phy_ru")
        ru_product = self._plans[0].components.ru_fronthaul.project(raw_grid)
        transported = self._plans[0].components.transport.transfer(ru_product)
        raw_grid = self._plans[0].components.du_fronthaul.project(transported)
        numerical_stage("stage.fronthaul")
        receiver_values, group_frontends = self.phy_du_component.receive(
            raw_grid,
            tuple(
                PuschRxUserContext(
                    config=plan._detector_config(),
                    transmit=prepared[index][2],
                    estimators=plan._channel_estimators,
                    harq_llr_buffer=self._harq_llr_buffers[index],
                    uci_route=plan._uci_route,
                    ldpc_decoder=plan._ldpc_decoder,
                )
                for index, plan in enumerate(self._plans)
            ),
        )
        numerical_stage("stage.phy_du")

        users: list[PuschCaseResult] = []
        physical_receive_grid = (
            project_receive_grid(self.configs[0], raw_grid)
            if self.configs[0].static_dynamic_beamforming_enabled
            else None
        )
        for index, (plan, values) in enumerate(zip(self._plans, prepared, strict=True)):
            _, payload, transmit, harq, csi1, csi2 = values
            matrix = plan._channel_matrix
            assert matrix is not None
            users.append(
                PuschCaseResult(
                    payload=payload,
                    transmit=transmit,
                    channel_matrix=matrix,
                    clean_receive_grid=clean_grid,
                    channel_noise=channel_noise,
                    raw_receive_grid=raw_grid,
                    raw_prach_grid=raw_prach,
                    receiver=receiver_values[index],
                    rng_final_offset=final_offset,
                    harq_payload=harq,
                    csi1_payload=csi1,
                    csi2_payload=csi2,
                    physical_receive_grid=physical_receive_grid,
                )
            )
        return PuschMultiUeResult(
            users=tuple(users),
            clean_receive_grid=clean_grid,
            channel_noise=channel_noise,
            raw_receive_grid=raw_grid,
            raw_prach_grid=raw_prach,
            rng_final_offset=final_offset,
            group_frontends=tuple(group_frontends),
        )

    def _reset(self) -> None:
        for plan in self._plans:
            plan.reset()
        self._plans = ()
        self._group_estimators = {}
        self._phy_du_owner = None
        self._receive_beamforming_key = None
        self._receive_beamforming = None
