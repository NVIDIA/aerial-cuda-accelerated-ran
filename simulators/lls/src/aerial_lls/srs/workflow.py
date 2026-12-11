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

"""Prepared GPU SRS TX/channel/fronthaul/RX workflow."""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch

from aerial_lls.channel import (
    CdlRealization,
    add_awgn,
    add_awgn_torch,
    apply_cdl_channel,
    apply_flat_channel,
    apply_time_impairments,
    bfp_roundtrip,
    complex_fp16nv,
    derive_cdl_realization,
    reshape_fortran,
)
from aerial_lls.channel.cdl_parameters import CDL_PARAM
from aerial_lls.common import ofdm_demodulate, ofdm_modulate
from aerial_lls.fronthaul import ContentKind, FronthaulTransfer
from aerial_lls.runtime import (
    DeviceContext,
    ExecutionPolicy,
    PreparedPlan,
    RuntimeTelemetry,
    ThreefryStream,
    UplinkOwnerComponents,
    numerical_stage,
    rng_draw_site,
)
from aerial_lls.runtime.channel_graph_cache import (
    execute_channel_graph,
    prepared_channel_value,
)
from aerial_lls.runtime.numerical_policy import active_optimization_backend

from .cdl_channel import SrsCdlConfig, project_srs_cdl_channel
from .config import SrsCarrierConfig as _SrsCarrierConfig
from .config import SrsCaseConfig
from .cuphy_receiver import detect_srs_cuphy, detect_srs_cuphy_reference
from .receiver import SrsDetection, detect_srs
from .receiver_tables import derive_srs_receiver_tables
from .rkhs import RkhsSrsScratch
from .transmitter import SrsTransmitResult, transmit_srs

_SRS_RX_GRAPH_ROLES = frozenset({"primary", "noisy", "clean_reference"})


def _srs_rx_graph_key(
    config: SrsCaseConfig,
    detector: torch.Tensor,
    *,
    allow_compact: bool,
    graph_role: str,
) -> tuple[object, ...]:
    """Identify one semantically independent SRS receiver output owner."""

    if graph_role not in _SRS_RX_GRAPH_ROLES:
        raise ValueError(f"unsupported SRS receiver graph role {graph_role!r}")
    return (
        "srs.rx",
        graph_role,
        config.case_id,
        config.slot_index,
        allow_compact,
        getattr(getattr(config, "algorithm", None), "report_physical_phase", False),
        tuple(detector.shape),
        str(detector.dtype),
    )


@dataclass(frozen=True, slots=True)
class SrsCaseResult:
    config: SrsCaseConfig
    transmitters: tuple[SrsTransmitResult, ...]
    channel_matrices: tuple[torch.Tensor, ...]
    clean_receive: torch.Tensor
    noise: torch.Tensor
    raw_receive: torch.Tensor
    raw_prach_receive: torch.Tensor
    detector_input: torch.Tensor
    cuphy_outputs: tuple[object, ...]
    artifact_cuphy_outputs: tuple[object, ...] | None
    cuphy_parameters: tuple[object, ...]
    cuphy_cell_parameters: object
    cuphy_detector_input: torch.Tensor
    detections: tuple[SrsDetection, ...]
    rng_final_offset: torch.Tensor
    estimate_generation: int

    @property
    def analysis(self):
        from aerial_lls.sim.analysis import analyze_result

        return analyze_result(self, channel="srs")

    @property
    def passed(self) -> bool:
        if self.config.force_receive_zero:
            return True
        return all(value.detected for value in self.detections)


@dataclass(frozen=True, slots=True)
class SrsRuReceive:
    clean: torch.Tensor
    noise: torch.Tensor
    raw: torch.Tensor
    raw_prach: torch.Tensor


@dataclass(frozen=True, slots=True)
class SrsFronthaulReceive:
    clean: torch.Tensor
    noise: torch.Tensor
    raw: torch.Tensor
    detector: torch.Tensor
    transfer: FronthaulTransfer


@dataclass(frozen=True, slots=True)
class SrsSlotInput:
    """Select one slot while retaining the case-local prepared resources."""

    slot_index: int
    rng_slot_index: int

    def __post_init__(self) -> None:
        if self.slot_index < 0:
            raise ValueError("SRS slot index must be nonnegative")
        if self.rng_slot_index < 0:
            raise ValueError("SRS RNG slot index must be nonnegative")


def _ofdm(config: SrsCaseConfig) -> dict[str, int]:
    carrier = config.carrier
    return dict(
        fft_size=carrier.fft_size,
        cp_long=carrier.cp_long,
        cp_short=carrier.cp_short,
        numerology=carrier.numerology,
        slot_index=config.slot_index,
    )


def _matrix_setup_end_offset(config: SrsCaseConfig, cdl_links: tuple) -> int:
    """Return the Threefry offset after setup of every scheduled SRS link."""

    cdl_draws = 2 * len(CDL_PARAM["DPA_B"]) * 20 * 4 * 2
    return config.execution_compatibility.initial_matrix_rng_offset + sum(
        cdl_draws
        if link is not None
        else 2 * channel.input_antennas * channel.output_antennas
        for channel, link in zip(config.channels, cdl_links, strict=True)
    )


def _count_srs_noise_rng_draws_before_slot(
    config: SrsCaseConfig, carrier: _SrsCarrierConfig, rng_slot_index: int
) -> int:
    """Count AWGN RNG draws consumed by the radio slots preceding this input."""
    if config.time_domain_simulation:
        preceding = sum(
            (
                carrier.samples_per_slot(_slot) * (2 * carrier.gnb_antennas)
                for _slot in range(rng_slot_index)
            )
        )
    else:
        preceding = (
            rng_slot_index
            * 2
            * carrier.gnb_antennas
            * (carrier.subcarriers * 14 + 1668)
        )
    return preceding


class SrsCasePlan(PreparedPlan[SrsSlotInput | None, SrsCaseResult]):
    def __init__(
        self,
        config: SrsCaseConfig,
        policy: ExecutionPolicy,
        *,
        context: DeviceContext | None = None,
        telemetry: RuntimeTelemetry | None = None,
        external_receive_only: bool = False,
    ) -> None:
        if policy.mode == "compiled":
            raise ValueError("SRS compiled execution is not accepted")
        if policy.fidelity == "exact" and (
            policy.precision != "fp64" or policy.resolved_noise_backend != "threefry"
        ):
            raise ValueError("exact SRS requires fp64 and Threefry noise")
        super().__init__(policy, context=context, telemetry=telemetry)
        self.config = config
        self._external_receive_only = external_receive_only
        self._matrices: tuple[torch.Tensor, ...] = ()
        self._cdl_links: tuple[tuple[SrsCdlConfig, CdlRealization] | None, ...] = ()
        self._stream = ThreefryStream(config.rng_seed, device=self.context.device)
        self._torch_generator: torch.Generator | None = None
        self._rkhs_scratch: RkhsSrsScratch | None = None
        self.owner_components = UplinkOwnerComponents.create(config.ue_count)

    @property
    def graph_supported(self) -> bool:
        return self.context.device.type == "cuda"

    @property
    def graph_blockers(self) -> tuple[str, ...]:
        return ()

    def _prepare(self) -> None:
        matrices = []
        cdl_links = []
        for channel in self.config.channels:
            if channel.channel_type != "AWGN":
                if self._external_receive_only:
                    cdl_links.append(None)
                elif (
                    channel.channel_type == "CDL"
                    and self.config.algorithm.estimator in (1, 2)
                ):
                    projected = project_srs_cdl_channel(channel, self.config.carrier)
                    cdl_links.append(
                        (
                            projected,
                            derive_cdl_realization(
                                projected,
                                device=self.context.device,
                                dtype=self.policy.complex_dtype,
                            ),
                        )
                    )
                else:
                    raise NotImplementedError("unsupported local SRS fading channel")
                matrices.append(
                    torch.empty(
                        (0,),
                        dtype=self.policy.complex_dtype,
                        device=self.context.device,
                    )
                )
                continue
            cdl_links.append(None)
            stream = ThreefryStream(channel.rng_seed, device=self.context.device)
            stream.seek(channel.matrix_rng_offset)
            with rng_draw_site("srs.channel.awgn.matrix"):
                phases = reshape_fortran(
                    stream.rand(channel.input_antennas * channel.output_antennas),
                    (channel.input_antennas, channel.output_antennas),
                ).to(self.policy.real_dtype)
            matrices.append(
                torch.polar(torch.ones_like(phases), 2 * torch.pi * phases).to(
                    self.policy.complex_dtype
                )
            )
        self._matrices = tuple(matrices)
        self._cdl_links = tuple(cdl_links)
        shape = (self.config.carrier.subcarriers, 14, self.config.carrier.gnb_antennas)
        for name in ("clean_receive", "noise", "raw_receive", "detector_input"):
            self.workspace.reserve(name, shape, dtype=self.policy.complex_dtype)
        if (
            self.config.algorithm.estimator == 1
            and self.config.carrier.gnb_antennas == 64
        ):
            rkhs_shape = (3, 3, 3, 4, 8, 1024)
            self._rkhs_scratch = RkhsSrsScratch(
                rx=self.workspace.reserve(
                    "srs_rkhs_rx", (816, 4, 8), dtype=torch.complex64
                ),
                rx_cast=self.workspace.reserve(
                    "srs_rkhs_rx_cast", (816, 4, 8), dtype=self.policy.complex_dtype
                ),
                impulse=self.workspace.reserve(
                    "srs_rkhs_impulse", rkhs_shape, dtype=self.policy.complex_dtype
                ),
                reconstructed=self.workspace.reserve(
                    "srs_rkhs_reconstructed",
                    rkhs_shape,
                    dtype=self.policy.complex_dtype,
                ),
            )
        tx_shape = (
            self.config.carrier.subcarriers,
            14,
            self.config.carrier.ue_antennas,
        )
        for index in range(self.config.ue_count):
            self.workspace.reserve(
                f"srs_tx_grid_{index}", tx_shape, dtype=self.policy.complex_dtype
            )
        if self.policy.resolved_noise_backend == "torch":
            self._torch_generator = torch.Generator(device=self.context.device)
            self._torch_generator.manual_seed(self.config.rng_seed)

    def transmit_shared(
        self,
        config: SrsCaseConfig | None = None,
    ) -> tuple[SrsTransmitResult, ...]:
        """Run only SRS TX for a containing mixed-slot transaction."""

        if not self.prepared:
            raise RuntimeError("SRS plan must be prepared before mixed TX")
        current = self.config if config is None else config
        outputs = []
        for index, pdu in enumerate(current.pdus[: current.ue_count]):
            prepared = prepared_channel_value(
                self,
                ("srs.tx", index, current.slot_index),
                lambda current_pdu=pdu: self.owner_components.ue_high_phy[
                    current_pdu.ue_index
                ].run(
                    "transmit",
                    transmit_srs,
                    current_pdu,
                    current.carrier,
                    slot_index=current.slot_index,
                    device=self.context.device,
                    dtype=self.policy.complex_dtype,
                ),
            )
            anchor = self.workspace.tensor(f"srs_tx_grid_{index}")

            def transmit(value, current_pdu=pdu, static=prepared):
                value.copy_(static.grid)
                return SrsTransmitResult(
                    pdu=current_pdu,
                    grid=value,
                    frequencies=static.frequencies,
                    sequences=static.sequences,
                )

            outputs.append(
                execute_channel_graph(
                    self,
                    ("srs.tx", index, current.slot_index),
                    transmit,
                    anchor,
                    accepted_auto=True,
                    stable_inputs=True,
                )
            )
        return tuple(outputs)  # type: ignore[return-value]

    def receive_shared(
        self,
        transmitters: tuple[SrsTransmitResult, ...],
        *,
        clean: torch.Tensor,
        raw: torch.Tensor,
        raw_prach: torch.Tensor,
        rng_final_offset: torch.Tensor,
    ) -> SrsCaseResult:
        fronthaul = self._project_fronthaul(clean, raw)
        return self.owner_components.phy_du.run(
            "receive",
            self._detect_accepted,
            transmitters,
            fronthaul,
            raw_prach=raw_prach,
            rng_final_offset=rng_final_offset,
            allow_compact=True,
        )  # type: ignore[return-value]

    def receive_detector_input(
        self,
        transmitters: tuple[SrsTransmitResult, ...],
        *,
        clean: torch.Tensor,
        raw: torch.Tensor,
        detector: torch.Tensor,
        raw_prach: torch.Tensor,
        rng_final_offset: torch.Tensor,
        graph_role: str = "primary",
    ) -> SrsCaseResult:
        """Receive an already projected RUNSIM/captured-sample DU grid."""

        if not self.prepared:
            raise RuntimeError("SRS plan must be prepared before detector RX")
        fronthaul = SrsFronthaulReceive(
            clean=clean,
            noise=raw - clean,
            raw=raw,
            detector=detector,
            transfer=FronthaulTransfer.logical_identity(
                detector,
                direction="ul",
                content=ContentKind.REFERENCE,
                axes=("subcarrier", "symbol", "antenna"),
            ),
        )
        return self.owner_components.phy_du.run(
            "receive",
            self._detect_accepted,
            transmitters,
            fronthaul,
            raw_prach=raw_prach,
            rng_final_offset=rng_final_offset,
            allow_compact=False,
            graph_role=graph_role,
        )  # type: ignore[return-value]

    def _project_fronthaul(
        self,
        clean: torch.Tensor,
        raw: torch.Tensor,
        noise: torch.Tensor | None = None,
    ) -> SrsFronthaulReceive:
        if not self.prepared:
            raise RuntimeError("SRS plan must be prepared before fronthaul RX")
        dtype = self.policy.complex_dtype
        shared_raw = torch.zeros_like(raw) if self.config.force_receive_zero else raw

        def ru_projection() -> torch.Tensor:
            detector = complex_fp16nv(shared_raw, 2).to(dtype)
            if self.config.bfp_width and self.config.bfp_width != 16:
                detector = bfp_roundtrip(
                    detector,
                    iq_width=self.config.bfp_width,
                    maximum_resource_elements=self.config.carrier.subcarriers,
                )
            return complex_fp16nv(detector, 2).to(dtype)

        detector = self.owner_components.ru_fronthaul.run("project", ru_projection)
        detector = self.owner_components.transport.run(
            "transfer", lambda value=detector: value
        )

        def du_projection() -> SrsFronthaulReceive:
            return SrsFronthaulReceive(
                clean=self.workspace.copy_from("clean_receive", clean),
                noise=self.workspace.copy_from(
                    "noise", shared_raw - clean if noise is None else noise
                ),
                raw=self.workspace.copy_from("raw_receive", shared_raw),
                detector=self.workspace.copy_from("detector_input", detector),
                transfer=FronthaulTransfer.logical_identity(
                    detector,
                    direction="ul",
                    content=ContentKind.REFERENCE,
                    axes=("subcarrier", "symbol", "antenna"),
                ),
            )

        return self.owner_components.du_fronthaul.run("project", du_projection)  # type: ignore[return-value]

    def _detect_accepted(
        self,
        transmitters: tuple[SrsTransmitResult, ...],
        fronthaul: SrsFronthaulReceive,
        *,
        raw_prach: torch.Tensor,
        rng_final_offset: torch.Tensor,
        allow_compact: bool,
        config: SrsCaseConfig | None = None,
        graph_role: str = "primary",
    ) -> SrsCaseResult:
        current = self.config if config is None else config
        expected = current.pdus[: current.ue_count]
        if len(transmitters) != len(expected):
            raise ValueError("SRS RX inventory does not match its PDUs")

        def detect(values):
            if allow_compact and current.compact_performance:
                cuphy_outputs = ()
                cuphy_parameters = ()
                cuphy_cell = None
                cuphy_input = values
            else:
                cuphy_outputs, cuphy_parameters, cuphy_cell, cuphy_input = (
                    detect_srs_cuphy(
                        values,
                        current,
                        derive_srs_receiver_tables(),
                        rkhs_graph_owner=(
                            self
                            if current.algorithm.estimator in (1, 2)
                            and active_optimization_backend() in ("graph", "auto")
                            else None
                        ),
                        rkhs_scratch=self._rkhs_scratch,
                    )
                )
            detections = tuple(
                detect_srs(values, tx, current.carrier) for tx in transmitters
            )
            return (
                cuphy_outputs,
                cuphy_parameters,
                cuphy_cell,
                cuphy_input,
                detections,
            )

        if current.algorithm.estimator in (1, 2):
            # RKHS and DFT own graphs per independent receive block. Capturing
            # all blocks in one receiver graph grows with the UE count and can
            # exhaust the graph's replay resources in mMIMO configurations.
            (cuphy_outputs, cuphy_parameters, cuphy_cell, cuphy_input, detections) = (
                detect(fronthaul.detector)
            )
        else:
            (cuphy_outputs, cuphy_parameters, cuphy_cell, cuphy_input, detections) = (
                execute_channel_graph(
                    self,
                    _srs_rx_graph_key(
                        current,
                        fronthaul.detector,
                        allow_compact=allow_compact,
                        graph_role=graph_role,
                    ),
                    detect,
                    fronthaul.detector,
                    accepted_auto=True,
                )
            )
        artifact_cuphy_outputs = None
        if (
            not allow_compact
            and self.policy.fidelity == "exact"
            and current.artifact_reference_requested
            and current.execution_compatibility.artifact_receiver == "reference"
        ):
            artifact_cuphy_outputs = detect_srs_cuphy_reference(
                fronthaul.detector.detach().cpu().numpy(),
                current,
                derive_srs_receiver_tables(),
            )
        return SrsCaseResult(
            config=current,
            transmitters=transmitters,
            channel_matrices=self._matrices,
            clean_receive=fronthaul.clean,
            noise=fronthaul.noise,
            raw_receive=fronthaul.raw,
            raw_prach_receive=raw_prach,
            detector_input=fronthaul.detector,
            cuphy_outputs=cuphy_outputs,
            artifact_cuphy_outputs=artifact_cuphy_outputs,
            cuphy_parameters=cuphy_parameters,
            cuphy_cell_parameters=cuphy_cell,
            cuphy_detector_input=cuphy_input,
            detections=detections,
            rng_final_offset=rng_final_offset.clone(),
            estimate_generation=self.result_generation,
        )

    def _run(self, inputs: SrsSlotInput | None) -> SrsCaseResult:
        if self._external_receive_only:
            raise RuntimeError(
                "receive-only SRS plan cannot execute its local TX/channel path"
            )
        return self._run_accepted_numerical(inputs)

    def _receive_srs_frequency_domain_ru(
        self,
        carrier: _SrsCarrierConfig,
        device: torch.device,
        dtype: torch.dtype,
        link_outputs: list[torch.Tensor],
        config: SrsCaseConfig,
        rng_slot_index: int,
    ) -> SrsRuReceive:
        """Combine frequency-domain SRS links and draw the existing RU noise grids."""
        clean = torch.zeros(
            (carrier.subcarriers, 14, carrier.gnb_antennas), dtype=dtype, device=device
        )
        for value in link_outputs:
            clean += value
        if self.policy.resolved_noise_backend == "threefry":
            (noise, raw) = add_awgn(
                clean,
                config.channels[0].snr_db,
                self._stream,
                draw_site="srs.channel.awgn.noise",
            )
        else:
            assert self._torch_generator is not None
            self._torch_generator.manual_seed(config.rng_seed + rng_slot_index)
            (noise, raw) = add_awgn_torch(
                clean, config.channels[0].snr_db, self._torch_generator
            )
        prach_clean = torch.zeros(
            (1668, carrier.gnb_antennas), dtype=dtype, device=device
        )
        if self.policy.resolved_noise_backend == "threefry":
            (_prach_noise, raw_prach) = add_awgn(
                prach_clean,
                config.channels[0].snr_db,
                self._stream,
                draw_site="srs.channel.prach_noise",
            )
        else:
            assert self._torch_generator is not None
            (_prach_noise, raw_prach) = add_awgn_torch(
                prach_clean, config.channels[0].snr_db, self._torch_generator
            )
        return SrsRuReceive(clean=clean, noise=noise, raw=raw, raw_prach=raw_prach)

    def _receive_srs_time_domain_ru(
        self,
        samples,
        carrier: _SrsCarrierConfig,
        dtype: torch.dtype,
        device: torch.device,
        link_outputs: list[torch.Tensor],
        config: SrsCaseConfig,
        rng_slot_index: int,
        params,
    ) -> SrsRuReceive:
        """Combine time-domain SRS links, draw the existing RU noise, and demodulate."""
        clean_samples = torch.zeros(
            (samples, carrier.gnb_antennas), dtype=dtype, device=device
        )
        for value in link_outputs:
            clean_samples += value
        if self.policy.resolved_noise_backend == "threefry":
            (noise_samples, raw_samples) = add_awgn(
                clean_samples,
                config.channels[0].snr_db,
                self._stream,
                draw_site="srs.channel.awgn.noise",
            )
        else:
            assert self._torch_generator is not None
            self._torch_generator.manual_seed(config.rng_seed + rng_slot_index)
            (noise_samples, raw_samples) = add_awgn_torch(
                clean_samples, config.channels[0].snr_db, self._torch_generator
            )
        demod = dict(subcarriers=carrier.subcarriers, symbols_per_slot=14, **params)
        return SrsRuReceive(
            clean=ofdm_demodulate(clean_samples, **demod),
            noise=ofdm_demodulate(noise_samples, **demod),
            raw=ofdm_demodulate(raw_samples, **demod),
            raw_prach=torch.empty(
                (0, carrier.gnb_antennas), dtype=dtype, device=device
            ),
        )

    def _run_accepted_numerical(self, inputs: SrsSlotInput | None) -> SrsCaseResult:
        config = (
            self.config
            if inputs is None
            else replace(self.config, slot_index=inputs.slot_index)
        )
        rng_slot_index = config.slot_index if inputs is None else inputs.rng_slot_index
        carrier = config.carrier
        device = self.context.device
        dtype = self.policy.complex_dtype
        matrix_end = _matrix_setup_end_offset(config, self._cdl_links)
        self._stream.reset(config.rng_seed)
        preceding = _count_srs_noise_rng_draws_before_slot(
            config, carrier, rng_slot_index
        )
        self._stream.seek(matrix_end + preceding)
        transmitters = self.transmit_shared(config)
        numerical_stage("stage.ue_phy")
        params = _ofdm(config)
        link_outputs = []
        if config.time_domain_simulation:
            samples = carrier.samples_per_slot(config.slot_index)
            for index, (tx, channel, matrix, cdl_link) in enumerate(
                zip(
                    transmitters,
                    config.channels,
                    self._matrices,
                    self._cdl_links,
                    strict=True,
                )
            ):
                waveform = self.owner_components.ue_low_phy[index].run(
                    "transmit",
                    ofdm_modulate,
                    tx.grid,
                    **params,
                    samples_per_slot=samples,
                )

                def propagate(
                    value=waveform, current=channel, truth=matrix, link=cdl_link
                ):
                    if link is not None:
                        channel_config, realization = link
                        received, _state = apply_cdl_channel(
                            value,
                            realization,
                            channel_config,
                            current_time_seconds=config.slot_index
                            / config.carrier.slots_per_frame
                            / 100,
                        )
                        return received
                    received = apply_flat_channel(value, truth, gain=current.gain)
                    return apply_time_impairments(
                        received,
                        delay_seconds=current.delay_seconds,
                        cfo_hz=current.cfo_hz,
                        sample_period_seconds=carrier.sample_period_seconds,
                    )

                link_outputs.append(
                    self.owner_components.radio_links[index].run("propagate", propagate)
                )
        else:
            if any(link is not None for link in self._cdl_links):
                raise ValueError("CDL SRS requires time-domain execution")
            for index, (tx, channel, matrix) in enumerate(
                zip(transmitters, config.channels, self._matrices, strict=True)
            ):
                grid = self.owner_components.ue_low_phy[index].run(
                    "transmit", lambda value=tx.grid: value
                )
                link_outputs.append(
                    self.owner_components.radio_links[index].run(
                        "propagate", apply_flat_channel, grid, matrix, gain=channel.gain
                    )
                )
        numerical_stage("stage.radio_link")

        def receive_ru() -> SrsRuReceive:
            if config.time_domain_simulation:
                return self._receive_srs_time_domain_ru(
                    samples,
                    carrier,
                    dtype,
                    device,
                    link_outputs,
                    config,
                    rng_slot_index,
                    params,
                )
            return self._receive_srs_frequency_domain_ru(
                carrier=carrier,
                device=device,
                dtype=dtype,
                link_outputs=link_outputs,
                config=config,
                rng_slot_index=rng_slot_index,
            )

        ru = self.owner_components.phy_ru.run("receive", receive_ru)
        numerical_stage("stage.phy_ru")
        fronthaul = self._project_fronthaul(ru.clean, ru.raw, ru.noise)
        numerical_stage("stage.fronthaul")
        result = self.owner_components.phy_du.run(
            "receive",
            self._detect_accepted,
            transmitters,
            fronthaul,
            raw_prach=ru.raw_prach,
            rng_final_offset=self._stream.offset,
            allow_compact=False,
            config=config,
        )
        numerical_stage("stage.phy_du")
        return result  # type: ignore[return-value]

    def _reset(self) -> None:
        self._matrices = ()
        self._cdl_links = ()
        self._torch_generator = None


__all__ = ["SrsCasePlan", "SrsCaseResult", "SrsSlotInput"]
