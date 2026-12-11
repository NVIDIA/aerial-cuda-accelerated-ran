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

"""Prepared transactional PRACH TX/channel/RX workflow."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from aerial_lls.channel import add_awgn, apply_flat_channel, apply_time_impairments
from aerial_lls.fronthaul import ContentKind, FronthaulTransfer
from aerial_lls.prach.tables import (
    PrachDerivedConfig,
    derive_prach_config,
    load_prach_tables,
)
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
from aerial_lls.runtime.channel_graph_cache import execute_channel_graph
from aerial_lls.runtime.numerical_policy import active_optimization_backend

from .config import LLS_PRACH_INITIAL_RNG_OFFSET, PrachCaseConfig
from .receiver import (
    PrachDetection,
    PrachDetectorParameters,
    compact_prach_detection,
    detect_prach,
    prepare_detector,
)
from .transmitter import PrachUeTransmitResult, transmit_prach
from .waveform import (
    oran_prach_projection,
    prach_time_to_frequency,
)


@dataclass(frozen=True, slots=True)
class PrachOccasionResult:
    occasion_index: int
    start_slot: int
    derived: PrachDerivedConfig
    extracted_frequency: torch.Tensor
    oran_samples: torch.Tensor
    uncompensated_oran_samples: torch.Tensor
    detector_parameters: PrachDetectorParameters
    detection: PrachDetection


@dataclass(frozen=True, slots=True)
class PrachCaseResult:
    config: PrachCaseConfig
    transmitters: tuple[PrachUeTransmitResult, ...]
    channel_matrices: tuple[torch.Tensor, ...]
    clean_receive_samples: torch.Tensor
    noise_samples: torch.Tensor
    raw_receive_samples: torch.Tensor
    occasions: tuple[PrachOccasionResult, ...]
    fapi_occasions: tuple[PrachOccasionResult, ...]
    rng_final_offset: torch.Tensor

    @property
    def analysis(self):
        from aerial_lls.sim.analysis import analyze_result

        return analyze_result(self, channel="prach")


@dataclass(frozen=True, slots=True)
class PrachSharedTransmit:
    """PRACH TX products for one containing ULMIX slot."""

    transmitters: tuple[PrachUeTransmitResult, ...]
    ue_waveforms: tuple[torch.Tensor, ...]
    transmitter_waveforms: tuple[torch.Tensor, ...]


@dataclass(frozen=True, slots=True)
class PrachFronthaulOccasion:
    occasion_index: int
    start_slot: int
    derived: PrachDerivedConfig
    extracted: torch.Tensor
    oran: torch.Tensor
    uncompensated: torch.Tensor
    detector: PrachDetectorParameters
    transfer: FronthaulTransfer


def prach_slot_span(preamble_format: str, numerology: int) -> int:
    if preamble_format == "0":
        return 1 if numerology == 0 else 2
    if preamble_format == "1":
        return 3 if numerology == 0 else 5
    return 1


def prach_occasion_start_slot(
    config: PrachCaseConfig, derived: PrachDerivedConfig
) -> int:
    """Resolve the authored carrier slot for one derived PRACH occasion."""

    if config.occasions[0].all_subframes and not config.disabled:
        return int(derived.selected_slot)
    return int(derived.subframe_numbers[0]) * 2**config.carrier.numerology + int(
        derived.selected_slot
    )


class PrachCasePlan(PreparedPlan[None, PrachCaseResult]):
    """Prepare immutable PRACH tables/references and run all stages on GPU."""

    def __init__(
        self,
        config: PrachCaseConfig,
        policy: ExecutionPolicy,
        *,
        context: DeviceContext | None = None,
        telemetry: RuntimeTelemetry | None = None,
    ) -> None:
        if policy.mode == "compiled":
            raise ValueError("PRACH compiled execution is not accepted")
        super().__init__(policy, context=context, telemetry=telemetry)
        self.config = config
        self._derived: tuple[PrachDerivedConfig, ...] = ()
        self._detectors: tuple[PrachDetectorParameters, ...] = ()
        self._matrices: tuple[torch.Tensor, ...] = ()
        self._noise_stream = ThreefryStream(config.case_id, device=self.context.device)
        self.owner_components = UplinkOwnerComponents.create(len(config.channels))

    @property
    def graph_supported(self) -> bool:
        return self.context.device.type == "cuda"

    @property
    def graph_blockers(self) -> tuple[str, ...]:
        return ()

    def _prepare(self) -> None:
        tables = load_prach_tables()
        self._derived = tuple(
            derive_prach_config(occasion, self.config.carrier, tables)
            for occasion in self.config.occasions
        )
        self._detectors = tuple(
            prepare_detector(
                occasion=occasion,
                derived=derived,
                carrier=self.config.carrier,
                tables=tables,
                device=self.context.device,
                dtype=torch.complex64,
            )
            for occasion, derived in zip(
                self.config.occasions, self._derived, strict=True
            )
        )
        matrix_stream = ThreefryStream(self.config.case_id, device=self.context.device)
        matrices = []
        for channel in self.config.channels:
            matrix_stream.seek(channel.matrix_rng_offset)
            with rng_draw_site("prach.channel.awgn.matrix"):
                phases = matrix_stream.rand(
                    channel.input_antennas * channel.output_antennas
                ).reshape(channel.input_antennas, channel.output_antennas)
            matrices.append(
                torch.exp(2j * torch.pi * phases).to(self.policy.complex_dtype)
            )
        self._matrices = tuple(matrices)
        total_slots = max(
            self.config.logical_slot_count,
            max(
                prach_occasion_start_slot(self.config, derived)
                + prach_slot_span(
                    derived.preamble_format, self.config.carrier.numerology
                )
                for derived in self._derived
            ),
        )
        shape = (
            total_slots * self.config.carrier.samples_per_slot,
            self.config.carrier.gnb_antennas,
        )
        for name in ("clean_receive_samples", "noise_samples", "raw_receive_samples"):
            self.workspace.reserve(name, shape, dtype=self.policy.complex_dtype)

    def transmit_shared(self) -> PrachSharedTransmit:
        """Build local-slot PRACH UE waveforms without running a radio link."""

        if not self.prepared:
            raise RuntimeError("PRACH plan must be prepared before mixed TX")
        tables = load_prach_tables()
        carrier = self.config.carrier
        device = self.context.device
        dtype = self.policy.complex_dtype
        ue_waveforms = [
            torch.zeros(
                (carrier.samples_per_slot, carrier.ue_antennas),
                dtype=dtype,
                device=device,
            )
            for _ in self.config.channels
        ]
        transmitters: list[PrachUeTransmitResult] = []
        transmitter_waveforms: list[torch.Tensor] = []
        for occasion_index, (occasion, derived) in enumerate(
            zip(
                self.config.scheduled_occasions,
                self._derived[: len(self.config.scheduled_occasions)],
                strict=True,
            )
        ):
            for ue_index in occasion.ue_indices:

                def transmit() -> tuple[PrachUeTransmitResult, torch.Tensor]:
                    return transmit_prach(
                        occasion=occasion,
                        derived=derived,
                        tables=tables,
                        carrier=carrier,
                        ue_index=ue_index,
                        occasion_index=occasion_index,
                        slot_count=1,
                        device=device,
                        dtype=dtype,
                    )

                tx, local = self.owner_components.ue_high_phy[ue_index].run(
                    "transmit", transmit
                )
                ue_waveforms[ue_index][:, :1].add_(local)
                local_physical = torch.zeros(
                    (local.shape[0], carrier.ue_antennas),
                    dtype=local.dtype,
                    device=local.device,
                )
                local_physical[:, :1] = local
                transmitter_waveforms.append(local_physical)
                transmitters.append(tx)
        return PrachSharedTransmit(
            tuple(transmitters),
            tuple(ue_waveforms),
            tuple(transmitter_waveforms),
        )

    def receive_shared(
        self,
        shared: PrachSharedTransmit,
        *,
        clean_samples: torch.Tensor,
        raw_samples: torch.Tensor,
        rng_final_offset: torch.Tensor,
    ) -> PrachCaseResult:
        projections = self._project_fronthaul(raw_samples, shared_slot=True)
        return self.owner_components.phy_du.run(
            "receive",
            self._detect_accepted,
            shared,
            clean_samples=clean_samples,
            noise_samples=raw_samples - clean_samples,
            raw_samples=raw_samples,
            projections=projections,
            rng_final_offset=rng_final_offset,
        )  # type: ignore[return-value]

    def receive_detector_input(
        self,
        *,
        detector_samples: tuple[torch.Tensor, ...],
        rng_final_offset: torch.Tensor,
    ) -> PrachCaseResult:
        """Detect RUNSIM PRACH grids after their fronthaul projection."""

        if not self.prepared:
            raise RuntimeError("PRACH plan must be prepared before detector RX")
        if len(detector_samples) != len(self._derived):
            raise ValueError("PRACH detector grid count does not match occasions")
        projections = tuple(
            PrachFronthaulOccasion(
                occasion_index=index,
                start_slot=int(self.config.slot_indices[0]),
                derived=derived,
                extracted=samples,
                oran=samples,
                uncompensated=samples,
                detector=detector,
                transfer=FronthaulTransfer.logical_identity(
                    samples,
                    direction="ul",
                    content=ContentKind.PRACH,
                    axes=tuple(f"axis-{index}" for index in range(samples.ndim)),
                ),
            )
            for index, (samples, derived, detector) in enumerate(
                zip(detector_samples, self._derived, self._detectors, strict=True)
            )
        )
        device = self.context.device
        dtype = self.policy.complex_dtype
        empty = torch.empty(
            (0, self.config.carrier.gnb_antennas), dtype=dtype, device=device
        )
        shared = PrachSharedTransmit((), (), ())
        return self.owner_components.phy_du.run(
            "receive",
            self._detect_accepted,
            shared,
            clean_samples=empty,
            noise_samples=empty,
            raw_samples=empty,
            projections=projections,
            rng_final_offset=rng_final_offset,
        )  # type: ignore[return-value]

    def _project_fronthaul(
        self,
        raw_samples: torch.Tensor,
        *,
        shared_slot: bool,
    ) -> tuple[PrachFronthaulOccasion, ...]:
        if not self.prepared:
            raise RuntimeError("PRACH plan must be prepared before fronthaul RX")

        def ru_projection() -> tuple[PrachFronthaulOccasion, ...]:
            projected = []
            slot_samples = self.config.carrier.samples_per_slot
            for occasion_index, (derived, detector) in enumerate(
                zip(self._derived, self._detectors, strict=True)
            ):
                if shared_slot:
                    start_slot = int(self.config.slot_indices[0])
                    samples = raw_samples
                else:
                    start_slot = prach_occasion_start_slot(self.config, derived)
                    span = prach_slot_span(
                        derived.preamble_format, self.config.carrier.numerology
                    )
                    begin = start_slot * slot_samples
                    end = min(raw_samples.shape[0], (start_slot + span) * slot_samples)
                    samples = raw_samples[begin:end]
                extracted = prach_time_to_frequency(
                    samples, derived, self.config.carrier
                )
                oran, uncompensated = oran_prach_projection(
                    extracted,
                    derived,
                    bfp_width=self.config.bfp_width,
                    fixed_point_width=self.config.fixed_point_width,
                    force_zero=self.config.force_receive_zero,
                )
                projected.append(
                    PrachFronthaulOccasion(
                        occasion_index=occasion_index,
                        start_slot=start_slot,
                        derived=derived,
                        extracted=extracted,
                        oran=oran,
                        uncompensated=uncompensated,
                        detector=detector,
                        transfer=FronthaulTransfer.logical_identity(
                            oran,
                            direction="ul",
                            content=ContentKind.PRACH,
                            axes=tuple(f"axis-{index}" for index in range(oran.ndim)),
                            slot=start_slot,
                        ),
                    )
                )
            return tuple(projected)

        projections = self.owner_components.ru_fronthaul.run("project", ru_projection)
        projections = self.owner_components.transport.run(
            "transfer", lambda value=projections: value
        )
        return self.owner_components.du_fronthaul.run(
            "project", lambda value=projections: value
        )  # type: ignore[return-value]

    def _detect_accepted(
        self,
        shared: PrachSharedTransmit,
        *,
        clean_samples: torch.Tensor,
        noise_samples: torch.Tensor,
        raw_samples: torch.Tensor,
        projections: tuple[PrachFronthaulOccasion, ...],
        rng_final_offset: torch.Tensor,
    ) -> PrachCaseResult:
        """Run PRACH detection from a DU-owned fronthaul projection."""

        results = []
        for projection, occasion in zip(
            projections, self.config.occasions, strict=True
        ):
            detector_input = projection.oran[..., : self.config.carrier.gnb_antennas]
            if active_optimization_backend() in ("graph", "auto"):
                fixed = execute_channel_graph(
                    self,
                    (
                        "prach.detect",
                        projection.occasion_index,
                        projection.start_slot,
                        tuple(detector_input.shape),
                    ),
                    lambda value: detect_prach(
                        oran_samples=value,
                        occasion=occasion,
                        derived=projection.derived,
                        carrier=self.config.carrier,
                        parameters=projection.detector,
                        fixed_output=True,
                    ),
                    detector_input,
                    accepted_auto=True,
                )
                detection = compact_prach_detection(fixed)
            else:
                detection = detect_prach(
                    oran_samples=detector_input,
                    occasion=occasion,
                    derived=projection.derived,
                    carrier=self.config.carrier,
                    parameters=projection.detector,
                )
            results.append(
                PrachOccasionResult(
                    occasion_index=projection.occasion_index,
                    start_slot=projection.start_slot,
                    derived=projection.derived,
                    extracted_frequency=projection.extracted,
                    oran_samples=projection.oran,
                    uncompensated_oran_samples=projection.uncompensated,
                    detector_parameters=projection.detector,
                    detection=detection,
                )
            )
        return PrachCaseResult(
            config=self.config,
            transmitters=shared.transmitters,
            channel_matrices=self._matrices,
            clean_receive_samples=clean_samples,
            noise_samples=noise_samples,
            raw_receive_samples=raw_samples,
            occasions=tuple(results[: len(self.config.scheduled_occasions)]),
            # FAPI serializes emitted PRACH PDUs, not every configured RO.
            # This distinction is observable for TC5807, whose configuration
            # contains additional unscheduled occasions.
            fapi_occasions=tuple(results[: len(self.config.scheduled_occasions)]),
            rng_final_offset=rng_final_offset.clone(),
        )

    def _run(self, inputs: None) -> PrachCaseResult:
        return self._run_accepted_numerical(inputs)

    def _run_accepted_numerical(self, inputs: None) -> PrachCaseResult:
        if inputs is not None:
            raise ValueError("PRACH GenTV does not accept a payload")
        tables = load_prach_tables()
        device = self.context.device
        dtype = self.policy.complex_dtype
        total_samples = self.workspace.tensor("clean_receive_samples").shape[0]
        total_slots = total_samples // self.config.carrier.samples_per_slot
        ue_waveforms = [
            torch.zeros((total_samples, 1), dtype=dtype, device=device)
            for _ in self.config.channels
        ]
        transmitters: list[PrachUeTransmitResult] = []
        for occasion_index, (occasion, derived) in enumerate(
            zip(
                self.config.scheduled_occasions,
                self._derived[: len(self.config.scheduled_occasions)],
                strict=True,
            )
        ):
            start_slot = prach_occasion_start_slot(self.config, derived)
            for ue_index in occasion.ue_indices:

                def transmit() -> tuple[PrachUeTransmitResult, torch.Tensor]:
                    span = prach_slot_span(
                        derived.preamble_format, self.config.carrier.numerology
                    )
                    return transmit_prach(
                        occasion=occasion,
                        derived=derived,
                        tables=tables,
                        carrier=self.config.carrier,
                        ue_index=ue_index,
                        occasion_index=occasion_index,
                        slot_count=span,
                        device=device,
                        dtype=dtype,
                    )

                tx, local = self.owner_components.ue_high_phy[ue_index].run(
                    "transmit", transmit
                )
                start = start_slot * self.config.carrier.samples_per_slot
                stop = min(total_samples, start + local.shape[0])
                ue_waveforms[ue_index][start:stop] += local[: stop - start]
                transmitters.append(tx)
        numerical_stage("stage.ue_phy")

        clean = torch.zeros(
            (total_samples, self.config.carrier.gnb_antennas),
            dtype=dtype,
            device=device,
        )
        slot_samples = self.config.carrier.samples_per_slot
        for ue_index, (waveform, channel, matrix) in enumerate(
            zip(ue_waveforms, self.config.channels, self._matrices, strict=True)
        ):
            low_waveform = self.owner_components.ue_low_phy[ue_index].run(
                "transmit", lambda value=waveform: value
            )

            def propagate(value=low_waveform, current=channel, truth=matrix):
                received = torch.zeros(
                    (total_samples, self.config.carrier.gnb_antennas),
                    dtype=dtype,
                    device=device,
                )
                for slot in range(total_slots):
                    begin, end = slot * slot_samples, (slot + 1) * slot_samples
                    slot_clean = apply_flat_channel(
                        value[begin:end], truth, gain=current.gain
                    )
                    received[begin:end] = apply_time_impairments(
                        slot_clean,
                        delay_seconds=current.delay_seconds,
                        cfo_hz=current.cfo_hz,
                        sample_period_seconds=self.config.carrier.sample_period_seconds,
                    )
                return received

            clean += self.owner_components.radio_links[ue_index].run(
                "propagate", propagate
            )
        numerical_stage("stage.radio_link")

        last_matrix_offset = (
            LLS_PRACH_INITIAL_RNG_OFFSET
            # Match LLS's UL+DL channel initialization even though this
            # uplink-only workflow does not retain the unused DL matrices.
            + 2
            * len(self.config.channels)
            * self.config.carrier.ue_antennas
            * self.config.carrier.gnb_antennas
        )
        self._noise_stream.reset(self.config.case_id)
        self._noise_stream.seek(last_matrix_offset)

        def receive_ru() -> tuple[
            torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
        ]:
            raw_slots = []
            noise_slots = []
            for slot in range(total_slots):
                begin, end = slot * slot_samples, (slot + 1) * slot_samples
                slot_noise, slot_raw = add_awgn(
                    clean[begin:end],
                    self.config.channels[0].snr_db,
                    self._noise_stream,
                    draw_site="prach.channel.awgn.noise",
                )
                noise_slots.append(slot_noise)
                raw_slots.append(slot_raw)
            noise = torch.cat(noise_slots)
            raw = torch.cat(raw_slots)
            return (
                self.workspace.copy_from("clean_receive_samples", clean),
                self.workspace.copy_from("noise_samples", noise),
                self.workspace.copy_from("raw_receive_samples", raw),
                self._noise_stream.offset.clone(),
            )

        clean, noise, raw, final_offset = self.owner_components.phy_ru.run(
            "receive", receive_ru
        )
        numerical_stage("stage.phy_ru")
        projections = self._project_fronthaul(raw, shared_slot=False)
        numerical_stage("stage.fronthaul")
        shared = PrachSharedTransmit(
            tuple(transmitters), tuple(ue_waveforms), tuple(ue_waveforms)
        )
        result = self.owner_components.phy_du.run(
            "receive",
            self._detect_accepted,
            shared,
            clean_samples=clean,
            noise_samples=noise,
            raw_samples=raw,
            projections=projections,
            rng_final_offset=final_offset,
        )
        numerical_stage("stage.phy_du")
        return result  # type: ignore[return-value]

    def _reset(self) -> None:
        self._derived = ()
        self._detectors = ()
        self._matrices = ()


__all__ = [
    "PrachCasePlan",
    "PrachCaseResult",
    "PrachOccasionResult",
    "PrachSharedTransmit",
    "PrachUeTransmitResult",
    "prach_slot_span",
]
