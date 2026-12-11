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

"""Prepared slot-level PUCCH TX/channel/RX workflow."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import torch

from aerial_lls.channel import (
    add_awgn,
    add_awgn_torch,
    apply_flat_channel,
    apply_time_impairments,
    bfp_roundtrip,
    complex_fp16nv,
    fixed_point_roundtrip,
    reshape_fortran,
)
from aerial_lls.common import ofdm_demodulate, ofdm_modulate
from aerial_lls.fec.uci.polar_decoder import (
    PreparedUciPolarDecoderState,
    decode_uci_polar_batch,
    prepare_uci_polar_decoder,
)
from aerial_lls.fronthaul import FronthaulTransfer
from aerial_lls.pucch.tables import PucchTables, load_pucch_tables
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

from .coding import derive_format3_sizes
from .config import (
    LLS_PUCCH_INITIAL_RNG_OFFSET,
    PucchCaseConfig,
)
from .config import (
    PucchCarrierConfig as _PucchCarrierConfig,
)
from .receiver import PucchDetection, detect_pucch, detect_pucch_f1_batch
from .receiver_tables import PucchReceiverTables, prepare_receiver_tables
from .transmitter import (
    PucchPayload,
    PucchTransmitResult,
    payload_lengths,
    transmit_pucch,
)


def _pucch_short_format_payload_passed(
    transmitter: PucchTransmitResult, expected: torch.Tensor, received: torch.Tensor
) -> bool:
    """Apply the existing format-0/1 payload and DTX acceptance rules."""
    for sent, decoded in zip(expected.tolist(), received.tolist()):
        if transmitter.pdu.dtx and decoded == 0:
            return False
        if not transmitter.pdu.dtx and sent == 0 and (decoded in (1, 2)):
            return False
        if not transmitter.pdu.dtx and sent == 1 and (decoded == 0):
            return False
    return True


@dataclass(frozen=True, slots=True)
class PucchCaseResult:
    config: PucchCaseConfig
    transmitters: tuple[PucchTransmitResult, ...]
    channel_matrices: tuple[torch.Tensor, ...]
    clean_receive: torch.Tensor
    noise: torch.Tensor
    raw_receive: torch.Tensor
    raw_prach_receive: torch.Tensor | None
    detector_input: torch.Tensor
    detections: tuple[PucchDetection, ...]
    rng_final_offset: torch.Tensor

    @property
    def analysis(self):
        from aerial_lls.sim.analysis import analyze_result

        return analyze_result(self, channel="pucch")

    @property
    def passed(self) -> bool:
        for tx, detection in zip(self.transmitters, self.detections, strict=True):
            expected = tx.payload.sequence1
            received = detection.sequence1[: expected.numel()]
            if tx.pdu.format_type in (0, 1):
                if not _pucch_short_format_payload_passed(tx, expected, received):
                    return False
            elif tx.pdu.dtx:
                if not bool(detection.dtx.item()):
                    return False
            elif expected.numel() and (not torch.equal(received, expected)):
                return False
        return True


@dataclass(frozen=True, slots=True)
class PucchRuReceive:
    clean: torch.Tensor
    noise: torch.Tensor
    raw: torch.Tensor
    raw_prach: torch.Tensor | None


@dataclass(frozen=True, slots=True)
class PucchFronthaulReceive:
    clean: torch.Tensor
    noise: torch.Tensor
    raw: torch.Tensor
    detector: torch.Tensor
    transfer: FronthaulTransfer


def _initial_fronthaul_projection(
    values: torch.Tensor,
    dtype: torch.dtype,
    *,
    ru_entry_fp16_applied: bool,
) -> torch.Tensor:
    """Apply the RU-entry FP16 boundary unless a shared owner already did."""

    if ru_entry_fp16_applied:
        return values
    return complex_fp16nv(values, 2).to(dtype)


def _ofdm_parameters(config: PucchCaseConfig) -> dict[str, int]:
    carrier = config.carrier
    return dict(
        fft_size=carrier.fft_size,
        cp_long=carrier.cp_long,
        cp_short=carrier.cp_short,
        numerology=carrier.numerology,
        slot_index=config.slot_index,
    )


class PucchCasePlan(PreparedPlan[None, PucchCaseResult]):
    def __init__(
        self,
        config: PucchCaseConfig,
        policy: ExecutionPolicy,
        *,
        context: DeviceContext | None = None,
        telemetry: RuntimeTelemetry | None = None,
    ) -> None:
        if policy.mode == "compiled":
            raise ValueError("PUCCH compiled execution is not accepted")
        if policy.fidelity == "exact" and (
            policy.precision != "fp64" or policy.resolved_noise_backend != "threefry"
        ):
            raise ValueError("exact PUCCH requires fp64 and Threefry noise")
        super().__init__(policy, context=context, telemetry=telemetry)
        self.config = config
        self._tables: PucchTables | None = None
        self._receiver_tables: PucchReceiverTables | None = None
        self._matrices: tuple[torch.Tensor, ...] = ()
        self._polar_decoders: tuple[PreparedUciPolarDecoderState | None, ...] = ()
        self._groups: tuple[tuple[object, ...], ...] = ()
        self._f1_batches: tuple[tuple[int, ...], ...] = ()
        self._stream = ThreefryStream(config.case_id, device=self.context.device)
        self._torch_generator: torch.Generator | None = None
        self.owner_components = UplinkOwnerComponents.create(config.ue_count)

    @property
    def graph_supported(self) -> bool:
        return self.context.device.type == "cuda"

    @property
    def graph_blockers(self) -> tuple[str, ...]:
        return ()

    def _prepare_pucch_polar_decoders(
        self,
    ) -> tuple[PreparedUciPolarDecoderState | None, ...]:
        """Prepare the existing per-PDU polar decoder descriptors and encoded lengths."""
        decoders = []
        for pdu in self.config.pdus:
            payload_bit_count = pdu.harq_bits + pdu.sr_bits + pdu.csi_part1_bits
            if payload_bit_count < 12:
                decoders.append(None)
                continue
            if pdu.format_type == 2:
                encoded_bit_count = pdu.symbol_count * pdu.prb_size * 16
            elif pdu.format_type == 3:
                encoded_bit_count = derive_format3_sizes(
                    sr_bits=pdu.sr_bits,
                    harq_bits=pdu.harq_bits,
                    csi1_bits=pdu.csi_part1_bits,
                    csi2_bits=0,
                    frequency_hopping=pdu.frequency_hopping,
                    additional_dmrs=pdu.additional_dmrs,
                    max_code_rate=pdu.max_code_rate,
                    pi2_bpsk=pdu.pi2_bpsk,
                    symbol_count=pdu.symbol_count,
                    prb_size=pdu.prb_size,
                ).encoded_lengths[0]
            else:
                encoded_bit_count = 0
            decoders.append(
                prepare_uci_polar_decoder(
                    payload_bit_count, encoded_bit_count, device=self.context.device
                )
                if encoded_bit_count
                else None
            )
        return tuple(decoders)

    def _prepare(self) -> None:
        self._tables = load_pucch_tables()
        self._receiver_tables = prepare_receiver_tables(
            self.config.carrier.numerology,
            device=self.context.device,
            dtype=self.policy.complex_dtype,
        )
        matrices = []
        matrix_stream = ThreefryStream(self.config.case_id, device=self.context.device)
        for channel in self.config.channels:
            count = channel.input_antennas * channel.output_antennas
            matrix_stream.seek(channel.matrix_rng_offset)
            with rng_draw_site("pucch.channel.awgn.matrix"):
                phases = reshape_fortran(
                    matrix_stream.rand(count),
                    (channel.input_antennas, channel.output_antennas),
                ).to(self.policy.real_dtype)
            # LLS initializes the small, immutable AWGN spatial matrix with
            # NumPy's complex exponential.  Preserve that exact projection at
            # prepare time; waveform application remains CUDA-resident.
            projected = np.exp(2j * np.pi * phases.detach().cpu().numpy())
            matrices.append(
                torch.as_tensor(
                    projected,
                    dtype=self.policy.complex_dtype,
                    device=self.context.device,
                )
            )
        self._matrices = tuple(matrices)
        self._groups = tuple(
            tuple(
                other
                for other in self.config.pdus
                if other.format_type == pdu.format_type
                and other.bwp_start + other.prb_start == pdu.bwp_start + pdu.prb_start
                and other.start_symbol == pdu.start_symbol
            )
            for pdu in self.config.pdus
        )
        f1_groups: dict[tuple[object, ...], list[int]] = {}
        for index, pdu in enumerate(self.config.pdus):
            if pdu.format_type != 1:
                continue
            signature = (
                pdu.start_symbol,
                pdu.symbol_count,
                pdu.frequency_hopping,
                pdu.group_hopping,
                pdu.sequence_hopping,
                pdu.hopping_id,
                pdu.initial_cyclic_shift,
                pdu.time_domain_occ_index,
                pdu.harq_bits,
                pdu.sr_flag,
            )
            f1_groups.setdefault(signature, []).append(index)
        self._f1_batches = (
            tuple(tuple(indices) for indices in f1_groups.values() if len(indices) > 1)
            if self.policy.fidelity == "fast"
            else ()
        )
        self._polar_decoders = self._prepare_pucch_polar_decoders()
        shape = (self.config.carrier.subcarriers, 14, self.config.carrier.gnb_antennas)
        for name in ("clean_receive", "noise", "raw_receive", "detector_input"):
            self.workspace.reserve(name, shape, dtype=self.policy.complex_dtype)
        if self.policy.resolved_noise_backend == "torch":
            self._torch_generator = torch.Generator(device=self.context.device)
            self._torch_generator.manual_seed(self.config.case_id)

    def _payload(self, pdu, stream) -> PucchPayload:
        n1, n2 = payload_lengths(pdu)
        if pdu.dtx:
            one = torch.full((n1,), 2, dtype=torch.uint8, device=self.context.device)
            two = torch.full((n2,), 2, dtype=torch.uint8, device=self.context.device)
        elif self.config.force_payload == "zeros":
            one = torch.zeros(n1, dtype=torch.uint8, device=self.context.device)
            two = torch.zeros(n2, dtype=torch.uint8, device=self.context.device)
        elif self.config.force_payload == "ones":
            one = torch.ones(n1, dtype=torch.uint8, device=self.context.device)
            two = torch.ones(n2, dtype=torch.uint8, device=self.context.device)
        else:
            with rng_draw_site("pucch.payload.sequence1"):
                one = stream.payload_bits(n1)
            with rng_draw_site("pucch.payload.sequence2"):
                two = stream.payload_bits(n2)
        return PucchPayload(one, two)

    def transmit_with_stream(
        self, stream: ThreefryStream
    ) -> tuple[PucchTransmitResult, ...]:
        """Run only PUCCH TX using the mixed-slot authoritative stream."""

        if not self.prepared or self._tables is None:
            raise RuntimeError("PUCCH plan must be prepared before mixed TX")
        return tuple(
            self.transmit_pdu_with_stream(index, stream)
            for index in range(len(self.config.pdus))
        )

    def transmit_pdu_with_stream(
        self, index: int, stream: ThreefryStream
    ) -> PucchTransmitResult:
        """Run one PUCCH PDU at its donor UE-transmitter position."""

        if not self.prepared or self._tables is None:
            raise RuntimeError("PUCCH plan must be prepared before mixed TX")
        pdu = self.config.pdus[int(index)]
        payload = self._payload(pdu, stream)
        static = prepared_channel_value(
            self,
            ("pucch.tx.metadata", index, pdu.format_type, self.config.slot_index),
            lambda: self.owner_components.ue_high_phy[pdu.ue_index].run(
                "transmit",
                transmit_pucch,
                pdu,
                self.config.carrier,
                self._tables,
                payload,
                slot_index=self.config.slot_index,
                device=self.context.device,
                dtype=self.policy.complex_dtype,
            ),
        )

        def transmit(values):
            current = PucchPayload(values["part1"], values["part2"])
            dynamic = self.owner_components.ue_high_phy[pdu.ue_index].run(
                "transmit",
                transmit_pucch,
                pdu,
                self.config.carrier,
                self._tables,
                current,
                slot_index=self.config.slot_index,
                device=self.context.device,
                dtype=self.policy.complex_dtype,
                record_resource_elements=False,
            )
            return PucchTransmitResult(
                pdu=pdu,
                grid=dynamic.grid,
                payload=current,
                data_indices=static.data_indices,
                dmrs_indices=static.dmrs_indices,
            )

        return execute_channel_graph(
            self,
            ("pucch.tx", index, pdu.format_type, self.config.slot_index),
            transmit,
            {"part1": payload.sequence1, "part2": payload.sequence2},
            accepted_auto=True,
        )  # type: ignore[return-value]

    def receive_shared(
        self,
        transmitters: tuple[PucchTransmitResult, ...],
        *,
        clean: torch.Tensor,
        raw: torch.Tensor,
        raw_prach: torch.Tensor | None,
        rng_final_offset: torch.Tensor,
        ru_entry_fp16_applied: bool = False,
    ) -> PucchCaseResult:
        fronthaul = self._project_fronthaul(
            clean,
            raw,
            ru_entry_fp16_applied=ru_entry_fp16_applied,
        )
        return self.owner_components.phy_du.run(
            "receive",
            self._detect_accepted,
            transmitters,
            fronthaul,
            raw_prach=raw_prach,
            rng_final_offset=rng_final_offset,
        )  # type: ignore[return-value]

    def receive_detector_input(
        self,
        transmitters: tuple[PucchTransmitResult, ...],
        *,
        clean: torch.Tensor,
        raw: torch.Tensor,
        detector: torch.Tensor,
        raw_prach: torch.Tensor | None,
        rng_final_offset: torch.Tensor,
    ) -> PucchCaseResult:
        """Receive an already projected RUNSIM/captured-sample DU grid."""

        if not self.prepared:
            raise RuntimeError("PUCCH plan must be prepared before detector RX")
        fronthaul = PucchFronthaulReceive(
            clean=clean,
            noise=raw - clean,
            raw=raw,
            detector=detector,
            transfer=FronthaulTransfer.logical_identity(
                detector,
                direction="ul",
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
        )  # type: ignore[return-value]

    def _project_fronthaul(
        self,
        clean: torch.Tensor,
        raw: torch.Tensor,
        noise: torch.Tensor | None = None,
        *,
        ru_entry_fp16_applied: bool = False,
    ) -> PucchFronthaulReceive:
        if not self.prepared:
            raise RuntimeError("PUCCH plan must be prepared before fronthaul RX")
        carrier = self.config.carrier
        dtype = self.policy.complex_dtype
        shared_raw = torch.zeros_like(raw) if self.config.force_receive_zero else raw

        def ru_projection() -> torch.Tensor:
            detector = _initial_fronthaul_projection(
                shared_raw,
                dtype,
                ru_entry_fp16_applied=ru_entry_fp16_applied,
            )
            if self.config.fixed_point_width:
                detector = fixed_point_roundtrip(
                    detector, iq_width=self.config.fixed_point_width
                )
            elif self.config.bfp_width and self.config.bfp_width != 16:
                detector = bfp_roundtrip(
                    detector,
                    iq_width=self.config.bfp_width,
                    maximum_resource_elements=carrier.subcarriers,
                )
            return complex_fp16nv(detector, 2).to(dtype)

        detector = self.owner_components.ru_fronthaul.run("project", ru_projection)
        detector = self.owner_components.transport.run(
            "transfer", lambda value=detector: value
        )

        def du_projection() -> PucchFronthaulReceive:
            workspace_shape = tuple(self.workspace.tensor("clean_receive").shape)
            if tuple(clean.shape) == workspace_shape:
                return PucchFronthaulReceive(
                    clean=self.workspace.copy_from("clean_receive", clean),
                    noise=self.workspace.copy_from(
                        "noise", shared_raw - clean if noise is None else noise
                    ),
                    raw=self.workspace.copy_from("raw_receive", shared_raw),
                    detector=self.workspace.copy_from("detector_input", detector),
                    transfer=FronthaulTransfer.logical_identity(
                        detector,
                        direction="ul",
                        axes=("subcarrier", "symbol", "antenna"),
                    ),
                )
            # Beamforming may reduce the physical FH antenna axis. The
            # containing ULMIX transaction owns those logical-stream tensors.
            return PucchFronthaulReceive(
                clean=clean,
                noise=shared_raw - clean if noise is None else noise,
                raw=shared_raw,
                detector=detector,
                transfer=FronthaulTransfer.logical_identity(
                    detector,
                    direction="ul",
                    axes=("subcarrier", "symbol", "antenna"),
                ),
            )

        return self.owner_components.du_fronthaul.run("project", du_projection)  # type: ignore[return-value]

    def _detect_accepted(
        self,
        transmitters: tuple[PucchTransmitResult, ...],
        fronthaul: PucchFronthaulReceive,
        *,
        raw_prach: torch.Tensor | None,
        rng_final_offset: torch.Tensor,
    ) -> PucchCaseResult:
        """Run PUCCH detection against a DU-owned fronthaul projection."""

        if not self.prepared or self._tables is None or self._receiver_tables is None:
            raise RuntimeError("PUCCH plan must be prepared before RX")
        if len(transmitters) != len(self.config.pdus):
            raise ValueError("PUCCH TX inventory does not match its PDUs")
        detection_input = fronthaul.detector[..., : self.config.carrier.gnb_antennas]
        detections = execute_channel_graph(
            self,
            (
                "pucch.rx",
                self.config.slot_index,
                tuple(pdu.format_type for pdu in self.config.pdus),
                tuple(detection_input.shape),
                str(detection_input.dtype),
            ),
            lambda values: self._detect_tensors(values),
            detection_input,
            accepted_auto=True,
        )
        return PucchCaseResult(
            config=self.config,
            transmitters=transmitters,
            channel_matrices=self._matrices,
            clean_receive=fronthaul.clean,
            noise=fronthaul.noise,
            raw_receive=fronthaul.raw,
            raw_prach_receive=raw_prach,
            detector_input=fronthaul.detector,
            detections=detections,
            rng_final_offset=rng_final_offset.clone(),
        )

    def _decode_polar_detection_batches(
        self, detections: list[PucchDetection | None]
    ) -> None:
        """Decode polar detections grouped by payload and encoded LLR lengths."""
        polar_groups: dict[tuple[int, int], list[int]] = {}
        for index, (pdu, polar) in enumerate(
            zip(self.config.pdus, self._polar_decoders, strict=True)
        ):
            detection = detections[index]
            if polar is not None and detection is not None:
                batch_shape = (
                    sum(payload_lengths(pdu)),
                    detection.front_end_llrs.numel(),
                )
                polar_groups.setdefault(batch_shape, []).append(index)
        for (
            payload_bit_count,
            encoded_bit_count,
        ), detection_indices in polar_groups.items():
            prepared = self._polar_decoders[detection_indices[0]]
            assert prepared is not None
            batched_llrs = torch.stack(
                [
                    detections[index].front_end_llrs
                    for index in detection_indices
                    if detections[index] is not None
                ]
            )
            (decoded, crc) = decode_uci_polar_batch(
                batched_llrs,
                payload_bit_count,
                encoded_bit_count,
                list_length=self.config.algorithm.list_length,
                prepared=prepared,
            )
            for batch_row, index in enumerate(detection_indices):
                assert detections[index] is not None
                detections[index] = replace(
                    detections[index],
                    sequence1=decoded[batch_row],
                    crc_error1=crc[batch_row],
                )

    def _detect_tensors(
        self, detection_input: torch.Tensor
    ) -> tuple[PucchDetection, ...]:
        """Execute the fixed-format PUCCH detector as one graphable stage."""

        assert self._tables is not None and self._receiver_tables is not None
        batched_f1 = {index for indices in self._f1_batches for index in indices}
        detections: list[PucchDetection | None] = []
        for index, (pdu, polar, members) in enumerate(
            zip(self.config.pdus, self._polar_decoders, self._groups, strict=True)
        ):
            detections.append(
                None
                if index in batched_f1
                else detect_pucch(
                    pdu=pdu,
                    carrier=self.config.carrier,
                    tables=self._tables,
                    receiver_tables=self._receiver_tables,
                    grid=detection_input,
                    slot_index=self.config.slot_index,
                    algorithm=self.config.algorithm,
                    prepared_polar=polar,
                    group_size=len(members),
                    group_members=members,
                    defer_polar=(self.policy.fidelity == "fast" and polar is not None),
                )
            )
        for indices in self._f1_batches:
            values = detect_pucch_f1_batch(
                pdus=tuple(self.config.pdus[index] for index in indices),
                carrier=self.config.carrier,
                tables=self._tables,
                rx_tables=self._receiver_tables,
                grid=detection_input,
                slot_index=self.config.slot_index,
                group_sizes=tuple(len(self._groups[index]) for index in indices),
            )
            for index, value in zip(indices, values, strict=True):
                detections[index] = value
        if self.policy.fidelity == "fast":
            self._decode_polar_detection_batches(detections)
        if any(value is None for value in detections):
            raise RuntimeError("PUCCH receiver batch did not produce every detection")
        return tuple(value for value in detections if value is not None)

    def _run(self, inputs: None) -> PucchCaseResult:
        return self._run_accepted_numerical(inputs)

    def _receive_pucch_frequency_domain_ru(
        self,
        carrier: _PucchCarrierConfig,
        device: torch.device,
        dtype: torch.dtype,
        link_outputs: list[torch.Tensor],
    ) -> PucchRuReceive:
        """Combine frequency-domain PUCCH links and draw the existing RU and PRACH noise grids."""
        clean = torch.zeros(
            (carrier.subcarriers, 14, carrier.gnb_antennas), dtype=dtype, device=device
        )
        for value in link_outputs:
            clean += value
        if self.policy.resolved_noise_backend == "threefry":
            (noise, raw) = add_awgn(
                clean,
                self.config.channels[0].snr_db,
                self._stream,
                draw_site="pucch.channel.awgn.noise",
            )
        else:
            assert self._torch_generator is not None
            self._torch_generator.manual_seed(self.config.case_id)
            (noise, raw) = add_awgn_torch(
                clean, self.config.channels[0].snr_db, self._torch_generator
            )
        prach_clean = torch.zeros(
            (1668, carrier.gnb_antennas), dtype=dtype, device=device
        )
        if self.policy.resolved_noise_backend == "threefry":
            (_prach_noise, raw_prach) = add_awgn(
                prach_clean,
                self.config.channels[0].snr_db,
                self._stream,
                draw_site="pucch.channel.awgn.prach_noise",
            )
        else:
            assert self._torch_generator is not None
            (_prach_noise, raw_prach) = add_awgn_torch(
                prach_clean, self.config.channels[0].snr_db, self._torch_generator
            )
        return PucchRuReceive(clean=clean, noise=noise, raw=raw, raw_prach=raw_prach)

    def _run_accepted_numerical(self, inputs: None) -> PucchCaseResult:
        if inputs is not None:
            raise ValueError("PUCCH GenTV does not accept an external payload")
        assert self._tables is not None and self._receiver_tables is not None
        carrier = self.config.carrier
        device = self.context.device
        dtype = self.policy.complex_dtype
        matrix_end = (
            LLS_PUCCH_INITIAL_RNG_OFFSET
            + 2 * self.config.ue_count * carrier.ue_antennas * carrier.gnb_antennas
        )
        self._stream.reset(self.config.case_id)
        self._stream.seek(matrix_end)
        transmitters = self.transmit_with_stream(self._stream)
        numerical_stage("stage.ue_phy")
        params = _ofdm_parameters(self.config)
        link_outputs = []
        if self.config.time_domain_simulation:
            samples = carrier.samples_per_slot(self.config.slot_index)
            for tx, pdu, channel, matrix in zip(
                transmitters,
                self.config.pdus,
                self.config.channels,
                self._matrices,
                strict=True,
            ):
                wave = self.owner_components.ue_low_phy[pdu.ue_index].run(
                    "transmit",
                    ofdm_modulate,
                    tx.grid,
                    **params,
                    samples_per_slot=samples,
                )

                def propagate(value=wave, current=channel, truth=matrix):
                    received = apply_flat_channel(value, truth, gain=current.gain)
                    return apply_time_impairments(
                        received,
                        delay_seconds=current.delay_seconds,
                        cfo_hz=current.cfo_hz,
                        sample_period_seconds=carrier.sample_period_seconds,
                    )

                link_outputs.append(
                    self.owner_components.radio_links[pdu.ue_index].run(
                        "propagate", propagate
                    )
                )
        else:
            for tx, pdu, channel, matrix in zip(
                transmitters,
                self.config.pdus,
                self.config.channels,
                self._matrices,
                strict=True,
            ):
                grid = self.owner_components.ue_low_phy[pdu.ue_index].run(
                    "transmit", lambda value=tx.grid: value
                )
                link_outputs.append(
                    self.owner_components.radio_links[pdu.ue_index].run(
                        "propagate", apply_flat_channel, grid, matrix, gain=channel.gain
                    )
                )
        numerical_stage("stage.radio_link")

        def receive_ru() -> PucchRuReceive:
            if self.config.time_domain_simulation:
                clean_samples = torch.zeros(
                    (samples, carrier.gnb_antennas), dtype=dtype, device=device
                )
                for value in link_outputs:
                    clean_samples += value
                if self.policy.resolved_noise_backend == "threefry":
                    (noise_samples, raw_samples) = add_awgn(
                        clean_samples,
                        self.config.channels[0].snr_db,
                        self._stream,
                        draw_site="pucch.channel.awgn.noise",
                    )
                else:
                    assert self._torch_generator is not None
                    self._torch_generator.manual_seed(self.config.case_id)
                    (noise_samples, raw_samples) = add_awgn_torch(
                        clean_samples,
                        self.config.channels[0].snr_db,
                        self._torch_generator,
                    )
                demod = dict(
                    subcarriers=carrier.subcarriers, symbols_per_slot=14, **params
                )
                return PucchRuReceive(
                    clean=ofdm_demodulate(clean_samples, **demod),
                    noise=ofdm_demodulate(noise_samples, **demod),
                    raw=ofdm_demodulate(raw_samples, **demod),
                    raw_prach=None,
                )
            return self._receive_pucch_frequency_domain_ru(
                carrier=carrier, device=device, dtype=dtype, link_outputs=link_outputs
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
        )
        numerical_stage("stage.phy_du")
        return result  # type: ignore[return-value]

    def _reset(self) -> None:
        self._tables = None
        self._receiver_tables = None
        self._matrices = ()
        self._polar_decoders = ()
        self._groups = ()
        self._f1_batches = ()
        self._torch_generator = None


__all__ = ["PucchCasePlan", "PucchCaseResult"]
