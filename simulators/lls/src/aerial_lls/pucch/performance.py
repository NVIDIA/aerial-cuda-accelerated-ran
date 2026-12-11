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

"""Repeated-slot GPU PUCCH performance simulation."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import torch

from aerial_lls.channel import (
    add_awgn,
    add_awgn_torch,
    apply_awgn_standard,
    apply_flat_channel,
    apply_tdl_channels_batched,
    apply_tdl_channels_batched_continuous,
    bfp_roundtrip,
    complex_fp16nv,
    derive_tdl_frame,
    draw_awgn_standard,
    reshape_fortran,
    tdl_frame_start_batch,
)
from aerial_lls.channel.config import TdlChannelConfig
from aerial_lls.common import ofdm_demodulate, ofdm_modulate
from aerial_lls.fec.uci.polar_decoder import (
    decode_uci_polar_batch,
    prepare_uci_polar_decoder,
)
from aerial_lls.pucch.tables import load_pucch_tables
from aerial_lls.runtime import (
    CallablePerformancePointExecutor,
    DeviceContext,
    ExecutionPolicy,
    PerformanceGraphCache,
    PerformanceSweepContract,
    PerformanceSweepPoint,
    PerformanceSweepRunner,
    PerformanceSweepStrategy,
    PreparedPlan,
    RuntimeTelemetry,
    ThreefryStream,
    rng_draw_site,
)
from aerial_lls.runtime.channel_graph_cache import execute_channel_graph
from aerial_lls.runtime.numerical_policy import (
    active_graph_warmup,
    active_optimization_backend,
)

from .coding import derive_format3_sizes
from .config import (
    LLS_PUCCH_INITIAL_RNG_OFFSET,
    PucchPerformanceConfig,
    resolve_performance_case,
)
from .receiver import detect_pucch, detect_pucch_f1_batch, prepare_pucch_f0_group
from .receiver_tables import prepare_receiver_tables
from .transmitter import PucchPayload, payload_lengths, transmit_pucch


@dataclass(frozen=True, slots=True)
class PucchPerformanceResult:
    total: int
    errors: int
    false_count: int
    nack_to_ack: int
    missed_ack: int
    uci_errors: int
    timing_rmse_seconds: float
    sinr_rmse_db: float

    @property
    def error_rate(self) -> float:
        return self.errors / self.total if self.total else 0.0


@dataclass(slots=True)
class _PucchPerformanceStatistics:
    """Mutable point-local detection counts and squared-error accumulators."""

    total: int
    false: torch.Tensor
    nack: torch.Tensor
    miss: torch.Tensor
    uci_error: torch.Tensor
    timing_count: torch.Tensor
    sinr_count: torch.Tensor
    timing_squared: torch.Tensor
    sinr_squared: torch.Tensor


def _reset_pucch_performance_streams(plan: PucchPerformancePlan, nue, nrx) -> None:
    """Reset payload and noise streams and continuous fading history for one performance point."""
    if plan.config.channel.channel_type.upper() == "AWGN":
        payload_offset = LLS_PUCCH_INITIAL_RNG_OFFSET + 2 * nue * nrx
    else:
        payload_offset = plan._tdl_configs[0].payload_rng_offset
    plan._tdl_fir_state = None
    plan._tdl_delay_state = None
    plan._stream.reset(plan.config.case_id)
    plan._stream.seek(payload_offset)
    if plan._generator is not None:
        plan._generator.manual_seed(
            (plan.config.case_id ^ 5643661627091734345) % (2**63 - 1)
        )


def _refresh_pucch_performance_tdl_frame(
    plan: PucchPerformancePlan, frame_index, global_slot, carrier
) -> None:
    """Refresh all UE channel matrices at the existing non-AWGN frame boundary."""
    if (
        frame_index
        and global_slot % carrier.slots_per_frame == 0
        and (plan.config.channel.channel_type.upper() != "AWGN")
    ):
        plan._matrices = tuple(
            (
                derive_tdl_frame(
                    config,
                    frame_index,
                    device=plan.context.device,
                    dtype=plan.policy.complex_dtype,
                )
                for config in plan._tdl_configs
            )
        )
        plan._matrix_batch = torch.stack(plan._matrices)


def _draw_pucch_performance_payload_bits(plan: PucchPerformancePlan):
    """Draw only the non-DTX random payload bits in the original performance RNG site."""
    payload_count = (
        sum(
            (
                n1 + n2
                for (pdu, (n1, n2)) in zip(
                    plan.config.pdus, plan._payload_lengths, strict=True
                )
                if not pdu.dtx
            )
        )
        if plan.config.force_payload == "random"
        else 0
    )
    with rng_draw_site("pucch.performance.payload"):
        payload_bits = plan._stream.payload_bits(payload_count)
    return payload_bits


def _accumulate_pucch_performance_graph_slot(
    plan: PucchPerformancePlan,
    local,
    global_slot,
    frame_index,
    slot,
    samples,
    payload_bits,
    statistics,
) -> None:
    """Execute a complete graph slot and accumulate its detection counts and squared errors."""
    template = plan._noise_templates[local]
    standard = draw_awgn_standard(
        template,
        stream=plan._stream if plan._generator is None else None,
        generator=plan._generator,
        draw_site="pucch.performance.noise",
    )
    graph_result = plan._execute_graph_slot(
        global_slot=global_slot,
        frame_index=frame_index,
        slot=slot,
        local=local,
        samples=samples,
        payload_bits=payload_bits,
        standard=standard,
    )
    (integer_stats, real_stats) = graph_result[:2]
    if len(graph_result) == 4:
        (plan._tdl_fir_state, plan._tdl_delay_state) = graph_result[2:]
    statistics.false += integer_stats[0]
    statistics.nack += integer_stats[1]
    statistics.miss += integer_stats[2]
    statistics.uci_error += integer_stats[3]
    statistics.timing_count += integer_stats[4]
    statistics.sinr_count += integer_stats[5]
    statistics.timing_squared += real_stats[0]
    statistics.sinr_squared += real_stats[1]
    statistics.total += sum(
        (
            n1 if pdu.format_type in (0, 1, 2) and plan.config.test_mode != 4 else 1
            for (pdu, (n1, _n2)) in zip(
                plan.config.pdus, plan._payload_lengths, strict=True
            )
        )
    )


def _transmit_pucch_performance_slot(
    plan: PucchPerformancePlan,
    carrier,
    nue,
    dtype,
    device,
    payload_bits,
    expected,
    slot,
    local,
    samples,
):
    """Assemble the PDU payloads and transmit their composed OFDM slot."""
    payload_offset = 0
    transmit_grid = torch.zeros(
        (carrier.subcarriers, 14, nue * carrier.ue_antennas), dtype=dtype, device=device
    )
    for pdu, (n1, n2), channel_index in zip(
        plan.config.pdus, plan._payload_lengths, plan._pdu_channel_indices, strict=True
    ):
        (one, two, payload_offset) = _select_pucch_performance_pdu_payload(
            device=device,
            plan=plan,
            payload_bits=payload_bits,
            pdu=pdu,
            n1=n1,
            n2=n2,
            payload_offset=payload_offset,
        )
        payload = PucchPayload(one, two)
        expected.append(payload)
        antenna_start = channel_index * carrier.ue_antennas
        transmit_pucch(
            pdu=pdu,
            carrier=carrier,
            tables=plan._tables,
            payload=payload,
            slot_index=slot,
            device=device,
            dtype=dtype,
            record_resource_elements=False,
            output_grid=transmit_grid[
                ..., antenna_start : antenna_start + carrier.ue_antennas
            ],
        )
    waveforms = ofdm_modulate(
        transmit_grid,
        fft_size=carrier.fft_size,
        cp_long=carrier.cp_long,
        cp_short=carrier.cp_short,
        numerology=carrier.numerology,
        slot_index=local,
        samples_per_slot=samples,
        batched=plan.policy.fidelity == "fast",
    )
    return waveforms


def _propagate_pucch_performance_waveforms(
    plan: PucchPerformancePlan,
    waveforms,
    global_slot,
    frame_index,
    samples,
    carrier,
    device,
    clean,
):
    """Propagate the slot with the existing AWGN or legacy/continuous TDL fidelity policy."""
    if plan.policy.fidelity == "fast":
        assert plan._matrix_batch is not None
        if plan.config.channel.channel_type.upper() == "AWGN":
            clean = waveforms @ plan._matrix_batch[:, 0, :]
        else:
            (matrices, start_offset, absolute_sample) = plan._graph_matrix_window(
                global_slot, frame_index, samples
            )
            if plan.config.legacy_slot_channel:
                clean = apply_tdl_channels_batched(
                    waveforms,
                    plan._matrix_batch,
                    plan._tdl_configs,
                    slot_index=global_slot,
                    numerology=carrier.numerology,
                    matrix_start_batch=tdl_frame_start_batch(
                        plan._tdl_configs[0], frame_index
                    ),
                )
            else:
                (clean, plan._tdl_fir_state, plan._tdl_delay_state) = (
                    apply_tdl_channels_batched_continuous(
                        waveforms,
                        matrices,
                        plan._tdl_configs,
                        absolute_start_sample=torch.as_tensor(
                            absolute_sample, dtype=torch.int64, device=device
                        ),
                        start_offset_in_batch=start_offset,
                        fir_state=plan._tdl_fir_state,
                        delay_state=plan._tdl_delay_state,
                    )
                )
    elif plan.config.channel.channel_type.upper() == "AWGN":
        for index, matrix in enumerate(plan._matrices):
            clean += apply_flat_channel(
                waveforms[:, index : index + 1], matrix, gain=1.0
            )
    else:
        (matrices, start_offset, absolute_sample) = plan._graph_matrix_window(
            global_slot, frame_index, samples
        )
        if plan.config.legacy_slot_channel:
            clean = apply_tdl_channels_batched(
                waveforms,
                plan._matrix_batch,
                plan._tdl_configs,
                slot_index=global_slot,
                numerology=carrier.numerology,
                matrix_start_batch=tdl_frame_start_batch(
                    plan._tdl_configs[0], frame_index
                ),
            )
        else:
            (clean, plan._tdl_fir_state, plan._tdl_delay_state) = (
                apply_tdl_channels_batched_continuous(
                    waveforms,
                    matrices,
                    plan._tdl_configs,
                    absolute_start_sample=torch.as_tensor(
                        absolute_sample, dtype=torch.int64, device=device
                    ),
                    start_offset_in_batch=start_offset,
                    fir_state=plan._tdl_fir_state,
                    delay_state=plan._tdl_delay_state,
                )
            )
    return clean


def _receive_pucch_performance_slot(
    plan: PucchPerformancePlan, clean, carrier, local, dtype, slot
):
    """Add receiver noise, cross the existing quantization boundary, and detect the received slot."""
    if plan._generator is None:
        (noise, raw) = add_awgn(
            clean,
            plan.config.channel.snr_db,
            plan._stream,
            draw_site="pucch.performance.noise",
        )
    else:
        (noise, raw) = add_awgn_torch(
            clean, plan.config.channel.snr_db, plan._generator
        )
    grid = ofdm_demodulate(
        raw,
        subcarriers=carrier.subcarriers,
        symbols_per_slot=14,
        fft_size=carrier.fft_size,
        cp_long=carrier.cp_long,
        cp_short=carrier.cp_short,
        numerology=carrier.numerology,
        slot_index=local,
        batched=plan.policy.fidelity == "fast",
    )
    grid = complex_fp16nv(grid, 2).to(dtype)
    grid = bfp_roundtrip(
        grid, iq_width=14, maximum_resource_elements=carrier.subcarriers
    )
    grid = complex_fp16nv(grid, 2).to(dtype)
    detections = execute_channel_graph(
        plan,
        (
            "pucch-performance-rx",
            slot,
            tuple((pdu.format_type for pdu in plan.config.pdus)),
            tuple(grid.shape),
            str(grid.dtype),
        ),
        lambda values: plan._detect_slot(values, slot),
        grid,
        accepted_auto=True,
    )
    return detections


def _accumulate_pucch_performance_slot_detections(
    plan: PucchPerformancePlan, expected, detections, statistics, device
) -> None:
    """Accumulate payload detection errors and measurement errors in their original PDU order."""
    for pdu, payload, detection in zip(
        plan.config.pdus, expected, detections, strict=True
    ):
        tx = payload.sequence1
        rx = detection.sequence1[: tx.numel()]
        if pdu.format_type in (0, 1, 2) and plan.config.test_mode != 4:
            statistics.total += tx.numel()
            if pdu.dtx:
                statistics.false += torch.count_nonzero(rx == 0)
            elif pdu.format_type == 2:
                statistics.miss += torch.where(
                    detection.dtx.bool(),
                    torch.as_tensor(tx.numel(), dtype=torch.int64, device=device),
                    torch.count_nonzero((tx == 0) & (rx != 0)),
                )
            else:
                statistics.miss += torch.count_nonzero(
                    (tx == 0) & ((rx == 1) | (rx == 2))
                )
                statistics.nack += torch.count_nonzero((tx == 1) & (rx == 0))
        else:
            statistics.total += 1
            statistics.uci_error += (~torch.all(tx == rx)).to(torch.int64)
        valid = (~detection.dtx.bool()).to(plan.policy.real_dtype)
        statistics.timing_count += valid.to(torch.int64)
        statistics.sinr_count += 1
        statistics.timing_squared += (
            valid
            * (
                detection.timing_microseconds * 1e-06
                - plan.config.channel.delay_seconds
            ).square()
        )
        statistics.sinr_squared += (
            detection.sinr_db - plan.config.channel.snr_db
        ).square()


def _decode_pucch_performance_polar_groups(
    plan: PucchPerformancePlan, detections
) -> None:
    """Batch and restore polar-decoded PDU sequences in their original detection positions."""
    polar_groups: dict[tuple[int, int], list[int]] = {}
    for index, (pdu, polar) in enumerate(
        zip(plan.config.pdus, plan._polar, strict=True)
    ):
        if polar is not None:
            key = (sum(payload_lengths(pdu)), detections[index].front_end_llrs.numel())
            polar_groups.setdefault(key, []).append(index)
    for (bits, encoded), indices in polar_groups.items():
        prepared = plan._polar[indices[0]]
        assert prepared is not None
        batch_llrs = torch.stack(
            [detections[index].front_end_llrs for index in indices]
        )
        (decoded, crc) = decode_uci_polar_batch(
            batch_llrs,
            bits,
            encoded,
            list_length=plan.config.algorithm.list_length,
            prepared=prepared,
        )
        for row, index in enumerate(indices):
            detections[index] = replace(
                detections[index], sequence1=decoded[row], crc_error1=crc[row]
            )


def _prepare_pucch_performance_f0_groups(plan: PucchPerformancePlan, grid, slot):
    """Prepare one format-zero receiver group for each distinct member tuple."""
    f0_groups = {}
    for pdu, members in zip(plan.config.pdus, plan._groups, strict=True):
        if pdu.format_type == 0 and members not in f0_groups:
            f0_groups[members] = prepare_pucch_f0_group(
                pdu=pdu,
                tables=plan._tables,
                grid=grid,
                slot=slot,
                group_members=members,
            )
    return f0_groups


def _prepare_pucch_performance_channel_groups(plan: PucchPerformancePlan) -> None:
    """Bind PDUs to UE channels and prepare their payload sizes and fading configurations."""
    ue_order = tuple(dict.fromkeys((pdu.ue_index for pdu in plan.config.pdus)))
    plan._channel_groups = tuple(
        (
            tuple(
                (
                    index
                    for (index, pdu) in enumerate(plan.config.pdus)
                    if pdu.ue_index == ue
                )
            )
            for ue in ue_order
        )
    )
    channel_indices = [0] * len(plan.config.pdus)
    for channel_index, group in enumerate(plan._channel_groups):
        for pdu_index in group:
            channel_indices[pdu_index] = channel_index
    plan._pdu_channel_indices = tuple(channel_indices)
    plan._payload_lengths = tuple((payload_lengths(pdu) for pdu in plan.config.pdus))
    plan._payload_bit_counts = torch.as_tensor(
        [n1 for (n1, _n2) in plan._payload_lengths],
        dtype=torch.int64,
        device=plan.context.device,
    )
    plan._tdl_configs = tuple(
        (plan._tdl(index) for index in range(len(plan._channel_groups)))
    )


def _prepare_pucch_performance_receiver_groups(plan: PucchPerformancePlan) -> None:
    """Group overlapping receiver resources and compatible format-one detection batches."""
    plan._groups = tuple(
        (
            tuple(
                (
                    other
                    for other in plan.config.pdus
                    if other.format_type == pdu.format_type
                    and other.bwp_start + other.prb_start
                    == pdu.bwp_start + pdu.prb_start
                    and (other.start_symbol == pdu.start_symbol)
                )
            )
            for pdu in plan.config.pdus
        )
    )
    f1_groups = {}
    for index, pdu in enumerate(plan.config.pdus):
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
    plan._f1_batches = (
        tuple((tuple(indices) for indices in f1_groups.values() if len(indices) > 1))
        if plan.policy.fidelity == "fast"
        else ()
    )


def _prepare_pucch_performance_channel_matrices(plan: PucchPerformancePlan) -> None:
    """Prepare AWGN or TDL matrices and their CFO and gain tensors in the existing RNG order."""
    matrices = []
    if plan.config.channel.channel_type.upper() == "AWGN":
        stream = ThreefryStream(plan.config.case_id, device=plan.context.device)
        count = plan.config.carrier.gnb_antennas
        for index in range(len(plan._channel_groups)):
            stream.seek(LLS_PUCCH_INITIAL_RNG_OFFSET + 2 * index * count)
            with rng_draw_site("pucch.performance.awgn.matrix"):
                phase = reshape_fortran(stream.rand(count), (1, count)).to(
                    plan.policy.real_dtype
                )
            matrices.append(
                torch.polar(torch.ones_like(phase), 2 * torch.pi * phase).to(
                    plan.policy.complex_dtype
                )
            )
    else:
        matrices = [
            derive_tdl_frame(
                config, 0, device=plan.context.device, dtype=plan.policy.complex_dtype
            )
            for config in plan._tdl_configs
        ]
    plan._matrices = tuple(matrices)
    plan._matrix_batch = torch.stack(plan._matrices)
    plan._tdl_cfo = torch.as_tensor(
        [config.cfo_hz for config in plan._tdl_configs],
        dtype=plan.policy.real_dtype,
        device=plan.context.device,
    )
    plan._tdl_gains = torch.as_tensor(
        [config.gain for config in plan._tdl_configs],
        dtype=plan.policy.real_dtype,
        device=plan.context.device,
    )


def _prepare_pucch_performance_polar_decoders(plan: PucchPerformancePlan) -> None:
    """Prepare each PDU polar decoder using the existing format-dependent encoded length."""
    polar = []
    for pdu in plan.config.pdus:
        bits = sum(payload_lengths(pdu))
        encoded = (
            pdu.symbol_count * pdu.prb_size * 16
            if pdu.format_type == 2
            else derive_format3_sizes(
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
            if pdu.format_type == 3
            else 0
        )
        polar.append(
            prepare_uci_polar_decoder(bits, encoded, device=plan.context.device)
            if bits >= 12
            else None
        )
    plan._polar = tuple(polar)


def _summarize_pucch_performance_graph_detections(
    expected, detections, plan: PucchPerformancePlan, device
):
    """Reduce graph-slot detection counters and measurement powers into the existing two statistic tensors."""
    false = torch.zeros((), dtype=torch.int64, device=device)
    nack = torch.zeros_like(false)
    miss = torch.zeros_like(false)
    uci = torch.zeros_like(false)
    timing_count = torch.zeros_like(false)
    sinr_count = torch.zeros_like(false)
    timing_squared = torch.zeros((), dtype=plan.policy.real_dtype, device=device)
    sinr_squared = torch.zeros_like(timing_squared)
    assert plan._payload_bit_counts is not None
    for pdu_index, (pdu, current, detection) in enumerate(
        zip(plan.config.pdus, expected, detections, strict=True)
    ):
        tx = current.sequence1
        rx = detection.sequence1[: tx.numel()]
        if pdu.format_type in (0, 1, 2) and plan.config.test_mode != 4:
            if pdu.dtx:
                false += torch.count_nonzero(rx == 0)
            elif pdu.format_type == 2:
                miss += torch.where(
                    detection.dtx.bool(),
                    plan._payload_bit_counts[pdu_index],
                    torch.count_nonzero((tx == 0) & (rx != 0)),
                )
            else:
                miss += torch.count_nonzero((tx == 0) & ((rx == 1) | (rx == 2)))
                nack += torch.count_nonzero((tx == 1) & (rx == 0))
        else:
            uci += (~torch.all(tx == rx)).to(torch.int64)
        valid = (~detection.dtx.bool()).to(plan.policy.real_dtype)
        timing_count += valid.to(torch.int64)
        sinr_count += 1
        timing_squared += (
            valid
            * (
                detection.timing_microseconds * 1e-06
                - plan.config.channel.delay_seconds
            ).square()
        )
        sinr_squared += (detection.sinr_db - plan.config.channel.snr_db).square()
    result = (
        torch.stack((false, nack, miss, uci, timing_count, sinr_count)),
        torch.stack((timing_squared, sinr_squared)),
    )
    return result


def _select_pucch_performance_pdu_payload(
    device, plan: PucchPerformancePlan, payload_bits, pdu, n1, n2, payload_offset
):
    """Select DTX, forced, or random PDU payload sequences and advance only the consumed random bit offset."""
    if pdu.dtx:
        one = torch.full((n1,), 2, dtype=torch.uint8, device=device)
        two = torch.full((n2,), 2, dtype=torch.uint8, device=device)
    elif plan.config.force_payload == "zeros":
        one = torch.zeros(n1, dtype=torch.uint8, device=device)
        two = torch.zeros(n2, dtype=torch.uint8, device=device)
    elif plan.config.force_payload == "ones":
        one = torch.ones(n1, dtype=torch.uint8, device=device)
        two = torch.ones(n2, dtype=torch.uint8, device=device)
    else:
        one = payload_bits[payload_offset : payload_offset + n1]
        payload_offset += n1
        two = payload_bits[payload_offset : payload_offset + n2]
        payload_offset += n2
    return (one, two, payload_offset)


class PucchPerformancePlan(PreparedPlan[None, PucchPerformanceResult]):
    def __init__(
        self,
        config: PucchPerformanceConfig,
        policy: ExecutionPolicy,
        *,
        context: DeviceContext | None = None,
        telemetry: RuntimeTelemetry | None = None,
    ) -> None:
        if policy.fidelity == "exact" and (
            policy.precision != "fp64" or policy.resolved_noise_backend != "threefry"
        ):
            raise ValueError("exact PUCCH performance requires fp64 and Threefry")
        if policy.fidelity == "fast" and (
            policy.precision,
            policy.resolved_noise_backend,
        ) not in {("fp32", "torch"), ("fp32", "threefry"), ("fp64", "threefry")}:
            raise ValueError(
                "fast PUCCH performance requires fp32 with Torch or Threefry, or fp64 with Threefry noise"
            )
        super().__init__(
            policy,
            context=context or DeviceContext.create(policy, create_stream=True),
            telemetry=telemetry,
        )
        self.config = config
        self._tables = None
        self._rx_tables = None
        self._matrices = ()
        self._matrix_batch = None
        self._stream = ThreefryStream(config.case_id, device=self.context.device)
        self._generator = None
        self._polar = ()
        self._tdl_configs = ()
        self._channel_groups = ()
        self._pdu_channel_indices = ()
        self._payload_lengths = ()
        self._payload_bit_counts = None
        self._groups = ()
        self._f1_batches = ()
        self._noise_templates = {}
        self._tdl_cfo = None
        self._tdl_gains = None
        self._tdl_fir_state = None
        self._tdl_delay_state = None
        self._performance_graphs = (
            PerformanceGraphCache(
                telemetry=self.telemetry,
                stream=self.context.stream,
                warmup=active_graph_warmup(),
                counter_prefix="pucch_performance",
            )
            if self.context.device.type == "cuda" and self.context.stream is not None
            else None
        )

    @property
    def graph_supported(self) -> bool:
        return self._performance_graphs is not None

    @property
    def graph_blockers(self) -> tuple[str, ...]:
        return (
            ()
            if self.graph_supported
            else ("PUCCH CUDA graphs are unavailable on CPU",)
        )

    def _detect_slot(self, grid: torch.Tensor, slot: int):
        assert self._tables is not None and self._rx_tables is not None
        carrier = self.config.carrier
        f0_groups = _prepare_pucch_performance_f0_groups(self, grid, slot)
        batched_f1 = {index for indices in self._f1_batches for index in indices}
        detections = []
        for index, (pdu, polar, members) in enumerate(
            zip(self.config.pdus, self._polar, self._groups, strict=True)
        ):
            detections.append(
                None
                if index in batched_f1
                else detect_pucch(
                    pdu=pdu,
                    carrier=carrier,
                    tables=self._tables,
                    receiver_tables=self._rx_tables,
                    grid=grid,
                    slot_index=slot,
                    algorithm=self.config.algorithm,
                    prepared_polar=polar,
                    group_size=len(members),
                    group_members=members,
                    prepared_f0=f0_groups.get(members),
                    defer_polar=polar is not None,
                )
            )
        for indices in self._f1_batches:
            values = detect_pucch_f1_batch(
                pdus=tuple((self.config.pdus[index] for index in indices)),
                carrier=carrier,
                tables=self._tables,
                rx_tables=self._rx_tables,
                grid=grid,
                slot_index=slot,
                group_sizes=tuple((len(self._groups[index]) for index in indices)),
            )
            for index, value in zip(indices, values, strict=True):
                detections[index] = value
        if any((value is None for value in detections)):
            raise RuntimeError("PUCCH receiver batch did not produce every detection")
        _decode_pucch_performance_polar_groups(self, detections)
        return tuple(detections)

    def _tdl(self, index: int) -> TdlChannelConfig:
        c = self.config.channel
        carrier = self.config.carrier
        nrx = carrier.gnb_antennas
        phase_count = nrx * 12 * 48 * 2
        return TdlChannelConfig(
            profile="TDLC300-100-Low",
            snr_db=c.snr_db,
            gain=1.0,
            cfo_hz=c.cfo_hz,
            delay_seconds=c.delay_seconds,
            input_antennas=1,
            output_antennas=nrx,
            rng_seed=self.config.case_id,
            phase_rng_seed=self.config.case_id,
            ul_phase_rng_offset=LLS_PUCCH_INITIAL_RNG_OFFSET + 2 * index * phase_count,
            dl_phase_rng_offset=LLS_PUCCH_INITIAL_RNG_OFFSET
            + (2 * index + 1) * phase_count,
            payload_rng_offset=LLS_PUCCH_INITIAL_RNG_OFFSET
            + 2 * len(self._channel_groups) * phase_count,
            doppler_hz=100.0,
            sample_rate_hz=carrier.sample_rate_hz,
            sample_period_seconds=carrier.sample_period_seconds,
            frame_count=self.config.frames,
            paths_per_tap=48,
            batch_rate_hz=15e3,
            path_delays_ns=(
                0.0,
                65.0,
                70.0,
                190.0,
                195.0,
                200.0,
                240.0,
                325.0,
                520.0,
                1045.0,
                1510.0,
                2595.0,
            ),
            path_powers_db=(
                -6.9,
                0.0,
                -7.7,
                -2.5,
                -2.4,
                -9.9,
                -8.0,
                -6.6,
                -7.1,
                -13.0,
                -14.2,
                -16.0,
            ),
            rx_power_scaling_db=0.0,
            fp16_algorithm=2,
            legacy_slot_channel=self.config.legacy_slot_channel,
        )

    def _prepare(self) -> None:
        self._tables = load_pucch_tables()
        self._rx_tables = prepare_receiver_tables(
            self.config.carrier.numerology,
            device=self.context.device,
            dtype=self.policy.complex_dtype,
        )
        _prepare_pucch_performance_channel_groups(self)
        _prepare_pucch_performance_receiver_groups(self)
        _prepare_pucch_performance_channel_matrices(self)
        _prepare_pucch_performance_polar_decoders(self)
        # LLS's PUCCH-only fast lane crosses to NumPy before adding noise,
        # so its DTX/false-detection points still consume the case-local
        # Threefry stream.  Preserve that threshold-sensitive contract while
        # keeping Torch noise for the payload-bearing fast performance modes.
        if (
            self.policy.resolved_noise_backend == "torch"
            and self.config.test_mode
            not in (
                1,
                6,
            )
        ):
            self._generator = torch.Generator(device=self.context.device)
        self._noise_templates = {
            local: torch.empty(
                (
                    self.config.carrier.samples_per_slot(local),
                    self.config.carrier.gnb_antennas,
                ),
                dtype=self.policy.complex_dtype,
                device=self.context.device,
            )
            for local in range(2**self.config.carrier.numerology)
        }

    def _graph_matrix_window(
        self,
        global_slot: int,
        frame_index: int,
        samples: int,
    ) -> tuple[torch.Tensor, int, int]:
        assert self._matrix_batch is not None
        if self.config.channel.channel_type.upper() == "AWGN":
            return self._matrix_batch, 0, global_slot * samples
        config = self._tdl_configs[0]
        absolute_sample = round(
            global_slot
            * 1e-3
            / (2**self.config.carrier.numerology)
            / config.sample_period_seconds
        )
        absolute_batch, offset = divmod(absolute_sample, config.batch_samples)
        count = math.ceil((offset + samples) / config.batch_samples)
        origin = tdl_frame_start_batch(config, frame_index)
        first = absolute_batch - origin
        window = self._matrix_batch[..., first : first + count]
        if window.shape[-1] != count:
            raise ValueError("PUCCH TDL frame window is shorter than one slot")
        return window, offset, absolute_sample

    def _execute_graph_slot(
        self,
        *,
        global_slot: int,
        frame_index: int,
        slot: int,
        local: int,
        samples: int,
        payload_bits: torch.Tensor,
        standard: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        carrier = self.config.carrier
        device = self.context.device
        dtype = self.policy.complex_dtype
        (matrices, start_offset, absolute_sample) = self._graph_matrix_window(
            global_slot, frame_index, samples
        )
        values = {"payload": payload_bits, "matrices": matrices, "standard": standard}
        if self.config.channel.channel_type.upper() != "AWGN":
            config = self._tdl_configs[0]
            nue = len(self._channel_groups)
            if self._tdl_fir_state is None:
                self._tdl_fir_state = torch.zeros(
                    (nue, carrier.gnb_antennas, config.fir_length - 1),
                    dtype=dtype,
                    device=device,
                )
            if self._tdl_delay_state is None:
                delay = round(config.delay_seconds / config.sample_period_seconds)
                self._tdl_delay_state = torch.zeros(
                    (nue, delay, carrier.gnb_antennas), dtype=dtype, device=device
                )
            values["absolute_start_sample"] = torch.as_tensor(
                absolute_sample, dtype=torch.int64, device=device
            )
            values["fir_state"] = self._tdl_fir_state
            values["delay_state"] = self._tdl_delay_state
        key = (
            "slot",
            slot,
            local,
            self.config.channel.channel_type.upper(),
            tuple(payload_bits.shape),
            tuple(matrices.shape),
            tuple(standard.shape),
            tuple((pdu.format_type for pdu in self.config.pdus)),
            start_offset,
        )

        def execute(graph_values):
            payload = graph_values["payload"]
            offset = 0
            expected = []
            grid = torch.zeros(
                (
                    carrier.subcarriers,
                    14,
                    len(self._channel_groups) * carrier.ue_antennas,
                ),
                dtype=dtype,
                device=device,
            )
            for pdu, (n1, n2), channel_index in zip(
                self.config.pdus,
                self._payload_lengths,
                self._pdu_channel_indices,
                strict=True,
            ):
                one, two, offset = _select_pucch_performance_pdu_payload(
                    device=device,
                    plan=self,
                    payload_bits=payload,
                    pdu=pdu,
                    n1=n1,
                    n2=n2,
                    payload_offset=offset,
                )
                current = PucchPayload(one, two)
                expected.append(current)
                antenna_start = channel_index * carrier.ue_antennas
                transmit_pucch(
                    pdu=pdu,
                    carrier=carrier,
                    tables=self._tables,
                    payload=current,
                    slot_index=slot,
                    device=device,
                    dtype=dtype,
                    record_resource_elements=False,
                    output_grid=grid[
                        ..., antenna_start : antenna_start + carrier.ue_antennas
                    ],
                )
            waveforms = ofdm_modulate(
                grid,
                fft_size=carrier.fft_size,
                cp_long=carrier.cp_long,
                cp_short=carrier.cp_short,
                numerology=carrier.numerology,
                slot_index=local,
                samples_per_slot=samples,
                batched=self.policy.fidelity == "fast",
            )
            if self.config.channel.channel_type.upper() != "AWGN":
                (clean, next_fir, next_delay) = apply_tdl_channels_batched_continuous(
                    waveforms,
                    graph_values["matrices"],
                    self._tdl_configs,
                    absolute_start_sample=graph_values["absolute_start_sample"],
                    start_offset_in_batch=start_offset,
                    fir_state=graph_values["fir_state"],
                    delay_state=graph_values["delay_state"],
                    cfo_hz=self._tdl_cfo,
                    gains=self._tdl_gains,
                )
            elif self.policy.fidelity == "fast":
                clean = waveforms @ graph_values["matrices"][:, 0, :]
            else:
                clean = torch.zeros(
                    (samples, carrier.gnb_antennas), dtype=dtype, device=device
                )
                for index, matrix in enumerate(graph_values["matrices"]):
                    wave = waveforms[:, index : index + 1]
                    clean += apply_flat_channel(wave, matrix, gain=1.0)
            (_noise, raw) = apply_awgn_standard(
                clean, self.config.channel.snr_db, graph_values["standard"]
            )
            received = ofdm_demodulate(
                raw,
                subcarriers=carrier.subcarriers,
                symbols_per_slot=14,
                fft_size=carrier.fft_size,
                cp_long=carrier.cp_long,
                cp_short=carrier.cp_short,
                numerology=carrier.numerology,
                slot_index=local,
                batched=self.policy.fidelity == "fast",
            )
            received = complex_fp16nv(received, 2).to(dtype)
            received = bfp_roundtrip(
                received, iq_width=14, maximum_resource_elements=carrier.subcarriers
            )
            received = complex_fp16nv(received, 2).to(dtype)
            detections = self._detect_slot(received, slot)
            result = _summarize_pucch_performance_graph_detections(
                expected=expected, detections=detections, plan=self, device=device
            )
            if self.config.channel.channel_type.upper() != "AWGN":
                return (*result, next_fir, next_delay)
            return result

        if self._performance_graphs is None:
            return execute(values)
        return self._performance_graphs.execute(key, execute, values)

    def _run(self, inputs: None) -> PucchPerformanceResult:
        del inputs
        assert self._tables is not None and self._rx_tables is not None
        carrier = self.config.carrier
        device = self.context.device
        dtype = self.policy.complex_dtype
        nue = len(self._channel_groups)
        nrx = carrier.gnb_antennas
        _reset_pucch_performance_streams(self, nue, nrx)
        total = 0
        false = torch.zeros((), dtype=torch.int64, device=device)
        nack = torch.zeros((), dtype=torch.int64, device=device)
        miss = torch.zeros((), dtype=torch.int64, device=device)
        uci_error = torch.zeros((), dtype=torch.int64, device=device)
        timing_count = torch.zeros((), dtype=torch.int64, device=device)
        sinr_count = torch.zeros((), dtype=torch.int64, device=device)
        timing_squared = torch.zeros((), dtype=self.policy.real_dtype, device=device)
        sinr_squared = torch.zeros((), dtype=self.policy.real_dtype, device=device)
        statistics = _PucchPerformanceStatistics(
            total=total,
            false=false,
            nack=nack,
            miss=miss,
            uci_error=uci_error,
            timing_count=timing_count,
            sinr_count=sinr_count,
            timing_squared=timing_squared,
            sinr_squared=sinr_squared,
        )
        slots = self.config.frames * carrier.slots_per_frame
        graph_backend = (
            self._performance_graphs is not None
            and active_optimization_backend() in ("graph", "auto")
        )
        # Capturing TX/channel/RX for all slot-dependent PUCCH sequences is
        # profitable for statistical multi-frame runs.  A one-frame smoke
        # campaign cannot amortize those cold captures, so retain its lighter
        # detector-leaf graphs.
        full_graph_backend = (
            graph_backend
            and self.config.frames > 1
            and (not self.config.legacy_slot_channel)
        )
        for global_slot in range(slots):
            frame_index = global_slot // carrier.slots_per_frame
            _refresh_pucch_performance_tdl_frame(
                plan=self,
                frame_index=frame_index,
                global_slot=global_slot,
                carrier=carrier,
            )
            slot = global_slot % carrier.slots_per_frame
            local = slot % 2**carrier.numerology
            samples = carrier.samples_per_slot(local)
            clean = torch.zeros((samples, nrx), dtype=dtype, device=device)
            expected = []
            payload_bits = _draw_pucch_performance_payload_bits(self)
            if full_graph_backend:
                _accumulate_pucch_performance_graph_slot(
                    plan=self,
                    local=local,
                    global_slot=global_slot,
                    frame_index=frame_index,
                    slot=slot,
                    samples=samples,
                    payload_bits=payload_bits,
                    statistics=statistics,
                )
                continue
            waveforms = _transmit_pucch_performance_slot(
                plan=self,
                carrier=carrier,
                nue=nue,
                dtype=dtype,
                device=device,
                payload_bits=payload_bits,
                expected=expected,
                slot=slot,
                local=local,
                samples=samples,
            )
            clean = _propagate_pucch_performance_waveforms(
                plan=self,
                waveforms=waveforms,
                global_slot=global_slot,
                frame_index=frame_index,
                samples=samples,
                carrier=carrier,
                device=device,
                clean=clean,
            )
            detections = _receive_pucch_performance_slot(
                plan=self,
                clean=clean,
                carrier=carrier,
                local=local,
                dtype=dtype,
                slot=slot,
            )
            _accumulate_pucch_performance_slot_detections(
                plan=self,
                expected=expected,
                detections=detections,
                statistics=statistics,
                device=device,
            )
        counts = {
            1: statistics.false,
            6: statistics.false,
            2: statistics.nack,
            7: statistics.nack,
            3: statistics.miss,
            8: statistics.miss,
            4: statistics.uci_error,
        }
        summary = (
            torch.stack(
                (
                    statistics.false,
                    statistics.nack,
                    statistics.miss,
                    statistics.uci_error,
                    counts[self.config.test_mode],
                    statistics.timing_count,
                    statistics.sinr_count,
                )
            )
            .detach()
            .cpu()
        )
        (
            false_value,
            nack_value,
            miss_value,
            uci_value,
            errors,
            timing_samples,
            sinr_samples,
        ) = (int(value) for value in summary)
        metric_summary = (
            torch.stack(
                (
                    torch.sqrt(
                        statistics.timing_squared / statistics.timing_count.clamp_min(1)
                    ),
                    torch.sqrt(
                        statistics.sinr_squared / statistics.sinr_count.clamp_min(1)
                    ),
                )
            )
            .detach()
            .cpu()
        )
        timing = float(metric_summary[0]) if timing_samples else float("nan")
        sinr = float(metric_summary[1]) if sinr_samples else float("nan")
        return PucchPerformanceResult(
            total=statistics.total,
            errors=errors,
            false_count=false_value,
            nack_to_ack=nack_value,
            missed_ack=miss_value,
            uci_errors=uci_value,
            timing_rmse_seconds=timing,
            sinr_rmse_db=sinr,
        )

    def _reset(self) -> None:
        if self._performance_graphs is not None:
            self._performance_graphs.close()
        self._tables = None
        self._rx_tables = None
        self._matrices = ()
        self._matrix_batch = None
        self._polar = ()
        self._generator = None
        self._tdl_configs = ()
        self._tdl_cfo = None
        self._tdl_gains = None
        self._channel_groups = ()
        self._pdu_channel_indices = ()
        self._payload_lengths = ()
        self._payload_bit_counts = None
        self._groups = ()
        self._f1_batches = ()
        self._noise_templates = {}


@dataclass(frozen=True, slots=True)
class PucchPerformancePoint:
    config: PucchPerformanceConfig
    result: PucchPerformanceResult


PERFORMANCE_SWEEP_CONTRACT = PerformanceSweepContract(
    strategy=PerformanceSweepStrategy.DIRECT_PLAN,
    plan_lifetime="point",
    mutable_state_reset="reconstruct the prepared PUCCH plan for every SNR point",
    rng_lifetime="point",
    entity_binding="one or more PUCCH UEs and one PHY-DU receiver",
    telemetry="PucchPerformancePlan runtime telemetry",
    result_projection="PucchPerformancePoint",
)


def run_pucch_performance_sweep(
    case_id: int,
    offsets_db: tuple[float, ...],
    *,
    format_type: int,
    test_mode: int,
    frames: int,
    version: str,
    policy: ExecutionPolicy,
    legacy_slot_channel: bool = False,
) -> tuple[PucchPerformancePoint, ...]:
    """Run an ordered PUCCH SNR sweep through the declared point lifecycle."""

    work = tuple(
        PerformanceSweepPoint(
            identity=f"pucch-{case_id}-snr-{index}",
            signature=f"pucch-point-{case_id}-{index}",
            value=config,
        )
        for index, offset_db in enumerate(offsets_db)
        for config in (
            resolve_performance_case(
                case_id,
                format_type=format_type,
                test_mode=test_mode,
                frames=frames,
                snr_offset_db=float(offset_db),
                version=version,
                legacy_slot_channel=legacy_slot_channel,
            ),
        )
    )

    def executor_factory(point):
        plan = PucchPerformancePlan(point.value, policy)
        return CallablePerformancePointExecutor(
            lambda config: PucchPerformancePoint(config, plan.run(None)),
            close_state=plan.close,
            prepare_state=plan.prepare,
        )

    return PerformanceSweepRunner(PERFORMANCE_SWEEP_CONTRACT).run(
        work, executor_factory
    )


def run_pucch_performance_point(
    case_id: int,
    *,
    format_type: int,
    test_mode: int,
    frames: int,
    snr_offset_db: float,
    version: str,
    policy: ExecutionPolicy,
    legacy_slot_channel: bool = False,
) -> PucchPerformancePoint:
    """Run one PUCCH point without CLI selection or reporting."""

    return run_pucch_performance_sweep(
        case_id,
        (float(snr_offset_db),),
        format_type=format_type,
        test_mode=test_mode,
        frames=frames,
        version=version,
        policy=policy,
        legacy_slot_channel=legacy_slot_channel,
    )[0]


__all__ = [
    "PERFORMANCE_SWEEP_CONTRACT",
    "PucchPerformancePlan",
    "PucchPerformancePoint",
    "PucchPerformanceResult",
    "run_pucch_performance_point",
    "run_pucch_performance_sweep",
]
