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

"""Prepared GPU-native repeated-slot PUSCH performance workflow."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields, is_dataclass, replace
from types import MappingProxyType
from typing import TypeVar

import torch

from aerial_lls.channel import (
    add_awgn,
    add_awgn_torch,
    apply_awgn_standard,
    apply_cdl_channel,
    apply_flat_channel,
    apply_tdl_channel,
    apply_tdl_channel_continuous,
    apply_time_impairments,
    derive_cdl_realization,
    derive_channel_matrix,
    derive_tdl_frame,
    derive_tdl_matrix,
    draw_awgn_standard,
    flat_frequency_response_for_slot,
    tdl_frame_start_batch,
    tdl_frequency_response_for_slot,
)
from aerial_lls.common import ofdm_demodulate
from aerial_lls.fec.ldpc import (
    LdpcDecoderState,
    ldpc_parity_nodes,
    prepare_ldpc_decoder,
)
from aerial_lls.fec.uci.polar_decoder import (
    PreparedUciPolarDecoderState,
    prepare_uci_polar_decoder,
)
from aerial_lls.runtime import (
    DeviceContext,
    ExecutionPolicy,
    PerformanceGraphCache,
    PreparedPlan,
    RuntimeTelemetry,
    ThreefryStream,
    numerical_stage,
    rng_draw_site,
)
from aerial_lls.runtime.cuda_graph import TensorTree
from aerial_lls.runtime.numerical_policy import (
    active_graph_warmup,
    active_optimization_backend,
)

from .channel_estimator import PuschChannelEstimator
from .components import PuschCallableComponent, PuschComponentGraph
from .config import (
    AwgnChannelConfig,
    CdlChannelConfig,
    PuschCaseConfig,
    TdlChannelConfig,
)
from .harq import (
    PuschHarqProcessState,
    advance_pusch_harq_state,
    schedule_pusch_harq_attempt,
)
from .receiver_performance import (
    PuschPerformanceDecodeInput,
    PuschPerformanceFrontendResult,
    PuschPerformanceRxResult,
    assemble_pusch_performance_receive,
    complete_pusch_performance_receive,
    decode_pusch_performance_batch,
    prepare_performance_channel_estimators,
    prepare_pusch_performance_decode_input,
    receive_pusch_performance_frontend,
)
from .transmitter import PuschTxResult, _generate_pusch_dmrs, transmit_eager
from .uci import PuschUciRoute, apply_csi_rank_bits, prepare_uci_route

OutputT = TypeVar("OutputT")


@dataclass(frozen=True, slots=True)
class PuschPerformanceSlotResult:
    slot_index: int
    payload: torch.Tensor
    transmit: PuschTxResult
    clean_receive_samples: torch.Tensor
    channel_noise: torch.Tensor
    raw_receive_samples: torch.Tensor
    raw_receive_grid: torch.Tensor
    receiver: PuschPerformanceRxResult
    rng_final_offset: torch.Tensor
    csi1_payload: torch.Tensor | None = None
    csi2_payload: torch.Tensor | None = None
    redundancy_version: int = 0
    new_data_indicator: int = 1


@dataclass(frozen=True, slots=True)
class PuschPerformanceResult:
    slots: tuple[PuschPerformanceSlotResult, ...]
    code_blocks: torch.Tensor
    code_block_errors: torch.Tensor
    transport_blocks: torch.Tensor
    transport_block_errors: torch.Tensor
    cber: torch.Tensor
    tber: torch.Tensor
    cfo_error_hz: torch.Tensor
    timing_error_microseconds: torch.Tensor
    sinr_measurement_db: torch.Tensor
    post_eq_sinr_measurement_db: torch.Tensor
    dmrs_evm_post_eq_sinr_db: torch.Tensor
    data_evm_post_eq_sinr_db: torch.Tensor
    sinr_error_db: torch.Tensor
    post_eq_sinr_error_db: torch.Tensor
    channel_estimation_nmse_db: torch.Tensor
    csi1_bits: torch.Tensor
    csi1_bit_errors: torch.Tensor
    csi1_ber: torch.Tensor
    csi2_bits: torch.Tensor
    csi2_bit_errors: torch.Tensor
    csi2_ber: torch.Tensor


@dataclass(frozen=True, slots=True)
class PuschPerformanceRuntimeState:
    """Candidate/committed state for continuous fading and RNG engines."""

    cdl_filter_state: torch.Tensor | None
    threefry_state: object | None
    torch_generator_state: torch.Tensor | None


def _rms_error(
    observations: torch.Tensor,
    targets: torch.Tensor | float,
) -> torch.Tensor:
    """Reduce measurement error over every slot, matching MATLAB ``mean``."""

    target = torch.as_tensor(
        targets, dtype=observations.dtype, device=observations.device
    )
    return torch.sqrt(torch.mean(torch.abs(observations - target) ** 2))


def _uci_message_error_rate(
    bit_errors: list[torch.Tensor],
    message_count: torch.Tensor,
    *,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Return the LLS PUSCH UCI message-error metric.

    The public report labels this value ``Csi*Ber``, but LLS increments its
    counter once whenever any bit in a decoded UCI message differs and divides
    by the number of transport blocks.  Keep the raw bit-error totals in the
    result while matching that report-level definition here.
    """

    message_errors = torch.count_nonzero(torch.stack(bit_errors))
    return message_errors.to(dtype) / message_count


def _propagate_pusch_performance_radio_slot(
    plan: PuschPerformancePlan,
    graph_backend,
    channel,
    auto_harq,
    config,
    transmit,
    slot,
    stream,
):
    """Propagate and add slot noise using the existing graph and HARQ RNG policies."""
    fused_awgn_graph = (
        graph_backend
        and isinstance(channel, AwgnChannelConfig)
        and (plan._noise_generator is not None)
        and (not auto_harq)
        and (config.csi_part1_bit_length == 0)
        and (config.csi_part2_bit_length == 0)
    )
    if fused_awgn_graph:
        radio_timing = plan.telemetry.begin_device_timing(
            "pusch.awgn_radio_graph_seconds", plan.context.device
        )
        (clean, noise, raw_samples) = plan.components.radio_link.execute(
            plan._awgn_radio_link_graphable, config, transmit
        )
        plan.telemetry.end_device_timing(radio_timing)
    else:
        channel_timing = plan.telemetry.begin_device_timing(
            "pusch.channel_seconds", plan.context.device
        )
        clean = plan.components.radio_link.execute(
            plan._propagate_graphable, config, transmit, slot
        )
        plan.telemetry.end_device_timing(channel_timing)
        # LLS resets Threefry to seed+slot after payload generation only
        # for auto-HARQ. Non-HARQ BLER cases keep one continuous stream
        # across payload and noise draws, including across frame borders.
        if auto_harq:
            stream.reset(slot % (10 * 2**plan.config.carrier.numerology))
        noise_timing = plan.telemetry.begin_device_timing(
            "pusch.noise_seconds", plan.context.device
        )
        (noise, raw_samples) = plan.components.phy_ru.execute(
            plan._ru_receive, config, clean, stream
        )
        plan.telemetry.end_device_timing(noise_timing)
    return (clean, noise, raw_samples)


def _resolve_pusch_performance_genie_channel(
    plan: PuschPerformancePlan, config, channel, carrier, slot, graph_backend
):
    """Build the slot reference channel and preserve AWGN graph reuse and layer normalization."""
    genie_timing = plan.telemetry.begin_device_timing(
        "pusch.genie_seconds", plan.context.device
    )
    genie = None
    if (
        config.receiver.genie_channel_enabled
        or config.receiver.genie_measurements_enabled
        or config.receiver.genie_equalizer_enabled
    ):
        if isinstance(channel, TdlChannelConfig):
            genie = _resolve_pusch_performance_tdl_genie_channel(
                plan=plan, channel=channel, carrier=carrier, slot=slot, config=config
            )
        elif isinstance(channel, AwgnChannelConfig):
            if not isinstance(plan._matrix, torch.Tensor):
                raise RuntimeError("AWGN matrix was not prepared")
            if (
                graph_backend
                and plan._noise_generator is not None
                and (not config.normalize_power_over_layers)
            ):
                if plan._awgn_genie is None:
                    plan._awgn_genie = flat_frequency_response_for_slot(
                        plan._matrix, channel, carrier
                    )[:, : config.allocation.layers]
                genie = plan._awgn_genie
            else:
                genie = flat_frequency_response_for_slot(
                    plan._matrix, channel, carrier
                )[:, : config.allocation.layers]
        else:
            raise NotImplementedError(
                "CDL genie measurements are not implemented for this PUSCH performance configuration"
            )
        if config.normalize_power_over_layers:
            genie = genie / config.allocation.layers**0.5
    plan.telemetry.end_device_timing(genie_timing)
    return genie


def _schedule_pusch_performance_payload(
    stream, auto_harq, harq_state, config, harq_payload
):
    """Draw the scheduled payload and retain or replace it using the current HARQ state."""
    with rng_draw_site("pusch.payload"):
        generated_payload = stream.payload_bits(config.coding.transport_block_size)
    new_data_indicator = int(not auto_harq or harq_state.attempt_count == 0)
    if new_data_indicator:
        harq_payload = generated_payload
    if harq_payload is None:
        raise RuntimeError("PUSCH HARQ payload state was not initialized")
    payload = harq_payload
    if auto_harq:
        (_, config, new_data_indicator, redundancy_version) = (
            schedule_pusch_harq_attempt(config, (config,), harq_state)
        )
    else:
        redundancy_version = config.coding.redundancy_version
    return (config, harq_payload, payload, new_data_indicator, redundancy_version)


def _draw_pusch_performance_csi_payloads(config, stream):
    """Draw CSI part-one and part-two payloads in their original RNG-site order."""
    csi1_payload = None
    if config.csi_part1_bit_length:
        with rng_draw_site("pusch.uci.csi_part1"):
            csi1_payload = apply_csi_rank_bits(
                stream.payload_bits(config.csi_part1_bit_length), config
            )
    csi2_payload = None
    if config.csi_part2_bit_length:
        with rng_draw_site("pusch.uci.csi_part2"):
            csi2_payload = stream.payload_bits(config.csi_part2_bit_length)
    return (csi1_payload, csi2_payload)


def _prepare_pusch_performance_transmit_graph_inputs(
    plan: PuschPerformancePlan, payload, csi1_payload, csi2_payload, carrier, config
):
    """Prepare payload and slot DMRS inputs and the bounded transmit graph signature."""
    graph_backend = (
        active_optimization_backend() in ("graph", "auto") and plan.graph_supported
    )
    empty = torch.empty(0, dtype=torch.uint8, device=plan.context.device)
    values = {
        "payload": payload,
        "csi1": csi1_payload if csi1_payload is not None else empty,
        "csi2": csi2_payload if csi2_payload is not None else empty,
    }
    absolute_slot_index = (
        carrier.slot_index
        if carrier.frame_slot_index is None
        else carrier.frame_slot_index
    )
    dmrs_key = (
        int(absolute_slot_index),
        int(config.coding.redundancy_version),
        tuple(payload.shape),
        tuple(values["csi1"].shape),
        tuple(values["csi2"].shape),
    )
    prepared_dmrs = None
    if graph_backend:
        prepared_dmrs = plan._tx_graph_dmrs.get(dmrs_key)
        if prepared_dmrs is None:
            prepared_dmrs = plan._prepare_transmit_dmrs(config)
            plan._tx_graph_dmrs[dmrs_key] = prepared_dmrs
        values["dmrs"] = prepared_dmrs
    # DMRS depends on the absolute frame-slot index, but it is a
    # dynamic graph input rather than a reason to own 20 otherwise
    # identical TX executables for a mu=1 frame. OFDM CP placement
    # depends only on the slot within the subframe, so retain that
    # bounded distinction together with RV and tensor structure.
    graph_key = (
        int(carrier.slot_index),
        int(config.coding.redundancy_version),
        tuple(payload.shape),
        tuple(values["csi1"].shape),
        tuple(values["csi2"].shape),
        () if prepared_dmrs is None else tuple(prepared_dmrs.shape),
    )
    return (graph_backend, values, graph_key)


def _execute_pusch_performance_transmit(
    plan: PuschPerformancePlan, graph_backend, graph_key, transmit_fn, values
):
    """Execute the transmit callback with the existing graph cache and telemetry."""
    if graph_backend:
        return plan._execute_graph("tx", graph_key, transmit_fn, values)
    return transmit_fn(values)


def _resolve_pusch_performance_sinr_targets(
    config, measurements, default_sinr_target, default_post_eq_sinr_target
):
    """Select measured genie targets or the configured default SINR targets."""
    if config.receiver.genie_measurements_enabled:
        if (
            measurements.genie_sinr_db is None
            or measurements.genie_post_eq_sinr_db is None
        ):
            raise RuntimeError("genie measurement targets were not produced")
        sinr_target = measurements.genie_sinr_db.reshape(-1)[-1]
        post_eq_sinr_target = measurements.genie_post_eq_sinr_db.reshape(-1)[-1]
    else:
        sinr_target = default_sinr_target
        post_eq_sinr_target = default_post_eq_sinr_target
    return (sinr_target, post_eq_sinr_target)


class _PuschEnergyAccumulator:
    """Own slot-ordered power sums and presence for one ratio measurement."""

    def __init__(self, *, dtype: torch.dtype, device: torch.device):
        self.numerator = torch.zeros((), dtype=dtype, device=device)
        self.denominator = torch.zeros_like(self.numerator)
        self.present = False

    def add_if_present(self, numerator, denominator) -> None:
        if numerator is not None:
            self.present = True
            self.numerator.add_(numerator)
            self.denominator.add_(denominator)

    def ratio_db(self) -> torch.Tensor:
        if self.present:
            return 10 * torch.log10(
                self.numerator
                / self.denominator.clamp(min=torch.finfo(self.numerator.dtype).tiny)
            )
        return torch.full_like(self.numerator, torch.nan)


def _reset_pusch_performance_noise_generator(
    plan: PuschPerformancePlan, channel
) -> None:
    """Reset the cached Torch noise generator using the existing HARQ seed policy."""
    if plan._noise_generator is not None:
        # LLS creates its cached Torch generator at the first addNoise
        # call. Auto-HARQ resets the MATLAB stream to PUSCH seed+slot
        # (zero in the first performance slot); continuous-stream cases
        # retain the case seed.
        source_seed = 0 if plan.config.harq.enabled else int(channel.rng_seed)
        noise_seed = (source_seed ^ 5643661627091734345) % (2**63 - 1)
        plan._noise_generator.manual_seed(noise_seed)


def _refresh_pusch_performance_tdl_frame(
    plan: PuschPerformancePlan, channel, frame_index
) -> None:
    """Refresh the frame-streaming TDL matrix only when entering a different frame."""
    if (
        isinstance(channel, TdlChannelConfig)
        and plan._tdl_frame_streaming
        and (frame_index != plan._tdl_frame_index)
    ):
        plan._matrix = derive_tdl_frame(
            channel,
            frame_index,
            device=plan.context.device,
            dtype=plan.policy.complex_dtype,
        )
        plan._tdl_frame_index = frame_index


def _advance_pusch_performance_harq_payload(
    plan: PuschPerformancePlan, auto_harq, receiver, harq_state, harq_payload
):
    """Advance HARQ feedback and release the retained payload only when the process completes."""
    if auto_harq:
        harq_state = advance_pusch_harq_state(
            plan.config,
            harq_state,
            transport_block_failed=bool(receiver.transport_block_error.item()),
            soft_buffer=receiver.derate_matched_llrs,
        )
        if harq_state.attempt_count == 0:
            harq_payload = None
    return (harq_state, harq_payload)


def _resolve_pusch_performance_tdl_genie_channel(
    plan: PuschPerformancePlan, channel, carrier, slot, config
):
    """Resolve the TDL reference channel using the current streamed-frame batch origin."""
    if not isinstance(plan._matrix, torch.Tensor):
        raise RuntimeError("TDL matrix was not prepared")
    genie = tdl_frequency_response_for_slot(
        plan._matrix,
        channel,
        carrier,
        slot_index=slot,
        matrix_start_batch=tdl_frame_start_batch(channel, plan._tdl_frame_index)
        if plan._tdl_frame_streaming and plan._tdl_frame_index is not None
        else 0,
    )[:, : config.allocation.layers]
    return genie


def _prepare_pusch_performance_tdl_graph_inputs(
    plan: PuschPerformancePlan, slot, waveform, channel, values
):
    """Prepare the slot matrix window and continuous TDL history inputs for graph replay."""
    if not isinstance(plan._matrix, torch.Tensor):
        raise RuntimeError("TDL matrix was not prepared")
    sample_count = int(waveform.shape[0])
    absolute_start_sample = int(slot) * sample_count
    (absolute_start_batch, start_offset) = divmod(
        absolute_start_sample, int(channel.batch_samples)
    )
    batch_count = math.ceil((start_offset + sample_count) / channel.batch_samples)
    matrix_origin = (
        tdl_frame_start_batch(channel, plan._tdl_frame_index)
        if plan._tdl_frame_streaming and plan._tdl_frame_index is not None
        else 0
    )
    first_batch = absolute_start_batch - matrix_origin
    matrix_window = plan._matrix[..., first_batch : first_batch + batch_count]
    if matrix_window.shape[-1] != batch_count:
        raise ValueError("TDL frame window is shorter than one slot")
    values["matrix"] = matrix_window
    values["absolute_start_sample"] = torch.as_tensor(
        absolute_start_sample, dtype=torch.int64, device=waveform.device
    )
    fir_shape = (
        int(channel.input_antennas),
        int(channel.output_antennas),
        int(channel.fir_length) - 1,
    )
    delay_samples = round(channel.delay_seconds / channel.sample_period_seconds)
    if plan._tdl_fir_state is None:
        plan._tdl_fir_state = torch.zeros(
            fir_shape, dtype=waveform.dtype, device=waveform.device
        )
    if plan._tdl_delay_state is None:
        plan._tdl_delay_state = torch.zeros(
            (delay_samples, int(channel.output_antennas)),
            dtype=waveform.dtype,
            device=waveform.device,
        )
    values["fir_state"] = plan._tdl_fir_state
    values["delay_state"] = plan._tdl_delay_state
    return start_offset


def _retain_pusch_performance_slot_samples(
    samples: torch.Tensor, compact_results: bool
) -> torch.Tensor:
    """Retain graph-owned samples for compact runs or snapshot them for full slot history."""
    return samples if compact_results else samples.clone()


def _pusch_performance_frontend_inputs_are_stable(
    plan: PuschPerformancePlan, graph_backend, channel, genie, config
):
    """Identify AWGN replay inputs whose storage may be reused by the receive frontend."""
    return (
        graph_backend
        and isinstance(channel, AwgnChannelConfig)
        and (plan._noise_generator is not None)
        and (genie is None or not config.normalize_power_over_layers)
    )


def _accumulate_pusch_performance_csi_errors(
    receiver,
    batch_csi_accounted,
    csi1_bit_errors,
    csi2_bit_errors,
    csi1_message_errors,
    csi2_message_errors,
) -> None:
    """Count per-slot CSI bit and message errors only when the decode batch has not already counted them."""
    if receiver is not None and (not batch_csi_accounted):
        csi1_bit_errors.add_(receiver.csi1_bit_errors)
        csi2_bit_errors.add_(receiver.csi2_bit_errors)
        csi1_message_errors.add_((receiver.csi1_bit_errors != 0).to(torch.int64))
        csi2_message_errors.add_((receiver.csi2_bit_errors != 0).to(torch.int64))


def _record_pusch_performance_slot_result(
    compact_results, slot_results, slot_result
) -> None:
    """Retain the latest slot for compact runs or append the full slot history."""
    if compact_results:
        slot_results[:] = (slot_result,)
    else:
        slot_results.append(_snapshot_pusch_performance_slot_value(slot_result, {}))


def _snapshot_pusch_performance_slot_value(
    value: object, tensor_snapshots: dict[int, torch.Tensor]
) -> object:
    """Own full-history slot tensors before a later replay reuses their storage.

    Walk only the slot product's dataclasses, tuples and trace mappings. Copies
    stay on their device and are submitted outside capture on the caller's
    execution stream. The per-slot memo preserves tensor aliases within this
    snapshot; compact latest-only results bypass it.
    """
    if isinstance(value, torch.Tensor):
        identity = id(value)
        if identity not in tensor_snapshots:
            tensor_snapshots[identity] = _retain_pusch_performance_slot_samples(
                value, compact_results=False
            )
        return tensor_snapshots[identity]
    if is_dataclass(value) and not isinstance(value, type):
        return replace(
            value,
            **{
                field.name: _snapshot_pusch_performance_slot_value(
                    getattr(value, field.name), tensor_snapshots
                )
                for field in fields(value)
            },
        )
    if isinstance(value, tuple):
        return tuple(
            _snapshot_pusch_performance_slot_value(child, tensor_snapshots)
            for child in value
        )
    if isinstance(value, Mapping):
        return MappingProxyType(
            {
                name: _snapshot_pusch_performance_slot_value(child, tensor_snapshots)
                for name, child in value.items()
            }
        )
    return value


class PuschPerformancePlan(PreparedPlan[None, PuschPerformanceResult]):
    """Run a resolved PUSCH performance workload without host fallbacks."""

    def __init__(
        self,
        config: PuschCaseConfig,
        policy: ExecutionPolicy,
        *,
        context: DeviceContext | None = None,
        telemetry: RuntimeTelemetry | None = None,
        tdl_frame_streaming: bool = True,
        slot_count: int | None = None,
        decode_batch_size: int | None = None,
    ) -> None:
        if not isinstance(
            config.channel, (AwgnChannelConfig, TdlChannelConfig, CdlChannelConfig)
        ):
            raise ValueError(
                "PUSCH performance requires a resolved AWGN/TDL/CDL config"
            )
        if policy.fidelity == "exact":
            if (
                policy.precision != "fp64"
                or policy.resolved_noise_backend != "threefry"
            ):
                raise ValueError(
                    "exact PUSCH performance requires fp64 and Threefry noise"
                )
        elif (policy.precision, policy.resolved_noise_backend) not in {
            ("fp32", "torch"),
            ("fp32", "threefry"),
            ("fp64", "threefry"),
        }:
            raise ValueError(
                "fast PUSCH performance requires fp32 with Torch or Threefry, "
                "or fp64 with Threefry noise"
            )
        if policy.mode == "compiled":
            raise ValueError("PUSCH performance compiled mode is not accepted")
        resolved_context = context or DeviceContext.create(policy, create_stream=True)
        super().__init__(policy, context=resolved_context, telemetry=telemetry)
        self.config = config
        if slot_count is not None and int(slot_count) < 1:
            raise ValueError("PUSCH performance slot count must be positive")
        self._slot_count = None if slot_count is None else int(slot_count)
        if decode_batch_size is not None and int(decode_batch_size) < 1:
            raise ValueError("PUSCH decode batch size must be positive")
        if decode_batch_size is None:
            if max(config.csi_part1_bit_length, config.csi_part2_bit_length) > 11:
                self._decode_batch_size = 16
            elif (
                config.csi_part1_bit_length
                or config.csi_part2_bit_length
                or config.coding.code_blocks > 1
            ):
                self._decode_batch_size = 8
            else:
                self._decode_batch_size = 10
        else:
            self._decode_batch_size = int(decode_batch_size)
        self._tdl_frame_streaming = bool(tdl_frame_streaming)
        self._matrix: object | None = None
        self._tdl_frame_index: int | None = None
        self._stream: ThreefryStream | None = None
        self._noise_generator: torch.Generator | None = None
        self._uci_route: PuschUciRoute | None = None
        self._channel_estimators: tuple[PuschChannelEstimator, ...] = ()
        self._ldpc_decoders: dict[int, LdpcDecoderState] = {}
        self._csi1_polar_decoder: PreparedUciPolarDecoderState | None = None
        self._csi2_polar_decoder: PreparedUciPolarDecoderState | None = None
        self._cdl_filter_state: torch.Tensor | None = None
        self._tdl_fir_state: torch.Tensor | None = None
        self._tdl_delay_state: torch.Tensor | None = None
        self._components: PuschComponentGraph | None = None
        self._performance_graphs: dict[str, PerformanceGraphCache] = {}
        self._tx_graph_dmrs: dict[tuple[object, ...], torch.Tensor] = {}
        self._torch_noise_buffers: dict[tuple[object, ...], torch.Tensor] = {}
        self._awgn_genie: torch.Tensor | None = None

    @property
    def graph_supported(self) -> bool:
        return self.context.device.type == "cuda" and not self.graph_blockers

    @property
    def graph_blockers(self) -> tuple[str, ...]:
        return (
            ("LDPC early termination requires eager execution",)
            if self.config.receiver.ldpc_early_termination_enabled
            else ()
        )

    def _prepare(self) -> None:
        if self.graph_blockers and self.policy.mode in ("graph", "cuda_graph"):
            raise RuntimeError(self.graph_blockers[0])
        if isinstance(self.config.channel, TdlChannelConfig):
            self._tdl_fir_state = None
            self._tdl_delay_state = None
            if self._tdl_frame_streaming:
                self._matrix = derive_tdl_frame(
                    self.config.channel,
                    0,
                    device=self.context.device,
                    dtype=self.policy.complex_dtype,
                )
                self._tdl_frame_index = 0
            else:
                self._matrix = derive_tdl_matrix(
                    self.config.channel,
                    device=self.context.device,
                    dtype=self.policy.complex_dtype,
                    stable_ray_reduction=self.config.channel.frame_count > 1,
                )
        elif isinstance(self.config.channel, AwgnChannelConfig):
            self._matrix = derive_channel_matrix(
                self.config.channel,
                device=self.context.device,
                dtype=self.policy.complex_dtype,
            )
        else:
            self._matrix = derive_cdl_realization(
                self.config.channel,
                device=self.context.device,
                dtype=self.policy.complex_dtype,
            )
            self._cdl_filter_state = None
        self._stream = ThreefryStream(
            self.config.channel.rng_seed, device=self.context.device
        )
        if self.policy.resolved_noise_backend == "torch":
            self._noise_generator = torch.Generator(device=self.context.device)
        self._uci_route = prepare_uci_route(self.config, device=self.context.device)
        self._csi1_polar_decoder = (
            prepare_uci_polar_decoder(
                self.config.csi_part1_bit_length,
                self._uci_route.csi1_rate_matched_bits,
                device=self.context.device,
            )
            if self.config.csi_part1_bit_length > 11
            and self._uci_route.csi1_rate_matched_bits
            else None
        )
        self._csi2_polar_decoder = (
            prepare_uci_polar_decoder(
                self.config.csi_part2_bit_length,
                self._uci_route.csi2_rate_matched_bits,
                device=self.context.device,
            )
            if self.config.csi_part2_bit_length > 11
            and self._uci_route.csi2_rate_matched_bits
            else None
        )
        coding = self.config.coding
        redundancy_versions = (
            set(self.config.harq.redundancy_versions)
            if self.config.harq.enabled
            else {coding.redundancy_version}
        )
        self._ldpc_decoders = {}
        for redundancy_version in redundancy_versions:
            parity_nodes = ldpc_parity_nodes(
                blocks=coding.code_blocks,
                base_graph=coding.base_graph,
                block_size=coding.code_block_size,
                filler_bits=coding.filler_bits,
                lifting_size=coding.lifting_size,
                redundancy_version=redundancy_version,
                nref=coding.nref,
                output_length=(
                    coding.rate_matched_bits
                    if self._uci_route is None
                    else self._uci_route.ulsch_rate_matched_bits
                ),
            )
            self._ldpc_decoders[redundancy_version] = prepare_ldpc_decoder(
                base_graph=coding.base_graph,
                lifting_set_index=coding.lifting_set_index,
                lifting_size=coding.lifting_size,
                parity_nodes=parity_nodes,
                device=self.context.device,
            )
        self._channel_estimators = prepare_performance_channel_estimators(
            self.config,
            device=self.context.device,
            complex_dtype=self.policy.complex_dtype,
            fast=self.policy.fidelity == "fast",
        )
        self._components = PuschComponentGraph(
            ue_high_phy=PuschCallableComponent("ue-high-phy"),  # type: ignore[arg-type]
            ue_low_phy=PuschCallableComponent("ue-low-phy"),  # type: ignore[arg-type]
            radio_link=PuschCallableComponent("radio-link"),  # type: ignore[arg-type]
            phy_ru=PuschCallableComponent("phy-ru"),  # type: ignore[arg-type]
            ru_fronthaul=PuschCallableComponent("ru-fronthaul"),  # type: ignore[arg-type]
            transport=PuschCallableComponent("logical-fronthaul"),  # type: ignore[arg-type]
            du_fronthaul=PuschCallableComponent("du-fronthaul"),  # type: ignore[arg-type]
            phy_du=PuschCallableComponent("phy-du"),  # type: ignore[arg-type]
        )
        if (
            active_optimization_backend() in ("graph", "auto")
            and self.graph_supported
            and self._noise_generator is not None
            and isinstance(self.config.channel, AwgnChannelConfig)
            and not self.config.harq.enabled
            and self.config.csi_part1_bit_length == 0
            and self.config.csi_part2_bit_length == 0
        ):
            # Case 7101 and structurally equivalent AWGN cases use one bounded
            # frame-slot DMRS catalog.  Materialize it before the repeated-slot
            # phase so graph replay never triggers sequence construction.
            slots_per_frame = 10 * 2**self.config.carrier.numerology
            payload_shape = (int(self.config.coding.transport_block_size),)
            for absolute_slot_index in range(slots_per_frame):
                carrier = replace(
                    self.config.carrier,
                    slot_index=absolute_slot_index
                    % (2**self.config.carrier.numerology),
                    frame_slot_index=absolute_slot_index,
                )
                slot_config = replace(self.config, carrier=carrier)
                key = (
                    absolute_slot_index,
                    int(slot_config.coding.redundancy_version),
                    payload_shape,
                    (0,),
                    (0,),
                )
                self._tx_graph_dmrs[key] = self._prepare_transmit_dmrs(slot_config)

    @property
    def components(self) -> PuschComponentGraph:
        if self._components is None:
            raise RuntimeError("PUSCH performance workflow was not prepared")
        return self._components

    def _propagate(
        self,
        config: PuschCaseConfig,
        transmit: PuschTxResult,
        slot: int,
    ) -> torch.Tensor:
        channel = config.channel
        carrier = config.carrier
        if isinstance(channel, TdlChannelConfig):
            if not isinstance(self._matrix, torch.Tensor):
                raise RuntimeError("TDL matrix was not prepared")
            sample_count = int(transmit.time_waveform.shape[0])
            absolute_start_sample = int(slot) * sample_count
            absolute_start_batch, start_offset = divmod(
                absolute_start_sample, int(channel.batch_samples)
            )
            if channel.legacy_slot_channel:
                return apply_tdl_channel(
                    transmit.time_waveform,
                    self._matrix,
                    channel,
                    slot_index=slot,
                    numerology=carrier.numerology,
                    fast=self.policy.fidelity == "fast",
                    matrix_start_batch=(
                        tdl_frame_start_batch(channel, self._tdl_frame_index)
                        if self._tdl_frame_streaming
                        and self._tdl_frame_index is not None
                        else 0
                    ),
                )
            received, self._tdl_fir_state, self._tdl_delay_state = (
                apply_tdl_channel_continuous(
                    transmit.time_waveform,
                    self._matrix,
                    channel,
                    absolute_start_sample=torch.as_tensor(
                        absolute_start_sample,
                        dtype=torch.int64,
                        device=transmit.time_waveform.device,
                    ),
                    absolute_start_batch=absolute_start_batch,
                    start_offset_in_batch=start_offset,
                    matrix_start_batch=(
                        tdl_frame_start_batch(channel, self._tdl_frame_index)
                        if self._tdl_frame_streaming
                        and self._tdl_frame_index is not None
                        else 0
                    ),
                    fir_state=self._tdl_fir_state,
                    delay_state=self._tdl_delay_state,
                )
            )
            return received
        if isinstance(channel, AwgnChannelConfig):
            if not isinstance(self._matrix, torch.Tensor):
                raise RuntimeError("AWGN matrix was not prepared")
            clean = apply_flat_channel(
                transmit.time_waveform, self._matrix, gain=channel.gain
            )
            return apply_time_impairments(
                clean,
                delay_seconds=channel.delay_seconds,
                cfo_hz=channel.cfo_hz,
                sample_period_seconds=channel.sample_period_seconds,
            )
        clean, self._cdl_filter_state = apply_cdl_channel(
            transmit.time_waveform,
            self._matrix,
            channel,
            current_time_seconds=(slot * 1e-3 / (2**carrier.numerology)),
            filter_state=self._cdl_filter_state,
        )
        return clean

    def _propagate_graphable(
        self,
        config: PuschCaseConfig,
        transmit: PuschTxResult,
        slot: int,
    ) -> torch.Tensor:
        """Apply a fixed-shape channel graph with slot-varying device inputs."""

        channel = config.channel
        if (
            active_optimization_backend() not in ("graph", "auto")
            or not self.graph_supported
            or isinstance(channel, CdlChannelConfig)
            or (isinstance(channel, TdlChannelConfig) and channel.legacy_slot_channel)
        ):
            return self._propagate(config, transmit, slot)
        waveform = transmit.time_waveform
        values: dict[str, torch.Tensor] = {"waveform": waveform}
        channel_kind = "awgn"
        if isinstance(channel, TdlChannelConfig):
            start_offset = _prepare_pusch_performance_tdl_graph_inputs(
                plan=self, slot=slot, waveform=waveform, channel=channel, values=values
            )
            channel_kind = "tdl"

        key = (
            channel_kind,
            int(config.carrier.slot_index),
            tuple(waveform.shape),
            str(waveform.dtype),
            tuple(values.get("matrix", waveform).shape),
            start_offset if isinstance(channel, TdlChannelConfig) else 0,
        )

        def apply_channel(graph_values: dict[str, torch.Tensor]):
            if isinstance(channel, TdlChannelConfig):
                return apply_tdl_channel_continuous(
                    graph_values["waveform"],
                    graph_values["matrix"],
                    channel,
                    absolute_start_sample=graph_values["absolute_start_sample"],
                    absolute_start_batch=0,
                    start_offset_in_batch=start_offset,
                    matrix_start_batch=0,
                    fir_state=graph_values["fir_state"],
                    delay_state=graph_values["delay_state"],
                )
            if not isinstance(self._matrix, torch.Tensor):
                raise RuntimeError("AWGN matrix was not prepared")
            clean = apply_flat_channel(
                graph_values["waveform"], self._matrix, gain=channel.gain
            )
            return apply_time_impairments(
                clean,
                delay_seconds=channel.delay_seconds,
                cfo_hz=channel.cfo_hz,
                sample_period_seconds=channel.sample_period_seconds,
            )

        output = self._execute_graph(
            "channel",
            key,
            apply_channel,
            values,
            stable_inputs=isinstance(channel, AwgnChannelConfig),
        )
        if isinstance(channel, TdlChannelConfig):
            received, self._tdl_fir_state, self._tdl_delay_state = output
            return received
        return output

    def _ru_receive(
        self,
        config: PuschCaseConfig,
        clean: torch.Tensor,
        stream: ThreefryStream,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        channel = config.channel
        if self._noise_generator is None:
            noise, raw_samples = add_awgn(clean, channel.snr_db, stream)
        else:
            noise, raw_samples = add_awgn_torch(
                clean, channel.snr_db, self._noise_generator
            )
        return noise, raw_samples

    def _awgn_radio_link_graphable(
        self,
        config: PuschCaseConfig,
        transmit: PuschTxResult,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply 7101's fixed flat channel and caller-drawn AWGN in one graph."""

        channel = config.channel
        if not isinstance(channel, AwgnChannelConfig):
            raise ValueError("AWGN radio graph requires a flat AWGN channel")
        if self._noise_generator is None:
            raise RuntimeError("AWGN radio graph requires the Torch generator")
        if not isinstance(self._matrix, torch.Tensor):
            raise RuntimeError("AWGN matrix was not prepared")
        waveform = transmit.time_waveform
        noise_shape = (int(waveform.shape[0]), int(channel.output_antennas))
        buffer_key = (noise_shape, str(waveform.real.dtype), str(waveform.device))
        standard_buffer = self._torch_noise_buffers.get(buffer_key)
        if standard_buffer is None:
            standard_buffer = torch.empty(
                noise_shape,
                dtype=waveform.dtype,
                device=waveform.device,
            )
            self._torch_noise_buffers[buffer_key] = standard_buffer
        standard = draw_awgn_standard(
            standard_buffer,
            generator=self._noise_generator,
        )
        standard_buffer.copy_(standard)
        key = (
            int(config.carrier.slot_index),
            tuple(waveform.shape),
            str(waveform.dtype),
            noise_shape,
            float(channel.snr_db),
        )
        values = {
            "waveform": waveform,
            "standard": standard_buffer,
        }

        def apply_radio_link(
            graph_values: dict[str, torch.Tensor],
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            clean = apply_flat_channel(
                graph_values["waveform"], self._matrix, gain=channel.gain
            )
            clean = apply_time_impairments(
                clean,
                delay_seconds=channel.delay_seconds,
                cfo_hz=channel.cfo_hz,
                sample_period_seconds=channel.sample_period_seconds,
            )
            noise, raw_samples = apply_awgn_standard(
                clean, channel.snr_db, graph_values["standard"]
            )
            return clean, noise, raw_samples

        return self._execute_graph(
            "awgn_radio", key, apply_radio_link, values, stable_inputs=True
        )

    def _receive_frontend(
        self,
        config: PuschCaseConfig,
        clean_samples: torch.Tensor,
        raw_samples: torch.Tensor,
        dmrs_sequence: torch.Tensor,
        data_reference_symbols: torch.Tensor,
        genie: torch.Tensor | None,
        *,
        stable_inputs: bool = False,
    ) -> tuple[torch.Tensor, PuschPerformanceFrontendResult]:
        """Demodulate and run the fixed-shape RX frontend, optionally graphed."""

        carrier = config.carrier
        graph_backend = (
            active_optimization_backend() in ("graph", "auto") and self.graph_supported
        )
        empty = torch.empty(
            0, dtype=self.policy.complex_dtype, device=self.context.device
        )
        values = {
            "clean": clean_samples,
            "raw": raw_samples,
            "dmrs": dmrs_sequence,
            "data_reference": data_reference_symbols,
            "genie": genie if genie is not None else empty,
        }

        def run_frontend(
            graph_values: dict[str, torch.Tensor],
        ) -> tuple[torch.Tensor, PuschPerformanceFrontendResult]:
            raw_grid = ofdm_demodulate(
                graph_values["raw"],
                subcarriers=carrier.subcarriers,
                symbols_per_slot=carrier.symbols_per_slot,
                fft_size=carrier.fft_size,
                cp_long=carrier.cp_long,
                cp_short=carrier.cp_short,
                numerology=carrier.numerology,
                slot_index=carrier.slot_index,
            )
            clean_grid = ofdm_demodulate(
                graph_values["clean"],
                subcarriers=carrier.subcarriers,
                symbols_per_slot=carrier.symbols_per_slot,
                fft_size=carrier.fft_size,
                cp_long=carrier.cp_long,
                cp_short=carrier.cp_short,
                numerology=carrier.numerology,
                slot_index=carrier.slot_index,
            )
            frontend = receive_pusch_performance_frontend(
                config,
                raw_grid,
                graph_values["dmrs"],
                data_reference_symbols=graph_values["data_reference"],
                genie_channel_symbols=(
                    graph_values["genie"] if genie is not None else None
                ),
                clean_receive_grid=clean_grid,
                complex_dtype=self.policy.complex_dtype,
                channel_estimators=self._channel_estimators,
                fast_decoder=self.policy.fidelity == "fast",
                telemetry=(None if graph_backend else self.telemetry),
            )
            return raw_grid, frontend

        if not graph_backend:
            return run_frontend(values)
        key = (
            int(carrier.slot_index),
            tuple(clean_samples.shape),
            str(clean_samples.dtype),
            tuple(raw_samples.shape),
            str(raw_samples.dtype),
            tuple(dmrs_sequence.shape),
            tuple(data_reference_symbols.shape),
            str(data_reference_symbols.dtype),
            tuple(values["genie"].shape),
            str(values["genie"].dtype),
            bool(stable_inputs),
        )
        return self._execute_graph(
            "rx_frontend", key, run_frontend, values, stable_inputs=stable_inputs
        )

    def _decode_batch_graphable(
        self,
        config: PuschCaseConfig,
        inputs: tuple[PuschPerformanceDecodeInput, ...],
        redundancy_version: int,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Capture and replay one fixed-size UCI plus LDPC opportunity batch."""

        values = {
            "descrambled": torch.stack(
                tuple(item.descrambled_llrs for item in inputs), dim=0
            ),
            "csi1": torch.stack(tuple(item.csi1_payload for item in inputs), dim=0),
            "csi2": torch.stack(tuple(item.csi2_payload for item in inputs), dim=0),
        }
        key = (
            len(inputs),
            int(redundancy_version),
            tuple(values["descrambled"].shape),
            tuple(values["csi1"].shape),
            tuple(values["csi2"].shape),
            str(values["descrambled"].dtype),
        )

        def decode_batch(
            graph_values: dict[str, torch.Tensor],
        ) -> tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ]:
            batch_inputs = tuple(
                PuschPerformanceDecodeInput(
                    graph_values["descrambled"][index],
                    graph_values["csi1"][index],
                    graph_values["csi2"][index],
                )
                for index in range(len(inputs))
            )
            return decode_pusch_performance_batch(
                config,
                batch_inputs,
                ldpc_decoder=self._ldpc_decoders[redundancy_version],
                fast_decoder=self.policy.fidelity == "fast",
                uci_route=self._uci_route,
                csi1_polar_decoder=self._csi1_polar_decoder,
                csi2_polar_decoder=self._csi2_polar_decoder,
            )

        return self._execute_graph(
            "decode_batch", key, decode_batch, values, stable_inputs=False
        )

    def _execute_graph(
        self,
        stage: str,
        key: object,
        function: Callable[[TensorTree], OutputT],
        inputs: TensorTree,
        *,
        stable_inputs: bool = False,
    ) -> OutputT:
        cache = self._performance_graphs.get(stage)
        if cache is None:
            cache = PerformanceGraphCache(
                telemetry=self.telemetry,
                stream=self.context.stream,
                warmup=0,
                counter_prefix=f"pusch_{stage}",
                bounded=False,
                enforce_owner=False,
            )
            self._performance_graphs[stage] = cache
        return cache.execute(
            key,
            function,
            inputs,
            stable_inputs=stable_inputs,
            warmup=active_graph_warmup(),
        )

    def _prepare_transmit_dmrs(self, config: PuschCaseConfig) -> torch.Tensor:
        """Materialize slot-specific DMRS before CUDA graph capture."""
        return _generate_pusch_dmrs(
            config, self.context.device, self.policy.complex_dtype
        )

    def _run(self, inputs: None) -> PuschPerformanceResult:
        del inputs
        if self._matrix is None or self._stream is None:
            raise RuntimeError("PUSCH performance workflow was not prepared")
        channel = self.config.channel
        self._tdl_fir_state = None
        self._tdl_delay_state = None
        self._cdl_filter_state = None
        stream = self._stream
        stream.reset(channel.rng_seed)
        stream.seek(channel.payload_rng_offset)
        _reset_pusch_performance_noise_generator(self, channel)
        slot_results = []
        auto_harq = self.config.harq.enabled
        harq_payload: torch.Tensor | None = None
        harq_state = PuschHarqProcessState()
        frame_count = channel.frame_count
        slots_per_frame = 10 * 2**self.config.carrier.numerology
        configured_slot_count = slots_per_frame * frame_count
        total_slot_count = (
            configured_slot_count if self._slot_count is None else self._slot_count
        )
        if total_slot_count > configured_slot_count:
            raise ValueError(
                "PUSCH performance slot count exceeds the configured frames"
            )
        device = self.context.device
        real_dtype = self.policy.real_dtype
        transport_block_errors = torch.zeros((), dtype=torch.int64, device=device)
        code_block_errors = torch.zeros((), dtype=torch.int64, device=device)
        cfo_error_power = torch.zeros((), dtype=real_dtype, device=device)
        timing_error_power = torch.zeros((), dtype=real_dtype, device=device)
        sinr_measurement_sum = torch.zeros((), dtype=real_dtype, device=device)
        post_eq_sinr_measurement_sum = torch.zeros((), dtype=real_dtype, device=device)
        dmrs_evm = _PuschEnergyAccumulator(dtype=real_dtype, device=device)
        data_evm = _PuschEnergyAccumulator(dtype=real_dtype, device=device)
        sinr_error_power = torch.zeros((), dtype=real_dtype, device=device)
        post_eq_sinr_error_power = torch.zeros((), dtype=real_dtype, device=device)
        channel_estimation = _PuschEnergyAccumulator(dtype=real_dtype, device=device)
        csi1_bit_errors = torch.zeros((), dtype=torch.int64, device=device)
        csi2_bit_errors = torch.zeros((), dtype=torch.int64, device=device)
        csi1_message_errors = torch.zeros((), dtype=torch.int64, device=device)
        csi2_message_errors = torch.zeros((), dtype=torch.int64, device=device)
        default_sinr_target = channel.snr_db + 10 * torch.log10(
            torch.as_tensor(
                self.config.allocation.layers,
                dtype=real_dtype,
                device=device,
            )
        )
        default_post_eq_sinr_target = channel.snr_db + 10 * torch.log10(
            torch.as_tensor(
                channel.output_antennas,
                dtype=real_dtype,
                device=device,
            )
        )
        # LLS enables compactPuschPerformanceResults for statistical runs.
        # Retaining every intermediate waveform/grid/decoder tensor otherwise
        # grows GPU memory with the number of frames and slows long BLER curves.
        compact_results = self.policy.fidelity == "fast" and frame_count > 1
        batch_decode_enabled = (
            compact_results
            and active_optimization_backend() in ("graph", "auto")
            and self.graph_supported
            and not auto_harq
            and self.config.harq_ack_bit_length == 0
        )
        decode_batch_inputs: list[PuschPerformanceDecodeInput] = []
        for slot in range(total_slot_count):
            frame_index = slot // slots_per_frame
            _refresh_pusch_performance_tdl_frame(self, channel, frame_index)
            carrier = replace(
                self.config.carrier,
                slot_index=slot % (2**self.config.carrier.numerology),
                frame_slot_index=slot % (10 * 2**self.config.carrier.numerology),
            )
            config = replace(self.config, carrier=carrier)
            config, harq_payload, payload, new_data_indicator, redundancy_version = (
                _schedule_pusch_performance_payload(
                    stream=stream,
                    auto_harq=auto_harq,
                    harq_state=harq_state,
                    config=config,
                    harq_payload=harq_payload,
                )
            )
            csi1_payload, csi2_payload = _draw_pusch_performance_csi_payloads(
                config, stream
            )
            tx_timing = self.telemetry.begin_device_timing(
                "pusch.tx_seconds", self.context.device
            )
            graph_backend, values, graph_key = (
                _prepare_pusch_performance_transmit_graph_inputs(
                    plan=self,
                    payload=payload,
                    csi1_payload=csi1_payload,
                    csi2_payload=csi2_payload,
                    carrier=carrier,
                    config=config,
                )
            )

            def transmit_fn(
                graph_values: dict[str, torch.Tensor],
            ) -> PuschTxResult:
                return self.components.ue_high_phy.execute(
                    transmit_eager,
                    config,
                    graph_values["payload"],
                    device=self.context.device,
                    prepared_dmrs=(graph_values["dmrs"] if graph_backend else None),
                    prepared_uci_route=self._uci_route,
                    csi1_payload=(
                        graph_values["csi1"] if csi1_payload is not None else None
                    ),
                    csi2_payload=(
                        graph_values["csi2"] if csi2_payload is not None else None
                    ),
                    complex_dtype=self.policy.complex_dtype,
                )

            transmit = _execute_pusch_performance_transmit(
                plan=self,
                graph_backend=graph_backend,
                graph_key=graph_key,
                transmit_fn=transmit_fn,
                values=values,
            )
            self.components.ue_low_phy.execute(
                lambda value: value.time_waveform, transmit
            )
            self.telemetry.end_device_timing(tx_timing)
            numerical_stage("stage.ue_phy")
            clean, noise, raw_samples = _propagate_pusch_performance_radio_slot(
                plan=self,
                graph_backend=graph_backend,
                channel=channel,
                auto_harq=auto_harq,
                config=config,
                transmit=transmit,
                slot=slot,
                stream=stream,
            )
            genie = _resolve_pusch_performance_genie_channel(
                plan=self,
                config=config,
                channel=channel,
                carrier=carrier,
                slot=slot,
                graph_backend=graph_backend,
            )
            numerical_stage("stage.radio_link")
            numerical_stage("stage.phy_ru")
            frontend_timing = self.telemetry.begin_device_timing(
                "pusch.rx_frontend_seconds", self.context.device
            )
            raw_grid, frontend = self._receive_frontend(
                config=config,
                clean_samples=clean,
                raw_samples=raw_samples,
                dmrs_sequence=transmit.trace["dmrs_sequence"],
                data_reference_symbols=transmit.trace["modulated_symbols"],
                genie=genie,
                stable_inputs=_pusch_performance_frontend_inputs_are_stable(
                    plan=self,
                    graph_backend=graph_backend,
                    channel=channel,
                    genie=genie,
                    config=config,
                ),
            )
            self.telemetry.end_device_timing(frontend_timing)
            ru_product = self.components.ru_fronthaul.execute(
                lambda value: value, raw_grid
            )
            transported = self.components.transport.execute(
                lambda value: value, ru_product
            )
            raw_grid = self.components.du_fronthaul.execute(
                lambda value: value, transported
            )
            numerical_stage("stage.fronthaul")
            decode_timing = self.telemetry.begin_device_timing(
                "pusch.ldpc_uci_seconds", self.context.device
            )
            receiver: PuschPerformanceRxResult | None
            batch_csi_accounted = False
            if batch_decode_enabled:
                prepared_decode = prepare_pusch_performance_decode_input(
                    config,
                    frontend.scrambled_llrs,
                    csi1_payload=csi1_payload,
                    csi2_payload=csi2_payload,
                )
                decode_batch_inputs.append(prepared_decode)
                flush_decode_batch = (
                    len(decode_batch_inputs) == self._decode_batch_size
                    or slot == total_slot_count - 1
                )
                if flush_decode_batch:
                    (
                        transports,
                        errors,
                        block_errors,
                        batch_csi1_errors,
                        batch_csi2_errors,
                        last_derated,
                    ) = self._decode_batch_graphable(
                        config,
                        tuple(decode_batch_inputs),
                        redundancy_version,
                    )
                    transport_block_errors.add_(errors.to(torch.int64).sum())
                    code_block_errors.add_(block_errors.sum())
                    csi1_bit_errors.add_(batch_csi1_errors.sum())
                    csi2_bit_errors.add_(batch_csi2_errors.sum())
                    csi1_message_errors.add_(
                        (batch_csi1_errors != 0).to(torch.int64).sum()
                    )
                    csi2_message_errors.add_(
                        (batch_csi2_errors != 0).to(torch.int64).sum()
                    )
                    batch_csi_accounted = True
                    receiver = assemble_pusch_performance_receive(
                        frontend,
                        derated=last_derated,
                        transport=transports[:, -1],
                        error=errors[-1],
                        code_block_errors=block_errors[-1],
                        csi1_errors=batch_csi1_errors[-1],
                        csi2_errors=batch_csi2_errors[-1],
                    )
                    decode_batch_inputs.clear()
                else:
                    receiver = None
            else:
                receiver = self.components.phy_du.execute(
                    complete_pusch_performance_receive,
                    config,
                    frontend,
                    uci_route=self._uci_route,
                    csi1_payload=csi1_payload,
                    csi2_payload=csi2_payload,
                    harq_llr_buffer=harq_state.soft_buffer if auto_harq else None,
                    ldpc_decoder=self._ldpc_decoders[redundancy_version],
                    fast_decoder=self.policy.fidelity == "fast",
                    csi1_polar_decoder=self._csi1_polar_decoder,
                    csi2_polar_decoder=self._csi2_polar_decoder,
                )
                transport_block_errors.add_(receiver.transport_block_error)
                code_block_errors.add_(receiver.code_block_errors)
            self.telemetry.end_device_timing(decode_timing)
            numerical_stage("stage.phy_du")
            statistics_timing = self.telemetry.begin_device_timing(
                "pusch.statistics_seconds", self.context.device
            )
            measurements = frontend if receiver is None else receiver
            cfo = measurements.cfo_hz.reshape(-1)[0]
            timing = measurements.timing_microseconds.reshape(-1)[0]
            sinr = measurements.sinr_db.reshape(-1)[-1]
            post_eq_sinr = measurements.post_eq_sinr_db.reshape(-1)[-1]
            cfo_error_power.add_((cfo - channel.cfo_hz).abs().square())
            timing_error_power.add_(
                (timing - channel.delay_seconds * 1e6).abs().square()
            )
            sinr_measurement_sum.add_(sinr)
            post_eq_sinr_measurement_sum.add_(post_eq_sinr)
            dmrs_evm.add_if_present(
                measurements.dmrs_evm_signal_energy, measurements.dmrs_evm_error_energy
            )
            data_evm.add_if_present(
                measurements.data_evm_signal_energy, measurements.data_evm_error_energy
            )
            sinr_target, post_eq_sinr_target = _resolve_pusch_performance_sinr_targets(
                config=config,
                measurements=measurements,
                default_sinr_target=default_sinr_target,
                default_post_eq_sinr_target=default_post_eq_sinr_target,
            )
            sinr_error_power.add_((sinr - sinr_target).abs().square())
            post_eq_sinr_error_power.add_(
                (post_eq_sinr - post_eq_sinr_target).abs().square()
            )
            channel_estimation.add_if_present(
                measurements.channel_estimation_error_power,
                measurements.channel_estimation_reference_power,
            )
            _accumulate_pusch_performance_csi_errors(
                receiver=receiver,
                batch_csi_accounted=batch_csi_accounted,
                csi1_bit_errors=csi1_bit_errors,
                csi2_bit_errors=csi2_bit_errors,
                csi1_message_errors=csi1_message_errors,
                csi2_message_errors=csi2_message_errors,
            )
            self.telemetry.end_device_timing(statistics_timing)
            if receiver is not None:
                slot_result = PuschPerformanceSlotResult(
                    slot_index=slot,
                    payload=payload,
                    transmit=transmit,
                    clean_receive_samples=clean,
                    channel_noise=noise,
                    raw_receive_samples=raw_samples,
                    raw_receive_grid=raw_grid,
                    receiver=receiver,
                    rng_final_offset=stream.offset.clone(),
                    csi1_payload=csi1_payload,
                    csi2_payload=csi2_payload,
                    redundancy_version=redundancy_version,
                    new_data_indicator=new_data_indicator,
                )
                _record_pusch_performance_slot_result(
                    compact_results, slot_results, slot_result
                )
            harq_state, harq_payload = _advance_pusch_performance_harq_payload(
                plan=self,
                auto_harq=auto_harq,
                receiver=receiver,
                harq_state=harq_state,
                harq_payload=harq_payload,
            )
        transport_blocks = torch.as_tensor(
            total_slot_count, dtype=torch.int64, device=self.context.device
        )
        code_blocks = transport_blocks * self.config.coding.code_blocks
        divisor = torch.as_tensor(total_slot_count, dtype=real_dtype, device=device)
        cfo_error = torch.sqrt(cfo_error_power / divisor)
        timing_error = torch.sqrt(timing_error_power / divisor)
        sinr_measurement = sinr_measurement_sum / divisor
        post_eq_sinr_measurement = post_eq_sinr_measurement_sum / divisor
        dmrs_evm_post_eq_sinr = dmrs_evm.ratio_db()
        data_evm_post_eq_sinr = data_evm.ratio_db()
        sinr_error = torch.sqrt(sinr_error_power / divisor)
        post_eq_sinr_error = torch.sqrt(post_eq_sinr_error_power / divisor)
        channel_estimation_nmse_db = channel_estimation.ratio_db()
        csi1_bits = torch.as_tensor(
            total_slot_count * self.config.csi_part1_bit_length,
            dtype=torch.int64,
            device=self.context.device,
        )
        csi2_bits = torch.as_tensor(
            total_slot_count * self.config.csi_part2_bit_length,
            dtype=torch.int64,
            device=self.context.device,
        )
        return PuschPerformanceResult(
            slots=tuple(slot_results),
            code_blocks=code_blocks,
            code_block_errors=code_block_errors,
            transport_blocks=transport_blocks,
            transport_block_errors=transport_block_errors,
            cber=code_block_errors.to(self.policy.real_dtype) / code_blocks,
            tber=transport_block_errors.to(self.policy.real_dtype) / transport_blocks,
            cfo_error_hz=cfo_error,
            timing_error_microseconds=timing_error,
            sinr_measurement_db=sinr_measurement,
            post_eq_sinr_measurement_db=post_eq_sinr_measurement,
            dmrs_evm_post_eq_sinr_db=dmrs_evm_post_eq_sinr,
            data_evm_post_eq_sinr_db=data_evm_post_eq_sinr,
            sinr_error_db=sinr_error,
            post_eq_sinr_error_db=post_eq_sinr_error,
            channel_estimation_nmse_db=channel_estimation_nmse_db,
            csi1_bits=csi1_bits,
            csi1_bit_errors=csi1_bit_errors,
            csi1_ber=(
                csi1_message_errors.to(self.policy.real_dtype) / transport_blocks
                if self.config.csi_part1_bit_length
                else torch.zeros(
                    (), dtype=self.policy.real_dtype, device=self.context.device
                )
            ),
            csi2_bits=csi2_bits,
            csi2_bit_errors=csi2_bit_errors,
            csi2_ber=(
                csi2_message_errors.to(self.policy.real_dtype) / transport_blocks
                if self.config.csi_part2_bit_length
                else torch.zeros(
                    (), dtype=self.policy.real_dtype, device=self.context.device
                )
            ),
        )

    def _reset(self) -> None:
        for cache in self._performance_graphs.values():
            cache.reset()
        self._performance_graphs.clear()
        self._tx_graph_dmrs.clear()
        self._matrix = None
        self._tdl_frame_index = None
        self._stream = None
        self._noise_generator = None
        self._awgn_genie = None
        self._torch_noise_buffers.clear()
        self._uci_route = None
        self._channel_estimators = ()
        self._cdl_filter_state = None
        self._components = None

    def _snapshot_runtime_state(self) -> object:
        return PuschPerformanceRuntimeState(
            cdl_filter_state=(
                None
                if self._cdl_filter_state is None
                else self._cdl_filter_state.clone()
            ),
            threefry_state=(None if self._stream is None else self._stream.snapshot()),
            torch_generator_state=(
                None
                if self._noise_generator is None
                else self._noise_generator.get_state().clone()
            ),
        )

    def _restore_runtime_state(self, snapshot: object) -> None:
        if not isinstance(snapshot, PuschPerformanceRuntimeState):
            raise TypeError("PUSCH performance runtime snapshot type is invalid")
        self._cdl_filter_state = (
            None
            if snapshot.cdl_filter_state is None
            else snapshot.cdl_filter_state.clone()
        )
        if snapshot.threefry_state is not None:
            if self._stream is None:
                raise RuntimeError("PUSCH Threefry stream is not prepared")
            self._stream.restore(snapshot.threefry_state)
        if snapshot.torch_generator_state is not None:
            if self._noise_generator is None:
                raise RuntimeError("PUSCH Torch generator is not prepared")
            self._noise_generator.set_state(snapshot.torch_generator_state)


__all__ = [
    "PuschPerformancePlan",
    "PuschPerformanceResult",
    "PuschPerformanceRuntimeState",
    "PuschPerformanceSlotResult",
]
