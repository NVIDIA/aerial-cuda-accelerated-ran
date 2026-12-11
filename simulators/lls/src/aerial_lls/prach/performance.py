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

"""Prepared GPU-native PRACH performance simulation."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from aerial_lls.channel import (
    add_awgn,
    add_awgn_torch,
    apply_awgn_standard,
    apply_flat_channel,
    apply_tdl_channel_continuous,
    apply_time_impairments,
    derive_tdl_frame,
    draw_awgn_standard,
    tdl_frame_start_batch,
)
from aerial_lls.prach.tables import (
    PrachDerivedConfig,
    derive_prach_config,
    load_prach_tables,
)
from aerial_lls.runtime import (
    CallablePerformancePointExecutor,
    DeviceContext,
    ExecutionPolicy,
    PerformanceGraphCache,
    PerformanceSweepContract,
    PerformanceSweepPoint,
    PerformanceSweepRunner,
    PerformanceSweepStrategy,
    PlanSignature,
    PreparedPlan,
    ThreefryStream,
)
from aerial_lls.runtime.numerical_policy import (
    active_graph_warmup,
    active_optimization_backend,
)

from .config import (
    LLS_PRACH_INITIAL_RNG_OFFSET,
    PrachPerformanceConfig,
    resolve_performance_case,
)
from .receiver import (
    PrachDetectorParameters,
    compact_prach_detection,
    detect_prach,
    prepare_detector,
)
from .sequence import generate_prach_grid
from .waveform import (
    oran_prach_projection,
    place_preamble_in_slots,
    prach_frequency_to_time,
    prach_time_to_frequency,
)
from .workflow import prach_slot_span

_TDLC_DELAYS_NS = (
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
)
_TDLC_POWERS_DB = (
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
)


@dataclass(frozen=True, slots=True)
class PrachTdlChannelConfig:
    """Channel-neutral structural input accepted by ``aerial_lls.channel.tdl``."""

    profile: str
    snr_db: float
    gain: float
    cfo_hz: float
    delay_seconds: float
    input_antennas: int
    output_antennas: int
    rng_seed: int
    phase_rng_seed: int
    ul_phase_rng_offset: int
    dl_phase_rng_offset: int
    payload_rng_offset: int
    doppler_hz: float
    sample_rate_hz: float
    sample_period_seconds: float
    frame_count: int
    paths_per_tap: int
    batch_rate_hz: float
    path_delays_ns: tuple[float, ...]
    path_powers_db: tuple[float, ...]
    rx_power_scaling_db: float = 0.0
    fp16_algorithm: int = 0

    @property
    def phase_uniform_count(self) -> int:
        return (
            self.input_antennas
            * self.output_antennas
            * len(self.path_delays_ns)
            * self.paths_per_tap
            * 2
        )

    @property
    def batch_samples(self) -> int:
        return math.floor(self.sample_rate_hz / self.batch_rate_hz + 0.5)

    @property
    def frame_samples(self) -> int:
        return math.floor(self.frame_count * 10e-3 * self.sample_rate_hz + 0.5)

    @property
    def num_batches(self) -> int:
        return math.ceil(self.frame_samples / self.batch_samples)

    @property
    def fir_tap_indices(self) -> tuple[int, ...]:
        return tuple(
            math.floor(delay * 1e-9 / self.sample_period_seconds + 0.5)
            for delay in self.path_delays_ns
        )

    @property
    def fir_length(self) -> int:
        return self.fir_tap_indices[-1] + 1


@dataclass(frozen=True, slots=True)
class PrachPerformanceResult:
    config: PrachPerformanceConfig
    total_count: torch.Tensor
    false_count: torch.Tensor
    miss_count: torch.Tensor
    threshold_candidates: tuple[float, ...] = ()
    threshold_false_counts: torch.Tensor | None = None
    threshold_miss_counts: torch.Tensor | None = None

    @property
    def false_detection_rate(self) -> torch.Tensor:
        return self.false_count.to(torch.float64) / self.total_count

    @property
    def miss_detection_rate(self) -> torch.Tensor:
        return self.miss_count.to(torch.float64) / self.total_count


def _tdl_config(config: PrachPerformanceConfig) -> PrachTdlChannelConfig:
    phase_count = (
        config.channel.input_antennas
        * config.channel.output_antennas
        * len(_TDLC_DELAYS_NS)
        * 48
        * 2
    )
    return PrachTdlChannelConfig(
        profile=config.row.channel_type,
        snr_db=config.channel.snr_db,
        gain=config.channel.gain,
        cfo_hz=config.channel.cfo_hz,
        delay_seconds=config.channel.delay_seconds,
        input_antennas=config.channel.input_antennas,
        output_antennas=config.channel.output_antennas,
        rng_seed=config.channel.rng_seed,
        phase_rng_seed=config.channel.rng_seed,
        ul_phase_rng_offset=LLS_PRACH_INITIAL_RNG_OFFSET,
        dl_phase_rng_offset=LLS_PRACH_INITIAL_RNG_OFFSET + phase_count,
        payload_rng_offset=LLS_PRACH_INITIAL_RNG_OFFSET + 2 * phase_count,
        doppler_hz=100.0,
        sample_rate_hz=config.carrier.sample_rate_hz,
        sample_period_seconds=config.carrier.sample_period_seconds,
        frame_count=config.frames,
        paths_per_tap=48,
        batch_rate_hz=15e3,
        path_delays_ns=_TDLC_DELAYS_NS,
        path_powers_db=_TDLC_POWERS_DB,
    )


def _timing_threshold(
    config: PrachPerformanceConfig, derived: PrachDerivedConfig
) -> float:
    awgn = config.row.channel_type == "AWGN"
    if derived.l_ra == 839:
        return 1.04e-6 if awgn else 2.55e-6
    if config.carrier.subcarrier_spacing_hz == 15_000:
        return 0.52e-6 if awgn else 2.03e-6
    return 0.26e-6 if awgn else 1.77e-6


class PrachPerformancePlan(PreparedPlan[None, PrachPerformanceResult]):
    """Prepare one case and execute all frame opportunities on one GPU."""

    def __init__(
        self,
        config: PrachPerformanceConfig,
        policy: ExecutionPolicy,
        *,
        context: DeviceContext | None = None,
        threshold_candidates: tuple[float, ...] = (),
    ) -> None:
        if policy.fidelity == "exact":
            if (
                policy.precision != "fp64"
                or policy.resolved_noise_backend != "threefry"
            ):
                raise ValueError(
                    "exact PRACH performance requires fp64 and Threefry noise"
                )
        elif (policy.precision, policy.resolved_noise_backend) not in {
            ("fp32", "torch"),
            ("fp32", "threefry"),
            ("fp64", "threefry"),
        }:
            raise ValueError(
                "fast PRACH performance requires fp32 with Torch or Threefry, "
                "or fp64 with Threefry noise"
            )
        if policy.mode == "compiled":
            raise ValueError("PRACH performance compiled mode is not accepted")
        self_device = torch.device(policy.device)
        graph_requested = self_device.type == "cuda" and policy.mode in (
            "graph",
            "cuda_graph",
            "auto",
        )
        graph_capable = (
            policy.precision == "fp32" and policy.resolved_noise_backend == "torch"
        )
        resolved_context = context or DeviceContext.create(
            policy, create_stream=graph_requested and graph_capable
        )
        super().__init__(policy, context=resolved_context)
        if any(
            not math.isfinite(value) or value <= 0.0 for value in threshold_candidates
        ):
            raise ValueError("PRACH threshold candidates must be finite and positive")
        self.config = config
        self.threshold_candidates = tuple(
            float(value) for value in threshold_candidates
        )
        self._derived: PrachDerivedConfig | None = None
        self._detector: PrachDetectorParameters | None = None
        self._transmit: torch.Tensor | None = None
        self._matrix: torch.Tensor | None = None
        self._tdl: PrachTdlChannelConfig | None = None
        self._noise_stream: ThreefryStream | None = None
        self._noise_generator: torch.Generator | None = None
        self._noise_template: torch.Tensor | None = None
        self._interpolation_kernels: tuple[torch.Tensor, ...] = ()
        self._performance_graphs: PerformanceGraphCache | None = None
        if graph_requested and graph_capable:
            if self.context.stream is None:
                raise ValueError(
                    "graph-capable PRACH performance requires a CUDA stream"
                )
            self._performance_graphs = PerformanceGraphCache(
                telemetry=self.telemetry,
                stream=self.context.stream,
                warmup=active_graph_warmup(),
                counter_prefix="prach_performance",
            )

    @property
    def graph_supported(self) -> bool:
        return self._performance_graphs is not None

    @property
    def graph_blockers(self) -> tuple[str, ...]:
        if self.graph_supported:
            return ()
        if self.context.device.type != "cuda":
            return ("PRACH CUDA graphs are unavailable on CPU",)
        if (
            self.policy.precision != "fp32"
            or self.policy.resolved_noise_backend != "torch"
        ):
            return ("PRACH graphs require fp32 precision with Torch noise",)
        return ("PRACH graph execution was not requested",)

    def _prepare(self) -> None:
        tables = load_prach_tables()
        derived = derive_prach_config(self.config.occasion, self.config.carrier, tables)
        self._derived = derived
        self._interpolation_kernels = tuple(
            torch.as_tensor(
                coefficients,
                dtype=self.policy.real_dtype,
                device=self.context.device,
            )
            for coefficients in derived.interpolation_coefficients
        )
        self._detector = prepare_detector(
            occasion=self.config.occasion,
            derived=derived,
            carrier=self.config.carrier,
            tables=tables,
            device=self.context.device,
            dtype=torch.complex64,
        )
        frequency, _root, _shift, _repetitions = generate_prach_grid(
            derived,
            self.config.occasion,
            tables,
            device=self.context.device,
            dtype=self.policy.complex_dtype,
        )
        preamble = prach_frequency_to_time(
            frequency[: derived.l_ra, 0], derived, self.config.carrier
        )
        self._transmit = place_preamble_in_slots(
            preamble,
            self.config.carrier,
            slot_count=prach_slot_span(
                derived.preamble_format, self.config.carrier.numerology
            ),
        )
        if self.config.row.channel_type == "AWGN":
            stream = ThreefryStream(
                self.config.channel.rng_seed, device=self.context.device
            )
            stream.seek(self.config.channel.matrix_rng_offset)
            phases = stream.rand(
                self.config.channel.input_antennas * self.config.channel.output_antennas
            ).reshape(
                self.config.channel.input_antennas,
                self.config.channel.output_antennas,
            )
            angles = phases.to(self.policy.real_dtype) * (2 * torch.pi)
            self._matrix = torch.polar(torch.ones_like(angles), angles).to(
                self.policy.complex_dtype
            )
            noise_offset = (
                LLS_PRACH_INITIAL_RNG_OFFSET
                + 2
                * self.config.channel.input_antennas
                * self.config.channel.output_antennas
            )
        elif self.config.row.channel_type == "TDLC300-100-Low":
            self._tdl = _tdl_config(self.config)
            self._matrix = derive_tdl_frame(
                self._tdl,
                0,
                device=self.context.device,
                dtype=self.policy.complex_dtype,
            )
            noise_offset = self._tdl.payload_rng_offset
        else:
            raise NotImplementedError(
                f"PRACH channel {self.config.row.channel_type!r} is not migrated"
            )
        self._noise_stream = ThreefryStream(
            self.config.channel.rng_seed, device=self.context.device
        )
        self._noise_stream.seek(noise_offset)
        if self.policy.resolved_noise_backend == "torch":
            self._noise_generator = torch.Generator(device=self.context.device)
            seed = (self.config.case_id ^ 0x4E525059334E4F49) % (2**63 - 1)
            self._noise_generator.manual_seed(seed)
        self._noise_template = torch.empty(
            (
                self.config.carrier.samples_per_slot,
                self.config.channel.output_antennas,
            ),
            dtype=self.policy.complex_dtype,
            device=self.context.device,
        )

    def _execute_graph_opportunity(
        self,
        *,
        start_slot: int,
        transmitted: torch.Tensor,
        standards: torch.Tensor,
    ):
        assert self._performance_graphs is not None
        assert self._derived is not None
        assert self._detector is not None
        assert self._matrix is not None
        derived = self._derived
        slot_count = int(standards.shape[0])
        if self._tdl is None:
            matrices = self._matrix.unsqueeze(0).expand(slot_count, *self._matrix.shape)
            start_offset = 0
        else:
            frame = start_slot // self.config.carrier.slots_per_frame
            origin = tdl_frame_start_batch(self._tdl, frame)
            absolute_start_sample = start_slot * self.config.carrier.samples_per_slot
            absolute_start_batch, start_offset = divmod(
                absolute_start_sample, self._tdl.batch_samples
            )
            batch_count = math.ceil(
                (start_offset + transmitted.shape[0]) / self._tdl.batch_samples
            )
            first = absolute_start_batch - origin
            matrices = self._matrix[..., first : first + batch_count]
            if matrices.shape[-1] != batch_count:
                raise ValueError("PRACH TDL opportunity window is incomplete")
        values = {
            "transmitted": transmitted,
            "matrices": matrices,
            "standards": standards,
            "absolute_start_sample": torch.as_tensor(
                start_slot * self.config.carrier.samples_per_slot,
                dtype=torch.int64,
                device=transmitted.device,
            ),
        }
        key = (
            "opportunity",
            self.config.row.channel_type,
            tuple(transmitted.shape),
            tuple(matrices.shape),
            tuple(standards.shape),
            start_offset,
        )

        def execute(graph_values):
            slot_samples = self.config.carrier.samples_per_slot
            continuous_clean = None
            if self._tdl is not None:
                continuous_clean, _fir_state, _delay_state = (
                    apply_tdl_channel_continuous(
                        graph_values["transmitted"],
                        graph_values["matrices"],
                        self._tdl,
                        absolute_start_sample=graph_values["absolute_start_sample"],
                        absolute_start_batch=0,
                        start_offset_in_batch=start_offset,
                        matrix_start_batch=0,
                    )
                )
            received_slots = []
            for local_slot in range(graph_values["standards"].shape[0]):
                begin = local_slot * slot_samples
                end = begin + slot_samples
                slot_transmit = graph_values["transmitted"][begin:end]
                if self._tdl is None:
                    clean = apply_flat_channel(
                        slot_transmit,
                        graph_values["matrices"][local_slot],
                        gain=self.config.channel.gain,
                    )
                    clean = apply_time_impairments(
                        clean,
                        delay_seconds=self.config.channel.delay_seconds,
                        cfo_hz=self.config.channel.cfo_hz,
                        sample_period_seconds=(
                            self.config.carrier.sample_period_seconds
                        ),
                    )
                else:
                    assert continuous_clean is not None
                    clean = continuous_clean[begin:end]
                _noise, received_slot = apply_awgn_standard(
                    clean,
                    self.config.channel.snr_db,
                    graph_values["standards"][local_slot],
                )
                received_slots.append(received_slot)
            received = torch.cat(received_slots)
            extracted = prach_time_to_frequency(
                received,
                derived,
                self.config.carrier,
                interpolation_kernels=self._interpolation_kernels,
            )
            oran, _uncompensated = oran_prach_projection(
                extracted,
                derived,
                bfp_width=14,
                fixed_point_width=0,
                force_zero=False,
            )
            return detect_prach(
                oran_samples=oran,
                occasion=self.config.occasion,
                derived=derived,
                carrier=self.config.carrier,
                parameters=self._detector,
                fixed_output=True,
            )

        return self._performance_graphs.execute(key, execute, values)

    def _execute_graph_detection(self, transmitted, slot_samples, start_slot):
        """Draw slot-scoped noise and compact the selected graph opportunity detection."""
        assert self._noise_template is not None
        standards = torch.stack(
            tuple(
                (
                    draw_awgn_standard(
                        self._noise_template,
                        stream=self._noise_stream
                        if self._noise_generator is None
                        else None,
                        generator=self._noise_generator,
                        draw_site="prach.performance.noise",
                    )
                    for _local_slot in range(transmitted.shape[0] // slot_samples)
                )
            )
        )
        fixed = self._execute_graph_opportunity(
            start_slot=start_slot, transmitted=transmitted, standards=standards
        )
        return compact_prach_detection(fixed)

    def _continuous_opportunity_samples(
        self, start_slot, slot_samples, frame, transmitted
    ):
        """Filter the complete eager TDL opportunity with its absolute frame and sample origins."""
        continuous_clean = None
        if self._tdl is not None:
            absolute_start_sample = start_slot * slot_samples
            (absolute_start_batch, start_offset) = divmod(
                absolute_start_sample, self._tdl.batch_samples
            )
            origin = tdl_frame_start_batch(self._tdl, frame)
            (continuous_clean, _fir_state, _delay_state) = apply_tdl_channel_continuous(
                transmitted,
                self._matrix,
                self._tdl,
                absolute_start_sample=torch.as_tensor(
                    absolute_start_sample, dtype=torch.int64, device=transmitted.device
                ),
                absolute_start_batch=absolute_start_batch,
                start_offset_in_batch=start_offset,
                matrix_start_batch=origin,
            )
        return continuous_clean

    def _receive_opportunity_slots(self, transmitted, slot_samples, continuous_clean):
        """Receive each eager slot with its channel filtering and selected AWGN draw."""
        received_slots = []
        for local_slot in range(transmitted.shape[0] // slot_samples):
            begin = local_slot * slot_samples
            end = begin + slot_samples
            slot_transmit = transmitted[begin:end]
            if self._tdl is None:
                clean = apply_flat_channel(
                    slot_transmit, self._matrix, gain=self.config.channel.gain
                )
                clean = apply_time_impairments(
                    clean,
                    delay_seconds=self.config.channel.delay_seconds,
                    cfo_hz=self.config.channel.cfo_hz,
                    sample_period_seconds=self.config.carrier.sample_period_seconds,
                )
            else:
                assert continuous_clean is not None
                clean = continuous_clean[begin:end]
            if self._noise_generator is None:
                (_noise, received_slot) = add_awgn(
                    clean,
                    self.config.channel.snr_db,
                    self._noise_stream,
                    draw_site="prach.performance.noise",
                )
            else:
                (_noise, received_slot) = add_awgn_torch(
                    clean, self.config.channel.snr_db, self._noise_generator
                )
            received_slots.append(received_slot)
        return received_slots

    def _accumulate_threshold_candidates(
        self,
        candidate_thresholds,
        detection,
        derived,
        candidate_false_counts,
        candidate_miss_counts,
    ):
        """Accumulate candidate false or miss counts with the existing two-stage noise estimate and timing test."""
        if candidate_thresholds.numel():
            first_noise = torch.mean(detection.zone_power)
            noise_masks = (
                detection.zone_maximum.unsqueeze(0)
                < candidate_thresholds.unsqueeze(1) * first_noise
            )
            noise_counts = noise_masks.sum(dim=1)
            second_noise = (
                detection.zone_power.unsqueeze(0)
                * noise_masks.to(detection.zone_power.dtype)
            ).sum(dim=1) / noise_counts
            floors = (
                torch.minimum(
                    detection.rssi_linear, torch.ones_like(detection.rssi_linear)
                )
                * 0.01
            )
            decision_thresholds = torch.maximum(
                second_noise * candidate_thresholds, floors
            )
            candidate_detections = detection.zone_maximum.unsqueeze(
                0
            ) > decision_thresholds.unsqueeze(1)
            if self.config.false_detection:
                candidate_false_counts += candidate_detections.any(dim=1).to(
                    torch.int64
                )
            else:
                expected = candidate_detections[:, self.config.occasion.preamble_index]
                expected_delay = torch.clamp_min(
                    detection.zone_locations[self.config.occasion.preamble_index], 0
                ).to(torch.float64) / (self._detector.nfft * derived.delta_f_ra_hz)
                bad_timing = torch.abs(
                    expected_delay - self.config.channel.delay_seconds
                ) > _timing_threshold(self.config, derived)
                candidate_miss_counts += (~expected | expected & bad_timing).to(
                    torch.int64
                )
        return (candidate_false_counts, candidate_miss_counts)

    def _detect_opportunity(self, received_slots, derived):
        """Detect eager receive slots after PRACH frequency extraction and O-RAN projection."""
        received = torch.cat(received_slots)
        extracted = prach_time_to_frequency(
            received,
            derived,
            self.config.carrier,
            interpolation_kernels=self._interpolation_kernels,
        )
        (oran, _uncompensated) = oran_prach_projection(
            extracted, derived, bfp_width=14, fixed_point_width=0, force_zero=False
        )
        return detect_prach(
            oran_samples=oran,
            occasion=self.config.occasion,
            derived=derived,
            carrier=self.config.carrier,
            parameters=self._detector,
        )

    def _accumulate_detection_counts(self, detection, false_count, derived, miss_count):
        """Accumulate false detections and expected-preamble misses with the existing timing test."""
        detected = detection.detected_indices
        false_count.add_(
            int(detected.numel() > 0) if self.config.false_detection else 0
        )
        matches = detected == self.config.occasion.preamble_index
        matching_delays = detection.delay_seconds[matches]
        bad_timing = (
            torch.abs(matching_delays - self.config.channel.delay_seconds)
            > _timing_threshold(self.config, derived)
        ).sum(dtype=torch.int64)
        if not self.config.false_detection:
            miss_count.add_((~matches.any()).to(torch.int64) + bad_timing)

    def _run(self, inputs: None) -> PrachPerformanceResult:
        if inputs is not None:
            raise ValueError("PRACH performance does not accept a payload")
        if (
            self._derived is None
            or self._detector is None
            or self._transmit is None
            or self._matrix is None
            or self._noise_stream is None
        ):
            raise RuntimeError("PRACH performance plan is not prepared")
        derived = self._derived
        transmitted = (
            torch.zeros_like(self._transmit)
            if self.config.false_detection
            else self._transmit
        )
        false_count = torch.zeros((), dtype=torch.int64, device=self.context.device)
        miss_count = torch.zeros((), dtype=torch.int64, device=self.context.device)
        candidate_thresholds = torch.as_tensor(
            self.threshold_candidates,
            dtype=torch.float32,
            device=self.context.device,
        )
        candidate_false_counts = torch.zeros_like(
            candidate_thresholds, dtype=torch.int64
        )
        candidate_miss_counts = torch.zeros_like(
            candidate_thresholds, dtype=torch.int64
        )
        opportunities = tuple(int(value) for value in derived.subframe_numbers)
        graph_backend = self.graph_supported and active_optimization_backend() in (
            "graph",
            "auto",
        )
        for frame in range(self.config.frames):
            if frame and self._tdl is not None:
                self._matrix = derive_tdl_frame(
                    self._tdl,
                    frame,
                    device=self.context.device,
                    dtype=self.policy.complex_dtype,
                )
            for subframe in opportunities:
                start_slot = (
                    frame * self.config.carrier.slots_per_frame
                    + subframe * 2**self.config.carrier.numerology
                    + derived.selected_slot
                )
                # Noise draws remain slot-scoped for RNG compatibility. TDL
                # filtering covers the complete opportunity so a two-slot B4
                # preamble retains FIR/delay state and absolute CFO phase.
                slot_samples = self.config.carrier.samples_per_slot
                if graph_backend:
                    detection = self._execute_graph_detection(
                        transmitted, slot_samples, start_slot
                    )
                else:
                    continuous_clean = self._continuous_opportunity_samples(
                        start_slot, slot_samples, frame, transmitted
                    )
                    received_slots = self._receive_opportunity_slots(
                        transmitted, slot_samples, continuous_clean
                    )
                    detection = self._detect_opportunity(received_slots, derived)
                candidate_false_counts, candidate_miss_counts = (
                    self._accumulate_threshold_candidates(
                        candidate_thresholds,
                        detection,
                        derived,
                        candidate_false_counts,
                        candidate_miss_counts,
                    )
                )
                self._accumulate_detection_counts(
                    detection, false_count, derived, miss_count
                )
        total = torch.as_tensor(
            self.config.frames * len(opportunities),
            dtype=torch.int64,
            device=self.context.device,
        )
        return PrachPerformanceResult(
            config=self.config,
            total_count=total,
            false_count=false_count,
            miss_count=miss_count,
            threshold_candidates=self.threshold_candidates,
            threshold_false_counts=candidate_false_counts,
            threshold_miss_counts=candidate_miss_counts,
        )

    def _reset(self) -> None:
        if self._performance_graphs is not None:
            self._performance_graphs.close()
        self._derived = None
        self._detector = None
        self._transmit = None
        self._matrix = None
        self._tdl = None
        self._noise_stream = None
        self._noise_generator = None
        self._noise_template = None
        self._interpolation_kernels = ()


@dataclass(frozen=True, slots=True)
class PrachPerformanceSweepPoint:
    """Accepted PRACH result and resolved configuration for one SNR point."""

    offset_db: float
    config: PrachPerformanceConfig
    result: PrachPerformanceResult


PERFORMANCE_SWEEP_CONTRACT = PerformanceSweepContract(
    strategy=PerformanceSweepStrategy.DIRECT_PLAN,
    plan_lifetime="signature",
    mutable_state_reset="reconstruct when the resolved SNR signature changes",
    rng_lifetime="signature",
    entity_binding="one PRACH UE and one PHY-DU detector",
    telemetry="PrachPerformancePlan runtime telemetry",
    result_projection="PrachPerformanceSweepPoint",
)


def run_prach_performance_sweep(
    case_id: int,
    offsets_db: tuple[float, ...],
    *,
    frames: int,
    false_detection: bool,
    policy: ExecutionPolicy,
) -> tuple[PrachPerformanceSweepPoint, ...]:
    """Run one case-affine PRACH sweep without CLI reporting."""

    work = tuple(
        PerformanceSweepPoint(
            identity=f"prach-{case_id}-snr-{index}",
            signature=PlanSignature.create(
                "prach.performance",
                config,
                policy,
            ).cache_key,
            value=(float(offset_db), config),
        )
        for index, offset_db in enumerate(offsets_db)
        for config in (
            resolve_performance_case(
                case_id,
                frames=frames,
                snr_offset_db=offset_db,
                false_detection=false_detection,
            ),
        )
    )

    def executor_factory(point):
        _offset, config = point.value
        plan = PrachPerformancePlan(config, policy)
        return CallablePerformancePointExecutor(
            lambda value: PrachPerformanceSweepPoint(
                value[0], value[1], plan.run(None)
            ),
            close_state=plan.close,
            prepare_state=plan.prepare,
        )

    return PerformanceSweepRunner(PERFORMANCE_SWEEP_CONTRACT).run(
        work, executor_factory
    )


__all__ = [
    "PERFORMANCE_SWEEP_CONTRACT",
    "PrachPerformancePlan",
    "PrachPerformanceResult",
    "PrachPerformanceSweepPoint",
    "PrachTdlChannelConfig",
    "run_prach_performance_sweep",
]
