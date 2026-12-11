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

"""Channel-owned SRS performance sweep execution."""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import SimpleNamespace as _SrsReceiverTables
from typing import Any as _Any

import torch

from aerial_lls.channel import complex_fp16nv
from aerial_lls.runtime import (
    CallablePerformancePointExecutor,
    ExecutionPolicy,
    PerformanceGraphCache,
    PerformanceSweepContract,
    PerformanceSweepPoint,
    PerformanceSweepRunner,
    PerformanceSweepStrategy,
)
from aerial_lls.runtime.numerical_policy import (
    active_graph_warmup,
    active_optimization_backend,
)

from .config import SrsPerformanceConfig, resolve_performance_case
from .cuphy_receiver import detect_srs_cuphy, detect_srs_cuphy_reference
from .receiver_tables import derive_srs_receiver_tables
from .workflow import SrsCasePlan, SrsSlotInput
from .workflow import SrsCaseResult as _SrsCaseResult


@dataclass(frozen=True, slots=True)
class SrsPerformancePoint:
    """Accepted metrics for one SRS case and SNR offset."""

    case_id: int
    offset_db: float
    detected: bool
    snr_error_db: float
    timing_error_microseconds: float
    hest_error_db: float
    config: object


def aggregate_timing_detected(
    timing_error_power: float,
    observation_count: int,
    *,
    limit_microseconds: float = 0.3,
) -> bool:
    """Apply MATLAB's aggregate RMS timing-detection criterion."""

    if observation_count < 1:
        raise ValueError("SRS timing detection requires an observation")
    return math.sqrt(timing_error_power / observation_count) <= limit_microseconds


def performance_slot_inputs(
    frames: int, slots_per_frame: int
) -> tuple[SrsSlotInput, ...]:
    """Return radio-slot and monotonic RNG-slot inputs for a sweep."""

    return tuple(
        SrsSlotInput(
            slot_index=observation % slots_per_frame,
            rng_slot_index=observation,
        )
        for observation in range(frames * slots_per_frame)
    )


def _measure_srs_channel_estimate_error(
    policy: ExecutionPolicy,
    result: _SrsCaseResult,
    receiver_tables: _SrsReceiverTables,
    clean_input: torch.Tensor,
    detection: _Any,
) -> float | torch.Tensor:
    """Measure clean-reference SRS channel-estimate error in the existing fidelity."""
    if policy.fidelity == "exact":
        clean = detect_srs_cuphy_reference(
            clean_input.detach().cpu().numpy(), result.config, receiver_tables
        )[0]
        noisy_estimate = torch.as_tensor(detection.Hest)
        clean_estimate = torch.as_tensor(clean.Hest)
    else:
        clean = detect_srs_cuphy(clean_input, result.config, receiver_tables)[0][0]
        noisy_estimate = detection.Hest
        clean_estimate = clean.Hest
    estimate_error = torch.mean(torch.abs(noisy_estimate - clean_estimate) ** 2)
    denominator = torch.mean(torch.abs(clean_estimate))
    normalized_error = torch.where(
        denominator != 0, estimate_error / denominator, torch.zeros_like(denominator)
    )
    return float(normalized_error) if policy.fidelity == "exact" else normalized_error


def _summarize_srs_performance_errors(
    config: SrsPerformanceConfig,
    offset_db: float,
    policy: ExecutionPolicy,
    snr_error_power: float | torch.Tensor,
    timing_error_power: float | torch.Tensor,
    hest_error: float | torch.Tensor,
    observation_count: int,
) -> SrsPerformancePoint:
    """Reduce accumulated SRS errors into the existing per-point RMS metrics."""
    if policy.fidelity == "exact":
        snr_error = math.sqrt(float(snr_error_power) / observation_count)
        timing_error = math.sqrt(float(timing_error_power) / observation_count)
        detected = aggregate_timing_detected(
            float(timing_error_power), observation_count
        )
        mean_hest_error = float(hest_error) / observation_count
        hest_error_db = (
            10 * math.log10(mean_hest_error) if mean_hest_error > 0 else float("-inf")
        )
    else:
        snr_error_tensor = torch.sqrt(snr_error_power / observation_count)
        timing_error_tensor = torch.sqrt(timing_error_power / observation_count)
        hest_error_tensor = 10 * torch.log10(hest_error / observation_count)
        summary = (
            torch.stack((snr_error_tensor, timing_error_tensor, hest_error_tensor))
            .detach()
            .cpu()
        )
        (snr_error, timing_error, hest_error_db) = (float(value) for value in summary)
        detected = timing_error <= 0.3
    return SrsPerformancePoint(
        case_id=config.case_id,
        offset_db=float(offset_db),
        detected=detected,
        snr_error_db=snr_error,
        timing_error_microseconds=timing_error,
        hest_error_db=hest_error_db,
        config=config,
    )


def _execute_srs_performance_point(
    config: SrsPerformanceConfig,
    offset_db: float,
    *,
    policy: ExecutionPolicy,
    plan: SrsCasePlan,
) -> SrsPerformancePoint:
    """Execute one already-resolved point using its lifecycle-owned plan."""

    if policy.fidelity == "exact":
        snr_error_power: float | torch.Tensor = 0.0
        timing_error_power: float | torch.Tensor = 0.0
        hest_error: float | torch.Tensor = 0.0
    else:
        snr_error_power = torch.zeros((), dtype=policy.real_dtype, device=policy.device)
        timing_error_power = torch.zeros_like(snr_error_power)
        hest_error = torch.zeros_like(snr_error_power)
    channel = config.case.channels[0]
    receiver_tables = derive_srs_receiver_tables()
    graph_backend = (
        plan.context.device.type == "cuda"
        and plan.context.stream is not None
        and active_optimization_backend() in ("graph", "auto")
        and config.frames > 1
    )
    performance_graphs = (
        PerformanceGraphCache(
            telemetry=plan.telemetry,
            stream=plan.context.stream,
            warmup=active_graph_warmup(),
            counter_prefix="srs_performance",
        )
        if graph_backend
        else None
    )
    slot_inputs = performance_slot_inputs(
        config.frames, config.case.carrier.slots_per_frame
    )
    observation_count = len(slot_inputs)
    for slot_input in slot_inputs:
        result = plan.run(slot_input)
        if policy.fidelity == "exact":
            detection = detect_srs_cuphy_reference(
                result.detector_input.detach().cpu().numpy(),
                result.config,
                receiver_tables,
            )[0]
        else:
            detection = result.cuphy_outputs[0]
        if policy.fidelity == "exact":
            snr_delta = float(detection.widebandSnr) - channel.snr_db
            timing_delta = float(detection.toEstMicroSec) - channel.delay_seconds * 1e6
        else:
            snr_delta = detection.widebandSnr - channel.snr_db
            timing_delta = detection.toEstMicroSec - channel.delay_seconds * 1e6
        if not graph_backend or policy.fidelity == "exact":
            snr_error_power += snr_delta**2
            timing_error_power += timing_delta**2

        clean_input = complex_fp16nv(result.clean_receive, 2).to(policy.complex_dtype)
        if graph_backend and policy.fidelity != "exact":
            values = {
                "clean": clean_input,
                "noisy_hest": detection.Hest,
                "noisy_snr": detection.widebandSnr,
                "noisy_timing": detection.toEstMicroSec,
            }

            def execute_metrics(graph_values):
                clean_detection = detect_srs_cuphy(
                    graph_values["clean"], result.config, receiver_tables
                )[0][0]
                estimate_error = torch.mean(
                    torch.abs(graph_values["noisy_hest"] - clean_detection.Hest) ** 2
                )
                denominator = torch.mean(torch.abs(clean_detection.Hest))
                normalized = torch.where(
                    denominator != 0,
                    estimate_error / denominator,
                    torch.zeros_like(denominator),
                )
                return torch.stack(
                    (
                        (graph_values["noisy_snr"] - channel.snr_db).square(),
                        (
                            graph_values["noisy_timing"] - channel.delay_seconds * 1e6
                        ).square(),
                        normalized,
                    )
                )

            assert performance_graphs is not None
            metrics = performance_graphs.execute(
                (
                    "metrics",
                    result.config.slot_index,
                    tuple(clean_input.shape),
                    tuple(detection.Hest.shape),
                ),
                execute_metrics,
                values,
            )
            snr_error_power += metrics[0]
            timing_error_power += metrics[1]
            hest_error += metrics[2]
            continue
        hest_error += _measure_srs_channel_estimate_error(
            policy=policy,
            result=result,
            receiver_tables=receiver_tables,
            clean_input=clean_input,
            detection=detection,
        )

    if performance_graphs is not None:
        performance_graphs.close()

    return _summarize_srs_performance_errors(
        config=config,
        offset_db=offset_db,
        policy=policy,
        snr_error_power=snr_error_power,
        timing_error_power=timing_error_power,
        hest_error=hest_error,
        observation_count=observation_count,
    )


PERFORMANCE_SWEEP_CONTRACT = PerformanceSweepContract(
    strategy=PerformanceSweepStrategy.DIRECT_PLAN,
    plan_lifetime="point",
    mutable_state_reset="reconstruct the prepared SRS plan for every SNR point",
    rng_lifetime="point",
    entity_binding="one SRS UE and one PHY-DU receiver",
    telemetry="SrsCasePlan runtime telemetry",
    result_projection="SrsPerformancePoint",
)


def run_srs_performance_sweep(
    case_id: int,
    offsets_db: tuple[float, ...],
    *,
    frames: int,
    channel_type: str,
    policy: ExecutionPolicy,
) -> tuple[SrsPerformancePoint, ...]:
    """Run an ordered SRS sweep through the declared point lifecycle."""

    work = tuple(
        PerformanceSweepPoint(
            identity=f"srs-{case_id}-snr-{index}",
            signature=f"srs-point-{case_id}-{index}",
            value=(float(offset_db), config),
        )
        for index, offset_db in enumerate(offsets_db)
        for config in (
            resolve_performance_case(
                case_id,
                frames=frames,
                snr_offset=float(offset_db),
                channel_type=channel_type,
            ),
        )
    )

    def executor_factory(point):
        _offset, config = point.value
        plan = SrsCasePlan(config.case, policy)
        return CallablePerformancePointExecutor(
            lambda value: _execute_srs_performance_point(
                value[1], value[0], policy=policy, plan=plan
            ),
            close_state=plan.close,
            prepare_state=plan.prepare,
        )

    return PerformanceSweepRunner(PERFORMANCE_SWEEP_CONTRACT).run(
        work, executor_factory
    )


def run_srs_performance_point(
    case_id: int,
    offset_db: float,
    *,
    frames: int,
    channel_type: str,
    policy: ExecutionPolicy,
) -> SrsPerformancePoint:
    """Run one SRS point through the common sweep lifecycle."""

    return run_srs_performance_sweep(
        case_id,
        (float(offset_db),),
        frames=frames,
        channel_type=channel_type,
        policy=policy,
    )[0]


__all__ = [
    "PERFORMANCE_SWEEP_CONTRACT",
    "SrsPerformancePoint",
    "aggregate_timing_detected",
    "performance_slot_inputs",
    "run_srs_performance_point",
    "run_srs_performance_sweep",
]
