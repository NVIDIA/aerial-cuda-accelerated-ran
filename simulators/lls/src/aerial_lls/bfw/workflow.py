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

"""Prepared GPU BFW generation from SRS channel-estimate state."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from aerial_lls.channel import complex_fp16nv, reshape_fortran
from aerial_lls.runtime import (
    CudaGraphRunner,
    DerivedOwnerComponents,
    DeviceContext,
    ExecutionPolicy,
    PreparedPlan,
    RuntimeTelemetry,
    ThreefryStream,
    numerical_stage,
    resource_bytes,
    rng_draw_site,
)
from aerial_lls.runtime.numerical_policy import (
    active_graph_warmup,
    active_optimization_backend,
)

from .config import LLS_BFW_INITIAL_RNG_OFFSET, BfwCaseConfig, BfwGroupConfig

if TYPE_CHECKING:
    from aerial_lls.sim.analysis import ResultAnalysis


@dataclass(frozen=True, slots=True)
class BfwEstimateInput:
    buffers: tuple[torch.Tensor, ...]
    channel_truth: tuple[torch.Tensor, ...] | None = None


@dataclass(frozen=True, slots=True)
class BfwGroupResult:
    config: BfwGroupConfig
    weights: torch.Tensor
    minimum_sinr_db: torch.Tensor


@dataclass(frozen=True, slots=True)
class BfwCaseResult:
    config: BfwCaseConfig
    estimate_buffers: tuple[torch.Tensor, ...]
    channel_truth: tuple[torch.Tensor, ...]
    groups: tuple[BfwGroupResult, ...]
    rng_final_offset: torch.Tensor
    result_generation: int

    @property
    def analysis(self) -> ResultAnalysis:
        from aerial_lls.sim.analysis import analyze_result

        return analyze_result(self, channel="bfw")

    @property
    def passed(self) -> bool:
        threshold = self.config.acceptance.minimum_sinr_db
        if threshold is None:
            return True
        return all(
            float(group.minimum_sinr_db.item()) >= threshold for group in self.groups
        )

    @property
    def placements(self) -> tuple[str, ...]:
        return tuple(group.config.placement for group in self.groups)


def _synthetic_estimates(
    config: BfwCaseConfig,
    stream: ThreefryStream,
    dtype: torch.dtype,
) -> BfwEstimateInput:
    # LLS initializes one UL and one DL AWGN matrix per UE before creating
    # the synthetic SRS estimate database. Both matrices share the worker's
    # Threefry stream and each draws Nant_UE * Nant_gNB values.
    stream.seek(
        LLS_BFW_INITIAL_RNG_OFFSET
        + 2 * len(config.estimate_buffers) * 4 * config.gnb_antennas
    )
    buffers = []
    truth = []
    for estimate in config.estimate_buffers:
        prgs = (273 + estimate.prg_size - 1) // estimate.prg_size
        shape = (prgs, estimate.gnb_antennas, estimate.ue_antennas)
        count = prgs * estimate.gnb_antennas * estimate.ue_antennas
        with rng_draw_site("bfw.synthetic_channel.real"):
            real = reshape_fortran(stream.randn(count), shape)
        with rng_draw_site("bfw.synthetic_channel.imag"):
            imag = reshape_fortran(stream.randn(count), shape)
        scale = (10.0 ** (estimate.gain_db / 10.0) * 0.5) ** 0.5
        channel = torch.complex(real, imag).to(dtype) * scale
        channel[-1].copy_(channel[273 // estimate.prg_size - 1])
        truth.append(channel)
        start = estimate.start_prb_group
        buffers.append(channel[start : start + estimate.prb_group_count])
    return BfwEstimateInput(tuple(buffers), tuple(truth))


def build_synthetic_estimates(
    config: BfwCaseConfig,
    policy: ExecutionPolicy,
) -> BfwEstimateInput:
    """Build LLS synthetic BFW input on the selected device.

    This is the standalone BFW input source.  Combined SRS/BFW cases pass the
    result through :func:`load_dependency_estimates` before execution.
    """

    stream = ThreefryStream(config.rng_seed, device=torch.device(policy.device))
    return _synthetic_estimates(config, stream, policy.complex_dtype)


def _validate_estimates(config: BfwCaseConfig, values: BfwEstimateInput) -> None:
    if len(values.buffers) != len(config.estimate_buffers):
        raise ValueError("BFW estimate-buffer count does not match configuration")
    for index, (value, estimate) in enumerate(
        zip(values.buffers, config.estimate_buffers, strict=True)
    ):
        if value.ndim != 3:
            raise ValueError(f"BFW estimate buffer {index} must be a rank-3 tensor")
        expected = (
            estimate.prb_group_count,
            estimate.gnb_antennas,
            estimate.ue_antennas,
        )
        if tuple(value.shape) != expected:
            raise ValueError(
                f"BFW estimate buffer {index} has shape {tuple(value.shape)}; expected {expected}"
            )


def _group_channels(
    group: BfwGroupConfig,
    config: BfwCaseConfig,
    buffers: tuple[torch.Tensor, ...],
    prgs: torch.Tensor,
    channels: torch.Tensor,
) -> torch.Tensor:
    for layer, (buffer_index, ue_layer) in enumerate(
        zip(group.ue_indices, group.ue_layer_indices, strict=True)
    ):
        estimate = config.estimate_buffers[buffer_index]
        ratio = group.prg_size / estimate.prg_size
        candidate = group.start_prb / estimate.prg_size + ratio * prgs + ratio // 2
        absolute = candidate.clamp(
            estimate.start_valid_prg,
            estimate.start_valid_prg + estimate.valid_prg_count - 1,
        )
        local = (absolute - estimate.start_prb_group).to(torch.int64)
        channels[:, layer, :] = buffers[buffer_index][
            local, : group.receive_antennas, ue_layer
        ]
    return channels


def _normalize(weights: torch.Tensor, algorithm: int) -> torch.Tensor:
    if algorithm == 0:
        weights /= torch.linalg.matrix_norm(weights, ord="fro")
        return weights
    column_energy = torch.sum(torch.abs(weights) ** 2, dim=0)
    weights *= (1.0 / torch.sqrt(column_energy)).unsqueeze(0)
    row_energy = torch.sum(torch.abs(weights) ** 2, dim=1)
    weights *= 1.0 / torch.sqrt(torch.max(row_energy))
    return weights


def _minimum_sinr(
    group: BfwGroupConfig,
    config: BfwCaseConfig,
    truth: tuple[torch.Tensor, ...],
    weights: torch.Tensor,
) -> torch.Tensor:
    minimum = torch.full((), torch.inf, dtype=weights.real.dtype, device=weights.device)
    noise = 10.0 ** (config.noise_energy_db / 10.0)
    for prg in range(group.prb_group_count):
        channel = torch.zeros(
            (group.layer_count, group.receive_antennas),
            dtype=weights.dtype,
            device=weights.device,
        )
        for layer, (buffer_index, ue_layer) in enumerate(
            zip(group.ue_indices, group.ue_layer_indices, strict=True)
        ):
            estimate = config.estimate_buffers[buffer_index]
            ratio = group.prg_size / estimate.prg_size
            candidate = int(
                group.start_prb // estimate.prg_size + ratio * prg + ratio // 2
            )
            absolute = min(
                estimate.start_valid_prg + estimate.valid_prg_count - 1,
                max(candidate, estimate.start_valid_prg),
            )
            channel[layer] = truth[buffer_index][
                absolute, : group.receive_antennas, ue_layer
            ]
        effective = channel @ weights[:, :, prg]
        signal = torch.abs(torch.diagonal(effective)) ** 2
        interference = torch.sum(torch.abs(effective) ** 2, dim=1) - signal
        minimum = torch.minimum(
            minimum, torch.min(10.0 * torch.log10(signal / (interference + noise)))
        )
    return minimum


class BfwCasePlan(PreparedPlan[BfwEstimateInput | None, BfwCaseResult]):
    def __init__(
        self,
        config: BfwCaseConfig,
        policy: ExecutionPolicy,
        *,
        beamformer: Callable[..., torch.Tensor] | None = None,
        context: DeviceContext | None = None,
        telemetry: RuntimeTelemetry | None = None,
        external_estimates: bool = False,
    ) -> None:
        """Configure BFW weight generation and an optional external estimator.

        Args:
            config: Resolved BFW case and group configuration.
            policy: Device, precision, fidelity, and execution policy.
            beamformer: Optional ``estimate(channel, *, config, group)`` callable
                for DL MU groups. Receives read-only complex channels
                [PRG, antenna, layer] and returns normalized coefficients
                [antenna, layer, PRG] with matching dtype/device. Custom
                callbacks require prepared execution. None uses classical BFW.
            context: Optional execution context.
            telemetry: Optional runtime measurements and counters.
            external_estimates: Prepare for supplied SRS inputs instead of
                generating synthetic estimates.
        """
        if policy.mode == "compiled":
            raise ValueError("BFW compiled execution is not accepted")
        if policy.fidelity == "exact" and policy.precision != "fp64":
            raise ValueError("exact BFW execution requires fp64")
        super().__init__(policy, context=context, telemetry=telemetry)
        if beamformer is not None and not callable(beamformer):
            raise TypeError("beamformer must be callable")
        self.beamformer = beamformer
        self.config = config
        self._external_estimates = external_estimates
        self._stream = ThreefryStream(config.rng_seed, device=self.context.device)
        self._synthetic: BfwEstimateInput | None = None
        self.owner_components = DerivedOwnerComponents.create()
        self._graph_runner: CudaGraphRunner[BfwCaseResult] | None = None

    @property
    def graph_supported(self) -> bool:
        return self.context.device.type == "cuda" and self.beamformer is None

    @property
    def graph_blockers(self) -> tuple[str, ...]:
        return (
            ("custom BFW callable requires prepared execution",)
            if self.beamformer is not None
            else ()
        )

    def _validate_beamformer_output(
        self, weights: torch.Tensor, channel: torch.Tensor, group: BfwGroupConfig
    ) -> None:
        if not isinstance(weights, torch.Tensor):
            raise TypeError("beamformer must return a torch.Tensor")
        expected = (group.receive_antennas, group.layer_count, group.prb_group_count)
        if tuple(weights.shape) != expected:
            raise ValueError(
                f"beamformer output shape {tuple(weights.shape)}; expected {expected}"
            )
        if weights.dtype != channel.dtype or weights.device != channel.device:
            raise ValueError("beamformer output must preserve channel dtype and device")
        if not bool(torch.isfinite(weights).all()):
            raise ValueError("beamformer returned non-finite coefficients")
        energy = weights.abs().square()
        layer_power = energy.sum(dim=0)
        if not bool((layer_power > 0).all()):
            raise ValueError(
                "beamformer must return positive power for every layer and PRG"
            )
        algorithm = self.config.power_normalization_algorithm
        if algorithm == 0:
            power = layer_power.sum(dim=0)
        else:
            if not bool(
                torch.isclose(layer_power, layer_power[:1], rtol=1e-4, atol=0).all()
            ):
                raise ValueError("beamformer normalization requires equal layer powers")
            power = energy.sum(dim=1).amax(dim=0)
        # Allow FP32 reduction error before the existing coefficient projection.
        if not bool(
            torch.isclose(power, torch.ones_like(power), rtol=1e-4, atol=0).all()
        ):
            raise ValueError(
                f"beamformer output violates power-normalization algorithm {algorithm}"
            )

    def _prepare(self) -> None:
        if self.beamformer is not None and active_optimization_backend() == "graph":
            raise ValueError("custom BFW callable requires prepared execution")
        self._stream.reset(self.config.rng_seed)
        if self._external_estimates:
            # Preserve the next draw without generating unused channel inputs.
            self._stream.seek(
                LLS_BFW_INITIAL_RNG_OFFSET
                + 2 * len(self.config.estimate_buffers) * 4 * self.config.gnb_antennas
                + 2
                * sum(
                    ((273 + estimate.prg_size - 1) // estimate.prg_size)
                    * estimate.gnb_antennas
                    * estimate.ue_antennas
                    for estimate in self.config.estimate_buffers
                )
            )
        else:
            self._synthetic = _synthetic_estimates(
                self.config, self._stream, self.policy.complex_dtype
            )
        for group in self.config.groups:
            self.workspace.reserve(
                f"weights.{group.group_index}",
                (group.receive_antennas, group.layer_count, group.prb_group_count),
                # LLS's fp16nv compatibility projection promotes to
                # complex64 before the matrix inverse, even in exact mode.
                dtype=torch.complex64,
            )
            self.workspace.reserve(
                f"channels.{group.group_index}",
                (group.prb_group_count, group.layer_count, group.receive_antennas),
                dtype=torch.complex64,
            )
            self.workspace.reserve(
                f"prg_indices.{group.group_index}",
                (group.prb_group_count,),
                dtype=torch.float64,
            ).copy_(
                torch.arange(
                    group.prb_group_count,
                    dtype=torch.float64,
                    device=self.context.device,
                )
            )

    def _run(self, inputs: BfwEstimateInput | None) -> BfwCaseResult:
        return self.owner_components.phy_du.run(
            "receive", self._run_accepted_numerical, inputs
        )  # type: ignore[return-value]

    def _select_estimates(self, inputs: BfwEstimateInput | None) -> BfwEstimateInput:
        if inputs is not None:
            return inputs
        if self._synthetic is not None:
            return self._synthetic
        # A cached external-input plan can later receive a standalone request.
        selected = build_synthetic_estimates(self.config, self.policy)
        resources = self.context.resources
        resource_key = getattr(self, "_runtime_resource_key", None)
        if resources is not None and isinstance(resource_key, str):
            record = next(
                value for value in resources.records if value.key == resource_key
            )
            resources.update(
                resource_key,
                byte_count=record.byte_count + resource_bytes(selected),
            )
        self._synthetic = selected
        return selected

    def _run_accepted_numerical(self, inputs: BfwEstimateInput | None) -> BfwCaseResult:
        selected = self._select_estimates(inputs)
        if (
            self.beamformer is None
            and self.context.device.type == "cuda"
            and active_optimization_backend() in ("graph", "auto")
        ):
            truth = selected.channel_truth or selected.buffers
            tree = {
                **{f"buffer.{i}": value for i, value in enumerate(selected.buffers)},
                **{f"truth.{i}": value for i, value in enumerate(truth)},
            }
            count = len(selected.buffers)

            def compute(values: dict[str, torch.Tensor]) -> BfwCaseResult:
                current = BfwEstimateInput(
                    tuple(values[f"buffer.{i}"] for i in range(count)),
                    tuple(values[f"truth.{i}"] for i in range(count)),
                )
                return self._compute(current)

            if self._graph_runner is None:
                self._graph_runner = CudaGraphRunner(
                    compute,
                    telemetry=self.telemetry,
                    warmup=active_graph_warmup(),
                    allow_fallback=False,
                    stream=self.context.stream,
                )
            return self._graph_runner(tree)
        return self._compute(selected)

    def _compute(self, selected: BfwEstimateInput) -> BfwCaseResult:
        _validate_estimates(self.config, selected)
        truth = selected.channel_truth or selected.buffers
        if len(truth) != len(self.config.estimate_buffers):
            raise ValueError("BFW channel-truth count does not match configuration")
        buffers = tuple(
            complex_fp16nv(
                value.to(self.policy.complex_dtype), self.config.fp16_algorithm
            )
            for value in selected.buffers
        )
        groups = []
        numerical_stage("stage.phy_du.bfw")
        for group in self.config.groups:
            output = self.workspace.tensor(f"weights.{group.group_index}")
            channels = complex_fp16nv(
                _group_channels(
                    group,
                    self.config,
                    buffers,
                    self.workspace.tensor(f"prg_indices.{group.group_index}"),
                    self.workspace.tensor(f"channels.{group.group_index}"),
                ),
                self.config.fp16_algorithm,
            )
            if (
                self.beamformer is not None
                and group.placement == "dl"
                and len(set(group.ue_indices[: group.layer_count])) > 1
            ):
                weights = self.beamformer(
                    channels.transpose(1, 2),
                    config=self.config,
                    group=group,
                )
                self._validate_beamformer_output(weights, channels, group)
                projected = complex_fp16nv(weights, self.config.fp16_algorithm)
                if not bool(torch.isfinite(projected).all()):
                    raise ValueError(
                        "beamformer output is non-finite after coefficient projection"
                    )
                layer_power = projected.abs().square().sum(dim=0)
                if not bool((layer_power > 0).all()):
                    raise ValueError(
                        "beamformer must preserve positive layer power after coefficient projection"
                    )
                output.copy_(projected)
            else:
                for prg in range(group.prb_group_count):
                    channel = channels[prg]
                    eye = torch.eye(
                        group.layer_count, dtype=channel.dtype, device=channel.device
                    )
                    gram = channel @ channel.conj().T + group.regularization * eye
                    # ``inv`` performs a host-side error check that is illegal
                    # during CUDA capture. Preparation validates the fixed matrix
                    # dimensions; the graph-safe expert variant retains the same
                    # factorization while keeping status on device.
                    inverse, _info = torch.linalg.inv_ex(gram, check_errors=False)
                    weights = channel.conj().T @ inverse
                    weights = _normalize(
                        weights, self.config.power_normalization_algorithm
                    )
                    output[:, :, prg] = complex_fp16nv(
                        weights, self.config.fp16_algorithm
                    )
            minimum = _minimum_sinr(
                group=group, config=self.config, truth=truth, weights=output
            )
            groups.append(BfwGroupResult(group, output, minimum))
        return BfwCaseResult(
            config=self.config,
            estimate_buffers=buffers,
            channel_truth=tuple(truth),
            groups=tuple(groups),
            rng_final_offset=self._stream.offset.clone(),
            result_generation=self.result_generation,
        )

    def _reset(self) -> None:
        if self._graph_runner is not None:
            self._graph_runner.reset()
        self._graph_runner = None
        self._synthetic = None


__all__ = [
    "BfwCasePlan",
    "BfwCaseResult",
    "BfwEstimateInput",
    "BfwGroupResult",
    "build_synthetic_estimates",
]
