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

"""Channel-neutral, synchronization-explicit result analysis views."""

from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
from types import MappingProxyType
from typing import Callable, ClassVar, Mapping, Sequence

import torch

from aerial_lls.runtime import BatchLayout, BatchSpec, SweepResult

Scalar = int | float | bool


@dataclass(frozen=True, slots=True)
class MetricView:
    """A scalar metric that remains on its producing device when possible."""

    name: str
    value: torch.Tensor | Scalar
    schema: ClassVar[str] = "lls.metric-view.v1"

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("metric name must not be empty")
        if isinstance(self.value, torch.Tensor) and self.value.numel() != 1:
            raise ValueError("MetricView requires a scalar tensor")
        if not isinstance(self.value, (torch.Tensor, int, float, bool)):
            raise TypeError("metric value must be a scalar or scalar tensor")

    @property
    def device(self) -> torch.device | None:
        return self.value.device if isinstance(self.value, torch.Tensor) else None

    @property
    def device_resident(self) -> bool:
        return isinstance(self.value, torch.Tensor)

    def materialize(self) -> Scalar:
        """Explicitly synchronize a tensor metric and return a Python scalar."""

        if isinstance(self.value, torch.Tensor):
            return self.value.detach().item()
        return self.value


@dataclass(frozen=True, slots=True)
class TensorView:
    """A zero-copy named view over one runtime tensor."""

    name: str
    tensor: torch.Tensor
    schema: ClassVar[str] = "lls.tensor-view.v1"

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("tensor-view name must not be empty")
        if not isinstance(self.tensor, torch.Tensor):
            raise TypeError("TensorView requires a torch.Tensor")

    @property
    def device(self) -> torch.device:
        return self.tensor.device

    @property
    def shape(self) -> torch.Size:
        return self.tensor.shape

    @property
    def dtype(self) -> torch.dtype:
        return self.tensor.dtype

    def materialize(
        self,
        *,
        device: torch.device | str = "cpu",
        copy: bool = True,
    ) -> torch.Tensor:
        """Explicitly transfer/copy the tensor at the analysis boundary."""

        value = self.tensor.detach().to(device=device)
        return value.clone() if copy else value


@dataclass(frozen=True, slots=True)
class ErrorRateView:
    """Device-preserving error count and rate view."""

    name: str
    errors: MetricView
    total: MetricView
    rate: MetricView


@dataclass(frozen=True, slots=True)
class EvmView:
    """RMS EVM and its device-resident numerator/denominator."""

    rms: MetricView
    error_power: MetricView
    reference_power: MetricView


@dataclass(frozen=True, slots=True)
class ResultAnalysis:
    """Uniform read-only analysis over any accepted channel result."""

    channel: str
    schema: ClassVar[str] = "lls.result-analysis.v1"
    metrics: tuple[MetricView, ...] = ()
    received_iq: tuple[TensorView, ...] = ()
    channel_estimates: tuple[TensorView, ...] = ()
    channel_truth: tuple[TensorView, ...] = ()
    tensors: tuple[TensorView, ...] = ()

    def __post_init__(self) -> None:
        names = tuple(value.name for value in self.metrics)
        if len(names) != len(set(names)):
            raise ValueError("analysis metric names must be unique")

    @property
    def metric_map(self) -> Mapping[str, MetricView]:
        return MappingProxyType({value.name: value for value in self.metrics})

    def metric(self, name: str) -> MetricView:
        try:
            return self.metric_map[name]
        except KeyError as error:
            matches = tuple(
                value for value in self.metrics if value.name.rsplit(".", 1)[-1] == name
            )
            if len(matches) == 1:
                return matches[0]
            if len(matches) > 1:
                raise KeyError(
                    f"analysis metric {name!r} is ambiguous; use its full path"
                ) from error
            raise KeyError(f"analysis has no metric {name!r}") from error

    def error_rate(
        self,
        *,
        errors: str,
        total: str,
        name: str,
    ) -> ErrorRateView:
        error_metric = self.metric(errors)
        total_metric = self.metric(total)
        if not (
            isinstance(error_metric.value, torch.Tensor)
            and isinstance(total_metric.value, torch.Tensor)
        ):
            denominator = float(total_metric.materialize())
            rate: torch.Tensor | Scalar = (
                float(error_metric.materialize()) / denominator if denominator else 0.0
            )
        else:
            dtype = (
                error_metric.value.dtype
                if error_metric.value.is_floating_point()
                else torch.float64
            )
            denominator = total_metric.value.to(dtype)
            numerator = error_metric.value.to(dtype)
            rate = torch.where(
                denominator != 0,
                numerator / denominator,
                torch.zeros_like(denominator),
            )
        return ErrorRateView(
            name=name,
            errors=error_metric,
            total=total_metric,
            rate=MetricView(name, rate),
        )


@dataclass(frozen=True, slots=True)
class SweepAnalysis:
    """Serial-order-preserving analysis for a named parameter sweep."""

    results: SweepResult[ResultAnalysis]
    schema: ClassVar[str] = "lls.sweep-analysis.v1"

    @property
    def layout(self) -> BatchLayout:
        return self.results.layout

    def metric(self, name: str) -> tuple[MetricView, ...]:
        return tuple(value.metric(name) for value in self.results.values)


_METRIC_NAMES = frozenset(
    {
        "bit_errors",
        "block_error",
        "cber",
        "cfo_error_hz",
        "channel_estimation_nmse_db",
        "code_block_errors",
        "code_blocks",
        "csi1_ber",
        "csi1_bit_errors",
        "csi1_bits",
        "csi2_ber",
        "csi2_bit_errors",
        "csi2_bits",
        "detected",
        "detection_error_count",
        "error_rate",
        "errors",
        "false_count",
        "false_detection_rate",
        "miss_count",
        "miss_detection_rate",
        "post_eq_sinr_error_db",
        "sinr_error_db",
        "sinr_rmse_db",
        "tber",
        "timing_error_microseconds",
        "timing_rmse_seconds",
        "total",
        "total_count",
        "transport_block_errors",
        "transport_block_error",
        "transport_blocks",
        "uci_errors",
    }
)

_IQ_NAMES = frozenset(
    {
        "raw_receive",
        "raw_receive_grid",
        "raw_receive_samples",
        "raw_prach_grid",
        "raw_prach_receive",
        "raw_prach_receive_grid",
        "detector_input",
        "grid_rx_dl",
        "grid_rx_ul",
        "ue_rx_input",
    }
)

_TRUTH_NAMES = frozenset({"channel_matrix", "channel_matrices", "channel_truth"})
_ESTIMATE_NAMES = frozenset(
    {
        "estimate",
        "estimate_buffers",
        "channel_estimate",
        "channel_estimates",
        "hest",
        "Hest",
    }
)
_SAFE_DERIVED_METRICS = (
    "error_rate",
    "false_detection_rate",
    "miss_detection_rate",
)


def _children(value: object) -> tuple[tuple[str, object], ...]:
    if isinstance(value, (tuple, list)):
        return tuple((str(index), item) for index, item in enumerate(value))
    if is_dataclass(value) and not isinstance(value, type):
        return tuple((item.name, getattr(value, item.name)) for item in fields(value))
    attributes = getattr(value, "__dict__", None)
    if isinstance(attributes, dict):
        return tuple((str(name), child) for name, child in attributes.items())
    return ()


def _index_result_tensor_views(
    path: str,
    current: torch.Tensor,
    add_tensor: Callable[[dict[int, TensorView], str, torch.Tensor], None],
    tensors: dict[int, TensorView],
    metrics: dict[str, MetricView],
    iq: dict[int, TensorView],
    truth: dict[int, TensorView],
    estimates: dict[int, TensorView],
) -> None:
    """Index one tensor into metric, IQ, channel and complete result views."""
    name = path.rsplit(".", 1)[-1]
    path_names = frozenset(path.split("."))
    add_tensor(tensors, path, current)
    if current.numel() == 1 and name in _METRIC_NAMES:
        metrics.setdefault(path, MetricView(path, current))
    if name in _IQ_NAMES:
        add_tensor(iq, path, current)
    if name in {"regular_grid", "prach_grid", "time_waveform"} and (
        ".rx_inputs." in path or ".ru_aggregate." in path
    ):
        add_tensor(iq, path, current)
    if path_names & _TRUTH_NAMES:
        add_tensor(truth, path, current)
    if path_names & _ESTIMATE_NAMES:
        add_tensor(estimates, path, current)


def _collect_result_property_metrics(
    current: object, path: str, metrics: dict[str, MetricView]
) -> None:
    """Collect scalar values from the existing safe derived metric properties."""
    for name in _SAFE_DERIVED_METRICS:
        descriptor = getattr(type(current), name, None)
        if not isinstance(descriptor, property):
            continue
        metric_value = getattr(current, name)
        if isinstance(metric_value, torch.Tensor) and metric_value.numel() == 1:
            metric_path = f"{path}.{name}" if path else name
            metrics.setdefault(metric_path, MetricView(metric_path, metric_value))
        elif isinstance(metric_value, (int, float, bool)):
            metric_path = f"{path}.{name}" if path else name
            metrics.setdefault(metric_path, MetricView(metric_path, metric_value))


def analyze_result(value: object, *, channel: str = "") -> ResultAnalysis:
    """Project known runtime products without synchronization or allocation."""

    accepted = getattr(value, "accepted", value)
    metrics: dict[str, MetricView] = {}
    iq: dict[int, TensorView] = {}
    estimates: dict[int, TensorView] = {}
    truth: dict[int, TensorView] = {}
    tensors: dict[int, TensorView] = {}
    visited: set[int] = set()

    def add_tensor(
        target: dict[int, TensorView], path: str, tensor: torch.Tensor
    ) -> None:
        target.setdefault(id(tensor), TensorView(path, tensor))

    def visit(current: object, path: str, depth: int) -> None:
        if current is None or depth > 7:
            return
        if isinstance(current, torch.Tensor):
            _index_result_tensor_views(
                path=path,
                current=current,
                add_tensor=add_tensor,
                tensors=tensors,
                metrics=metrics,
                iq=iq,
                truth=truth,
                estimates=estimates,
            )
            return
        if isinstance(current, (str, bytes, Mapping)):
            return
        identity = id(current)
        if identity in visited:
            return
        visited.add(identity)
        leaf_name = path.rsplit(".", 1)[-1]
        if leaf_name in _METRIC_NAMES and isinstance(current, (int, float, bool)):
            metrics.setdefault(path, MetricView(path, current))
            return
        _collect_result_property_metrics(current, path, metrics)
        for name, child in _children(current):
            child_path = f"{path}.{name}" if path else name
            visit(child, child_path, depth + 1)

    visit(accepted, "result", 0)
    return ResultAnalysis(
        channel=channel,
        metrics=tuple(metrics.values()),
        received_iq=tuple(iq.values()),
        channel_estimates=tuple(estimates.values()),
        channel_truth=tuple(truth.values()),
        tensors=tuple(tensors.values()),
    )


def analyze_snr_sweep(
    points: Sequence[object],
    *,
    channel: str,
) -> SweepAnalysis:
    """Create the common sweep contract from ordered performance points."""

    offsets = tuple(float(getattr(point, "snr_offset_db")) for point in points)
    layout = BatchLayout.expand(BatchSpec.from_mapping({"snr_offset_db": offsets}))
    values = tuple(analyze_result(point, channel=channel) for point in points)
    return SweepAnalysis(SweepResult(layout, values))


def evm(reference: torch.Tensor, observed: torch.Tensor) -> EvmView:
    """Compute RMS EVM on the input device without materializing a scalar."""

    if not isinstance(reference, torch.Tensor) or not isinstance(
        observed, torch.Tensor
    ):
        raise TypeError("EVM inputs must be torch tensors")
    if reference.shape != observed.shape:
        raise ValueError("EVM inputs must have the same shape")
    if reference.device != observed.device:
        raise ValueError("EVM inputs must be on the same device")
    error_power = torch.sum(torch.abs(observed - reference).square())
    reference_power = torch.sum(torch.abs(reference).square())
    rms = torch.where(
        reference_power != 0,
        torch.sqrt(error_power / reference_power),
        torch.full_like(reference_power, torch.nan),
    )
    return EvmView(
        MetricView("evm_rms", rms),
        MetricView("evm_error_power", error_power),
        MetricView("evm_reference_power", reference_power),
    )


__all__ = [
    "ErrorRateView",
    "EvmView",
    "MetricView",
    "ResultAnalysis",
    "SweepAnalysis",
    "TensorView",
    "analyze_result",
    "analyze_snr_sweep",
    "evm",
]
