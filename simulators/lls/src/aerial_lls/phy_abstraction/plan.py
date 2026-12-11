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

"""Fixed-shape, exact-key EESM prediction using the native plan lifecycle.

Inputs are post-equalizer linear SINR, with axes (transport, code block,
resource). Every resource contributes equally; beta is explicit preparation
data, not an implicit claim of channel calibration. Returned views are owned
by the plan and are overwritten on its next run.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from aerial_lls.runtime import (
    CudaGraphRunner,
    DeviceContext,
    ExecutionPolicy,
    GraphInputArena,
    PreparedPlan,
    RuntimeTelemetry,
)
from aerial_lls.runtime.numerical_policy import active_optimization_backend

from .tables import CurveBundle, CurveKey


@dataclass(frozen=True, slots=True)
class PhyAbstractionInputs:
    sinr_linear: torch.Tensor


@dataclass(frozen=True, slots=True)
class PhyAbstractionResult:
    effective_sinr: torch.Tensor
    cb_bler: torch.Tensor
    tb_bler: torch.Tensor
    supported: torch.Tensor


class PhyAbstractionPlan(PreparedPlan[PhyAbstractionInputs, PhyAbstractionResult]):
    def __init__(
        self,
        bundle: CurveBundle,
        *,
        keys: Sequence[Sequence[CurveKey]],
        beta_linear: Sequence[Sequence[float]],
        resource_count: int,
        policy: ExecutionPolicy,
        context: DeviceContext | None = None,
        telemetry: RuntimeTelemetry | None = None,
    ) -> None:
        if not isinstance(bundle, CurveBundle):
            raise TypeError(
                "runtime PHY plans require a CurveBundle, not AWGN-only data"
            )
        self.bundle = bundle
        self.keys = tuple(tuple(row) for row in keys)
        self.beta_linear = tuple(tuple(row) for row in beta_linear)
        if (
            not self.keys
            or not self.keys[0]
            or any(len(row) != len(self.keys[0]) for row in self.keys)
        ):
            raise ValueError(
                "keys must form a nonempty rectangular transport/code-block array"
            )
        if len(self.beta_linear) != len(self.keys) or any(
            len(b) != len(k) for b, k in zip(self.beta_linear, self.keys)
        ):
            raise ValueError("beta shape must match the prepared keys")
        if any(
            type(b) not in (int, float) or not math.isfinite(b) or b <= 0
            for row in self.beta_linear
            for b in row
        ):
            raise ValueError("linear beta must be finite and positive")
        if type(resource_count) is not int or resource_count <= 0:
            raise ValueError("resource count must be a positive built-in integer")
        self.shape = (len(self.keys), len(self.keys[0]), resource_count)
        self._runner = None
        super().__init__(policy, context=context, telemetry=telemetry)

    @property
    def graph_supported(self) -> bool:
        return self.context.device.type == "cuda"

    def _derive_curve_interpolation_rows(
        self, max_points: int
    ) -> tuple[
        list[list[list[float]]],
        list[list[list[float]]],
        list[list[bool]],
        list[list[float]],
        list[list[float]],
        list[list[list[int]]],
    ]:
        """Pad selected curves and collect measured support and interval limits."""
        (
            snr_rows,
            logit_bler_rows,
            presence_rows,
            minimum_snr_rows,
            maximum_snr_rows,
            maximum_interval_rows,
        ) = ([], [], [], [], [], [])
        for curve_keys in self.keys:
            (
                snr_row,
                logit_bler_row,
                presence_row,
                minimum_snr_row,
                maximum_snr_row,
                maximum_interval_row,
            ) = ([], [], [], [], [], [])
            for key in curve_keys:
                curve = self.bundle.curves.get(key)
                snr_points = list(curve.snr_db) if curve else [0.0, 1.0]
                logit_bler_points = (
                    [
                        math.log(probability) - math.log1p(-probability)
                        for probability in curve.bler
                    ]
                    if curve
                    else [0.0, 0.0]
                )
                minimum_snr_row.append(snr_points[0])
                maximum_snr_row.append(snr_points[-1])
                presence_row.append(curve is not None)
                if len(snr_points) == 1:
                    snr_points.append(snr_points[0] + 1.0)
                    logit_bler_points.append(logit_bler_points[0])
                maximum_interval_row.append([len(snr_points) - 2])
                snr_row.append(snr_points + [math.inf] * (max_points - len(snr_points)))
                logit_bler_row.append(
                    logit_bler_points
                    + [logit_bler_points[-1]] * (max_points - len(logit_bler_points))
                )
            snr_rows.append(snr_row)
            logit_bler_rows.append(logit_bler_row)
            presence_rows.append(presence_row)
            minimum_snr_rows.append(minimum_snr_row)
            maximum_snr_rows.append(maximum_snr_row)
            maximum_interval_rows.append(maximum_interval_row)
        return (
            snr_rows,
            logit_bler_rows,
            presence_rows,
            minimum_snr_rows,
            maximum_snr_rows,
            maximum_interval_rows,
        )

    def _prepare(self) -> None:
        b, c, r = self.shape
        dtype = self.policy.real_dtype
        reserve = self.workspace.reserve
        self._inputs = GraphInputArena(self.context, self.telemetry)
        self._input = self._inputs.reserve("sinr", self.shape, dtype)
        self._inputs.seal()
        # All tensors, including gather scratch and reductions, are reserved
        # before capture. Missing keys get inert constants, never substitutes.
        self._t = {}

        def buf(name, shape, kind=dtype):
            self._t[name] = reserve(name, shape, dtype=kind)
            return self._t[name]

        for name in (
            "minimum",
            "effective",
            "mean",
            "snr",
            "lo",
            "hi",
            "ylo",
            "yhi",
            "fraction",
            "cb",
            "tmp",
            "beta",
            "xmin",
            "xmax",
            "linear_min",
            "linear_max",
        ):
            buf(name, (b, c))
        for name in ("valid", "valid2", "present"):
            buf(name, (b, c), torch.bool)
        buf("tb", (b,))
        buf("supported", (b,), torch.bool)
        buf("work", self.shape)
        buf("finite", self.shape, torch.bool)
        buf("nonnegative", self.shape, torch.bool)
        max_points = max(
            2,
            max(
                (
                    len(self.bundle.curves[key].snr_db)
                    for row in self.keys
                    for key in row
                    if key in self.bundle.curves
                ),
                default=2,
            ),
        )
        for name in ("x", "y"):
            buf(name, (b, c, max_points))
        buf("below", (b, c, max_points), torch.bool)
        buf("below_int", (b, c, max_points), torch.int64)
        buf("index", (b, c, 1), torch.int64)
        buf("upper", (b, c, 1), torch.int64)
        buf("index_max", (b, c, 1), torch.int64)
        for name, value, kind in (
            ("zero", 0.0, dtype),
            ("infinity", math.inf, dtype),
            ("ten", 10.0, dtype),
            ("nan", math.nan, dtype),
            ("resources", float(r), dtype),
            ("one_index", 1, torch.int64),
            ("zero_index", 0, torch.int64),
        ):
            buf(name, (), kind).fill_(value)
        # Constants are copied once on the owner's stream during preparation.
        x, y, present, xmin, xmax, indices = self._derive_curve_interpolation_rows(
            max_points
        )
        for name, value in (
            ("x", x),
            ("y", y),
            ("present", present),
            ("xmin", xmin),
            ("xmax", xmax),
            ("index_max", indices),
            ("beta", self.beta_linear),
        ):
            target = self._t[name]
            target.copy_(torch.tensor(value, dtype=target.dtype, device=target.device))
        for name, bounds in (("linear_min", xmin), ("linear_max", xmax)):
            self._t[name].copy_(
                torch.tensor(
                    [[10 ** (db / 10.0) for db in row] for row in bounds],
                    dtype=dtype,
                    device=self.context.device,
                )
            )
        self._gather_views = {
            name: self._t[name].unsqueeze(-1) for name in ("lo", "hi", "ylo", "yhi")
        }
        self._snr_view = self._t["snr"].unsqueeze(-1)
        self._beta_view = self._t["beta"].unsqueeze(-1)
        self._minimum_view = self._t["minimum"].unsqueeze(-1)
        self._result = PhyAbstractionResult(
            effective_sinr=self._t["effective"],
            cb_bler=self._t["cb"],
            tb_bler=self._t["tb"],
            supported=self._t["supported"],
        )
        if self.graph_supported:
            self._runner = CudaGraphRunner(
                self._numerics,
                telemetry=self.telemetry,
                stream=self.context.stream,
                stable_inputs=True,
                allow_fallback=False,
            )

    def _numerics(self, values: torch.Tensor) -> PhyAbstractionResult:
        t = self._t
        # Min-shift log-mean-exp is algebraically the scalar EESM logsumexp,
        # and avoids underflow at large SINR without hot-path temporaries.
        torch.amin(values, dim=-1, out=t["minimum"])
        torch.sub(values, self._minimum_view, out=t["work"])
        t["work"].div_(self._beta_view).neg_().exp_()
        torch.sum(t["work"], dim=-1, out=t["mean"])
        t["mean"].div_(t["resources"])
        torch.log(t["mean"], out=t["effective"])
        t["effective"].mul_(t["beta"]).neg_().add_(t["minimum"])
        torch.log10(t["effective"], out=t["snr"])
        t["snr"].mul_(t["ten"])
        # isfinite has no out= overload; these comparisons also reject NaNs
        # and both infinities, with fixed-address boolean scratch.
        torch.lt(values, t["infinity"], out=t["finite"])
        torch.ge(values, t["zero"], out=t["nonnegative"])
        t["finite"].logical_and_(t["nonnegative"])
        torch.all(t["finite"], dim=-1, out=t["valid"])
        t["valid"].logical_and_(t["present"])
        # Compare in the input's linear units so log10 roundoff cannot reject
        # an exactly represented endpoint. This does not enlarge support.
        torch.ge(t["effective"], t["linear_min"], out=t["valid2"])
        t["valid"].logical_and_(t["valid2"])
        torch.le(t["effective"], t["linear_max"], out=t["valid2"])
        t["valid"].logical_and_(t["valid2"])
        torch.maximum(t["snr"], t["xmin"], out=t["snr"])
        torch.minimum(t["snr"], t["xmax"], out=t["snr"])
        torch.ge(self._snr_view, t["x"], out=t["below"])
        t["below_int"].copy_(t["below"])
        torch.sum(t["below_int"], dim=-1, keepdim=True, out=t["index"])
        t["index"].sub_(t["one_index"])
        torch.maximum(t["index"], t["zero_index"], out=t["index"])
        torch.minimum(t["index"], t["index_max"], out=t["index"])
        torch.add(t["index"], t["one_index"], out=t["upper"])
        for source, index, target in (
            ("x", "index", "lo"),
            ("x", "upper", "hi"),
            ("y", "index", "ylo"),
            ("y", "upper", "yhi"),
        ):
            torch.gather(t[source], -1, t[index], out=self._gather_views[target])
        torch.sub(t["snr"], t["lo"], out=t["fraction"])
        torch.sub(t["hi"], t["lo"], out=t["tmp"])
        t["fraction"].div_(t["tmp"])
        torch.sub(t["yhi"], t["ylo"], out=t["cb"])
        t["cb"].mul_(t["fraction"]).add_(t["ylo"])
        torch.sigmoid(t["cb"], out=t["cb"])
        torch.where(t["valid"], t["cb"], t["nan"], out=t["cb"])
        torch.all(t["valid"], dim=-1, out=t["supported"])
        torch.neg(t["cb"], out=t["tmp"])
        t["tmp"].log1p_()
        torch.sum(t["tmp"], dim=-1, out=t["tb"])
        t["tb"].expm1_().neg_()
        return self._result

    def _run(self, inputs: PhyAbstractionInputs) -> PhyAbstractionResult:
        values = inputs.sinr_linear
        if values.requires_grad or not values.is_contiguous():
            raise ValueError("prediction requires contiguous inference-only tensors")
        self._input.load(values)
        stable = self._input.stage()
        backend = active_optimization_backend()
        if self.graph_supported and backend in ("graph", "auto"):
            return self._runner(stable)
        return self._numerics(stable)

    def _reset(self) -> None:
        if self._runner is not None:
            self._runner.reset()
        self._runner = None
        # TensorArena releases its own references in the base reset; release
        # our views and GraphInputArena too, including partial preparation.
        for name in (
            "_inputs",
            "_input",
            "_t",
            "_gather_views",
            "_snr_view",
            "_beta_view",
            "_minimum_view",
            "_result",
        ):
            self.__dict__.pop(name, None)
