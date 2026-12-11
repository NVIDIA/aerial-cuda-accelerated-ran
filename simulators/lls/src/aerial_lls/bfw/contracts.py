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

"""Typed accepted-execution contracts for BFW workflows."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from types import MappingProxyType
from typing import Callable, Mapping

import torch

from aerial_lls.runtime import (
    CompletionToken,
    DeviceContext,
    DeviceRuntime,
    EntityIds,
    PlanSignature,
    PreparedPlan,
    ResultStorageDescriptor,
    RuntimeTelemetry,
    numerical_stage_capture,
)

from .config import BfwCaseConfig
from .workflow import BfwCasePlan, BfwCaseResult, BfwEstimateInput


@dataclass(frozen=True, slots=True)
class BfwRequest:
    config: BfwCaseConfig
    estimates: BfwEstimateInput | None = None
    entities: tuple[EntityIds, ...] = ()


@dataclass(frozen=True, slots=True)
class PreparedBfwExecution:
    request: BfwRequest
    signature: PlanSignature
    plan: PreparedPlan[BfwEstimateInput | None, BfwCaseResult]
    stage_hook: Callable[[str], None] | None = None


@dataclass(frozen=True, slots=True)
class AcceptedBfwExecution:
    request: BfwRequest
    signature: PlanSignature
    accepted: BfwCaseResult
    trace_bindings: Mapping[str, torch.Tensor]
    lease: object
    completion: CompletionToken | None = None
    storage: ResultStorageDescriptor | None = None


class AcceptedBfwWorkflowAdapter:
    def __init__(
        self,
        runtime: DeviceRuntime,
        config: BfwCaseConfig,
        *,
        stage_hook: Callable[[str], None] | None = None,
    ) -> None:
        self.runtime = runtime
        self.config = config
        self.stage_hook = stage_hook
        self.signature = PlanSignature.create("bfw.accepted", config, runtime.policy)

    def _create_plan(
        self,
        context: DeviceContext,
        telemetry: RuntimeTelemetry,
        *,
        external_estimates: bool = False,
    ) -> BfwCasePlan:
        return BfwCasePlan(
            self.config,
            self.runtime.policy,
            context=context,
            telemetry=telemetry,
            external_estimates=external_estimates,
        )

    def prepare(self, request: BfwRequest | None = None) -> PreparedBfwExecution:
        resolved = request or BfwRequest(self.config)
        if resolved.config != self.config:
            raise ValueError("BFW request does not match adapter configuration")
        plan = self.runtime.plan_cache.resolve(
            self.signature,
            partial(
                self._create_plan, external_estimates=resolved.estimates is not None
            ),
        )
        plan.prepare()
        return PreparedBfwExecution(
            request=resolved,
            signature=self.signature,
            plan=plan,
            stage_hook=self.stage_hook,
        )

    @staticmethod
    def apply(prepared: PreparedBfwExecution) -> BfwCaseResult:
        with numerical_stage_capture(prepared.stage_hook):
            return prepared.plan.run(prepared.request.estimates)

    @staticmethod
    def assemble(
        prepared: PreparedBfwExecution, accepted: BfwCaseResult
    ) -> AcceptedBfwExecution:
        bindings = {
            f"bfw.{group.config.placement}.{group.config.coefficient_buffer_index}": group.weights
            for group in accepted.groups
        }
        bindings["rng.final_offset"] = accepted.rng_final_offset
        return AcceptedBfwExecution(
            request=prepared.request,
            signature=prepared.signature,
            accepted=accepted,
            trace_bindings=MappingProxyType(bindings),
            lease=prepared.plan.lease_result(),
        )

    def run(self, request: BfwRequest | None = None) -> AcceptedBfwExecution:
        prepared = self.prepare(request)
        return self.assemble(prepared, self.apply(prepared))


__all__ = [
    "AcceptedBfwExecution",
    "AcceptedBfwWorkflowAdapter",
    "BfwRequest",
    "PreparedBfwExecution",
]
