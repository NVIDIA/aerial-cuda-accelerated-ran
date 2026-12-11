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

"""Typed accepted-execution contracts for PRACH workflows."""

from __future__ import annotations

from dataclasses import dataclass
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

from .config import PrachCaseConfig
from .workflow import PrachCasePlan, PrachCaseResult


@dataclass(frozen=True, slots=True)
class PrachRequest:
    config: PrachCaseConfig
    entities: tuple[EntityIds, ...] = ()


@dataclass(frozen=True, slots=True)
class PreparedPrachExecution:
    request: PrachRequest
    signature: PlanSignature
    plan: PreparedPlan[None, PrachCaseResult]
    stage_hook: Callable[[str], None] | None = None


@dataclass(frozen=True, slots=True)
class AcceptedPrachExecution:
    request: PrachRequest
    signature: PlanSignature
    accepted: PrachCaseResult
    trace_bindings: Mapping[str, torch.Tensor]
    lease: object
    completion: CompletionToken | None = None
    storage: ResultStorageDescriptor | None = None


class AcceptedPrachWorkflowAdapter:
    def __init__(
        self,
        runtime: DeviceRuntime,
        config: PrachCaseConfig,
        *,
        stage_hook: Callable[[str], None] | None = None,
    ) -> None:
        self.runtime = runtime
        self.config = config
        self.signature = PlanSignature.create(
            "prach.accepted-single", config, runtime.policy
        )
        self.stage_hook = stage_hook

    def _create_plan(
        self, context: DeviceContext, telemetry: RuntimeTelemetry
    ) -> PrachCasePlan:
        return PrachCasePlan(
            self.config,
            self.runtime.policy,
            context=context,
            telemetry=telemetry,
        )

    def prepare(self, request: PrachRequest | None = None) -> PreparedPrachExecution:
        resolved = request or PrachRequest(self.config)
        if resolved.config != self.config:
            raise ValueError("PRACH request does not match adapter configuration")
        plan = self.runtime.plan_cache.resolve(self.signature, self._create_plan)
        plan.prepare()
        return PreparedPrachExecution(
            request=resolved,
            signature=self.signature,
            plan=plan,
            stage_hook=self.stage_hook,
        )

    @staticmethod
    def apply(prepared: PreparedPrachExecution) -> PrachCaseResult:
        with numerical_stage_capture(prepared.stage_hook):
            return prepared.plan.run(None)

    @staticmethod
    def assemble(
        prepared: PreparedPrachExecution, accepted: PrachCaseResult
    ) -> AcceptedPrachExecution:
        bindings = MappingProxyType(
            {
                "radio_link.clean_receive_samples": accepted.clean_receive_samples,
                "radio_link.noise_samples": accepted.noise_samples,
                "radio_link.raw_receive_samples": accepted.raw_receive_samples,
                "rng.final_offset": accepted.rng_final_offset,
            }
        )
        return AcceptedPrachExecution(
            request=prepared.request,
            signature=prepared.signature,
            accepted=accepted,
            trace_bindings=bindings,
            lease=prepared.plan.lease_result(),
        )

    def run(self, request: PrachRequest | None = None) -> AcceptedPrachExecution:
        prepared = self.prepare(request)
        return self.assemble(prepared, self.apply(prepared))


__all__ = [
    "AcceptedPrachExecution",
    "AcceptedPrachWorkflowAdapter",
    "PrachRequest",
    "PreparedPrachExecution",
]
