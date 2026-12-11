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

"""Typed accepted-execution contracts for PUCCH workflows."""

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

from .config import PucchCaseConfig
from .workflow import PucchCasePlan, PucchCaseResult


@dataclass(frozen=True, slots=True)
class PucchRequest:
    config: PucchCaseConfig
    entities: tuple[EntityIds, ...] = ()


@dataclass(frozen=True, slots=True)
class PreparedPucchExecution:
    request: PucchRequest
    signature: PlanSignature
    plan: PreparedPlan[None, PucchCaseResult]
    stage_hook: Callable[[str], None] | None = None


@dataclass(frozen=True, slots=True)
class AcceptedPucchExecution:
    request: PucchRequest
    signature: PlanSignature
    accepted: PucchCaseResult
    trace_bindings: Mapping[str, torch.Tensor]
    lease: object
    completion: CompletionToken | None = None
    storage: ResultStorageDescriptor | None = None


class AcceptedPucchWorkflowAdapter:
    def __init__(
        self,
        runtime: DeviceRuntime,
        config: PucchCaseConfig,
        *,
        stage_hook: Callable[[str], None] | None = None,
    ) -> None:
        self.runtime = runtime
        self.config = config
        self.stage_hook = stage_hook
        self.signature = PlanSignature.create(
            "pucch.accepted-single", config, runtime.policy
        )

    def _create_plan(
        self, context: DeviceContext, telemetry: RuntimeTelemetry
    ) -> PucchCasePlan:
        return PucchCasePlan(
            self.config,
            self.runtime.policy,
            context=context,
            telemetry=telemetry,
        )

    def prepare(self, request: PucchRequest | None = None) -> PreparedPucchExecution:
        resolved = request or PucchRequest(self.config)
        if resolved.config != self.config:
            raise ValueError("PUCCH request does not match adapter configuration")
        plan = self.runtime.plan_cache.resolve(self.signature, self._create_plan)
        plan.prepare()
        return PreparedPucchExecution(
            request=resolved,
            signature=self.signature,
            plan=plan,
            stage_hook=self.stage_hook,
        )

    @staticmethod
    def apply(prepared: PreparedPucchExecution) -> PucchCaseResult:
        with numerical_stage_capture(prepared.stage_hook):
            return prepared.plan.run(None)

    @staticmethod
    def assemble(
        prepared: PreparedPucchExecution, accepted: PucchCaseResult
    ) -> AcceptedPucchExecution:
        bindings = MappingProxyType(
            {
                "radio_link.clean_receive": accepted.clean_receive,
                "radio_link.noise": accepted.noise,
                "radio_link.raw_receive": accepted.raw_receive,
                "rng.final_offset": accepted.rng_final_offset,
            }
        )
        return AcceptedPucchExecution(
            request=prepared.request,
            signature=prepared.signature,
            accepted=accepted,
            trace_bindings=bindings,
            lease=prepared.plan.lease_result(),
        )

    def run(self, request: PucchRequest | None = None) -> AcceptedPucchExecution:
        prepared = self.prepare(request)
        return self.assemble(prepared, self.apply(prepared))


__all__ = [
    "AcceptedPucchExecution",
    "AcceptedPucchWorkflowAdapter",
    "PreparedPucchExecution",
    "PucchRequest",
]
