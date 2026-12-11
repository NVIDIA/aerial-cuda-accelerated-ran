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

"""Typed accepted-execution contracts for SRS workflows."""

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

from .config import SrsCaseConfig
from .workflow import SrsCasePlan, SrsCaseResult, SrsSlotInput


@dataclass(frozen=True, slots=True)
class SrsRequest:
    config: SrsCaseConfig
    entities: tuple[EntityIds, ...] = ()


@dataclass(frozen=True, slots=True)
class PreparedSrsExecution:
    request: SrsRequest
    signature: PlanSignature
    plan: PreparedPlan[None, SrsCaseResult]
    stage_hook: Callable[[str], None] | None = None


@dataclass(frozen=True, slots=True)
class AcceptedSrsExecution:
    request: SrsRequest
    signature: PlanSignature
    accepted: SrsCaseResult
    trace_bindings: Mapping[str, torch.Tensor]
    lease: object
    completion: CompletionToken | None = None
    storage: ResultStorageDescriptor | None = None


class AcceptedSrsWorkflowAdapter:
    def __init__(
        self,
        runtime: DeviceRuntime,
        config: SrsCaseConfig,
        *,
        stage_hook: Callable[[str], None] | None = None,
    ) -> None:
        self.runtime = runtime
        self.config = config
        self.stage_hook = stage_hook
        self.signature = PlanSignature.create(
            "srs.accepted-single", config, runtime.policy
        )

    def _create_plan(
        self, context: DeviceContext, telemetry: RuntimeTelemetry
    ) -> SrsCasePlan:
        return SrsCasePlan(
            self.config,
            self.runtime.policy,
            context=context,
            telemetry=telemetry,
        )

    def prepare(self, request: SrsRequest | None = None) -> PreparedSrsExecution:
        resolved = request or SrsRequest(self.config)
        if resolved.config != self.config:
            raise ValueError("SRS request does not match adapter configuration")
        plan = self.runtime.plan_cache.resolve(self.signature, self._create_plan)
        plan.prepare()
        return PreparedSrsExecution(
            request=resolved,
            signature=self.signature,
            plan=plan,
            stage_hook=self.stage_hook,
        )

    @staticmethod
    def apply(prepared: PreparedSrsExecution) -> SrsCaseResult:
        with numerical_stage_capture(prepared.stage_hook):
            return prepared.plan.run(None)

    @staticmethod
    def assemble(
        prepared: PreparedSrsExecution, accepted: SrsCaseResult
    ) -> AcceptedSrsExecution:
        bindings = MappingProxyType(
            {
                "radio_link.clean_receive": accepted.clean_receive,
                "radio_link.noise": accepted.noise,
                "radio_link.raw_receive": accepted.raw_receive,
                "rng.final_offset": accepted.rng_final_offset,
            }
        )
        return AcceptedSrsExecution(
            request=prepared.request,
            signature=prepared.signature,
            accepted=accepted,
            trace_bindings=bindings,
            lease=prepared.plan.lease_result(),
        )

    def run(self, request: SrsRequest | None = None) -> AcceptedSrsExecution:
        prepared = self.prepare(request)
        return self.assemble(prepared, self.apply(prepared))


__all__ = [
    "AcceptedSrsExecution",
    "AcceptedSrsWorkflowAdapter",
    "PreparedSrsExecution",
    "SrsRequest",
    "SrsSlotInput",
]
