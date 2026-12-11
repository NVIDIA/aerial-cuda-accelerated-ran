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

"""Typed accepted-execution contracts for PDSCH workflows."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Callable, Mapping

import torch

from aerial_lls.runtime import (
    CompletionToken,
    DeviceContext,
    DeviceRuntime,
    PlanSignature,
    PreparedPlan,
    ResultStorageDescriptor,
    RuntimeTelemetry,
    numerical_stage_capture,
)

from .config import PdschCaseConfig, resolve_case
from .workflow import PdschCasePlan, PdschCaseResult


@dataclass(frozen=True, slots=True)
class PdschRequest:
    config: PdschCaseConfig
    capture_artifacts: bool = False
    enable_ue_rx: bool = True

    @property
    def case_id(self) -> int:
        return self.config.case_id

    @classmethod
    def from_case_id(cls, case_id: int, **options) -> "PdschRequest":
        if "output_root" in options:
            options["capture_artifacts"] = options.pop("output_root") is not None
        return cls(resolve_case(case_id), **options)


@dataclass(frozen=True, slots=True)
class PreparedPdschExecution:
    request: PdschRequest
    signature: PlanSignature
    plan: PreparedPlan[None, PdschCaseResult]
    stage_hook: Callable[[str], None] | None = None


@dataclass(frozen=True, slots=True)
class AcceptedPdschExecution:
    request: PdschRequest
    signature: PlanSignature
    accepted: PdschCaseResult
    trace_bindings: Mapping[str, torch.Tensor]
    lease: object
    completion: CompletionToken | None = None
    storage: ResultStorageDescriptor | None = None


class AcceptedPdschWorkflowAdapter:
    def __init__(
        self,
        runtime: DeviceRuntime,
        request: PdschRequest,
        *,
        stage_hook: Callable[[str], None] | None = None,
    ) -> None:
        self.runtime = runtime
        self.request = request
        self.stage_hook = stage_hook
        self.signature = PlanSignature.create(
            "pdsch.accepted-case", request, runtime.policy
        )

    def _create_plan(
        self, context: DeviceContext, telemetry: RuntimeTelemetry
    ) -> PdschCasePlan:
        return PdschCasePlan(
            self.request.config,
            self.runtime.policy,
            capture_artifacts=self.request.capture_artifacts,
            enable_ue_rx=self.request.enable_ue_rx,
            context=context,
            telemetry=telemetry,
        )

    def prepare(self, request: PdschRequest | None = None) -> PreparedPdschExecution:
        resolved = request or self.request
        if resolved != self.request:
            raise ValueError("PDSCH request does not match adapter configuration")
        plan = self.runtime.plan_cache.resolve(self.signature, self._create_plan)
        plan.prepare()
        return PreparedPdschExecution(
            request=resolved,
            signature=self.signature,
            plan=plan,
            stage_hook=self.stage_hook,
        )

    @staticmethod
    def apply(prepared: PreparedPdschExecution) -> PdschCaseResult:
        with numerical_stage_capture(prepared.stage_hook):
            return prepared.plan.run(None)

    @staticmethod
    def assemble(
        prepared: PreparedPdschExecution, accepted: PdschCaseResult
    ) -> AcceptedPdschExecution:
        bindings = MappingProxyType({"du.resource_grid": accepted.resource_grid})
        return AcceptedPdschExecution(
            request=prepared.request,
            signature=prepared.signature,
            accepted=accepted,
            trace_bindings=bindings,
            lease=prepared.plan.lease_result(),
        )

    def run(self, request: PdschRequest | None = None) -> AcceptedPdschExecution:
        prepared = self.prepare(request)
        return self.assemble(prepared, self.apply(prepared))


__all__ = [
    "AcceptedPdschExecution",
    "AcceptedPdschWorkflowAdapter",
    "PdschRequest",
    "PreparedPdschExecution",
]
