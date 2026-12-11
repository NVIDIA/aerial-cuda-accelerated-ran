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

"""Typed accepted-execution contract for SSB workflows."""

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

from .config import SsbCaseConfig, resolve_case
from .workflow import SsbCasePlan, SsbCaseResult


@dataclass(frozen=True, slots=True)
class SsbRequest:
    config: SsbCaseConfig
    capture_artifacts: bool = False
    enable_ue_rx: bool = True

    @property
    def case_id(self) -> int:
        return self.config.case_id

    @classmethod
    def from_case_id(cls, case_id: int, **options) -> "SsbRequest":
        if "output_root" in options:
            options["capture_artifacts"] = options.pop("output_root") is not None
        return cls(resolve_case(case_id), **options)


@dataclass(frozen=True, slots=True)
class PreparedSsbExecution:
    request: SsbRequest
    signature: PlanSignature
    plan: PreparedPlan[None, SsbCaseResult]
    stage_hook: Callable[[str], None] | None = None


@dataclass(frozen=True, slots=True)
class AcceptedSsbExecution:
    request: SsbRequest
    signature: PlanSignature
    accepted: SsbCaseResult
    trace_bindings: Mapping[str, torch.Tensor]
    lease: object
    completion: CompletionToken | None = None
    storage: ResultStorageDescriptor | None = None


class AcceptedSsbWorkflowAdapter:
    def __init__(
        self,
        runtime: DeviceRuntime,
        request: SsbRequest,
        *,
        stage_hook: Callable[[str], None] | None = None,
    ) -> None:
        self.runtime = runtime
        self.request = request
        self.stage_hook = stage_hook
        self.signature = PlanSignature.create(
            "ssb.accepted-case", request, runtime.policy
        )

    def _create_plan(
        self, context: DeviceContext, telemetry: RuntimeTelemetry
    ) -> SsbCasePlan:
        return SsbCasePlan(
            self.request.config,
            self.runtime.policy,
            capture_artifacts=self.request.capture_artifacts,
            enable_ue_rx=self.request.enable_ue_rx,
            context=context,
            telemetry=telemetry,
        )

    def prepare(self, request: SsbRequest | None = None) -> PreparedSsbExecution:
        resolved = request or self.request
        if resolved != self.request:
            raise ValueError("SSB request does not match adapter configuration")
        plan = self.runtime.plan_cache.resolve(self.signature, self._create_plan)
        plan.prepare()
        return PreparedSsbExecution(
            request=resolved,
            signature=self.signature,
            plan=plan,
            stage_hook=self.stage_hook,
        )

    @staticmethod
    def apply(prepared: PreparedSsbExecution) -> SsbCaseResult:
        with numerical_stage_capture(prepared.stage_hook):
            return prepared.plan.run(None)

    @staticmethod
    def assemble(
        prepared: PreparedSsbExecution, accepted: SsbCaseResult
    ) -> AcceptedSsbExecution:
        bindings = MappingProxyType(
            {
                "du.resource_grid": accepted.resource_grid,
                "du.frame_grid": accepted.frame_grid,
            }
        )
        return AcceptedSsbExecution(
            request=prepared.request,
            signature=prepared.signature,
            accepted=accepted,
            trace_bindings=bindings,
            lease=prepared.plan.lease_result(),
        )

    def run(self, request: SsbRequest | None = None) -> AcceptedSsbExecution:
        prepared = self.prepare(request)
        return self.assemble(prepared, self.apply(prepared))


__all__ = [
    "AcceptedSsbExecution",
    "AcceptedSsbWorkflowAdapter",
    "PreparedSsbExecution",
    "SsbRequest",
]
