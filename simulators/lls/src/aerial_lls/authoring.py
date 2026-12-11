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

"""Detailed Resolve/Block-1 authoring and immutable configuration surface.

Ordinary scenario authors should import the curated objects from :mod:`aerial_lls`.
This module exposes the lower-level resolution contracts used by advanced
configuration and orchestration code.
"""

from aerial_lls.runtime import (
    AuthoredSourceKind,
    AuthoredTestCase,
    Block1Resolver,
    ExecutionPolicy,
    NamedResolutionRule,
    ObservationKind,
    ObservationSpec,
    PerformanceExecutionPoint,
    PredefinedResolveRequest,
    ResolvedRunSpec,
    ResolvedTestCase,
    ResolvedWorkload,
    ResolveResult,
    TestCaseIdentity,
    TestCaseSelectionCommand,
    TestCaseState,
    TestConfiguration,
    TestWorkloadCase,
    TypedResolveRequest,
    WorkflowPolicy,
    YamlResolveRequest,
)
from aerial_lls.sim.runsim.configuration import (
    RunSimApplicationConfiguration,
    resolve_runsim_workload,
)
from aerial_lls.sim.scenario import Scenario
from aerial_lls.sim.session.scenario_execution import (
    ScenarioBlock1Resolver,
    resolve_predefined_scenario,
    resolve_scenario_configuration,
    resolve_scenario_request,
    resolve_scenario_yaml,
)
from aerial_lls.sim.topology.model import (
    ResolvedScenario,
    ScenarioSpec,
    resolve_scenario,
    resolve_scenario_sequence,
)

__all__ = [
    "AuthoredSourceKind",
    "AuthoredTestCase",
    "Block1Resolver",
    "ExecutionPolicy",
    "NamedResolutionRule",
    "ObservationKind",
    "ObservationSpec",
    "PerformanceExecutionPoint",
    "PredefinedResolveRequest",
    "ResolveResult",
    "ResolvedRunSpec",
    "ResolvedScenario",
    "ResolvedTestCase",
    "ResolvedWorkload",
    "RunSimApplicationConfiguration",
    "Scenario",
    "ScenarioBlock1Resolver",
    "ScenarioSpec",
    "TestCaseIdentity",
    "TestCaseSelectionCommand",
    "TestCaseState",
    "TestConfiguration",
    "TestWorkloadCase",
    "TypedResolveRequest",
    "WorkflowPolicy",
    "YamlResolveRequest",
    "resolve_predefined_scenario",
    "resolve_runsim_workload",
    "resolve_scenario",
    "resolve_scenario_configuration",
    "resolve_scenario_request",
    "resolve_scenario_sequence",
    "resolve_scenario_yaml",
]
