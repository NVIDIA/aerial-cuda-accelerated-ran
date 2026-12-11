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

"""Narrow public Block-2 execution surface."""

from aerial_lls.runtime import (
    ChannelContributionSpec,
    CompletionToken,
    CompositeSlotSpec,
    ContributionDependency,
    ExecutionRequest,
    PlanSealReport,
    PreparedPlan,
    ResultStorageDescriptor,
    SlotIdentity,
)
from aerial_lls.sim.drivers.registry import (
    CallableScenarioContributionResolver,
    ScenarioContributionRequest,
    ScenarioContributionResolver,
)
from aerial_lls.sim.result import (
    AcceptedResult,
    AllocationResult,
    RunResult,
    SlotExecutionResult,
)
from aerial_lls.sim.session import SimulationSession
from aerial_lls.sim.session.executor import SlotExecutor
from aerial_lls.sim.session.scenario_execution import (
    execute_resolved_scenario,
    register_scenario_contribution_resolver,
    unregister_scenario_contribution_resolver,
)

__all__ = [
    "AcceptedResult",
    "AllocationResult",
    "ChannelContributionSpec",
    "CallableScenarioContributionResolver",
    "CompletionToken",
    "CompositeSlotSpec",
    "ContributionDependency",
    "ExecutionRequest",
    "PlanSealReport",
    "PreparedPlan",
    "ResultStorageDescriptor",
    "RunResult",
    "ScenarioContributionRequest",
    "ScenarioContributionResolver",
    "SimulationSession",
    "SlotExecutionResult",
    "SlotExecutor",
    "SlotIdentity",
    "execute_resolved_scenario",
    "register_scenario_contribution_resolver",
    "unregister_scenario_contribution_resolver",
]
