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

"""Stable typed authoring surface backed by LLS behavior."""

from .analysis import (
    ErrorRateView,
    EvmView,
    MetricView,
    ResultAnalysis,
    SweepAnalysis,
    TensorView,
    analyze_result,
    analyze_snr_sweep,
    evm,
)
from .control.dependency_graph import (
    EagerSlotExecutor,
    SlotDependencyEdge,
    SlotDependencyGraph,
    SlotDependencyNode,
    derived_bfw_dependency_graph,
    downlink_dependency_graph,
    runsim_dependency_graph,
    uplink_dependency_graph,
)
from .control.fapi import (
    DuMacRuntime as DuMacRuntime,
)
from .control.fapi import (
    DuMacState as DuMacState,
)
from .control.fapi import (
    FapiIndication as FapiIndication,
)
from .control.fapi import (
    FapiUlTtiRequest as FapiUlTtiRequest,
)
from .control.fapi import (
    HarqProcessState as HarqProcessState,
)
from .control.fapi import (
    MacFapiAdapter as MacFapiAdapter,
)
from .control.fapi import (
    PhyFapiAdapter as PhyFapiAdapter,
)
from .control.fapi import (
    SchedulerRuntime as SchedulerRuntime,
)
from .control.fapi import (
    SlotControl as SlotControl,
)
from .control.fapi import (
    UeGrant as UeGrant,
)
from .control.fapi import (
    UeMacRuntime as UeMacRuntime,
)
from .control.fapi import (
    UeMacState as UeMacState,
)
from .control.scheduling import (
    AllocationId,
    ResolvedAllocationDependency,
    ResolvedSlot,
    ResourceFootprint,
    ScheduledAllocation,
    SlotSpec,
    resolve_ul_slot,
)
from .drivers.contracts import SessionChannelDriver
from .drivers.derived import (
    BfwSessionState,
    BfwWorkflowDriver,
    estimate_input_from_shared_state,
)
from .drivers.downlink import (
    AcceptedDownlinkExecution as AcceptedDownlinkExecution,
)
from .drivers.downlink import (
    CsirsWorkflowDriver,
    DownlinkAllocationSpec,
    PdcchWorkflowDriver,
    PdschWorkflowDriver,
    SsbWorkflowDriver,
    downlink_allocation_specs,
)
from .drivers.downlink import (
    DownlinkCaseWorkflow as DownlinkCaseWorkflow,
)
from .drivers.downlink import (
    DownlinkSessionState as DownlinkSessionState,
)
from .drivers.downlink import (
    downlink_slot_index as downlink_slot_index,
)
from .drivers.downlink import (
    downlink_ue_count as downlink_ue_count,
)
from .drivers.downlink import (
    resolve_downlink_slot as resolve_downlink_slot,
)
from .drivers.uplink import (
    PrachSessionState,
    PrachWorkflowDriver,
    PucchSessionState,
    PucchWorkflowDriver,
    PuschSessionState,
    PuschWorkflowDriver,
    SrsSessionState,
    SrsWorkflowDriver,
)
from .errors import (
    CapabilityError,
    LLSError,
    ScenarioSchemaError,
    UnsupportedChannelError,
    UnsupportedConfigurationError,
    UnsupportedExecutionModeError,
)
from .result import (
    AllocationResult,
    DlAllocationResult,
    DlSlotResult,
    PuschResult,
    RunResult,
    SlotExecutionResult,
    SlotResult,
    UlAllocationResult,
    UlSlotResult,
)
from .runsim.configuration import (
    ConfigurationDelta,
    ResolvedRunSimConfiguration,
    RunSimAuthoredInput,
    RunSimComponentConfiguration,
    RunSimDefaultedIntent,
    RunSimNormalizedIntent,
    RunSimResolvedTopology,
    TypedUplinkSlot,
    resolve_runsim_configuration,
)
from .runsim.executor import (
    AcceptedRunSimExecution as AcceptedRunSimExecution,
)
from .runsim.executor import (
    RunSimCaseResult as RunSimCaseResult,
)
from .runsim.executor import (
    RunSimPlan as RunSimPlan,
)
from .runsim.executor import (
    RunSimSessionState as RunSimSessionState,
)
from .runsim.executor import (
    RunSimWorkflow as RunSimWorkflow,
)
from .runsim.executor import (
    RunSimWorkflowDriver as RunSimWorkflowDriver,
)
from .scenario import LEGACY_SCENARIO_SCHEMA, SCENARIO_SCHEMA, Scenario
from .session import (
    FadingState,
    HarqSoftBufferState,
    PersistentReceiverState,
    Phase1Topology,
    PuschSlotTransaction,
    RadioLinkBinding,
    ResultAccumulator,
    ServingRelation,
    SessionLifecycle,
    SessionStateRoot,
    SessionStateVersions,
    SimulationClock,
    SimulationResultRecord,
    SimulationSession,
    SimulationTopology,
    SlotCommitCandidate,
    SlotTransaction,
)
from .session.runners import run_pusch_slot
from .session.state import (
    BeamWeightState,
    ChannelEstimateState,
    RadioLinkRuntimeState,
    RadioUnitRuntimeState,
    SharedSlotState,
    SharedStateUpdate,
)
from .slots.downlink import DlMixSlotDriver
from .slots.downlink_plan import (
    AcceptedMixedDlInput,
    CompatibilityDlTxContribution,
    DlRuPlanInput,
    DlRuPlanResult,
    MixedDlPlanInput,
    MixedDlPlanResult,
    MixedDlSlotPlan,
    ordered_downlink_contributions,
)
from .slots.stages import (
    ChannelRxInput,
    ChannelStageContext,
    ChannelStageProjector,
    ChannelStageView,
    ChannelTxOutput,
    DlDuTransmit,
    DlPduIntent,
    DlRadioLinkOutput,
    DlRuTransmit,
    DlUeRxInput,
    DownlinkSlotStages,
    DownlinkStageView,
    RadioLinkOutput,
    RuAggregate,
    UeComposedSignal,
)
from .slots.uplink_plan import (
    RECEIVER_ORDER,
    MixedUlLink,
    MixedUlPlanConfig,
    MixedUlPlanInput,
    MixedUlPlanResult,
    MixedUlSlotPlan,
)
from .topology import (
    PHASE1_EXECUTION_CAPABILITY,
    SCENARIO_SPEC_SCHEMA,
    CellSpec,
    ChannelAllocationSpec,
    DefaultedScenarioIntent,
    DirectionalRadioLinkSpec,
    DuSpec,
    ExecutionCapabilityProfile,
    FronthaulAssociationSpec,
    FronthaulSplitProfile,
    GnbSpec,
    RadioUnitSpec,
    ResolutionEvent,
    ResolutionTrace,
    ResolvedAllocation,
    ResolvedCell,
    ResolvedDu,
    ResolvedFronthaulAssociation,
    ResolvedGnb,
    ResolvedRadioLink,
    ResolvedRadioUnit,
    ResolvedRoute,
    ResolvedScenario,
    ResolvedServingRelation,
    ResolvedUe,
    ScenarioResolutionSequence,
    ScenarioSpec,
    ServingRelationSpec,
    SlotSignature,
    UeSpec,
    ValidatedScenarioIntent,
    resolve_scenario,
    resolve_scenario_sequence,
)
from .topology.channels import (
    Bfw,
    Csirs,
    DlAllocation,
    DownlinkAllocation,
    Pdcch,
    Pdsch,
    PhysicalAllocation,
    Prach,
    Pucch,
    Pusch,
    Srs,
    Ssb,
    UlAllocation,
)
from .topology.config import Carrier, Grid
from .topology.entities import (
    AwgnRadioLink,
    CdlRadioLink,
    Cell,
    Du,
    Gnb,
    RadioLink,
    RadioUnit,
    TdlRadioLink,
    Ue,
)
from .topology.runtime_entities import (
    CellContext as CellContext,
)
from .topology.runtime_entities import (
    DuEntity as DuEntity,
)
from .topology.runtime_entities import (
    FronthaulAssociationRuntime as FronthaulAssociationRuntime,
)
from .topology.runtime_entities import (
    GnbEntity as GnbEntity,
)
from .topology.runtime_entities import (
    RadioLinkEntity as RadioLinkEntity,
)
from .topology.runtime_entities import (
    RadioUnitEntity as RadioUnitEntity,
)
from .topology.runtime_entities import (
    SimulationEntities as SimulationEntities,
)
from .topology.runtime_entities import (
    UeEntity as UeEntity,
)

__all__ = [
    "BeamWeightState",
    "CapabilityError",
    "AllocationResult",
    "AllocationId",
    "AwgnRadioLink",
    "CdlRadioLink",
    "CellSpec",
    "ChannelAllocationSpec",
    "DefaultedScenarioIntent",
    "Carrier",
    "Cell",
    "Du",
    "DuSpec",
    "DirectionalRadioLinkSpec",
    "DlAllocationResult",
    "DlSlotResult",
    "ExecutionCapabilityProfile",
    "EagerSlotExecutor",
    "ErrorRateView",
    "EvmView",
    "FronthaulAssociationSpec",
    "FronthaulSplitProfile",
    "Grid",
    "Gnb",
    "GnbSpec",
    "ChannelRxInput",
    "ChannelStageContext",
    "ChannelStageProjector",
    "ChannelStageView",
    "ChannelTxOutput",
    "DlDuTransmit",
    "DlPduIntent",
    "DlRadioLinkOutput",
    "DlRuTransmit",
    "DlUeRxInput",
    "DownlinkSlotStages",
    "DownlinkStageView",
    "FadingState",
    "HarqSoftBufferState",
    "LLSError",
    "LEGACY_SCENARIO_SCHEMA",
    "MixedUlLink",
    "AcceptedMixedDlInput",
    "CompatibilityDlTxContribution",
    "DlRuPlanInput",
    "DlRuPlanResult",
    "MixedDlPlanInput",
    "MixedDlPlanResult",
    "MixedDlSlotPlan",
    "MixedUlPlanConfig",
    "MixedUlPlanInput",
    "MixedUlPlanResult",
    "MixedUlSlotPlan",
    "MetricView",
    "Phase1Topology",
    "PHASE1_EXECUTION_CAPABILITY",
    "PersistentReceiverState",
    "Bfw",
    "Csirs",
    "DlAllocation",
    "DownlinkAllocation",
    "Pdcch",
    "Pdsch",
    "PhysicalAllocation",
    "Prach",
    "Pucch",
    "Pusch",
    "Srs",
    "Ssb",
    "PuschResult",
    "PrachSessionState",
    "PrachWorkflowDriver",
    "SsbWorkflowDriver",
    "PdcchWorkflowDriver",
    "PdschWorkflowDriver",
    "CsirsWorkflowDriver",
    "DlMixSlotDriver",
    "PucchSessionState",
    "PucchWorkflowDriver",
    "SrsSessionState",
    "SrsWorkflowDriver",
    "BfwSessionState",
    "BfwWorkflowDriver",
    "estimate_input_from_shared_state",
    "PuschSessionState",
    "PuschWorkflowDriver",
    "PuschSlotTransaction",
    "RunResult",
    "RadioLink",
    "RadioLinkBinding",
    "RadioLinkOutput",
    "RadioLinkRuntimeState",
    "RECEIVER_ORDER",
    "RadioUnit",
    "RadioUnitSpec",
    "RadioUnitRuntimeState",
    "ResultAccumulator",
    "ResultAnalysis",
    "ResolvedSlot",
    "ResolvedAllocation",
    "ResolvedCell",
    "ResolvedDu",
    "ResolvedFronthaulAssociation",
    "ResolvedGnb",
    "ResolvedRadioLink",
    "ResolvedRoute",
    "ResolvedRadioUnit",
    "ResolvedScenario",
    "ResolvedServingRelation",
    "ResolvedUe",
    "ResolutionEvent",
    "ResolutionTrace",
    "ResolvedRunSimConfiguration",
    "RunSimAuthoredInput",
    "RunSimComponentConfiguration",
    "RunSimDefaultedIntent",
    "RunSimNormalizedIntent",
    "RunSimResolvedTopology",
    "ConfigurationDelta",
    "ResourceFootprint",
    "ResolvedAllocationDependency",
    "RuAggregate",
    "SCENARIO_SCHEMA",
    "SCENARIO_SPEC_SCHEMA",
    "Scenario",
    "ScenarioSpec",
    "ScenarioResolutionSequence",
    "ScenarioSchemaError",
    "ServingRelation",
    "ServingRelationSpec",
    "ScheduledAllocation",
    "DownlinkAllocationSpec",
    "downlink_allocation_specs",
    "SessionStateVersions",
    "SessionStateRoot",
    "SessionLifecycle",
    "SessionChannelDriver",
    "SimulationClock",
    "SimulationResultRecord",
    "SimulationSession",
    "SimulationTopology",
    "SlotResult",
    "SlotExecutionResult",
    "SlotDependencyEdge",
    "SlotDependencyGraph",
    "SlotDependencyNode",
    "SlotSpec",
    "SlotSignature",
    "SlotTransaction",
    "SlotCommitCandidate",
    "SweepAnalysis",
    "SharedSlotState",
    "SharedStateUpdate",
    "TdlRadioLink",
    "TensorView",
    "UeComposedSignal",
    "Ue",
    "UeSpec",
    "ValidatedScenarioIntent",
    "TypedUplinkSlot",
    "ChannelEstimateState",
    "UlAllocation",
    "UlAllocationResult",
    "UlSlotResult",
    "UnsupportedChannelError",
    "UnsupportedConfigurationError",
    "UnsupportedExecutionModeError",
    "analyze_result",
    "analyze_snr_sweep",
    "derived_bfw_dependency_graph",
    "downlink_dependency_graph",
    "runsim_dependency_graph",
    "run_pusch_slot",
    "resolve_ul_slot",
    "resolve_scenario",
    "resolve_scenario_sequence",
    "resolve_runsim_configuration",
    "ordered_downlink_contributions",
    "uplink_dependency_graph",
    "evm",
]
