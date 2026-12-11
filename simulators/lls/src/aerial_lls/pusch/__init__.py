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

"""Typed PUSCH semantic and execution adapters."""

# Preserve compatibility initialization and rebinding order.
# isort: off
from .config import (
    AwgnChannelConfig,
    AwgnInterferenceConfig,
    CarrierConfig,
    CdlChannelConfig,
    CodingConfig,
    DmrsConfig,
    PuschCaseConfig,
    PuschConfigResolver,
    PuschHarqConfig,
    PuschReceiverConfig,
    PuschReceiverPipeline,
    PuschScenarioSpec,
    ResourceAllocation,
    TdlChannelConfig,
    with_pusch_runtime_overrides,
)
from .gentv_config import (
    CFG_FIELD_NAMES,
    PuschCfgRow,
    PuschConfigBuilder,
    PuschConfigOverride,
    dmrs_symbol_positions,
)
from .channel_estimator import (
    PuschChannelEstimate,
    PuschChannelEstimator,
)
from .equalizer import (
    PuschEqualizerResult,
    equalize_pusch_mmse,
    estimate_noise_covariance_pusch,
    estimate_noise_covariance_pusch_exact_tv,
    run_equalizer_pusch,
    run_equalizer_pusch_exact_tv,
)
from .demapper import (
    PuschSoftDemapResult,
    soft_demap_pusch,
    soft_demap_pusch_qpsk_exact_tv,
)
from .transmitter import (
    PuschTxResult,
    TraceDivergence,
    first_trace_divergence,
    transmit_eager,
)
from .plan import PuschTxPlan
from .receiver import (
    PuschRxResult,
    receive_pusch,
    receive_pusch_exact_tv,
)
from .receiver_performance import (
    PuschPerformanceRxResult,
    receive_pusch_performance_slot,
)
from .workflow import (
    PuschCasePlan,
    PuschCaseResult,
    PuschMultiUePlan,
    PuschMultiUeResult,
    PuschReceiveGrids,
    PuschSharedTransmit,
)
from .performance import (
    PuschPerformancePlan,
    PuschPerformanceResult,
    PuschPerformanceRuntimeState,
    PuschPerformanceSlotResult,
)
from .performance_config import (
    FULL_ORDINARY_PERFORMANCE_CASES,
    FULL_PERFORMANCE_CASES,
    LEVEL1_MMIMO_PERFORMANCE_CASES,
    LEVEL2_PERFORMANCE_CASES,
    MMIMO_PERFORMANCE_CASES,
    RUNNABLE_MMIMO_PERFORMANCE_CASES,
    PUSCH_PERFORMANCE_CFG,
    PuschMmimoPerformanceConfig,
    PuschPerformanceCaseSpec,
    PuschPerformanceConfigBuilder,
    mmimo_performance_config,
    performance_case_config,
    performance_case_spec,
    performance_manifest,
)
from .harq import (
    PuschHarqPlan,
    PuschHarqResult,
    PuschMultiUeHarqPlan,
    PuschMultiUeHarqResult,
    PuschMultiUePersistentPlan,
    PuschMultiUePersistentResult,
)
from .rkhs import PuschRkhsEstimator, PuschRkhsTables, derive_pusch_rkhs_tables
from .contracts import (
    AcceptedPuschAggregateExecution,
    AcceptedPuschExecution,
    AcceptedPuschPerformanceExecution,
    AcceptedPuschWorkflowAdapter,
    FronthaulEndpointProduct,
    LogicalFronthaulProduct,
    PhyDuRxProduct,
    PhyRuProduct,
    PreparedPuschExecution,
    PuschEntityIds,
    PuschExecution,
    PuschIndication,
    PuschPerformanceRadioLinkProduct,
    PuschPerformanceSlotExecutionView,
    PuschRequest,
    PuschSlotExecutionView,
    PuschStageProducts,
    PuschUserExecutionView,
    PuschWorkflowKind,
    PuschWorkflowSpec,
    RadioLinkProduct,
    UeHighPhyProduct,
    UeLowPhyProduct,
)
from .stages import (
    PuschAcceptedStagePipeline,
    PuschAcceptedStageProjection,
    PuschFronthaulStageProducts,
    PuschLogicalFronthaulStageAdapter,
    PuschPhyDuStageAdapter,
    PuschPhyRuStageAdapter,
    PuschRadioLinkStageAdapter,
    PuschUePhyStageAdapter,
)
# isort: on

__all__ = [
    "AcceptedPuschAggregateExecution",
    "AwgnChannelConfig",
    "AcceptedPuschExecution",
    "AcceptedPuschPerformanceExecution",
    "AcceptedPuschWorkflowAdapter",
    "AwgnInterferenceConfig",
    "CarrierConfig",
    "CdlChannelConfig",
    "PuschChannelEstimate",
    "PuschEqualizerResult",
    "PuschSoftDemapResult",
    "CodingConfig",
    "CFG_FIELD_NAMES",
    "DmrsConfig",
    "FronthaulEndpointProduct",
    "LogicalFronthaulProduct",
    "PhyDuRxProduct",
    "PhyRuProduct",
    "PreparedPuschExecution",
    "PuschCaseConfig",
    "PuschCfgRow",
    "PuschConfigBuilder",
    "PuschConfigOverride",
    "PUSCH_PERFORMANCE_CFG",
    "dmrs_symbol_positions",
    "PuschConfigResolver",
    "PuschHarqConfig",
    "PuschEntityIds",
    "PuschExecution",
    "PuschIndication",
    "PuschPerformanceRadioLinkProduct",
    "PuschPerformanceSlotExecutionView",
    "PuschRequest",
    "PuschSlotExecutionView",
    "PuschStageProducts",
    "PuschUserExecutionView",
    "PuschWorkflowKind",
    "PuschWorkflowSpec",
    "PuschChannelEstimator",
    "equalize_pusch_mmse",
    "estimate_noise_covariance_pusch",
    "estimate_noise_covariance_pusch_exact_tv",
    "run_equalizer_pusch",
    "run_equalizer_pusch_exact_tv",
    "soft_demap_pusch",
    "soft_demap_pusch_qpsk_exact_tv",
    "PuschCasePlan",
    "PuschCaseResult",
    "PuschMultiUePlan",
    "PuschMultiUeResult",
    "PuschReceiveGrids",
    "PuschSharedTransmit",
    "PuschPerformancePlan",
    "PuschPerformanceResult",
    "PuschPerformanceRuntimeState",
    "PuschAcceptedStagePipeline",
    "PuschAcceptedStageProjection",
    "PuschFronthaulStageProducts",
    "PuschLogicalFronthaulStageAdapter",
    "PuschPhyDuStageAdapter",
    "PuschPhyRuStageAdapter",
    "PuschRadioLinkStageAdapter",
    "PuschUePhyStageAdapter",
    "PuschPerformanceSlotResult",
    "LEVEL1_MMIMO_PERFORMANCE_CASES",
    "LEVEL2_PERFORMANCE_CASES",
    "MMIMO_PERFORMANCE_CASES",
    "RUNNABLE_MMIMO_PERFORMANCE_CASES",
    "FULL_ORDINARY_PERFORMANCE_CASES",
    "FULL_PERFORMANCE_CASES",
    "PuschMmimoPerformanceConfig",
    "PuschPerformanceCaseSpec",
    "PuschPerformanceConfigBuilder",
    "mmimo_performance_config",
    "performance_case_config",
    "performance_case_spec",
    "performance_manifest",
    "PuschHarqPlan",
    "PuschHarqResult",
    "PuschMultiUeHarqPlan",
    "PuschMultiUeHarqResult",
    "PuschMultiUePersistentPlan",
    "PuschMultiUePersistentResult",
    "PuschRkhsEstimator",
    "PuschRkhsTables",
    "derive_pusch_rkhs_tables",
    "PuschReceiverConfig",
    "PuschReceiverPipeline",
    "PuschScenarioSpec",
    "ResourceAllocation",
    "RadioLinkProduct",
    "TdlChannelConfig",
    "with_pusch_runtime_overrides",
    "PuschTxResult",
    "PuschTxPlan",
    "PuschRxResult",
    "PuschPerformanceRxResult",
    "TraceDivergence",
    "first_trace_divergence",
    "transmit_eager",
    "UeHighPhyProduct",
    "UeLowPhyProduct",
    "receive_pusch",
    "receive_pusch_exact_tv",
    "receive_pusch_performance_slot",
]
