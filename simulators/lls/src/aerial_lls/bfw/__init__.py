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

"""GPU-native beamforming-weight generation."""

# Preserve compatibility initialization and rebinding order.
# isort: off
from .config import (
    BfwCaseConfig,
    BfwCfgRow,
    BfwEstimateBufferConfig,
    BfwGroupConfig,
    DISABLED_RELEASE_10000,
    LLS_BFW_INITIAL_RNG_OFFSET,
    gentv_case_ids,
    gentv_cfg_row,
    load_only_tv_ids,
    override_case,
    resolve_gentv_case,
)
from .workflow import (
    BfwCasePlan,
    BfwCaseResult,
    BfwEstimateInput,
    BfwGroupResult,
    build_synthetic_estimates,
)
from .contracts import (
    AcceptedBfwExecution,
    AcceptedBfwWorkflowAdapter,
    BfwRequest,
    PreparedBfwExecution,
)
from .dependencies import (
    dependency_tv_ids,
    load_dependency_estimates,
    requires_dependency_estimates,
)
from .pdu import build_bfw_pdu
from .contribution import BfwTxContribution, bfw_tx_contribution
from .transmitter import (
    BfwGenerationResult,
    BfwTxResult,
    generate_bfw,
    transmit_bfw,
)
# isort: on

__all__ = [
    "BfwCaseConfig",
    "BfwCfgRow",
    "BfwEstimateBufferConfig",
    "BfwGroupConfig",
    "DISABLED_RELEASE_10000",
    "LLS_BFW_INITIAL_RNG_OFFSET",
    "gentv_case_ids",
    "gentv_cfg_row",
    "load_only_tv_ids",
    "override_case",
    "resolve_gentv_case",
    "AcceptedBfwExecution",
    "AcceptedBfwWorkflowAdapter",
    "BfwCasePlan",
    "BfwCaseResult",
    "BfwEstimateInput",
    "BfwGroupResult",
    "BfwRequest",
    "PreparedBfwExecution",
    "build_synthetic_estimates",
    "dependency_tv_ids",
    "load_dependency_estimates",
    "requires_dependency_estimates",
    "build_bfw_pdu",
    "BfwTxContribution",
    "bfw_tx_contribution",
    "BfwTxResult",
    "transmit_bfw",
    "BfwGenerationResult",
    "generate_bfw",
]
