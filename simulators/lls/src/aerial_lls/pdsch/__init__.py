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

"""GPU-native PDSCH configuration and lazily loaded execution surface."""

# Preserve compatibility initialization and rebinding order.
# isort: off
from typing import TYPE_CHECKING

from .config import (
    CFG_FIELD_NAMES,
    PdschCfgRow,
    PdschCaseConfig,
    PdschConfigBuilder,
    PdschConfigOverride,
    config_case_ids,
    config_manifest,
    config_row,
    selected_case_ids,
    resolve_case,
)
from .pdu import build_pdsch_pdu
from .tbs import (
    PdschTbsDerivation,
    derive_pdsch_tbs,
    gnb_pdsch_rb_count,
    ue_pdsch_rb_count,
)
from .contribution import PdschTxContribution, pdsch_tx_contribution
from .receiver import (
    PdschArtifactMode,
    PdschPuschStyleRequest,
    PdschRxResult,
    receive_pdsch,
    write_pdsch_artifact_snapshot,
)
from .transmitter import PdschTxResult, transmit_pdsch
# isort: on

if TYPE_CHECKING:
    from .contracts import (
        AcceptedPdschExecution,
        AcceptedPdschWorkflowAdapter,
        PdschRequest,
        PreparedPdschExecution,
    )
    from .workflow import PdschCasePlan, PdschCaseResult, PdschTxPlan


def __getattr__(name: str):
    if name in {
        "AcceptedPdschExecution",
        "AcceptedPdschWorkflowAdapter",
        "PdschRequest",
        "PreparedPdschExecution",
    }:
        from .contracts import (
            AcceptedPdschExecution,
            AcceptedPdschWorkflowAdapter,
            PdschRequest,
            PreparedPdschExecution,
        )

        return {
            "AcceptedPdschExecution": AcceptedPdschExecution,
            "AcceptedPdschWorkflowAdapter": AcceptedPdschWorkflowAdapter,
            "PdschRequest": PdschRequest,
            "PreparedPdschExecution": PreparedPdschExecution,
        }[name]
    if name in {
        "PdschCasePlan",
        "PdschCaseResult",
        "PdschTxPlan",
    }:
        from .workflow import (
            PdschCasePlan,
            PdschCaseResult,
            PdschTxPlan,
        )

        return {
            "PdschCasePlan": PdschCasePlan,
            "PdschCaseResult": PdschCaseResult,
            "PdschTxPlan": PdschTxPlan,
        }[name]
    raise AttributeError(name)


__all__ = [
    "CFG_FIELD_NAMES",
    "PdschCfgRow",
    "PdschCaseConfig",
    "PdschConfigBuilder",
    "PdschConfigOverride",
    "PdschCasePlan",
    "PdschCaseResult",
    "PdschTxPlan",
    "PdschTxResult",
    "config_case_ids",
    "config_manifest",
    "config_row",
    "selected_case_ids",
    "build_pdsch_pdu",
    "PdschTbsDerivation",
    "derive_pdsch_tbs",
    "gnb_pdsch_rb_count",
    "ue_pdsch_rb_count",
    "PdschTxContribution",
    "pdsch_tx_contribution",
    "transmit_pdsch",
    "PdschArtifactMode",
    "PdschPuschStyleRequest",
    "PdschRxResult",
    "receive_pdsch",
    "write_pdsch_artifact_snapshot",
    "AcceptedPdschExecution",
    "AcceptedPdschWorkflowAdapter",
    "PdschRequest",
    "PreparedPdschExecution",
    "resolve_case",
]
