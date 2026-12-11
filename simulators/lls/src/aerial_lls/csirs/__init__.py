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

"""CSI-RS configuration and lazily loaded GPU execution API."""

# Preserve compatibility initialization and rebinding order.
# isort: off
from typing import TYPE_CHECKING

from .config import (
    CFG_FIELD_NAMES,
    CsirsCfgRow,
    CsirsCaseConfig,
    build_system,
    compliance_bypassed,
    config_case_ids,
    config_manifest,
    config_row,
    detection_bypassed,
    resolve_case,
)
from .pdu import build_csirs_pdu
from .contribution import CsirsTxContribution, csirs_tx_contribution
from .receiver import CsirsRxResult, receive_csirs
from .transmitter import CsirsTxResult, transmit_csirs
# isort: on

if TYPE_CHECKING:
    from .contracts import (
        AcceptedCsirsExecution,
        AcceptedCsirsWorkflowAdapter,
        CsirsRequest,
        PreparedCsirsExecution,
    )
    from .workflow import CsirsCasePlan, CsirsCaseResult


def __getattr__(name: str):
    if name in {
        "AcceptedCsirsExecution",
        "AcceptedCsirsWorkflowAdapter",
        "CsirsRequest",
        "PreparedCsirsExecution",
    }:
        from .contracts import (
            AcceptedCsirsExecution,
            AcceptedCsirsWorkflowAdapter,
            CsirsRequest,
            PreparedCsirsExecution,
        )

        return {
            "AcceptedCsirsExecution": AcceptedCsirsExecution,
            "AcceptedCsirsWorkflowAdapter": AcceptedCsirsWorkflowAdapter,
            "CsirsRequest": CsirsRequest,
            "PreparedCsirsExecution": PreparedCsirsExecution,
        }[name]
    if name in {"CsirsCasePlan", "CsirsCaseResult"}:
        from .workflow import CsirsCasePlan, CsirsCaseResult

        return {
            "CsirsCasePlan": CsirsCasePlan,
            "CsirsCaseResult": CsirsCaseResult,
        }[name]
    raise AttributeError(name)


__all__ = [
    "CFG_FIELD_NAMES",
    "CsirsCaseConfig",
    "CsirsCasePlan",
    "CsirsCaseResult",
    "CsirsCfgRow",
    "build_system",
    "compliance_bypassed",
    "config_case_ids",
    "config_manifest",
    "config_row",
    "detection_bypassed",
    "build_csirs_pdu",
    "CsirsTxContribution",
    "csirs_tx_contribution",
    "CsirsTxResult",
    "transmit_csirs",
    "CsirsRxResult",
    "receive_csirs",
    "AcceptedCsirsExecution",
    "AcceptedCsirsWorkflowAdapter",
    "CsirsRequest",
    "PreparedCsirsExecution",
    "resolve_case",
]
