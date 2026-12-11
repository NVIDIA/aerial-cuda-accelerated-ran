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

"""PDCCH configuration and lazily loaded GPU execution API."""

# Preserve compatibility initialization and rebinding order.
# isort: off
from typing import TYPE_CHECKING

from .config import (
    CFG_FIELD_NAMES,
    PdcchCfgRow,
    PdcchCaseConfig,
    build_system,
    compliance_bypassed,
    config_case_ids,
    config_manifest,
    config_row,
    detection_bypassed,
    resolve_case,
)
from .pdu import build_pdcch_pdu
from .dci import (
    Dci00,
    Dci01,
    Dci01Widths,
    Dci10Crnti,
    Dci10PRnti,
    Dci10RaRnti,
    Dci10SiRnti,
    Dci11,
    Dci11Widths,
    Dci20,
    Dci21,
    Dci22,
    Dci22Block,
    Dci23,
    Dci23Block,
    Dci24,
    Dci25,
    DciField,
    DciFormat,
    DciMessage,
    DciPayload,
    bwp_riv_width,
    encode_dci,
)
from .contribution import PdcchTxContribution, pdcch_tx_contribution
from .receiver import PdcchRxResult, receive_pdcch
from .transmitter import PdcchTxResult, transmit_pdcch
# isort: on

if TYPE_CHECKING:
    from .contracts import (
        AcceptedPdcchExecution,
        AcceptedPdcchWorkflowAdapter,
        PdcchRequest,
        PreparedPdcchExecution,
    )
    from .workflow import PdcchCasePlan, PdcchCaseResult


def __getattr__(name: str):
    if name in {
        "AcceptedPdcchExecution",
        "AcceptedPdcchWorkflowAdapter",
        "PdcchRequest",
        "PreparedPdcchExecution",
    }:
        from .contracts import (
            AcceptedPdcchExecution,
            AcceptedPdcchWorkflowAdapter,
            PdcchRequest,
            PreparedPdcchExecution,
        )

        return {
            "AcceptedPdcchExecution": AcceptedPdcchExecution,
            "AcceptedPdcchWorkflowAdapter": AcceptedPdcchWorkflowAdapter,
            "PdcchRequest": PdcchRequest,
            "PreparedPdcchExecution": PreparedPdcchExecution,
        }[name]
    if name in {"PdcchCasePlan", "PdcchCaseResult"}:
        from .workflow import PdcchCasePlan, PdcchCaseResult

        return {
            "PdcchCasePlan": PdcchCasePlan,
            "PdcchCaseResult": PdcchCaseResult,
        }[name]
    raise AttributeError(name)


__all__ = [
    "CFG_FIELD_NAMES",
    "PdcchCaseConfig",
    "PdcchCasePlan",
    "PdcchCaseResult",
    "PdcchCfgRow",
    "build_system",
    "compliance_bypassed",
    "config_case_ids",
    "config_manifest",
    "config_row",
    "detection_bypassed",
    "build_pdcch_pdu",
    "Dci00",
    "Dci01",
    "Dci01Widths",
    "Dci10Crnti",
    "Dci10PRnti",
    "Dci10RaRnti",
    "Dci10SiRnti",
    "Dci11",
    "Dci11Widths",
    "Dci20",
    "Dci21",
    "Dci22",
    "Dci22Block",
    "Dci23",
    "Dci23Block",
    "Dci24",
    "Dci25",
    "DciField",
    "DciFormat",
    "DciMessage",
    "DciPayload",
    "bwp_riv_width",
    "encode_dci",
    "PdcchTxContribution",
    "pdcch_tx_contribution",
    "PdcchTxResult",
    "transmit_pdcch",
    "PdcchRxResult",
    "receive_pdcch",
    "AcceptedPdcchExecution",
    "AcceptedPdcchWorkflowAdapter",
    "PdcchRequest",
    "PreparedPdcchExecution",
    "resolve_case",
]
