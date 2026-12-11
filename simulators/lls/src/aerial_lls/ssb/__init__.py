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

"""SSB configuration and lazily loaded GPU execution API."""

# Preserve compatibility initialization and rebinding order.
# isort: off
from typing import TYPE_CHECKING

from .config import (
    SsbCfgRow,
    SsbCaseConfig,
    build_system,
    compliance_bypassed,
    config_case_ids,
    config_manifest,
    config_row,
    resolve_case,
)
from .pdu import build_ssb_pdu
from .contribution import SsbTxContribution, ssb_tx_contribution
from .receiver import SsbRxResult, receive_ssb
from .transmitter import SsbTxResult, transmit_ssb
# isort: on

if TYPE_CHECKING:
    from .contracts import (
        AcceptedSsbExecution,
        AcceptedSsbWorkflowAdapter,
        PreparedSsbExecution,
        SsbRequest,
    )
    from .workflow import SsbCasePlan, SsbCaseResult


def __getattr__(name: str):
    if name in {
        "AcceptedSsbExecution",
        "AcceptedSsbWorkflowAdapter",
        "PreparedSsbExecution",
        "SsbRequest",
    }:
        from .contracts import (
            AcceptedSsbExecution,
            AcceptedSsbWorkflowAdapter,
            PreparedSsbExecution,
            SsbRequest,
        )

        return {
            "AcceptedSsbExecution": AcceptedSsbExecution,
            "AcceptedSsbWorkflowAdapter": AcceptedSsbWorkflowAdapter,
            "PreparedSsbExecution": PreparedSsbExecution,
            "SsbRequest": SsbRequest,
        }[name]
    if name in {"SsbCasePlan", "SsbCaseResult"}:
        from .workflow import SsbCasePlan, SsbCaseResult

        return {"SsbCasePlan": SsbCasePlan, "SsbCaseResult": SsbCaseResult}[name]
    raise AttributeError(name)


__all__ = [
    "SsbCaseConfig",
    "SsbCasePlan",
    "SsbCaseResult",
    "SsbCfgRow",
    "build_system",
    "compliance_bypassed",
    "config_case_ids",
    "config_manifest",
    "config_row",
    "build_ssb_pdu",
    "SsbTxContribution",
    "ssb_tx_contribution",
    "SsbTxResult",
    "transmit_ssb",
    "SsbRxResult",
    "receive_ssb",
    "AcceptedSsbExecution",
    "AcceptedSsbWorkflowAdapter",
    "PreparedSsbExecution",
    "SsbRequest",
    "resolve_case",
]
