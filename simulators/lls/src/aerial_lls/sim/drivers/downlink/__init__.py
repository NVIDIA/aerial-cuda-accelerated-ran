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

"""Registered downlink physical-channel session adapters."""

from .common import (
    AcceptedDownlinkExecution,
    DownlinkAllocationSpec,
    DownlinkCaseWorkflow,
    DownlinkSessionState,
    downlink_allocation_specs,
    downlink_slot_index,
    downlink_ue_count,
    resolve_downlink_slot,
)
from .csirs import CsirsWorkflowDriver
from .pdcch import PdcchWorkflowDriver
from .pdsch import PdschWorkflowDriver
from .ssb import SsbWorkflowDriver

DOWNLINK_DRIVER_TYPES = {
    "ssb": SsbWorkflowDriver,
    "pdcch": PdcchWorkflowDriver,
    "pdsch": PdschWorkflowDriver,
    "csirs": CsirsWorkflowDriver,
}

__all__ = [
    "AcceptedDownlinkExecution",
    "CsirsWorkflowDriver",
    "DOWNLINK_DRIVER_TYPES",
    "DownlinkAllocationSpec",
    "DownlinkCaseWorkflow",
    "DownlinkSessionState",
    "PdcchWorkflowDriver",
    "PdschWorkflowDriver",
    "SsbWorkflowDriver",
    "downlink_allocation_specs",
    "downlink_slot_index",
    "downlink_ue_count",
    "resolve_downlink_slot",
]
