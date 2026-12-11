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

"""PDSCH session adapter and plan binding."""

from .common import DownlinkWorkflowDriver


def _create_plan(workflow, policy, context, telemetry):
    from aerial_lls.pdsch import PdschCasePlan

    return PdschCasePlan(
        workflow.case_id,
        policy,
        capture_artifacts=workflow.capture_artifacts,
        enable_ue_rx=bool(workflow.enable_ue_rx),
        generate_ue_tv=workflow.generate_ue_tv,
        context=context,
        telemetry=telemetry,
    )


class PdschWorkflowDriver(DownlinkWorkflowDriver):
    def __init__(self) -> None:
        super().__init__("pdsch", plan_factory=_create_plan)


__all__ = ["PdschWorkflowDriver"]
