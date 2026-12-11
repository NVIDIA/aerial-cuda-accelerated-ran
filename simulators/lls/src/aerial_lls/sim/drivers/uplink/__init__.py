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

"""Lazy registered uplink physical-channel session adapters."""

# Preserve compatibility initialization and rebinding order.
# isort: off
from __future__ import annotations

from importlib import import_module
# isort: on


_OWNER = {
    "PrachSessionState": "prach",
    "PrachWorkflowDriver": "prach",
    "PucchSessionState": "pucch",
    "PucchWorkflowDriver": "pucch",
    "PuschSessionState": "pusch",
    "PuschWorkflowDriver": "pusch",
    "SrsSessionState": "srs",
    "SrsWorkflowDriver": "srs",
    "AcceptedUlMixExecution": "ulmix",
    "AcceptedUlMixWorkflowAdapter": "ulmix",
    "PreparedUlMixExecution": "ulmix",
    "UlMixSessionState": "ulmix",
    "UlMixWorkflowDriver": "ulmix",
}
__all__ = [*_OWNER, "UPLINK_DRIVER_TYPES"]


def __getattr__(name: str) -> object:
    if name == "UPLINK_DRIVER_TYPES":
        return {
            channel: __getattr__(driver_name)
            for channel, driver_name in (
                ("prach", "PrachWorkflowDriver"),
                ("pucch", "PucchWorkflowDriver"),
                ("pusch", "PuschWorkflowDriver"),
                ("srs", "SrsWorkflowDriver"),
                ("ulmix", "UlMixWorkflowDriver"),
            )
        }
    try:
        module_name = _OWNER[name]
    except KeyError as error:
        raise AttributeError(name) from error
    return getattr(import_module(f"{__name__}.{module_name}"), name)
