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

"""BLER validation shared by downlink and uplink reception."""

import math


def _validate_bler(bler: float, *, ue: int, process: int | None, slot: int) -> None:
    """Reject invalid probabilities before sampling or recording a receiver outcome."""
    if not math.isfinite(bler) or not 0 <= bler <= 1:
        raise FloatingPointError(
            f"invalid receiver BLER {bler} for UE {ue}, process {process}, slot {slot}"
        )
