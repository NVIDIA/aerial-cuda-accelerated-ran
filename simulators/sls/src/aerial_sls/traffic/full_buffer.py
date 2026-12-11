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

"""Full-buffer traffic model detection logic."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..state import TrafficState


def detect_active_ues_full_buffer(
    traffic: TrafficState,
) -> None:
    """Mark all UEs active with continuously available data (full-buffer mode).

    Mutates ``traffic`` in place.

    Args:
        traffic: mutable traffic state for one link.

    Returns:
        None. Sets every UE active with infinite demand and no packet records.
    """
    traffic.active_mask[:] = True
    traffic.file_size_remaining[:] = float("inf")
    traffic.arrival_slot[:] = 0
