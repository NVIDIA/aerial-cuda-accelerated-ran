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

"""Traffic-model dispatch."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .arrivals import ArrivalSchedule
from .full_buffer import detect_active_ues_full_buffer
from .nfb import detect_active_ues_nfb

if TYPE_CHECKING:
    from ..sim_params import SimParams
    from ..state import TrafficState

__all__ = ["detect_active_ues"]


def detect_active_ues(
    traffic: TrafficState,
    p: SimParams,
    slot: int,
    arrivals: ArrivalSchedule | None,
) -> torch.Tensor | None:
    """Mark UEs active for the current slot.

    Dispatches to either full-buffer or NFB mode based on ``p.traffic_model``.

    Mutates ``traffic`` in place.

    Args:
        traffic: mutable traffic state for one link.
        p: simulation parameters.
        slot: Zero-based wall-clock slot.
        arrivals: Packet-arrival schedule for non-full-buffer traffic, or
            ``None`` for full-buffer traffic.

    Returns:
        Per-UE weak covariance placeholder in NFB mode, otherwise ``None``.

    Raises:
        RuntimeError: NFB traffic has no initialized packet queues.
        ValueError: NFB traffic has no arrival schedule, or arrival ingestion fails.
    """
    if p.traffic_model:
        if arrivals is None:
            raise ValueError("NFB traffic requires an arrival schedule")
        return detect_active_ues_nfb(traffic, p, slot, arrivals)
    return detect_active_ues_full_buffer(traffic)
