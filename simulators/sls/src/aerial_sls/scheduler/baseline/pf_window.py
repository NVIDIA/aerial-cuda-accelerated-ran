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

"""Sliding-window proportional-fair denominator for the baseline scheduler.

The denominator is throughput already delivered to the UE, averaged over a window
of past slots (`scheduler_specification.pdf` §3.1). Two things distinguish it from
greedy's accumulator, and both are deliberate: it is fed from **delivered** bytes
at end of slot rather than scheduled TBS at commit time
(`aerial_dl_scheduler_spec.pdf` §5.2), and it genuinely forgets, where greedy's
grows monotonically for the whole run.
"""

from __future__ import annotations

import torch

from ...state import PF_AVERAGE_FLOOR, LinkState

__all__ = ["advance_pf_window"]


def advance_pf_window(
    link: LinkState, delivered_tbs: torch.Tensor, slot: int, window_slots: int
) -> None:
    """Record one slot's delivered TBS and refresh the PF denominator in place.

    Args:
        link: Link state whose ring buffer and `pf_average_tbs` are updated.
        delivered_tbs: ``(U,)`` bits delivered this slot, any device or dtype.
        slot: Zero-based slot, which selects the ring position.
        window_slots: Horizon, which sizes the ring on the first call.

    `pf_average_tbs` is written in place, because greedy clones it and the KPI
    path reads it by reference. The ring is allocated here rather than with the
    rest of the link state, so a run whose policy has no window carries none.
    """
    users = link.pf_average_tbs.shape
    if delivered_tbs.shape != users:
        raise ValueError(f"delivered_tbs must be {tuple(users)}, got {tuple(delivered_tbs.shape)}")
    if link.pf_delivered_window is None:
        link.pf_delivered_window = torch.zeros(
            *users, window_slots, dtype=link.pf_average_tbs.dtype, device=link.pf_average_tbs.device
        )
    window = link.pf_delivered_window
    width = window.shape[1]
    if slot <= link.pf_window_last_slot:
        raise ValueError(f"slot {slot} does not follow slot {link.pf_window_last_slot}")

    # A slot the downlink skipped delivered nothing, and only the last `width`
    # slots can still occupy a position.
    for skipped in range(max(link.pf_window_last_slot + 1, slot - width), slot):
        window[:, skipped % width] = 0.0
    window[:, slot % width] = delivered_tbs.to(window)
    link.pf_window_last_slot = slot
    link.pf_average_tbs.copy_(window.mean(dim=1).clamp(min=PF_AVERAGE_FLOOR))
