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

"""All-channel optimization rollout and graph-scope contracts."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class GraphScope(StrEnum):
    STAGE = "stage"
    SLOT = "slot"
    OPPORTUNITY = "opportunity"


class ChannelOptimizationLevel(StrEnum):
    PREPARED_EAGER = "prepared_eager"
    GRAPH_STAGE = "graph_stage"
    GRAPH_SLOT = "graph_slot"


@dataclass(frozen=True, slots=True)
class ChannelOptimizationProfile:
    channel: str
    phase: int
    initial_scope: GraphScope
    state_names: tuple[str, ...] = ()
    planes: tuple[str, ...] = ("resource_grid",)


_PROFILES = {
    value.channel: value
    for value in (
        ChannelOptimizationProfile("ssb", 3, GraphScope.SLOT),
        ChannelOptimizationProfile("pdcch", 3, GraphScope.SLOT),
        ChannelOptimizationProfile("csirs", 3, GraphScope.SLOT),
        ChannelOptimizationProfile(
            channel="pdsch",
            phase=3,
            initial_scope=GraphScope.SLOT,
            state_names=("harq_buffer", "harq_rv"),
        ),
        ChannelOptimizationProfile(
            channel="pusch",
            phase=4,
            initial_scope=GraphScope.SLOT,
            state_names=("harq_buffer", "harq_rv"),
        ),
        ChannelOptimizationProfile("pucch", 4, GraphScope.SLOT),
        ChannelOptimizationProfile("srs", 4, GraphScope.SLOT),
        ChannelOptimizationProfile("bfw", 4, GraphScope.SLOT),
        ChannelOptimizationProfile(
            channel="prach",
            phase=5,
            initial_scope=GraphScope.OPPORTUNITY,
            state_names=(
                "fading_position",
                "fir_history_position",
                "delay_position",
                "cfo_phase",
                "opportunity_index",
            ),
            planes=("prach_grid", "time_waveform"),
        ),
        ChannelOptimizationProfile("dl_rx", 6, GraphScope.STAGE),
        ChannelOptimizationProfile("ul_rx", 6, GraphScope.STAGE),
        ChannelOptimizationProfile(
            "dlmix", 7, GraphScope.SLOT, planes=("resource_grid", "time_waveform")
        ),
        ChannelOptimizationProfile(
            "ulmix",
            7,
            GraphScope.SLOT,
            planes=("resource_grid", "prach_grid", "time_waveform"),
        ),
    )
}


def channel_optimization_profile(channel: str) -> ChannelOptimizationProfile:
    try:
        return _PROFILES[channel.lower()]
    except KeyError as error:
        raise ValueError(f"unknown optimized channel: {channel!r}") from error


def channel_optimization_profiles() -> tuple[ChannelOptimizationProfile, ...]:
    return tuple(
        sorted(_PROFILES.values(), key=lambda value: (value.phase, value.channel))
    )


__all__ = [
    "ChannelOptimizationLevel",
    "ChannelOptimizationProfile",
    "GraphScope",
    "channel_optimization_profile",
    "channel_optimization_profiles",
]
