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

"""Geometry & deployment: BS sites, UE drop, wrap-around distances/angles."""

from .distance import (
    calculate_distance_and_angle,
    calculate_distance_and_angle_wraparound,
    unwrap_azim_angle_rad,
    unwrap_elev_angle_rad,
)
from .sites import place_base_station_sites
from .ue import UePlacement, compute_ue_geometry, place_user_equipment

__all__ = [
    "UePlacement",
    "calculate_distance_and_angle",
    "calculate_distance_and_angle_wraparound",
    "compute_ue_geometry",
    "place_base_station_sites",
    "place_user_equipment",
    "unwrap_azim_angle_rad",
    "unwrap_elev_angle_rad",
]
