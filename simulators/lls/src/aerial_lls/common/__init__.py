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

"""LLS common 5GModel primitives."""

from .modulation import layer_map, modulate
from .ofdm import ofdm_demodulate, ofdm_modulate
from .reference_signals import (
    generate_dmrs,
    generate_transform_precoding_dmrs,
    low_papr_sequence,
)
from .resource_grid import map_resources
from .scrambling import build_gold_sequence, scramble

__all__ = [
    "build_gold_sequence",
    "generate_dmrs",
    "generate_transform_precoding_dmrs",
    "layer_map",
    "low_papr_sequence",
    "map_resources",
    "modulate",
    "ofdm_modulate",
    "ofdm_demodulate",
    "scramble",
]
