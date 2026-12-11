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

"""3GPP TS 38.211 SRS bandwidth configuration table."""

from __future__ import annotations

SRS_BANDWIDTH_TABLE: tuple[tuple[int, ...], ...] = (
    (4, 1, 4, 1, 4, 1, 4, 1),
    (8, 1, 4, 2, 4, 1, 4, 1),
    (12, 1, 4, 3, 4, 1, 4, 1),
    (16, 1, 4, 4, 4, 1, 4, 1),
    (16, 1, 8, 2, 4, 2, 4, 1),
    (20, 1, 4, 5, 4, 1, 4, 1),
    (24, 1, 4, 6, 4, 1, 4, 1),
    (24, 1, 12, 2, 4, 3, 4, 1),
    (28, 1, 4, 7, 4, 1, 4, 1),
    (32, 1, 16, 2, 8, 2, 4, 2),
    (36, 1, 12, 3, 4, 3, 4, 1),
    (40, 1, 20, 2, 4, 5, 4, 1),
    (48, 1, 16, 3, 8, 2, 4, 2),
    (48, 1, 24, 2, 12, 2, 4, 3),
    (52, 1, 4, 13, 4, 1, 4, 1),
    (56, 1, 28, 2, 4, 7, 4, 1),
    (60, 1, 20, 3, 4, 5, 4, 1),
    (64, 1, 32, 2, 16, 2, 4, 4),
    (72, 1, 24, 3, 12, 2, 4, 3),
    (72, 1, 36, 2, 12, 3, 4, 3),
    (76, 1, 4, 19, 4, 1, 4, 1),
    (80, 1, 40, 2, 20, 2, 4, 5),
    (88, 1, 44, 2, 4, 11, 4, 1),
    (96, 1, 32, 3, 16, 2, 4, 4),
    (96, 1, 48, 2, 24, 2, 4, 6),
    (104, 1, 52, 2, 4, 13, 4, 1),
    (112, 1, 56, 2, 28, 2, 4, 7),
    (120, 1, 60, 2, 20, 3, 4, 5),
    (120, 1, 40, 3, 8, 5, 4, 2),
    (120, 1, 24, 5, 12, 2, 4, 3),
    (128, 1, 64, 2, 32, 2, 4, 8),
    (128, 1, 64, 2, 16, 4, 4, 4),
    (128, 1, 16, 8, 8, 2, 4, 2),
    (132, 1, 44, 3, 4, 11, 4, 1),
    (136, 1, 68, 2, 4, 17, 4, 1),
    (144, 1, 72, 2, 36, 2, 4, 9),
    (144, 1, 48, 3, 24, 2, 12, 2),
    (144, 1, 48, 3, 16, 3, 4, 4),
    (144, 1, 16, 9, 8, 2, 4, 2),
    (152, 1, 76, 2, 4, 19, 4, 1),
    (160, 1, 80, 2, 40, 2, 4, 10),
    (160, 1, 80, 2, 20, 4, 4, 5),
    (160, 1, 32, 5, 16, 2, 4, 4),
    (168, 1, 84, 2, 28, 3, 4, 7),
    (176, 1, 88, 2, 44, 2, 4, 11),
    (184, 1, 92, 2, 4, 23, 4, 1),
    (192, 1, 96, 2, 48, 2, 4, 12),
    (192, 1, 96, 2, 24, 4, 4, 6),
    (192, 1, 64, 3, 16, 4, 4, 4),
    (192, 1, 24, 8, 8, 3, 4, 2),
    (208, 1, 104, 2, 52, 2, 4, 13),
    (216, 1, 108, 2, 36, 3, 4, 9),
    (224, 1, 112, 2, 56, 2, 4, 14),
    (240, 1, 120, 2, 60, 2, 4, 15),
    (240, 1, 80, 3, 20, 4, 4, 5),
    (240, 1, 48, 5, 16, 3, 8, 2),
    (240, 1, 24, 10, 12, 2, 4, 3),
    (256, 1, 128, 2, 64, 2, 4, 16),
    (256, 1, 128, 2, 32, 4, 4, 8),
    (256, 1, 16, 16, 8, 2, 4, 2),
    (264, 1, 132, 2, 44, 3, 4, 11),
    (272, 1, 136, 2, 68, 2, 4, 17),
    (272, 1, 68, 4, 4, 17, 4, 1),
    (272, 1, 16, 17, 8, 2, 4, 2),
)


def bandwidth_resource_blocks(configuration_index: int, bandwidth_index: int) -> int:
    if not 0 <= configuration_index < len(SRS_BANDWIDTH_TABLE):
        raise ValueError("SRS configuration index must be in 0..63")
    if not 0 <= bandwidth_index <= 3:
        raise ValueError("SRS bandwidth index must be in 0..3")
    return SRS_BANDWIDTH_TABLE[configuration_index][2 * bandwidth_index]


__all__ = ["SRS_BANDWIDTH_TABLE", "bandwidth_resource_blocks"]
