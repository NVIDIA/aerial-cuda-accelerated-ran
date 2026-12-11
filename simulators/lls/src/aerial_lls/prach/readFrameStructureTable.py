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

"""Complete translation of ``prach/readFrameStructureTable.m``."""

from __future__ import annotations

_NORMAL_CP = (
    (14, 10, 1),
    (14, 20, 2),
    (14, 40, 4),
    (14, 80, 8),
    (14, 160, 16),
)
_EXTENDED_CP = (12, 40, 4)


def readFrameStructureTable(mu: int, CpType: int) -> tuple[int, int, int]:
    mu = int(mu)
    CpType = int(CpType)
    if CpType == 0:
        if mu < 0 or mu > 4:
            raise ValueError("mu is not supported ...")
        return _NORMAL_CP[mu]
    if CpType == 1:
        if mu != 2:
            raise ValueError("mu is not supported ...")
        return _EXTENDED_CP
    raise ValueError("CpType is not supported ...")
