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

"""Canonical physical panels shared by propagation and spatial estimators."""

from numbers import Integral
from types import MappingProxyType

_BS_PANELS = MappingProxyType(
    {
        4: (1, 2),
        8: (2, 2),
        16: (2, 4),
        32: (4, 4),
        64: (4, 8),
        128: (8, 8),
        256: (8, 16),
    }
)
_UE_PANELS = MappingProxyType(
    {
        1: (1, 1, 1),
        2: (1, 1, 2),
        4: (1, 2, 2),
        8: (2, 2, 2),
        16: (2, 4, 2),
        32: (4, 4, 2),
    }
)
BS_PANEL_PORTS = tuple(_BS_PANELS)
UE_PANEL_PORTS = tuple(_UE_PANELS)


def canonical_bs_panel(ports: int) -> tuple[int, int]:
    """Return vertical/horizontal elements for a dual-polarized BS panel.

    ``ports`` counts both polarizations. Physical port order is vertical,
    horizontal, polarization, with polarization changing fastest.
    """
    if (
        isinstance(ports, bool)
        or not isinstance(ports, Integral)
        or ports not in _BS_PANELS
    ):
        raise ValueError(f"BS physical ports must be one of {BS_PANEL_PORTS}")
    return _BS_PANELS[ports]


def canonical_ue_panel(ports: int) -> tuple[int, int, int]:
    """Return vertical/horizontal elements and polarization count for UE ports."""
    if (
        isinstance(ports, bool)
        or not isinstance(ports, Integral)
        or ports not in _UE_PANELS
    ):
        raise ValueError(f"UE physical ports must be one of {UE_PANEL_PORTS}")
    return _UE_PANELS[ports]
