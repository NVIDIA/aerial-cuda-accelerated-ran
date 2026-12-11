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


from __future__ import annotations

from typing import cast

import pytest

from aerial_sls import Csi


def test_slot_types_are_normalized_to_tuple() -> None:
    csi = Csi(type="srs", slot_types=cast(tuple[str, ...], ["U"]))
    assert csi.slot_types == ("U",)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_rank": 0},
        {"max_rank": 1.5},
        {"max_rank": True},
        {"availability_rate_ms": 0},
        {"availability_rate_ms": float("nan")},
        {"availability_rate_ms": float("inf")},
        {"offset_slots": -1},
        {"offset_slots": 1.5},
        {"offset_slots": True},
        {"slot_types": ()},
        {"slot_types": ("X",)},
        {"type": "srs", "slot_types": ("D",)},
        {"type": "csirs", "slot_types": ("U",)},
        {"type": "perfect", "slot_types": ("S",)},
    ],
)
def test_invalid_periodic_csi_config(kwargs) -> None:
    with pytest.raises(ValueError):
        Csi(**kwargs)
