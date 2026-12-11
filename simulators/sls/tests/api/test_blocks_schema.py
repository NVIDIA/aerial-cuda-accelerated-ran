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

"""Phase 4: the canonical block schema (field names + defaults)."""

from __future__ import annotations

from typing import cast

import pytest

import aerial_sls as sls
from aerial_sls.api._errors import SimError


def test_scene_fields() -> None:
    s = sls.Scene()
    assert s.num_tiers == 1
    assert s.num_ues_cell == 10
    assert s.isd == 500.0
    assert s.carrier_frequency_ghz == 3.5
    assert s.ue_speed_kmh == 3.0
    assert s.bs_ant == (12, 8)
    assert s.ue_ant == (1, 2)


def test_channel_csi_scheduler_traffic_fields() -> None:
    assert sls.Channel().coherence_slots == 1
    csi = sls.Csi()
    assert csi.max_rank == 2
    assert csi.availability_rate_ms == 10.0
    assert not hasattr(csi, "rank")
    assert sls.Scheduler().allocation_size_rbs == 16
    assert sls.Traffic().arrival_lambda == 50.0
    assert sls.Traffic().file_size_bytes == 5_120


def test_scene_antenna_shapes_accept_toml_and_cli_forms() -> None:
    """TOML arrays and ``--set scene.bs_ant=12,8`` both normalise to int tuples."""

    assert sls.Scene(
        bs_ant=cast(tuple[int, int], [16, 4]), ue_ant=cast(tuple[int, int], [2, 2])
    ).bs_ant == (16, 4)
    assert sls.Scene(bs_ant=cast(tuple[int, int], "16,4")).bs_ant == (16, 4)
    with pytest.raises(SimError, match="must be a .rows, cols. pair"):
        sls.Scene(bs_ant=8)  # ty: ignore[invalid-argument-type]  # Exercise invalid input validation.
    with pytest.raises(SimError, match=">= 1"):
        sls.Scene(ue_ant=(1, 0))
