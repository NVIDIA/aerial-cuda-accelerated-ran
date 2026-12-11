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

"""Recompute the published six-PRB oracle-gain artifact from its energies."""

import json
import math

import pytest

from tests._paths import PROJECT_ROOT


def test_six_prb_gain_artifact_recomputes_all_adjusted_points() -> None:
    path = PROJECT_ROOT / "docs/data/group3_6prb_mmse_gain_adjustment.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["allocation_prbs"] == 6
    assert payload["frames_per_point"] == 2
    points = payload["points"]
    assert {(point["case_id"], point["snr_db"]) for point in points} == {
        (case_id, snr_db) for case_id in range(7911, 7919) for snr_db in (-6, 0)
    }
    for point in points:
        group = "one_layer" if point["case_id"] < 7915 else "two_layer"
        peers = [
            candidate
            for candidate in points
            if (candidate["case_id"] < 7915) == (group == "one_layer")
            and candidate["snr_db"] == point["snr_db"]
        ]
        gain = sum(peer["cross_energy"] for peer in peers) / sum(
            peer["signal_energy"] for peer in peers
        )
        assert gain == pytest.approx(
            payload["group_gains"][f"{group}_{point['snr_db']}"]
        )
        signal = point["signal_energy"]
        error = (
            point["estimate_energy"] / gain**2
            - 2 * point["cross_energy"] / gain
            + signal
        )
        assert 10 * math.log10(signal / error) == pytest.approx(
            point["gain_adjusted_db"]
        )
        assert 10 * math.log10(signal / point["error_energy"]) == pytest.approx(
            point["graph_db"], abs=0.03
        )
