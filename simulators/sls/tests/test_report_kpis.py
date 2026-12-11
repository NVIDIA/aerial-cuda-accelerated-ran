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

"""Report/KPI surface — characterization tests on a real tiny run."""

from __future__ import annotations

import math

import aerial_sls as sls
from aerial_sls import RuntimeContext
from aerial_sls.loader import load_blocks
from aerial_sls.results import SimResults


def _tiny_results() -> SimResults:
    blocks, sim_cfg, _ = load_blocks(
        None,
        overrides={
            "scene.num_tiers": 0,
            "scene.num_ues_cell": 1,
            "simulation.num_slots": 2,
            "simulation.seed": 42,
        },
    )
    sim = sls.Simulation(**blocks, sim=sim_cfg, runtime=RuntimeContext(device="cpu"))
    sim.gen_drop(seed=sim_cfg.seed)
    return sim.run(num_slots=sim_cfg.num_slots)


def test_summary_fields_finite_on_tiny_run() -> None:
    stats = _tiny_results().summary()
    for field in ("p5", "p50", "p95", "mean"):
        assert math.isfinite(getattr(stats.ue_throughput_mbps, field))
        assert math.isfinite(getattr(stats.cell_throughput_gbps, field))
        assert math.isfinite(getattr(stats.cell_slot_rate_gbps, field))
    assert math.isfinite(stats.mean_scheduled_layers) and stats.mean_scheduled_layers >= 0.0
    assert stats.mean_scheduled_ues_per_cell >= 0.0
