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

"""Aerial SLS example run: TDD, periodic CSI-RS, HARQ, and KPI summary.

Uses gpu3gpp; needs a compatible CUDA GPU and `uv sync` on Linux or Windows.
"""

# %%
import aerial_sls as sls

sim = sls.Simulation(
    sls.Scene(num_tiers=1, num_ues_cell=10),
    channel=sls.Channel(backend="gpu3gpp", model="UMa", freq_granularity="prbg"),
    phy=sls.Phy(bandwidth_mhz=100, tx_power_dbm=44.0),
    harq=sls.Harq(mode="chase", max_retx=3),
    csi=sls.Csi(type="csirs", availability_rate_ms=5.0),
    scheduler=sls.Scheduler(),
    traffic=sls.Traffic(model="full_buffer"),
    sim=sls.SimConfig(duplex="TDD", direction="dl", tdd_pattern="DDDSU"),
)

# %%
results = sim.run(num_slots=10, verbose=True)
results.summary()
