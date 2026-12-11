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

# %% [markdown]
# <!--
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# -->
#
# # Advanced
#
# This tutorial runs the baseline scheduler with full-buffer downlink traffic,
# CSI-RS feedback, SRS sounding and Chase HARQ. Device, precision and channel
# selection use the library defaults.
#
# The small scenario has three cells, three UEs per cell, eight BS antenna ports,
# two UE antenna ports and 20 MHz bandwidth. It demonstrates configuration and
# result inspection; it is not a reference performance measurement.
#
# Public baseline runs require downlink TDD with CSI-RS and SRS feedback, and support
# full-buffer and finite-file traffic. Special-slot sounding is not implemented. See
# the scheduler guide for algorithm details, the feedback guide for warmup, report
# reuse and measurement assumptions, and the traffic guide for packet accounting.

# %% [markdown]
# ## 1. Imports

# %%
from dataclasses import replace

import matplotlib.pyplot as plt

import aerial_sls as sls

# %% [markdown]
# ## 2. Configure the simulation
#
# The baseline scheduler combines a UE's wideband CSI-RS CQI with SRS channel
# measurements obtained at the gNB. TDD reciprocity supplies the downlink beam
# directions from SRS, even though this simulation carries no uplink payload.
#
# At 30 kHz subcarrier spacing, slots last 0.5 ms. The `DDDSU` pattern provides
# downlink slots for payload and CSI-RS, a guard slot, and an uplink slot for SRS.
# The CSI-RS period is 160 ms for this example; the library default is 10 ms.
# The SRS period is 5 ms, with an offset of four slots so occasions fall in U slots.

# %%
sim = sls.Simulation(
    scene=sls.Scene(
        num_tiers=0,
        num_ues_cell=3,
        bs_ant=(2, 2),
        bs_subarray=(1, 1),
        ue_ant=(1, 1),
    ),
    csi=(
        sls.Csi(
            type="csirs",
            max_rank=2,
            cqi_granularity="wideband",
            availability_rate_ms=160.0,
            offset_slots=0,
        ),
        sls.Csi(type="srs", max_rank=2, availability_rate_ms=5.0, offset_slots=4),
    ),
    scheduler=sls.Scheduler(algorithm="baseline", allocation_size_rbs=16, num_threads=1),
    harq=sls.Harq(mode="chase"),
    traffic=sls.Traffic(model="full_buffer"),
    phy=sls.Phy(bandwidth_mhz=20, subcarrier_spacing_khz=30, receiver_num_threads=1),
    sim=sls.SimConfig(
        duplex="TDD",
        direction="dl",
        tdd_pattern="DDDSU",
        num_slots=11,
        seed=7,
    ),
)

# %% [markdown]
# ## 3. Run and inspect the results
#
# The eleven-slot run includes downlink reception, MU scheduling and SRS signaling.
# HARQ retransmissions, when needed, retain their original transport-block
# parameters. Select `sls.Harq(mode="ir")` for incremental redundancy or
# `sls.Harq(mode="off")` to disable retransmissions.

# %%
results = sim.run()
print(results.summary())

# %% [markdown]
# The throughput distribution shows delivered payload per UE. The layer histogram
# shows how many spatial layers were scheduled together on occupied allocations.

# %%
figure = results.downlink.plot()
plt.show()

# %% [markdown]
# ## 4. Check feedback timing
#
# Report history uses zero-based wall-clock slot indices. This short run records
# CSI-RS at slot 0 and SRS at slot 4. Warmup prepares the initial reports at slot
# -1; that initialization is not part of the public occasion history. Between
# occasions, the scheduler reuses the latest available report.

# %%
print(results.feedback.occasion_slots)
assert results.feedback.occasion_slots == {"csirs": (0,), "srs": (4,)}
assert results.uplink is None

# %% [markdown]
# A 160 ms CSI-RS period corresponds to 320 slots. To observe the next report,
# start a new simulation with `num_slots=325`; the expected CSI-RS occasions are
# slots 0 and 320. SRS occasions remain spaced by ten slots, starting at slot 4.
#
# The 20 MHz configuration schedules 48 PRBs as three nominal allocations of
# 16 PRBs. At 100 MHz the same allocation size gives 272 scheduled PRBs and
# 17 nominal allocations. These are measurement-grid counts; the scheduler
# determines each contiguous transmission's physical start and width.

# %% [markdown]
# ## 5. Run finite-file traffic
#
# Reuse the radio configuration above and replace the traffic block for each run.
# Both runs use 512-KiB packets and the same seed. Arrival rates of 5 and 1,000
# packets/s per UE illustrate sparse and saturated traffic. Each run lasts
# 300 slots, or 150 ms at 30 kHz subcarrier spacing.

# %%
for arrival_lambda in (5.0, 1000.0):
    finite_sim = replace(
        sim,
        traffic=sls.Traffic(model="nfb", arrival_lambda=arrival_lambda, file_size_bytes=512 * 1024),
    )
    finite_results = finite_sim.run(num_slots=300)
    files = finite_results.downlink.traffic
    assert files is not None
    print(arrival_lambda, files.summary())
    print("completed-file latencies [s]:", files.completion_latencies())

# %% [markdown]
# Completion latency includes only packets whose entire payload was acknowledged.
# A short run can have no completed packets; the summary still reports delivered
# bits and the queued or in-flight payload remaining when the run ends.

# %% [markdown]
# The parameter reference describes the available settings. The results guide
# describes the payload, scheduling and feedback outputs used above.
