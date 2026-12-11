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
# # Introduction
#
# Step-by-step tour of the public API, following the block design:
# **Scene (geometry) → blocks → Simulation (orchestrator) → results**.
# Run cells in order; each section builds on the previous one.
#
# Topology: `num_tiers=1` — 7 sites, 21 cells, 210 UEs, 10 slots.
# Backend: auto selects `gpu3gpp` when CUDA and its package are available.
# Channel resolution is PRBG; runtime uses CUDA and float32 / complex64.
# HARQ is chase-combining; CSI is CSI-RS feedback.
#
# The saved notebook outputs were generated with cu3gppchan 0.1.3 and the former
# 200 m UMa default; rerun with gpu3gppchan 0.1.7 and the current 500 m default.

# %% [markdown]
# ## 1. Setup & blocks
#
# A runtime context selects the simulation's GPU and precision. `float32` /
# `complex64` are the defaults, so we only pass the device. Matplotlib uses 200 DPI
# so figures remain sharp when the notebook is rendered in the documentation.
# Every block is optional and has a sensible default — we pick a few non-defaults
# (PRBG channel resolution, chase HARQ, CSI-RS feedback) to show the knobs.

# %%
import matplotlib.pyplot as plt

import aerial_sls as sls

plt.rcParams["figure.dpi"] = 200

runtime = sls.RuntimeContext(device="cuda")
channel = sls.Channel(model="UMa", freq_granularity="prbg")
harq = sls.Harq(mode="chase", max_retx=3)
csi = sls.Csi(type="csirs")
scheduler = sls.Scheduler()
traffic = sls.Traffic(model="full_buffer")
phy = sls.Phy(
    bandwidth_mhz=100,
    subcarrier_spacing_khz=30,
)

# %% [markdown]
# ## 2. Scene — pure geometry
#
# `num_tiers=1` → 7 sites, 21 cells; `num_ues_cell=10` → 210 UEs total.
# The BS / UE antenna panels are Scene knobs too — here we set them explicitly
# (a 12×8 BS UPA = 96 elements, a 1×2 UE UPA = 2 elements). `print(scene)`
# summarizes the whole geometry once UEs are dropped.

# %%
scene = sls.Scene(
    num_tiers=1,
    num_ues_cell=10,
    bs_ant=(12, 8),  # BS UPA: 12×8 = 96 elements
    ue_ant=(1, 2),  # UE UPA: 1×2 = 2 elements
)
scene.drop_ues(seed=42)
print(scene)

# %% [markdown]
# The following views show the site layout, UE positions, and serving-link
# azimuths. The arrows point from each serving BS toward its UEs.

# %%
ax = scene.plot_layout()

# %%
ax = scene.plot_ues(orientations=True, legend=True)

# %% [markdown]
# ## 3. Compose the simulation
#
# `Simulation` wires the scene + blocks into the fixed topology.

# %%
sim = sls.Simulation(
    scene,
    channel=channel,
    harq=harq,
    csi=csi,
    scheduler=scheduler,
    traffic=traffic,
    phy=phy,
    runtime=runtime,
)

# %% [markdown]
# ## 4. Channel drop & inspection
#
# `gen_drop` runs TR 38.901 Steps 2-9 (path loss, shadow fading,
# cluster/ray parameters → initial H). `verbose=True` prints the drop-generation
# wall-clock time (saved by the simulation and surfaced in the final results).
# `print(sim.drop)` summarizes every field (shape + min/mean/max); the mean
# column is also available programmatically via `sim.drop.mean()`.

# %%
sim.gen_drop(seed=0, verbose=True)
print(sim.drop)

# %% [markdown]
# The first two plots color UEs by wideband SINR and path loss. The channel
# plots then show the initial frequency response, power-delay profile, spatial
# covariance, and the Doppler-evolved channel at slot 10.

# %%
ax = sim.plot_ues(color_by="sinr")

# %%
ax = sim.plot_ues(color_by="pathloss")

# %%
fig = sim.plot_channel_drop(ue_id=0)

# %%
fig = sim.plot_channel_slot(ue_id=0, slot=10)

# %% [markdown]
# ## 5. Run the slot loop
#
# `gen_drop` is reused if already called; `gen_slot` (Steps 10-12, Doppler)
# runs internally every slot. `verbose=True` prints stage timing, a per-slot
# progress bar, and the total slot-loop time (s and s/slot).
#
# The gpu3gpp backend streams channel data during `gen_drop` and leaves `drop.H`
# released to limit peak memory. When `run` starts, a new chunk supplies CSI
# warmup; the slot loop then regenerates each channel chunk through `gen_slot`.

# %%
results = sim.run(num_slots=10, verbose=True)
downlink = results.downlink
assert downlink is not None

# %% [markdown]
# The main directional tensors retain the trial dimension:
#
# | Field | Shape | Unit |
# |---|---|---|
# | `cell_tbs` | `(trials, cells, slots)` | bit |
# | `user_tbs` | `(trials, UEs)` | bit |
# | `num_layers` | `(trials, allocations, cells, slots)` | — |

# %% [markdown]
# ## 6. Results — plots and KPIs
#
# Common wall-clock metadata lives on `results`; each simulated direction has a
# `LinkResults` object at `results.downlink` or `results.uplink`. Selecting the
# direction explicitly also works unchanged when a later run contains both links.
#
# `downlink.plot()` shows the per-UE throughput CDF + MU-MIMO layer histogram.
# `plot_harq_timeline` is the scheduler map — how many PRBGs each UE won per slot
# (the proportional-fair rotation; dark = not scheduled that slot).
# `print(results)` shows shapes, timing (gen_drop + slot loop), and the KPI table.

# %%
fig = downlink.plot()

# %%
ax = downlink.plot_harq_timeline(ue_ids=[0, 1, 2, 5, 10, 20])

# %% [markdown]
# The scheduler frequency-space grid shows the completed allocation for one cell
# and slot. Frequency bins with the same decision are joined, while each physical
# layer remains a separate tile. A UE keeps the same color across scheduler plots.

# %%
ax = downlink.plot_scheduler_grid(slot=0, cell=0)

# %% [markdown]
# The printed candidate report shows the stored order, raw scores, and buffers
# before frequency allocation for that same cell and slot. The Transmissions column
# describes the prepared slot candidates, not the completed scheduling outcome.

# %%
downlink.print_scheduler_priorities(slot=0, cell=0)

# %%
downlink.summary()

# %% [markdown]
# Wall-clock throughput divides delivered bits by the complete simulated
# duration, including slots in which that direction is inactive. In this FDD
# downlink example every slot is active, so the active-slot rate would be the
# same value.

# %%
print("slot types:", "".join(results.slot_types))
print(f"downlink duty cycle: {downlink.duty_cycle:.1%}")
cell_mbps = downlink.cell_throughput().mean() / 1e6
print(f"wall-clock cell throughput: {cell_mbps:.1f} Mbps")

# %% [markdown]
# `drop.H` remains released, but channel plots still work because they regenerate
# the requested slot on demand.

# %%
print(sim.drop)
fig = sim.plot_channel_slot(ue_id=0, slot=10)

# %%
print(results)

# %% [markdown]
# ## 7. One-liner
#
# The minimal example uses automatic runtime/backend selection and PRBG channels.

# %%
sls.Simulation(
    sls.Scene(num_tiers=1, num_ues_cell=10),
    channel=sls.Channel(freq_granularity="prbg"),
).run(num_slots=10, verbose=True).summary()
