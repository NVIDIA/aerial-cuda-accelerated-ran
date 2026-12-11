<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# gpu3gppchan source

This directory contains the C++20 and CUDA implementation of the
`gpu3gppchan` library. Link-level TDL and CDL fading is GPU-only. The
system-level UMa, UMi, and RMa channel models are available in both GPU and
CPU modes. The library also provides GPU OFDM processing and Gaussian-noise
generation.

## Layout

| Path | Responsibility |
| --- | --- |
| `gpu3gppchanApi.hpp` | Primary C++ facade for the system-level channel model. |
| `gpu3gppchan.cpp`, `gpu3gppchanCommon.*` | Facade implementation and shared utilities. |
| `gpu3gppchanDataset.hpp`, `hdf5hpp.hpp` | Dataset descriptions and HDF5 helpers used by examples and verification flows. |
| `config_reader.hpp` | YAML reader for the configurations under `../config/`. |
| `fastFadingCommon.*`, `fading_chan.*` | Common fast-fading machinery and the combined link-level channel. |
| `tdl_chan_src/` | GPU Tapped Delay Line models and profile tables. |
| `cdl_chan_src/` | GPU Clustered Delay Line models and profile tables. |
| `sls_chan_src/` | CPU and GPU system-level UMa, UMi, and RMa topology, mobility, large- and small-scale fading, antenna handling, and ISAC extensions. |
| `ofdm_src/` | GPU OFDM modulation and demodulation. |
| `gauNoiseAdder.*` | GPU additive white Gaussian noise generation. |

## System-level random fields

`sls_chan_src/sls_chan_crn.*` owns the Gaussian values used by the large-scale
parameters. `SystemLevelConfig.spatial_consistency_level` selects their storage
and sampling behavior before channel construction:

| Level | Behavior |
| --- | --- |
| 0 | Independent site–UE values generated and cached upfront per drop; no spatial grid or FFT workspace. Values follow the link during mobility. |
| 1 | Spatial grids with one indoor layer shared across floors. |
| 2 (default) | Spatial grids with an independent indoor layer per occupied floor. |

`SpatialCrnFields` owns CPU arrays in CPU mode, or per-field device allocations
and a device pointer table in GPU mode. It retains sampling metadata and uses
temporary FFT resources during generation. Destruction synchronizes
pending GPU work and releases the owned allocations. The channel's advancing
per-link Philox states are managed separately.

All levels retain Table 7.5-6 LSP cross-correlation and sharing across co-sited
sectors. Separate cached banks cover LOS, NLOS, and indoor states, so changing
state selects that state’s existing values. Sensing reference points and SPSTs
have separate cache entries. `reset()` regenerates the values for a new drop.
Level 0 does not provide spatial evolution of these random values. The existing
`enable_per_tti_lsp` option still controls which geometry-dependent quantities
are recomputed.

For levels 1 and 2, CPU and GPU generators use a padded circulant
embedding of `exp(-r/d_cor)` on the one-metre grid. The GPU implementation
uses cuFFT; the CPU reference uses a fixed-order radix-two FFT with weights
precomputed once per generation and a small tile for contiguous column
transforms. The tile and weight tables are temporary and included in the
reported CPU FFT workspace. Seed/drop identities and the covariance are
unchanged; floating-point roundoff can differ from the former strided FFT.
Meaningful negative covariance eigenvalues are rejected. Field variance is set by the
covariance, rather than by normalizing the empirical RMS of each drop.
Bilinear sampling includes an analytic variance correction between nodes.
The Table 7.5-6 Cholesky transformation still supplies LSP cross-correlation;
spatial correlations of its mixed outputs can combine multiple field scales.

At level 2, indoor fields are independent per occupied floor. Floor identity follows the deployment's three-metre convention:
`floor(z/3)`, so UT heights 1.5, 4.5, and 7.5 metres select floors 0, 1,
and 2. External indoor coordinates must use this convention too. Outdoor
fields have no floor dimension. An all-outdoor drop retains one fallback
indoor layer for later indoor updates on floor 0. Construction and `reset()`
prepare all occupied indoor UT and sensing-SPST floors before channel updates.
External UE heights supplied at construction are included automatically; a
separate floor configuration is not needed. A sorted floor-ID array maps each
prepared floor to its field banks, with matching metadata uploaded in GPU mode.
Floor banks remain fixed until the next configuration/reset: an update to an
unprepared floor is rejected rather than allocating or rebuilding fields.
Recreate the public `statisChanModel` with the updated external coordinates
before using another floor. Low-level `slsChan` users can instead apply
`setup(updatedExternalConfig)` and then `reset()`. Reset alone regenerates
fields for the current internal locations; it does not reread changed external
coordinates. Explicit `run()` location updates are checked
before changing time or UE state. Existing prepared floors can be visited
without regenerating fields.

Field identities include seed, drop, site, propagation category, floor,
and parameter. They do not depend on allocation/generation order. The GPU
uses Philox subsequences separate from the advancing link RNG; CPU field
generation has its own seeded engine. CPU and GPU realizations need not be
bit-identical. Seeded outputs differ from the former convolution/XORWOW model.

`SystemLevelConfig.crn_fft_memory_budget_gib` limits GPU FFT working storage
per random-field owner. It accepts integer GiB values from 1 through 65535 and
defaults to 32. Set it before channel construction through C++, Python, or
`system_level.crn_fft_memory_budget_gib` in YAML. The budget includes the complex
noise buffer, real spectrum, validation flag, and cuFFT scratch workspace.
Oversized fixed buffers are rejected during construction. The
cuFFT plan has automatic allocation disabled; its actual scratch requirement
is checked before allocating field banks, device metadata, or FFT buffers during
each regeneration. The limit does not include the
retained fields, metadata, or other channel buffers, and does not guarantee
that sufficient device memory is currently free. Increase the configured budget
only when enough device memory is available, reduce map bounds, or use level 0
when FFT storage exceeds the budget. CPU FFT sizing is unchanged; level 0 does
not allocate FFT buffers. GPU FFT plans, noise/spectrum buffers, validation
storage, and scratch are scoped to each `regenerate()` call and released after
the caller's stream completes, including on errors. A later reset recreates
them; ordinary CIR/CFR updates use only the retained fields and metadata.
HDF5 output records the configured budget.

Host validation rejects unprepared level-2 indoor floors before updates.
An unchecked `CrnView::sample` request with a missing floor or invalid indoor
height returns NaN on CPU/GPU instead of reading the first floor's field.
Levels 0 and 1 retain their floor-independent/shared-floor behavior.

At levels 1 and 2, field storage without propagation-delay fields is
`sites * (13 + 6 * floor_layers) * nx * ny * sizeof(float)`. With propagation
delay enabled, replace the field count by `15 + 7 * floor_layers`. Level 1
always has one floor layer. At level 0, storage is
`sites * 19 * link_points * sizeof(float)` (22 instead of 19 when propagation
delay is enabled), with no FFT workspace. For communications, `link_points`
is the UT count (at least one); sensing adds three background reference points
and one entry per SPST. These are payload sizes per CPU or GPU implementation.
Generation prints field payload, retained FFT workspace (zero), temporary
generation workspace, metadata, pinned host staging, and link-RNG allocation
sizes. `memoryUsage().workspaceBytes` counts retained FFT storage;
`generationWorkspaceBytes` reports its temporary requirement, including actual
FFT scratch after generation (fixed buffers only before the first generation).
Pinned staging is reused for asynchronous GPU
metadata uploads and spectrum validation; its size equals the metadata size
and it is allocated only during configuration/reset. CPU generation does not
allocate pinned staging. These sizes exclude allocator overhead, FFT-library internals,
and CIR/CFR/signal buffers. GPU FFT buffers are reused across fields within
one regeneration and released before returning; CPU FFT workspace is also
temporary. Reset recreates the GPU FFT resources. This reduces memory held
between resets; the initialization peak still includes fields plus FFT
working storage. Measure process peak GPU memory separately when benchmarking.

Legacy O2I setting 4 uses a site/UT-specific indoor-loss draw, shared across
co-sited sectors, instead of the UT-wide building-loss cache. Modern
Table 7.4.3-2 building loss and car loss remain UT-specific. The legacy
UT-wide distance/loss fields remain in the public aggregate for compatibility;
the link path loss contains the applied legacy draw. Antenna element
coordinates include horizontal/vertical panel offsets, using the same y-z
panel plane for communication and ISAC paths.

Directional and supplied antenna-element patterns use nearest-neighbor lookup
of their one-degree gain tables. Zenith and azimuth are rounded to the nearest
whole degree for this lookup, giving up to half a degree of quantization per
axis. This is an intentional precision/performance tradeoff. Ray angles and
geometric phase calculations retain floating-point angles.

## Shared model equations

`sls_chan_src/sls_chan_model_math.cuh` contains ordinary inline free functions
for equations and antenna coordinates used by multiple CPU, GPU, ISAC, and
regression paths. CUDA host/device annotations let those paths use the same
formula. The `gpu3gppchan::detail` namespace marks implementation helpers; it
does not introduce a class or allocate state. Existing caller-side wrappers
retain calibration range checks and diagnostics where needed.

## Change guidance

- Keep C++ code at C++20 and CUDA code at CUDA 17.
- Add a source file to `GPU3GPPCHAN_SRC` in `CMakeLists.txt`; merely placing it
  in this directory does not compile it.
- Keep model constants next to their model (`tdl_pdp_table.h`,
  `cdl_dpa_table.h`, or `sls_table.h`) and identify their specification source.
- Keep native regression sources under `../examples/`, alongside demonstration
  programs. Validate behavior through their CTest entries or the orchestration
  scripts under `../test/`.
