<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# gpu3gppchan configurations

This directory contains YAML inputs for the system-level stochastic channel
example, calibration runners, and parameter sweeps. Link-level configuration is
not supported here yet; use the direct APIs in the `tdl_chan` or `cdl_chan`
examples instead. A configuration is data: placing a new YAML file here does
not add it to the regression matrix automatically.

## Configuration sections

The configurations use a common top-level shape:

| Section | Contents |
| --- | --- |
| `system_level` | Scenario, site/sector/UT topology, mobility, LOS behavior, and ISAC target settings. |
| `simulation` | Carrier, bandwidth, subcarrier spacing, execution mode, and memory controls. |
| `antenna_panels` | Base-station, UT, and sensing antenna-panel geometry. |
| `test_bench` | Iteration count, random seed, precision, and example-runner controls. |

`../src/config_reader.hpp` maps the model sections into the C++ configuration
types. `../examples/sls_chan/sls_chan_ex.cpp` additionally reads the
`test_bench` section.

## Mechanical and electrical downtilt

Mechanical mounting and electrical steering are independent antenna settings.
Both accept fractional angles; positive elevation-down angles point downward
and negative angles point upward. Configure them before constructing the channel.

```yaml
antenna_panels:
  panel_0:
    mechanical_downtilt_deg: 5.5
    antenna_virtual_enable: true
    antenna_virtual_size: [1, 1, 1, 1, 2]
    antenna_virtual_steering_deg: [7.25, 0.0]
    antenna_virtual_coe: -1
```

This fragment uses 5.5-degree mechanical mounting and 7.25-degree electrical
steering relative to the mounted panel. Keep the existing physical `ant_size`
and choose compatible output-port dimensions. Electrical steering requires
multiple spatial elements within each port. The general communications example
uses two vertical elements per polarization and exports two BS ports.

`mechanical_downtilt_deg` sets the BS mounting angle for generated cells, which
use `panel_0`. Any finite angle is accepted, including negative and fractional
values. Omit the key or use `null` to retain the legacy generated-cell defaults:
12 degrees for UMa/UMi and 10 degrees for RMa. Explicit
`external_config.cell_config` entries own their mounting orientations; their
`ant_panel_orientation[0]` takes precedence over this default. For an
electrical-only setup, set the mechanical angle to zero.

The same settings are available through the public APIs. In Python, set
`AntPanelConfig.mechanical_downtilt_deg` to a finite float or `None` for the
legacy default. In C++, set `AntPanelConfig::mechanicalDowntiltDeg` to a finite
float or NaN for the legacy default. Explicit per-cell mounting remains
available through `CellParam::antPanelOrientation` in C++ and
`CellParam.ant_panel_orientation` in Python.

Electrical `antenna_virtual_steering_deg` contains
`[elevation_down_deg, azimuth_deg]` in panel-local coordinates. The C++ field is
`AntPanelConfig::antennaVirtualSteeringDeg`; Python uses
`AntPanelConfig.antenna_virtual_steering_deg`. Use `antenna_virtual_coe: -1` to
generate normalized weights from the steering angles; an explicit coefficient
array supplies its own weights. The legacy YAML value `-1` or `[-1, -1]` means
no electrical steering; the direct APIs accept any finite steering angles.

The communications YAML examples select zero mechanical tilt and 12-degree
electrical downtilt. TR 38.901 Table 7.8-1 expresses the UMa/UMi calibration
angle as 102-degree zenith steering; Table 7.8-2 Config 1 inherits it. These are
example settings, not restrictions on the API. The phase-2 example retains its
supported single-panel geometry and eight output ports.

The UAV ISAC calibration configurations retain the single dual-polarized
isotropic antennas specified by Tables 7.9.6.1-1 and 7.9.6.2-1. They do not use
electrical steering. The general ISAC example also retains its antenna setup;
antenna virtualization is currently unsupported with monostatic ISAC.

## Building penetration loss

For RMa, `system_level.o2i_building_penetr_loss_ind` accepts only `0` (disabled)
or `1` (low-loss). Values `2` (mixed low/high-loss) and `3` (high-loss) are
rejected during construction, including all-outdoor and empty-UT configurations.
TR 38.901 clause 7.4.3.1, below Table 7.4.3-2, limits RMa to the low-loss model;
`0` is the implementation's switch to disable building loss. Setting `4` remains
restricted to legacy UMa/UMi simulations below 6 GHz.

## Spatial consistency and memory

Set `system_level.spatial_consistency_level` before constructing a channel:

| Value | LSP random values | Storage |
| --- | --- | --- |
| `0` | Independent across site–UE links; cached upfront and reused as a UE moves. | Small per-link arrays; no spatial grids or FFT workspace. |
| `1` | Correlated across horizontal locations; indoor floors share one layer. | Spatial grids; temporary FFT workspace during generation. |
| `2` (default) | Correlated across horizontal locations; each occupied indoor floor has independent fields. | Full-map grids per occupied indoor floor; temporary FFT workspace during generation. |

All modes keep LSP cross-correlation and sharing across co-sited sectors.
`reset()` starts a new drop and regenerates values. Level 0 caches separate
LOS/NLOS/indoor banks; a state change selects a cached bank. Repeated updates
reuse the draws. Level 0 provides no spatial evolution of those draws, while
`enable_per_tti_lsp` independently controls geometry-dependent LSP updates.
Levels 0 and 1 are memory-saving approximations to the full floor model.
Only values `0`, `1`, and `2` are accepted; an omitted key selects `2`.

For communications, level 0 stores `sites * UTs * 19 * 4` bytes of random
values, or `sites * UTs * 22 * 4` when propagation delay is enabled. Level 1
stores `sites * (13 + 6) * nx * ny * 4` bytes, or
`sites * (15 + 7) * nx * ny * 4` with propagation delay. Level 2 replaces
`6`/`7` by `6 * F`/`7 * F`, where `F` is the number of occupied floor layers
(at least one). Each additional occupied floor therefore adds
`sites * 6 * nx * ny * 4` bytes, or `sites * 7 * nx * ny * 4` with propagation
delay. Every floor bank spans the full map, including areas with no indoor UEs;
this preserves coverage as UEs and sensing points move horizontally.

For example, the built-in seven-site, three-sector UMa layout at 500 m ISD has
a 1445-by-1501 grid. With eight occupied floors and propagation delay enabled,
level 2 stores 497 grids: 4.31 GB (4.02 GiB), adding about 405 MiB for each
additional occupied floor. Co-sited sectors share these grids. Level 1 uses one
indoor layer and stores 1.34 GB (1.24 GiB) in the same layout, while sharing
indoor random fields across floors.

These formulas count only the stored random values. Generation also needs:

- **FFT workspace:** padded noise and covariance-spectrum arrays plus FFT
  scratch memory. Buffers and GPU FFT plans are reused across fields within
  one `regenerate()` call and released before it returns, including on errors.
  A later reset recreates them. CPU FFT buffers are also temporary. Level 0
  needs no FFT workspace.
- **Metadata:** field pointers, correlation distances, and the floor-ID list
  used to select the right bank of random values.
- **Pinned host staging (GPU mode):** reusable CPU memory for asynchronous
  metadata uploads and spectrum-status readback.

Initialization prints stored random values, retained FFT workspace (zero),
temporary FFT generation workspace, metadata, and pinned host staging separately.
Releasing FFT storage reduces memory held between resets; initialization still
needs the fields and temporary FFT workspace together. CIR/CFR buffers and other
allocations are separate from these counts.

Set `system_level.crn_fft_memory_budget_gib` to bound GPU FFT buffers and
cuFFT scratch space before allocating them:

```yaml
system_level:
  spatial_consistency_level: 2
  crn_fft_memory_budget_gib: 32
```

The budget defaults to 32 GiB and accepts integers from 1 through 65535; zero
does not disable the guard. Retained CRN fields, metadata and other channel
buffers are additional. A larger budget permits larger FFTs but does not reserve
device memory or change the generated fields. Set the same field on the C++ or
Python `SystemLevelConfig` before constructing the channel. CPU generation and
level 0 allocate no GPU FFT buffers.

Initial external indoor UE heights are included automatically when preparing
floor banks. At level 2, recreate the public channel object with updated external
coordinates before moving to an unprepared floor. The low-level `slsChan` API
also supports `setup(updatedExternalConfig)` followed by `reset()`; reset alone
does not reread external coordinates. The floor-to-bank mapping stays fixed
between resets. See the
[source README](../src/README.md#system-level-random-fields) for sensing cache
entries and the three-metre floor convention.

## Toroidal mobility wrap-around

Set `system_level.enable_ue_mobility_wraparound: 1` to use a periodic 1-, 7-,
or 19-site 3GPP hexagonal map (also called a torus). Here, “torus” means that
copies of the original finite service map tile the plane: after a UE crosses
an outer service edge, the model translates it to the equivalent coordinate in
the original cluster's union of nominal site-service hexagons.
Each physical UE-to-cell link uses its nearest virtual cell image for distance
and angles. The model refreshes that UE's geometry-dependent large-scale
quantities at a re-entry and keeps its current cluster/ray realization; other
UEs that did not cross a seam this TTI are unaffected.

`system_level.isd` controls built-in site placement, distance-derived drop
bounds, external-topology validation, UE/ST wrapping, and nearest virtual-cell
link geometry. Omit it or set it to `-1` to select the scenario default:
UMa 500 m, UMi 200 m, or RMa 1732 m. Explicit values must be finite and
supported by the implementation: UMa and UMi 200–500 m inclusive, or RMa
1000–5000 m inclusive. The UMa evaluation range follows TR 38.901 Table 7.2-1,
Note 1. UMi distances other than 200 m and RMa distances other than 1732 or
5000 m are custom evaluation layouts.
A `WARNING` with the uppercase scenario name (`UMA`, `UMI`, or `RMA`) is emitted
when the configured distance differs from the nominal value (UMa 500 m,
UMi 200 m, RMa 1732 or 5000 m); the configured distance is still honored. C++ and Python
`SystemLevelConfig.isd` use the same `-1` default sentinel; the resolved distance is available as topology `ISD` in diagnostic
outputs. An explicit unsupported value raises a validation error.

For `external_config.cell_config`, set `site_id` on every cell. It identifies
the physical site, so all co-sited sectors use the same value and each cell's
value must equal `cid / n_sector_per_site`. With wrap-around enabled, the site
coordinates must be the built-in 3GPP layout or a translated, unrotated
equivalent. IDs must be the contiguous range `0` through `n_site - 1`;
`site_id: 0` must be the central site because it establishes the lattice
origin. The remaining IDs select positions in the built-in ring order. The
configured lattice is validated before wrap-around is enabled.

With `system_level.enable_ue_mobility_wraparound: 0` (the default), UE
coordinates are not bounded or redirected by wrap-around. Set
`system_level.enable_st_mobility_wraparound: 1` to apply the same
original-service-map rule to sensing-target coordinates.

## Files

| File | Intended use |
| --- | --- |
| `statistic_channel_config.yaml` | General UMa baseline and parameter-sweep input. |
| `statistic_channel_config_phase1.yaml` | UMa phase-1 calibration input. |
| `statistic_channel_config_phase2.yaml` | UMa phase-2 calibration input. |
| `statistic_channel_config_isac.yaml` | ISAC example input. |
| `statistic_channel_config_isac_phase1.yaml` | ISAC phase-1 target calibration input. |
| `statistic_channel_config_isac_phase1_background.yaml` | ISAC phase-1 background calibration input. |
| `statistic_channel_config_isac_phase2.yaml` | ISAC phase-2 target calibration input. |
| `statistic_channel_config_isac_phase2_background.yaml` | ISAC phase-2 background calibration input. |

## Usage

Run a configuration with the standalone SLS example:

```bash
build/examples/sls_chan/sls_chan_ex \
  config/statistic_channel_config.yaml
```

Run the maintained calibration matrix through its owning test entry point:

```bash
test/run_cicd_calibration.sh
```

Keep configurations reproducible and synthetic. Do not put real user names,
host names, addresses, credentials, or other identifying data in these files.
Local backup files and generated experiment variants are not regression inputs
unless a test runner explicitly selects them; keep them out of commits unless
they are intentionally reviewed additions.

## Mobility, model validity and unsupported controls

`system_level.force_ut_speed` is `[indoor, outdoor]` in **km/h**. Each entry
accepts `-1` for its default or a nonnegative override, including zero. The
terrestrial defaults are `[3, 60]` for RMa and `[3, 3]` for UMa/UMi. RMa's
speed split is a deployment assumption, not a speed requirement of TR 38.901.
Aerial UEs use the outdoor override or their existing 160 km/h default.

The native/Python default for `o2i_car_penetr_loss_ind` is `1`, applying basic
in-car loss to RMa outdoor terrestrial users; indoor users retain building
loss, and aerial UEs receive no car loss. An explicit YAML/API value `0`
disables car loss. Existing YAML files that set `0` retain that choice.

`allow_model_extrapolation` defaults to `1` to permit finite geometry beyond
scenario applicability, including distant interfering links. Set it to `0`
to enforce the scenario's distance, BS-height and UT-height limits. Numerical
inputs must remain finite; carrier frequency is limited to 0.5–30 GHz for
RMa and 0.5–100 GHz for UMa/UMi. Extrapolated deployments are not calibrated
models. `enable_near_field_effect` and `enable_non_stationarity` currently
accept only `0`; aerial fast-fading alternatives accept only `3`.

System-level reference times use double-precision seconds in the native and
Python APIs and H5 exports. Doppler integrates the
piecewise-constant GCS velocity before applying each velocity update and uses
bounded phase arguments on CPU and GPU. A time rewind (a `run()` reference
time earlier than the previous one) starts a new phase epoch: Doppler
displacement restarts at the pre-update velocity multiplied by the new reference
time, and each link's LOS state and link parameters are redrawn, as they are for an explicit `utNewLoc` update. A rewind therefore
does not reproduce the channel previously generated at that time. This retains the existing fixed-cluster approximation: coherent
cluster evolution and spatially correlated LOS transitions are not provided.
CPU execution supports CIR/CFR modes 0–3; mode 4 requires GPU execution.

Aerial UEs must be outdoor (`aerial_ue_indoor_ratio=0`); their initial heights
must be in [1.5, 300] m. `run()` requires a finite nonnegative reference time,
at most one velocity per UT, and either no location update or a complete
location vector. Numerical safety limits apply even with extrapolation enabled:
BS heights must exceed 1 m, UT heights must be at least 1 m, and BS/UT
separation must be nonzero.

A rejected published update restores clocks, UE trajectory, host phase state,
selection and random generators. Cluster buffers and device phase mirrors are
regenerated/refreshed on retry, which requests a full LOS/LSP redraw. Outputs
from a failed call must be discarded; CIR/CFR writes already completed before
a later execution failure are not restored. Fix the input and rerun before
reading channel outputs. The retry does not preserve the pre-error channel
realization.
