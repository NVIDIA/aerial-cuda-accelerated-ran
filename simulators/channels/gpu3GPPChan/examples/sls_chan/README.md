<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# System-level channel example

`sls_chan_ex` is a YAML-driven example and exploration executable for the
GPU/CPU 3GPP system-level stochastic channel model. It creates a UMa, UMi, or
RMa topology, advances UE mobility once per TTI, and generates a distinct
channel for every selected sector-to-UE link. It is not a MAC scheduler or a
complete network simulator.

For component build and environment setup, see the top-level
[gpu3gppchan README](../../README.md). For every configuration key, see the
[configuration guide](../../config/README.md).

## Build and run

Build and run inside the Aerial container. For an SDK build (recommended):

```bash
cd /opt/nvidia/cuBB
./testBenches/phase4_test_scripts/build_aerial_sdk.sh --targets gpu3gppchan_examples

SDK_BUILD_DIR="${GPU3GPPCHAN_SDK_BUILD_DIR:-build.$(uname -m)}"
SLS_CHAN_EX="${SDK_BUILD_DIR}/simulators/channels/gpu3GPPChan/examples/sls_chan/sls_chan_ex"
CONFIG_PATH="simulators/channels/gpu3GPPChan/config/statistic_channel_config.yaml"
"${SLS_CHAN_EX}" "${CONFIG_PATH}"
```

For a standalone component build (optional):

```bash
cd /opt/nvidia/cuBB/simulators/channels/gpu3GPPChan
bash tooling/build.sh

BUILD_DIR="${GPU3GPPCHAN_STANDALONE_BUILD_DIR:-build.$(uname -m)}"
SLS_CHAN_EX="${BUILD_DIR}/examples/sls_chan/sls_chan_ex"
CONFIG_PATH="config/statistic_channel_config.yaml"
"${SLS_CHAN_EX}" \
  "${CONFIG_PATH}"
```

Set `SLS_CHAN_EX` to the executable from the build you selected, then run
`"${SLS_CHAN_EX}" -h` for command-line help.

Use `-d <suffix>` to emit HDF5 snapshots at TTI 0, halfway through the run,
and the final TTI:

```bash
"${SLS_CHAN_EX}" -d wrap_trace "${CONFIG_PATH}"
```

`-d` consumes the next non-option argument as its suffix, so always provide a
suffix before the configuration path. Output files are written to the current
directory and are named like
`slsChanData_7sites_1uts_TTI1_wrap_trace_seed0.h5`.

## Components and data flow

| Component | Responsibility |
| --- | --- |
| [`sls_chan_ex.cpp`](sls_chan_ex.cpp) | Reads the example-only `test_bench` section, creates the CUDA stream when needed, warms up the model, then calls `run()` once per TTI. |
| [`ConfigReader`](../../src/config_reader.hpp) | Maps YAML into `SystemLevelConfig`, `SimConfig`, `LinkLevelConfig`, and `ExternalConfig`. |
| [`slsChan`](../../src/sls_chan_src/sls_chan.cuh) | Builds topology, advances mobility, calculates large-scale link parameters, creates small-scale clusters/rays, and generates CIR/CFR output. |
| Large-scale path | Calculates distance, LOS state, LOS angles, path loss, penetration loss, shadow fading, and other LSPs per site-to-UE link. Co-sited sectors share these site-level parameters. |
| Small-scale path | Uses the LSPs to create clusters, rays, phases, antenna response, and the per-sector CIR/CFR. |
| `activeCell` / `activeUt` | Select real sector-to-UE links for which CIR/CFR buffers are generated. Empty selectors mean all sectors and all UEs. |
| HDF5 dump | Saves topology, `linkParams`, `clusterParams`, active-link mappings, and any requested CIR/CFR data for inspection. |

The public integration facade is
[`statisChanModel`](../../src/gpu3gppchanApi.hpp). It exposes `run()`, CIR/CFR
getters, host-side link/cluster snapshots, and path-loss statistics to C++
callers.

### Configuration sections

`config/statistic_channel_config.yaml` is the baseline input.

| YAML section | Purpose |
| --- | --- |
| `system_level` | Scenario, site/sector/UE topology, mobility, LOS behavior, LSP behavior, and optional ISAC settings. |
| `simulation` | Frequency, bandwidth, PRBs, snapshots, CPU/GPU mode, CIR/CFR mode, and memory ownership. |
| `antenna_panels` | BS and UE panel geometry, orientation, and element patterns. |
| `test_bench` | `n_tti`, continuous-fading mode, and the reproducible random seed for this executable. |
| `external_config` | Optional deterministic cell and UE locations, velocities, antenna settings, and sensing targets. |

The example derives TTI duration from subcarrier spacing as
`0.001 / (sc_spacing_hz / 15e3)` seconds. It first calls `run(0, ...)` to
warm up the model, then performs the configured `n_tti` calls.

## Toroidal UE mobility wrap-around

Enable UE wrap-around under `system_level`:

```yaml
enable_ue_mobility_wraparound: 1
```

The default is `0`, which leaves UE motion unbounded: a UE may continue beyond
the original layout without being remapped. The optional
`enable_st_mobility_wraparound` flag applies the same rule to sensing targets.

When enabled, the model uses a periodic hexagonal map, not independent
rectangular x/y modulo operations. Copies of the original finite service map
tile the plane, so a UE crossing an outer edge re-enters at the equivalent
coordinate. The canonical UE domain is the union of the original cluster's
nominal site-service hexagons: the UE remains in that physical service map
until it crosses one of its outer edges.

```text
unwrapped UE coordinate
        │
        ▼
inside original site-service map?
        │
        ├── yes: retain coordinate
        │
        └── no: equivalent hexagonal-lattice re-entry
        │
        ▼
canonical UE coordinate in the original service map
        │
        ├── every real cell selects its nearest virtual image
        ▼
distance / angles / path loss update, then CIR/CFR generation
```

### Supported layouts

Wrap-around requires one of the regular built-in 3GPP layouts:

- 1 site (`n_site: 1`)
- 7 sites (`n_site: 7`)
- 19 sites (`n_site: 19`)

For `external_config.cell_config`, every sector at a site must be co-located
and the sites must form the built-in hexagonal layout or a translated,
unrotated copy. Site IDs must be contiguous, with site ID `0` at the central
site. Invalid site counts, numbering, or arbitrary cell coordinates fail fast
rather than silently using invalid wrap geometry.

`system_level.isd` selects the topology and wrap-around lattice spacing.
Omit it or use `-1` for the scenario default (UMa 500 m, UMi 200 m,
RMa 1732 m). Explicit supported distances are UMa/UMi 200–500 m inclusive
and RMa 1000–5000 m inclusive. Non-nominal distances (UMa other than 500 m,
UMi other than 200 m, RMa other than 1732 or 5000 m) emit a `WARNING`
labeled `UMA`, `UMI`, or `RMA`. Non-nominal UMi and RMa distances are
custom evaluation layouts. External site coordinates must match
the selected spacing.

### Runtime semantics

- Built-in mobility first integrates the UE velocity, then retains it while
  it is inside the original cluster's union of site-service hexagons. A UE
  that leaves an outer service edge is translated by the hexagonal lattice to
  its equivalent re-entry coordinate in that same map. This is a coordinate
  convention, not a serving-sector handover decision.
- An API caller may provide `utNewLoc` as an **unwrapped** location sample;
  it is canonicalized in the same way. Because `run()` cannot distinguish an
  arbitrary REM/teleport sample from a continuous path sample, an explicit
  `utNewLoc` redraws LOS and regenerates dependent LSP/cluster state. A
  velocity-only update advances the current position and receives the
  seam-preserving mobility behavior below.
- For every real UE-to-cell link, the CPU and GPU large-scale paths choose the
  nearest virtual copy of that physical cell. That coordinate is used for
  2D/3D distance, LOS angles, path loss, and antenna direction.
- A virtual image is not another transmitter. For an interference calculation,
  sum each real scheduled sector once; wrap-around only corrects that sector's
  geometry.
- At a built-in or velocity-driven seam crossing, geometry-dependent
  large-scale values are refreshed.
  `pathloss` and shadow fading may change after actual UE movement; they are
  not expected to be identical at adjacent TTIs.
- The current LOS state and cluster/ray realization are retained for those
  continuous seam crossings. This is the intended periodic small-scale
  approximation for this model.

The original-service-map UE convention and seven-image geometry follow the
minimum-image/toroidal approach shown in
[MathWorks' NR wrap-around example](https://www.mathworks.com/help/5g/ug/nr-interference-modeling-with-toroidal-wrap-around.html)
and [ITU-R M.2101](https://www.itu.int/dms_pubrec/itu-r/rec/m/R-REC-M.2101-0-201702-I!!PDF-E.pdf).
[3GPP TR 38.901](https://www.etsi.org/deliver/etsi_tr/138900_138999/138901/19.04.00_60/tr_138901v190400p.pdf)
normally treats wrapping copies as separate sites for channel generation; the
cluster/ray reuse at a seam is an explicit project-level approximation.

## Verify a seam crossing

The focused unit test validates 7- and 19-site physical service-map
retention and outer-edge re-entry, enabled and disabled behavior, and YAML
parsing. Its full channel-model path uses a 19-site topology through `run()`:

```bash
SDK_BUILD_DIR="${GPU3GPPCHAN_SDK_BUILD_DIR:-build.$(uname -m)}"
cmake --build "${SDK_BUILD_DIR}" --target gpu3gppchan_wraparound_mobility_test -- -j8
ctest --test-dir "${SDK_BUILD_DIR}" --output-on-failure \
  -R '^gpu3gppchan_wraparound_mobility$'

# Run the matching GPU path when a CUDA device is available.
ctest --test-dir "${SDK_BUILD_DIR}" --output-on-failure \
  -R '^gpu3gppchan_wraparound_mobility_gpu$'

"${SDK_BUILD_DIR}"/simulators/channels/gpu3GPPChan/examples/sls_chan_wraparound/gpu3gppchan_wraparound_mobility_test
```

The GPU CTest uses the same 19-site seam scenario and skips cleanly on a
runner with no CUDA device.

Its 19-site outer-service-edge trace verifies this relationship:

```text
unwrapped candidate:  (0.000, 1255.000)
lattice vector A:     (866.025, 2000.000)
canonical re-entry:   (-866.025, -745.000)

canonical re-entry + A = unwrapped candidate
```

For a full-channel integration check, configure one deterministic UE near an
outer physical service edge, run with `-d`, and inspect successive HDF5
snapshots:

```bash
h5dump -d /topology/utParams/loc_x <tti0.h5>
h5dump -d /topology/utParams/loc_y <tti0.h5>
h5dump -d /topology/utParams/loc_x <tti1.h5>
h5dump -d /topology/utParams/loc_y <tti1.h5>

h5dump -d /linkParams -s 0 -c 1 <tti0.h5>
h5dump -d /linkParams -s 0 -c 1 <tti1.h5>

h5diff -q <tti0.h5> <tti1.h5> /clusterParams /clusterParams
```

The wrapped coordinate plus its selected lattice vector must equal the
unwrapped candidate. `linkParams` should show updated distance/path-loss
values, while the final `h5diff` should report no change to `clusterParams`
for a seam-only transition. Defining `SHOW_TRAJECTORY` at compile time logs
the unwrapped coordinate, canonical coordinate, and lattice winding per UE.

## Inter-cell interference

The channel model creates one CIR/CFR per selected real sector-to-UE link; it
does not choose a serving cell, schedule PRBs, assign transmit power, or sum
interference. A caller performs that last step for sectors that overlap in
time and frequency:

```text
I(u, r) = sum over scheduled non-serving sectors c and layers l of
          P(c, r, l) * |w(u)^H * H(c, u, r) * v(c, r, l)|^2

SINR(u, r) = S(u, r) / (I(u, r) + N(u, r))
```

Use the per-sector CFR (`getFreqChanPrbg()` or `getFreqChanSc()`) for a
beamforming-aware calculation. For a large-scale-only estimate, use
`dump_pl_sf_ant_gain_stats()` and sum received powers in linear units. Do not
apply path loss a second time when using the generated CIR/CFR: it is already
contained in the channel coefficients.
