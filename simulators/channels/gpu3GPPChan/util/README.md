<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# gpu3gppchan utilities

This directory contains reusable analysis, inspection, comparison, and
verification helpers plus calibration reference data. User-facing setup and
build entry points live in `../tooling/`; regression and calibration
runners live in `../test/`.

## Analysis and inspection helpers

| File | Purpose |
| --- | --- |
| `analysis_channel_stats.py` | Analyze multi-seed UMa and ISAC H5 results, compare them with reference distributions, and generate CDF plots and KS statistics. |
| `generate_report.py` | Generate the final suite PDF/HTML report, scaling figures, CSV measurements and optional ZIP. Also supports manual regeneration; see `../test/README.md` for automatic timing capture and measurement definitions. |
| `analysis_UE_stats.py` | Analyze UE-level topology and channel statistics. |
| `compare_cpu_vs_gpu.py` | Compare CPU and GPU channel-model H5 outputs statistically. |
| `verify_subcluster_coupling.py` | Check the TR 38.901 sub-cluster coupling invariant in an H5 result. |
| `visualize_topology.py` | Plot channel-model topology data. |
| `verify_wraparound_trajectory.py` | Run a seeded-random GPU UMi ring-1 wrap-around experiment, verify min-image distance/path loss and small-scale reuse, and plot all UE trajectories. |

### GPU wrap-around trajectory verification

Run the reproducible 7-site / 21-cell / 210-UE / 10,000-TTI experiment from
inside the Aerial container after building the Python extension:

```bash
cd /opt/nvidia/cuBB
SDK_BUILD_DIR="${GPU3GPPCHAN_SDK_BUILD_DIR:-build.$(uname -m)}"
CCACHE_DISABLE=1 cmake --build "${SDK_BUILD_DIR}" --target gpu3gppchan_python_setup -- -j8

/opt/nvidia/cuBB/simulators/channels/gpu3GPPChan/python/.venv/bin/python \
  /opt/nvidia/cuBB/simulators/channels/gpu3GPPChan/util/verify_wraparound_trajectory.py \
  --output-dir /tmp/gpu3gppchan-wraparound-7site-210ue
```

The script uses continuous, velocity-driven mobility and deliberately does not
pass `ut_new_loc` for each TTI, because caller-provided locations have
teleport semantics. A fixed seed selects different headings and edge positions
while guaranteeing coverage of all 18 outer physical service-map edges. Its
independent oracle keeps native UE coordinates in the original cluster's
service map: the union of the seven individual physical site hexagons. A UE
crosses an *outer physical hexagon edge*, then the equivalent external/mirror
point is translated back into that union. This matches the mobile-station
treatment in the [MathWorks toroidal wrap-around example](https://www.mathworks.com/help/5g/ug/nr-interference-modeling-with-toroidal-wrap-around.html):
the UE remains in the original cell cluster while virtual gNB images supply
the wrapped distance geometry.

It produces `wraparound_trajectories.png`, an explicit exit-to-re-entry
`wraparound_seam_map.png`, complete native and unwrapped traces in
`wraparound_trajectory.npz`, native seam events in `wrap_events.csv`, and
`validation_summary.json` with service-map membership, min-image d2d/d3d,
path-loss, cluster/ray-state, heading-range, and outer-edge-coverage checks.
`wrap_events.csv` records each UE's random heading and pre-exit, mirror, and
re-entry coordinates. The single-UE plot uses solid lines for positions in the
physical service map and dashed lines only for the external/mirror
continuation.

## Calibration data

- `3gpp_calibration_phase{1,2}.json` contains the UMa calibration references.
- `3gpp_calibration_isac_uav_phase{1,2}.json` contains the ISAC UAV references.
- `CALIBRATION_GUIDE.md` describes the current calibration workflow.

Calibration entry points are documented in `../test/README.md`. In particular,
`../test/run_cicd_calibration.sh` is the batch interface.

## Python dependencies

The shared dependency source of truth is `../tooling/requirements.txt`:

```bash
python -m pip install -r simulators/channels/gpu3GPPChan/tooling/requirements.txt
```

The shell runners choose system `python3` inside the Aerial container and
the active `python`/`python3` on a host. Set `PYTHON_BIN` for an explicit
override; activate a user-created venv before running if isolation is desired.
