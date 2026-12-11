<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# TDL/CDL Channel Verification

This document describes how the Tapped Delay Line (TDL) and Clustered Delay Line (CDL) channel models are verified against a reference implementation using H5 dumps from the GPU channel examples.

## Overview

The verification lane performs five checks:

1. **Dump**: The C++ examples (`tdl_chan_ex`, `cdl_chan_ex`) run the GPU channel and write H5 files containing configuration, random seeds, and channel outputs (CIR, CFR, signals).
2. **Reference verification**: Python scripts read those H5 files, recompute the channel using the same inputs (config + random seeds) with a reference implementation, and compare against the GPU outputs.
3. **Customized CDL verification**: A 1-cell/8-UE CDL-C case checks requested per-link AOD/ASD values and external pathloss.
4. **Repeatability**: Independent equal-seed TDL and CDL runs must produce byte-identical random state and CIR coefficients.
5. **Focused regressions**: The runner invokes `test_tdl_cdl.py` for antenna matrices, statistical K, CLI errors, and numerical boundaries.

The reference logic is a Python port of the MATLAB verification scripts (`verify_tdl.m`, `verify_cdl.m`) in `5GModel/nr_matlab/test/`.

## Prerequisites

- Built channel examples: the component build's `examples/` directory must contain `tdl_chan/tdl_chan_ex` and `cdl_chan/cdl_chan_ex`. In an SDK build this is normally `build.<arch>/simulators/channels/gpu3GPPChan/examples/`.
- Python 3 with `numpy`, `h5py`, and `pytest` for the verification suite. The runner detects
  the Aerial venv inside the container and active `python`/`python3` on a host:
  ```bash
  python -m pip install -r simulators/channels/gpu3GPPChan/tooling/requirements.txt
  ```

## How to Run Verification

### Automated: run test → dump H5 → verify (per config)

The recommended CI entry point builds the examples unless `--skip-build` is
supplied, runs the quick matrix plus full D/E and simplified A10/D10/D30 cases, and aggregates all reference, customized
CDL, repeatability, and focused pytest results:

```bash
# From /opt/nvidia/cuBB inside the Aerial container
CUDA_VISIBLE_DEVICES=<gpu-index> \
./simulators/channels/gpu3GPPChan/test/run_tdl_cdl.sh \
    --build-dir /opt/nvidia/cuBB/build.x86_64/simulators/channels/gpu3GPPChan \
    --skip-build
```

Remove `--skip-build` to rebuild the two examples. Add `--keep-h5` to retain
successful H5 output.

The script `run_tdl_cdl_verify.sh` runs multiple cell/UE/mode combinations. For each configuration it:

1. Runs **TDL** example with `-d` (dump H5), then verifies only the TDL H5 files just produced.
2. Runs **CDL** example with `-d`, then verifies only the CDL H5 files just produced.

So each config follows: **run test → dump H5 → verify immediately**.

Both quick and full runs add one 1-cell/1-UE, 2×2, mode-2 case per
TDL-D, TDL-E, CDL-D and CDL-E profile. These check CIR, CFR and processed
samples against the NumPy reference. D/E verify every saved TTI even with
`--tti0-only`, so the specular phase evolution is checked as well.
The examples accept `-P D` or `-P E`; TDL uses `-a` for the full PDP.
Three additional TDL runs cover the fixed TS 38.141-2 profiles TDLA10, TDLD10
and TDLD30, checking all saved TTIs. The D cases use the tabulated initial LOS
matrices from TS 38.101-4 Annex B.1 as their reference. Use `-P D -S 10` or
`-P D -S 30` without `-a` to select simplified D. Simplified E is undefined.

Custom K-factor regression cases are part of this same runner: full TDL/CDL
D/E at −10, 0 and 10 dB in FP32 and FP16. Each saved TTI checks the full CIR,
CFR and processed samples against the reference with §7.7.6 scaling. The
dispatcher also checks the exported native powers for the requested whole-channel
K and unit total power, and checks RMS delay spread within half a sample of
the requested value. Seven invalid selections exercise A–C, simplified TDL,
nonfinite values and finite numeric overflow. No separate test executable is used.

```bash
# From simulators/channels/gpu3GPPChan, point -b to the component examples directory
./util/tdl_cdl_verification/run_tdl_cdl_verify.sh \
    -b /opt/nvidia/cuBB/build.x86_64/simulators/channels/gpu3GPPChan/examples

# Fewer configs (quick)
./util/tdl_cdl_verification/run_tdl_cdl_verify.sh -b <component-build>/examples -q

# Verify only TTI0 H5 files (canonical; TTI2/3 may show higher error)
./util/tdl_cdl_verification/run_tdl_cdl_verify.sh -b <component-build>/examples -t
```

**Options**

| Option | Description |
|--------|-------------|
| `-b, --build-dir DIR` | **Required.** Directory containing `tdl_chan_ex` and `cdl_chan_ex`. |
| `-o, --out-dir DIR` | Directory for H5 output (default: `build-dir/chan_verify_h5`). |
| `-s, --sdk-dir DIR` | SDK root for Python verifier scripts (default: script dir parent). |
| `-p, --python PATH` | Python interpreter (default: `$PYTHON_BIN`, Aerial venv in the container, otherwise active `python`/`python3`). |
| `-n, --ntti N` | Number of TTIs per run (default: 4). H5 are saved at TTI 0, n/2, n-1. |
| `-q, --quick` | Four base configs: 1c1u 4×4 modes 0/1, 2c1u 2×2 mode 1, and 2c2u 4×4 mode 0; plus full D/E and simplified A10/D10/D30. |
| `-t, --tti0-only` | Verify only `*TTI0.h5` for the original cases; full D/E and simplified A10/D10/D30 always verify all saved TTIs. |
| `-h, --help` | Print usage. |

For custom K-factor cases, the automated runner passes `--expected-k-factor-db`
to the verifier separately from the H5 file. This requires matching K metadata
and checks the exported powers against the independently requested value.

Delay spreads in dump names preserve the exact float setting, so fractional
spreads such as 30.1 and 30.9 ns produce distinct files. Exact integer spreads
retain their original spelling (for example, `D30`).

Full TDL-D/E dumps include `_full` in the basename to distinguish simplified
profiles. Custom TDL/CDL K-factor dumps include `_K<value>` with enough digits
to round-trip the float setting. Existing A-C names without an override stay
unchanged.

### Focused TDL/CDL checks

The original `run_tdl_cdl_verify.sh` runner includes these checks automatically,
using the same examples directory and Python interpreter as the H5 verification.
It requires pytest and writes `pytest.xml` under the output directory; use
`--junit-xml FILE` to choose another report location. The CI wrapper delegates
to this runner, so manual and CI runs execute the same checks.

To run only the focused checks after building the examples:

```bash
GPU3GPPCHAN_EXAMPLES_DIR="$PWD/simulators/channels/gpu3GPPChan/build.ci.$(uname -m)/examples" \
    simulators/channels/gpu3GPPChan/python/.venv/bin/python -m pytest -q \
    simulators/channels/gpu3GPPChan/util/tdl_cdl_verification/test_tdl_cdl.py
```

Set `GPU3GPPCHAN_EXAMPLES_DIR` to the examples directory of your configured build.
Missing binaries fail the tests.
The checks cover omitted CLI defaults, distinct K-factor/profile-kind/fractional-spread dump names,
independently requested K values, supported K boundaries, rejected out-of-range
inputs, conflicting CDL flags, and half-sample delay boundaries. They also
compare all 16 simplified-D antenna combinations at both delay spreads and in
both link directions, and estimate
first-tap K from an ensemble of independent SISO links. Coefficients use the
exported tap map after that map is independently checked against the physical
delays within half a sample, allowing float32 arithmetic uncertainty at bin
boundaries.

In MATLAB with built MEX files on the path, the optional narrowing checks are:

```matlab
runtests('simulators/channels/gpu3GPPChan/util/tdl_cdl_verification/test_mex_k_factor.m')
```

### Standalone: verify existing H5 files

You can run the unified Python verifier on any H5 file produced by the examples:

```bash
python3 simulators/channels/gpu3GPPChan/util/tdl_cdl_verification/verify_tdl_cdl.py \
    path/to/tdlChan_1cell1Ue_4x4_*_TTI0.h5 \
    path/to/cdlChan_1cell1Ue_4x4_*_TTI0.h5
python3 simulators/channels/gpu3GPPChan/util/tdl_cdl_verification/verify_tdl_cdl.py \
    path/to/tdlChan_*.h5 path/to/cdlChan_*.h5 --verbose
```

Optional arguments:

- `--verbose`: Print per-link error details.
- `--tti TTI_IDX`: Force TTI index (otherwise parsed from filename).

## Test Modes (CIR vs CFR)

The examples support three run modes, which determine what channel outputs are generated and verified:

| Mode | Description | What is verified |
|------|-------------|------------------|
| **0** | CIR only (time domain) | Time-domain channel taps, FIR indices/power, optional tx/rx signals |
| **1** | CIR + CFR on PRBG | Same as 0 + frequency channel on PRB groups |
| **2** | CIR + CFR on SC and PRBG | Same as 1 + frequency channel on subcarriers |

So mode 0 is CIR-only; modes 1 and 2 add CFR (on PRBG, and on SC+PRBG respectively).

## What Gets Verified

For each link (cell, UE), the Python reference:

- Reads from H5: config (delay profile, antennas, numerology, etc.), random seeds (e.g. `thetaRandLink*` for TDL, `phiRandLink*` / `rayCouplingRandLink*` for CDL), and GPU outputs.
- Rebuilds the reference channel (PDP, Doppler, antenna mapping, etc.) using the same formulas as the MATLAB reference.
- Compares reference vs GPU for:
  - **TDL**: FIR non-zero indices and power, time-domain channel, (optional) frequency channel on PRBG/SC, (optional) rx signal.
  - **CDL**: Same structure; CDL uses cluster/ray parameters (DPA/PCP) and antenna field calculations.

Pass/fail is based on max absolute error thresholds (e.g. &lt; 0.002 for FP32, &lt; 0.015 for FP16 in the TDL reference).

For schema-version-1 CDL dumps, `verify_cdl.py` reconstructs coefficients from
the saved `cdlRayAnglesDeg` realization. The angle realization itself is
independently checked by `analyze_cdl_angles.py`. Older dumps without this
dataset fall back to the DPA ordering used by `verify_cdl.m` and the CUDA
implementation.

## Customized CDL Angles and Pathloss

Every quick or full run includes a focused CDL-C configuration with one cell,
eight UEs, two BS antennas, and one UE antenna. The eight requested AOD means
are evenly spaced across the sector:

```text
-52.5, -37.5, -22.5, -7.5, 7.5, 22.5, 37.5, 52.5 degrees
```

All links request a 5-degree ASD. `analyze_cdl_angles.py --strict` checks all
four angle components (AOA, AOD, ZOA, ZOD) for every link, including requested
means and spreads, scale factors, cluster centers, and per-ray angles. A
successful run reports `32/32 link-component checks passed`.

The runner generates the same channel twice with the same seed: once with zero
external pathloss and once with per-link pathloss of 0, 5, ..., 35 dB. For link
pathloss `L`, the attenuated CIR must match the reference CIR multiplied by
`10^(-L/20)`. A successful run reports `8/8 links passed`.

## Equal-Seed Repeatability

`verify_repeatability.py` compares independent mode-0 TDL and CDL H5 runs made
with the examples' fixed seed `0`. It requires byte-identical shapes, data
types, and values for:

- TDL: `thetaRandLink*` and `timeChan`.
- CDL: `phiRandLink*`, `rayCouplingRandLink*`, and `timeChan`.

The reported random-state count is the number of H5 datasets, not the number
of seeds. The current CI check uses one seed; adding a small fixed seed matrix
requires exposing the presently hard-coded example seed through their command
lines.

## H5 File Naming

H5 files are named by config and options, for example:

- **TDL**: `tdlChan_<cells>cell<ues>Ue_<tx>x<rx>_A30_dopp5_cfo200_runMode<mode>_freqConvert1_scSampling1_FP32_swap0_TTI<n>.h5`
- **CDL**: `cdlChan_<cells>cell<ues>Ue_<nBsAnt>x<nUeAnt>_A30_dopp10_cfo200_runMode<mode>_..._TTI<n>.h5`

TTI index (e.g. `TTI0`, `TTI2`) can be parsed from the filename; the verifier uses it to align the time reference when recomputing the channel.

## Reference Implementation and Common Code

- **verify_tdl_cdl.py** – Unified command-line entry point that dispatches each H5 file to its matching verifier.
- **verify_tdl.py** – TDL verification implementation (Python port of `verify_tdl.m`). Uses simplified 38.141 or full 38.901 power delay profiles, including the D/E specular components.
- **verify_cdl.py** – CDL verification implementation (Python port of `verify_cdl.m`). Uses 38.901 CDL DPA/PCP tables (profiles A–E) and antenna field calculations.
- **verify_repeatability.py** – Exact equal-seed comparison of random state and CIR coefficients.
- **verify_chan_common.py** – Shared helpers: PDP/DPA/PCP data, H5 complex read, CFR-from-CIR, antenna pattern, filename parsing, result printing.
- **../analyze_cdl_angles.py** – Strict customized angle realization and external-pathloss verification.

MATLAB originals:

- `5GModel/nr_matlab/test/verify_tdl.m`
- `5GModel/nr_matlab/test/verify_cdl.m`

## TTI0-Only Verification

TTI0 (first TTI) verification usually matches the reference very closely. Later TTIs (TTI2, TTI3) can show larger errors due to accumulated phase over time; the logic is the same. Use `-t` / `--tti0-only` in the shell script to verify only `*TTI0.h5` and get a clean pass for the canonical case.

## Summary Output

At the end of `run_tdl_cdl_verify.sh` you get:

```
==============================================
Summary
----------------------------------------------
  TDL runs   : 4 total, 4 passed, 0 failed
  CDL runs   : 5 total, 5 passed, 0 failed
  Verify     : 9 total, 9 passed, 0 failed
  Repeatable : 1 total, 1 passed, 0 failed
----------------------------------------------
  All runs   : 9 total, 9 passed, 0 failed
  Run fail rate  : 0% (0/9)
  Verify fail rate: 0% (0/9)
----------------------------------------------
  H5 files in: <out_dir>
==============================================
```

- **TDL/CDL runs**: Total configs attempted, how many passed/failed (C++ example exit code).
- **Verify**: Total H5 files verified, how many passed/failed (reference comparison).
- **Repeatable**: Equal-seed TDL/CDL repeatability suite status.
- **Run/Verify fail rate**: Percentage of failures over total.
