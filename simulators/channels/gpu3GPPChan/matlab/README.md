<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# gpu3gppchan MATLAB / Octave MEX Wrappers

Persistent MEX interfaces for the GPU-accelerated TDL, CDL, and SLS channel models.
All three use a **create / run / destroy** pattern: the channel object is created
once (expensive) and then reused across TTIs (cheap).

Both **MATLAB** and **GNU Octave** are supported using the same source files.

## Threading

Call a MEX gateway only from the MATLAB or Octave main execution thread. Channel
handles and the wrapper registries are not synchronized, so concurrent calls
from background workers or parallel tasks are unsupported.

## Prerequisites

| Component | MATLAB | Octave |
|-----------|--------|--------|
| Runtime | R2022b or later | 6.x+ (`sudo apt install octave`) |
| Dev tools | Included with MATLAB | `sudo apt install octave-dev` (`mkoctfile`) |
| CUDA Toolkit | 13.3.x, 13.4.x or 13.5.x | 13.3.x, 13.4.x or 13.5.x |
| CMake | 3.25+ | 3.25+ |
| GPU | SM 8.0+ (Ampere / Hopper) | SM 8.0+ |

The standard build command below builds the `gpu3gppchan` library and its MEX
wrappers together. On an Ubuntu host, first install both the Octave runtime and
its MEX development tools:

```bash
sudo apt-get install -y octave octave-dev
command -v octave
command -v mkoctfile
```

Installing `octave` alone is enough to run `.m` files, but not enough to build
the `.mex` wrappers; `octave-dev` supplies `mkoctfile` and the required headers.

## Building

```bash
# From the gpu3GPPChan component root
cd simulators/channels/gpu3GPPChan
BUILD_DIR="build.$(uname -m)" # Example build.<arch> directory.
bash tooling/build.sh --matlab

# Expected outputs
ls "$BUILD_DIR"/matlab/mex_{tdl,cdl,sls}_chan.mex*
```

Or manually:

```bash
cd simulators/channels/gpu3GPPChan
BUILD_DIR="build.$(uname -m)" # Example build.<arch> directory.
cmake -S . -B "$BUILD_DIR" -DACAR_GPU3GPPCHAN_BUILD_MATLAB=ON
cmake --build "$BUILD_DIR"
```

CMake tries MATLAB first. If MATLAB is not found, it falls back to Octave's
`mkoctfile --mex` automatically.

`build.$(uname -m)` is the standalone script's default and is only an example
of a `build.<arch>` directory. If you configure another build directory, use
that directory consistently in the commands below.

The CMake or `tooling/build.sh --matlab` workflow is the supported way to
build these wrappers. Do not invoke `mex` or `mkoctfile` manually: CMake adds
the CUDA, CCCL, HDF5, and gpu3gppchan dependencies required by each backend.

## MEX Functions

All three MEX functions use the same command pattern:

```matlab
h = mex_xxx('create', ...)    % create channel (expensive, done once)
[out, info] = mex_xxx('run', h, refTime)  % run per-TTI (cheap)
mex_xxx('destroy', h)         % free GPU resources
mex_xxx('destroy_all')        % free all handles (also runs on clear mex)
```

### `mex_tdl_chan` — TDL Channel

```matlab
h = mex_tdl_chan('create', nCell, nUe, nBsAnt, nUeAnt, ...
                 delayProfile, delaySpread, maxDopplerShift, ...
                 scSpacingHz, randSeed)
[cir, info] = mex_tdl_chan('run', h, refTime)
mex_tdl_chan('destroy', h)
```

**Create inputs:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `nCell` | scalar | Number of cells |
| `nUe` | scalar | Number of UEs per cell |
| `nBsAnt` | scalar | Number of BS antennas |
| `nUeAnt` | scalar | Number of UE antennas |
| `delayProfile` | char | `'A'`--`'E'` full TR 38.901 profiles; this MEX interface sets `useSimplifiedPdp = false` |
| `delaySpread` | scalar | Delay spread in nanoseconds |
| `maxDopplerShift` | scalar | Maximum Doppler shift in Hz |
| `scSpacingHz` | scalar | Subcarrier spacing in Hz (e.g. `30e3` for mu=1) |
| `randSeed` | scalar | Random seed for reproducibility |
| `kFactorDb` | optional trailing scalar | Whole-channel LOS-to-total-diffuse ratio in dB for full D/E; omit to retain table powers |

**Run outputs:**

- `cir` — 5-D complex double array: `cir(tap, bsAnt, ueAnt, batch, link)`
- `info` — struct with `nLink`, `nBatch`, `nBsAnt`, `nUeAnt`, `firNzLen`, `cirSize`, `runMs`, `ttiLenSec`

### `mex_cdl_chan` — CDL Channel

```matlab
h = mex_cdl_chan('create', nCell, nUe, bsAntSize, ueAntSize, ...
                 delayProfile, delaySpread, maxDopplerShift, ...
                 scSpacingHz, randSeed)
[cir, info] = mex_cdl_chan('run', h, refTime)
mex_cdl_chan('destroy', h)
```

Same as TDL except antenna configuration uses 5-element vectors
`[M_g, N_g, M, N, P]` per 3GPP TR 38.901 Section 7.3:

- `bsAntSize` — e.g. `[1 1 1 2 2]` gives 4 BS antennas
- `ueAntSize` — e.g. `[1 1 2 2 1]` gives 4 UE antennas
- `delayProfile` — `'A'`--`'E'`; D/E use the standard LOS/diffuse power split.

Both MEX `create` calls accept an optional `kFactorDb` after `randSeed`.
For full D/E it applies TR 38.901 §7.7.6 power scaling and delay-spread
renormalization. A–C reject a K-factor override since they are NLOS-only.
Omitting it preserves existing behavior.

### `mex_sls_chan` — System-Level Stochastic Channel

```matlab
h = mex_sls_chan('create', configFile, randSeed)
[cir_coe, cir_delay, cir_ntaps, info] = mex_sls_chan('run', h, refTime)
pl_sf = mex_sls_chan('dump_pl_sf', h)
pl_sf_ant_gain = mex_sls_chan('dump_pl_sf_ant_gain', h)
mex_sls_chan('destroy', h)
```

**Create inputs:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `configFile` | string | Path to YAML config file (see `config/` directory) |
| `randSeed` | scalar | Random seed for reproducibility |

**Run outputs:**

- `cir_coe` — 5-D complex double array: `cir_coe(tap, bsAnt, ueAnt, snapshot, activeLink)`
- `cir_delay` — 2-D `uint16` array: `cir_delay(tap, activeLink)`
- `cir_ntaps` — `uint16` vector containing the active tap count for each link
- `info` — struct with topology, antenna, timing, run-mode, and optional CFR data

Pathloss and shadowing are returned separately by `dump_pl_sf` as the 2-D double
array `pl_sf(cell, ut)`. The antenna-gain-adjusted values are available through
`dump_pl_sf_ant_gain`.

## Quick Start

### Octave

```bash
# From the gpu3GPPChan component root. Set CUDA_HOME to the toolkit installed
# on the host; the example below matches a CUDA 13.5 installation.
cd simulators/channels/gpu3GPPChan
BUILD_DIR="build.$(uname -m)" # Example build.<arch> directory.
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-13.5}
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$BUILD_DIR/src:$CUDA_HOME/lib64:/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
octave --path "$PWD/$BUILD_DIR/matlab"
```

Set `LD_LIBRARY_PATH` before launching Octave. If Octave is already running,
exit it, export the variables in the host shell, and launch it again.

Then inside Octave:

```matlab
which mex_tdl_chan
which mex_cdl_chan
which mex_sls_chan

run('matlab/examples/demo_tdl.m')
run('matlab/examples/demo_cdl.m')
addpath('matlab/examples')
demo_sls()
```

`demo_cdl.m` and `demo_sls.m` write PNG figures to `gpu3gppchan_demo_output/`
in the current directory, including during headless execution. Set
`GPU3GPPCHAN_DEMO_OUTPUT_DIR` to select another output directory.

On a headless server, suppress plot windows before running the demos:

```matlab
set(0, 'defaultfigurevisible', 'off')
```

The TDL and CDL examples are scripts and use `run(...)`. `demo_sls.m` defines a
function, so add its directory to the path and call `demo_sls()` directly.

### MATLAB

Before launching MATLAB, set the required environment variables in your shell.
Use `matlab/run_matlab.sh` instead of invoking `matlab` directly. The launcher
preloads Ubuntu's system `libcurl.so.4` only for the MATLAB process. This is
required because the system HDF5 library expects the `CURL_OPENSSL_4` symbol
version, which MATLAB's bundled `libcurl.so.4` does not provide.

```bash
# From the gpu3GPPChan component root
# The default build.<arch> directory is shown; use the actual configured path.
export GPU3GPPCHAN_STANDALONE_BUILD_DIR="$PWD/build.$(uname -m)"
BUILD_DIR="$GPU3GPPCHAN_STANDALONE_BUILD_DIR"
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-13.5}
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$BUILD_DIR/src:$CUDA_HOME/lib64:/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

matlab/run_matlab.sh
```

With no arguments, the launcher runs `demo_tdl.m`, `demo_cdl.m`, and
`demo_sls.m` in MATLAB batch mode with figure windows disabled. MATLAB exits
with a nonzero status if a demo fails. To open an interactive MATLAB session
with the same libcurl workaround, use:

```bash
matlab/run_matlab.sh --interactive
```

Explicit MATLAB arguments are forwarded unchanged, for example
`matlab/run_matlab.sh -batch "disp(version)"`.

The launcher preserves an existing `LD_PRELOAD`. MATLAB R2022b and older may
also require the system libstdc++; in that case launch it with:

```bash
export LD_PRELOAD="/usr/lib/$(gcc -print-multiarch)/libstdc++.so.6"
matlab/run_matlab.sh
```

Do not add the system libcurl preload globally to `.bashrc`; it is intentionally
scoped to MATLAB by the launcher. Set `MATLAB_BIN` if `matlab` is not on
`PATH`, or `GPU3GPPCHAN_SYSTEM_CURL` if the system libcurl is in a nonstandard
location.

In an interactive session, the MEX functions can also be called directly:

```matlab
addpath('/path/to/gpu3gppchan/build/matlab');

%% TDL-A, 1 cell, 1 UE, 4T4R, numerology 1
h = mex_tdl_chan('create', 1, 1, 4, 4, 'A', 30, 5, 30e3, 0);

ttiLen = 0.001 / (30e3 / 15e3);
for t = 0:9
    [cir, info] = mex_tdl_chan('run', h, t * ttiLen);
    % ... process cir ...
end

mex_tdl_chan('destroy', h);

%% CDL-A, 4T4R with 3GPP antenna arrays
h = mex_cdl_chan('create', 1, 1, [1 1 1 2 2], [1 1 2 2 1], ...
                 'A', 30, 10, 30e3, 0);
[cir, info] = mex_cdl_chan('run', h, 0.0);
mex_cdl_chan('destroy', h);

%% System-level channel (UMa)
h = mex_sls_chan('create', 'config/statistic_channel_config.yaml', 0);
for t = 0:9
    [cir_coe, cir_delay, cir_ntaps, info] = mex_sls_chan('run', h, t * 0.001);
    pl_sf = mex_sls_chan('dump_pl_sf', h);
end
mex_sls_chan('destroy', h);
```

See `examples/demo_tdl.m`, `examples/demo_cdl.m`, and `examples/demo_sls.m` for complete demos.

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| `mkoctfile: command not found` | Install the development package with `sudo apt-get install octave-dev` |
| `CURL_OPENSSL_4 not found` while loading a MEX file | Launch MATLAB with `matlab/run_matlab.sh`, not `matlab` directly |
| `GLIBCXX_3.4.29 not found` | Set `LD_PRELOAD="/usr/lib/$(gcc -print-multiarch)/libstdc++.so.6"` before invoking `matlab/run_matlab.sh` |
| `Undefined function 'mex_tdl_chan'` | Run `addpath('/path/to/gpu3gppchan/build.<arch>/matlab')`, replacing `build.<arch>` with your configured build directory |
| `libgpu3gppchan.so: cannot open shared object` | Set `LD_LIBRARY_PATH` to include the build `src/` directory (must be set before launching MATLAB/Octave) |
| `cuda/std/complex: No such file or directory` | Use `bash tooling/build.sh --matlab`; for a manual CUDA 13 build, add the `LIBCUDACXX_HOST_INCLUDE_DIR` from your `build.<arch>/CMakeCache.txt` as shown above |
| `undefined symbol: _ZTIN4YAML13BadConversionE` (Octave SLS) | Rebuild with `-lyaml-cpp` or use CMake (`bash tooling/build.sh --matlab`) |
| `Invalid handle` | The channel was already destroyed or MATLAB was restarted; call `'create'` again |

## Compatibility Notes

- The host workflow was validated with GNU Octave 8.4 on AArch64, CUDA 13.3,
  and an NVIDIA GH200 GPU.
- The MEX C source uses the classic `mexFunction` / `mxArray` API which is
  identical between MATLAB and Octave.
- MATLAB produces `.mexa64` (x86) or `.mexaa64` (aarch64) files;
  Octave produces `.mex` files. The `.m` scripts work with both.
- The demo `.m` scripts are standard MATLAB/Octave syntax and run in either.
- On Ubuntu, launch MATLAB through `matlab/run_matlab.sh` so system HDF5 uses
  the ABI-compatible system libcurl rather than MATLAB's bundled libcurl.
- MATLAB R2022b (and older) may require `LD_PRELOAD` for the system `libstdc++`
  when the MEX is built with GCC 11+.
- Channel handles survive across MATLAB function calls but are freed
  automatically on `clear mex` or MATLAB exit via `mexAtExit`.
