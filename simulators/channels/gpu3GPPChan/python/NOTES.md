<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# gpu3gppchan developer notes

These notes cover native packaging, source builds, tests, and output ownership.
See [README.md](README.md) for installation and usage. The Python README is
embedded in wheel metadata as the PyPI project description; these developer
notes remain separate from that description.

## Build and runtime requirements

| Component | Requirement |
| --- | --- |
| Python | 3.12 or newer (cp312-abi3 wheel; cp314 free-threaded wheel) |
| CUDA | CUDA 13 runtime via the `nvidia-cuda-runtime` / `nvidia-curand` pip packages, plus an NVIDIA driver supporting CUDA 13 |
| GPU | Ampere (SM 8.0) or newer |
| Linux | glibc 2.34 or newer (for the manylinux 2.34 wheels), x86_64 or aarch64 |
| Windows | x86_64; Microsoft Visual C++ Redistributable |

## Packaging and dependency notices

Python saves call the native C++ HDF5 functions. The wheel retains the native
HDF5/YAML dependencies and includes their upstream notices under
`.dist-info/licenses/`, together with notices for nanobind/robin-map, MathDx,
CUTLASS and the CUDA/CCCL components. Aerial source remains Apache-2.0;
the bundled components retain their own terms.

The metadata uses `LicenseRef-gpu3gppchan-distribution` to refer to the scoped
terms in [THIRD_PARTY_NOTICES.txt](licenses/THIRD_PARTY_NOTICES.txt). That file
records versions, source URLs and notice hashes for the approval request.
Including notices does not establish release approval. Reconcile the final
wheel and selected dependency versions with the approved inventory before
publication. Builds require setuptools 77.0.3 or newer for the license layout.

Default Linux wheels link HDF5 statically. Windows wheels bundle the thread-safe
`gpu3gppchan_hdf5.dll` alongside the extension; no separate HDF5 installation
is required. Both use unmodified HDF5 2.2.0 source.

No `.h5` or `.hdf5` data files are included in the wheel.

## Contents

| Path | Purpose |
| --- | --- |
| `src/gpu3gppchan/` | Public package, high-level wrappers, configurations, and typed Python API. |
| `nanobind/` | Bindings for the native `gpu3gppchan` library and CUDA array interoperation. |
| `tests/` | Python API, statistical-channel, fading-channel, OFDM, ISAC, and wheel smoke tests. |
| `setup.py`, `pyproject.toml` | Wheel and editable-install packaging configuration. |

## CMake presets

In addition to the build workflows in the [component README](../README.md),
the Aerial container provides component-only Python presets. Both enable
`ENABLE_GPU3GPPCHAN_PYTHON` without enabling pyAerial; matching build presets
use the same names.

| Preset | Platform | Inherits | Build directory |
| --- | --- | --- | --- |
| `gpu3gppchan-x86` | x86_64 | `minimal-x86` | `build-gpu3gppchan-x86/` |
| `gpu3gppchan-arm` | aarch64 | `minimal-arm` | `build-gpu3gppchan-arm/` |

Use `gpu3gppchan-arm` instead of `gpu3gppchan-x86` on an ARM server. Inside
the Aerial container, configure the appropriate preset and build the wheel:

```bash
cmake --preset gpu3gppchan-x86
cmake --build --preset gpu3gppchan-x86 --target gpu3gppchan_wheel
```

The build uses the system Python interpreter found in the Aerial container
(currently Python 3.12). Set `ACAR_GPU3GPPCHAN_PYTHON_EXECUTABLE` at configure
time only when an equivalent environment is located elsewhere.

To create the component-local test environment and install the CMake-built
wheel into it, build `gpu3gppchan_python_setup`. It creates or reuses
`simulators/channels/gpu3GPPChan/python/.venv` and reuses its site packages:

```bash
cmake --build --preset gpu3gppchan-x86 --target gpu3gppchan_python_setup
```

The wheel is written below the configured build directory. When pyAerial is
enabled, its separate `pyaerial_setup` target also consumes this wheel.

## API coverage

- `StatisticalChannel` exposes the system-level UMa, UMi, and RMa models,
  including the CPU-only ISAC UAV path.
- `FadingChannel`, `TdlChan`, and `CdlChan` expose GPU link-level fading.
- `OfdmModulate`, `OfdmDeModulate`, and `GauNoiseAdder` provide GPU signal
  processing helpers.
- CUDA array wrappers interoperate with GPU-resident Python arrays.

Use the high-level `StatisticalChannel` and `FadingChannel` wrappers for normal
Python workflows. The remaining classes export the lower-level native API for
advanced integration.

## Tests

A virtual environment is recommended for package installation and Python tests.
For standalone dependency setup, installation, and Linux/Windows details, see
the [build tools README](../tooling/README.md).

Run the package tests after installation with:

```bash
python -m pytest tests
```

### Threading and output ownership

Configuration constructors and setters copy their inputs. Nested coordinates and
configuration lists also return detached values. To update a nested coordinate,
assign the edited value back to its parent:

```python
loc = user.loc
loc.x = 100.0
user.loc = loc
```

The free-threaded wheel requires a thread-safe HDF5 provider; the wheel builder
builds HDF5 with that support enabled. Native HDF5 exports from separate model
instances can therefore run concurrently.

On free-threaded Python, `get_time_data_out()` and
`get_rx_signal_out_array()` return owned GPU snapshots. Each getter copies and
synchronizes the producer's stream before returning, so later `run()` calls
cannot overwrite an earlier result. Fetch the output after running the model;
for each new OFDM modulation, pass its new snapshot to a demodulator. Ordinary
Python retains the existing zero-copy views, which change on subsequent runs.
Raw integer device pointers and caller-owned input/output buffers require caller
synchronization on both wheel variants. Synchronize external CUDA work before
passing an input to a model, and do not modify it while the model uses it.

## Standalone wheel builds

From the component directory (`simulators/channels/gpu3GPPChan`) inside an Aerial
container, build both Python variants with the implemented Linux builder:

```bash
bash tooling/build_wheel.sh
```

To remove existing output before rebuilding, pass `--clean`. The builder
repairs wheels with auditwheel and runs smoke tests by default. See the
[build tools README](../tooling/README.md) for prerequisites and flags.

The selected Linux release wheels use a manylinux 2.34 build environment.
Locally built wheels may require a newer glibc, depending on the container's
toolchain and dependencies. `--plat` selects the auditwheel repair target;
it cannot lower the glibc requirement of compiled binaries. To produce glibc
2.34-compatible wheels, build with a compatible toolchain and dependencies
in a glibc 2.34 environment, then repair and test the resulting artifacts.

On Windows, use PowerShell with the prerequisites described in the build tools
README:

```powershell
.\tooling\build_wheel.ps1
```

The direct builders also write final wheels into the component's `dist/`
directory. After successful repair and requested tests, the Linux builder
removes this run's intermediate raw wheels.

## Updating the PyPI description

`setup.py` reads `README.md` into `long_description`. Documentation edits must
therefore be included in a fresh wheel build; changing the repository README
does not update metadata inside wheels already built or uploaded. Revalidate
and upload the rebuilt artifacts before submitting them for release.

## SLS YAML configuration and debug exports

The Python API accepts configuration objects, rather than a YAML filename.
Load YAML with PyYAML and populate `SimConfig`, `SystemLevelConfig`,
`LinkLevelConfig`, and `ExternalConfig` before constructing the model. The
minimal README example demonstrates a subset of configuration fields; the full
repository schema and reader example are in
[`config/statistic_channel_config.yaml`](../config/statistic_channel_config.yaml)
and [`tests/test_chmod_sls.py`](tests/test_chmod_sls.py). The test reader is a
source-checkout helper, not an installed package entry point. Native C++
examples use yaml-cpp for configuration parsing.

After running a native `StatisChanModel`, call
`save_sls_chan_to_h5_file(filename_ending)` to export debug results with the
bundled HDF5 provider. The high-level `StatisticalChannel` wrapper currently
exposes that native engine as `_impl`; the direct engine API is used in the
README example. `dump_topology_to_yaml(filename)` exports topology separately.
