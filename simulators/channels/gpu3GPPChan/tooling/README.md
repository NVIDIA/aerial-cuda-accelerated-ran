<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# gpu3gppchan tooling

This directory contains user-facing setup, build, packaging, and installation
entry points. Calibration and regression orchestration belongs in `../test/`;
analysis and data-inspection helpers belong in `../util/`.

> **Disclaimer:** These standalone build and packaging tools are experimental
> and provided for development use at your own risk. They are not the supported
> Aerial SDK build path.

## Files

| File | Purpose |
| --- | --- |
| `detect_environment.sh` | Detect Aerial-container versus standalone-host Python, CUDA, and build layouts; also usable as a diagnostic command. |
| `install_deps.sh` | Install Ubuntu dependencies for a standalone build; add `--python` for the Python environment. |
| `requirements.txt` | Shared Python dependency list for builds, tests, calibration, and analysis. |
| `build.sh` | Configure and build the standalone library, examples, and optional Python bindings. |
| `build_wheel.sh` | Build Linux wheels and optionally smoke-test them. |
| `build_wheel.ps1` | Build Windows wheels using CUDA packages from PyPI. |
| `build_wheel_container.sh` | Build manylinux 2.34 wheels in Quay containers from Bash. |
| `wheel_container/` | Shared manylinux Dockerfile and build entry point. |
| `use_python_wheel.py` | Smoke-test an installed `gpu3gppchan` wheel. |

## Standalone Linux setup

Unless a command explicitly changes directory or names another starting point,
run the commands in this README from `simulators/channels/gpu3GPPChan`. This ensures
relative paths such as `tooling/install_deps.sh` resolve correctly.

Run the dependency installer on an Ubuntu host outside the Aerial container.
The standalone build requires CUDA Toolkit 13.3.x, 13.4.x or 13.5.x (including `nvcc`) to be
installed manually before running the installer. `install_deps.sh` discovers
and validates CUDA; it does not install the CUDA Toolkit. It installs the
remaining system requirements, including HDF5, yaml-cpp, Ninja, cppcheck, and
[NVIDIA MathDx/cuFFTdx](https://developer.nvidia.com/cufftdx-downloads).
Without root privileges it automatically runs in read-only check mode. Use
`--check` to request that mode explicitly; add `--python` to check the Python
environment too:

```bash
bash tooling/install_deps.sh
bash tooling/install_deps.sh --check
bash tooling/install_deps.sh --check --python
```

Check mode performs no package installation, downloads, `/usr/local` writes,
compiler-alternative changes, source builds, or virtual-environment changes. It
returns a nonzero status when dependencies are missing.

Run as root only when dependencies should be installed; CUDA Toolkit 13.3.x, 13.4.x or 13.5.x is
still a prerequisite because this script validates rather than installs CUDA:

```bash
sudo bash tooling/install_deps.sh
sudo bash tooling/install_deps.sh --python
```

The explicit root installation mode `--python` creates (or reuses) `.venv/` at
the `gpu3GPPChan` root and installs `tooling/requirements.txt`, even when
the host already has the required Python packages. Check mode instead examines
the active host `python`/`python3` and never creates an environment.

The installer first checks `PATH` for `nvcc`. If it is missing, the installer
searches `/usr/local/cuda` and versioned `/usr/local/cuda-*` directories. A
discovered toolkit is added to `PATH` and `LD_LIBRARY_PATH` for the installer
run, and the summary prints the exports needed by the subsequent build shell.
If no toolkit is found, install one from the
[NVIDIA CUDA download page](https://developer.nvidia.com/cuda-downloads).

## Environment detection

Run the detector to see what the test and build scripts will use:

```bash
bash tooling/detect_environment.sh
```

Selection order is:

1. Explicit `PYTHON_BIN` and `GPU3GPPCHAN_BUILD_DIR` overrides.
2. In the Aerial container, system `python3` and an SDK component build layout.
3. On a standalone host, the active `python` (including an activated venv),
   then `python3`, plus the component `build/` layout.

The runners only validate the selected interpreter; they do not create or
modify a venv. If native-host packages are missing, an optional isolated setup
is:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r tooling/requirements.txt
```

Build with the default CUDA architecture matrix `80;86;89;90;100;120;121`:

```bash
bash tooling/build.sh
bash tooling/build.sh --python
```

Override the architecture matrix when needed:

```bash
bash tooling/build.sh --cuda-archs "90;100"
```

`build.sh --python` also builds the standalone nanobind extension. It is useful
when validating the CMake build alongside the C++ examples. For editable Python
development, create a venv and install the package from `python/`; the
editable backend configures its own native extension:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r tooling/requirements.txt
bash tooling/build.sh --python
python -m pip install -e python
python -c 'import gpu3gppchan; print(gpu3gppchan.__version__)'
```

## Aerial SDK builds

SDK builds and tests run inside the Aerial container through the SDK build
entry points described in the repository `AGENTS.md`. `tooling/build.sh` is the
standalone entry point; it does not replace the canonical SDK build wrapper or
the CMake presets at the repository root.

The test runners accept `--build-dir DIR` for an existing gpu3GPPChan component
build. An SDK path such as `build.aarch64/simulators/channels/gpu3GPPChan` is only an
example; pass the actual build directory for your chosen SDK preset.

## Wheels

Build wheels from the `gpu3GPPChan` directory. The native builders place them in
`dist/`; the Quay container wrapper uses `dist-manylinux234/<arch>/`. Smoke tests
run unless explicitly disabled.

### Linux wheels

#### Native builder (`build_wheel.sh`)

Run the Linux builder inside the Aerial container. It builds a cp312-abi3 wheel
and a free-threaded cp314t wheel by default (`--python-versions "3.12 3.14t"`);
use `--python-versions` to select the interpreter versions and
`--cuda-archs` to reduce the default architecture matrix when appropriate:

```bash
cd /opt/nvidia/cuBB/simulators/channels/gpu3GPPChan
bash tooling/build_wheel.sh --clean

# Optional explicit build selection:
bash tooling/build_wheel.sh --clean --python-versions 3.12 --cuda-archs 90
```

Select a GPU for smoke tests with `--gpu`. Without it, the builder inherits
`CUDA_VISIBLE_DEVICES`:

```bash
bash tooling/build_wheel.sh --gpu 6
# Equivalent environment selection:
CUDA_VISIBLE_DEVICES=6 bash tooling/build_wheel.sh
```

The Linux wheel links a static HDF5 that is downloaded from GitHub and compiled
during the build (`tooling/cmake/LinuxStaticHdf5.cmake`), so the build machine
needs `git` and network access to github.com. Set `GPU3GPPCHAN_STATIC_HDF5=0` to
use the system HDF5 instead; the wheel then bundles HDF5 and its dependencies
through `auditwheel`.

The wheel includes upstream license materials under `.dist-info/licenses/`.
See [the third-party inventory](../python/licenses/THIRD_PARTY_NOTICES.txt)
for the native components and separately installed dependencies to include in
the release approval request. Recheck the repaired wheel's library contents:
using system HDF5 can add more dependencies than the default static build.
The notice set must match the actual dependency versions and bundled libraries.

The builder prefers `uv` and falls back to `python -m build` when `uv` is not
available. The repaired, installable wheel is written to `dist/`;
raw wheels in `dist-raw/` are removed after successful repair and requested
tests. They are retained on failure for diagnosis. With `--no-repair`, raw
wheels are the final output in `dist/`. Install and smoke-test the
repaired wheel in a venv rather than the container's externally managed system
Python:

```bash
python3 -m venv .venv-wheel
source .venv-wheel/bin/activate
python -m pip install dist/gpu3gppchan-*.whl
python tooling/use_python_wheel.py
```

#### Quay manylinux containers (`build_wheel_container.sh`)

Use this wrapper from a host with a local Linux Docker daemon to build with
a glibc 2.34 baseline. It uses the
[PyPA manylinux images](https://github.com/pypa/manylinux) for `x86_64` or
`aarch64`, installs CUDA Toolkit 13.3, yaml-cpp, and Ninja in a reusable local
image, then invokes `build_wheel.sh`. No host Python or CUDA Toolkit is required.
Use a full SDK checkout: the build also needs shared headers from
`cuPHY/examples/common` and CMake helpers from `cmake/`.
The first image build downloads several GB; later builds reuse Docker's cache.
The Dockerfile pins both architecture-specific base images by SHA256 digest
and the RPM packages it installs directly by version and release. Dependency
updates require editing these pins and validating the resulting wheel builds;
an unavailable pinned package fails the build instead of selecting a replacement.
Build inputs are copied from the checkout into a fresh container directory,
excluding host build trees and virtual environments.

From `simulators/channels/gpu3GPPChan` on Linux:

```bash
# Build and smoke-test cp312-abi3 and cp314-cp314t for the Docker daemon's CPU.
bash tooling/build_wheel_container.sh

# Select CUDA device 6 for smoke tests.
CUDA_VISIBLE_DEVICES=6 bash tooling/build_wheel_container.sh
# Equivalent convenience option:
bash tooling/build_wheel_container.sh --gpu 6

# Build on a host without GPU access; reduce GPU targets and compile jobs.
bash tooling/build_wheel_container.sh --no-smoke --cuda-archs 90 --jobs 2

# Build only the stable-ABI wheel, with an explicit target architecture.
bash tooling/build_wheel_container.sh --arch aarch64 --python-versions 3.12 --no-smoke
```

Build on the target CPU architecture; the wrapper rejects cross-architecture
emulation. `--arch` selects and validates the Docker daemon's architecture. An ARM64 build
therefore needs a native ARM64 Linux Docker host.

Smoke tests run by default and require an NVIDIA GPU, a CUDA-13-compatible
driver, and Docker GPU passthrough through NVIDIA Container Toolkit.
Each installed-wheel smoke environment must pass a CuPy GPU execution preflight;
an unavailable GPU fails the container build instead of silently skipping GPU tests.
Installed-wheel checks clear `LD_LIBRARY_PATH` and `PYTHONPATH` so build-time
libraries cannot mask missing wheel dependencies.
Docker exposes all GPUs; the wrapper forwards `CUDA_VISIBLE_DEVICES` to select
which devices CUDA applications use. It also forwards `CUDA_DEVICE_ORDER`,
defaulting to `PCI_BUS_ID` for consistent enumeration. Use a GPU UUID from
`nvidia-smi --query-gpu=index,uuid --format=csv` when an unambiguous physical
device selection is needed. A single selected GPU becomes CUDA device 0 for
the smoke tests. The wrapper passes `--gpu INDEX`, `--gpu GPU-UUID`, or
`--gpu all` directly to `build_wheel.sh`, which overrides or clears the inherited
selection. `--cuda-archs` independently selects the GPU
architectures compiled into the wheel. Run the wrapper on the server containing
the selected GPU.
`--no-smoke` disables both
GPU passthrough and tests. The Linux builder's smoke suite includes channel
simulations and can take substantial time. Skipping it produces wheels without
runtime validation.

Outputs default to `dist-manylinux234/<arch>/`; interrupted builds retain raw
wheels in `dist-manylinux234/<arch>-raw/`. Override the host output root with
`--out-dir DIR`. Relative paths use the current directory. `--clean` clears only
the selected architecture's wheel directories. Builds default to two native
compile jobs (`--jobs`).
Python versions default to `3.12` and `3.14t` from `/opt/python` in the image;
interpreter downloads are disabled so a missing version fails explicitly.
`--no-abi3` selects version-specific wheels. Use separate output
roots for concurrent builds targeting the same CPU architecture.

The container runs with your user and group IDs. Output directories must be
writable by that user; directories created by an earlier root-run container
may require an ownership correction. Alternatively, select a new writable
directory with `--out-dir`. The wrapper checks existing output directories
before building the image.

### Windows

Run the PowerShell builder from the `gpu3GPPChan` directory. Visual Studio
Build Tools 2022 with the Desktop development with C++ workload, `uv`, and git
must be available on `PATH`. Clearing an inherited `CL` environment variable is
safe and prevents unrelated global compiler flags from affecting the build.

The builder provisions CUDA in its isolated PyPI build environment. CMake
downloads the SHA256-pinned MathDx 26.06.1 archive (cuFFTDx 1.7.3 and CUTLASS
4.5.2); no globally installed Python, CUDA Toolkit, or MathDx SDK is required.
SDK headers are compiled without local edits. Configuration first compiles a
small FFT descriptor with the Windows compiler options and stops with a
diagnostic if the unmodified headers are incompatible. An explicitly supplied
`mathdx_DIR` must select the same SDK version. Clear an inherited
`CMAKE_PREFIX_PATH` to avoid unrelated local dependencies:

```powershell
Remove-Item Env:CL -ErrorAction SilentlyContinue
Remove-Item Env:CMAKE_PREFIX_PATH -ErrorAction SilentlyContinue

# Start with the architecture installed in the development machine.
.\tooling\build_wheel.ps1 -CudaArchs 89 -Clean
```

Omit `-CudaArchs 89` to build the script's full default architecture matrix.
Windows wheels bundle thread-safe HDF5 2.2.0 as `gpu3gppchan_hdf5.dll` beside
the extension; gpu3gppchan and yaml-cpp remain statically linked. The package
registers the bundled DLL directory before importing the extension. HDF5 is
built from unmodified upstream source.

Select CUDA device 6 for Windows smoke tests using `-Gpu 6` or `--gpu 6`.
Without that argument, the builder inherits `CUDA_VISIBLE_DEVICES`. Both native
builders default `CUDA_DEVICE_ORDER` to `PCI_BUS_ID` unless it is already set;
the GPU argument overrides the inherited selection, and `all` clears it:

```powershell
.\tooling\build_wheel.ps1 --gpu 6
# Equivalent environment selection:
$env:CUDA_VISIBLE_DEVICES = "6"
.\tooling\build_wheel.ps1
```

The builder automatically smoke-tests each wheel unless invoked with
`-NoSmoke`. Each invocation uses a fresh, short CMake build tree under `%TEMP%`
to avoid inherited permissions and Windows path-length limits in fetched
dependencies. `cppcheck` is disabled only for this isolated wheel CMake
configuration; it does not affect the packaged extension or normal SDK builds.
To install a wheel for manual use, create a project-local virtual environment
with `uv`, then invoke its interpreter explicitly. This works even when
`python` and `python3` resolve only to the Windows Microsoft Store aliases:

```powershell
uv venv .venv --python 3.12
.\.venv\Scripts\Activate.ps1
uv pip install --python .\.venv\Scripts\python.exe (Get-Item dist\gpu3gppchan-*-win_amd64.whl)
& .\.venv\Scripts\python.exe .\tooling\use_python_wheel.py
```

Use `exit()` to leave the Python interactive prompt. To leave the activated
virtual environment, run `deactivate` in PowerShell.

See `../python/README.md` for supported Python versions and wheel behavior.
