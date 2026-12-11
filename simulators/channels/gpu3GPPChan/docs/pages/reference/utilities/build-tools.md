---
title: Build Tools
description: Dependency setup, environment detection and standalone or ACAR builds.
---

The standalone build and packaging tools support component builds and distribution packages. Commands in this section run from the component root unless stated otherwise. See [Installation](/installation) for prerequisites and the SDK build path.

### Build and packaging scripts

| File | Purpose |
| --- | --- |
| `detect_environment.sh` | Detect Aerial-container versus standalone-host Python, CUDA, and build layouts. Also usable as a diagnostic command. |
| `install_deps.sh` | Install Ubuntu dependencies for a standalone build. Add `--python` for the Python environment. |
| `requirements.txt` | Shared Python dependency list for builds, tests, calibration, and analysis. |
| `build.sh` | Configure and build the standalone library, examples, and optional Python bindings. |
| `build_wheel.sh` | Build Linux wheels and optionally smoke-test them. |
| `build_wheel.ps1` | Build Windows wheels using CUDA packages from PyPI. |
| `build_wheel_container.sh` | Build manylinux 2.34 wheels in Quay containers from Bash. |
| `wheel_container/` | Shared manylinux Dockerfile and build entry point. |
| `use_python_wheel.py` | Smoke-test an installed `gpu3gppchan` wheel. |

### Standalone Linux setup

Unless a command explicitly changes directory or names another starting point,
run the commands on this page from `simulators/channels/gpu3GPPChan`. This ensures
relative paths such as `tooling/install_deps.sh` resolve correctly.

Run the dependency installer on an Ubuntu host outside the Aerial container.
The standalone build requires CUDA Toolkit 13.3.x, 13.4.x or 13.5.x (including `nvcc`) to be
installed manually before running the installer. `install_deps.sh` discovers
and validates CUDA. It does not install the CUDA Toolkit. It installs the
remaining system requirements, including HDF5, yaml-cpp, Ninja, cppcheck, and
[NVIDIA MathDx/cuFFTdx](https://developer.nvidia.com/cufftdx-downloads).
Without root privileges it automatically runs in read-only check mode. Use
`--check` to request that mode explicitly. Add `--python` to check the Python
environment too:

```bash
bash tooling/install_deps.sh
bash tooling/install_deps.sh --check
bash tooling/install_deps.sh --check --python
```

Check mode performs no package installation, downloads, `/usr/local` writes,
compiler-alternative changes, source builds, or virtual-environment changes. It
returns a nonzero status when dependencies are missing.

Run as root only when dependencies should be installed. CUDA Toolkit 13.3.x, 13.4.x or 13.5.x is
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

### Environment detection

Run the detector to identify the environment selected by the test and build scripts:

```bash
bash tooling/detect_environment.sh
```

Selection order is:

1. Explicit `PYTHON_BIN` and `GPU3GPPCHAN_BUILD_DIR` overrides.
2. In the Aerial container, system `python3` and an SDK component build layout.
3. On a standalone host, the active `python` (including an activated venv),
   then `python3`, plus the component `build/` layout.

The analysis runners validate the selected interpreter. The Python package test
runner, `test/run_python_tests.sh`, instead configures an SDK preset and builds
`gpu3gppchan_python_setup` when `PYTHON_BIN` is unset. That target creates or
reuses `python/.venv` and installs the built wheel there. A direct invocation
with `PYTHON_BIN` uses that already prepared interpreter without automatic setup.
The full `test/run_cicd_all.sh` suite clears `PYTHON_BIN` for its Python stage
so that stage always uses the managed package environment.

If native-host analysis packages are missing, an optional isolated setup is:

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
development, create a venv and install the package from `python/`. The
editable backend configures its own native extension:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r tooling/requirements.txt
bash tooling/build.sh --python
python -m pip install -e python
python -c 'import gpu3gppchan; print(gpu3gppchan.__version__)'
```

### ACAR builds

[ACAR](https://github.com/NVIDIA/aerial-cuda-accelerated-ran) builds and tests run inside the Aerial container through the SDK build
entry points described in the repository `AGENTS.md`. `tooling/build.sh` is the
standalone entry point. It does not replace the canonical SDK build wrapper or
the CMake presets at the repository root.

The test runners accept `--build-dir DIR` for an existing gpu3GPPChan component
build. An SDK path such as `build.aarch64/simulators/channels/gpu3GPPChan` is only an
example. Pass the actual build directory for your chosen SDK preset.

## Python dependencies

The shared dependency source of truth is `tooling/requirements.txt`:

```bash
python -m pip install -r tooling/requirements.txt
```

The shell runners choose system `python3` inside the Aerial container and
the active `python`/`python3` on a host. Set `PYTHON_BIN` for an explicit
override. Activate a user-created venv before running if isolation is desired.

See [Linux Wheels](/user-guide/utilities/linux-wheels) and
[Windows Wheels](/user-guide/utilities/windows-wheels) for packaging commands.
