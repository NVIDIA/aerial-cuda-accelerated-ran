---
title: Linux Wheels
description: Build and smoke-test native Linux and manylinux wheels.
---

Build wheels from the `gpu3GPPChan` directory. The native builders place them in
`dist/`. The Quay container wrapper uses `dist-manylinux234/<arch>/`. Smoke tests
run unless explicitly disabled.

<Tabs>
<Tab title="Native Linux">

## Native builder (`build_wheel.sh`)

Run the Linux builder inside the Aerial container. It builds a cp312-abi3 wheel
and a free-threaded cp314t wheel by default (`--python-versions "3.12 3.14t"`).
Use `--python-versions` to select the interpreter versions and
`--cuda-archs` to reduce the default architecture matrix when appropriate:

```bash
cd /opt/nvidia/cuBB/simulators/channels/gpu3GPPChan
bash tooling/build_wheel.sh --clean

# Optional explicit build selection:
bash tooling/build_wheel.sh --clean --python-versions 3.12 --cuda-archs 90
```

Smoke tests use CUDA device 0 by default, within the devices visible through
`CUDA_VISIBLE_DEVICES`. To select another GPU, such as GPU 6, add `--gpu 6`
to the build command.

The Linux wheel links a static HDF5 that is downloaded from GitHub and compiled
during the build (`tooling/cmake/LinuxStaticHdf5.cmake`), so the build machine
needs `git` and network access to github.com. Set `GPU3GPPCHAN_STATIC_HDF5=0` to
use the system HDF5 instead. The wheel then bundles HDF5 and its dependencies
through `auditwheel`.

The wheel includes upstream license materials under `.dist-info/licenses/`.
See `python/licenses/THIRD_PARTY_NOTICES.txt` for native components and separately installed dependencies. Recheck the repaired wheel's library contents:
using system HDF5 can add more dependencies than the default static build.
The notice set must match the actual dependency versions and bundled libraries.

The builder prefers `uv` and falls back to `python -m build` when `uv` is not
available. The repaired, installable wheel is written to `dist/`.
Raw wheels in `dist-raw/` are removed after successful repair and requested
tests. They are retained on failure for diagnosis. With `--no-repair`, raw
wheels are the final output in `dist/`. Install and smoke-test the
repaired wheel in a venv rather than the container's externally managed system
Python:

```bash
python3.12 -m venv .venv-wheel
source .venv-wheel/bin/activate
python -m pip install dist/gpu3gppchan-*-cp312-abi3-*.whl
python tooling/use_python_wheel.py
```

This selects the stable-ABI wheel for CPython 3.12. Use a separate environment
for the free-threaded CPython 3.14 wheel:

```bash
python3.14t -m venv .venv-wheel-t
source .venv-wheel-t/bin/activate
python -m pip install dist/gpu3gppchan-*-cp314-cp314t-*.whl
python tooling/use_python_wheel.py
```


</Tab>
<Tab title="Quay Container">

## Quay manylinux containers (`build_wheel_container.sh`)

Use this wrapper from a host with a local Linux Docker daemon to build with
a glibc 2.34 baseline. It uses the
[PyPA manylinux images](https://github.com/pypa/manylinux) for `x86_64` or
`aarch64`, installs CUDA Toolkit 13.3, yaml-cpp, and Ninja in a reusable local
image, then invokes `build_wheel.sh`. No host Python or CUDA Toolkit is required.
Use a full SDK checkout: the build also needs shared headers from
`cuPHY/examples/common` and CMake helpers from `cmake/`.
The first image build downloads several GB. Later builds reuse Docker's cache.
The Dockerfile pins both architecture-specific base images by SHA256 digest
and the RPM packages it installs directly by version and release. Dependency
updates require editing these pins and validating the resulting wheel builds.
An unavailable pinned package fails the build instead of selecting a replacement.
Build inputs are copied from the checkout into a fresh container directory,
excluding host build trees and virtual environments.

From `simulators/channels/gpu3GPPChan` on Linux:

```bash
# Build and smoke-test cp312-abi3 and cp314-cp314t for the Docker daemon's CPU.
bash tooling/build_wheel_container.sh

# Build on a host without GPU access; reduce GPU targets and compile jobs.
bash tooling/build_wheel_container.sh --no-smoke --cuda-archs 90 --jobs 2

# Build only the stable-ABI wheel, with an explicit target architecture.
bash tooling/build_wheel_container.sh --arch aarch64 --python-versions 3.12 --no-smoke
```

Build on the target CPU architecture. The wrapper rejects cross-architecture
emulation. `--arch` selects and validates the Docker daemon's architecture. An ARM64 build
therefore needs a native ARM64 Linux Docker host.

Smoke tests run by default and require an NVIDIA GPU, a CUDA-13-compatible
driver, and Docker GPU passthrough through NVIDIA Container Toolkit.
Each installed-wheel smoke environment must pass a CuPy GPU execution preflight.
An unavailable GPU fails the container build instead of silently skipping GPU tests.
Installed-wheel checks clear `LD_LIBRARY_PATH` and `PYTHONPATH` so build-time
libraries cannot mask missing wheel dependencies.
Smoke tests use CUDA device 0 by default, within the devices visible through
`CUDA_VISIBLE_DEVICES`. To select another GPU, such as GPU 6, add `--gpu 6`
to the build command.

`--cuda-archs` selects the GPU architectures compiled into the wheel. Run the
wrapper on the server containing the GPU used for smoke tests.

`--no-smoke` disables both
GPU passthrough and tests. The Linux builder's smoke suite includes channel
simulations and can take substantial time. Skipping it produces wheels without
runtime validation.

Outputs default to `dist-manylinux234/<arch>/`. Interrupted builds retain raw
wheels in `dist-manylinux234/<arch>-raw/`. Override the host output root with
`--out-dir DIR`. Relative paths use the current directory. `--clean` clears only
the selected architecture's wheel directories. Builds default to two native
compile jobs (`--jobs`).
Python versions default to `3.12` and `3.14t` from `/opt/python` in the image.
Interpreter downloads are disabled so a missing version fails explicitly.
`--no-abi3` selects version-specific wheels. Use separate output
roots for concurrent builds targeting the same CPU architecture.

The container runs with your user and group IDs. Output directories must be
writable by that user. Directories created by an earlier root-run container
may require an ownership correction. Alternatively, select a new writable
directory with `--out-dir`. The wrapper checks existing output directories
before building the image.

</Tab>
</Tabs>
