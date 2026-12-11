# pyAerial developer guide

The goal of pyAerial is to provide a documented Python API to everything in Aerial. Currently, it provides a Python API to a subset of cuPHY functionality.

pyAerial is in particular intended towards machine learning researchers, and can be used for example in model validation, model benchmarking, dataset generation and in generating ground truth signals for over the air collected datasets. Such ground truth signals can be for example transmitted MAC PDUs (obtained via detection), coded bits (via re-encoding the information bits) or the transmitted symbols.

## Environment setup

pyAerial runs inside the standard Aerial devel container:

```bash
./cuPHY-CP/container/run_aerial.sh
```

Python dependencies are managed in an isolated virtual environment at `pyaerial/.venv`, created by CMake:

```bash
cd $cuBB_SDK
cmake --preset pyaerial-x86
cmake --build --preset pyaerial-x86 --target pyaerial_setup
source pyaerial/.venv/bin/activate   # shell prompt shows (pyaerial)
python3 -c "import aerial"
```

For local development on the native toolchain, use `pyaerial-arm` on aarch64 instead of `pyaerial-x86`.

The PyAerial presets enable the CPython Stable ABI and require CMake 3.26 or
newer. Other SDK configurations retain the general CMake 3.25 minimum.

## Standalone Linux wheels

Build and validate a standalone wheel inside the Aerial development container:

```bash
cmake --preset pyaerial-x86                              # or pyaerial-arm
cmake --build --preset pyaerial-x86 --target pyaerial_wheel -- -j8
```

These presets inherit the SDK test configuration and configure cuMAC and
cuPHY-CP alongside cuPHY and pyAerial. Configuration therefore requires the
DOCA/DPDK stack supplied by the standard Aerial development container. These
build prerequisites are separate from the repaired wheel's runtime dependencies.

The repaired wheel is written to `build-pyaerial-x86/pyaerial/wheelhouse/`
(or the corresponding ARM build directory). It bundles private native libraries
and uses package-relative library paths. The NVIDIA driver remains host-provided;
CUDA, CUPTI and gpu3gppchan are installed through package dependencies.
TensorRT is optional; non-ML operations do not load it.
The target checks a fresh installation with `LD_LIBRARY_PATH` and `PYTHONPATH`
cleared, including ELF dependency closure and library search paths.

Wheel repair excludes libraries provided by the declared CUDA/TensorRT packages
and the host driver. The installed-wheel checker rejects duplicate copies in
`pyaerial.libs`, including names changed by auditwheel's hashing. Both steps
use the same runtime-library policy from `scripts/check_wheel.py`.

Import and ELF checks do not exercise cuPHY kernels. To also run the
vector-independent LDPC encode/decode round trip in that fresh installation,
use a host with a visible NVIDIA GPU:

```bash
PYAERIAL_WHEEL_GPU_SMOKE=1 cmake --build --preset pyaerial-x86 --target pyaerial_wheel -- -j8
```

The GPU check installs pytest into the temporary smoke environment and fails
the target if the round trip fails. It is opt-in so packaging remains possible
on builders without a GPU; the default prints that GPU validation was skipped.

`pyaerial_wheel` deliberately runs packaging, repair, and validation on every
invocation, even when the native targets are already up to date. Each run
creates a fresh smoke environment and may download large runtime dependencies.
Pip's normal download cache is retained. Set `PYAERIAL_WHEEL_TOOLS_PYTHON` to a
reusable environment populated from `scripts/wheel-tools-requirements.txt` to
avoid reinstalling repair tools; it does not reuse the smoke installation.

`scripts/wheel-tools-requirements.txt` pins the complete repair-tool dependency
closure for callers that combine it with other packages. The standalone target
installs `scripts/wheel-tools-requirements.lock`, which also fixes SHA256 hashes
for Linux x86_64 and aarch64 artifacts. Use `python -m pip install --require-hashes
-r scripts/wheel-tools-requirements.lock` in a reusable tools environment. Keep
the pins in both files aligned and refresh the release hashes when upgrading tools. The isolated package backend is pinned separately in
`pyproject.toml`; runtime dependency resolution is intentionally separate.

The PyAerial presets produce `cp312-abi3` wheels for GIL-enabled CPython 3.12
and newer. Set `ACAR_PYAERIAL_STABLE_ABI=OFF` to build for the selected
interpreter's CPython ABI. Both modes use the development container's glibc
baseline. Do not redistribute the unrepaired wheel in
`wheelhouse-raw/`, which still relies on development library paths.

### Installing the wheels

Distribute the repaired PyAerial wheel together with the CMake-built
`gpu3gppchan==0.1.8` wheel; do not assume the companion is available on a public
package index. The preset writes that companion under
`build-pyaerial-x86/simulators/channels/gpu3GPPChan/python/wheelhouse/` (use the ARM build
directory for aarch64). On a compatible target host, install both local files:

```bash
python3 -m venv /path/to/runtime-venv
/path/to/runtime-venv/bin/python -m pip install \
    /path/to/artifacts/gpu3gppchan-0.1.8-*.whl \
    /path/to/artifacts/pyaerial-*.whl
```

Copy the matching wheel files into the artifact directory first. Pip resolves
the remaining declared dependencies from its configured indexes. The wheel
build's smoke installation also uses the exact local companion artifact.

For TensorRT inference, install the `trt` extra. Its pinned TensorRT binary
comes from [NVIDIA's TensorRT index](https://pypi.nvidia.com/tensorrt-cu13-libs/).
A binary-only mirror must include that wheel for installations using the extra.
The pinned binary requires glibc 2.28 on x86_64 and glibc 2.35 on ARM.
The base PyAerial wheel has no TensorRT dependency.

The pyAerial presets use `CMAKE_CUDA_ARCHITECTURES=80;90-real;100-real;120-real`:
native code for SM80, SM90, SM100 and SM120, plus only SM80 PTX as a fallback.
SM80 native code also runs on SM86 and SM89; SM120 native code also runs on
SM121. These GPUs share binary compatibility within their major compute
capability. Explicit builds for the minor variants may offer additional
optimizations; override `CMAKE_CUDA_ARCHITECTURES` when those are required.

## Standalone Linux wheels on glibc 2.34

Run on a native x86_64 or aarch64 Linux host with Docker, an NVIDIA
driver, and NVIDIA Container Toolkit:

```bash
bash pyaerial/scripts/build_manylinux_wheel.sh --jobs 8
```

The builder uses CUDA 13.3 and targets `cp312-abi3-manylinux_2_34_<architecture>`
for both PyAerial and gpu3gppchan on GIL-enabled CPython 3.12 and newer. On ARM64,
glibc 2.34 is the target for the base installation. The optional TensorRT
runtime requires glibc 2.35 or newer there. The ARM64 build path is pending
native GPU qualification.

The source snapshot includes tracked files with local edits and staged additions.
Add new source files to Git before running the builder. The default CUDA targets
are `80;90-real;100-real;120-real`. Use `--cuda-archs` to override them,
`--base-image` to override the digest-pinned base, or `--build-dir` to select a new, empty
output directory. Final wheels are under `dist/` in that directory.

The wrapper enables `ACAR_PYAERIAL_WHEEL_ONLY` to skip the control plane. It
requires `ENABLE_PYAERIAL=ON` with SDK and native channel-model tests disabled.
The build and validation steps need network access for Python dependencies.
The builder verifies SHA-256 digests of the uncompressed `git archive` output
for its pinned source dependencies before using the files.
The wrapper installs both repaired wheels in a clean glibc 2.34 container on
CPython 3.12, 3.13, and 3.14, checks their native dependencies, and runs the GPU
smoke tests on 3.12. The SDK-built companion wheel records notices for the
builder's shared HDF5 closure. The channel model’s standalone builder is a
separate build route with its own HDF5 provider.

## Optional TensorRT inference

The base installation supports non-ML GPU operations without TensorRT. Install
the `trt` extra to run a serialized engine with
`aerial.phy5g.algorithms.TrtEngine` or the TensorRT-backed PUSCH channel estimator.

```bash
pip install 'pyaerial[trt]'
pip install '/path/to/pyaerial-<version>-<tags>.whl[trt]'
```

Use the `ml` extra for model export. It includes the TensorRT Python bindings
and other export dependencies.
TensorRT is loaded when an engine is created. If `TrtEngine` cannot load
the runtime or resolve its factory, it reports an error with the extra to
install and prints the loader diagnostic to stderr. Install the extra before
starting the process that uses TensorRT.

cuPHY requires the TensorRT headers at build time. The manylinux builder
installs those headers and checks base-wheel imports, the missing-runtime
diagnostic, and non-ML GPU operations.


## CMake configure presets

pyAerial uses dedicated presets that inherit the CI test presets and bundle the flags required for pyAerial builds:

| Preset | Platform | Inherits | Build directory |
|--------|----------|----------|-----------------|
| `pyaerial-x86` | x86_64 | `cicd-test-x86` | `build-pyaerial-x86/` |
| `pyaerial-arm` | aarch64 | `cicd-test-arm` | `build-pyaerial-arm/` |

Matching **test presets** (`ctest --preset …`) use the same names and filter CTest to label `pyaerial`.

Both presets set:

- `NVIPC_FMTLOG_ENABLE=OFF`
- `ASIM_CUPHY_SRS_OUTPUT_FP32=ON`
- `ENABLE_PYAERIAL=ON` (via the inherited preset)
- `CMAKE_CUDA_ARCHITECTURES=80;90-real;100-real;120-real` (native targets plus SM80 PTX)

No extra `-D` flags are needed on the command line when using these presets.

## CMake targets reference

The `pyaerial_*` targets require `ENABLE_PYAERIAL=ON` (set by the presets below).
`pyaerial_wheel` is defined in `pyaerial/CMakeLists.txt`; the environment, lint,
and test targets are defined in `pyaerial/cmake/PythonEnv.cmake`.
Use the matching build preset, for example:

```bash
cmake --build --preset pyaerial-x86 --target <target>
```

### Native artifacts (upstream)

| Target | Purpose |
|--------|---------|
| `_pycuphy` | Build the nanobind `_pycuphy` extension. Required before any `pyaerial_*` target that imports aerial. |
| `gpu3gppchan_wheel` | Package the CMake-built `gpu3gppchan` library and nanobind extension into a Linux wheel without recompiling them from `setup_venv.sh`. |

### Custom targets

| Target | Depends on | Action |
|--------|------------|--------|
| `pyaerial_setup` | `_pycuphy`, `gpu3gppchan_wheel`, `pyproject.toml`, `setup.py` | Copy `_pycuphy`, install the prebuilt `gpu3gppchan` wheel, then create or reuse the editable pyAerial environment (skipped when the build stamp is up to date) |
| `pyaerial_wheel` | `_pycuphy`, `gpu3gppchan_wheel` | Stage, package, repair, and validate the standalone wheel in a fresh installation |
| `pyaerial_lint` | `pyaerial_setup` (stamp) | Static analysis via `scripts/run_static_tests.sh` (flake8, pylint, mypy, interrogate) |
| `pyaerial_test` | `pyaerial_setup` | Full pytest suite via `scripts/run_unit_tests.sh` (GPU + test vectors) |
| `pyaerial_all` | `pyaerial_lint`, `pyaerial_test` | Run lint and unit tests in one invocation |
| `pyaerial_clean_venv` | — | Remove `pyaerial/.venv` |

```mermaid
flowchart TD
    PYCUPHY[_pycuphy] --> SETUP[pyaerial_setup]
    GPUCHAN[gpu3gppchan_wheel] --> SETUP
    PYCUPHY --> WHEEL[pyaerial_wheel]
    GPUCHAN --> WHEEL
    SETUP --> LINT[pyaerial_lint]
    SETUP --> TEST[pyaerial_test]
    LINT --> ALL[pyaerial_all]
    TEST --> ALL
```

### Environment variables

| Variable | Used by | Default | Purpose |
|----------|---------|---------|---------|
| `BUILD_ID` | `pyaerial_setup` | `1` | Package version metadata (read at pip build time) |
| `PYAERIAL_WHEEL_TOOLS_PYTHON` | `pyaerial_wheel` | Temporary tools venv | Reuse an interpreter with `scripts/wheel-tools-requirements.txt` installed; required executables and package metadata are checked before packaging |
| `PYAERIAL_WHEEL_PLAT` | `pyaerial_wheel` | auditwheel selection | Explicit auditwheel platform policy; does not lower the glibc requirements of the built binaries |
| `PYAERIAL_WHEEL_LICENSE_DIR` | `pyaerial_wheel` | `pyaerial/licenses` | Complete notice directory, optionally augmented with full `SONAME.txt` notices for libraries without packaged copyright files |
| `PYAERIAL_WHEEL_GPU_SMOKE` | `pyaerial_wheel` | `0` | Set to `1` to run the installed-wheel LDPC GPU round trip |
| `TMPDIR` | `pyaerial_wheel` | `/tmp` | Parent directory for temporary source, repair, and smoke-install files |
| `TEST_VECTOR_DIR` | `pyaerial_test` | `/mnt/cicd_tvs/develop/GPU_test_input/` | Root path for cuPHY test vectors (read at pytest runtime) |

`PYAERIAL_ARCH` (`amd64` or `arm64`) is set automatically from the CMake system processor; override when calling the setup script directly.

**Incremental setup:** `pyaerial_setup` writes a stamp file under the build tree (`build-pyaerial-x86/pyaerial/pyaerial_venv.stamp`). Ninja re-runs setup when `_pycuphy`, the completed `gpu3gppchan` wheel artifact, `pyproject.toml`, `setup.py`, or `setup_venv.sh` change — not when arbitrary channel-model source files are merely scanned. The script reuses an existing `pyaerial/.venv` instead of recreating it. Activating the venv in your shell is optional; CMake targets always use `pyaerial/.venv/bin/python` via `_env.sh`. For the fastest edit/lint loop, run `bash pyaerial/scripts/run_static_tests.sh` directly after the first `pyaerial_setup`. Force a full refresh with `pyaerial_clean_venv` then `pyaerial_setup`.

### CTest integration

When `ENABLE_TESTS=ON` (default), the lint and test checks are also registered as CTest tests with label `pyaerial`. They are **not** run by `ctest --preset cicd-test-x86` (that preset filters `cuphy-cp` only).

| CTest name | Fixture | Invokes target | Labels |
|------------|---------|----------------|--------|
| `pyaerial_build_setup` | sets `pyaerial_env` | `pyaerial_setup` | `pyaerial` |
| `pyaerial_wheel_checks` | — | CPU-only wheel-tool regression tests | `pyaerial` |
| `pyaerial_build_result_lifetime` | sets `pyaerial_result_lifetime_ext` | `_pyaerial_result_lifetime_test` | `pyaerial` |
| `pyaerial_result_lifetime` | requires `pyaerial_result_lifetime_ext` | CPU-only ABI and ownership tests | `pyaerial` |
| `pyaerial_lint` | requires `pyaerial_env` | `pyaerial_lint` | `pyaerial` |
| `pyaerial_test` | requires `pyaerial_env` | `pyaerial_test` | `pyaerial;requires-gpu;requires-tvs` |

| Test preset | Configure preset | Label filter |
|-------------|------------------|--------------|
| `pyaerial-x86` | `pyaerial-x86` | `pyaerial` |
| `pyaerial-arm` | `pyaerial-arm` | `pyaerial` |

Run all pyAerial CTest checks:

```bash
cmake --preset pyaerial-x86
cmake --build --preset pyaerial-x86 --target _pycuphy
ctest --preset pyaerial-x86
```

Lint only: `ctest --preset pyaerial-x86 -R pyaerial_lint`

### CI entry point

`scripts/run_pyaerial_ci.sh` configures with the pyAerial preset, builds `_pycuphy`, then runs `ctest --preset …`. Environment variables: `PRESET`, `BUILD_ID`, `TEST_VECTOR_DIR`. No per-test CTest timeout is set — the suite runs uncapped (matching the develop pipeline); the Jenkins job timeout is the backstop.

Jenkins CI (`jenkinsfile/Jenkinsfile_cuphy_container_unit_test_pipeline` with `RUN_PYAERIAL=true`) runs the pyAerial test stage from the single `pyaerial_testing` GitLab job (`pyaerial-x86` preset). Set `ARM_NODE_LABEL` on the Jenkins job to the aarch64 executor label.

```bash
bash pyaerial/scripts/run_pyaerial_ci.sh
```

## Running pyAerial tests

See [CMake targets reference](#cmake-targets-reference) for all targets and CTest names.

Quick start after configure:

```bash
cmake --build --preset pyaerial-x86 --target pyaerial_all
```

Or run checks individually / via CTest:

```bash
cmake --build --preset pyaerial-x86 --target pyaerial_lint pyaerial_test
ctest --preset pyaerial-x86                     # lint + test
ctest --preset pyaerial-x86 -R pyaerial_lint    # lint only
```

Unit tests use cuPHY test vectors under `/mnt/cicd_tvs/develop/GPU_test_input/` by default, or set `TEST_VECTOR_DIR` before `cmake --preset`.

Or invoke scripts directly after `pyaerial_setup`:

```bash
source pyaerial/.venv/bin/activate   # shell prompt shows (pyaerial)
$cuBB_SDK/pyaerial/scripts/run_static_tests.sh
$cuBB_SDK/pyaerial/scripts/run_unit_tests.sh
```

## Example notebooks

```bash
source pyaerial/.venv/bin/activate   # shell prompt shows (pyaerial)
cd $cuBB_SDK/pyaerial/notebooks
jupyter lab --ip=0.0.0.0
```

Pre-execute all notebooks:

```bash
$cuBB_SDK/pyaerial/scripts/run_notebooks.sh
```

In the Aerial devel container, `pyaerial_setup` installs the notebook and ML
extras for the host architecture. The container also provides `trtexec` on `PATH`.

When using a [standalone wheel](#standalone-linux-wheels-on-glibc-234), install
the `notebooks` extra for Jupyter. Non-ML examples such as LDPC coding run
without TensorRT. For ML notebooks, also install the `ml` extra and the
architecture-specific ML extra listed under [Python dependencies](#python-dependencies).
Both [LLRNet training](notebooks/llrnet_model_training.ipynb) and the
[neural receiver example](notebooks/example_neural_receiver.ipynb) invoke
`trtexec` to build an engine. Install the matching TensorRT command-line tool
and verify that `trtexec --help` works in the notebook environment. For
inference with an existing engine, the `trt` extra supplies the runtime.

## Python dependencies

Runtime and dev dependencies are declared in `pyaerial/pyproject.toml`:

- `dev` — lint and test tools
- `trt` — TensorRT runtime libraries for inference with serialized engines
- `ml` — torch 2.12.1+cu132, TensorRT, onnx (`pyaerial_setup` passes `--extra-index-url https://download.pytorch.org/whl/cu132` automatically; for manual `pip install`, use the same flag)
- `ml-amd64` / `ml-arm64` — platform-specific onnxruntime packages
- `notebooks` — jupyter, ipympl, nbconvert, clickhouse-connect (installed by `pyaerial_setup`)

TensorRT pip packages are pinned to match the system TensorRT installed in the Aerial devel container.
