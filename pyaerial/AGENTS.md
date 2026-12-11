# pyAerial (`pyaerial/`)

## Purpose

pyAerial is a documented Python API to a subset of cuPHY (the cuBB 5G NR
physical layer). It wraps cuPHY GPU components as nanobind bindings and a
higher-level Python `aerial` package, targeted at ML researchers for model
validation/benchmarking, dataset generation, and producing ground-truth
signals (e.g. transmitted MAC PDUs, coded bits, transmitted symbols) for
over-the-air collected datasets.

## Data flow (high level)

Entry: a user calls a `phy5g` channel pipeline (e.g. `PdschTx.__call__`, built via `PdschTxPipelineFactory.create(config, cuda_stream)`).
`PipelineFactory.create` + a `CudaStream` (`aerial.util.cuda`) construct the pipeline, wrapping a `pycuphy.PdschPipeline`; `with stream:` scopes the GPU work.
NumPy/CuPy transport blocks cross column-major (`order='F'`) into the `aerial.pycuphy` (`_pycuphy`) nanobind layer, loaded after the `.so` preload chain.
The `NB_MODULE` (`nanobind/pycuphy_nanobind.cpp`) dispatches to the C++ wrapper `pycuphy::PdschPipeline::runPdschTx()`.
Lands in the cuPHY C pipeline: `cuphyRunPdschTx()` (`cuphy_api.h`); results convert back to `order='F'` on return.

## Read these first

- `README.md` - authoritative developer guide (build, install, test, notebooks). Defer to it.
- `CMakeLists.txt` - C++/CUDA build of the `_pycuphy` extension; lists every nanobind source, creates the extension with `nanobind_add_module`, and consumes the CMake-built `gpu3gppchan` wheel artifact.
- `pyproject.toml` / `setup.py` - Python package `pyaerial` (package_dir `src`); PEP 621 `[project]` metadata plus optional-dependency extras (`trt`, `ml`, `ml-amd64`/`ml-arm64`, `notebooks`, `dev`) and `interrogate`/`mypy` config; `setup.py` discovers the `_pycuphy` extension suffix dynamically.
- `src/aerial/__init__.py` - package entry; imports `aerial.pycuphy`.
- `src/aerial/pycuphy/__init__.py` - cuPHY backend entry; `from ._pycuphy import *` (shared-library deps resolve via the extension's RPATH).
- `src/aerial/phy5g/api.py` - generic base classes (`SlotConfig`, `PipelineConfig`, `Pipeline`, `PipelineFactory`) that the channel pipelines build on.
- `nanobind/` - C++ binding sources (e.g. `pycuphy_*` for SRS, CSI-RS, channel est/eq, LDPC, PUSCH params, CRC); `pycuphy_nanobind.cpp` contains `NB_MODULE(_pycuphy, m)`.

## Layout

- `src/aerial/` - Python package (`pycuphy` backend, `phy5g` PHY library, `util`, `model_to_engine`).
- `src/aerial/phy5g/` - 5G NR PHY: `pusch/`, `pdsch/`, `srs/`, `csirs/`, `ldpc/`, `algorithms/`, `channel_models/`, plus `api.py`, `config.py`. `channel_models/` is a compatibility facade over the standalone `gpu3gppchan` package.
- `src/aerial/model_to_engine/` - ML model export (`exporters/` ONNX + TensorRT, `model/`, `algorithm_base/`).
- `src/aerial/util/` - `cuda.py` (`CudaStream`), `data.py`, `fapi.py`, `visualization.py`.
- `nanobind/`, `cmake/` (`PythonEnv.cmake`, `CleanStagedLibs.cmake`), `scripts/`
  (`setup_venv.sh`, `_env.sh`, `run_pyaerial_ci.sh`, test runners), `models/`,
  `notebooks/`, `tests/`.

- The `scripts/manylinux/` launcher builds and validates standalone glibc 2.34 wheels.

## Environment / install

- Development builds and tests use the **standard Aerial devel container** (via
  `cuPHY-CP/container/run_aerial.sh`). Standalone wheels targeting glibc 2.34 use
  the dedicated manylinux builder launched from the host by
  `scripts/build_manylinux_wheel.sh`; see `README.md`.
- **pyAerial has its own required venv `pyaerial/.venv`**. Before executing
  pyAerial code, run `pyaerial_setup`; use `pyaerial/.venv` for all pyAerial
  development, testing, notebook, and script work. It carries the editable
  `_pycuphy` install plus the `ml`/`torch`/`notebooks` extras.
  `pyaerial_setup` creates or reuses it through `scripts/setup_venv.sh`
  (`pip install -e '.[dev,ml,ml-<arch>,notebooks]'`), and the test scripts resolve
  `$PYTHON`/`$PIP` from it via `scripts/_env.sh`. Do not substitute the cuBB
  root `.venv` or system Python for a missing pyAerial environment.

  ```bash
  source pyaerial/.venv/bin/activate      # after pyaerial_setup
  # or: pyaerial/.venv/bin/python script.py
  ```

- Build and set up the environment through the CMake presets (run from the cuBB
  root, inside the devel container):

  ```bash
  cmake --preset pyaerial-x86                              # or pyaerial-arm
  cmake --build --preset pyaerial-x86 --target _pycuphy
  cmake --build --preset pyaerial-x86 --target pyaerial_setup   # venv + editable install
  ```

  `scripts/run_pyaerial_ci.sh` wraps this (auto-selects the preset by arch, then
  runs `ctest --preset`) and is the entry point CI uses.
- Smoke test: `pyaerial/.venv/bin/python -c "import aerial"` must succeed with no
  errors.

## Build / enable flag

- Built only when the root cmake option `ENABLE_PYAERIAL` is ON (default ON): `OPTION(ENABLE_PYAERIAL "Enable pyaerial Python bindings" ON)` in `CMakeLists.txt`, which guards `add_subdirectory(pyaerial)`.
- The `ACAR_` prefix convention applies only to newly added options; `ENABLE_PYAERIAL` and `ENABLE_PUSCH_PER_UE_PREQ_NOISE_VAR` keep their existing names.
- `pyaerial/CMakeLists.txt` pins C++20 / CUDA 17 locally (it may be added via `add_subdirectory` without the root cmake), and defines `ENABLE_PUSCH_PER_UE_PREQ_NOISE_VAR` (default ON) → `-DUSE_PUSCH_PER_UE_PREQ_NOISE_VAR`.

- `ACAR_PYAERIAL_WHEEL_ONLY` configures the L1 and Python wheel dependencies and skips the control plane. It requires `ENABLE_PYAERIAL=ON` and both SDK and native channel-model tests off.
- cuPHY requires TensorRT headers to build. It loads the runtime when an engine
  is created. Base wheels install without TensorRT. Use `[trt]` or `[ml]` for inference.

## Patterns / invariants

- The presets enable Stable ABI for both wheels. PyAerial uses `_pycuphy.abi3.so` with GIL-enabled CPython 3.12+ (CMake 3.26+, nanobind 2.5+), or the selected CPython ABI if `ACAR_PYAERIAL_STABLE_ABI=OFF`. Its shared-library deps (`libcuphy`, `libnvlog`, `libgpu3gppchan`, `libfmtlog-shared`) resolve through the extension's RPATH (the build-tree path, for the editable install).
- `setup.py` packages the CMake-staged extension. Raw wheels rely on build-tree
  RPATHs and native libraries. The `pyaerial_wheel` target repairs and validates
  the standalone wheel; `scripts/build_manylinux_wheel.sh` builds both wheels
  on the glibc 2.34 baseline. `check_wheel.py` rejects load-time TensorRT
  dependencies. The installed RUNPATH lets cuPHY find the optional runtime.
  Do not redistribute the raw wheel.
- Channel pipelines follow a factory pattern: subclass `SlotConfig`/`PipelineConfig`, implement `PipelineFactory.create(config, cuda_stream, ...)` returning a `Pipeline`. CUDA work is scoped via `aerial.util.cuda.CudaStream` (`with stream:`); synchronize explicitly with `stream.synchronize()`.
- Arrays are NumPy or CuPy (`Array = TypeVar(..., np.ndarray, cp.ndarray)`); GPU interchange uses the CUDA array interface (`nanobind/cuda_array_interface.cpp`).
- Most cuPHY wrappers hand `_pycuphy` **column-major** (Fortran-order) buffers, converting with `order='F'` before/after the crossing (pervasive across ~22 files, e.g. `phy5g/pusch/pusch_rx.py:300`, `phy5g/ldpc/encoder.py:157`, `phy5g/srs/srs_rx.py:100`); a new PUSCH/LDPC/SRS-style binding that omits it silently transposes data. Ordering is not universal, though: `py5g.FadingChannel` (imported from `gpu3gppchan.fading_channel.FadingChannel`) converts its input to C-order `cp.complex64`, calls the native API with `tx_column_major_ind=0`, and returns C-order output. Other `gpu3gppchan` entry points must match their explicit `*_column_major_ind` argument.
- Lint and tests run through the CMake targets / CTest: `pyaerial_lint`
  (`scripts/run_static_tests.sh`: `flake8`, `pylint`, `mypy`, `interrogate`) and
  `pyaerial_test` (`scripts/run_unit_tests.sh <trt|pytest|all>`), or all of it via
  `ctest --preset pyaerial-x86` (label `pyaerial`). Static tests are gating:
  `interrogate` docstring coverage is `fail_under=100`, so every public symbol
  needs a docstring. Keep changes lint/type/docstring clean.
- Unit tests need cuPHY test vectors. **Internal:** default mount
  `/mnt/cicd_tvs/develop/GPU_test_input/`. **External-facing:** set
  `$TEST_VECTOR_DIR` to your vector directory; tests that can't find vectors are
  skipped, not failed.
- Document only what exists in these files; verify against `README.md` and the source before adding claims.
