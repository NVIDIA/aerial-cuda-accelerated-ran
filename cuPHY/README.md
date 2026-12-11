# cuPHY Software Development Kit (SDK)

## Overview

The cuPHY SDK is the physical-layer (L1) GPU-accelerated library within the Aerial SDK.
This README focuses on how the cuPHY component is organized and how to use its examples and tests.
Repository-wide prerequisites (toolchains, CUDA, container usage, etc.) are documented in the top-level `README.md` of the Aerial SDK.

## Directory Layout

- `src/` – Core cuPHY library implementation.
  - `src/cuphy/` – Main CUDA/C++ implementations and public APIs for 5G NR physical-layer functions and pipelines.
  - `src/cuphy_channels/` – Channel level aggregations used by `cuPHY-CP` and examples and tests.
  - `src/cuphy_hdf5/` – HDF5-based utilities for reading and writing test vectors, configuration data, and other artifacts used by cuPHY non-realtime logging and to feed reference data for examples.
- `examples/` – Reference implementations and sample applications that demonstrate how to build complete PHY pipelines and key components using cuPHY.
  Typical examples include:
  - `pdsch_tx` – PDSCH transmit processing pipeline.
  - `pusch_rx_multi_pipe` – Multi-cell PUSCH receive processing pipeline.
  - `srs_rx_pipeline` – SRS-based channel estimation and beamforming pipelines.
  - `prach_receiver_multi_cell` – PRACH receiver.
- `test/` – Unit and component tests for cuPHY kernels and higher-level primitives
  (e.g., rate matching, modulation/demodulation, error correction, HDF5 IO, etc.).
  This directory also includes helper scripts such as `cuphy_unit_test.sh` to orchestrate running collections of tests.
- `nvlog/` – Structured logging utility used throughout cuPHY (and other parts of the SDK when integrated).
  It is tailored to the performance requirements of the library (low overhead, high throughput logging).
- `docs/` – Doxygen configuration (`docs/Doxyfile.in`) and related documentation assets.
- `cmake/` – CMake utilities and toolchain files used when building cuPHY as a standalone component.
- `util/` – Supporting utilities (e.g., MATLAB integration, performance collection scripts, LDPC helper data).

## Building cuPHY Examples

The cuPHY SDK includes several example applications that demonstrate the usage of different cuPHY components.
These examples are located in the `examples/` directory and their CMake targets are defined in each example's
`CMakeLists.txt`.

The commands below assume you are inside the Aerial/cuPHY development container and that the Aerial SDK source tree is
mounted at `/opt/nvidia/cuBB`. If your checkout is somewhere else, replace `/opt/nvidia/cuBB` with your Aerial SDK root.

### 1. Configure the build directory

Create and configure the `build/` directory from the Aerial SDK source root:

```shell
cd /opt/nvidia/cuBB
cmake -S . -B build -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE=cuPHY/cmake/toolchains/native \
  -DNVIPC_FMTLOG_ENABLE=OFF \
  -DASIM_CUPHY_SRS_OUTPUT_FP32=ON
```

`cmake -S . -B build` creates the `build/` directory and writes the CMake cache. Creating the directory with
`mkdir build` is not enough; CMake needs to generate files such as `build/CMakeCache.txt` and `build/build.ninja`.
If you do not need API documentation or Doxygen is not installed in your environment, add `-DBUILD_DOCS=OFF` to the
configure command.

### 2. Build individual example targets

Build from the source root by pointing CMake at the configured build directory:

```shell
cmake --build build --target cuphy_ex_pdsch_tx -j$(nproc)
```

To build multiple example targets in one command:

```shell
cmake --build build --target cuphy_ex_pdsch_tx cuphy_ex_pusch_rx_multi_pipe -j$(nproc)
```

The `-j$(nproc)` option builds in parallel using the number of available CPU cores. Use a smaller value such as `-j8`
if the machine runs out of memory during compilation.

You can also `cd` into the build directory first and build from there:

```shell
cd /opt/nvidia/cuBB/build
cmake --build . --target cuphy_ex_pdsch_tx cuphy_ex_pusch_rx_multi_pipe -j$(nproc)
```

Do not run `cmake --build .` from `/opt/nvidia/cuBB` unless that directory itself is the configured build directory.
If CMake prints `Error: could not load cache`, it usually means you are in the source directory instead of `build/`.

### 3. Target names

The build target names usually match the executable names, not the example directory names. For example:

- `examples/pdsch_tx/` defines the target `cuphy_ex_pdsch_tx`.
- `examples/pusch_rx_multi_pipe/` defines the target `cuphy_ex_pusch_rx_multi_pipe`.

The `cuphy_ex_` prefix means "cuPHY example" and helps avoid collisions with library, test, or directory names.

To see the exact targets generated in your build tree:

```shell
cd /opt/nvidia/cuBB/build
ninja -t targets | grep cuphy_ex
```

### 4. Build the curated example set

To build a curated set of key cuPHY examples, use the `cuphy_examples` target defined in `cuPHY/CMakeLists.txt`:

```shell
cmake --build build --target cuphy_examples -j$(nproc)
```

This is convenient for building a collection of demonstrator applications and pipeline reference implementations at once.

### 5. Run an example

After a successful build, example executables are placed under their build-tree example directories. For example:

```shell
cd /opt/nvidia/cuBB
./build/cuPHY/examples/pusch_rx_multi_pipe/cuphy_ex_pusch_rx_multi_pipe \
  -r 1 \
  -m 1 \
  -i ./testVectors/TVnr_7201_PUSCH_gNB_CUPHY_s0p0.h5
```

If the shell prints `No such file or directory` for an example executable, build that example target first and verify
that the path exists under `build/cuPHY/examples/...`.

## Running cuPHY Tests

The `test/cuphy_unit_test.sh` script in the cuPHY source tree provides a convenient wrapper for running
subsets of unit tests and collecting summaries; see the script itself for details and options.

## Documentation

The cuPHY build system can generate API documentation using Doxygen when `BUILD_DOCS` is enabled (this is `ON` by default in `CMakeLists.txt`).
When enabled, the `docs_doxygen` target is created and invoked as part of the build, producing HTML documentation in the build tree under `docs/`.

To (re)generate the documentation explicitly from the source root:

```shell
cmake --build build --target docs_doxygen
```

For more information on toolchains, global build options, and container usage, please refer to the top-level Aerial SDK `README.md`.


