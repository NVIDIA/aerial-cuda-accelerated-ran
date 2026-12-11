<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# gpu3gppchan examples

This directory contains C++/CUDA demonstration programs and native regression
benches for `gpu3gppchan`. Native test sources, including the Clause 7.5 and
wrap-around benches, live beside their CMake files here. The scripts under
`../test/` invoke the built executables and check results; they do not rewrite
the native test sources.

## Executables

| Directory | CMake target | Purpose |
| --- | --- | --- |
| `fading_chan/` | `fading_chan_ex` | Run the GPU AWGN/TDL/CDL link-level path using an HDF5 test vector. |
| `ofdm/` | `ofdm_mod_demod` | Exercise GPU OFDM modulation/demodulation and compare round-trip or test-vector samples. |
| `tdl_chan/` | `tdl_chan_ex` | Run configurable GPU TDL time- and frequency-domain channels. |
| `cdl_chan/` | `cdl_chan_ex` | Run configurable GPU CDL channels and antenna-array layouts. |
| `gauNoiseAdder/` | `gau_noise_adder_ex` | Add GPU-generated Gaussian noise at a selected SNR. |
| `sls_chan/` | `sls_chan_ex` | Run the YAML-configured CPU or GPU system-level UMa, UMi, or RMa stochastic channel model, including CPU ISAC support. |
| `sls_chan_wraparound/` | `gpu3gppchan_wraparound_mobility_test` | Verify native 7-/19-site service-map re-entry, disabled motion, and CPU/GPU channel behavior. |
| `sls_chan_clause75/` | `gpu3gppchan_clause75_test` | Check model equations, penetration loss, cluster pruning, and CPU/GPU CRN fields and memory modes. |

The two native regression benches are enabled by
`ACAR_GPU3GPPCHAN_BUILD_TESTS=ON` (or standalone `BUILD_TESTING=ON`).
The Clause 7.5 bench also builds with `gpu3gppchan_examples` when tests are
enabled. `../test/run_cicd_all.sh` calls the registered CPU/GPU cases and
checks their results; it does not modify the native test sources.

Each native bench has separate CPU and GPU CTest entries:
`gpu3gppchan_clause75`, `gpu3gppchan_clause75_gpu`,
`gpu3gppchan_wraparound_mobility`, and
`gpu3gppchan_wraparound_mobility_gpu`. Build the corresponding target before
running its tests. For example:

```bash
cmake --build <build-dir> --target gpu3gppchan_clause75_test
ctest --test-dir <build-dir> -R '^gpu3gppchan_clause75(_gpu)?$' --output-on-failure
```

The CPU Clause 7.5 case exercises the CPU field generator; the GPU case uses
GPU generation and sampling. Both also run the host-side model-equation checks
and compare the CPU FFT filter with a direct DFT on a rectangular embedding.
Both check the production UMa NLOS SF/log-delay-spread correlation against
Table 7.5-6 using 2048 fixed-geometry independent links (level 0): the measured
correlation must be within 0.08 of -0.4. Separate field checks cover spatial
covariance, floor independence, and independence of raw LSP parameters.

Most targets include a minimal `dummy.cu` translation unit so CMake treats the
executable as CUDA-capable and performs the required CUDA device-link step.

## Run examples

After building the component, run an example from the standalone build
directory. By default, `tooling/build.sh` uses `build.$(uname -m)`; set
`GPU3GPPCHAN_STANDALONE_BUILD_DIR` when a different build directory is used.
Pass `-h` to an executable to see its supported inputs and options:

```bash
BUILD_DIR="${GPU3GPPCHAN_STANDALONE_BUILD_DIR:-build.$(uname -m)}"
"${BUILD_DIR}"/examples/tdl_chan/tdl_chan_ex -h
"${BUILD_DIR}"/examples/cdl_chan/cdl_chan_ex -h
"${BUILD_DIR}"/examples/sls_chan/sls_chan_ex -h

# Run the system-level channel with a YAML configuration.
"${BUILD_DIR}"/examples/sls_chan/sls_chan_ex \
  config/statistic_channel_config.yaml
```

Some examples accept or generate HDF5 data. Generated `.h5`/`.hdf5` files are
build or test artifacts and are ignored by Git. Use the verification runners
under `../test/` when pass/fail comparison against reference behavior is
required.
