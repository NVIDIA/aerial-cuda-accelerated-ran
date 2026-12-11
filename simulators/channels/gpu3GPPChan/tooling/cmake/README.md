<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# gpu3gppchan CMake modules

This directory contains component-specific CMake support code. The main
standalone and SDK integration logic remains in `../CMakeLists.txt` and
`../src/CMakeLists.txt`.

## `WindowsDeps.cmake`

`WindowsDeps.cmake` is included only for a top-level standalone Windows build.
It closes dependency gaps specific to Windows wheel production:

- HDF5 and yaml-cpp are fetched at pinned versions. Thread-safe HDF5 is built
  as a DLL; yaml-cpp is static. Both use unmodified upstream source.
- The resulting HDF5 variables are exposed in the form consumed by
  `../src/CMakeLists.txt`.
- If a full CUDA Toolkit has not already provided `CUDA::curand`, the module
  generates a `curand.lib` import library from the `curand64_10.dll` installed
  by the `nvidia-curand` Python package.

The import-library generation requires the MSVC `dumpbin` and `lib` tools.
Linux builds do not include this module and instead use the system HDF5,
yaml-cpp, CUDA Toolkit, and cuRAND targets.

Do not include `WindowsDeps.cmake` directly from examples or language bindings.
Dependency selection belongs at the component's top-level CMake boundary so
all consumers see the same targets and pinned versions. See
`../python/README.md` for the complete Windows wheel prerequisites and build
command.

## `WindowsMathDx.cmake`

Windows builds use the unmodified MathDx 26.06.1 SDK, downloaded with a pinned
SHA256 unless `mathdx_DIR` explicitly selects that version. It contains
cuFFTDx 1.7.3, commonDx 1.5.1, and CUTLASS 4.5.2. Linux dependency discovery
is unchanged.

The module enables C++ alternative tokens in NVCC and standards-conforming
MSVC parsing and `__cplusplus`. A configure-time compilation checks an FFT
descriptor and the CUTLASS unsigned-type trait before the library is built.
An incompatible compiler fails configuration; the build never copies or
rewrites SDK headers. Full Windows wheel builds and numerical tests are still
required to validate a compiler/SDK combination.
