# cmake/ — Build System Modules

This directory contains reusable CMake modules. The root `CMakeLists.txt` includes
`CompileOptions.cmake`, `Cuda.cmake`, and `CMakeFormat.cmake`. `CompileOptions.cmake` includes
the modules needed for SDK compile options. Each module uses `include_guard(GLOBAL)` so CMake
loads it only once.

## Modules

| Module | Purpose |
|---|---|
| `CompileOptions.cmake` | Defines `sdk::warnings` and `sdk::options` INTERFACE targets and `enable_cppcheck()`. Entry point — includes all other modules. |
| `CompilerWarnings.cmake` | `set_project_warnings()` — full project warning set for GCC, Clang, MSVC, CUDA. |
| `SanitizerOptions.cmake` | `ACAR_ENABLE_SANITIZER_*` options wired into `sdk::options`. See **Sanitizers** below. |
| `Sanitizers.cmake` | `enable_sanitizers()` — applies `-fsanitize=` flags to C/CXX only (not CUDA). Called by `SanitizerOptions.cmake`. |
| `Cuda.cmake` | `target_link_cuda()`, `detect_gpu_architecture()`, `check_cuda_architectures()`. |
| `CpuArchitecture.cmake` | `detect_cpu_architecture()`, `get_arch_lib_suffix()`. |
| `SystemLink.cmake` | `target_link_system_library()`, `target_include_system_directories()` — suppresses warnings from external deps. |
| `Utilities.cmake` | Generic helpers: env parsing, target enumeration, verbosity checks. |
| `cubb-utils.cmake` | `read_aerial_sdk_version_file()` — compile-time/runtime version sync. |
| `StaticAnalyzers.cmake` | `enable_clang_tidy()` — target-scoped C++ clang-tidy with the Python cache wrapper. |
| `ClangFormat.cmake` | `enable_clang_format()` — opt-in target/file/directory-scoped clang-format checks and rewrites. |
| `CMakeFormat.cmake` | `enable_cmake_format()` — opt-in file/directory-scoped CMake formatting checks and rewrites. |

## CUDA architecture defaults and overrides

The `cicd-test-arm-perf`, `asan-arm-debug`, and `tsan-arm-debug` presets default
`CMAKE_CUDA_ARCHITECTURES` to `90`. This value builds native code and PTX for
compute capability 9.0. It is a default, not a fixed limit. Other presets keep
their own architecture settings.

To build for a different GPU, pass a cache override when you configure. Run
these commands from the repository root inside the SDK development container:

```bash
cmake --preset asan-arm-debug -DCMAKE_CUDA_ARCHITECTURES="80;90"
cmake --build --preset asan-arm-debug
ctest --preset asan-arm-debug
```

To select the GPU architecture(s) visible on your local build machine, use
`native` instead of an explicit list:

```bash
cmake --preset asan-arm-debug -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build --preset asan-arm-debug
ctest --preset asan-arm-debug
```

`native` requires GPU and driver access during configuration. Expose them inside
the container when you use this option. It selects the build machine's visible
GPUs, not the GPUs on a different deployment machine. For GPU-less builders or
a different deployment target, use an explicit list. The CI presets use `90`,
not `native`, so their architecture selection does not depend on GPU detection.

Use `tsan-arm-debug` or `cicd-test-arm-perf` in all three commands for the other
lanes. Select a CPU toolchain that matches your build environment. An ARM preset
does not become an x86 preset when you change the GPU architecture.

The command-line `-D` value takes precedence over the configure preset. Quote
lists that contain semicolons. Supply the override each time you configure:
a later `cmake --preset asan-arm-debug` without `-D` applies `90` again. The build
and test commands use the configured build directory; they do not configure it
again. Use separate directories for ASan and TSan. Do not set the deprecated
`CUPHY_GENCODE_ARCH_LIST` variable with this override.

The `cuPHY-CP/scripts/run_ctest.sh` wrapper configures before it builds. Check
that the wrapper accepts an architecture override before you use it for a
non-default GPU. If it does not, use the three direct commands above. Setting
`CMAKE_CUDA_ARCHITECTURES` as a shell environment variable does not replace the
explicit `-D` override shown here.

For focused sanitizer test registration, see
[`tests/README.md`](tests/README.md).

## Static checks

From the repo root, inside the SDK devel container:

```bash
cmake --preset static-check
cmake --build --preset static-check
```

This runs clang-tidy and cppcheck while building `oran`, `fapi_test_helpers`,
and `oran_fapi_tests`. It also builds their dependencies, but doesn't check
the whole SDK. Findings fail the build.

It doesn't run the tests or fix files.

## Clang-tidy

Clang-tidy is disabled by default and is never installed globally through
`CMAKE_CXX_CLANG_TIDY`. Enable it explicitly and opt targets in one at a time:

```bash
cmake ... -DENABLE_CLANG_TIDY=ON
```

```cmake
enable_clang_tidy(my_cpp_target)
```

The helper finds clang-tidy only when invoked for an opted-in target, requires
Python for `cmake/helpers/clang_tidy_cache.py`, uses the build compile database
and project C++ standard, and passes `-warnings-as-errors=*`. The cache can be
disabled with `-DENABLE_CLANG_TIDY_CACHE=OFF`. CUDA per-file clang-tidy is
intentionally outside this rollout; add targets incrementally after local
validation.

The root `.clang-tidy` `HeaderFilterRegex` is path-independent, so headers are
analyzed the same way regardless of the checkout directory name.

## Clang-format

Clang-format is disabled by default. Enable it explicitly and opt targets in
one at a time:

```bash
cmake ... -DENABLE_CLANG_FORMAT=ON
```

The repository has one `.clang-format` configuration in its root directory.

```cmake
enable_clang_format(my_cpp_target)
enable_clang_format(my_cpp_target FILES source.cpp include/header.hpp)
enable_clang_format(my_tree DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
```

The `enable_clang_format()` function creates `<name>-clang-format-check`, which runs
`clang-format --dry-run --Werror --style=file`, and
`<name>-clang-format-fix`, which rewrites the selected files. File selection:

- Without `FILES` or `DIRECTORY`: the target's `SOURCES` plus its header file
  sets (`HEADER_SET`, `INTERFACE_HEADER_SET`), so `FILE_SET HEADERS` and
  INTERFACE libraries are covered.
- `FILES`: only the listed files.
- `DIRECTORY`: every supported file under the directory, including headers no
  target lists. The first argument then only names the generated targets.

Supported extensions are C/C++/CUDA (`c cc cpp cxx h hh hpp hxx cu cuh`).
Files in the build tree (for example `generate_export_header()` output) are
skipped. When the option is enabled, `clang-format-all` checks every opt-in
and `clang-format-fix-all` rewrites every opt-in. With no opt-ins, these
aggregate targets do nothing.

## CMake-format

CMake-format is disabled by default. Enable it when you want to check opted-in CMake files:

```bash
cmake ... -DENABLE_CMAKE_FORMAT=ON
```

The repository has one `.cmake-format.yaml` configuration in its root directory. Opt files in
explicitly, or opt in a whole directory:

```cmake
enable_cmake_format(FILES cmake/CMakeFormat.cmake)
enable_cmake_format(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
```

`DIRECTORY` selects every `CMakeLists.txt`, `*.cmake` and `*.cmake.in` under the directory.
`cmake-format-all` checks every opted-in file without changing it.
`cmake-format-fix-all` rewrites every opted-in file and must be invoked explicitly.

## Format presets

The `format-check` configure preset turns on both format options (and tests, so opt-ins in test
directories are registered) without compiling anything. The build presets of the same name run
the checks or the rewrites:

```bash
cmake --preset format-check
cmake --build --preset format-check   # cmake-format-all + clang-format-all
cmake --build --preset format-fix     # cmake-format-fix-all + clang-format-fix-all
```

Run these inside the Aerial container so the tool versions match CI.

## Pre-commit hook (optional)

An opt-in git pre-commit hook in `tools/git-hooks/` automatically formats and
re-stages fully staged regular files in `cuPHY-CP/oran/`, then verifies the result
with the CI format checks. Partially staged files stop safely; nothing outside
the opt-in is rewritten. `tools/git-hooks/pre-commit --check` remains diagnostic-only.
Install is one command per clone, from anywhere in the repository:

```bash
"$(git rev-parse --show-toplevel)/tools/git-hooks/install.sh"
```

See `tools/git-hooks/README.md` for details, the fix workflow, and limitations.

## Using sdk:: Targets

New code should link both targets:

```cmake
target_link_libraries(<target> PRIVATE sdk::options sdk::warnings)
```

- `sdk::warnings` — enforces the full warning set (warnings-as-errors for new code)
- `sdk::options` — enforces C++20 + inherits any active sanitizer flags

Legacy targets do not need to link these.

## cppcheck

cppcheck is disabled by default. Enable it explicitly and opt targets in one at
a time:

```bash
cmake ... -DENABLE_CPPCHECK=ON
```

```cmake
enable_cppcheck(my_cpp_target)
```

With the option ON, configuration fails if the executable is unavailable, and
`enable_cppcheck()` sets the target's `CXX_CPPCHECK` property to the shared
checker command (`CUBB_CPPCHECK_COMMAND`). cppcheck then runs next to the
compiler for every C++ source of the target, and `--error-exitcode=2` makes
findings fail the build. Suppress a false positive inline with
`// cppcheck-suppress <id>`. No target receives cppcheck automatically.

## Running the control-plane tests (CTest)

The unit and integration tests for the control plane (cuPHY-CP) run with CTest inside the Aerial container, on a
server with an NVIDIA GPU (some tests initialize CUDA and fail without one). They exercise control-plane logic such
as the SCF FAPI parsers and C-Plane message generation; they do not validate GPU signal processing. For a GPU check,
run a cuPHY example (see `cuPHY/README.md`).

Use the `cicd-test-x86` preset on an x86_64 server and `cicd-test-arm` on a Grace (aarch64) server. The build
directory is `build-<preset>`:

```bash
# x86_64
cmake --preset cicd-test-x86
cmake --build build-cicd-test-x86
ctest --preset cicd-test-x86

# aarch64 (Grace)
cmake --preset cicd-test-arm
cmake --build build-cicd-test-arm
ctest --preset cicd-test-arm
```

Test filters (shown for x86_64; use `cicd-test-arm` on Grace):

- Run a subset: `ctest --preset cicd-test-x86 -R <name-pattern>`. List the tests with `ctest --preset cicd-test-x86 -N`.
- Skip the tests that need test vectors: `ctest --preset cicd-test-x86 -LE requires-tvs`.

Tests labeled `requires-tvs` are the three `cplane_tb_*` tests (about 40 minutes in total), `testmac_core.copy_tv` and
`testmac_core.unit_tests` (about 2 minutes). Generate the vectors first (see `testVectors/README.md`) or skip them.
`testmac_core.unit_tests` initializes CUDA, so a run with `-LE requires-tvs` does not check that the CUDA driver works.

**Test vectors.** `testmac_core.copy_tv` copies the test vectors for the launch patterns `60` and `66c` from
`/mnt/cicd_tvs/develop/GPU_test_input`, or from the directory in `TESTVECTOR_DIR` if it is set (set it inside the
container). `ctest --preset cicd-test-x86 -R testmac_core` therefore needs the full set of generated test vectors, not a
single-channel set.

**Changes to the source tree.** The tests copy test vectors into `testVectors/` and generate configuration files in
the source tree, so `git status` reports modified and untracked files after a run. The `cplane_tb_*` tests run
`git restore` on these configuration files when they finish, which discards any local edits to them:

- `cuPHY-CP/cuphycontroller/config/cuphycontroller_F08_CG1.yaml`
- `cuPHY-CP/cuphycontroller/config/l2_adapter_config_F08_CG1.yaml`
- `cuPHY-CP/cuphycontroller/config/cuphycontroller_nrSim_SCF_CG1.yaml`
- `cuPHY-CP/cuphycontroller/config/l2_adapter_config_nrSim_SCF_CG1.yaml`
- `cuPHY-CP/ru-emulator/config/config.yaml`
- `cuPHY-CP/testMAC/testMAC/test_mac_config.yaml`
- `cuPHY/nvlog/config/nvlog_config.yaml`
- `testVectors/cuPhyChEstCoeffs.h5`

Commit or stash local edits to these files before running the `cplane_tb_*` tests, and clean the tree before
committing.

## Sanitizers

### Options

All default `OFF`. Forced `OFF` on unsupported platforms (capability-probed at configure time).

| CMake Option | Sanitizer | Notes |
|---|---|---|
| `ACAR_ENABLE_SANITIZER_ADDRESS` | AddressSanitizer (ASan) | Detects heap/stack/global memory errors |
| `ACAR_ENABLE_SANITIZER_LEAK` | LeakSanitizer (LSan) | Shares ASan runtime; enable together |
| `ACAR_ENABLE_SANITIZER_UNDEFINED` | UndefinedBehaviorSanitizer (UBSan) | Detects signed overflow, misalignment, etc. |
| `ACAR_ENABLE_SANITIZER_THREAD` | ThreadSanitizer (TSan) | Mutually exclusive with ASan/LSan (enforced at configure time) |
| `ACAR_ENABLE_SANITIZER_MEMORY` | MemorySanitizer (MSan) | Clang only; mutually exclusive with all other sanitizers (enforced at configure time); requires fully instrumented stdlib |
| `ACAR_ENABLE_SANITIZER_POINTER_COMPARE` | ASan pointer-pair checks | GCC only; requires ASan to be active; enables `-fsanitize=pointer-compare,pointer-subtract`; needs `detect_invalid_pointer_pairs=2` in `ASAN_OPTIONS` (set automatically by the `asan-*` presets) |

### Usage

Use the CMake presets from the repository root. The presets enable the
required test options, sanitizer compile flags, and runtime environment
variables. Runtime variables live in the hidden `asan-env` and `tsan-env`
presets in `CMakePresets.json`; update those presets instead of copying
sanitizer option strings into CI scripts.

```bash
cmake --list-presets=all
```

The `asan-*` presets enable **AddressSanitizer + LeakSanitizer + UBSan + pointer-compare/subtract**
together in a single build. There is no standalone ubsan/lsan preset — those sanitizers always
run as part of the asan preset bundle.

Local x86 ASan validation for the lowercase `cuphy-cp` CTest set:

```bash
cmake --preset asan-x86-debug
cmake --build --preset asan-x86-debug
ctest --preset asan-x86-debug
```

TSan follows the same flow with `tsan-x86-debug` or `tsan-arm-debug`. TSan is
mutually exclusive with ASan/LSan.

Suppression files for known third-party false positives: `tools/lsan_suppressions.txt`,
`tools/ubsan_suppressions.txt`, `tools/tsan_suppressions.txt`.
