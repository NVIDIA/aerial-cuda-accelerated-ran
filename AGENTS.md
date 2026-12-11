# cuBB - NVIDIA Aerial CUDA-Accelerated RAN SDK

cuBB is NVIDIA's Aerial CUDA-Accelerated RAN SDK: a full 5G NR baseband stack
implementing Layer 1 (cuPHY) and Layer 2 (cuMAC) for real-time base-station
processing on NVIDIA GPU+CPU platforms (e.g., Hopper/Ampere, Grace Hopper). It is a
C++20/CUDA17 monorepo with optional Python bindings (pyAerial). cuPHY runs the
GPU-accelerated physical layer (LDPC/Polar coding, OFDM, MIMO, channel
estimation); cuPHY-CP integrates the control plane (PHY driver, L2 adapter, SCF
FAPI, fronthaul, RU emulator).

## Slot data-flow (how a slot crosses the whole stack)

DL spine: L2/MAC -> SCF FAPI messages (DL_TTI/UL_TTI/TX_DATA over nvIPC) -> cuPHY-CP.
cuPHY-CP: the SCF adapter (scfl2adapter) parses FAPI into per-cell `slot_command`s; a per-slot tick loop drives the PHY driver (cuphydriver).
cuphydriver launches the cuPHY GPU L1 channel pipelines (DL: PDSCH/PDCCH/PBCH/CSI-RS/BFW; UL: PUSCH/PUCCH/PRACH/SRS).
aerial-fh-driver (de)packetizes IQ as O-RAN fronthaul to/from the RU (or ru-emulator); UL reverses the spine (RU -> cuPHY -> FAPI indications -> L2).
cuMAC / cuMAC-CP are L2-side scheduling sidecars (`cumac_cp` over nvIPC) that feed the FAPI upstream - they are NOT in the per-slot L1 datapath.

## Subsystems

| Dir | Role |
|-----|------|
| `cuPHY/` | GPU-accelerated 5G NR physical layer (L1) in CUDA - e.g., channel coding, modulation, MIMO, channel estimation. |
| `cuPHY-CP/` | Control-plane integration: PHY driver, L2 adapter, SCF FAPI interface, fronthaul driver, RU emulator. |
| `cuMAC/`, `cuMAC-CP/` | GPU-accelerated L2/MAC scheduling (built by default; disable with `ENABLE_CUMAC=OFF`). |
| `pyaerial/` | Optional Python bindings, pyAerial (built by default; disable with `ENABLE_PYAERIAL=OFF`). |
| `5GModel/` | MATLAB/Python 5G NR reference models that generate validation test vectors; see `5GModel/AGENTS.md`. |
| `testVectors/` | Repository test-vector entry point and fixture layout; see `testVectors/README.md`. |
| `testBenches/` | Test vectors, simulation harnesses, and CICD performance scripts. |
| `aerial_common/` | Shared C++ utilities: header-only containers/helpers and the GSL contract configuration used across the SDK; see `aerial_common/AGENTS.md`. |
| `cmake/` | Shared CMake utilities (`cubb-utils.cmake`); options use the `ACAR_` prefix. |
| `cubb_scripts/` | Host provisioning and helper scripts: the `install/` Make-driven Aerial host installer (kernel, DOCA/drivers, NIC firmware, PTP services) and launch-pattern/config generators; see `cubb_scripts/AGENTS.md`. |

## Fixtures & data

Never commit real usernames, hostnames, IPs, passwords, or other
personal/identifying data into fixtures, configs, manifests, or sample data -
use synthetic placeholders only.

## Public export

Most of this tree is mirrored to the public GitHub repository; a small set of
internal-only directories is stripped at export time. Treat every exported
file as customer-visible: keep internal hosts, CI references, and
internal-only paths out of its code comments, docs, and sample data, and
never reference a stripped path from an exported file. Files inside the
stripped directories are not mirrored and may document internal
infrastructure directly; when unsure whether a file is exported, treat it
as exported.

## Container

Builds and tests run **inside the Aerial container**, which supplies the CUDA
toolchain and dependencies. Launch it with `run_aerial.sh` (it sources
`cuPHY-CP/container/setup.sh` for the image coordinates, pulls the image when `AERIAL_REPO` names a registry, and runs it):

```bash
git lfs pull                                # first time: fetch LFS payloads
./cuPHY-CP/container/run_aerial.sh          # interactive shell inside the container
```

`run_aerial.sh` resolves the image coordinates
(`$AERIAL_REPO$AERIAL_IMAGE_NAME:$AERIAL_VERSION_TAG`) from
`cuPHY-CP/container/setup.sh` and pulls that image when `AERIAL_REPO` names a
registry. The public release publishes no image: its `setup.sh` leaves
`AERIAL_REPO` empty, so build the image once with
`(cd cuPHY-CP/container && ./build_base.sh && ./build_devel.sh)` and
`run_aerial.sh` then starts the local image without pulling. You do not select
the image by hand. `setup.sh` is configuration sourced by the launcher; do not
run it directly.

For non-interactive (one-shot) builds and tests, pass the whole command as a
**single quoted string**; the script joins its arguments and hands them to the
container's `bash -c`, exiting when the command finishes. Select the CMake
preset that matches the target architecture; `run_aerial.sh` selects the
container platform, not the CMake preset:

```bash
# x86_64 host
./cuPHY-CP/container/run_aerial.sh 'cmake --preset minimal-x86 && cmake --build build-minimal-x86'

# aarch64/Grace host
./cuPHY-CP/container/run_aerial.sh 'cmake --preset minimal-arm && cmake --build build-minimal-arm'
```

- **Quoting hazard:** do NOT wrap the command in an extra `bash -c '...'`.
  The launcher joins its arguments with spaces and runs the result under
  `bash -c`, so the inner quotes are lost and a leading `cd` takes effect in a
  throwaway shell. The command then runs in `/opt/nvidia/cuBB` instead of the
  directory you named. If you need a `cd`, put it inside the single quoted string.
- **Pull latency:** when `AERIAL_REPO` names a registry, every invocation
  runs `docker pull` first (can take minutes); there is no skip flag. With an
  empty `AERIAL_REPO` (the release) it does not pull. Interactive mode (`-it`) is added only when
  stdin is a TTY.
- **Worktrees:** the launcher mounts the checkout that contains the
  `run_aerial.sh` you run, at `/opt/nvidia/cuBB`. To build a git worktree, run
  that worktree's own `cuPHY-CP/container/run_aerial.sh`; no `cd` is needed. The
  main checkout's script only sees a worktree that lives under the repo
  directory (e.g. `<repo>/.worktrees/<name>` ->
  `/opt/nvidia/cuBB/.worktrees/<name>`), and then you must `cd` there inside the
  quoted command. A worktree elsewhere is not visible to the main checkout's
  script.
- **Parallelism:** use the default Ninja job pools (`ACAR_ENABLE_JOB_POOLS=ON`),
  which size compile concurrency from available memory at configure time.
  Direct `cmake --build` commands leave the global job count at Ninja's default;
  the compile pools still apply. The Phase4 script
  `testBenches/phase4_test_scripts/build_aerial_sdk.sh` reads the recommended
  global job count from `job_pool_config.txt` unless `BUILD_JOBS` is set.
  Direct CMake builds do not read that recommendation. For an explicit global
  override, use `BUILD_JOBS=<n>` with the Phase4 script or `--parallel <n>` with
  `cmake --build`; neither disables the compile pools. See `cmake/JobPools.cmake`
  for the memory budgets and pool settings. Pools apply only to Ninja builds
  and can be disabled with `-DACAR_ENABLE_JOB_POOLS=OFF`. Keep
  `CCACHE_DISABLE=1` in sandboxes (see Build).
- **Container detection:** agents may check whether they are already running
  inside a container by testing for `/.dockerenv` (for example,
  `test -f /.dockerenv`) before choosing how to run container-dependent
  commands. This identifies a container environment, not necessarily the
  Aerial container.
- **Detached mode:** for a persistent dev container instead of one-shot,
  run `run_aerial.sh -d` (no trailing cmd -> keepalive via `tail -f
  /dev/null`; with a trailing cmd -> runs it in the background). Container
  name is `c_aerial_$USER`. Attach with
  `./cuPHY-CP/container/attach_aerial.sh` (wraps
  `docker exec -it c_aerial_$USER /bin/bash`) or call `docker exec`
  directly. `-p`/`--modify-prompt` prefixes the shell's PS1 with
  `[host: /path/to/sdk]`. Stop with `docker stop c_aerial_$USER`.
- **MPS pipe paths:** choose a short, local `CUDA_MPS_PIPE_DIRECTORY`, not a
  deeply nested workspace path. Use the same setting for the MPS daemon and
  its clients. Keep directories separate for different users and nodes.

## Build

Run builds **inside the container**; a host build fails without the CUDA
toolchain. Two entry points exist, with **distinct** `--preset` vocabularies -
do not mix them:

- **Canonical** (wraps CMake; used by CI and the test benches):
  `./testBenches/phase4_test_scripts/build_aerial_sdk.sh`, whose `--preset` is
  one of exactly `{perf, perf_mlchest, perf_mlbfw, 10_02, 10_04, 10_04_TM, 10_04_low_memory,
  10_02_SRS_10_04}`. This stable public interface resolves
  `build_aerial_sdk.sh --preset <profile>` to
  `phase4-<profile>-<arch>` in `CMakePresets.json`; it is wrapper
  orchestration, not a direct CMake preset name. The wrapper accepts exactly
  the `--toolchain` values `{bf3, devkit, grace-cross, native, r750, x86-64}`
  from `cuPHY/cmake/toolchains/`, matching its `valid_tc_files` list.
  Its `cmake --build` step (not configure) runs through `rt_wrapper`
  (`sudo -E chrt -r 30 taskset --cpu-list <isolated-cpus> setpriv --reuid
  <you> ...`): the compile gets RT priority on the host's isolated CPUs but
  still runs as the invoking user. If that chain exits non-zero for any
  reason (no sudo, no isolated CPUs, or a real compile error), the build is
  re-run once without it, so a failing build prints its errors twice. Its
  default build directory is `build.$ARCH`, relative to the current
  directory (run it from the repo root); the `-B` it passes overrides the
  preset's `build.<profile>.<arch>` binaryDir, so set `--build_dir/-b` to
  share a tree with direct-CMake builds. Other flags: `--targets`,
  `--build-only`, `--cuda-archs`, `--dry-run/-d` (prints the commands).
  Defaults: preset `perf`; toolchain from the preset (`grace-cross` on
  aarch64, `devkit` on x86_64).
- **Direct CMake:** `cmake --preset <p>` where `<p>` comes from
  `CMakePresets.json` (`minimal-x86`, `minimal-arm`, `cicd-test-x86`,
  `asan-x86-debug`, `phase4-perf-x86_64`, ...). Phase4 direct CMake calls use
  the resolved public configure preset, for example
  `cmake --preset phase4-perf-x86_64`; do not pass that name to the wrapper.
  A toolchain file is mandatory - configure FATAL_ERRORs without
  `CMAKE_TOOLCHAIN_FILE`; the presets set it. Non-Phase4 direct presets use
  `build-<preset>`, while Phase4 direct presets use the profile-specific
  `build.<profile>.<arch>` directory:

```bash
cmake --preset minimal-x86
cmake --build build-minimal-x86 --target <target>   # e.g. test_example, a small cuPHY example
```

- In sandboxed/restricted environments set `CCACHE_DISABLE=1` - the ccache tmp
  dir is read-only there and the build will otherwise fail.
- With `ENABLE_IMPLICIT_CONVERSION_WARNINGS=OFF` (default), root CMake
  applies `-Werror` to C/C++ and `-Werror=all-warnings` to CUDA for the
  subdirectories added after that block. `sdk::warnings` adds a stricter
  target-scoped warning set, with warnings-as-errors controlled by
  `ACAR_WARNINGS_AS_ERRORS` (default ON). Omitting that target does not
  disable the root flags.
  Enabling implicit-conversion warnings selects `-Wconversion` and
  `-Wsign-conversion` instead of the root warnings-as-errors flags; it does
  not disable warnings-as-errors supplied by `sdk::warnings`.

## How to start L1

Get approval before starting L1 on shared hardware. Startup uses `sudo`
and changes CUDA MPS state.

### Phase4 tests (common end-to-end workflow)

Follow `testBenches/AGENTS.md` and the "Run Test" section of
`testBenches/phase4_test_scripts/README.md` for prerequisites and parameters.
Run `run1_RU.sh` on the RU emulator host, usually separate from the DU.
On the DU, run `run2_cuPHYcontroller.sh` and `run3_testMAC.sh` in separate
containers (or two sessions in one container). The controller script
launches `cuphycontroller_scf` directly and manages MPS itself; do not
substitute `run_l1.sh`.

### OAI quickstart

For OAI, follow `cubb_scripts/install/README.md` and
`cubb_scripts/install/quickstart-oai.sh`. The external OAI Compose setup
runs `run_l1.sh` in the `nv-cubb` container.
Read `run_l1.sh` before running it directly: it requires a built SDK inside
the Aerial container, takes a configuration name (not a YAML path), and
setting `RU_MAC` edits the selected YAML in place with `sudo sed`. Revert
that edit before committing. `cuBB_SDK` defaults to the current directory,
so run it from the repo root unless that variable is set. It looks for
`cuphycontroller_scf` only under `build.$ARCH/` and `build/`, and with no
name it picks a config by platform (`P5G_WNC_GH` on unknown hosts).

## CMake conventions

See `cmake/README.md` for the authoritative build-system details. New targets
should link `sdk::options` and `sdk::warnings`; these provide the project C++20
and warning policy plus active sanitizer options. Existing legacy targets are
not required to be migrated. Use the repository's `asan-*` or `tsan-*` presets
for sanitizer builds and the suppression files under `tools/` when applicable.

aerial_sdk can be added as a subdirectory of another project, where
`CMAKE_SOURCE_DIR` is the parent's root. Build root-relative paths from
`${aerial_sdk_SOURCE_DIR}` and file-relative paths from
`${CMAKE_CURRENT_SOURCE_DIR}` or `${CMAKE_CURRENT_LIST_DIR}`. Use
`CMAKE_SOURCE_DIR` only to test whether a directory is the top-level project
(`CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR`).

## Testing

Tests are CTest-based and wired per subsystem. Run them through the test presets
in `CMakePresets.json` (they set `ENABLE_TESTS=ON`) or a subsystem's own entry
point - the cuPHY-CP `cuphy-cp` ctest lane (`cuPHY-CP/AGENTS.md`), pyAerial's
`scripts/run_unit_tests.sh` (`pyaerial/AGENTS.md`), `test_scfl2adapter`
(`cuPHY-CP/scfl2adapter/lib/scf_5g_fapi/AGENTS.md`), and the testBenches perf
harness. Never delete or silently disable a failing test to green a build: mark
it `DISABLED TRUE` in its CMakeLists and open a tracking issue to fix it.

For the `cuphy-cp` ctest lane (presets, GPU requirement, `-LE requires-tvs`, test vectors and the
configuration files the tests modify), see `cmake/README.md` ("Running the control-plane tests (CTest)").

## C++20 / CUDA standards

- C++ standard is **C++20** (`CMAKE_CXX_STANDARD 20`, required); CUDA standard
  is **17**. Do not introduce C++23-only constructs.
- Error handling: use `tl::expected` - never roll a custom Result/Either type.
- Use `std::filesystem`, `std::string_view`, and `libfmt` (the fmt library -
  **not** `std::format`).
- Logging: NVLOG/libfmt **cannot bind a reference to a packed-struct field**.
  Copy the field into a local variable first, then pass the local to any
  `NVLOG*_FMT` macro.
- Prefer `final` classes, NSDMI (non-static data member initializers), and
  `inline static` members.
- Use **include guards**, not `#pragma once`.
- Non-void returns are typically `[[nodiscard]]` where ignoring the result is a
  bug (enforced most strictly in the SCF FAPI parsers; critical for `tl::expected`
  results). A convention, not a universal invariant - not every getter carries it.
- New CMake options use the `ACAR_` prefix, not `ENABLE_`/`BUILD_`/`CUPHY_` (this
  applies to newly introduced options; existing `ENABLE_*` such as `ENABLE_CUMAC`
  / `ENABLE_PYAERIAL` remain).
- Prefer `CMAKE_CURRENT_LIST_DIR` over `__FILE__`.

## Git conventions (NVIDIA-internal contributors)

- Commit first line: `[JIRA: GT-xxxxx] <description>` (note the colon-space
  inside the brackets; not a bare `GT-xxxxx:`).
- Main branch for PRs/MRs is `develop`.

**External-facing:** With no NVIDIA ticket, omit the `[JIRA: ...]` commit prefix
and use your own fork-local conventions.

## Local overrides

If a file named `AGENTS.local.md` exists at the repository root, read it for
environment-specific setup (personal tooling, MCP servers, machine paths). It is
optional; keep it out of version control (add it to `.gitignore` or
`.git/info/exclude`). A public clone will not have one, in which case there is
nothing to load.

## Python

- The current Aerial devel container uses Python 3.12. Select the interpreter
  in this order:
  1. Use a virtual environment owned by the component or task when it exists.
     For example, pyAerial uses `pyaerial/.venv`; other components may document
     their own environment.
  2. Otherwise, use the cuBB root `.venv` when it exists
     (`/opt/nvidia/cuBB/.venv` inside the container).
  3. If neither exists, use the system-wide `python3`/`pip3` installation.
- Do not create a new virtual environment solely for general repository work.
  Follow a component's README when that component requires or provides one.

```bash
# Component or root venv, when present:
<venv>/bin/python script.py
<venv>/bin/pip install <package>

# No applicable venv:
python3 script.py
pip3 install <package>
```
