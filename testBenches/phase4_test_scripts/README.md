# Running Phase-4 Tests

The scripts in `$cuBB_SDK/testBenches/phase4_test_scripts` can be used to run phase-4 tests (also known as cuBB tests).

## Quick Start with Test Configuration Parser

The recommended way to run tests is using the test configuration parser, which automatically generates all required parameters from a test case string.

### Prerequisites

1. **Have two systems available and log into both** (a DU node and an RU node)
2. **Ensure codebase is on shared NFS** - All nodes must have access to the same `$cuBB_SDK` directory via shared network filesystem
3. **Configure and verify the PTP roles:**
   - These Phase-4 scripts do not install or reconfigure PTP.
   - The Aerial host installer defaults to `PTP_ROLE=client`, which configures the node as the PTP slave/timeReceiver for use with an external grandmaster.
   - For a direct DU/RU-emulator pair without an external grandmaster, provision the DU as `client` and the RU-emulator host as `master`. Pass the role through the platform-specific `make install` commands in [`cubb_scripts/install/README.md`](../../cubb_scripts/install/README.md).
   - Verify that both nodes are PTP synchronized before running the test.
4. **Deploy containers:**
   - DU node: Either two containers (DU1 for main operations, DU2 for testMAC) OR one container with two sessions
   - RU node: One container (RU)
5. **Prepare test information:**
   - Test case string (e.g., `F08_6C_79_MODCOMP_STT480000_EH_1P`)
   - Host configuration (e.g., `CG1_R750`, `CG1_CG1`, `GL4_R750`, or `MGX1_MGX1`)

### Test Configuration and Setup

| Container | Command | Description |
|-----------|---------|-------------|
| DU1 | `$cuBB_SDK/testBenches/phase4_test_scripts/parse_test_config_params.sh "F08_6C_79_MODCOMP_STT480000_EH_1P" "CG1_R750" test_params.sh` | Generate parameter file from test case string |
| DU1 | `source test_params.sh` | Load parameters into environment |
| RU | `source test_params.sh` | Load parameters into environment |

### Build and Configure

| Container | Command | Description |
|-----------|---------|-------------|
| DU1* | `$cuBB_SDK/testBenches/phase4_test_scripts/copy_test_files.sh $COPY_TEST_FILES_PARAMS` | Copy test vectors |
| DU1 | `$cuBB_SDK/testBenches/phase4_test_scripts/build_aerial_sdk.sh $BUILD_AERIAL_PARAMS` | Build Aerial SDK |
| RU  | `$cuBB_SDK/testBenches/phase4_test_scripts/build_aerial_sdk.sh $BUILD_AERIAL_PARAMS` | Build Aerial SDK (if different arch than DU) |
| DU1 | `$cuBB_SDK/testBenches/phase4_test_scripts/setup1_DU.sh $SETUP1_DU_PARAMS` | Configure DU setup |
| RU | `$cuBB_SDK/testBenches/phase4_test_scripts/setup2_RU.sh $SETUP2_RU_PARAMS` | Configure RU setup |
| DU1 | `$cuBB_SDK/testBenches/phase4_test_scripts/test_config.sh $TEST_CONFIG_PARAMS` | Configure test parameters |

*Note: `copy_test_files.sh` may need to be run outside the container if the container does not have access to the test vector directory.

### Run Test

| Container | Command | Description |
|-----------|---------|-------------|
| RU | `$cuBB_SDK/testBenches/phase4_test_scripts/run1_RU.sh $RUN1_RU_PARAMS` | Start RU emulator |
| DU1 | `$cuBB_SDK/testBenches/phase4_test_scripts/run2_cuPHYcontroller.sh $RUN2_CUPHYCONTROLLER_PARAMS` | Start cuPHY controller |
| DU2 | `source test_params.sh`<br>`$cuBB_SDK/testBenches/phase4_test_scripts/run3_testMAC.sh $RUN3_TESTMAC_PARAMS` | Start testMAC (separate container on DU) |

#### Speeding up RU-emulator startup (local TV staging)

When `$cuBB_SDK` (and therefore `testVectors/`) is on a shared NFS mount, `ru_emulator`'s
`load_tvs()` step reads the full test-vector working set over NFS on every cold run. For a
typical case this is multiple GiB and dominates startup (e.g. F08 6C/79 = 110 files / ~4.2 GiB,
~37 s at ~112 MiB/s NFS).

`run1_RU.sh --stage-local` copies that working set to fast local storage once, then runs the
emulator against the local copy (reads at RAM/NVMe speed, ~40× faster). Staging is **idempotent**:
repeat runs of the same test re-stage nothing (a few hundred ms), so the NFS read cost is paid
only the first time (or when the TVs change).

```bash
# Stage to RAM (default: /dev/shm/cubb_tv_stage tmpfs), then run:
$cuBB_SDK/testBenches/phase4_test_scripts/run1_RU.sh $RUN1_RU_PARAMS --stage-local

# Stage to a specific local path instead (e.g. local NVMe scratch). Implies --stage-local:
$cuBB_SDK/testBenches/phase4_test_scripts/run1_RU.sh $RUN1_RU_PARAMS --stage-dir /host/scratch/cubb_tv_stage
```

- `--stage-local` alone stages to `${TV_STAGE_DIR:-/dev/shm/cubb_tv_stage}` (RAM).
- `--stage-dir <path>` stages to `<path>` (use for very large working sets where RAM is tight); it
  enables staging on its own, so `--stage-local` is not also required.
- Add `--stage-local` to `RUN1_RU_PARAMS` to make staging the default for a test.
- `/dev/shm` is cleared on reboot, so the first run after a reboot re-stages automatically.

The working set can also be staged independently of the run via
`stage_tvs_local.sh` (run with `-h` for options); it prints the `TV_BASE_PATH` to pass to
`run1_RU.sh --tv-base-path`.

### ML-based PUSCH channel estimation

Add `MLCHEST` to an F08 test case to select ML-based PUSCH channel estimation.
Use your test case with this modifier and the appropriate host configuration:

```bash
$cuBB_SDK/testBenches/phase4_test_scripts/parse_test_config_params.sh \
    "<test_case_with_MLCHEST>" "<host_config>" test_params.sh
source test_params.sh
```

Use the normal copy/build/setup/config/run/post-processing workflow above.
The generated `BUILD_AERIAL_PARAMS` selects `--preset perf_mlchest`, while
`TEST_CONFIG_PARAMS` includes the runtime `--mlchest` flag; no manual controller
YAML edit is needed. The RU emulator and testMAC do not need MLChEst-specific
options. Omit `MLCHEST` to generate a
conventional ChEst case. `EH`, `NOPOST`, and the existing timing options retain
their normal meanings.

#### Build on the DU

Run from the SDK root after sourcing `test_params.sh`. Use this command in place
of the normal DU build command:

```bash
cd "$cuBB_SDK"
git lfs pull --include='cuPHY/src/cuphy/ml_chest/model/weights/*/params.bin'
$cuBB_SDK/testBenches/phase4_test_scripts/build_aerial_sdk.sh \
    $BUILD_AERIAL_PARAMS
```

The `perf_mlchest` profile sets `ACAR_ENABLE_ML_CHEST=ON` for either CPU
architecture; the build wrapper no longer accepts `--mlchest`.
Additional wrapper options can still follow `$BUILD_AERIAL_PARAMS`; pass raw
CMake overrides after `--` as usual. When selecting individual `--targets`,
include `ml_chest_runtimes`. `--build-only` skips configuration as usual and
requires a build directory already configured with the runtime enabled.

For a direct build without generated test parameters:

```bash
./testBenches/phase4_test_scripts/build_aerial_sdk.sh \
    --preset perf_mlchest \
    --build_dir "build.perf_mlchest.$(uname -m)"
```

Other Phase4 configure profiles explicitly set `ACAR_ENABLE_ML_CHEST=OFF`,
including when reusing a cache that previously enabled it. Explicit CMake
overrides after `--` still take precedence. The build preset does not select
the runtime backend; `test_config.sh --mlchest` remains the runtime switch.

The configure output should report `Using in-tree ML-based ChEst model source`.
If it reports `ML-based ChEst runtime library disabled`, resolve the reported
missing source or weight-file issue before running. For external runtimes and
custom builds, see the [MLChEst build documentation](../../cuPHY/src/cuphy/ch_est/ml_chest/README.md#build).

#### Select MLChEst in the controller

Complete `setup1_DU.sh`, `setup2_RU.sh`, and then run:

```bash
$cuBB_SDK/testBenches/phase4_test_scripts/test_config.sh $TEST_CONFIG_PARAMS
```

`test_config.sh --mlchest` sets `cuphydriver_config.ml_chest_enabled` to `1`.
With no `--mlchest-config`, it writes the absolute path to
`$cuBB_SDK/cuPHY/config/ml_chest_config.yaml` into
`puschrx_chest_factory_settings_filename`, replacing any previous custom filename.
The controller can then be launched from outside the SDK directory.

For a custom runtime or capacity, copy the deployment YAML, update `file` or
`max_batch_size`, and pass the copy explicitly:

```bash
$cuBB_SDK/testBenches/phase4_test_scripts/test_config.sh $TEST_CONFIG_PARAMS \
    --mlchest-config=/path/to/ml_chest_config.yaml
```

`--mlchest-config` requires `--mlchest`; relative override paths resolve against
the directory where the command was invoked. The runtime must support the
configured capacity and match cuPHY's model contract and plan configuration.
The default runtime basename remains architecture-neutral.

Without `--mlchest`, configuration writes
`ml_chest_enabled: 0` and preserves the filename. A non-ML
case therefore cannot inherit MLChEst from a previous run. As with other setup
changes, add `--force` when reconfiguring an already configured test.

When `ml_chest_enabled` is absent or `0`, a readable factory YAML with
`chest_factory: trtengine` still selects TensorRT. A missing `chest_factory`
also retains cuPHY's legacy TensorRT default. ML factories and unusable optional
files select conventional ChEst instead. With `ml_chest_enabled: 1`, the
controller requires `chest_factory: ml_chest` and rejects TensorRT factories.

Migration note: existing controller configurations that selected ML ChEst using
only `puschrx_chest_factory_settings_filename` must add `ml_chest_enabled: 1`.
The filename alone no longer enables ML ChEst. The deployment YAML is now
`cuPHY/config/ml_chest_config.yaml`, replacing
`cuPHY/examples/ch_est/chest_mlbased.yaml`.

Runtime loading and model-contract failures still fail initialization. The
controller prints the switch and any selected factory filename
at startup. The MMSE fallback policy and `pusch_select_chestalgo` are unchanged;
enabling MLChEst does not guarantee every group is processed by ML.

Continue with `run1_RU.sh`, `run2_cuPHYcontroller.sh`, and `run3_testMAC.sh` in
the order shown in [Run Test](#run-test).

The wrapper runs the MLChEst check when `--label` contains `MLCHEST` as an
underscore-separated token.
`$POST_PROCESSING_CICD_PARAMS` supplies the test-case label automatically.
Run the usual post-processing command even with `NOPOST`: those cases generate
`--skip-log-analysis --label <test_case>`, which checks existing logs without
timing analysis. The check writes `mlchest_execution_summary.txt` and requires:

- A readable, non-empty PHY log containing `ML-based ChEst initialized:`.
- PUSCH activity: positive GPU Run timing in the PHY log,
  or a positive `PUSCH slots sent` count in the matching RU log. The RU counter
  works with `NOPOST` without enabling additional debug logging.
- No observed full-slot MMSE fallback, rejection, or ChEst/PUSCH errors.
  Both all-MMSE and mixed ML/MMSE full-slot runs fail this conservative check.

The check uses existing logs and does not change the MMSE fallback policy or
logging levels. The initialization field `fallback=automatic_multistage_mmse`
describes the policy and is not a fallback event. Conventional sub-slot
processing is not a full-slot admission fallback.

Evidence is indirect and requires complete logs from the same run with ChEst
diagnostics visible. Passing does not prove successful ML invocation,
completion, or numerical correctness. Reported fallback counts are diagnostic
records, not invocation totals.

For a manually enabled ML run, use a label containing the `MLCHEST` token.
The pipeline calls `post_processing_mlchest.sh` for this check. To run
the same check separately:

```bash
$cuBB_SDK/testBenches/phase4_test_scripts/post_processing_mlchest.sh \
    /path/to/phy.log /path/to/ru.log > mlchest_execution_summary.txt
```

The script prints the summary and returns `0` on pass or `1` on failure. The RU
log is optional when the PHY log contains positive PUSCH GPU Run timing.
Existing timing thresholds, tracing settings, and non-ML
post-processing behavior remain unchanged.

## Test Case String Format

Use one of the following formats:

- Standard patterns: `F08_<total-cells>C_<pattern>_<modifiers>`
- Carrier aggregation patterns: `F08_<group-1-cells>C_<group-2-cells>C[_<additional-group-cells>C...]_<pattern>_<modifiers>`

- `F08` - Required prefix for performance test cases
- Cell topology:
  - Standard patterns use one total cell count (e.g., `6C`, `20C`).
  - Carrier aggregation patterns use one cell count per carrier group (e.g., `1C_2C`).
- `<pattern>` - Pattern number (e.g., `69`, `59c`)
- `<modifiers>` - Optional modifiers in any order:
  - `BFP9` or `BFP14` - BFP compression with specified bits
  - `STT<value>` - Schedule total time (e.g., `STT480000`)
  - `1P` or `2P` - Number of ports
  - `EH` - Enable early HARQ
  - `GC` - Enable green context
  - `GPUTB` - Enable TestMAC GPU_DATA TB path (`fapi_tb_loc=3`, batched H2D at
    SLOT.ind + 200 us, `pdsch_tb_source=l2_gpu_data`)
  - `MLCHEST` - Build and select ML-based PUSCH channel estimation;
    enable the MLChEst log check through the generated post-processing label.
  - `MLBFW` - Build and select ML-based DL beamforming for MUMIMO patterns;
    enable RU MI validation and its post-processing check through the generated label. UL BFW remains rZF.
  - `WC<value>` - Work cancel mode (e.g., `WC2`)
  - `PMU<value>` - PMU metrics mode (e.g., `PMU3`)
  - `NS<value>` - Number of slots (e.g., `NS30000`)
  - `NICD` - Enable NIC timing logs
  - `RUWT` - Enable RU C-plane worker tracing logs
  - `NOPOST` - Enable reduced logging mode (disables detailed tracing and processing time logs)
  - `PERF` - Enable automatic perf recording of DL/UL worker threads (syscall tracing via `perf_trace_workers.sh`; output to `$cuBB_SDK/perf/`)

### Host Configuration

Format: `<DU_HOST>_<RU_HOST>`

Valid combinations:
- `CG1_R750` - Grace (CG1) DU with x86 (R750) RU
- `CG1_CG1` - Grace DU with Grace RU
- `GL4_R750` - Grace+L4 (GL4) DU with x86 RU
- `MGX1_MGX1` - MGX ARC Pro DU with MGX ARC Pro RU

### Carrier Aggregation Patterns

Patterns `52a`, `52b`, and `52c` require two cell-count groups. Pattern `52d` requires three groups. The total number of cells is the sum of the groups.

Examples:

- `F08_4C_4C_52a_BFP9_STT455000_EH_1P` selects `launch_pattern_F08_4C_4C_52a.yaml` and runs 8 total cells.
- `F08_1C_1C_2C_52d_BFP9_STT455000_EH_1P` selects `launch_pattern_F08_1C_1C_2C_52d.yaml` and runs 4 total cells.

## Parser Examples

### Basic 6-cell MODCOMP test with Early HARQ:
```bash
$cuBB_SDK/testBenches/phase4_test_scripts/parse_test_config_params.sh "F08_6C_79_MODCOMP_STT480000_EH_1P" "CG1_R750" test_params.sh
```

### 20-cell test with BFP14, Early HARQ, Green Context, Dual port, 30000 total slots in the run, with NIC-level debug:
```bash
$cuBB_SDK/testBenches/phase4_test_scripts/parse_test_config_params.sh "F08_20C_59c_BFP14_EH_GC_NS30000_NICD_2P" "GL4_R750" test_params.sh
```

### With comprehensive debugging (NIC timings + RU C-plane worker tracing):
```bash
$cuBB_SDK/testBenches/phase4_test_scripts/parse_test_config_params.sh "F08_6C_79_MODCOMP_STT480000_EH_NICD_RUWT_1P" "CG1_R750" test_params.sh
```

### With perf syscall tracing on DL/UL workers:
```bash
$cuBB_SDK/testBenches/phase4_test_scripts/parse_test_config_params.sh "F08_6C_79_MODCOMP_STT480000_EH_1P_PERF" "CG1_R750" test_params.sh
```

### 20-cell GPU_DATA TB (TestMAC H2D into NVIPC GPU_DATA):

```bash
$cuBB_SDK/testBenches/phase4_test_scripts/parse_test_config_params.sh "F08_20C_59c_BFP9_STT455000_EH_1P_GPUTB" "CG1_CG1" test_params.sh
```

`GPUTB` sets `offset_to_start_gpu_batched_copy_ns` to `200000` (200 us). For
manual TestMAC configurations, absent or `-1` selects immediate per-staged-segment
`cudaMemcpyAsync` (`copy_tb()` after each staged segment), `0` selects immediate
`cuMemcpyBatchAsync`, and `1..250000` selects `cuMemcpyBatchAsync` at SLOT.ind
plus that nanosecond offset. Larger offsets are rejected to keep the copy launch
away from TX_DATA handling.

### With custom build directories:

By default, the parsing scripts determine the Phase4 profile and emit
`--preset $PHASE4_PROFILE` in `BUILD_AERIAL_PARAMS`. Its build artifacts use the
profile-specific directory `build.$PHASE4_PROFILE.$(uname -m)`. A direct
`build_aerial_sdk.sh` invocation with no `--build_dir` retains the legacy
`build.$(uname -m)` directory.

`build_aerial_sdk.sh` exposes the public `--preset <profile>` interface. The
wrapper resolves the profile to its public CMake configure preset in
`$cuBB_SDK/CMakePresets.json`.
For direct CMake, use `cmake --preset phase4-<profile>-<arch>` instead.

| Profile | x86_64 configure preset | aarch64 configure preset |
| --- | --- | --- |
| `perf` | `phase4-perf-x86_64` | `phase4-perf-aarch64` |
| `perf_mlchest` | `phase4-perf_mlchest-x86_64` | `phase4-perf_mlchest-aarch64` |
| `perf_mlbfw` | `phase4-perf_mlbfw-x86_64` | `phase4-perf_mlbfw-aarch64` |
| `10_02` | `phase4-10_02-x86_64` | `phase4-10_02-aarch64` |
| `10_04` | `phase4-10_04-x86_64` | `phase4-10_04-aarch64` |
| `10_04_TM` | `phase4-10_04_TM-x86_64` | `phase4-10_04_TM-aarch64` |
| `10_04_low_memory` | `phase4-10_04_low_memory-x86_64` | `phase4-10_04_low_memory-aarch64` |
| `10_02_SRS_10_04` | `phase4-10_02_SRS_10_04-x86_64` | `phase4-10_02_SRS_10_04-aarch64` |
| `10_04_MLBFW` | `phase4-10_04_MLBFW-x86_64` | `phase4-10_04_MLBFW-aarch64` |

However, if desired, the --custom-build-dir flag can be used, which will tell all of the scripts to use $CUSTOM.$(uname -m) instead.

```bash
$cuBB_SDK/testBenches/phase4_test_scripts/parse_test_config_params.sh "F08_6C_79_MODCOMP_STT480000_EH_1P" "CG1_R750" test_params.sh \
    --custom-build-dir custom
```

### Carrier aggregation with a 4-cell + 4-cell topology:

```bash
$cuBB_SDK/testBenches/phase4_test_scripts/parse_test_config_params.sh "F08_4C_4C_52a_BFP9_STT455000_EH_1P" "CG1_CG1" test_params.sh
```

## Environment Variables Set by Parser

### Test Execution Variables
- `COPY_TEST_FILES_PARAMS` - Parameters for copy_test_files.sh
- `BUILD_AERIAL_PARAMS` - Parameters for build_aerial_sdk.sh
- `SETUP1_DU_PARAMS` - Parameters for setup1_DU.sh
- `SETUP2_RU_PARAMS` - Parameters for setup2_RU.sh
- `TEST_CONFIG_PARAMS` - Parameters for test_config.sh
- `RUN1_RU_PARAMS` - Parameters for run1_RU.sh
- `RUN2_CUPHYCONTROLLER_PARAMS` - Parameters for run2_cuPHYcontroller.sh
- `RUN3_TESTMAC_PARAMS` - Parameters for run3_testMAC.sh

### Post-Processing Variables
- `POST_PROCESSING_CICD_PARAMS` - All flags for post_processing_cicd.sh (exact flags used for CICD)
- `PARSE_LOGS_PARAMS` - Parameters for post_processing_parse.sh
- `POST_PROCESSING_PERF_PARAMS` - Parameters for post_processing_analyze.sh --perf-metrics
- `POST_PROCESSING_COMPARE_PARAMS` - Parameters for post_processing_analyze.sh --compare-logs
- `POST_PROCESSING_CPU_TIMELINE_PARAMS` - Parameters for post_processing_analyze.sh --cpu-timeline
- `POST_PROCESSING_THRESHOLD_SUMMARY_PARAMS` - Parameters for post_processing_analyze.sh --threshold-summary
- `POST_PROCESSING_GATING_PARAMS` - Parameters for post_processing_analyze.sh --gating-threshold
- `POST_PROCESSING_WARNING_PARAMS` - Parameters for post_processing_analyze.sh --warning-threshold
- `POST_PROCESSING_ABSOLUTE_PARAMS` - Parameters for post_processing_analyze.sh --absolute-threshold
- `POST_PROCESSING_LATENCY_PARAMS` - Parameters for post_processing_analyze.sh --latency-summary (NICD only)
- `POST_PROCESSING_LATENCY_TIMELINE_PARAMS` - Parameters for post_processing_analyze.sh --latency-timeline (NICD only)

## MUMIMO Patterns

MUMIMO configuration is selected based on a fixed pattern list.  As of 9/17/2025 the following are MUMIMO patterns:
66a, 66b, 66c, 66d, 67a, 67b, 67c, 67d, 69, 69a, 69b, 69c, 71, 73, 79

### ML-based DL beamforming

Add `MLBFW` to an existing MUMIMO case to select ML-based DL BFW:

```bash
./testBenches/phase4_test_scripts/parse_test_config_params.sh \
    F08_3C_79_BFP9_MLBFW_1P MGX1_MGX1 test_params.sh
source test_params.sh
```

Use the normal copy/build/setup/config/run/post-processing workflow. Pull model
weights with `git lfs pull --include='cuPHY/src/cuphy/ml_bfw/weights/*'` before
building. The generated build parameters select `--preset perf_mlbfw` and use
`build.perf_mlbfw.$(uname -m)`; the configuration parameters retain `--mlbfw`.
The `perf_mlbfw` preset enables `ACAR_ENABLE_ML_BFW` and
`ACAR_ML_BFW_FULL_RANK`. Other Phase4 profiles explicitly disable both settings
when configuring, including when reusing a previously ML-enabled build directory.
Explicit CMake options passed after `--` still override the preset settings.
For a manual build on either supported CPU architecture:

```bash
./testBenches/phase4_test_scripts/build_aerial_sdk.sh \
    --preset perf_mlbfw --build_dir build.perf_mlbfw.$(uname -m)
```

No separate test suite is required.

`test_config.sh --mlbfw` sets `cuphydriver_config.ml_bfw_enable` to `1`;
without `--mlbfw`, configuration writes `0` to select rZF. Enabling ML-BFW also
requires `cuphydriver_config.ml_bfw_config_filename` to point to a deployment
YAML. With `--mlbfw` and no `--mlbfw-config`, configuration restores
`cuPHY/config/ml_bfw_config.yaml`, replacing any previous custom filename.
Relative deployment filenames resolve against the absolute SDK root in
`$cuBB_SDK`, not the process working directory; absolute filenames are unchanged.
Enabled ML-BFW fails at startup
if the filename is missing or empty, `mMIMO_enable` is not `1`, or the deployment
YAML selects `bfw_module: rzf`. When disabled (including a missing enable key),
the filename is ignored and the deployment file is not opened or validated.
Existing controller configurations that selected ML-BFW using only
`ml_bfw_config_filename` must add `ml_bfw_enable: 1` and retain
`mMIMO_enable: 1`; the filename alone no longer enables ML-BFW.
The default `model_lib_path` basename uses architecture-aware runtime discovery;
no build-directory override is needed. For a different batch capacity or runtime
library, pass `--mlbfw --mlbfw-config=/absolute/path/ml_bfw_config.yaml` and update
`batch_capacity` or `model_lib_path` in that file. The controller ignores
`graph_points`, `n_bf_ues`, and `rank`; those YAML settings are supported only by
the standalone `srs_bfw` example. Size `batch_capacity`
for the maximum sum of `nPrbGrp` across groups in one invocation, as documented
in the example YAML. Use compatible TVs with per-UE target SNR metadata.
TVs are not inspected during configuration; the runtime validates model
compatibility and target SNR and may route unsupported invocations to rZF.
Regenerate TVs with the fifth argument to `testCompGenTV_bfw`, for example
`testCompGenTV_bfw([9392 9394 9396], 'genTV', [0 1], 10000, 20)`, then copy
the generated FAPI TVs before rerunning the test.

`test_config.sh` saves the MLBF selection in `test_config_summary.sh`.
`run1_RU.sh` forwards it as `--mlbfw` to the RU emulator. This selects MI
validation for DL BFW; without the flag, the existing rZF coefficient comparison
is unchanged. No separate validation-mode YAML setting is needed.

Each DL BFW FAPI TV must contain an uncompressed ML reference named
`bfwMlUeGrp<N>` for every UE group, in complex `{re, im}` format with shape
`[PRG, layer, gNB antenna]`. The RU also requires the PDU UE/rank and SRS-buffer
mapping, `beta`, and the mapped `srsChEstInfo<N>` / `srsChEstHalf<N>` channel
datasets. Reference generation and packaging are separate from the Phase 4
scripts. The RU fails at startup if a required reference is missing, malformed,
nonfinite, or incompatible; it never substitutes rZF coefficients. The
compressed `bfwMlCompUeGrp<N>` dataset is not required.

At the existing C-plane BFW comparison point, the RU copies received BFP9
bundles into a preallocated, bounded queue. A normal-priority background worker
per cell assembles all layers and PRGs and calculates MI against the uncompressed
reference. Both calculations use the same SRS channel mapping and ordinary
transpose `H^T V`, normalize total transmit power per PRG using epsilon
`1e-10`, and use unit noise variance without additional target-SNR scaling.
UE layers are jointly decoded, UE rates are summed, and the result is averaged
over the group's PRGs. FP64 Cholesky log determinants are used.

A group passes when `100 * (reference_MI - received_MI) / reference_MI <= 1`.
Higher received MI passes. Every scheduled group must complete and pass;
missing groups, incomplete assemblies, conflicting duplicates, and invalid
inputs fail validation. Identical retransmitted bundles do not add coverage.
The measurement window spans the first through last received DL C-plane slot
per cell, with no additional ML warmup exclusion. Extended slot timestamps
prevent SFN wrap or delayed packets from combining different occurrences.
The queue holds 4096 SE11 deliveries per cell, including fragmented layers,
and the assembly ring holds eight slots. Payload capacity per delivery is
bounded by the largest scheduled layer tensor and allocated at startup.
C-plane workers do not wait for scoring; queue exhaustion fails validation.
The scorer owns assembly and MI state; ingress only extends the shared atomic
coverage window and queues owned packets. Shutdown drains accepted packets
before emitting the final summary, with no second coverage calculation.
Repeated groups reuse a computed MI only after every exponent and IQ byte
matches the cached input exactly. Changed inputs are recalculated, and every
occurrence still contributes to coverage. There is no sampling or offline stage.
The summary reports mean/maximum scoring times, `mi_evaluations`, and `cache_hits`
for assessing RU CPU overhead on the target platform.

For `MLBFW` cases, the `MLBFW` token in `--label` enables the MLBFW result check.
Run the usual post-processing command even with `NOPOST`: those cases generate
`--skip-log-analysis --label <test_case>`, which checks the logs without timing
analysis. The check writes `mlbfw_execution_summary.txt` and requires:

- A readable, non-empty PHY log containing `ML-based BFW initialized:`.
- DL BFW activity: an existing PHY run message or positive GPU Run timing,
  or a positive `BFW_DL` slot count in the matching RU log.
- No observed rZF fallback, capability rejection, or BFW error diagnostics.
  Both all-rZF and mixed ML/rZF runs fail this conservative check.
- A matching RU log with one `MLBF_MI_CONFIG` record, reference identity records,
  and one final `MLBF_MI_SUMMARY` per configured cell. Each cell must have positive,
  complete scheduled-group coverage, no failed or missing groups or assembly
  errors, and worst MI loss at most 1%.

Use complete PHY/RU logs from the same run and keep BFW diagnostics enabled.
The check binds the RU summary's absolute `first_slot_us`/`last_slot_us` window
to the PHY execution using its existing `CLOCK_REALTIME` and tick start records
and timestamped log entries. Missing provenance or a window outside that
execution fails the check; older RU summaries need a new run.
MI checks numerical output quality, not coefficient identity or which algorithm
executed. ML invocation is still inferred from initialization/activity and the
absence of visible routing failures. Missing diagnostics can hide fallback/errors.
Reported fallback/rejection counts are rate-limited diagnostic records, not
invocation totals. The summary preserves the loaded TV/reference identities.

For a manually enabled ML run, use a label containing the `MLBFW` token.
The pipeline calls `post_processing_mlbfw.sh` for this check. To run
the same check separately:

```bash
$cuBB_SDK/testBenches/phase4_test_scripts/post_processing_mlbfw.sh \
    /path/to/phy.log /path/to/ru.log > mlbfw_execution_summary.txt
```

The script prints the summary and returns `0` on pass or `1` on failure.
Both PHY and RU logs are required, including for `NOPOST` cases.

Existing timing thresholds (including DL BFW), tracing settings, and non-ML
post-processing behavior remain unchanged. UL BFW remains rZF. Regenerating with
`test_config.sh ... --force` without `--mlbfw` explicitly selects rZF, even after an ML run.
Only `--mlbfw-config=FILE` changes the deployment filename; custom filenames
are checked and converted to absolute paths with `realpath`.

### ML-based DL beamforming in E2E (`run_l1.sh`)

Run these commands from the SDK root inside the Aerial container:

1. Prepare model weights: `git lfs pull --include='cuPHY/src/cuphy/ml_bfw/weights/*'`.
   Weights that are ordinary Git blobs are already supplied by checkout; the
   pull also handles deployments where these assets use LFS.
2. Build the runtime with the normal build directory used by `run_l1.sh`:

   ```bash
   ./testBenches/phase4_test_scripts/build_aerial_sdk.sh --preset perf_mlbfw
   # Keep the default build.$(uname -m) directory expected by run_l1.sh.
   ```

3. Enable ML-BFW in the controller YAML after any configuration-generation step.
   Replace `<mode>` with your controller configuration name. The controller
   must also have `mMIMO_enable: 1` and `enable_srs: 1`:

   ```bash
   export cuBB_SDK="$(pwd)"
   yq -i '.cuphydriver_config.ml_bfw_enable = 1 |
     .cuphydriver_config.ml_bfw_config_filename = "cuPHY/config/ml_bfw_config.yaml"' \
     "cuPHY-CP/cuphycontroller/config/cuphycontroller_<mode>.yaml"
   ```

4. For a different batch capacity or runtime library, copy
   `cuPHY/config/ml_bfw_config.yaml`, update `batch_capacity` or
   `model_lib_path`, and set
   `cuphydriver_config.ml_bfw_config_filename` to the copy. Keep `bfw_module: mlbf`.
   The controller ignores `graph_points`, `n_bf_ues`, and `rank`; those YAML
   settings are supported only by the standalone `srs_bfw` example.
   Size `batch_capacity` for the maximum sum of `nPrbGrp` across ML UE groups
   in one invocation. The default `137` fits one 273-PRB group at PRG size 2.
5. Ensure L2 sets target-SNR presence bit 0 in each UE `handle` in
   `DL_BFW_CVI_REQ` and encodes the per-UE target in bits 24–31: codes `0..254`
   represent −64 to 63 dB in 0.5 dB steps. Code `0` means −64 dB only when
   presence bit 0 is set. A clear presence bit or code `255` means not provided.
   To send no target, clear bit 0 and set the SNR code to `255`, preserving the
   other handle bits.
6. Run `./run_l1.sh <mode>`. Check `LD_LIBRARY_PATH` first: another
   `lib_ml_bfw_runtime.so` on that path takes precedence over the build-tree copy.
7. Check the PHY log for `ML-based BFW initialized:` and
   `DL BFW module selected: MLBF`, with no `BFW routing: module=rZF` or
   `module=rejected` diagnostics and no BFW `ERR` lines. The activity requirement
   and indirect-evidence limitations described above still apply. The same
   automated check requires the matching RU log with complete passing MI
   coverage. The testMAC log is optional when skipping the general log analysis:

   ```bash
   ./testBenches/phase4_test_scripts/post_processing_cicd.sh \
     /path/to/phy.log '' /path/to/ru.log ./output_mlbfw \
     --skip-log-analysis --label MLBFW
   ```

To disable ML-BFW, set `cuphydriver_config.ml_bfw_enable` back to `0`.

## Manual Script Usage

All scripts support `-h` or `--help` options for detailed usage information. You can also run them manually without the parser:

```bash
# Example manual usage
$cuBB_SDK/testBenches/phase4_test_scripts/copy_test_files.sh 69 --max_cells 6
$cuBB_SDK/testBenches/phase4_test_scripts/setup1_DU.sh --mumimo 1
$cuBB_SDK/testBenches/phase4_test_scripts/setup2_RU.sh
$cuBB_SDK/testBenches/phase4_test_scripts/test_config.sh 69 --compression=4 --num-cells=6 --num-slots=600000
$cuBB_SDK/testBenches/phase4_test_scripts/run1_RU.sh
$cuBB_SDK/testBenches/phase4_test_scripts/run2_cuPHYcontroller.sh
$cuBB_SDK/testBenches/phase4_test_scripts/run3_testMAC.sh
```

For carrier aggregation, pass the exact topology to the copy and configuration steps:

```bash
$cuBB_SDK/testBenches/phase4_test_scripts/copy_test_files.sh 52a --cell-topology 4C_4C
$cuBB_SDK/testBenches/phase4_test_scripts/test_config.sh 52a --num-cells=8 --cell-topology=4C_4C
```

## Multi-L2 test

Multi-L2 test means running two L2/testMAC instances with one cuphycontroller instance.
Below instruction use F08 8C 60 case as example.

### Configure

```bash
$cuBB_SDK/testBenches/phase4_test_scripts/setup1_DU.sh --ml2  # Enable Multi-L2 by "--ml2"
$cuBB_SDK/testBenches/phase4_test_scripts/setup2_RU.sh
$cuBB_SDK/testBenches/phase4_test_scripts/test_config.sh 60 --num-cells=8
```

The test_config.sh command automatically configure as below for Multi-L2 test.

(1) Enable Multi-L2 by setting `nvipc_config_file` in `l2_adapter_config_XXX.yaml`.

```yaml
nvipc_config_file: nvipc_multi_instances.yaml
```

(2) Configure nvipc_multi_instances.yaml to assign cell `0~3` for the first instance and cell `4~7` for the second instance, set the second instance prefix to nvipc1.

```yaml
transport:
- transport_id: 0
  phy_cells: [0, 1, 2, 3]
  shm_config:
    prefix: nvipc

- transport_id: 1
  phy_cells: [4, 5, 6, 7]
  shm_config:
    prefix: nvipc1
```

(3) Create a test_mac_config_1.yaml for the secondary testMAC instance and configure necessary values in it.

```yaml
# Copy test_mac_config.yaml and change below values to test_mac_config_1.yaml

transport:
  shm_config: {prefix: nvipc1}
log_name: testmac1.log
oam_server_addr: 0.0.0.0:50053

# Assign CPU cores for the second test_mac instance
low_priority_core: 30
sched_thread_config: {name: mac_sched, cpu_affinity: 31, sched_priority: 96}
recv_thread_config: {name: mac_recv, cpu_affinity: 32, sched_priority: 95}
builder_thread_config: {name: fapi_builder, cpu_affinity: 33, sched_priority: 95}
worker_cores: [34, 35, 36, 37, 38, 39]
```

### Run Multi-L2 test

```bash
$cuBB_SDK/testBenches/phase4_test_scripts/run1_RU.sh                 # Run ru_emulator
$cuBB_SDK/testBenches/phase4_test_scripts/run2_cuPHYcontroller.sh    # Run cuphycontroller_scf
$cuBB_SDK/testBenches/phase4_test_scripts/run3_testMAC.sh --ml2 0    # Run the first instance of test_mac
$cuBB_SDK/testBenches/phase4_test_scripts/run3_testMAC.sh --ml2 1    # Run the second instance of test_mac
```

The --ml2 0/1 is translated to below arguments for test_mac:

```bash
# First instance: enable cell 0~3 by cell_mask=0x0F, use default config file test_mac_config.yaml
--ml2 0  =>  --cells 0x0F
# Second instance: enable cell 4~7 by cell_mask=0xF0, explicitly select config file test_mac_config_1.yaml
--ml2 1  =>  --cells 0xF0 --config test_mac_config_1.yaml
```

## Post-Processing Scripts

### Prerequisites: Virtual Environment Setup

The post-processing scripts require a Python virtual environment with the `aerial_postproc` package installed. Before running any post-processing scripts, create the virtual environment:

```bash
# Create the virtual environment (one-time setup)
$cuBB_SDK/testBenches/phase4_test_scripts/aerial_postproc/venv_create.sh
```

By default, the virtual environment is created at `$HOME/.aerial_postproc_venv`. To use a custom location, set the `AERIAL_POSTPROC_VENV` environment variable before creating and using the venv:

```bash
# Create venv at custom location
export AERIAL_POSTPROC_VENV=/path/to/custom/venv
$cuBB_SDK/testBenches/phase4_test_scripts/aerial_postproc/venv_create.sh

# The post-processing scripts will automatically use this location
./post_processing_cicd.sh ...
```

Note: In CICD environments, the venv is typically pre-installed at `/opt/aerial_postproc_venv`.

### Script Overview

Three scripts are provided for post-processing test results:

- **post_processing_parse.sh** - Runs the expensive parsing step to generate binary output folders
- **post_processing_analyze.sh** - Runs downstream processing on already-parsed binary data
- **post_processing_cicd.sh** - CICD wrapper that runs the full sequence with proper return codes

Timing windows (max-duration, ignore-duration), the default number of parallel processes, and the parse engine (`PARSE_ENGINE`) are defined in **post_processing_defaults.cfg**. This file is the single source of truth shared by `post_processing_parse.sh` and `post_processing_analyze.sh`. Each script automatically applies the correct defaults for its mode (e.g., shorter windows for timeline plots, longer windows for performance metrics). Users can still override with explicit `--max-duration` / `--ignore-duration` flags.

### Using Post-Processing with Generated Parameters

**CICD Workflow (Simple - Recommended):**
```bash
source test_params.sh
./post_processing_cicd.sh phy.log testmac.log ru.log ./output $POST_PROCESSING_CICD_PARAMS
exit $?
```

For PERF test cases, `$POST_PROCESSING_CICD_PARAMS` automatically expands to
`--skip-log-analysis --perf-trace-dir $cuBB_SDK/perf`. This skips log parsing / metric
extraction (steps 1-4) and runs only the futex/CUDA analysis steps (11-12). Since the
parser also omits threshold flags, gating checks are naturally skipped. The PERF modifier
changes worker thread scheduling to `SCHED_OTHER`, which invalidates normal latency metrics.

**Developer Workflow (Granular):**
```bash
source test_params.sh

# Step 1: Parse logs (expensive, do once)
./post_processing_parse.sh phy.log testmac.log ru.log ./output $PARSE_LOGS_PARAMS

# Step 2: Run individual post-processing as needed
./post_processing_analyze.sh ./output/binary ./output $POST_PROCESSING_PERF_PARAMS
./post_processing_analyze.sh ./output/binary ./output $POST_PROCESSING_COMPARE_PARAMS
./post_processing_analyze.sh ./output/binary ./output $POST_PROCESSING_CPU_TIMELINE_PARAMS
./post_processing_analyze.sh ./output/binary ./output $POST_PROCESSING_THRESHOLD_SUMMARY_PARAMS
./post_processing_analyze.sh ./output/binary ./output $POST_PROCESSING_ABSOLUTE_PARAMS
./post_processing_analyze.sh ./output/binary ./output $POST_PROCESSING_GATING_PARAMS
./post_processing_analyze.sh ./output/binary ./output $POST_PROCESSING_WARNING_PARAMS

# NICD only (if POST_PROCESSING_LATENCY_PARAMS is set)
if [[ -n "$POST_PROCESSING_LATENCY_PARAMS" ]]; then
    ./post_processing_analyze.sh ./output/binary_ls ./output $POST_PROCESSING_LATENCY_PARAMS
    ./post_processing_analyze.sh ./output/binary_ls ./output $POST_PROCESSING_LATENCY_TIMELINE_PARAMS
fi
```

### Manual Script Usage

The following sections document the individual scripts and their options for manual invocation.

#### post_processing_parse.sh
Runs the expensive cicd_parse.py step to generate binary output folders.

```bash
# Parse for performance metrics only
./post_processing_parse.sh phy.log testmac.log ru.log ./output --perf-metrics --mmimo

# Parse for latency summary only (NICD)
./post_processing_parse.sh phy.log testmac.log ru.log ./output --latency-summary --mmimo

# Parse for both formats
./post_processing_parse.sh phy.log testmac.log ru.log ./output --perf-metrics --latency-summary --mmimo

# Use the parallel chunked parse engine for the PerfMetrics parse
./post_processing_parse.sh phy.log testmac.log ru.log ./output --perf-metrics --parse-engine chunked
```

`--parse-engine` selects `legacy`, `chunked` or `auto` for the PerfMetrics and LatencySummary
parses. The value
comes from `--parse-engine`, then the `AERIAL_POSTPROC_PARSE_ENGINE` environment variable, then
`PARSE_ENGINE` in `post_processing_defaults.cfg`. `chunked` and `auto` fall back to `legacy` when
a parse is not eligible (for example, pyarrow older than 14).

#### post_processing_analyze.sh
Runs downstream processing on already-parsed binary data. Timing defaults are mode-dependent (from `post_processing_defaults.cfg`) and can be overridden with `--max-duration` / `--ignore-duration`.

```bash
# Performance metrics extraction (creates perf.csv)
./post_processing_analyze.sh ./output/binary ./output --perf-metrics --mmimo

# Compare logs visualization
./post_processing_analyze.sh ./output/binary ./output --compare-logs --label "my_test" --mmimo

# CPU timeline visualization
./post_processing_analyze.sh ./output/binary ./output --cpu-timeline --label "my_test"

# Threshold summary (informational, compares perf.csv against multiple requirement files)
# NOTE: --threshold-summary must be the LAST flag; it consumes all remaining arguments
./post_processing_analyze.sh ./output/binary ./output --threshold-summary /path/to/gating.csv /path/to/warning.csv -l gating warning

# Gating threshold check
./post_processing_analyze.sh ./output/binary ./output --gating-threshold /path/to/gating_perf_requirements.csv

# Warning threshold check
./post_processing_analyze.sh ./output/binary ./output --warning-threshold /path/to/warning_perf_requirements.csv

# Absolute threshold check
./post_processing_analyze.sh ./output/binary ./output --absolute-threshold /path/to/perf_requirements.csv

# Latency summary visualization (NICD)
./post_processing_analyze.sh ./output/binary_ls ./output --latency-summary --mmimo

# Latency timeline visualization (NICD)
./post_processing_analyze.sh ./output/binary_ls ./output --latency-timeline --label "my_test" --mmimo
```

#### post_processing_cicd.sh
CICD wrapper that runs the full post-processing sequence with proper return codes.

```bash
# Full CICD workflow (recommended)
./post_processing_cicd.sh phy.log testmac.log ru.log ./output \
    --gating-threshold /path/to/gating_perf_requirements.csv \
    --warning-threshold /path/to/warning_perf_requirements.csv \
    --absolute-threshold /path/to/perf_requirements.csv \
    --mmimo --label my_test
```

```bash
# Perf trace workflow (for PERF test cases -- skip log analysis, no threshold gating)
./post_processing_cicd.sh phy.log testmac.log ru.log ./output \
    --skip-log-analysis --perf-trace-dir /opt/nvidia/cuBB/perf
```

`--skip-log-analysis` skips steps 1-4 (log parsing, metrics extraction, visualizations).
`--perf-trace-dir` adds steps 11-12: `futex_cuda_summary_multi_thread.py` for per-thread
futex/CUDA API attribution, and `futex_cuda_runs_summary.py` for cross-run collation.
These flags are composable -- threshold gating and latency analysis are controlled
independently by their own flags.

Return codes:
- 0 = All steps passed
- 1 = Gating threshold failed OR absolute threshold failed OR processing error
- 2 = All steps passed, but warning threshold exceeded (for Slack notification)

## Additional Notes

- Configuration files can be automatically generated for nrSim test cases. See [Generic steps to run nrSim test cases](https://docs.nvidia.com/aerial/cuda-accelerated-ran/latest/aerial_cubb/cubb_quickstart/running_cubb-end-to-end.html#generic-steps-to-run-nrsim-test-cases-using-phase4-scripts)
- The `yq` tool must be installed for test_config.sh to work outside the container
- Build directories may differ based on system architecture (aarch64 or x86_64)
