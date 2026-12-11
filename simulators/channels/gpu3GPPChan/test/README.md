<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# gpu3gppchan test harness

This folder holds the regression harness for the 3GPP statistical channel
models. It lets developers and SDK users check channel-model calibration and
basic robustness on a supported GPU system.
Native C++/CUDA regression sources and their target definitions live under
`../examples/`; this directory contains runner scripts and supporting
configuration/report checks.

## GPU performance scaling

`run_scaling.py` measures GPU channel runtime and maximum sampled GPU memory
across 10, 100, 1,000 and 10,000 UEs with 4, 16, 64 and 128 BS antenna elements.
The full suite runs scaling automatically as its final test leg. Python
package tests run separately and do not require the benchmark executable or
an idle GPU. The benchmark requires PyYAML, `nvidia-smi`, an idle GPU and a
built Release 19 `sls_chan_ex`.

The full suite uses its selected native build and analysis Python interpreter.
To benchmark a different build independently, invoke `run_scaling.py` directly
and pass its executable with `--binary`.

From the component root, use the prepared Python environment and pass the path
to your built example:

```bash
python test/run_scaling.py --help
python test/run_scaling.py --binary /path/to/sls_chan_ex --output-dir scaling-results
```

The output directory must be new or empty. A successful default sweep records
48 passing processes across 16 configurations, with ten measured TTIs per
process after warm-up. It preserves input YAMLs, process logs, memory samples,
`measurements.json` and `summary.csv`. Any failed measurement produces a nonzero
exit status. The documentation's **Performance → Methodology** page defines
the full workload, measurement boundaries and reproduction commands.

## Clause 7.5 native regression

The source is `../examples/sls_chan_clause75/sls_clause75_regression.cu`.
Configure with `ACAR_GPU3GPPCHAN_BUILD_TESTS=ON` (or standalone
`BUILD_TESTING=ON`) and compile the `gpu3gppchan_clause75_test` target.
Building the target does not run it. When execution is authorized:

```bash
ctest --test-dir <build-dir> -R '^gpu3gppchan_clause75$' --output-on-failure
ctest --test-dir <build-dir> -R '^gpu3gppchan_clause75_gpu$' --output-on-failure
```

The first entry checks the CPU spatial generator and model equations. The
second uses the GPU generator and skips with code 77 if no GPU is available.
Both cover covariance along axes and diagonals, unit variance at grid nodes
and interpolated points, floor and seed independence,
repeatability, rejection of unprepared/invalid floors without changing field
storage or samples, explicit floor preparation without perturbing existing fields, LSP
cross-correlation, RMa/UMi equations, penetration distributions, antenna
panel offsets, legacy link-specific loss, and pre-K-factor cluster pruning.
They also check ISAC cell-to-site mapping across co-sited sectors, invalid cell
indices, and rejection of UE endpoints that lack a CRN site bank.
The spatial-consistency cases also check shared indoor floors at level 1,
and level 0's cached link identities, repeatability through mobility/floor
changes, independence across links, zero FFT workspace, and storage independent
of map area. YAML validation cases in the wrap-around bench and Python config
cases in `../python/tests/test_wheel_smoke.py` cover the public option.
The CPU/GPU wrap-around bench also verifies that rejecting an explicit update
to an unprepared indoor floor preserves UE locations, channel state, and time.
Statistical checks use 512 independent site/drop observations. CPU/GPU
realizations are checked against the same statistical targets, rather than
requiring equal random samples. The larger calibration/sweep lanes below
remain necessary for full model validation and runtime memory measurement.

## What it does

Six regression legs followed by report generation, one entry point:

| Leg | Script | What it checks |
| --- | --- | --- |
| Calibration | `run_cicd_calibration.sh` | UMa phase 1/2 (seeds 0–4) + ISAC UAV phase 1/2, target & background (seeds 0–49), reusing `../util/run_sls_chan_multiseed.sh`. Gates on **KS statistics** of every metric CDF against `ks_thresholds.yaml`. |
| Parameter sweep | `run_param_sweep.sh` | One-parameter-at-a-time variants of the UMa 6 GHz baseline config (`../config/statistic_channel_config.yaml`), each run under **compute-sanitizer memcheck** with a single fixed seed. Pass = runs to completion, zero sanitizer errors. No curve/reference comparison. |
| Python | `run_python_tests.sh` | Package regression and configuration checks with JUnit results. Performance measurements run separately in the scaling leg. |
| TDL/CDL verification | `run_tdl_cdl.sh` | Builds the TDL/CDL examples, dumps H5 at TTI0, compares four quick single- and multi-cell configurations (CIR-only and CIR+CFR) against independent NumPy references, strictly checks a customized eight-link CDL-C AOD/ASD/pathloss profile, requires bitwise-identical random state and CIRs from equal-seed reruns, and runs the focused pytest checks (all simplified-D antenna matrices, statistical first-tap K, CLI and verifier boundaries) with JUnit output. |
| Native | CTest in the selected build directory | CPU/GPU wraparound mobility, CPU/GPU Clause 7.5 regressions, and Linux ABI checks; missing tests or GPU skips fail the leg. |
| GPU scaling | `run_scaling.py` | Runs the UE/antenna benchmark as the final test leg on an idle GPU. Saves runtime and whole-device GPU memory measurements for the report. |

`run_cicd_all.sh` runs all six legs and returns a single exit code. GPU scaling runs automatically as a separate final test leg, using the suite's selected native build and analysis Python interpreter. It requires an idle GPU throughout the benchmark and saves measurements under `scaling/`. Benchmark failures fail the scaling leg and overall suite without changing the Python package leg's result. After all test legs finish, the suite automatically generates PDF and HTML reports, including the scaling table and runtime/whole-device-memory figures. Its native leg
runs the CPU/GPU wraparound and Clause 7.5 pairs plus Linux ABI CTests in the
selected component build, with logs and a JUnit XML report under `native/`
in the results directory.
Missing native tests or a skipped GPU check fail the complete regression.
It can be run manually or used directly as the entry point for a CI job.
It builds standalone
native examples first in `../build.ci.<architecture>/`, using the worker GPU
and eight build jobs by default (`CMAKE_BUILD_PARALLEL_LEVEL` overrides this).
Use `--build-dir` to select an existing build instead, or `--skip-build` to reuse
the default build without the initial build or calibration rebuilds. A full run
with either option requires registered and built native tests; the entry point
checks them before running any regression leg. Configure reused builds with
`ACAR_GPU3GPPCHAN_BUILD_TESTS=ON` and build
`gpu3gppchan_wraparound_mobility_test` and `gpu3gppchan_clause75_test`. Help and
list commands do not build. Pipeline registration is not part of this folder.

## Layout

```text
test/
├── README.md                 # this file
├── run_cicd_all.sh           # CICD entry point: all six test legs and report
├── run_cicd_calibration.sh   # calibration leg (two builds + KS gate)
├── run_param_sweep.sh        # sweep leg (compute-sanitizer smoke test)
├── run_python_tests.sh       # Python package checks only
├── run_scaling.py            # GPU runtime and maximum-memory benchmark
├── run_tdl_cdl.sh            # quick TDL/CDL reference-verification leg
├── check_ks_gate.py          # KS gate / threshold derivation
├── apply_sweep_params.py     # expands sweep_params.yaml into variant configs
├── sweep_params.yaml         # EDITABLE sweep specification
└── ks_thresholds.yaml        # generated KS thresholds (see below)
```

Full-suite results land in a fresh `./gpu3gppchan_cicd_results/run-XXXXXXXX/`
directory under the current working directory (gitignored), so retries preserve
earlier results. Use `--output-dir DIR` to select a new or empty directory explicitly.
Individual leg scripts retain their named subdirectories under the results root.

Python suite runs capture native stdout per test in JUnit. For older runs using
`pytest -s`, console telemetry is reported as unattributed because native output
can be buffered across test boundaries. `CASE_RESULT` records use PASS, FAIL, or
SKIP across all shell runners; older numeric records remain readable.

## Prerequisites

- Run **inside the cuBB container** from the SDK root (same assumptions as
  `util/run_all_calibrations.sh`), with a GPU visible.
- Native examples are configured and built automatically. An existing build
  supplied with `--build-dir` must use Rel-19 parameters
  (`TR38901_REL18_PARAMS=OFF`).
- `compute-sanitizer` in `PATH` (ships with the CUDA toolkit).
- Python dependencies from `../tooling/requirements.txt`, installed in the
  container's system `python3`.

## Usage

```bash
cd /opt/nvidia/cuBB                                   # SDK root, inside container
python3 -m pip install -r simulators/channels/gpu3GPPChan/tooling/requirements.txt
simulators/channels/gpu3GPPChan/test/run_cicd_all.sh           # build and full test (can exceed one hour on GH200)
# Full-suite runs include GPU scaling and require an idle GPU throughout that stage.

# individual legs
simulators/channels/gpu3GPPChan/test/run_cicd_calibration.sh --isac-only
simulators/channels/gpu3GPPChan/test/run_param_sweep.sh --tool racecheck
simulators/channels/gpu3GPPChan/test/run_tdl_cdl.sh         # four quick TDL/CDL cases, TTI0 only
```

The scripts use system `python3` in the container by default. Set
`PYTHON_BIN` to another Python 3.12 virtual-environment interpreter when using
an external host environment.

The Python test runner configures its wheel for the worker GPU with
`CMAKE_CUDA_ARCHITECTURES=native`, matching the native examples. Set
`GPU3GPPCHAN_CUDA_ARCHITECTURES` to an explicit CMake architecture list to
override this (for example, `80;90-real;120-real`). Reusing an installed wheel
via `PYTHON_BIN` requires that wheel to contain code for the worker GPU.

## CI logs and reports

CI pipelines call `run_cicd_all.sh` directly. The shell runners add a few
`STAGE_*`, `CASE_*` and `SEED_SECONDS` lines to ordinary logs using Bash's
`time` keyword. No separate capture script, embedded Python collector,
per-line timestamp stream, source hashes or bulk configuration snapshots
are produced. Report generation is the final suite step:

```bash
# Run tests and generate reports under the results directory.
bash simulators/channels/gpu3GPPChan/test/run_cicd_all.sh \
  --output-dir "$PWD/gpu3gppchan_cicd_results/run-example"

# Optional: regenerate reports from the saved results.
python3 simulators/channels/gpu3GPPChan/util/generate_report.py \
  --results "$PWD/gpu3gppchan_cicd_results/run-example"
```

Each run requires a new or empty results directory. The suite console log is
`run_cicd_all.log`; calibration and sweep cases retain their existing
`run.log` files. Python and CTest JUnit files provide individual test results
and durations. Bash timers record build/stage, calibration-case, sweep-case
and TDL/CDL-case wall times to millisecond resolution; calibration seed
timers cover simulation only. Total suite wall time uses whole seconds.
Build and case/seed timings are nested and must not be added together.
Interrupted runs with missing completion records are marked incomplete.

`generate_report.py` extracts average per-TTI CPU/GPU timing and logged GPU
memory measurements, case runtimes, calibration KS results and CDF images.
The suite calls it after writing the final test outcome, even when a test leg fails. It produces PDF, HTML, Markdown and CSV/JSON summaries in `<results>/report/`. Report-generation errors also fail the suite. Interrupted runs and failures during setup do not automatically render a report. Regenerate those reports manually from the saved evidence if needed.
`--output-dir` selects another report directory, and `--no-pdf` skips PDF
rendering. Optional `--bundle` adds `gpu3gppchan_report_bundle.zip` with reports
and saved logs/plots; H5 dumps are excluded. Report generation reads saved measurements and does not run extra channel simulations. The separate scaling stage runs the benchmark simulations before report generation.

Use the component Python environment or an interpreter with
`../tooling/requirements.txt` installed. PDF rendering uses the existing
Matplotlib dependency. Older logs without direct timing lines are still
supported; missing durations are shown as `N/A`. `--log` selects a console
log stored elsewhere and `--thresholds` selects KS comparison limits.
Without saved limits, use of the current repository limits is identified.

### Meaning of the performance measurements

- SLS currently logs **average** CUDA-event and CPU-clock time per TTI.
  Completion-line timestamps cannot recover individual TTI execution times.
  No p50/p99 or per-TTI samples are inferred from averages. CPU-clock timing
  can include debug output and H5 I/O. TDL/CDL logs also provide min/max values.
- `GPU memory usage` in SLS is `cudaMemGetInfo(total - free)`, in MiB despite
  the log's `MB` label. This is a whole-device snapshot, including other
  processes on a shared GPU. It is not a per-model allocation total or peak.
  CPU-only SLS prints zero without querying the GPU; the report labels this
  sentinel separately.
- TDL/CDL class and transmit-signal figures cover logged explicit allocation
  subsets. CRN payload, retained FFT workspace, generation workspace, metadata
  and pinned-host staging are kept separate. CPU-mode CRN figures are host
  storage. The report never sums different drops to claim a memory peak.
- `stage_runtimes.csv` records direct stage wall times and exit codes.
  `latency.csv`, `gpu_memory.csv` and `crn_memory.csv` preserve each logged
  observation with case/seed/invocation and source location. `case_runtimes.csv`
  and `seed_runtimes.csv` describe wall time, separate from TTI latency.

## Calibration leg details

### GPU memory requirements

The 19-site UMa level-2 configurations retain about **25 GiB of CRN fields in
phase 1** and **29 GiB in phase 2**, plus temporary FFT storage and other channel
allocations.

When needed, the simulator temporarily stages CRN fields in CPU RAM to reduce
the FFT generation peak. All retained fields must still fit on the GPU.
`crn_fft_memory_budget_gib` limits FFT storage only.

If memory remains insufficient, use a smaller configuration or a GPU with more
free memory. Lowering `spatial_consistency_level` to 1 (fields shared across
floors) or 0 (independent link samples) can reduce memory requirements, but
changes correlation behavior and is not equivalent to the level-2 calibration
baseline.

See [CRN memory management](../src/crn_memory.md) for implementation details.

**Two builds are required** because the 3GPP parameter vintage is a
compile-time option:

- UMa legs compare against the legacy CMCC references
  (`util/3gpp_calibration_phase{1,2}.json`) which need **`TR38901_REL18_PARAMS=ON`**.
  The script maintains a dedicated `build.aarch64.gpu3gppchan_rel18/` for this
  (configured automatically on first run, `CMAKE_CUDA_ARCHITECTURES=native`).
- ISAC legs compare against Rel-19 references
  (`util/3gpp_calibration_isac_uav_phase{1,2}.json`) and use the regular
  `build.aarch64` (flag **OFF** — the script verifies this in `CMakeCache.txt`).
- ISAC phase-2 delay and angle spreads come from the generated target/RP
  paths saved under `topology/isac*Links/calibrationPaths`. Target paths form
  one channel sample per drop; monostatic background paths form one sample
  per reference point (three samples per drop), as required by 38.901
  Section 7.9.6.2.
- `calibration_paths_schema_version` 2 identifies model paths before CIR packing:
  background paths are retained even when absent from the packed CIR, and target
  paths include `link_id` indexing the exported target-link rows. Version 1 target
  files may omit `link_id`; older version 1 background files may omit paths removed
  during CIR packing. Spread analysis accepts both versions and uses `group_id`,
  not `link_id`, to combine paths into channel samples.
- ISAC model delays are stored internally in nanoseconds. A seconds conversion
  factor is applied only at Hz-based sample/phase equations. HDF delay metadata
  is unit-explicit: `isacTargetLinks/total_delay_ns` and
  `calibrationPaths/delay_ns` are both nanoseconds. This schema is identified
  by `gpu3gppchan_format_version` 3.

Symptom of a vintage mix-up: the UMa phase-2 ASD CDF collapses (median ≈5°
instead of ≈20°).

The KS statistics are captured from the analysis logs
(`<leg>/analysis.log`, written because the harness passes
`--log-level INFO --log-file …` via `ANALYSIS_EXTRA_ARGS`) and compared
against `ks_thresholds.yaml` by `check_ks_gate.py`.

### Regenerating `ks_thresholds.yaml`

Thresholds are tied to the CICD seed counts (UMa 5, ISAC 50). After an
**intentional** model change that legitimately shifts the CDFs:

1. Confirm the new curves are good the usual way (inspect the CDF PNGs in the
   result dirs against the 3GPP ranges).
2. Re-derive: `run_cicd_calibration.sh --derive-thresholds`
   (threshold = min(1.0, max(observed × 1.5, observed + 0.02)) per metric).
3. Commit the updated `ks_thresholds.yaml` together with the model change.

## Sweep leg details

Edit `sweep_params.yaml` to decide what gets swept — one variant is generated
per (parameter, value) pair under `sweep:`, starting from the baseline config,
with global `overrides` applied to every variant. The optional `seeds:` list
runs every variant once per seed (`test_bench.rand_seed`, `_s<seed>` name
suffix). Sweep values equal to the base config's own default are skipped
automatically (noted on stderr), and list values in `overrides:` are rejected
with a pointer to `seeds:`/`sweep:`. Commented ready-to-enable examples are
included; the parameter list is owned by the channel-model team and is
expected to grow over time.

RMa variants with `o2i_building_penetr_loss_ind: 2` are explicitly skipped
because that building-loss mode is unsupported for RMa. The runner records
the reason in the case log and `summary.tsv`, and counts skips separately
from passes and failures.

`--tool` selects the compute-sanitizer tool (`memcheck` default; `racecheck`,
`initcheck`, `synccheck`, or `none` for a plain run). The selected sanitizer is
applied only when `system_level.n_site <= 3`; variants with more sites run
plain to keep the sweep runtime bounded. No CRN kernel is excluded from
instrumentation. Each
variant's full output is kept in `runs/<variant>/run.log`; bulky H5 artifacts
are deleted on pass unless `--keep-artifacts` is given.

## Known quirks

- CPU-only variants (`cpu_only_mode: 1`) automatically run without
  compute-sanitizer — an application that makes no CUDA call is itself an
  error to the sanitizer.
- Variants with `system_level.n_site > 3` automatically run without
  compute-sanitizer because instrumentation makes the larger configurations
  prohibitively slow.
- ISAC phase-2 spread analysis fails closed when `calibrationPaths` is absent;
  regenerate older H5 files before comparing target/background baselines.
- `run_sls_chan_multiseed.sh` seds the seed into the YAML config in place; the
  calibration leg therefore feeds it a **private copy** of each config so the
  tracked `config/` directory is never touched.
- Runtime on GH200: calibration ≈ 20–30 min (dominated by ISAC 4×50 seeds +
  the one-off REL18 build), sweep ≈ a few minutes with the default spec.
