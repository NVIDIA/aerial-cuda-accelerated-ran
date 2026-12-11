# Test Suite

The full suite runs calibration, parameter sweep, Python, TDL/CDL verification, and native tests. Run it inside the Aerial container with a compatible GPU.

## Test stages

Six regression legs followed by report generation, one entry point:

| Leg | Script | What it checks |
| --- | --- | --- |
| Calibration | `run_cicd_calibration.sh` | UMa phase 1/2 (seeds 0–4) + ISAC UAV phase 1/2, target & background (seeds 0–49), reusing `../util/run_sls_chan_multiseed.sh`. Gates on **KS statistics** of every metric CDF against `ks_thresholds.yaml`. |
| Parameter sweep | `run_param_sweep.sh` | One-parameter-at-a-time variants of the UMa 6 GHz baseline config (`../config/statistic_channel_config.yaml`) with a single fixed seed. Applicable cases use compute-sanitizer. The sweep checks completion and sanitizer errors, without curve/reference comparison. |
| Python | `run_python_tests.sh` | Package regression and configuration checks with JUnit results. Performance measurements run separately in the scaling leg. |
| TDL/CDL verification | `run_tdl_cdl.sh` | Builds TDL/CDL examples and compares baseline single- and multi-cell CIR/CFR outputs with independent NumPy references. It also checks simplified profiles, full D/E and custom K-factors in FP32/FP16 (including nonzero TTIs), a customized eight-link CDL-C AOD/ASD/pathloss profile, equal-seed repeatability, and focused antenna-matrix, K-factor, CLI and verifier regressions. |
| Native | CTest in the selected build directory | CPU/GPU wraparound mobility, Clause 7.5, OFDM cyclic-prefix, error handling, ISAC selection, batch timing, entrypoint, and Linux ABI checks. Missing tests or GPU skips fail the leg. |
| GPU scaling | `run_scaling.py` | Runs the UE/antenna benchmark as the final test leg on an idle GPU. Saves runtime and whole-device GPU memory measurements for the report. |

`run_cicd_all.sh` runs all six legs and returns a single exit code. GPU scaling runs automatically as a separate final test leg, using the suite's selected native build and analysis Python interpreter. It requires an idle GPU throughout the benchmark and saves measurements under `scaling/`. Benchmark failures fail the scaling leg and overall suite without changing the Python package leg's result. After all test legs finish, the suite automatically generates PDF and HTML reports, including the scaling table and runtime/whole-device-memory figures. Its native leg
runs the required native CTests in the
selected component build, with logs and a JUnit XML report under `native/`
in the results directory.
Missing native tests or a skipped GPU check fail the complete regression.
It can be run manually or used directly as the entry point for a CI job.
It builds standalone
native examples first in `../build.ci.<architecture>/`, using the worker GPU
and eight build jobs by default (`CMAKE_BUILD_PARALLEL_LEVEL` overrides this).
Use `--build-dir` to select an existing build instead, or `--skip-build` to reuse
the default build without the initial build or calibration rebuilds. A full run
with either option requires registered and built native tests. The entry point
checks them before running any regression leg. Configure reused builds with
`ACAR_GPU3GPPCHAN_BUILD_TESTS=ON` and build
`gpu3gppchan_native_tests`. Help and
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

Python package test results and timings are saved in JUnit output. Scaling measurements are saved under `scaling/`. Final reports are written to `report/`, and report-rendering output is saved in `report-generation.log`.

## Prerequisites

- Run **inside the cuBB container** from the SDK root (same assumptions as
  `util/run_all_calibrations.sh`), with a GPU visible.
- Native examples are configured and built automatically. An existing build
  supplied with `--build-dir` must use Rel-19 parameters
  (`TR38901_REL18_PARAMS=OFF`).
- `compute-sanitizer` in `PATH` (ships with the CUDA toolkit).
- Python dependencies from `../tooling/requirements.txt`, installed in the
  interpreter selected by `PYTHON_BIN`. Prefer the component's existing
  `python/.venv`. Ubuntu containers can reject system-wide pip installation
  with `externally-managed-environment`.

If the component Python environment does not exist, build its setup target from
the SDK root inside the container. Select `gpu3gppchan-arm` on aarch64 or
`gpu3gppchan-x86` on x86_64:

```bash
case "$(uname -m)" in
  aarch64) GPU3GPPCHAN_PRESET=gpu3gppchan-arm ;;
  x86_64)  GPU3GPPCHAN_PRESET=gpu3gppchan-x86 ;;
  *) echo "Unsupported architecture" >&2; exit 1 ;;
esac
cmake --preset "$GPU3GPPCHAN_PRESET"
cmake --build --preset "$GPU3GPPCHAN_PRESET" --target gpu3gppchan_python_setup
```

## Usage

```bash
cd /opt/nvidia/cuBB                                   # SDK root, inside container
export PYTHON_BIN="$PWD/simulators/channels/gpu3GPPChan/python/.venv/bin/python"
"$PYTHON_BIN" -m pip install -r simulators/channels/gpu3GPPChan/tooling/requirements.txt
simulators/channels/gpu3GPPChan/test/run_cicd_all.sh           # build and full test (can exceed one hour on GH200)
# Full-suite runs include GPU scaling and require an idle GPU throughout that stage.

# individual legs
simulators/channels/gpu3GPPChan/test/run_cicd_calibration.sh --isac-only
simulators/channels/gpu3GPPChan/test/run_param_sweep.sh --tool racecheck
simulators/channels/gpu3GPPChan/test/run_tdl_cdl.sh         # baseline and extended TDL/CDL profile/K-factor checks
```

The analysis scripts use system `python3` in the container by default. Set
`PYTHON_BIN` to another prepared Python 3.12 interpreter for those scripts.
The full suite clears this override for its Python package stage, which builds
the wheel and creates or updates `python/.venv` through `gpu3gppchan_python_setup`.
To use an existing environment for package tests without automatic setup, invoke
`test/run_python_tests.sh` directly with `PYTHON_BIN` set to that interpreter.
This runs only package tests and needs no `sls_chan_ex`. GPU scaling runs
as a separate leg in the full suite using the selected native build. To run
the benchmark alone or select an executable from another build, see
[Benchmark](/user-guide/testing/performance-sweep).

## CI logs and reports

### Sanitizer PTX JIT compatibility

In the reference GH200 run, the default user-mode driver exposed CUDA 13.3
while the container used CUDA Toolkit 13.5.37 and Compute Sanitizer 2026.4.
Instrumented sweep cases reported `PTX JIT compilation failed` at
`cudaStreamCreate`, even though the simulations completed. The same baseline
case passed with zero sanitizer errors when the test process used the
container's CUDA 13.5 compatibility libraries.

For that container and GPU, the tested process environment was:

```bash
export CUDA_HOME=/usr/local/cuda-13.5
export LD_LIBRARY_PATH="$CUDA_HOME/compat:$CUDA_HOME/lib64:/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

Use the compatibility libraries only when supplied for the selected Toolkit
and supported by the GPU/driver setup. The [reference validation results](/performance/results#reference-results)
distinguish the original sweep failure from the corrected-environment rerun.
Keep sanitizer failures visible rather than disabling instrumentation to obtain
a pass.

### Generate reports from saved evidence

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
"$PYTHON_BIN" simulators/channels/gpu3GPPChan/util/generate_report.py \
  --results "$PWD/gpu3gppchan_cicd_results/run-example"
```

Each run requires a new or empty results directory. The suite console log is
`run_cicd_all.log`. Calibration and sweep cases retain their existing
`run.log` files. Python and CTest JUnit files provide individual test results
and durations. Bash timers record build/stage, calibration-case, sweep-case
and TDL/CDL-case wall times to millisecond resolution. Calibration seed
timers cover simulation only. Total suite wall time uses whole seconds.
Build and case/seed timings are nested and must not be added together.
Interrupted runs with missing completion records are marked incomplete.

`generate_report.py` extracts average per-TTI CPU/GPU timing and logged GPU
memory measurements, case runtimes, calibration KS results and CDF images.
The suite calls it after writing the final test outcome, even when a test leg fails. It produces PDF, HTML, Markdown and CSV/JSON summaries in `<results>/report/`. Report-generation errors also fail the suite. Interrupted runs and failures during setup do not automatically render a report. Regenerate those reports manually from the saved evidence if needed.
`--output-dir` selects another report directory, and `--no-pdf` skips PDF
rendering. Optional `--bundle` adds `gpu3gppchan_report_bundle.zip` with reports
and saved logs/plots. H5 dumps are excluded. Report generation reads saved measurements and does not run extra channel simulations. The separate scaling stage runs the benchmark simulations before report generation.

Use the component Python environment or an interpreter with
`../tooling/requirements.txt` installed. PDF rendering uses the existing
Matplotlib dependency. Missing durations are shown as `N/A`. `--log` selects a console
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
  CPU-only SLS prints zero without querying the GPU. The report labels this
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

**Two builds are required** because the 3GPP parameter vintage is a
compile-time option:

- UMa legs compare against the legacy CMCC references
  (`util/3gpp_calibration_phase{1,2}.json`) which need **`TR38901_REL18_PARAMS=ON`**.
  In the full suite's default standalone workflow, the script maintains
  `build.ci.<architecture>.gpu3gppchan_rel18/` under the component for this
  (configured automatically on first run, `CMAKE_CUDA_ARCHITECTURES=native`).
- ISAC legs compare against Rel-19 references
  (`util/3gpp_calibration_isac_uav_phase{1,2}.json`) and use the regular
  `build.ci.<architecture>/` under the component (flag **OFF** — the script
  verifies this in `CMakeCache.txt`). A direct calibration invocation has its
  own SDK/host default build selection. Use `--build-dir` to select a component
  build explicitly. Its Rel-18 sibling appends `.gpu3gppchan_rel18`.
- ISAC phase-2 delay and angle spreads come from the generated target/RP
  paths saved under `topology/isac*Links/calibrationPaths`. Target paths form
  one channel sample per drop. Monostatic background paths form one sample
  per reference point (three samples per drop), as required by 38.901
  Section 7.9.6.2.
- `calibration_paths_schema_version` 2 records model paths before CIR packing. It includes background paths that might be absent from the packed CIR and target `link_id` values. Spread analysis also accepts version 1.
- ISAC phase-2 coupling loss uses native per-path power exports. Older HDF5 files without the required datasets must be regenerated.
- ISAC model delays are stored internally in nanoseconds. A seconds conversion
  factor is applied only at Hz-based sample/phase equations. HDF delay metadata
  is unit-explicit: `isacTargetLinks/total_delay_ns` and
  `calibrationPaths/delay_ns` are both nanoseconds. This schema is identified
  by `gpu3gppchan_format_version` 3 or later. Current exports use version 4,
  which also records the public virtual-port count `nAntPort` alongside
  physical `nAnt` in antenna-panel metadata.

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
included. The parameter list is owned by the channel-model team and is
expected to grow over time.

RMa variants with `o2i_building_penetr_loss_ind: 2` are explicitly skipped
because that building-loss mode is unsupported for RMa. The runner records
the reason in the case log and `summary.tsv`, and counts skips separately
from passes and failures.

`--tool` selects the compute-sanitizer tool (`memcheck` default. `racecheck`,
`initcheck`, `synccheck`, or `none` for a plain run). The selected sanitizer is
applied only when `system_level.n_site <= 3`. Variants with more sites run
plain to keep the sweep runtime bounded. No CRN kernel is excluded from
instrumentation. Each
variant's full output is kept in `runs/<variant>/run.log`. Bulky H5 artifacts
are deleted on pass unless `--keep-artifacts` is given.

## Known limitations

- CPU-only variants (`cpu_only_mode: 1`) automatically run without
  compute-sanitizer — an application that makes no CUDA call is itself an
  error to the sanitizer.
- Variants with `system_level.n_site > 3` automatically run without
  compute-sanitizer because instrumentation makes the larger configurations
  prohibitively slow.
- ISAC phase-2 spread analysis fails closed when `calibrationPaths` is absent.
  Regenerate older H5 files before comparing target/background baselines.
- `run_sls_chan_multiseed.sh` seds the seed into the YAML config in place. The
  calibration leg therefore feeds it a **private copy** of each config so the
  tracked `config/` directory is never touched.
- Runtime on GH200: calibration ≈ 20–30 min (dominated by ISAC 4×50 seeds +
  the one-off REL18 build), sweep ≈ a few minutes with the default spec.
