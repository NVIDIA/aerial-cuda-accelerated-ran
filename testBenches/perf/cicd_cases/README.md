# Aerial GPU Benchmark CICD Cases

This folder is the CICD entry point for the 80000-series Aerial GPU Benchmark
perf tests.
Use it to find the YAML input, semantic case name, and run command for each
case. SM allocations and expected capacities are maintained in
`cicd_cases.json`.

## Files

| File                                | Purpose                                                                                                                                                              |
| ----------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `cubb_gpu_test_config_<case>.yaml`  | Aerial GPU Benchmark YAML inputs passed to `measure.py` (currently 80001, 80002, 80003, 80004, 80011, 80013, 80021, 80023, 80031, and 80033).                            |
| `cicd_cases.json`                   | Case database for SM allocation, expected cell capacity, and run settings.                                                                                           |
| `run_cicd_cases.py`                 | Python entrypoint that reads `cicd_cases.json`, generates standalone per-case shell scripts, and can run them.                                                       |
| `generate_html_report.py`           | Writes `report.html` with latency, power, device-memory, functionality, and optional Nsight/DU live-set sections.                                                      |
| `publish_html_report.py`            | Copies `report.html` to `cubb-capacity-pages/public/<case>/<frequency>MHz/<run>/index.html` and rebuilds the `public/index.html` landing page; `--push` commits and pushes.             |
| `README.md`                         | Human-readable case definitions and operating notes.                                                                                                                 |

## Setup policy

The case YAMLs set `config.setup_level: 1` to reset buffers while reusing a
matching pipeline setup. `measure.py` forwards this policy in latency, power,
and profiling runs. Use `--setup_level 0` for reuse without a per-pattern reset,
or `--setup_level 2` for full setup. The scripts use `setup_level` exclusively.
Without a configured level, the standalone benchmark defaults to full setup
(level 2).

## Test Case Definitions

### Optional DU live-memory artifact

`generate_html_report.py` renders an L2-capacity comparison when the run
directory contains `du_memory_lifetimes.json`. The producer must audit DU
buffer sizes and lifetimes; Nsight Systems alone does not measure L2 occupancy.
Schema version 1 contains:

```json
{
  "schema_version": 1,
  "model": "description and source revision",
  "l2_capacity_mib": 24.0,
  "coverage_percent": 85.0,
  "series": [
    {
      "time_us": 0.0,
      "PDSCH": 4.0,
      "PUSCH": 8.0,
      "total_mib": 12.0
    }
  ]
}
```

Each series sample is pattern-relative. Channel fields represent modeled live
MiB at that instant; `total_mib` is the simultaneous total. Omit
`coverage_percent` only when the producer cannot quantify mapped versus
unmapped buffers.

### Publishing `report.html` to GitLab Pages

After a run, copy into a local `cubb-capacity-pages` checkout (and optionally
push `main`, which triggers the `pages` job):

```bash
export CUBB_CAPACITY_PAGES_ROOT=../cubb-capacity-pages
python3 testBenches/perf/cicd_cases/publish_html_report.py \
  testBenches/perf/cicd_cases/runs/CASE_ID/1610MHz/RUN_ID \
  --push
```

Each publish also rebuilds `public/index.html`, the landing page that lists
every `public/<case>/<frequency>MHz/<run>/` report, so the Pages site root is browsable. Run
the script with no `run_dir` to rebuild only that index (useful after deleting
runs by hand):

```bash
python3 testBenches/perf/cicd_cases/publish_html_report.py --push
```

`run_cicd_cases.py` does the same copy after `report.html` when
`CUBB_CAPACITY_PAGES_ROOT` is set. Add `CUBB_CAPACITY_PAGES_PUSH=1` to also
commit and push. The Pages project must have a runner available for its deploy
job.

SM allocation and expected capacity are **per-GPU** under each case's
`gpu_configs` map in `cicd_cases.json` (schema_version 2), which is the source
of truth.

> **Disclaimer:** These values are based on initial SM allocations and the
> measurements/configuration captured at that time. They do not represent the
> latest performance of the Aerial SDK; rerun the cases after SDK or allocation
> changes before using them for a current performance comparison.

Case numbering: the **last digit selects the base case** and the **tens digit
selects the variant family** — `8000x` = base, `8001x` = base + early HARQ,
`8002x` = base + cuMAC in a green context, and `8003x` = base + PUSCH FEC,
UCI-on-PUSCH, and PDSCH processing offload.

The long-name field `oNNNNN` is the offload indicator; its digits represent
PUSCH, UCI-on-PUSCH, PDSCH, PUCCH, and PDCCH, in that order. Cases 80031 and
80033 therefore use `o33200`. They preserve the 80001 and 80003 start-delay
timelines and budgets, respectively, while adding the offload latency model.
Both cases are disabled by default and have profiles for GB10 (DGX Spark) and
the RTX 5080 Velion proxy. The CICD profiles use 1610 MHz for both GPUs.

To run a disabled case, select its case ID explicitly. To include disabled
cases with `--case all`, pass `--include-disabled`. In all-case mode, the
runner skips a case when the detected GPU has no supported profile; explicitly
requesting that same case still fails instead of silently substituting another
GPU profile.

| Case  | Status   | Long name                                    | Delta                                                                                 |
| ----- | -------- | -------------------------------------------- | ------------------------------------------------------------------------------------- |
| 80001 | Enabled  | `perf103_72a_dl200_pusch1250_o00000`         | 72a full-GPU baseline, no offload; PUSCH and PUCCH cascaded, 1250 us PUSCH budget.    |
| 80002 | Disabled | `perf103_ULPIA_dl200_pusch700_o00000`          | ULPIA baseline; PUSCH budgets tightened to 700/719 us.                                  |
| 80003 | Enabled  | `perf103_ULPIA_dl200_pusch1200_o00000`         | 80002 with PUSCH budgets relaxed by 500 us to 1200/1219.                              |
| 80004 | Disabled | `perf103_ULPIA_dl200_pusch750_o00000_ovl500`   | 80002 with 750/750 budgets; PUSCH2 non-cascaded at a fixed 500 us offset (overlap).   |
| 80011 | Disabled | `perf103_72a_dl200_pusch1250_o00000_eh650`   | 80001 plus early HARQ with 650 us subslot budget.                                     |
| 80013 | Disabled | `perf103_ULPIA_dl200_pusch1200_o00000_eh216`   | 80003 plus early HARQ with 216 us subslot budget.                                     |
| 80021 | Disabled | `perf103_72a_dl200_pusch1250_o00000_macgc`   | 80001 plus cuMAC in a dedicated green context (6th SM entry = MAC).                   |
| 80023 | Disabled | `perf103_ULPIA_dl200_pusch1200_o00000_macgc`   | 80003 plus cuMAC in a dedicated green context (6th SM entry = MAC).                   |
| 80031 | Disabled | `perf103_72a_dl200_pusch1250_o33200`         | 80001 with PUSCH FEC, UCI-on-PUSCH, and PDSCH processing offload.                     |
| 80033 | Disabled | `perf103_ULPIA_dl200_pusch1200_o33200`         | 80003 with PUSCH FEC, UCI-on-PUSCH, and PDSCH processing offload.                     |

### GH200 1980 MHz operating points

The GH200 1980 MHz SM allocations and expected capacities are maintained in
`gpu_configs.GH200.alt_freqs.1980` in `cicd_cases.json`; that file is the
source of truth.

The expected capacities are seeded from the closest previously measured case
(or the YAML `cap` value) so CICD has a starting point. Update the matching
`gpu_configs.<GPU>.alt_freqs.<freq_mhz>.expected_cell_capacity` in
`cicd_cases.json` after the first qualified run confirms the stable capacity.

## Default GPU And Operating Points

For the 8000x-8002x cases, the `freq`/`power`/`target` values embedded in the
YAMLs are the RTX PRO 4500 operating point (2415 MHz for 80001/80003,
1610 MHz for the remaining cases, all at 165 W), so a direct
`measure.py --yaml ...` run without overrides exercises that configuration.
The 80031 and 80033 YAMLs instead embed their DGX Spark values (1610 MHz /
240 W). The CICD runner overrides those embedded values with the RTX 5080
Velion proxy profiles when it detects that GPU. Check the embedded values
before running a YAML directly on a different GPU.

CICD itself always overrides `freq`/`power`/`target` per detected GPU from
`cicd_cases.json`. The default operating points there are:

- **GH200**: 1000 MHz (default). A developer-tuned 1980 MHz operating point is
  kept under `alt_freqs`; select it explicitly with `--freq-mhz 1980`.
- **RTX PRO 4500**: 2415 MHz by default for cases 80001 and 80003, with
  measured capacities of 30C and 35C respectively. Other supported cases
  default to 1610 MHz. The preserved 1610 MHz profiles for 80001/80003 are
  available with `--freq-mhz 1610`; the existing 2400 MHz profiles remain
  available with `--freq-mhz 2400`.
- **RTX PRO 6000 Blackwell**: 2430 MHz / 600 W. Starting profiles are
  80001 (72a) at 54C with `8 8 22 132 178`, and 80003 (ULPIA, formerly
  7.2e) at 63C with `8 8 14 138 186`. Both select the enlarged cuPHY
  64-cell build limits. These profiles do not apply to RTX 6000 Ada.
- **L4**: 2040 MHz / 72 W. On-target qualification established 72a at 14C
  with SM allocation `2 6 4 58 48`, and ULPIA at 17C with SM allocation
  `4 6 6 24 58`.
- **GB10 (DGX Spark)**: 1610 MHz for cases 80031 and 80033.
- **RTX 5080 (Velion proxy)**: 1610 MHz for cases 80031 and 80033.

### Adding another GPU profile

The runner does not substitute another GPU's frequency, power, SM allocation,
or expected capacity when a case lacks a profile for the detected GPU. An
explicit case run fails; an all-case run reports the unsupported case and
continues with the remaining cases.

To support another GPU:

1. Add a uniquely named entry under the case's `gpu_configs` map with
   `freq_mhz`, `power_w`, `sm_allocation`, and `expected_cell_capacity`.
2. If the profile is seeded from another case, record its origin and tuning
   state with `profile_source_case` and `tuning_status`; do not describe it as
   qualified until it has been measured on the target GPU.
3. Add the `nvidia-smi` GPU-name mapping to the detection block in
   `run_cicd_cases.py`. During development, `AERIAL_GPU_TAG=<database-tag>` can
   override detection.
4. Generate the case script and run it explicitly while the case remains
   disabled. Update the database with the confirmed allocation and capacity
   before enabling it in all-case CICD runs.

## SM Allocation Order

The database uses this order:

```text
PRACH PDCCH PUCCH PDSCH PUSCH [MAC]
```

The trailing `MAC` slot is optional and present only for a case that enables
cuMAC: the green-context cases 80021 and 80023 carry six entries, all other
cases carry five. cuMAC requires green contexts to run: the runtime switch is
`use_green_contexts` in the case YAML's `config:` block (the same-named field
in `cicd_cases.json` is informational metadata used for tool filtering, not
the runtime toggle). Green-context profiles require explicit
SM split ranges alongside the counts. The qualified 80021/80023 RTX PRO 4500
profiles use overlapping DL/UL ranges and support 22C/24C at 1610 MHz.

### Green-context SM ranges (`green_context_sm_alloc`)

Green contexts are placed by **split ranges**, not just counts. Each
green-context `gpu_configs` entry in `cicd_cases.json` carries a
`green_context_sm_alloc` map of `CHANNEL: [split_start, sm_count]` alongside
the `sm_allocation` counts (keep the two consistent). The testbench reads
these ranges **only from its YAML** — they cannot be passed through
`measure.py` CLI args — so the generated wrapper script materializes a temp
YAML in the run dir (`<case>_gc_<GPU>.yaml`) with the detected GPU's ranges
appended at the YAML root, and runs all steps against it. A root-level block
overrides the config-level `green_context_sm_alloc` default embedded in the
case YAML (which holds the RTX PRO 4500 ranges for direct `measure.py` runs).
Starts/counts should respect the GPU's SM granularity. Ranges may overlap,
but placement must account for concurrent GPU work. PUCCH and PRACH can run
concurrently within the same UL pattern. The GH200 80021 profiles place PUCCH
at `[64,24]`, inside PUSCH and separate from PDSCH and PRACH. The GH200 80023
profiles place PUCCH at `[120,12]`. The JSON stores the exact ranges used in
validation for both frequencies.

## Run Workflow

The Python entrypoint generates a standalone shell script per case and runs this
workflow:

1. 2C functionality test with `measure.py --enable_ref_check`.
2. Cell-capacity confirmation with `confirm_cell_capacity.py`, starting from `expected_cell_capacity` in `cicd_cases.json`.
3. Power sweep from `1C` through the confirmed capacity with `measure.py --measure_power`.
4. Nsys trace for each cell count swept during latency confirmation.

List the CICD cases:

```bash
python3 testBenches/perf/cicd_cases/run_cicd_cases.py list
```

Run one case:

```bash
python3 testBenches/perf/cicd_cases/run_cicd_cases.py --case 80001
```

Select a GPU by its `nvidia-smi` index with `--gpu` (default: `0`):

```bash
python3 testBenches/perf/cicd_cases/run_cicd_cases.py --case 80001 --gpu 2
```

The selected GPU determines the detected profile and is used for functionality,
capacity confirmation, power measurement, and profiling. Generated wrappers keep
this index as their default; pass `--gpu N` to a wrapper to override it.

Use `--gpu N` to choose a GPU by its `nvidia-smi` index. The default is GPU 0.
The option accepts a number, not a UUID. If the GPU is unavailable, the error
lists the valid indexes. The measurement process looks up the GPU's UUID and
selects the matching device from the GPUs visible to CUDA. This makes CUDA use
the same physical GPU as the clock and power commands, even if CUDA lists GPUs
in a different order. When MPS is enabled, its server uses that UUID and clients
see the selected GPU as device 0. Without MPS, clients use the UUID directly.

The script may receive a `CUDA_VISIBLE_DEVICES` value already set in your shell
or container. That value limits which GPUs the measurement process can see. For
example, if it is set to `2,3` and hides the GPU selected by `--gpu 6`, the
measurement process reports an error. If you omit `--gpu`, it selects GPU 0.
The selected GPU must be visible to CUDA and available inside the container.

That command also writes this offline wrapper:

```text
testBenches/perf/cicd_cases/cubb_gpu_test_80001.sh
```

Run the generated wrapper later:

```bash
testBenches/perf/cicd_cases/cubb_gpu_test_80001.sh
```

The generated script contains explicit `measure.py`, `confirm_cell_capacity.py`,
power plot, and nsys commands. It does not call back into `run_cicd_cases.py`.

Generate wrappers without running tests:

```bash
python3 testBenches/perf/cicd_cases/run_cicd_cases.py scripts --case all
```

Or use `--script_only` with the normal run syntax:

```bash
python3 testBenches/perf/cicd_cases/run_cicd_cases.py --case 80001 --script_only
```

Run case 80001 inside the standard container:

```bash
docker exec -it <container_name> bash -lc 'cd "${cuBB_SDK:-/workspace/aerial_sdk}" && testBenches/perf/cicd_cases/cubb_gpu_test_80001.sh'
```

Run all CICD cases:

```bash
python3 testBenches/perf/cicd_cases/run_cicd_cases.py run --case all
```

Each case in `cicd_cases.json` carries an `enabled` flag, so extra case YAMLs
can be kept in the database without being part of the default sweep. `--case
all` selects only enabled cases; add `--include-disabled` (alias
`--include_disabled`) to select every case:

```bash
python3 testBenches/perf/cicd_cases/run_cicd_cases.py run --case all --include-disabled
```

An explicitly selected case (e.g. `--case 80021`) always runs even when
disabled; `list` marks disabled cases with `[disabled]`.

Print commands without running hardware tests:

```bash
python3 testBenches/perf/cicd_cases/run_cicd_cases.py --case 80001 --dry-run
```

When a selected case ID starts with `8002*`, the runner reads the ONNX filename
from `config.cumac_options.airan.model_path` in the case YAML and checks for it
under `testVectors`. If it is absent, the runner invokes
`cuMAC/examples/ml/trtEngine/gen_models.py` with its default model config and
writes the generated artifacts directly to `testVectors`. Selected `8002*`
cases must name the same ONNX model. Existing ONNX files are reused by default;
force fresh generation with `--overwrite-onnx`:

```bash
python3 testBenches/perf/cicd_cases/run_cicd_cases.py run --case 80021 --overwrite-onnx
```

Override the database `defaults.confirm_slots` value for a shorter capacity
confirmation run:

```bash
python3 testBenches/perf/cicd_cases/run_cicd_cases.py --case 80001 --slots 30
```

The same override can be baked into a generated wrapper:

```bash
python3 testBenches/perf/cicd_cases/run_cicd_cases.py --case 80001 --script_only --slots 30
```

Or passed directly to an existing wrapper:

```bash
testBenches/perf/cicd_cases/cubb_gpu_test_80001.sh --slots 30
```

### GPU-metrics profiling (nsys runs under `sudo`)

Step 4's nsys trace collects **GPU hardware metrics** (`--gpu-metrics-devices`), which the NVIDIA
driver only permits for **admin** users when `RmProfilingAdminOnly=1` (the default). So the nsys
command is run under **`sudo -E`** by default — no flag needed; as a plain user it would otherwise
fail with `ERR_NVGPUCTRPERM` ("Insufficient privilege").

Set `config.gpu_metrics_frequency` in a case YAML or pass
`--gpu_metrics_frequency` to control the GPU-metrics sampling frequency.
Nsight Systems defaults to 10000 Hz (100 us resolution). The CICD runner's
Step 4 explicitly enables GPU metrics and SQLite export, and passes
`--gpu_metrics_frequency 50000`, limiting the higher-resolution samples and
SQLite export to the report trace. Higher rates improve short-kernel visibility
but increase profiling overhead and trace size. Existing traces cannot gain
resolution without recapture.

Because a `sudo` (root) process cannot write an **NFS `root_squash`** workspace, nsys writes its
report to local `/tmp`, which is then `chown`ed + `mv`ed back into the run dir as your user (the nsys
exit code is preserved). This is built into all cases — TDD and FDD
(`measure/TDD/configure_debug.py`, `measure/TDD/configure_power_debug.py`,
`measure/FDD/configure_debug.py`) — and requires passwordless `sudo` inside the container (provided by
the standard Aerial dev container).

Artifacts default to:

```text
testBenches/perf/cicd_cases/runs/<case>/<frequency>MHz/<run_id>/
```

Use `--output-root <dir>` to redirect artifacts elsewhere.

## Database Updates

`cicd_cases.json` is `schema_version 2`: `sm_allocation`, `expected_cell_capacity`,
`freq_mhz`, and `power_w` live **per-GPU** under each case's `gpu_configs.<GPU>`
map (not at the case top level). When a confirmed capacity is accepted for a
case on a given GPU, update that GPU's entry:

```json
"gpu_configs": {
  "GH200": {
    "freq_mhz": 1000,
    "power_w": 900,
    "sm_allocation": [8, 12, 12, 106, 114],
    "expected_cell_capacity": 15
  }
}
```

Keep the YAML config and database aligned:

- `yaml` (case-level) points to the `cubb_gpu_test_config_<case>.yaml` file.
- `gpu_configs.<GPU>.sm_allocation` is the SM allocation passed to
  `measure.py --target` for that GPU.
- `gpu_configs.<GPU>.expected_cell_capacity` is the per-GPU seed used by
  `confirm_cell_capacity.py`.
- `gpu_configs.<GPU>.freq_mhz` / `power_w` are **required** in each entry (they
  are not inherited from top-level defaults). `defaults.fallback_gpu` names the
  GPU tag whose config is reused when the detected GPU has no own entry — it is
  not a set of field defaults.

## Add A New CICD Case

1. Add a `cubb_gpu_test_config_<case>.yaml` input.
2. Add a matching entry to `cicd_cases.json`.
3. Add one row to this README.
4. Run the case and update `expected_cell_capacity` after capacity is confirmed.

### Frequency-separated result folders

The runner writes `<output-root>/<case>/<frequency>MHz/<run-id>/` using
the selected GPU profile frequency. For example, case 80001 can keep both
`80001/1610MHz/20261103/` and `80001/2400MHz/20261103/` under the same
output root. `--run-id` defaults to a timestamp; a date such as `20261103`
can also be supplied. This separates archived results; benchmarks still use
shared intermediate files and must run sequentially.

Dashboard extraction accepts the output root, a case directory, a frequency
directory, or an individual run directory. It also accepts the previous
`<case>/<run-id>/` layout. Case, run, and frequency remain separate dashboard
fields; frequency is read from the measurement JSON. HTML publishing preserves
the frequency directory and continues to list previously published reports.

When orchestrating a run, the publisher consumes the runner's completion manifest
(`--completed-runs-file`) rather than scanning existing archives. Only full
workflows completed by that invocation are published and checked for capacity
regressions. The manifest contains NUL-separated directory paths and is reset
at the start of each invocation. Failed, skipped, and dry runs are omitted.

### Saving confirmed results

Add `--write-results` to a full run to save both `sm_allocation` and the
positive confirmed `expected_cell_capacity` in the selected GPU/frequency
profile. The database is selected by `--db` on the Python runner, or
`--case-db` on a generated shell script. Green Context ranges are saved when
applicable. Writes happen only after the full workflow succeeds; dry runs
and fallback GPU profiles do not write results. `--write-sm-result` is an alias.

```bash
python3 testBenches/perf/cicd_cases/run_cicd_cases.py \
  run --case 80001 --write-results
```
