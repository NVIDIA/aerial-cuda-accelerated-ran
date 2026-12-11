# aerial_lls Command Reference

Status: current supported command surface
Last reviewed: 2026-11-17

This guide describes the current aerial_lls commands. It focuses on invocation,
selection, execution policy, outputs, and validation. Numerical results and
runtime measurements belong in the comparison and performance-result guides.
For a shorter path through the main workflows, start with the
[LLS README](../README.md).

## 1. Environment

Python 3.12 and uv are required. Install uv using the
[official installation guide](https://docs.astral.sh/uv/getting-started/installation/)
and confirm that `uv --version` succeeds before continuing.

From the repository root, synchronize the locked Python 3.12 environment:

```bash
cd simulators/lls
uv sync --locked --extra dev
```

The PCAP text captures used by test-vector generation are stored in normal Git
and included in the package. Only the two frozen TC7201 binary trace fixtures
require Git LFS; run `git lfs pull` from the repository root before running tests
that use those traces.

Activate it in each new shell and use module commands through `python`:

```bash
cd simulators/lls
source .venv/bin/activate
python -m aerial_lls.test.runRegression --help
```

The examples below use these output roots:

```bash
export WORK_ROOT=/tmp/aerial_lls-work
```

Use a distinct child directory for each campaign. An editable installation
makes `aerial_lls` importable without `PYTHONPATH`. Large TV campaigns should use
a disk-backed output root such as `/tmp` or another filesystem whose free
space has been checked; `/dev/shm` is RAM-backed and is usually too small for
a full campaign.

aerial_lls deliberately uses two virtual environments:

| Environment | Python | Purpose |
|---|---:|---|
| `.venv` | 3.12 | Main aerial_lls runtime for GenTV, performance, validation, and CUDA graph execution |
| `.venv-matlab-r2026a` | 3.12 | MATLAB R2026a Engine subprocess used only by MATLAB-backed compliance |

The MATLAB Engine environment is separate so its release-specific package can
be upgraded independently of aerial_lls. Create it once when compliance testing is
required:

```bash
tools/setup_matlab_engine_venv.sh
```

Continue to activate `.venv` for normal commands. Do not activate
`.venv-matlab-r2026a`; the compliance layer starts its Python 3.12 bridge
automatically and communicates with it from the main aerial_lls process.

### Workflow boundaries

The three main workflows produce different evidence:

| Workflow | What it establishes | What it does not establish |
|---|---|---|
| GenTV | A reproducible set of cuPHY/FAPI input artifacts for a selected catalog case | MATLAB compliance or receiver performance |
| Compliance | A transmitter comparison against MATLAB 5G Toolbox | Receiver channel-estimation, equalization, or decoding quality |
| Performance | Receiver metrics over selected frames and SNR points | TV inventory or transmitter reference parity |

`runRegression --mode all` executes the stages in sequence; GenTV and
compliance run their own numerical executions. A one-frame performance run is
useful as a workflow check but cannot establish a statistical error rate.

## 2. Command inventory

| Purpose | Python module |
|---|---|
| Unified Level 0/1/2/3 campaign | `aerial_lls.test.runRegression` |
| Validate GenTV or performance output | `aerial_lls.test.validate_runregression` |
| Group 1/2/3/4 performance campaigns | `aerial_lls.test.run_perfsim` |
| One YAML RUNSIM | `aerial_lls.test.runSim` |
| Multi-slot RUNSIM | `aerial_lls.test.runSim_multiSlot` |
| Performance-pattern generation | `aerial_lls.test.genPerfPattern` |

Channel modules follow these forms:

```text
aerial_lls.test.testCompGenTV_<channel>
aerial_lls.test.testPerformance_<channel>
```

GenTV modules exist for `ssb`, `pdcch`, `pdsch`, `csirs`, `prach`, `pucch`,
`pusch`, `srs`, `bfw`, `ulmix`, and `dlmix`. Performance modules exist for
`pdsch`, `prach`, `pucch`, `pusch`, and `srs`.

## 3. Device and GPU selection

Unified, channel, and performance commands accept `--device auto|cpu|cuda:N`.
`auto` selects CUDA when an available device is visible and otherwise selects
CPU. An explicit CPU run neither queries nor initializes CUDA:

```bash
python -m aerial_lls.test.runRegression \
  --level 3 --channel pusch --mode gentv \
  --device cpu --workers 1 --backend prepared \
  --workdir "$WORK_ROOT/cpu-level3"
```

CPU execution uses prepared eager tensor operations. CUDA graph execution is
GPU-only: `runRegression --backend graph` and every `--require-graph` request
fail on CPU. Because `run_perfsim` defaults to `--backend graph`, it converts a
non-required graph request to prepared eager execution when CPU is selected.
GPU-affinity options are ignored when `--device cpu` is selected.

For CUDA execution, unified and performance campaign commands accept worker
GPU affinity:

```text
--workers 4 --gpu-ids least-loaded
```

`--gpu-ids auto` selects up to `--workers` visible GPUs. When
`CUDA_VISIBLE_DEVICES` restricts visibility, use logical indexes in that view.

Direct channel and performance commands default to one long-lived worker
context per selected GPU. Unified `runRegression` defaults to two contexts per
GPU, pairing eight workers with four selected GPUs. Its
`--contexts-per-gpu N` option can override that admission density after
measuring the workload's resident and peak memory.

`--gpu-ids least-loaded` takes three pre-launch GPU-load samples and selects
visible GPUs with no more than 20% average utilization and at least 8 GiB free.
Eligible GPUs are ordered by lowest utilization and then highest free memory.
The selected IDs are printed and remain fixed for the campaign; if none qualify,
the command exits instead of assigning work to a busy GPU. Selection is a
snapshot, not a reservation against other processes starting later.

On shared systems, do not restrict visibility to a fixed GPU range. Use:

```bash
python -m aerial_lls.test.runRegression \
  --workers 4 --gpu-ids least-loaded [other options]
```

Explicit GPU lists and `CUDA_VISIBLE_DEVICES` remain available only when a
controlled reproduction requires a fixed device set.

Direct single-case commands use `--device`:

```bash
python -m aerial_lls.test.testCompGenTV_pusch \
  7202 --mode genTV --device cuda:4 [other options]
```

Or map one physical GPU to logical device zero:

```bash
CUDA_VISIBLE_DEVICES=4 \
python -m aerial_lls.test.testCompGenTV_pusch \
  7202 --mode genTV --device cuda:0 [other options]
```

## 4. Runtime policy and backends

The common numerical options are:

| Option | Values | Meaning |
|---|---|---|
| `--execution` | `exact`, `fast` | Exact compatibility or optimized algorithm path |
| `--precision` | `fp32`, `fp64` | Tensor precision |
| `--noise-backend` | `auto`, `threefry`, `torch` | Noise/RNG implementation |
| `--torch-threads` | positive integer | Torch CPU threads per worker |
| `--backend` | `original`, `prepared`, `graph`, `auto` | Numerical implementation |
| `--graph-scope` | `stage`, `slot` | Required graph capture boundary |
| `--graph-warmup` | nonnegative integer | Warm-up iterations before capture |
| `--plan-cache-mib` | positive integer | Per-runtime prepared-plan cache bound |
| `--require-graph` | flag | Fail if automatic/graph execution cannot use a graph |
| `--report-backend-decisions` | flag | Print each prepared-plan decision |

`runRegression` defaults to `fast/fp64/threefry` for every performance group,
including ordinary, BLER, and mMIMO. GenTV and compliance also resolve to FP64
and Threefry unless explicitly changed. Use `exact/fp64/threefry` when the
algorithm boundary itself must follow the strict compatibility lane.

Backend behavior:

- `original` runs the compatibility implementation.
- `prepared` resolves configuration, constants, workspaces, and plans once,
  then runs eager tensor operations.
- `graph` forces qualified CUDA graph execution and fails closed for an
  unsupported structural signature.
- `auto` uses a qualified graph when appropriate and otherwise selects the
  accepted non-graph path.

Graph executables are process-, device-, stream-, and pointer-local. They are
captured in memory and are not saved as files. Cache lifetime is owned by each
numerical plan. Most plans reuse a graph for a recurring structural signature;
stateful PUSCH mMIMO TX currently includes the frame-slot index and payload
pointers in its signature and retains one runner, so it can recapture once per
UE-slot. Graph diagnostics therefore report aggregate nested-plan captures and
replays, not one top-level graph per test case.

## 5. Unified `runRegression`

General form:

```bash
python -m aerial_lls.test.runRegression \
  --level 0|1|2|3 \
  --channel runsim|ssb|pdcch|pdsch|csirs|dlmix|prach|pucch|pusch|srs|ulmix|bfw|all \
  --mode gentv|compliance|performance|all \
  --performance-group normal|bler|mmimo|all \
  --workers N --contexts-per-gpu N \
  --gpu-ids LIST|auto|least-loaded \
  [runtime and output options]
```

Regression levels are:

- Level 0: Level-1 workload with `full` GenTV, compliance, and performance selectors.
- Level 1: `compact` GenTV, compliance, and performance selectors.
- Level 2: representative approximately 10% coverage.
- Level 3: quick representative approximately 1% coverage.

The earlier eight-worker, four-GPU campaigns passed at Levels 1–3: 2,726.7
seconds for Level 1, 314.9 seconds for Level 2, and 153.3 seconds for Level 3.
Level 0 has not been qualified by those runs.
Exact TV and performance comparisons are recorded in
[`runRegression_validation.md`](runRegression_validation.md).

Defaults:

| Option | Default |
|---|---|
| `--level` | `3` |
| `--channel` | `all` |
| `--mode` | `all` |
| `--performance-group` | `all` |
| `--workers` | `8` |
| `--native-threads` | `1` |
| `--contexts-per-gpu` | `2` |
| `--gpu-ids` | `least-loaded` |
| `--execution` | `fast` |
| precision/noise | `fp64` / `threefry` |
| `--torch-threads` | `1` |
| `--backend` | `original` |
| `--graph-scope` | `stage` |
| `--graph-warmup` | `3` |
| `--plan-cache-mib` | `1024` |
| slot-channel behavior | legacy per-slot compatibility |
| `--workdir` | aerial_lls project directory |

Together, the default worker and context density select four least-loaded
eligible GPUs and assign two worker processes to each GPU.

Repeat `--channel`/`--performance-group` or use comma-separated values.
Non-applicable stages are `SKIP` when `all` is selected. An explicitly
requested unsupported stage fails closed.

The command executes one `(mode, channel)` unit at a time in authored order.
Use the standalone `aerial_lls.test.genPerfPattern` command in Section 6 for
performance-pattern configuration and TV generation.
`gentv` and `compliance` are separate executions even under `--mode all`; they
do not share an in-memory numerical result. Cases within the active unit still
use all configured workers, and the worker/GPU pool persists across compatible
units. Each stage row measures from unit dispatch through Block-3 completion.

### 5.1 Slot-channel compatibility

For PUSCH and PUCCH performance, unified regression defaults to
`--legacy-slot-channel`. This reproduces MATLAB reference per-slot TDL/FIR and CFO
phase reset behavior. Select the physically continuous model explicitly with:

```text
--continuous-slot-channel
```

The `run_perfsim` workflow deliberately uses continuous channel state.

### 5.2 Complete Level-3 campaign

```bash
python -m aerial_lls.test.runRegression \
  --level 3 --channel all --mode all \
  --workers 4 --gpu-ids least-loaded \
  --execution fast --precision fp64 --noise-backend threefry \
  --backend original \
  --workdir $WORK_ROOT/level3 \
  --output $WORK_ROOT/level3/runRegression.log
```

### 5.3 One mode or performance group

```bash
# GenTV only.
python -m aerial_lls.test.runRegression \
  --level 1 --channel all --mode gentv \
  --workers 4 --gpu-ids least-loaded \
  --workdir $WORK_ROOT/level1-gentv

# PUSCH BLER only.
python -m aerial_lls.test.runRegression \
  --level 1 --channel pusch --mode performance \
  --performance-group bler \
  --workers 4 --gpu-ids least-loaded \
  --workdir $WORK_ROOT/level1-pusch-bler

# PUSCH and PDSCH mMIMO in forced graph mode.
python -m aerial_lls.test.runRegression \
  --level 1 --channel pusch,pdsch --mode performance \
  --performance-group mmimo \
  --workers 4 --gpu-ids least-loaded \
  --backend graph --require-graph \
  --workdir $WORK_ROOT/level1-mmimo-graph
```

## 6. Channel and simulation commands

### 6.1 GenTV

Case selectors accept one ID, whitespace/comma lists, inclusive ranges,
MATLAB-style ranges, or named selections such as `selected`, `compact`, and
`full`:

```text
7202
7201 7202 7203
7201,7202,7203
7201-7205
7201:7205
7201:2:7205
selected
full
```

Generate TC7202:

```bash
python -m aerial_lls.test.testCompGenTV_pusch \
  7202 --mode genTV --workers 1 --device cuda:4 \
  --execution exact --precision fp64 --noise-backend threefry \
  --output-root $WORK_ROOT/pusch-7202 \
  --output $WORK_ROOT/pusch-7202/gentv.log
```

For example, run the complete SSB GenTV catalog with:

```bash
python -m aerial_lls.test.testCompGenTV_ssb \
  full --mode genTV --workers 4 --gpu-ids 4,5,6,7 \
  --output-root $WORK_ROOT/ssb-gentv
```

The same command shape applies to `pdcch`, `pdsch`, `csirs`, `prach`, `pucch`,
and `srs` after changing the module name and output directory.

BFW cases that consume an SRS/ULMIX estimate require a dependency directory or
explicit dependency expansion:

```bash
python -m aerial_lls.test.testCompGenTV_bfw \
  9469 --mode genTV --device cuda:4 \
  --dependency-tv-dir /path/to/dependency/GPU_test_input \
  --output-root $WORK_ROOT/bfw-9469
```

Unified all-channel GenTV runs generate/reuse missing BFW dependencies in
channel order. BFW has no independent compliance or performance suite; its
minimum-SINR oracle is part of GenTV acceptance.

### 6.2 Compliance

Run live MATLAB compliance:

```bash
python -m aerial_lls.test.testCompGenTV_pusch \
  7202 --mode testCompliance --compliance-backend matlab \
  --workers 1 --device cuda:4 \
  --execution exact --precision fp64 --noise-backend threefry \
  --output $WORK_ROOT/pusch-7202-compliance.log
```

Prepare the separate MATLAB Engine environment as described in Section 1.
Each compliance worker owns and reuses one Engine session.
`--compliance-backend none` performs execution/detection only.
For small CPU compliance campaigns, start with `--workers 1` and measure
before increasing the count. More workers start more Engine processes and can
increase memory pressure and elapsed time.

### 6.3 Channel performance

```bash
python -m aerial_lls.test.testPerformance_pusch \
  7001 --mode 0 --frames 10 --snr-offset=-1:1:1 \
  --workers 1 --device cuda:4 \
  --execution fast --precision fp64 --noise-backend threefry \
  --output $WORK_ROOT/pusch-7001.log
```

SNR vectors accept `0`, comma/space lists, or MATLAB-style
`start:step:stop`. Margin mode requires multiple SNR points including zero:

```text
--snr-offset=-0.5,0,0.5 --snr-db-margin 0.1
```

The other channel performance runners use the same runtime-policy options:

```bash
python -m aerial_lls.test.testPerformance_prach \
  5001 --frames 10 --snr-offset 0 --false-detection 0 \
  --workers 1 --device cuda:4 \
  --execution fast --precision fp64 --noise-backend threefry

python -m aerial_lls.test.testPerformance_pucch \
  6211 --format 2 --mode 4 --frames 10 --snr-offset=0 \
  --workers 1 --device cuda:4 \
  --execution fast --precision fp64 --noise-backend threefry

python -m aerial_lls.test.testPerformance_srs \
  8001 --frames 10 --snr-offset=0 \
  --workers 1 --device cuda:4 \
  --execution fast --precision fp64 --noise-backend threefry

python -m aerial_lls.test.testPerformance_pdsch \
  3702 --frames 10 --snr-offset=0 \
  --workers 1 --device cuda:4 \
  --execution fast --precision fp64 --noise-backend threefry
```

For PRACH, `--false-detection 0` selects missed detection and `1` selects false
detection. PUCCH cases must belong to the selected format and mode table.

### 6.4 RUNSIM, mixed channels, and performance patterns

Run one YAML:

```bash
python -m aerial_lls.test.runSim \
  /path/to/config.yaml --tv-name example \
  --workdir $WORK_ROOT/runsim-one \
  --device cuda:4 --execution exact --precision fp64 \
  --noise-backend threefry \
  --output $WORK_ROOT/runsim-one.log
```

Run a multi-slot schedule; referenced paths resolve relative to the schedule:

```bash
python -m aerial_lls.test.runSim_multiSlot \
  /path/to/cfg_list.yaml --tv-name schedule \
  --workdir $WORK_ROOT/runsim-multislot \
  --device cuda:4 --execution exact --precision fp64 \
  --noise-backend threefry \
  --output $WORK_ROOT/runsim-multislot.log
```

ULMIX and DLMIX support configuration generation independently of numerical TV
execution:

```bash
python -m aerial_lls.test.testCompGenTV_ulmix \
  504 703 21925 --mode genCfg \
  --output-root $WORK_ROOT/ulmix-configs

python -m aerial_lls.test.testCompGenTV_dlmix \
  100 480 7520 --mode genCfg \
  --output-root $WORK_ROOT/dlmix-configs
```

Every direct `testCompGenTV_*` entry point accepts the same persistent-worker
GPU-affinity options. For example, this runs four DLMIX cases concurrently,
with one stable CUDA context on each listed GPU:

```bash
python -m aerial_lls.test.testCompGenTV_dlmix \
  100 101 102 103 --mode genTV --workers 4 \
  --gpu-ids 4,5,6,7 \
  --output-root $WORK_ROOT/dlmix-multigpu \
  --output $WORK_ROOT/dlmix-multigpu.log
```

Use `--contexts-per-gpu N` only when intentionally admitting more than one
worker context per GPU. Without `--gpu-ids`, the direct commands retain their
single-device default (`cuda:0`, or the explicit `--device`).

The direct DLMIX and ULMIX entry points also accept MATLAB's aggregate
`compact` selector. They build the selection and FAPI-only classification from
the live PERF-pattern registry rather than generated catalogs:

```bash
python -m aerial_lls.test.testCompGenTV_dlmix \
  compact --mode genTV --workers 4 \
  --gpu-ids 4,5,6,7 \
  --output-root $WORK_ROOT/dlmix-compact \
  --output $WORK_ROOT/dlmix-compact.log
```

```bash
python -m aerial_lls.test.testCompGenTV_ulmix \
  compact --mode genTV --workers 4 \
  --gpu-ids 4,5,6,7 \
  --output-root $WORK_ROOT/ulmix-compact \
  --output $WORK_ROOT/ulmix-compact.log
```

This likewise binds one persistent worker to each listed GPU.

`genPerfPattern` resolves and executes all registered patterns directly from
the live registry:

```bash
python -m aerial_lls.test.genPerfPattern \
  full --mode genCfg --channel allChannels \
  --workdir $WORK_ROOT/perf-pattern-configs \
  --output $WORK_ROOT/perf-pattern-configs.log

python -m aerial_lls.test.genPerfPattern \
  103 --mode genTV --channel dlmix --channel ulmix \
  --workers 4 --gpu-ids least-loaded \
  --workdir $WORK_ROOT/perf-pattern-103 \
  --output $WORK_ROOT/perf-pattern-103.log
```

## 7. Validate artifacts and performance reports

Exact GenTV comparison:

```bash
python -m aerial_lls.test.validate_runregression \
  --mode gentv --fidelity exact \
  --reference /path/to/reference/GPU_test_input \
  --candidate $WORK_ROOT/level1-gentv/GPU_test_input \
  --workers 4 \
  --acceptance-level 1 \
  --output $WORK_ROOT/gentv-validation.csv \
  --markdown-output $WORK_ROOT/gentv-validation.md
```

`--acceptance-level 1` additionally fails closed against the packaged complete
Level-1 inventory. Omit it for Level 2, Level 3, or focused subsets.

Performance report comparison accepts two report files or two directories:

```bash
python -m aerial_lls.test.validate_runregression \
  --mode performance --fidelity exact \
  --reference /path/to/reference/performance \
  --candidate /path/to/candidate/performance \
  --output $WORK_ROOT/performance-validation.csv \
  --markdown-output $WORK_ROOT/performance-validation.md
```

## 8. Performance simulation

`run_perfsim` defaults to four process workers, one Torch/native numerical
thread per worker, and one worker context on each of four least-loaded
eligible GPUs. Its numerical defaults are fast execution, FP32, Torch noise,
and the CUDA graph backend.

Run one of the predefined performance levels:

```bash
python -m aerial_lls.test.run_perfsim --level 0 --workers 4
python -m aerial_lls.test.run_perfsim --level 1 --workers 4
python -m aerial_lls.test.run_perfsim --level 2 --workers 4
```

Level 0 runs all 23 campaigns in [Table 2](run_perfsim_validation.md#2-result-summary).
Level 1 runs Sections 4 and 7 plus the MMSE campaigns in 5.1 and 6.1–6.4
(seven campaigns). Level 2 runs only Sections 4 and 7. These levels require
CUDA graph execution. The default `--gpu-ids least-loaded` selects up to four
GPUs for four workers; pass `--gpu-ids 2,3,4,5` to choose devices explicitly.
Each level writes campaign logs and JSON results under
an automatically created temporary directory by default. Set `--level-output-dir DIR` to change
the directory. The final console summary is also saved as `level_summary.log`.
Use `--dry-run` to list the campaigns without running them. Omitting `--level`
keeps the default Group 1 required campaign.

The current group scopes are:

| Group | Scope | Catalog |
|---:|---|---|
| 1 | 3GPP gNB conformance test | 37 Release-16 tasks at 100 MHz, numerology mu = 1, and 4T4R across PUSCH, PUCCH, and PRACH |
| 2 | 64TR mMIMO PDSCH and PUSCH | 28 CDLA30-10 Mode-7 cases: 12 PUSCH and 16 PDSCH, spanning known/estimated channel knowledge and `srsSlotUpdate = 1` or `20` |
| 3 | 4TR PUSCH | Eight Mode-10 UL-measurement cases, TC7911-TC7918, covering AWGN, TDLA, TDLB, and TDLC with one or two layers |
| 4 | 1TR AWGN PUSCH | 34 Mode-11 BLER cases, TC7950-TC7983. TC7950-TC7977 use table 1, MCS 0-27, and 273 PRBs; pi/2-BPSK DFT-s-OFDM TC7978-TC7983 use table 5, MCS 0-5, and 24 PRBs. |

Run Group 1 at the authored required-SNR points:

```bash
python -m aerial_lls.test.run_perfsim \
  --test-group 1 --campaign required --require-graph \
  --workers 4 --gpu-ids least-loaded \
  --output $WORK_ROOT/group1-required.log
```

Use `--backend original`, `prepared`, or `auto` to override the `graph`
default. The runner defaults to `--execution fast`, `--precision fp32`, and
`--noise-backend torch`. Specify these options only when overriding the
default numerical policy for a controlled comparison.

Use the margin-regression campaign to run the required point plus the two fixed
0.25 dB-adjacent regression points around the characterized margin and produce
structured and Markdown reports:

```bash
python -m aerial_lls.test.run_perfsim \
  --test-group 1 --campaign margin-regression \
  --output $WORK_ROOT/group1-margin.log \
  --result-json $WORK_ROOT/group1-margin.json \
  --update-doc $WORK_ROOT/group1-margin.md
```

The campaign extends a stale bracket on the same grid until it finds adjacent
pass/fail points or reaches `--snr-margin-limit`.

To continue a completed required-SNR log with a per-case adaptive search, use
the same Group/channel/case/frame selection as the baseline:

```bash
python -m aerial_lls.test.run_perfsim \
  --test-group 1 --campaign adaptive-margin \
  --snr-margin-from-log $WORK_ROOT/group1-required.log \
  --workers 4 --gpu-ids least-loaded \
  --backend graph --require-graph \
  --output $WORK_ROOT/group1-adaptive-margin.log
```

Adaptive search brackets at 1 dB by default and refines to adjacent 0.25 dB
pass/fail points. Control these with `--snr-margin-coarse-step`,
`--snr-margin-step`, and `--snr-margin-limit`. Unlike fixed
`margin-regression`, adaptive search covers every selected family;
`--skip-margin-family` applies only to fixed margin points. `--result-json` and
`--update-doc` are structured outputs of `margin-regression`; required,
fixed-offset, and adaptive campaigns record their complete text through
`--output`.

Group 1 uses continuous channel state. Use `--case`, `--frames`, and
repeatable `--family-frames ID=N` to narrow or override the campaign.

Run the focused estimated-channel, 20-slot SRS-update subset at its authored
SNRs. The campaign fixes every point at five frames:

```bash
python -m aerial_lls.test.run_perfsim \
  --test-group 2 --campaign required-snr \
  --workers 4 --gpu-ids least-loaded \
  --execution fast --precision fp32 --noise-backend torch \
  --backend graph --require-graph \
  --output $WORK_ROOT/group2-required.log
```

The required selector contains PUSCH cases 7704, 7720, and 7736 and PDSCH
cases 3704, 3720, 3736, and 3752. All seven use `srsSlotUpdate = 20` and
estimated channel knowledge. The runtime policy is graph/fast/FP32/Torch.
Their SNRs are the lowest passing 0.25 dB endpoints from the all-case MCS-10
worst-UE search and are synchronized across MATLAB and aerial_lls. The
broader `snr-search`, `mcs-search`, and `post-snr` campaigns continue to use
all 28 Group 2 cases unless `--case` narrows them.

Search the strict worst-UE MCS-10 required-SNR boundary for all 28 cases:

```bash
python -m aerial_lls.test.run_perfsim \
  --test-group 2 --campaign snr-search \
  --snr-search-mcs 10 --snr-search-tber-reduction worst-ue \
  --workers 4 --gpu-ids least-loaded \
  --execution fast --precision fp32 --noise-backend torch \
  --backend graph --require-graph \
  --output $WORK_ROOT/group2-snr-search.log \
  --result-json $WORK_ROOT/group2-snr-search.json
```

The search starts at each authored SNR, brackets in 2 dB steps, and refines by
1, 0.5, and 0.25 dB. A boundary passes only when the selected reduction is
strictly below 0.3; the default reduction is `worst-ue`. Use
`--snr-search-tber-reduction mean-ue` only for a deliberate mean-UE study. The
latest MCS-10 run found a bounded adjacent fail/pass pair for all 28 cases.
Case-level values and runtimes are in the
[run_perfsim validation report](run_perfsim_validation.md#5-group-2-64tr-mmimo-pdsch-and-pusch).

Search the 28 Group 2 cases for the highest MCS-table-2 index at each
SNR in `-6:6:30` dB:

```bash
python -m aerial_lls.test.run_perfsim \
  --test-group 2 --campaign mcs-search \
  --workers 4 --gpu-ids least-loaded \
  --execution fast --precision fp32 --noise-backend torch \
  --backend graph --require-graph \
  --output $WORK_ROOT/group2-mcs-search.log \
  --result-json $WORK_ROOT/group2-mcs-search.json
```

Group 2 now searches each physical UE independently. One-frame screening uses
a binary search over MCS 0-27, beginning at the midpoint, MCS 13. Five-frame
confirmation then checks each UE's screened boundary and the adjacent upper
MCS. A UE qualifies only with strict TBER `< 0.3`; aggregate TBER cannot conceal
a failing UE. Simulations are shared when UEs request the same MCS probe. Each
case is printed as soon as its worker completes. Its completion block lists
every attempted SNR/MCS pair with every UE's TBER, equation-based post-equalizer
SNR, and DMRS-EVM-based post-equalizer SNR. The EVM metric uses occupied DMRS
subcarriers on DMRS symbols only and aggregates reference/error energy before
converting to dB. The final summary has one row per UE; JSON schema v3 records
`selected_mcs_per_user` and `confirmations_per_user`. Add
`--mcs-scope ue-group` to search for one common MCS applied to all UEs. The
group MCS passes only when every UE has strict TBER `< 0.3`.

Pass comma-separated values to `--mcs-snr-db` to replace the default grid with
selected absolute SNR points. For example, run TC3736 at 0 and 6 dB:

```bash
python -m aerial_lls.test.run_perfsim \
  --test-group 2 --campaign mcs-search \
  --case 3736 --mcs-snr-db 0,6 \
  --workers 1 --gpu-ids 4 \
  --backend graph --require-graph \
  --output $WORK_ROOT/group2-tc3736-snr6.log \
  --result-json $WORK_ROOT/group2-tc3736-snr6.json
```

The option also accepts whitespace-separated values or repeated occurrences,
but one comma-separated argument is the preferred command form.

Run the fixed-MCS Group-2 post-SNR diagnostic for every case, or narrow it to
selected cases and SNR points:

```bash
python -m aerial_lls.test.run_perfsim \
  --test-group 2 --campaign post-snr \
  --case 7703,7704 --mcs-snr-db 0,6 --frames 1 \
  --workers 2 --gpu-ids least-loaded \
  --execution fast --precision fp32 --noise-backend torch \
  --backend graph --require-graph \
  --output $WORK_ROOT/group2-post-snr.log \
  --result-json $WORK_ROOT/group2-post-snr.json
```

With no `--case`, `--mcs-snr-db`, or `--frames` override, the campaign runs all
28 Group-2 cases at table-2 MCS 0, SNR `-6:6:30` dB, and two frames. It reports
UE-mean equation-, DMRS-EVM-, and data-EVM-based post-EQ SNR and retains every
per-UE metric in JSON.

Qualify the characterized PUSCH Mode-10 table-2 MCS 0, 3, 6, 9, 12, 15, 18,
21, 24, and 27 boundaries:

```bash
python -m aerial_lls.test.run_perfsim \
  --test-group 3 --campaign required-snr \
  --workers 4 --gpu-ids least-loaded \
  --execution fast --precision fp32 --noise-backend torch \
  --backend graph --require-graph \
  --output $WORK_ROOT/group3-required.log \
  --result-json $WORK_ROOT/group3-required.json
```

This forced-graph campaign runs five frames at each characterized passing SNR
and at the adjacent `SNR - 0.25 dB` point. PASS requires strict TBER `< 0.3`
at the first point and TBER `>= 0.3` at the second. MCS 0, 3, 6, 9, 12,
15, 18, and 21 run for TC7911-TC7918; MCS 24 runs for TC7911-TC7916; MCS 27
runs for TC7911, TC7912, TC7914, TC7915, and TC7916. That gives 75 boundaries
and 150 numerical points total. The latest run passed 75/75 boundaries in
304.133 seconds without graph fallback. No MCS-27 boundary was found for
TC7913 through 72 dB or for TC7917 and TC7918 through 70 dB, so those three
boundaries are omitted. The numerical policy and frame count are fixed.

Run the complete PUSCH Mode-10 estimation-error campaign in eager and forced
graph mode. Group 3 defaults to the seven-point absolute SNR range `-6:6:30`
dB and 2 frames per case/SNR point. Mode 10 disables auto-HARQ and runs one
transmission per slot so retransmissions do not alter the measurement campaign:

```bash
python -m aerial_lls.test.run_perfsim \
  --test-group 3 --campaign estimation-error \
  --workers 4 --gpu-ids least-loaded \
  --execution fast --precision fp32 --noise-backend torch \
  --backend original \
  --output $WORK_ROOT/group3-eager.log

python -m aerial_lls.test.run_perfsim \
  --test-group 3 --campaign estimation-error \
  --workers 4 --gpu-ids least-loaded \
  --execution fast --precision fp32 --noise-backend torch \
  --backend graph --require-graph \
  --output $WORK_ROOT/group3-estimation.log
```

Use `--frames N` to override the 2-frame default. Group 3 uses the DMRS
LS/delay-spread/MMSE estimator by default. To compare RKHS on
the same Mode-10 estimation-error cases, add
`--pusch-channel-estimator rkhs` to either command. This is a run-scoped
receiver override; it does not change the authored cases or the MMSE results
reported in the validation document. Start with `--backend original` when
qualifying RKHS before requiring graph capture. The Group 3 result table
reports the propagation channel type (AWGN or the configured fading profile),
SNR, `cfo_err`, `timing_err`, measured pre-equalization SINR (`snr_meas`),
`sinr_err`, measured post-equalization SINR (`post_eq_snr_meas`),
`post_eq_snr_err`, and `chest_err` (channel-estimation NMSE) directly; the
family summary reports the aggregate catalog PASS/FAIL verdict.
The latest forced-graph campaign passed all 56 TC/SNR points.

Measure pre-EQ SNR plus equation-, DMRS-EVM-, and data-EVM-based post-EQ SNR
at table-2 MCS 0 for both estimated and TC7992-style perfect channel knowledge:

```bash
python -m aerial_lls.test.run_perfsim \
  --test-group 3 --campaign post-sinr \
  --workers 4 --gpu-ids least-loaded \
  --execution fast --precision fp32 --noise-backend torch \
  --backend graph --require-graph \
  --output $WORK_ROOT/group3-post-sinr.log \
  --result-json $WORK_ROOT/group3-post-sinr.json
```

The default selection is TC7911-TC7918, SNR `-6:6:30` dB, and 2 frames per
point. `--case`, `--mcs-snr-db 0,6`, and `--frames` override those three
dimensions exactly as for Group 2 `post-snr`. A completed case immediately
writes and flushes its estimated and perfect result rows instead of waiting
for all selected cases to finish.

Use `--campaign fixed-offset --snr-offset DB` to replace the default Group 3
range with one offset from each case's authored SNR.

Find the highest MCS-table-2 index with strict TBER `< 0.3` at each Group 3
SNR point:

```bash
python -m aerial_lls.test.run_perfsim \
  --test-group 3 --campaign mcs-search \
  --workers 4 --gpu-ids least-loaded \
  --execution fast --precision fp32 --noise-backend torch \
  --backend graph --require-graph \
  --output $WORK_ROOT/group3-mcs-search.log \
  --result-json $WORK_ROOT/group3-mcs-search.json
```

The search processes SNR in ascending order and uses the preceding confirmed
MCS as the next point's lower bound. It screens with 1 frame using steps
`+8`, `±4`, `±2`, and `±1`, then confirms the selected MCS and its upper
boundary with 5 frames. This campaign fixes the numerical policy to
fast/FP32/Torch, the SNR grid to `-6:6:30` dB, and the search/confirmation
frame counts; `--frames`, `--family-frames`, and `--snr-offset` therefore do
not apply. The JSON output records every screening and confirmation trial in
addition to the selected MCS and confirmed TBER.

Repeat the same search with perfect known channels by applying the TC7992
genie-channel/equalizer receiver profile to every Group 3 case:

```bash
python -m aerial_lls.test.run_perfsim \
  --test-group 3 --campaign mcs-search --perfect-channel \
  --workers 4 --gpu-ids least-loaded \
  --execution fast --precision fp32 --noise-backend torch \
  --backend graph --require-graph \
  --output $WORK_ROOT/group3-mcs-search-perfect.log \
  --result-json $WORK_ROOT/group3-mcs-search-perfect.json
```

`--perfect-channel` enables the genie channel matrix, uses that channel for
equalization, selects `TdiMode=2`, and disables CFO correction exactly as in
PUSCH performance TC7992. It preserves each Group 3 case's channel profile,
antenna/layer configuration, allocation, RNG state, and disabled-HARQ policy.
The latest estimated and perfect searches validated all 112 TC/SNR
boundaries; perfect-channel knowledge removed the three estimated-mode
no-selection outcomes at -6 dB.

Run the complete Mode-11 AWGN two-point boundary qualification:

```bash
python -m aerial_lls.test.run_perfsim \
  --test-group 4 --campaign required-snr \
  --workers 4 --gpu-ids least-loaded \
  --execution fast --precision fp32 --noise-backend torch \
  --backend graph --require-graph \
  --output $WORK_ROOT/group4-required.log
```

Group 4 uses the authored Mode-11 catalog—273 PRBs for TC7950-TC7977 and
24 PRBs for TC7978-TC7983—and 10 frames per point. The
required campaign passes only when the authored SNR has strict TBER `< 0.3`
and the authored SNR minus 0.25 dB has TBER `>= 0.3`. Use `--campaign
snr-search` to re-characterize a stale boundary with 1 dB coarse bracketing
and 0.25 dB refinement. Graph execution is mandatory for the search.

Runtime output distinguishes numerical and end-to-end measurements. Each case
retains its numerical runtime. Families execute sequentially, and each family
row reports a directly measured wall time that includes its numerical work,
accepted-result observation, and reporting. Channel totals accumulate their
families, while the final elapsed line includes command setup and teardown.
Adaptive and fixed margin campaigns also finish every search wave for one
family before starting the next family.

## 9. Help

The live parser is authoritative:

```bash
python -m aerial_lls.test.runRegression --help
python -m aerial_lls.test.validate_runregression --help
python -m aerial_lls.test.run_perfsim --help
python -m aerial_lls.test.testCompGenTV_pusch --help
python -m aerial_lls.test.testPerformance_pusch --help
python -m aerial_lls.test.genPerfPattern --help
python -m aerial_lls.test.runSim --help
python -m aerial_lls.test.runSim_multiSlot --help
```

See [`lls_user_api.md`](lls_user_api.md) for programmatic APIs,
[`runRegression_validation.md`](runRegression_validation.md)
for the latest aerial_lls and MATLAB `runRegression` validation, and
[`run_perfsim_validation.md`](run_perfsim_validation.md)
for current Group-1, Group-2, Group-3, and Group-4 performance results.
For custom ML channel-estimation and beamforming TV generation, use the
[channel-estimation interface](channel_estimation_interface.md) and
[BFW interface](bfw_interface.md), respectively. The predefined GenTV commands
use their catalog algorithms unless a custom callback is supplied through
those Python interfaces.
