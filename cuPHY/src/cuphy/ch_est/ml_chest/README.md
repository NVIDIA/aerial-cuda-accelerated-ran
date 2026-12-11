# ML-based ChEst Channel-Estimation Integration

This directory contains the cuPHY integration for ML-based PUSCH channel estimation.
The one-symbol model contract, runtime shim, embedded weights, and compute core
live separately in `cuPHY/src/cuphy/ml_chest/`, alongside `ml_bfw/`.

ML-based ChEst is selected per PUSCH pipeline through a channel-estimator factory YAML.
The checked-in deployment configuration is `cuPHY/config/ml_chest_config.yaml`. Without a
factory YAML, PUSCH uses the classical estimator.

## Pipeline Flow

ML-based ChEst replaces stage 2 of multistage MMSE channel estimation:

1. Existing cuPHY kernels produce LS estimates at DMRS pilot positions.
2. `MlBasedBatchAssembler` validates UE groups, routes eligible groups to ML,
   creates one descriptor per (layer, DMRS occasion), and selects the first plan
   whose effective routing ceiling covers the allocation.
3. `MlBasedWrapper` gathers FP32 LS data, places each sample near the plan's center
   at a whole-PRB pilot-row boundary with edge-pair replication for CDM or
   single-edge replication for FDM/SIMO, normalizes it, and converts it
   directly into the native FP16 model layout. The current model requests RMS
   normalization over the whole padded window, including repeated edge rows.
4. The single runtime executes the selected fixed-shape plans. Weights are
   shared, while every plan has independent activation buffers and worklists.
   Model kernels use per-plan entry flags to skip wholly inactive work groups.
5. `MlBasedWrapper` reads the same PRB-aligned sample span, converts native FP16 model
   outputs to FP32 in registers, interpolates, de-normalizes, and scatters into
   `tInfoHEst`.

For `nsc = PRBs * 6` real pilot rows and native plan extent `F`, both wrappers use
`sampleStart = ((F - nsc) / 12) * 6`. This rounds the centered offset down to a
whole-PRB pilot-row boundary, preserving the even/odd CDM pilot phase. Wrapper-in
repeats the first/last pair of pilot rows for CDM, preserving their alternating
phase throughout the padding. FDM and single-layer samples retain first/last-row replication;
wrapper-out crops from the same offset. Normalization edge weights and key-mask
boundaries use that offset too. For
example, 16 PRBs occupy rows 48 through 143 of a 192-row window (bucket plan 0), with 48
replicated rows on each side; a band that fills its window (32 PRBs in 192 rows) starts at
row 0, and its key mask covers rows 1 through 190. A 49-PRB band in 384 rows starts
at row 42, with 42 replicated rows on the left and 48 on the right. A 273-PRB band
in 1664 rows starts at row 12, with 12 replicated rows on the left and 14 on the right.
Padded-window normalization counts both edge-pair rows equally for CDM (six extra
copies of each left row and seven of each right row in this example); FDM/SIMO
still assigns all copies to the single edge row. Deployment weights and PyTorch
preprocessing must agree with this type-aware padding policy. The current model writes only the real sample's output band,
so wrapper-out clamps its interpolation stencil at the band ends. Padding is
selected from each descriptor's group-derived multiplexing mode; there is no
YAML padding switch or model one-hot channel. Exact-fill windows have no padding
and are unchanged.

Early HARQ also uses ML for admitted groups.
The assembler compacts only occasion-zero descriptors into each early plan;
the wrappers never read later LS planes or write their channel estimates.
Early graph execution forks into four ML branches and joins before early
equalization. Stream mode launches the pre-instantiated first-occasion slot
executable of the non-empty early plans, whose branches join inside the graph. Both modes
retain MMSE-before-ML ordering on mixed slots and MMSE-only routing when no
group is admitted. Full-slot processing subsequently estimates every occasion,
including occasion zero, using the existing full-slot route.

Early and full-slot graphs share the same model instance, plan buffers, weights,
and normalization storage. Existing PUSCH phase ordering must serialize them;
they must not execute concurrently on the same estimator. First-occasion graph
clones are created during initialization, with no additional per-slot capture,
allocation or host synchronization. Full-slot admission still counts
layers times DMRS occasions.

Front-loaded-DMRS processing remains MMSE.

Full-slot fallback is automatic. Valid groups outside the ML envelope (1-2
layers, four Rx antennas, Type-1 single-symbol DMRS with at most two estimation
occasions, FP32 LS/HEst and no DFT-s-OFDM or per-PRG estimation) use conventional
multistage MMSE. Capacity admission follows input order and never splits a
group's layers; later smaller groups can still fit. Invalid metadata and inputs
without a supported conventional kernel remain errors. Type-2 DMRS has no
conventional kernel in this path and is not eligible for fallback.
Waveform routing uses the group's `enableTfPrcd`: merely enabling pipeline
support for DFT-s-OFDM does not exclude CP-OFDM groups from ML.

When any group needs fallback, conventional stage 2 runs for all groups before
ML overwrites only its admitted groups. Every ML graph branch depends on all
MMSE nodes; the equalizer joins all four ML branches. MMSE nodes are disabled on
all-ML slots and when the parent disables channel estimation. Stream mode uses
the same write order before launching its slot executable. All-MMSE slots
publish empty ML staging and disable every plan branch's kernel nodes, so no
model kernels execute. The CE2 fork/join remains intact and the configured outer
PUSCH DGL launch policy is unchanged. This adds MMSE work on
mixed slots, so their latency must be measured separately from all-ML traffic.
Conventional fallback kernels are resolved and included in a never-launched
executable graph during initialization to prepare code and stack resources.
That executable stays alive with the estimator. No fallback-specific graph
capture or allocation is added to slot processing. When channel estimation is
disabled, the ML branches' kernel nodes are disabled, which keeps the topology and
prevents ML branches from writing estimates even if the previous slot's staging
remains active. Disabled nodes, including those of nested child graphs, retain
their dependencies.

Fallback detects contract/capacity mismatches, not statistical distribution
shifts in SNR, Doppler or channel delay. Rate-limited reason logs include the
group, cell/slot, actual input, limits and admission counts. Per-reason cumulative
counters retain suppressed decisions, while routing summaries distinguish ML
admission from MMSE routing with `ml_admitted_groups`/`ml_admitted_samples` and
`mmse_routed_groups`/`mmse_routed_samples`. All routing logs carry
`scope=full_slot_admission`: these counts describe setup decisions, not executed
inference. Front-loaded-only processing uses conventional sub-slot CE2 and can
omit full-slot ML execution even for admitted groups. A group can contribute to
several reason counters. Missing factory settings select the configured
conventional estimator at startup; that is not an ML fallback.
Routing log sites are registered during initialization without emitting synthetic
messages. Producer threads must use the SDK's normal logging-thread initialization
to preallocate their queues before slot processing. The pinned fmtlog serializer
copies string-view arguments into those queues.

The runtime library is loaded with `dlopen`. Enabling the runtime build does
not add it as a `cuphy` link dependency.

## Contract v5

`cuPHY/src/cuphy/ml_chest/ml_chest_model.h` defines the one-symbol contract v5. Important
properties are:

- One library contains one model with four compile-time PRB plans (32/64/128/273,
  native frequency extents 192/384/768/1664, each plan routed up to its physical
  ceiling). Aerial
  selects `batch_capacity` from the deployment envelope before model load;
  it is an allocation and graph-execution capacity, not a learned limit.
  The current integration fixes it at `kMlBasedMaxSamples = 32` in
  `ml_chest_slot_staging.hpp`, aliased by `MlBasedBatchAssembler::kMaxSamples`.
  The YAML `max_batch_size` must match; raise the constant and YAML together
  for a larger integration envelope. The model's separate capacity check is
  `ra_g4_available` in `../../ml_chest/model/third_party/chain/plan_chain.h`,
  based on G4 item encoding rather than a fixed 64-entry or SM-count limit; allocations also
  require sufficient device memory.
- Model I/O is native FP16 device memory owned by the model. Each plan exposes
  fixed, non-aliasing input, output, and entry-flag pointers. Internal ML-based ChEst
  sample descriptors do not cross the model ABI.
- Input and output are `[B][F][8]`, with planar real/imaginary channels for four
  receive antennas. There is no model multiplexing one-hot input; CDM/FDM
  metadata stays in the integration descriptors and selects wrapper-side padding
  per layer: edge-pair replication for CDM, single-edge replication for FDM/SIMO.
  This metadata does not cross the model ABI.
- One sample is one layer at one DMRS occasion. A two-layer group with two
  occasions occupies four entries. `mlbasedModelInfo.n_syms` must be one.
- The YAML `file` entry identifies the single runtime library.
- Each UE group and all of its layers belong to the first plan whose effective
  routing ceiling covers its allocation. Physical plan ceilings and routing
  ceilings are separate compile-time settings.
- Both modes execute the same captured plan branches. Stream mode launches the
  pre-instantiated slot executable of the phase and of the slot's non-empty plan
  mask on the caller stream: one sibling branch per active plan after
  caller-stream LS and fallback MMSE, joined inside the graph before downstream
  caller-stream work. A single-plan slot with one or two samples runs the chain
  at that batch, other slots at full capacity with entry flags. Graph mode contains
  the four sibling plan branches at full capacity after LS estimation and joins
  them before downstream processing; empty plans remain structurally present with
  their kernel nodes disabled. For each plan, active entries occupy `[0, count)` and the remaining
  flags are zero. Wrappers skip unused entries; model entry guards skip wholly
  inactive work groups, and the G4 worklist excludes inactive bands. Packed work
  groups that contain both active and inactive entries can still share computation.
  Fixed graph grids retain launch, flag-check and planning overhead even when a
  plan has no active entries. Inactive output rows are unspecified and are never
  scattered to `tInfoHEst`.

### Slot-path fences and the CUDA determinism policy

The slot path calls only APIs that the CUDA determinism policy
(`docs/internal/cuda-determinism-guidelines/doc-cache.md`, section 3.1) allows in
the critical phase. All graph construction, capture, instantiation, upload,
event creation and warmup happen during initialization.

| Mode | Per-slot CUDA calls of ML-based ChEst |
| --- | --- |
| Stream, `setup()` | `cuEventQuery` (previous slot executable complete, staging-ring reuse), `cuGraphLaunch` (staging upload) |
| Stream, `run()` | `cuGraphLaunch` (slot executable selected by the plan mask and, for one plan, its batch bucket) |
| Graph, `setup()` | as stream mode |
| Graph, node status | `cuGraphNodeSetEnabled` (only plans whose state changed); the parent PUSCH graph launch is unchanged |

- Staging indirection: every slot's pre-instantiated upload graph copies its
  host ring entry into one fixed device staging block. Wrapper kernels read that
  block, so their captured parameters never change and no node parameter
  refresh or child-graph swap is needed. The upload is ordered on the setup
  stream before the slot's ML consumers, which must be stream-ordered after it,
  as for other PUSCH dynamic descriptors.
- Stream-mode plan selection: initialization builds one slot executable per
  phase and non-empty plan mask (15 per phase) and selects it at launch, so empty
  plans are absent from the launched graph; disabled nodes still cost device
  scheduling time. A single-plan slot with one or two samples runs one of two
  further executables per plan and phase captured with the chain batch at one or
  two samples, the geometry of a direct launch with the true batch; larger
  buckets showed no gain. In all, 2 x (15 + 4 x 2) = 46 executables are
  instantiated, warmed once and
  uploaded at initialization (uploaded executables that were never launched
  slowed graph-mode replays by 2-4 us). Outputs are bit-identical to direct
  launches. compute-sanitizer racecheck holds about 2.5 GB of host memory per
  launched executable.
- Graph-mode plan enablement: a plan without samples has the kernel nodes of its
  branch disabled with `cuGraphNodeSetEnabled`, recursively inside the embedded
  child graph; the fork/join topology and all dependencies stay intact. Calls are
  made only when a plan's state changes. Batch buckets showed no measurable
  gain there and are not used. CUDA conditional nodes are not used: a child graph
  cannot contain a conditional node, and device-launch instantiation rejects
  conditional bodies with these branches on the supported driver.
- Fences: each stream-mode slot executable joins its branches in a final
  event-record node. `setup()` queries that event and rejects a pending invocation;
  no `cuEventRecord`, `cuStreamWaitEvent` or per-plan stream exists. Early-HARQ
  and full-slot stream invocations can be queued on the same caller stream; stream
  order serializes their shared model buffers without a CPU wait.
- Failure: a rejected launch invalidates the adapter.
  Drain and destroy it; there is no late MMSE recovery. Teardown drains a pending
  or failed caller stream before releasing graphs and model buffers. The model
  runtime is called only while initialization captures the plan graphs.

Graph mode runs every active plan at full batch capacity, with inactive entries
skipped by entry flags. Parallel overlap depends on available GPU resources, and
latency must be measured.

The companion model implementation supplies
`cuPHY/src/cuphy/ml_chest/model/ml_chest_model.cu`. When it is available, the
largest plan is full-band **273 PRBs**, so the runtime covers every valid NR
PUSCH allocation.

## Files

- `ml_chest.cpp/.hpp`: `IModule` and stream integration.
- `ml_chest_graph_mgr.cpp/.hpp`: ML-based ChEst full-slot graph fork/join composition.
- `ml_chest_adapter.cpp/.hpp`: runtime loading, contract validation,
  buffer wiring, plan-graph capture, stream-mode slot executables, and warmup.
- `ml_chest_batch_assembler.cpp/.hpp`: host-side validation, descriptors,
  host plan selection, and pre-instantiated staging-upload graphs.
- `ml_chest_routing.hpp`: device-independent ML-envelope and whole-group admission policy.
- `ml_chest_wrapper.cu/.hpp`: boundary kernels between FP32 cuPHY tensors and
  native FP16 model windows.
- `ml_chest_padding.hpp`: shared PRB-aligned sample-placement helper used by both
  wrappers, plus type-aware input replication and normalization multiplicities;
  also retains a generic reflection helper unused by the current replication path.
- `ml_chest_slot_staging.hpp`: shared integration capacity and per-slot staging layout.
- `ml_chest_sample_desc.hpp`: integration-internal sample descriptor.
- `cuPHY/src/cuphy/ml_chest/ml_chest_model.h`: versioned C++ model contract.
- `cuPHY/src/cuphy/ml_chest/ml_chest_runtime.h/.cpp`: pre-release C ABI loaded by the
  adapter.
- `cuPHY/config/ml_chest_config.yaml`: checked-in factory configuration.

## Build

Run inside the Aerial development container. `ACAR_ENABLE_ML_CHEST=ON` requests the
one-symbol `ml_chest_runtime` target; no model-selection flag is needed. The runtime
is built as one `sm_120f` family cubin that runs on compute capability 12.0 (RTX PRO
Blackwell) and 12.1 (DGX Spark / GB10); it needs a `120` or `121` entry (`a` / `f`
and `-real` / `-virtual` suffixes allowed) anywhere in `CMAKE_CUDA_ARCHITECTURES`
and CUDA 12.9 or newer. See `../../ml_chest/MODEL.md` for the per-architecture details.
CMake skips this runtime when its plan table, architecture setting or
embedded weights are incompatible, and reports the reason. cuPHY can still load an
externally supplied compatible runtime.

When the model source is available, hydrate the checked-in LFS weight and build
the example plus the ML-based ChEst runtime library:

```bash
git lfs pull --include='cuPHY/src/cuphy/ml_chest/model/weights/*/params.bin'
bash testBenches/phase4_test_scripts/build_aerial_sdk.sh \
    --preset perf_mlchest \
    --targets cuphy_ex_pusch_rx_multi_pipe ml_chest_runtimes
```

`perf_mlchest` enables the in-tree runtime for either CPU architecture.
Explicit CMake overrides after `--` take precedence over preset values;
`-DACAR_ENABLE_ML_CHEST=ON` remains supported for other profiles or direct
CMake configuration.

The native frequency extent of each plan is derived as
`align_up(max_prb * 6, 64)`. The in-tree model requires
`ACAR_ML_CHEST_PLAN_MAX_PRBS=32;64;128;273` (the default; model T weights
`model/weights/qat_bucket`, `ML_CHEST_WEIGHTS_DIR` overrides them); other tables require a
compatible external model. Rebuild both cuPHY and the runtime from the same
configuration; initialization rejects a mismatched plan table.

`ACAR_ML_CHEST_PLAN_ROUTING_MAX_PRBS` controls admission to those windows separately.
Its default (`AUTO`) is `32;64;128;273`: each plan admits allocations up to its physical
ceiling. A zero entry uses the nominal 13-row half-margin rule, reserving at least
26 rows of total replicated context, capped at the physical plan's PRB limit.
Whole-PRB alignment can split that context unevenly; it does not guarantee
13 rows on each side (273 PRBs in 1664 rows use 12 left and 14 right).
Nonzero entries must not exceed that limit. Entries must use decimal notation
without leading zeros. Changes to routing ceilings change the amount of context
around a sample and need numerical validation.

The runtime embeds the three-file pack selected by `ML_CHEST_WEIGHTS_DIR`:
`params.bin` (Git LFS), `params.idx`, and `hc_numerics.json`. During load, the
default model stages and reads these files in a private directory under
`/dev/shm`, trying `/tmp` if directory creation fails. The selected location
must be writable with enough space; staged files are removed when initialization
returns. No external pack is required by default and no weight-file I/O occurs
on the slot path. `ML_CHEST_PARAMS` is a developer override to read an existing
parameter directory with the shipped index schema and clamp recipe.

The example YAML uses a loader name:

```text
file: libml_chest_runtime.so
```

With `ACAR_ENABLE_ML_CHEST=ON` on Linux shared-cuPHY builds, cuPHY's build RUNPATH
follows the runtime target's output directory, including custom and cross-compiled
builds. Shared cuPHY and the runtime install in `lib`; the installed cuPHY uses
`$ORIGIN`. Relocating the prefix does not require editing YAML or exporting a
model-specific environment variable. The normal loader policy applies:
`LD_LIBRARY_PATH` can override RUNPATH. Initialization logs the loaded artifact
when its path is available; a path-query failure warns and retains the configured
filename. Model-contract and buffer validation still apply.

Static-cuPHY builds require an explicit runtime path or an existing system loader
search path. With the option OFF, no additional loader settings are added.
Building only `cuphy` does not build the runtime; selected-target builds should
also request `ml_chest_runtimes`.

To select an external runtime manually, use an absolute path or a path containing
a directory relative to the process working directory, for example
`file: /path/to/libml_chest_runtime.so` or `file: ./models/libml_chest_runtime.so`.
An unavailable or incompatible library fails initialization, without silently
selecting MMSE. When the in-tree runtime target is absent, provide an explicit
external path or use the installation's normal library search path.

## Run

Run a direct stream-mode smoke test with a compatible PUSCH test vector:

```bash
./build.x86_64/cuPHY/examples/pusch_rx_multi_pipe/cuphy_ex_pusch_rx_multi_pipe \
    -i /path/to/pusch_test_vector.h5 \
    -g 0 -m 0 -r 10 \
    -t ./cuPHY/config/ml_chest_config.yaml
```

Run the Phase 2 measurement harness with the same explicit inputs:

```bash
python3 testBenches/phase2_test_scripts/run_perf_tests.py \
    -i /path/to/pusch_test_vector.h5 \
    -g 0 -m 0 -r 100 \
    -t ./cuPHY/config/ml_chest_config.yaml
```

The harness resolves and validates `-t` before creating a run directory. The
example also exits nonzero when the YAML is absent or not a regular file, so a
ML-based ChEst-labelled run cannot silently fall back to classical MMSE because of a
mistyped path.

Use the same vector, GPU, clock, iteration count, and processing mode for MMSE
and ML-based ChEst comparisons.

## Troubleshooting

- `One-symbol ML-based ChEst runtime library disabled`: check the reported plan,
  architecture or weight-file mismatch. Hydrate the LFS weight before configuring.
- `unknown target 'ml_chest_runtimes'`: configure with
  `-DACAR_ENABLE_ML_CHEST=ON`, then confirm the model source exists and the weight
  was hydrated.
- `ML-based ChEst model-info mismatch`: rebuild cuPHY and every runtime against the same
  pre-release contract header and SDK revision.
- Missing runtime error: the YAML must declare a non-empty `file` entry.
- Slot rejection: invalid physical allocation, malformed DMRS/tensor metadata,
  or a configuration without a supported conventional kernel. Valid ML-domain
  mismatches and ML-capacity overflow are logged MMSE routing decisions instead.
- Missing `-t` YAML: the harness and example now fail before pipeline setup.

## Change Boundary

Integration changes normally remain outside the delivered compute core.
Execution-state ownership changes required for safe concurrent plan execution
belong in `cuPHY/src/cuphy/ml_chest/model/`; wrapper and graph composition remain
under this directory.
