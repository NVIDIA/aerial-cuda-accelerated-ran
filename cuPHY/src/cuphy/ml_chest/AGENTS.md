# ml_chest - ML-based Channel Estimation Runtime

## Purpose

In-tree ML-based channel-estimation runtime for PUSCH, built as
`libml_chest_runtime.so`. `cuphy` never links it: the always-compiled adapter
`src/cuphy/ch_est/ml_chest/ml_chest_adapter.cpp` `dlopen`s the library only
when the chest factory YAML selects the ML-based estimator, so
`ACAR_ENABLE_ML_CHEST` (default OFF) gates only the in-tree artifact - an
externally built runtime against the same SDK revision loads the same way.
`README.md` here documents the full model contract; this file is the
build/gating map.

## Boundary rules (stable)

- The dlopen boundary is a **C ABI** (`ml_chest_runtime.h`: opaque
  `mlbasedHandle`, `mlbasedStatus_t`, `extern "C"` entry points). C++ model
  types must not cross it.
- `cuphy` never links the runtime; the adapter `dlopen`s it. An externally
  built runtime loads the same way.
- **cuPHY and the runtime must be built with the same plan configuration** -
  both consume `cuphy_ml_chest_plan_config`, so the plan limits must agree.

## Current configuration (pre-release, expect change)

This module is new and its model contract is pre-release. The values below
describe the current implementation, not design limits. When a task calls for
changing them, change them, and update this file in the same MR. Where this
file and the source disagree, the source is correct.

- The contract version is `MLBASED_MODEL_CONTRACT_VERSION` (currently 5) in
  `ml_chest_model.h`; there is no backward-compatibility guarantee. Each sample
  is one layer at one DMRS occasion, with FP16 `[B][F][8]` model I/O.
- The plan count and per-plan PRB limits are defined in
  `ml_chest_plan_config.hpp`, whose static_asserts enforce the current shape
  (today four strictly-ascending plans, max 273). Frequency extents are
  derived (`align_up(max_prb * 6, 64)`); `ACAR_ML_CHEST_PLAN_MAX_PRBS`
  overrides the limits. The in-tree model requires physical ceilings
  `32;64;128;273` (native rows `192;384;768;1664`); the separate
  `ACAR_ML_CHEST_PLAN_ROUTING_MAX_PRBS` defaults to `32;64;128;273`.
- The three-file weight pack is selected by `ML_CHEST_WEIGHTS_DIR` in
  `CMakeLists.txt`, defaulting to `model/weights/qat_bucket/`.
- The cuPHY integration capacity is `kMlBasedMaxSamples = 32` in
  `ch_est/ml_chest/ml_chest_slot_staging.hpp`; the YAML `max_batch_size` must
  equal `MlBasedBatchAssembler::kMaxSamples`, which aliases that constant.
  This is not the model's capacity limit: the model checks the G4 item-encoding
  bound in `ra_g4_available` and allocates buffers for the requested capacity.
- Wrapper padding repeats edge pairs for CDM and single edge rows for FDM/SIMO,
  selected from each sample descriptor, with no selectable reflection mode or
  model one-hot channels. Both wrappers use the sample start
  `((F - PRBs * 6) / 12) * 6`; left/right padding may differ. Key masks and
  normalization edge weights use that same PRB-aligned offset and the selected
  replication multiplicities. Weights and PyTorch preprocessing must match this policy.

## Build

- Configure with `-DACAR_ENABLE_ML_CHEST=ON` (the subdirectory is not
  processed otherwise); build target `ml_chest_runtimes`. Artifact:
  `<build-dir>/cuPHY/src/cuphy/ml_chest/libml_chest_runtime.so`.
- `model/ml_chest_embedded_weights.cpp` embeds `params.bin`, `params.idx`, and
  `hc_numerics.json` using `.incbin`. Only `params.bin` is Git LFS-tracked;
  the index and numerics JSON are ordinary tracked files. Hydrate the binary
  with `git lfs pull --include='cuPHY/src/cuphy/ml_chest/model/weights/*/params.bin'`.
  CMake reports a skip reason and returns without creating the runtime target
  if the pack is missing, the binary is an LFS pointer, the plan table is
  incompatible, CUDA is older than 12.9, or the SDK architecture list lacks
  a supported `120`/`121` entry. Check configure output before building.
- No external weight files are needed by the default runtime, but loading
  performs file I/O: `model/ml_chest_staged_params.hpp` stages the embedded pack
  in a private directory under `/dev/shm`, falling back to `/tmp` if directory
  creation fails. The selected location must have space for the pack and be
  writable. Staged files are removed when initialization returns. The developer
  override `ML_CHEST_PARAMS` reads an existing parameter directory instead;
  it must match the shipped index schema and clamp recipe. No weight-file I/O
  occurs on the slot path.
- This target sets `CUDA_STANDARD 20` over cuPHY's CUDA 17 default (the model uses
  concepts/requires-expressions); keep that override when editing the
  CMakeLists.

## Testing

- The whole `cuPHY/test/` tree is gated by `ENABLE_TESTS` (`cuPHY/CMakeLists.txt`),
  so every target below also needs `-DENABLE_TESTS=ON`. For in-tree model
  validation set both `-DENABLE_TESTS=ON` and `-DACAR_ENABLE_ML_CHEST=ON`.
- `cuPHY/test/ml_chest/` - `ml_chest_runtime_contract_tests` (fake model) and
  `ml_chest_entry_activity_tests` (pure host policy) build under `ENABLE_TESTS`
  without `ACAR_ENABLE_ML_CHEST`, model weights, or a GPU; `ml_chest_model_inactive_tests`
  only when the `ml_chest_runtime` target was actually created;
  `test_ml_chest_integration` builds under `ENABLE_TESTS` but is
  CTest-registered only when `ML_CHEST_VALIDATION_TV_DIR` and a runtime
  (in-tree or `ML_CHEST_VALIDATION_RUNTIME`) are supplied at configure time.
- `cuPHY/test/ml_chest_tensor/` - tensor-level tests; the whole subdirectory
  is gated by `ACAR_ENABLE_ML_CHEST`.
- The Phase4 `perf_mlchest` profile enables `ACAR_ENABLE_ML_CHEST`; other
  Phase4 configure profiles explicitly disable it. Model validation also
  requires `ENABLE_TESTS` and hydrated LFS weights.
