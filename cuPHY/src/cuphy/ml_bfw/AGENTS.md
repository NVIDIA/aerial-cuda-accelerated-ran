# ml_bfw - ML-based Beamforming-Weights Runtime ABI

## Purpose

Runtime/model ABI contract for ML-based beamforming-weight (BFW) prediction:
`ml_bfw_runtime.h` (C ABI: opaque `mlBfwHandle`, `mlBfwStatus_t`,
`mlBfwCreate/Configure/...`) and `ml_bfw_model.h` (compile-time model
capacities). `cuphy` never links an ML-BFW library: the always-compiled
adapter `src/cuphy/bfc/ml_based_bfw_module.cpp` `dlopen`s a runtime at
execution time. `ACAR_ENABLE_ML_BFW` (default OFF) gates the `ml_bfw/`
subdirectory (see Build); `model/` holds the model-core headers
(`m1_transformer.h`, `m3_transformer.h`, ...). Both ABI headers are installed
even when the option is OFF, so external runtimes can build against them.

## Invariants (never violate)

- **Capacity pins are a cross-library contract.** `ml_based_bfw_module.cpp`
  checks the dlopened library's reported capacities against the
  `ml_bfw_model.h` values cuphy was itself compiled with and refuses the pair
  at creation when they disagree - cuphy and any runtime must be built with
  the same `ML_BFW_MODEL_*` definitions.
- **`MAX_RANK=3` is rejected** by an `#error` in `ml_bfw_model.h` (allowed
  `MAX_RANK` values are 1, 2, 4; header default 2u) because 3 divides
  neither the 16- nor the 32-stream bucket. A rank-3 **UE** is still
  served on a `MAX_RANK=4` build: it rides the 4-wide layout with one dead
  slot, cleared by `body::maskDeadLanes`. Do not "fix" the `#error` by
  enabling 3.
- The full-rank CMake option `ACAR_ML_BFW_FULL_RANK` (OFF) sets
  `ML_BFW_CAP_DEFINITIONS` (`MAX_STREAMS=32/MAX_RANK=4/MAX_UES=16/DEFAULT
  8x2`) in the parent scope and applies the same list to both `cuphy` and the
  in-tree runtime (see `cuPHY/src/cuphy/CMakeLists.txt` and
  `ml_bfw/CMakeLists.txt`), so the two sides of the dlopen stay in lockstep.
  An independently built external runtime gets none of this and must pass
  matching capacity definitions itself. The adapter checks
  `MAX_STREAMS`/`MAX_RANK`/`MAX_UES` at creation and refuses a mismatch, but
  `DEFAULT_RANK`/`DEFAULT_UES` are not cross-checked - an external runtime
  built without them silently moves the default point. Do not let these
  derive on their own: `MAX_UES = MAX_STREAMS/MAX_RANK` would drop 16x1/16x2
  from the registry, and `DEFAULT_RANK = MAX_RANK` would silently move the
  always-captured graph default point from 8x2 to 4x4 (rationale in
  `cuPHY/src/cuphy/CMakeLists.txt` next to the option).

## Build

- For Phase4, use `build_aerial_sdk.sh --preset perf_mlbfw`. It enables both
  `ACAR_ENABLE_ML_BFW` and `ACAR_ML_BFW_FULL_RANK` on x86_64 and aarch64.
  Other Phase4 profiles explicitly set both options OFF when configuring;
  explicit CMake options after `--` override the preset values. The build
  preset does not enable ML-BFW at runtime; controller YAML controls that.
- `-DACAR_ENABLE_ML_BFW=ON` adds this subdirectory and builds the in-tree
  runtime `lib_ml_bfw_runtime.so` (target `ml_bfw_runtime`, alias
  `ml_bfw::runtime`; `ml_bfw_runtimes` builds just it). The runtime is never
  linked into `cuphy`; the adapter `dlopen`s it from the configured library
  path, and an externally built runtime against the same `ML_BFW_MODEL_*`
  definitions loads the same way.

## Testing

- `cuPHY/test/ml_bfw/` builds unconditionally with `ENABLE_TESTS`
  (`ml_bfw_config_tests`, `ml_bfw_group_rank`, module tests linking `cuphy`) -
  it exercises the config/adapter path. With the in-tree runtime target
  present, `ml_bfw_runtime_contract_tests` and `test_ml_bfw_integration` also
  build; the integration test `dlopen`s the runtime (rather than linking it)
  and runs the numerical and GPU-routing checks, so use it to validate a real
  model change, not just the host-side path. Note the integration test is
  registered with `--ml-bfw-skip-missing-assets` and returns a CTest skip
  unless you also configure a runtime (`ACAR_ML_BFW_VALIDATION_RUNTIME` or the
  in-tree target), `ACAR_ML_BFW_VALIDATION_TV_DIR`, and
  `ACAR_ML_BFW_VALIDATION_OUTPUT_DIR` - a green run without those did not
  validate anything.
