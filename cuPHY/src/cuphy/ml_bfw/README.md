# ML-BFW runtime

This directory builds `lib_ml_bfw_runtime.so`, the in-tree conv_h_p4 (M3)
unfolded-WMMSE beamforming model. The cuPHY BFC adapter loads the library with
`dlopen` when DL BFW selects `mlbf`. The runtime is a build dependency of
`cuphy` when enabled, but is not linked into it.

## Architecture and supported layouts

The runtime adapts FP16 SRS channel input to the FP32 model, runs RZF
initialization and the Body/AUX/Physics pipeline, then normalizes, scales and
packs the result into the caller's BFP9 coefficient buffers. It uses the CUDA
Driver API and caller-provided streams; its context ownership and errors cross
the runtime API explicitly. It does not depend on cuBLAS or cuSOLVER.

| Component | Responsibility |
| --- | --- |
| [ml_bfw_model.h](ml_bfw_model.h), [ml_bfw_runtime.h](ml_bfw_runtime.h) | Model contract v5 and runtime API |
| [ml_bfw_runtime.cpp](ml_bfw_runtime.cpp) | Runtime lifecycle, contract validation and CUDA context handling |
| [model/ml_bfw_model_impl.cu](model/ml_bfw_model_impl.cu) | SRS adaptation, topology routing, capacity planning and split scheduling |
| [model/](model/) | Transformer Body, AUX, Physics, RZF and supporting kernels |
| [weights/ml_bfw_weights_conv_h_p4_alpha.bin](weights/ml_bfw_weights_conv_h_p4_alpha.bin) | Build-time model weights (alpha-fairness conv_h_p4; initial rZF uses lam = 0.3*K, set by `ACAR_ML_BFW_RZF_LAMBDA_C`) embedded in the shared library |
| [../bfc/ml_based_bfw_module.cpp](../bfc/ml_based_bfw_module.cpp) | cuPHY integration, capability checks and graph selection |

The default build supports rank 1/2, up to 16 UEs and 32 layout slots, with an
8x2 default point. `ACAR_ML_BFW_FULL_RANK=ON` enables ranks 3/4 while retaining
those limits and the 8x2 default. Rank 3 uses four-wide padded blocks. The
full-rank build serves 48 uniform topologies: 1–16 UEs at rank 1/2 and 1–8 UEs
at rank 3/4, plus supported nonuniform per-UE ranks.

The v3.6.2 graph policy retains four masked canvases in a full-rank build:
**8x2, 16x2, 4x4 and 8x4**, plus the two standard fused graphs **8x2 and
16x2**. These are execution layouts, not a limit of six supported topologies.
The configured point and optional `graph_points` can add fused graphs.

A homogeneous slot uses its matching fused graph when available. Otherwise,
the adapter selects the smallest canvas that fits the groups, considering
block width and the 16/32-stream bucket. Groups share that canvas through
per-sample UE/rank descriptors and padding. A layout that exceeds its supported
extents is rejected during qualification and the complete invocation uses rZF;
invalid inputs or failures after MLBF setup/launch remain errors.

The current model retains these execution optimizations:

- Runtime-masked fused attention and the mu head support Body sizes N4/N8/N16
  under their dispatch conditions. Supported paths fuse raw S/T masking;
  other paths retain the separate mask, including the split N4 path.
- Fused Physics and direct AUX-to-Body feature writes include the D4/mixed
  Physics and mixed AUX optimizations and corrected packed-sample offsets.
- Masked splitting is restricted to the default point's pool. Masked follower
  instances are allocated and checked before any subset is enqueued.

## Build

Build from the SDK root inside the Aerial development container, using the
repository's [CMake presets](../../../../CMakePresets.json). For native x86:

```bash
cmake --preset minimal-x86 \
  -DACAR_ENABLE_ML_BFW=ON -DACAR_ML_BFW_FULL_RANK=ON
cmake --build build-minimal-x86 \
  --target cuphy ml_bfw_runtimes cuphy_ex_srs_bfw -- -j8
```

Choose the appropriate repository toolchain/preset for other platforms. The
`ml_bfw_runtimes` target builds the runtime alone. The normal build also builds
it when `ACAR_ENABLE_ML_BFW=ON`. Rank limits must agree between `cuphy` and the
loaded runtime; the full-rank CMake option applies the definitions to both.

[CMakeLists.txt](CMakeLists.txt) embeds the tracked weight blob using
[model/ml_bfw_embedded_weights.cpp.in](model/ml_bfw_embedded_weights.cpp.in).
No weight/model file is opened at runtime. Keep the model sources, headers,
weight blob and template tracked together; generated objects and the generated
C++ wrapper belong in the build directory. This component also uses shared
SDK headers/libraries and BFW compression kernels, so build it within the SDK.

`ACAR_ML_BFW_L2_PERSIST` defaults to `OFF`. Configure with
`-DACAR_ML_BFW_L2_PERSIST=ON` to enable channel cache hints for A/B testing or a
qualified deployment. Hints use the context's existing persisting-L2 reservation.
The application owns that shared reservation and must keep it stable while
captured graphs are in use. MLBF never resizes it, so it does not overwrite ML
ChEst's setting. A zero reservation disables the hint.
For an existing build directory, explicitly configure with
`-DACAR_ML_BFW_L2_PERSIST=OFF` to override a previously cached `ON` value.
Rebuild the runtime after changing this option.

`ACAR_ML_BFW_INPUT_SNR_SCALE` defaults to `ON`. The runtime then rescales each
UE's SRS channel columns, per PRG, so their mean per-element power equals
`10^(snr_db/10)`, where `snr_db` is the per-UE SNR the model is conditioned on:
the reported `ue_snr_db` saturated to [`ML_BFW_SNR_MIN_DB`, `ML_BFW_SNR_MAX_DB`]
(-10 to 40 dB). A reported SNR outside that range therefore sets the target at
the nearest bound, not at the reported value. That is the noise = 1 convention
the checkpoint was trained with; the SRS estimate itself is not
noise-normalized. A UE whose columns carry no energy (an all-zero estimate) is
left unchanged, so its power stays zero instead of reaching the target. The
option bypasses the fused input kernel,
and reference coefficients generated without the rescale do not match its
output; regenerate them as described below. Configure with `-DACAR_ML_BFW_INPUT_SNR_SCALE=OFF` to feed the SRS
estimate unscaled, and rebuild the runtime after changing it.

`ACAR_ML_BFW_RZF_LAMBDA_C` sets the initial rZF regularizer `lam = c * K`,
`0.3f` by default, which assumes the noise = 1 channel convention above. The
value must be positive. CMake checks the decimal syntax, and CUDA compilation
checks that `c * K` stays finite in FP32 for every compiled stream bucket.
Configure with `-DACAR_ML_BFW_RZF_LAMBDA_C=` (empty) for the adaptive v3.6.2
form, `lam = 0.5 * K / (||H||_F^2 + 1e-10)`. The adaptive form requires
`-DACAR_ML_BFW_INPUT_SNR_SCALE=OFF` because on a
rescaled channel it falls below the FP32 spacing of the Gram diagonal and
regularizes nothing, so configuration rejects that combination.

Reference coefficients must be generated with the same two settings.
`ml.bf.m3.generate` applies the rescale and the bundle's fixed regularizer by
default, takes `--no-input-snr-scale` and `--rzf-lambda-c <c>|adaptive` for the
other builds, and records both in `generation.json`.

Access-policy windows are applied only during initialization-time graph capture.
Eager stream execution does not change the caller's stream attributes.

## Configure and run

The tracked [example configuration](../../../examples/srs_bfw/ml_bfw_config.yaml)
contains the deployment options:

```yaml
bfw_module: mlbf
model_lib_path: lib_ml_bfw_runtime.so
batch_capacity: 137
# graph_points: [12x2, 16x1]
```

`batch_capacity` counts PRG samples summed across all UE groups in one
invocation, not antennas or layers. For example, one 273-PRB group with two
PRBs per BFW PRG needs `ceil(273 / 2) = 137` entries. Graph capacity is fixed at
creation, so size it for the busiest qualified invocation. Extra `graph_points`
are validated at creation and add fused paths; they do not replace the default
canvas set.

A runtime basename uses the cuPHY loader search path, including the in-tree
build or an installed runtime beside `libcuphy.so`. Paths containing `/` are
explicit paths; relative ones resolve from the process working directory.
The runtime must match cuPHY's contract, capacity limits, 64 gNB antennas and
FP32 model I/O.

The caller selects the existing BFW processing mode. Per-UE target SNR is
dynamic input from the BFW test vector's `snrDb`, not a YAML setting. Omitting
MLBF configuration leaves DL on rZF; UL BFW uses rZF.

With compatible SRS and BFW HDF5 test vectors, run from the SDK root:

```bash
build-minimal-x86/cuPHY/examples/srs_bfw/cuphy_ex_srs_bfw \
  --srs /path/to/srs_tv.h5 --bfw /path/to/bfw_tv.h5 \
  --ml-config cuPHY/examples/srs_bfw/ml_bfw_config.yaml \
  --mode 1 --iterations 1
```

## Retained tests

[cuPHY/test/ml_bfw/CMakeLists.txt](../../../test/ml_bfw/CMakeLists.txt) registers
the following coverage. The entry count depends on the build options and platform;
use `ctest -N` to inspect the configured list.

| Coverage | CTest entries |
| --- | --- |
| YAML, library loading and runtime contract | `ml_bfw_config_tests`, `ml_bfw_library_path_tests`, `ml_bfw_library_search_tests`, `ml_bfw_runtime_contract_tests` |
| Public BFW API integration | `test_ml_bfw_integration` |
| Uniform and mixed routing | `ml_bfw_mixed_routing_same_bucket`, `ml_bfw_mixed_routing_cross_bucket`, `ml_bfw_mixed_routing_all_points`, `ml_bfw_mixed_routing_rank3`, `ml_bfw_mixed_routing_nonuniform`, `ml_bfw_mixed_routing_nonuniform_wide`, `ml_bfw_mixed_routing_nonuniform_rank4` |
| Rank recovery, module behavior and kernel compilation | `ml_bfw_group_rank`, `ml_bfw_module_tests`, `ml_bfw_transformer_compile_tests`, `ml_bfw_physics_compile_tests` |
| Host fusion, arithmetic and scheduling policy | `ml_bfw_fusion_policy_tests`, `ml_bfw_body_sample_boundaries` |
| Precision overrides | `ml_bfw_transformer_precision_10_tests`, `ml_bfw_transformer_precision_01_tests`, `ml_bfw_transformer_precision_11_tests`, and `ml_bfw_body_sample_boundaries_10`, `_01`, `_11` |
| Qualified fusion, Physics and BFP9 output | `ml_bfw_fusion_parity_tests`, `ml_bfw_physics_parity_tests` |
| Input SNR rescale: kernel, host clamp, and runtime stream/graph/partial replay | `ml_bfw_input_snr_scale_tests`, `ml_bfw_input_snr_saturation_tests`, `ml_bfw_input_snr_scale_runtime_tests` |

Enable tests and provide the integration test's HDF5 fixtures and output path:

```bash
cmake --preset minimal-x86 \
  -DACAR_ENABLE_ML_BFW=ON -DACAR_ML_BFW_FULL_RANK=ON -DENABLE_TESTS=ON \
  -DACAR_ML_BFW_VALIDATION_TV_DIR=/path/to/mlbf_test_vectors \
  -DACAR_ML_BFW_VALIDATION_OUTPUT_DIR=/path/to/mlbf_results
cmake --build build-minimal-x86 --target \
  ml_bfw_config_tests ml_bfw_library_path_tests ml_bfw_runtime_contract_tests \
  test_ml_bfw_integration ml_bfw_mixed_routing ml_bfw_group_rank \
  ml_bfw_module_tests ml_bfw_transformer_compile_tests \
  ml_bfw_physics_compile_tests ml_bfw_fusion_policy_tests \
  ml_bfw_transformer_precision_10_tests ml_bfw_transformer_precision_01_tests \
  ml_bfw_transformer_precision_11_tests ml_bfw_fusion_parity_tests \
  ml_bfw_physics_parity_tests ml_bfw_input_snr_scale_tests \
  ml_bfw_input_snr_scale_runtime_tests
ctest --test-dir build-minimal-x86 \
  -R '^(ml_bfw_|test_ml_bfw_integration$)' --output-on-failure
```

The integration test uses the built runtime unless
`ACAR_ML_BFW_VALIDATION_RUNTIME` overrides it. GPU tests need a compatible GPU;
integration also needs valid fixtures. Missing assets or unsupported rank
coverage can produce a CTest skip. A skip is not numerical validation; use a
full-rank build and inspect the test outcomes for complete coverage.

The `mlbf-qualification` entries require compute capability 12.0 with 82 SMs.
They report a skip on other GPUs. To run the remaining coverage separately,
add `-LE '^mlbf-qualification$'` to the CTest command. Host-only checks use
`-L '^mlbf-host$'` and require no GPU. Fusion eligibility currently uses the whole
device SM count, not a green context's assigned SM count; those partitions require
separate performance qualification.

Research, checkpoint-import, profiling and extended numerical campaign tools
are optional local tools, not shipped dependencies of the model or these
retained tests. Cleanup keeps existing local copies on disk but a clean
checkout does not include them. Historical measurements and tool references
in [CHANGELOG.md](CHANGELOG.md) describe their recorded snapshots; they do not
establish performance or accuracy for a new build.
