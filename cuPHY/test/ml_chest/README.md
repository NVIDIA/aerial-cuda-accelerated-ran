# ML-based ChEst integration tests

## Test Requirements

With `ENABLE_TESTS=ON`, the host entry-activity, descriptor-expansion, interpolation,
parameter-loader, routing, metadata validation, library-path, padding, and
fake-model runtime-contract suites do not require a GPU, model
weights, or `ACAR_ENABLE_ML_CHEST=ON`. The runtime-contract suite compiles
`ml_chest_runtime.cpp` against its fake model, not the delivered model artifact.
The parent test directory also registers `pusch_tv_eligibility` with the
configured `Python3_EXECUTABLE`; it needs neither a GPU nor HDF5 tools.

`ml_chest_parameter_loader_tests` creates synthetic parameter files and uses
CUDA's host headers only. `ml_chest_descriptor_expansion_host_tests` and
`ml_chest_interpolation_host_tests` exercise the production CPU helpers with
caller-owned buffers and fixed expected values, without constructing a
GPU-backed assembler or loading model weights.

`ml_chest_prepared_launch_tests` compiles the four real kernel-family units
and therefore requires `ACAR_ENABLE_ML_CHEST=ON` and NVIDIA CUDA 12.9 or newer.
Its target uses CUDA C++20, `120f-real`, and whole-program compilation. Execution
intercepts Driver submissions and needs neither a GPU nor model weights; the
CPU-labeled fixture checks prepared-catalog, allocation, exact-batch, and launch
attribute contracts, not GPU execution or numerical equivalence. It does not link
the model runtime.

`ml_chest_nested_graph_tests` uses synthetic kernels without model weights or
TVs, but requires a CUDA device. Tests that execute the delivered model are
registered only when the in-tree `ml_chest_runtime` target exists.

The integration executable below requires both a runtime and all eight TVs
before GoogleTest filtering. Its synthetic scheduling cases therefore cannot
be registered separately without changing that preflight behavior. A CC-12.x
GPU validation lane for model numerics, mixed routing, Early HARQ, DGL, and
sanitizers must supply the real runtime and matching assets; host-only test
results do not establish that coverage.

## Integration Scope

`test_ml_chest_integration` validates the ML-based ChEst channel-estimation integration directly. It does not run
`cuphy_ex_pusch_rx_multi_pipe`, so decoding, BLER, and the example's SNR-based channel-estimation
evaluation are outside this test.

For each supplied TV, the test:

1. reads `DataRx` and the standard cuPHY configuration from the TV;
2. runs cuPHY channel-estimation Stage 1 once to produce the LS tensor;
3. runs conventional multistage-MMSE Stage 2 and captures its full-frequency output;
4. passes that exact same Stage-1 LS tensor to `MlBasedChestAdapter` as the alternative Stage 2;
5. extracts the ML-based ChEst values from the even or odd DMRS comb selected by each port; and
6. compares them directly with `reference_H_est_PyTorch_org`.

The branch is therefore:

```text
DataRx -> cuPHY Stage 1 -> shared LS -> conventional MMSE Stage 2
                                    \-> ML-based ChEst Stage 2
```

The conventional launch executes its Stage 2 before the test invokes ML-based ChEst, but its Stage-2 kernels
only read the LS tensor. The captured tensor passed to ML-based ChEst is therefore the unchanged Stage-1
output, including its native cuPHY strides. ML-based ChEst consumes the shared LS tensor;
conventional-MMSE-only delay state is not a ML-based ChEst input. Native Stage-1 and MMSE tensors are converted
to the documented row-major layouts only when the HDF5 artifact is written.

The comparison reports raw complex MSE and normalized MSE:

```text
MSE       = mean(abs(mlbased_output - pytorch_reference)^2)
NMSE      = MSE / mean(abs(pytorch_reference)^2)
NMSE [dB] = 10 * log10(NMSE)
```

No fitted complex scale is applied. The default gate is `NMSE <= -20 dB` for every layer. This is an
error metric, not the signal-to-error SNR used by `cuphy_ex_pusch_rx_multi_pipe`.

For each layer, one `MLBASED_MSE` line prints the TV filename, aggregate MSE/NMSE metrics, and the actual
and expected complex values at the element with the maximum absolute error, together with its RX,
pilot, output-subcarrier, and DMRS indices. It also prints `reference_mmse`, the value produced at
that location by a fresh run of cuPHY's conventional multistage-MMSE estimator using the same TV.

The distinction between MMSE and MSE matters here: MMSE names an estimator/reference, while MSE is
the metric used to compare tensors. The TV's `reference_H_est_PyTorch_org` is the golden output for
this integrated ML-based ChEst model; the test's output tensor has the same full-frequency layout expected
from the channel-estimator interface. The conventional MMSE result is a diagnostic baseline and is
not used by the ML-based ChEst-vs-PyTorch reference pass gate. The stale `reference_H_est0` carried by the
input-TV template is not used.

## Build

Run inside the Aerial development container:

```bash
cd /opt/nvidia/cuBB
git lfs pull --include='cuPHY/src/cuphy/ml_chest/model/weights/**/params.bin'
bash testBenches/phase4_test_scripts/build_aerial_sdk.sh \
    --preset perf_mlchest \
    --targets test_ml_chest_integration ml_chest_runtime \
    -- -DENABLE_TESTS=ON
```

`ml_chest_runtime` is the singular shared-library target. `ml_chest_runtimes` is only the aggregate target
for building the same one-symbol runtime.

## Run

```bash
./build.x86_64/cuPHY/test/ml_chest/test_ml_chest_integration \
    --mlbased-runtime ./build.x86_64/cuPHY/src/cuphy/ml_chest/libml_chest_runtime.so \
    --mlbased-tv-dir /path/to/mlbased_validation \
    --mlbased-output-dir ./mlbased-results
```

The directory must contain all eight `TVnr_PUSCH_*.h5` validation files. Use `--mlbased-gpu INDEX` to select
another CUDA device or `--mlbased-max-nmse-db VALUE` to apply a reviewed threshold. GoogleTest options remain
available, for example `--gtest_output=xml:mlbased-results.xml`.

Golden datasets must come from the same one-symbol model/weight revision.
References from a different model are not a numerical acceptance baseline.

`--mlbased-output-dir` is optional. When supplied, the test creates
`<case>_ml_chest_output.h5` for every TV. Each file contains:

- `reference_H_est_LS_org`: original LS estimate copied from the input TV
  `[rx, layer, nPRB*6, dmrs]`;
- `stage1_H_est_LS`: actual cuPHY Stage-1 output shared by the MMSE and ML-based ChEst branches
  `[nPRB*6, layer, rx, dmrs]`;
- `reference_H_est0`: freshly computed conventional multistage-MMSE output in the standard cuPHY
  reference layout `[dmrs, nPRB*12, layer, rx]`;
- `mmse_H_est_full`: freshly computed conventional multistage-MMSE output
  in the same `[rx, layer, nPRB*12, dmrs]` layout as `mlbased_H_est_full`;
- `mlbased_H_est_full`: full integrated output `[rx, layer, nPRB*12, dmrs]`;
- `mlbased_H_est_pilots`: the even/odd port comb used for validation
  `[rx, layer, nPRB*6, dmrs]`; and
- per-layer `mlbased_mse`, `mlbased_reference_power`, `mlbased_nmse`, `mlbased_nmse_db`, and
  `mlbased_max_abs_error` datasets.

An existing per-case output file is replaced.

`reference_H_est_LS_org` is retained as the original LS reference artifact; it is not fed to ML-based ChEst. The
MMSE and ML-based ChEst branches instead use `stage1_H_est_LS`, generated from the TV's `DataRx` and standard
cuPHY configuration. The MMSE output is diagnostic only and does not change the ML-based ChEst-vs-PyTorch
reference NMSE pass gate.

The integration test also compares standalone outputs against a mixed
single-inference batch containing one 1-layer FDM group and one 2-layer CDM
group, in both group orders. This verifies per-entry mode selection and sample
indexing within the model window. It also moves the CDM group from ports 0+1
(comb mask `0x1`) to ports 2+3 (comb mask `0x2`) and verifies that the same
native pilot values move from the even to the odd output comb.

Parallel-stream scheduling is compared with sibling graph execution for every
active-plan mask and complementary empty/active transitions. A gated caller
holds LS production while Early-HARQ and full-slot ML work are queued without
an intervening CPU wait. Caller-stream output snapshots check both phase joins;
setup is rejected while the branches are pending and succeeds after completion.
The existing mixed ML/MMSE and Early-HARQ estimator tests cover both modes.

When the in-tree runtime is built, a test-only proxy reports failure after P2
has queued model work. The test verifies that P0/P1 remain joined to downstream
caller work and that the adapter rejects reuse even after GPU completion.
The proxy is not used by production. These checks establish ordering and output
parity, not a latency benefit; profile actual overlap and slot latency separately.

The paths can also be registered with CTest while configuring:

```bash
cmake -Bbuild.x86_64 -GNinja \
    -DCMAKE_TOOLCHAIN_FILE=cuPHY/cmake/toolchains/native \
    -DNVIPC_FMTLOG_ENABLE=OFF \
    -DENABLE_TESTS=ON \
    -DACAR_ENABLE_ML_CHEST=ON \
    -DML_CHEST_VALIDATION_TV_DIR=/path/to/mlbased_validation
cmake --build build.x86_64 --target test_ml_chest_integration
ctest --test-dir build.x86_64 -R '^test_ml_chest_integration$' --output-on-failure
```

When the in-tree runtime target is available, CTest resolves its built shared-library path. For an
external runtime, additionally set `-DML_CHEST_VALIDATION_RUNTIME=/path/to/libml_chest_runtime.so`.
