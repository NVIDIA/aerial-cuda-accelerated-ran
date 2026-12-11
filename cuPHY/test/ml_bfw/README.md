# MLBF PyTorch-to-CUDA MI comparison

`aerial_lls` generates inputs and PyTorch references in a standard BFW TV. A separate
cuPHY execution consumes that TV and captures its final BFP9 output. The offline
`compare_ml_bfw_mi.py` consumer scores the two final precoders independently.
Neither `aerial_lls` nor the comparator invokes a native runtime.

The existing `runMlBfwPDSCH` block in `cuphy_unit_test.sh` now captures and
scores each selected ML invocation automatically. No additional MI-selection
flag is required. Its routing and rZF fallback coefficient checks remain enabled.
TVs 9890, 9892, 9894, 9896, 9898, 9900, 9902 and 9904 are excluded from
ordinary `runBWC` and combined `runSRSBFW` selection. They remain selected by
the dedicated MLBF block, including its classical fallback coverage.

This check is separate from `test_ml_bfw_integration`, which compares native
MLBF with native rZF using a different channel-TV format. It does not enable or
replace the standalone example's existing coefficient comparison.

## Reference and runtime

Use the alpha v3.6.4 model in `ml.bf.m3` with matching alpha CUDA weights, regularizer and
precision settings. The reference checkpoint is documented in
[`m3`](../../../simulators/lls/ml/bf/m3/README.md).
The SDK's legacy default weight pack does not match this checkpoint. A matching
solver family alone does not establish model compatibility.

Build the qualified alpha runtime in its own checkout. That checkout must
support `ACAR_ML_BFW_ALPHA_FAIRNESS=ON`; the option is not present in every SDK
revision. Retain its actual commit, CMake cache, weight-pack hash and loaded
library path/hash with the result. The comparator records TV, native dump and
generation-record hashes; it cannot infer runtime identity or processing mode
from a debug file. Its `--mode` value is the operator's capture label.

## Generate the reference

Inside the Aerial container:

```bash
export SDK=/opt/nvidia/cuBB
export REFERENCE=/tmp/mlbf-alpha-reference/9890

cd "$SDK"
git lfs pull
cd "$SDK/simulators/lls"
uv sync --locked --extra dev
uv run --no-sync python -m ml.bf.m3.generate 9890 \
  --device cpu --output-dir "$REFERENCE"
```

Keep `generation.json` beside `GPU_test_input/` to record the case identity and
reference callable automatically. It is optional when provisioning HDF5-only
TV collections; record the model version separately in that case. An available
sidecar must match the selected TV. Learned DL MU references are stored in
one uncompressed dataset `bfwMlUeGrp<group>`,
in addition to the selected beamformer's existing `bfwBuf*` and `bfwCompBuf*`
outputs. No extra classical BFW pass is run. The MI
comparator requires the separate dataset for each MU group; it never substitutes
an existing coefficient dataset when it is missing. Regenerate older TVs to add it.
The generator follows the runtime defaults: it rescales each UE's channel to
its target SNR, saturated to [-10, 40] dB, and uses the bundle's fixed rZF
regularizer. For a runtime built with `-DACAR_ML_BFW_INPUT_SNR_SCALE=OFF` pass
`--no-input-snr-scale`; for another `ACAR_ML_BFW_RZF_LAMBDA_C` pass
`--rzf-lambda-c <c>` or `--rzf-lambda-c adaptive`. `generation.json` records
both as `model.input_snr_scale` and `model.rzf_lambda_c`; references generated
before these fields existed are unscaled. The TV itself keeps the unscaled H
and the SNR in its configuration.

## Capture CUDA output

Build the standalone consumer with the debug-buffer sizing fix in this change.
The following example uses aarch64; choose the corresponding x86_64 preset on
an x86_64 server:

```bash
cd "$SDK"
cmake --preset minimal-arm
cmake --build build-minimal-arm --target cuphy_ex_srs_bfw
export BUILD_DIR="$SDK/build-minimal-arm"

cp "$SDK/cuPHY/config/ml_bfw_config.yaml" /tmp/ml_bfw_alpha_config.yaml
```

In that copy, set `bfw_module: mlbf`, `batch_capacity: 137`, and
`model_lib_path` to the absolute path of the qualified alpha runtime. The
consumer and runtime must agree on their public ABI and capacity definitions.

Use one iteration per capture, with distinct files for stream and graph mode:

```bash
export CAPTURE=/tmp/mlbf-alpha-mi
mkdir -p "$CAPTURE"
cd "$CAPTURE"
set -euo pipefail

for mode in 0 1; do
  CUDA_VISIBLE_DEVICES=0 \
    "$BUILD_DIR/cuPHY/examples/srs_bfw/cuphy_ex_srs_bfw" \
    --bfw "$REFERENCE/GPU_test_input/TVnr_9890_BFW_gNB_CUPHY_s0.h5" \
    --ml-config /tmp/ml_bfw_alpha_config.yaml \
    --mode "$mode" --iterations 1 --output "mode-${mode}.h5" \
    2>&1 | tee "mode-${mode}.log"
done
```

The existing `--output` option prefixes the supplied basename with `bfwDebug_`.
It is not an absolute output path; use the capture directory as the working
directory. Omit `--srs` so the native run uses the TV's stored channel estimates.
The comparator also rejects captured channel buffers that differ from the TV.

An existing message about skipping legacy rZF coefficient checks does not
constitute MI validation. Continue with the offline comparison. No
`--mlbf-reference` option is used or added.

## Compare and gate

Use a Python interpreter with NumPy and h5py. The `aerial_lls` environment already
supplies these dependencies:

```bash
cd "$SDK/simulators/lls"
mi_status=0
for mode in stream graph; do
  index=0
  if [ "$mode" = graph ]; then index=1; fi
  uv run --no-sync python "$SDK/cuPHY/test/ml_bfw/compare_ml_bfw_mi.py" \
    --reference-tv "$REFERENCE/GPU_test_input/TVnr_9890_BFW_gNB_CUPHY_s0.h5" \
    --cuda-output "$CAPTURE/bfwDebug_mode-${index}.h5" \
    --mode "$mode" --report "$CAPTURE/mi-${mode}.json" || mi_status=1
done
test "$mi_status" -eq 0
```

Every group and every PRG must be present. UE membership and ranks come from
the TV layer map, including mixed-rank and noncontiguous layer order. The
consumer checks the captured group metadata, complete layer mappings and channel
buffers before scoring. Captures retain the legacy 16 layer-map columns and add
`ueGrpChEstInfoBufIdx<N>` and `ueGrpChEstUeLayerIdx<N>` arrays covering every layer
of each group. Older captures without these arrays are supported only when every
required legacy mapping column is present; regenerate captures for groups with
more than 16 layers.

Reference MI uses uncompressed `bfwMlUeGrp<group>` weights. Received MI uses
the native output decompressed from BFP9. Both use the same H, UE/layer map
and PRG allocation; the reference is not compressed or decompressed for scoring.
For each PRG, both precoders are independently normalized by
`sqrt(sum(abs(V)**2) + 1e-10)`. The literal stored channel is used as `H.T @ V`,
without conjugating H or applying additional SNR scaling. With noise variance
1, each UE's layers are jointly decoded and other UEs are interference:

```text
Q_u = A_uu A_uu^H
R_u = I + sum(v != u) A_uv A_uv^H
MI_u = (logdet(R_u + Q_u) - logdet(R_u)) / log(2)
mean_MI = mean_over_PRGs(sum_over_UEs(MI_u))
loss_percent = 100 * (mean_MI_PyTorch - mean_MI_CUDA) / mean_MI_PyTorch
```

Cholesky log determinants avoid an overflowing determinant ratio. Units are
bits/channel use. Each group passes when `loss_percent <= 1`; a CUDA gain
passes regardless of its magnitude. The gate is applied to the mean over all
PRGs, not separately to each PRG. Groups are gated separately so one group's
gain cannot hide another group's loss. Numerical failures do not stop later
groups; invalid data or incomplete coverage stops execution.

Exit status is **0** for PASS, **1** for numerical FAIL, or **2** for invalid or
incomplete input. JSON reports retain per-PRG/per-UE MI, mean values, loss,
coverage, selected reference datasets, input hashes and an independent relative
coefficient L2 diagnostic between the uncompressed reference and decompressed
received weights.
Passing MI does not establish coefficient agreement. The report does not assign
a coefficient PASS from an MI result or change any coefficient tolerance.

For another TV, generate it using the same model package and use its complete
BFW file with a separate capture/report directory. The comparator does not
hard-code TV IDs or reproduce cuPHY's routing policy. Ensure the native route
and references match; it does not convert an ML reference into a fallback
reference. For mixed output, MU groups use `bfwMlUeGrp*`; SU groups use
uncompressed classical `bfwBuf*`. The CUDA output is decompressed before scoring.
Whole-invocation rZF fallback is covered by the unit-test
entry point's existing coefficient checks, rather than a PyTorch MI comparison.

## Existing unit-test entry point

After provisioning matching reference TVs and the native runtime, run:

```bash
export VECTORS=/path/to/provisioned/reference-tvs
mkdir -p /tmp/mlbf-unit-results
cd /tmp/mlbf-unit-results
ENABLE_ML_BFW_MI=1 bash "$SDK/cuPHY/test/cuphy_unit_test.sh" \
  -o 16 -g 0 -t "$VECTORS" -b "$BUILD_DIR/cuPHY" \
  -p "$SDK/simulators/lls/.venv/bin/python" \
  --dlbf-ml-config /tmp/ml_bfw_alpha_config.yaml
```

By default, the block runs the existing standalone MLBF, routing and classical
coefficient checks. `ENABLE_ML_BFW_MI=1` enables capture and MI comparison for
ML and mixed invocations and reserves these TVs for the standalone MLBF block.
`ENABLE_STREAMS` still selects stream-mode coverage. The runner removes the
temporary `mlbf-mi.*` directory on success, failure or a handled interruption.
MI verdicts and errors remain in the test output and are appended to
`mlbf_mi.log` in the working directory, with the TV name and processing mode.
That log survives capture cleanup and later native runs. Use the manual
capture/comparison steps above when persistent dumps and reports are needed.
Its interpreter needs NumPy and h5py.

Use model-generated TVs with separate `bfwMlUeGrp*` datasets for ML
groups. Generate ordinary classical TVs for whole-invocation fallback cases;
the ML generator does not replace ML outputs with classical references.
The entry point does not generate or replace TVs. After verified whole-invocation rZF fallback,
it retains the existing coefficient checks and does not run the ML MI gate.
Numerical MI failures are accumulated across the remaining modes/TVs and fail
the block at completion. Native execution errors, invalid data or incomplete
coverage stop the block with a nonzero status. Existing route and fallback
coefficient failures still stop immediately.

## CPU regressions

Inside the Aerial container, using the same Python dependencies:

```bash
cd "$SDK/simulators/lls"
uv run --no-sync python "$SDK/cuPHY/test/ml_bfw/test_compare_ml_bfw_mi.py"
```

These tests cover analytic joint decoding, interference, transpose convention,
power normalization, rank/layer ordering, signed BFP9 decompression, the
one-sided gate, multi-group coverage, invalid inputs and JSON exit statuses.
Shell integration tests execute the real unit-test block with a synthetic
native producer and the real comparator to verify mode coverage, failure
propagation, paths containing spaces, temporary-file cleanup and native errors.
They are also registered as the CPU-only CTest `ml_bfw_mi_comparison_tests`
when SDK tests are enabled; its Python interpreter needs NumPy and h5py.
They do not claim CUDA numerical validation. Run both actual native captures
above on the GPU server for that evidence.

## Native checker regressions

The CPU test `cubb_bfw_mi_math_cpu` also exercises the host-only group evaluator:
nonzero channel-buffer origins, PRG centering and edge clamping, UE/layer maps,
reference selection, incomplete inputs and deliberately swapped received beams.
CUDA copies and HDF5 reads remain in the benchmark's evaluation caller.

With SDK tests and MLBF enabled, run the real-benchmark regression on a GPU:

```bash
ENABLE_ML_BFW_MI=1 ctest --test-dir "$BUILD_DIR" --output-on-failure \
  -R '^cubb_bfw_mi_integration_gpu$'
```

It uses TV9904's two SU groups as the first cell and TV9890's learned MU group
as the second, checking cell-local reference names against the flattened native
group mapping. Both stream and graph modes run a passing baseline, a missing
learned-reference case that must exit nonzero, and a numerical MI failure that
must exit 1. The numerical fault replaces only a temporary TV copy's learned
reference with a higher-sum-MI zero-forcing precoder; provisioned references are
never changed. This intentionally mismatched reference is an exit-path test,
not a new acceptance reference. The test skips by default or when its GPU or
Python dependencies are absent. Once enabled, missing TV payloads or a missing
PyTorch reference fail the test. Set `ACAR_ML_BFW_MI_TEST_VECTORS` to use another
provisioned TV root.
