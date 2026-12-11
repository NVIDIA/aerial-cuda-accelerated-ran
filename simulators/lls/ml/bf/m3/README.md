# M3 alpha v3.6.4 beamforming model

This optional model uses the BFW callable interface. The sibling
[`example/`](../example/README.md) is an independent analytic demonstration.
Core aerial_lls imports neither package and loads no model weights.

The stable package is `ml.bf.m3`; `manifest.json` records the model version,
checkpoint and numerical contract. Version 3.6.4 replaces v3.6.2 in this package.
Previous model sources and artifacts remain available in Git history. Update
imports and generation commands from the former versioned package names to
`ml.bf.m3`.

From `simulators/lls/` inside the Aerial container:

```bash
git lfs pull
uv sync --locked --extra dev
uv run --no-sync python -m ml.bf.m3.generate <case_id> \
  --device cpu --output-dir /tmp/bfw-variants/<case_id>-ML
uv run --no-sync pytest tests/integration/ml_bfw
```

Choose an existing DL MU catalog case with explicit per-group target SNR,
64 antennas, 1..16 UEs, ranks 1..4 and at most 32 layers. Dependency-backed
cases need `--dependency-tv-dir` pointing to the existing SRS TVs.

```python
from ml.bf.m3.adapter import EstimatorModel
from aerial_lls.regression.ml_tv_generators import gen_ml_tv_bfw

model = EstimatorModel(device="cpu")
artifacts = gen_ml_tv_bfw(
    case_id, device="cpu", output_dir=variant_dir, beamformer=model.estimate
)
```

Use an existing catalog case with target SNR, or pass a typed configuration
with per-group `target_snr_db` to `gen_ml_tv_bfw`. The TV adapter requires
finite targets on the 0.5 dB FAPI grid in [-64,63] dB and exports them unchanged.
The network alone clips conditioning to [-10,40] dB. Missing targets are errors.

`EstimatorModel` follows the CUDA runtime's defaults. It rescales each UE's
channel so its mean per-element power is `10^(snr_db/10)` at the clipped target
SNR (`ACAR_ML_BFW_INPUT_SNR_SCALE=ON`), then solves with the bundle's fixed rZF
regularizer (`ACAR_ML_BFW_RZF_LAMBDA_C=0.3f`). For a runtime built otherwise,
construct it with `input_snr_scale=False` and/or `rzf_lambda_c=<c>` or
`"adaptive"`, or pass `--no-input-snr-scale` and `--rzf-lambda-c` to the CLI.
The adaptive regularizer requires the rescale off, as in the runtime build.
`MlBfwEstimator.predict` itself takes a channel already in the noise = 1
convention and does not rescale it.
The learned coefficient callable handles DL MU groups; the core retains its
ordinary classical computation for SU and UL groups.

The generated BFW file keeps the selected beamformer's outputs in `bfwBuf*`
and `bfwCompBuf*` and also appends one uncompressed learned DL MU reference as
`bfwMlUeGrp<group>`. MI validation scores those uncompressed weights against
decompressed CUDA weights using the same H,
UE/layer mapping and PRG allocation, with at most 1% relative MI loss.
No additional BFW pass is performed. Target SNR is stored in
`cuphyBfwUeGrpPrm.snrDb` and the FAPI
PDU's `snrDb`. The model generation CLI records the callable, case variant,
model version, weight hash, source hashes, `input_snr_scale` and `rzf_lambda_c`
in `generation.json`. Direct
`gen_ml_tv_bfw` callers should retain the selected model manifest with their
artifacts; the generic callable interface records the callable and case only.
See [the interface guide](../../../docs/bfw_interface.md) for generation,
output identity and callback contracts.

## Sources and artifacts

`m3` uses the alpha-fair M3 checkpoint from MLsim revision
`766bbcbb4b439081e596a066e44c31d7048ce5ce`:
`L1/bfw/mlbf/checkpoints/m3_alpha/best.pt`, SHA-256
`947fad236782477b133119125c3e9f1a9095a42e041d03ecc0635f2629965b3a`.
Its 17,993 raw FP32 parameters occupy 38 tensors. The training objective is
alpha-fairness with alpha 0.1; EMA and optimizer state are excluded.

The typed inference subset is pinned to MLsim revision
`4be1d997c186c55b794f99488d7b7b933b2950e5` under `L1/bfw/mlbf/inference/`. The manifest
records hashes for the three sources copied verbatim into this package. Source maintenance belongs upstream;
aerial_lls has no importer, source rewriter or duplicate source ZIP.
The full/GQA/LowRank custom-bundle paths remain supported.

The reference follows MLsim's `m3_alpha` defaults: two stages, an FP32 body with
tanh-GELU, `lambda = 0.3*K` rZF initialization rounded through FP16 before the
first auxiliary update, and FP32 SPD projection plus a Woodbury solve with
floored Cholesky pivots. Stage-0 physics output remains FP32. Each estimator owns
its regularizer; selecting a model changes no process-global solver setting.
SNR conditions the network and never rescales the already-scaled input channel.

`golden.pt` contains five independent references produced by the full pinned
MLsim implementation using the existing fixture channels and SNR inputs.
Their provenance records source/checkpoint hashes, reference settings, input
identity and PyTorch environment. These are new alpha-model expected outputs;
they do not reuse the old M3 model's expected precoders. Runtime needs only
weights, constructor arguments and sources; tests also verify the goldens.

Prediction comparisons use `rtol=1e-3`, `atol=1e-4` and a per-sample relative
Frobenius error limit of `1e-3` (0.10%). Drift checks reject coherent 0.5% gain
or 0.005-radian phase errors, stream reordering and nonfinite outputs. Tests
cover CPU/CUDA golden comparisons, source integrity, custom bundles, input
ownership, alpha initialization and BFW/FAPI artifact generation.

## Native deployment pairing

The companion native implementation is pinned to aerial_sdk revision
`3ed9b89167e86f2b6b0489b04fe120772a28140d`. It embeds
`cuPHY/src/cuphy/ml_bfw/weights/ml_bfw_weights_conv_h_p4_alpha.bin`, SHA-256
`74a42f053af3d616d24239a12437ba03b81bae008442feea4e69ac613d9e46bb`,
and uses the matching rZF regularizer `lambda = 0.3*K`. Consumers must include
that companion revision or an equivalent qualified alpha deployment before
using this package's generated coefficient references.

`manifest.json` records the native blob identity and all 38 native-name to
checkpoint-key mappings, in native pack order. Each raw FP32 tensor is rounded
to IEEE binary16 with round-to-nearest-even and flattened in contiguous
row-major order; there is no transpose or permutation. This reproduces all
36,932 bytes of the native `MLBFWPK1` version-1 blob, including its metadata.
The loader subsequently builds its fused QKV and padded feature views.

From `simulators/lls/`, verify the package against its pinned native blob, or add
an explicit blob from the companion checkout to compare every byte:

```bash
uv run --no-sync python tools/verify_m3_deployment.py
uv run --no-sync python tools/verify_m3_deployment.py \
  --native-weight-pack /path/to/companion/cuPHY/src/cuphy/ml_bfw/weights/ml_bfw_weights_conv_h_p4_alpha.bin
```

The pairing regression checks all tensor names and FP16 values against that
blob's fixed hash, and rejects weight drift or swapped tensor mappings.
This verifies deployment weight identity; end-to-end TV9890 runtime and latency
qualification belongs to the companion native implementation. The FP32 golden
tolerances above apply to the PyTorch reference. Native FP16/TF32 execution has
its own acceptance criteria. Legacy v3.6.3 weights are a different checkpoint
and must not be used to qualify these alpha-generated vectors.
