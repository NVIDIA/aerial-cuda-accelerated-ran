# ai-ran F10 PUSCH channel-estimation model

This optional model uses the PUSCH channel-estimation callable interface.
Core Aerial LLS imports no model package and loads no weights. The stable
import path is `ml.chest.airan`.

The packaged checkpoint is `F10-epcdm-mx2cqat-ep25`, using ai-ran revision
`79a421feed416334d24d23601b5287007669d7ec` and bundle directory
`experiments/arch_mlchest_bucketF10_epcdm_mx2cqat_ep25/bundle`.
This is the upstream experiment label, not an assigned release number.
The manifest records the exact payload hashes and numerical contract.

From `simulators/lls/` on a CUDA host:

```bash
git lfs pull
uv sync --locked --extra dev
uv run --no-sync python -m ml.chest.airan.generate 7999 \
  --backend qat_spec --output-dir /tmp/pusch-variants/7999-F10
uv run --no-sync pytest tests/integration/ml_chest
```

```python
from ml.chest.airan import EstimatorModel
from aerial_lls.regression.ml_tv_generators import gen_ml_tv_pusch

model = EstimatorModel(backend="qat_spec", device="cuda:0")
artifacts = gen_ml_tv_pusch(
    7999, output_dir=variant_dir, channel_estimator=model.estimate
)
```

Choose an existing PUSCH catalog case and a separate output directory for
each case/model variant. The model's routing rules apply within HARQ and
persistent workflows as well.

## Backends and preprocessing

- `qat_spec` (default): the executable PyTorch FP8 QAT specification with
  FP32 arithmetic and the configured FP16 islands.
- `mxkn`: launch-by-launch CUDA arithmetic emulation. It builds
  `vendor/mxkn/mxkn_prims.cu` with `nvcc` for the current GPU and caches
  the library under `$XDG_CACHE_HOME/aerial_lls/mxkn`. Its MMA rounding
  model was fitted on compute capability 12.x.

Both backends require CUDA and return estimates at the LS pilot scale,
on the pilots' device and dtype.

F10 uses plan1 (192/384/768/1664 pilot rows) and a whole-PRB-aligned band
start. A layer with an active frequency-domain OCC partner (`port xor 1`)
uses repeated edge pairs, preserving the alternating CDM pattern.
SIMO and FDM layers replicate the single edge value. Both backends include
the selected padding in the window RMS. The model receives no extra type channel.

The upstream bundle clips the final head's `hc_hi` from 4.3671875 to 4.25
for the CUDA GELU polynomial domain. Its three runtime payloads are copied
verbatim, and the transformation is recorded in the manifest. The FP8 state
and ABI8 scales are unchanged from the original F10 deployment.

The manifest pins the matching F10 parameter export at native revision
`70810d6ef030ff705f37e653f9beb6d55f4d85e1`; conversion is checked against
its parameter-blob hash. Native execution also requires a wrapper supporting
type-aware CDM padding. `native_compatibility.status` remains `unqualified`:
parameter identity alone does not establish wrapper/model parity.

## Fallbacks

Outside the manifest's routing rules, `model.estimate` returns None to
select the configured built-in estimator and emits a warning. Limits cover
DMRS occasions, layers, receive antennas, PRBs, maxLength, DMRS type,
transform precoding and per-PRG estimation.

Without CUDA, generation fails unless `--allow-mmse-fallback` is passed.
An MXKN build failure falls back to `qat_spec` with a warning;
`--strict` makes that failure an error.

## Outputs

Generation writes standard UE/gNB/FAPI vectors and `generation.json`.
The model CLI also copies LS diagnostics to `reference_ml_chest_H_LS_est<g>`,
records the executed backend in `ml_chest_backend`, and writes
`ml_chest_generation/TC<case>.json`. The per-case record identifies the
checkpoint, upstream revision, wrapper padding, contract, tensor/source hashes
and native compatibility, together with each backend or built-in outcome.

## Sources and artifacts

`PROVENANCE.json` distinguishes the existing inference subset's source
revision (`631dac6eb1f86840aa1340d56e0d673f2e070eff`) from the new F10
checkpoint and upstream wrapper adaptation. The runtime payload consists
only of `hc_params_qat_clip425.pt`, `fp8_state_qat.pt` and `abi8_scales_init.pt`.
Loading verifies their hashes and the packaged inference-source hashes.

The independent F10 reference at `tests/fixtures/ml_chest/golden.pt`
records its source and payload identity. It covers SIMO, CDM and FDM inputs,
all plans, narrow bands and deployment-parameter conversion.

The unused training `launch_config.json` is omitted: inference consumes
the explicit manifest contract and HC configuration. All remaining vendor
modules are used by an inference backend or its parameter conversion.
Training checkpoints and the unused numerics-initialization payload are
not packaged.
