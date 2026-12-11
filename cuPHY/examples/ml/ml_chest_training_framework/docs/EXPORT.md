# Runtime weight export

The CUDA runtime of the model (`cuPHY/src/cuphy/ml_chest`) does not read a training checkpoint. It is built
against a *runtime weight set*: three files, `params.bin`, `params.idx` and `hc_numerics.json`, that hold the FP8
weights and scales of the quantised network. This document describes the path from a quantised model to these
files (`tools/export_runtime_weights.py`, package `quant/`) and the file formats.

```
trained checkpoint --(fold, calibrate, fine-tune)--> deploy bundle --(this export)--> runtime weight set
                     quant/, qat.py (QAT.md)                          quant/, tools/export_runtime_weights.py
```

**Scope.** The stage that produces the deploy bundle from a checkpoint trained with `train.py` (folding, the
fake-quantised network, the post-training calibration, the quantisation-aware fine-tuning and the writer of the bundle)
is part of the framework: [QAT.md](QAT.md). This document covers the export of a bundle to the runtime weight set.

### Folding a trained checkpoint

```python
from models import load_weights
from quant.fold import folded_parameters

load_weights(model, "experiments/my_run/checkpoints/latest_epoch.ckpt", use_ema=True)
params = folded_parameters(model)        # {name: fp32 tensor}, parallel block-dense branches summed
```

`folded_parameters` returns every parameter and buffer under the names of the deployed network
(`<block>.dense.weight` for the summed branches). On a released checkpoint all tensors shared with the original
implementation's fold are bit-identical; the original additionally carries 22 known-unused tensors that this framework
drops when loading (`models/checkpoint.py`). This dictionary is the starting point of the clamp-bound fit
(`hc_lo` / `hc_hi` ...) that the deploy bundle's `hc_params_qat.pt` adds to it.

## Usage

```bash
python tools/export_runtime_weights.py --bundle <deploy_bundle_dir> --out <weights_dir> [--hc_hi_clip 4.25|none]
```

prints the size and sha256 of the four written files (`params.bin`, `params.idx`, `params.json`, `hc_numerics.json`).
The export needs a CUDA GPU (`--device cpu` is accepted but see [Determinism](#determinism)). Python API:

```python
from quant import load_bundle, export_runtime_weights
bundle = load_bundle("deploy_bundle_dir", device="cuda", hc_hi_clip=4.25)
export_runtime_weights(bundle, "weights_dir")
```

To build the runtime with the result, point the CMake cache variable `ML_CHEST_WEIGHTS_DIR` at `<weights_dir>`
(it must contain `params.bin`, `params.idx` and `hc_numerics.json`; empty = the weights in the source tree), e.g.

```bash
bash testBenches/phase4_test_scripts/build_aerial_sdk.sh --build_dir build --cuda-archs 120 \
    --targets cuphy_ex_pusch_rx_multi_pipe ml_chest_runtimes -- -DACAR_ENABLE_ML_CHEST=ON \
    -DML_CHEST_WEIGHTS_DIR=<weights_dir>
```

(see `cuPHY/src/cuphy/ml_chest/MODEL.md` for the supported GPUs and the build). The weights are embedded into
`libml_chest_runtime.so`. `params.bin` is an LFS-tracked file in the source tree; the runtime configuration refuses
an LFS pointer file.

## Deploy bundle (input)

A directory with four files, all loadable with `torch.load(..., weights_only=True)`:

| file | content |
|---|---|
| `deploy_meta.json` | `files` (names of the three `.pt` files: `P_file`, `state`, `abi8_scales`), `fp16_ops` (comma-separated operators that stay in fp16), `abi8` (boundary modes string, see below), `p2_fold` (0/1), optional `model_variant` |
| `hc_params_qat.pt` | `{"P": {name: fp32 tensor}, "meta": {"cfg": clamp configuration, "fold": bool}}`: the trained parameters of the deployed network (state-dict names, calibrated clamp bounds `hc_lo` / `hc_hi`, ...) |
| `fp8_state_qat.pt` | `{"sA": {operator: activation scale}, "adj": {operator: [C] power-of-two accumulator headroom}}` |
| `abi8_scales_init.pt` | `{"scales": {boundary: {mode: scale}}}` for the boundaries that are not consumer-native |

`hc_hi_clip` (CLI `--hc_hi_clip`) clips the calibrated upper bound `embed_skip_feat.direct_norm._pw.hc_hi` of the skip
feature normalisation before the export. The runtime evaluates a GELU polynomial that is only valid for
`|x| <= 4.25`; a bundle with a larger bound is rejected by the runtime's parameter packing, so the CLI clips at 4.25 by default
(`--hc_hi_clip none` disables it). The clip changes the result only if the bound is actually exceeded. `qat.py` applies the clip in the
runtime weights that it writes (`quant.hc_hi_clip`, default 4.25), so `<run>/weights` equals the export of `<run>/bundle` with
`--hc_hi_clip 4.25`.

## Export steps

1. **Clamp configuration** (`quant/clamp.py`): `cfg` of the bundle gives the mode (`smooth`, `hard`, `poly`) of each
   clamp family (`pn`, `guard`, `gmc`) and the per-site overrides. Bundles with folded normalisations
   (`meta.fold = true`) are not supported.
2. **Trained parameters**: every tensor of `P` is copied, except the weights of the FP8 operators (replaced below);
   operators listed in `fp16_ops` keep their fp32 weight.
3. **Smooth-clamp constants**: for every smooth site the tensors `<site>.sm_{lo,hi,tlo,thi}` (pn sites),
   `<block>.sm_{attn,ffn}_{lo,hi,tlo,thi}` (guards), `<ff>.sm_{hi,thi}` (gated feed-forward) are computed in fp32
   (`softplus(.) + 1e-4` for the corner widths).
4. **FP8 weights** (`quant/fp8.py`): for each of the 42 quantised operators (`quant.fp8.QOPS`, in this order)
   `<op>.weight_q` (uint8 E4M3FN codes, same shape as the weight), `<op>.weight_scale` (fp32 `[C_out]`:
   `max|W_o| / 448`, times the power-of-two headroom factor of the bundle) and `<op>.act_scale` (fp32 scalar:
   the activation scale `sA`; operators that consume the same tensor share it).
5. **Boundary tensors** (`quant/boundary.py`): the activations between the fused kernel stages are exchanged as FP8
   codes. The modes string `abi8` lists the boundaries (`E D S0 S1 S2 PS0 U0 PS1 PS2 DS2`); boundaries not listed stay
   fp16. Mode `pt` is one power-of-two scale per tensor (`<b>.abi_scale`); mode `qop` makes the producer emit the exact
   FP8 input of its consumer (`<b>.abi_scale` = the consumer's activation scale, plus `<b>.abi_deq_{mul,add}` for the
   residual path of a plain affine boundary, or `<b>.abi_enc_{mul,add,lo,hi}` (and `tlo`, `thi` for a smooth clamp)
   for an encode with affine and clamp in the producer's epilogue). `p2_fold` selects the form of the `PS2` encode with
   the linear epilogue folded into one fused multiply-add.
6. **Storage types and writing** (`quant/writer.py`): uint8 stays `u8`, integers become `i32`, everything else `f32`.

## File formats

### `params.bin`

The concatenation, in the order of `params.idx`, of the raw little-endian row-major bytes of the tensors. Every
tensor starts at an offset that is a multiple of 4; the padding bytes are zero. There is no header.

### `params.idx`

Text, one line per tensor: `<name> <dtype> <offset> <ndim> <dim0> <dim1> ...` with `dtype` one of `u8`, `i32`, `f32`
and `offset` in bytes into `params.bin` (a scalar has `ndim` 0 and an empty dimension list):

```
embed.proj.v4_dn.weight f32 0 1 16
embed.proj.v4_dn.clamp_b f32 128 0
enc_stages.0.swin.block.window_attention.to_qkv.weight_q u8 ... 2 96 32
```

The files in the source tree carry a license header (lines starting with `#`) that the runtime's index reader skips;
the exporter writes none. `params.json` holds the same index as `{name: {"offset", "shape", "dtype"}}`.

### `hc_numerics.json`

JSON with the clamp configuration `cfg` (family modes and site overrides), `fold`, `fp16_ops`, `sites` and two
formula descriptions. `sites` has one entry per clamp site with `stage` (index of the fused kernel stage that
executes it), `family`, `mode`, `folded`, `consumer`, `tensors` (the parameter names of the site) and `formula`. The
runtime reads the `mode` of every site to select the kernel variants (for example the work list of the last
decoder stage requires the square-root clamp mode); `P_file` and `state` record the bundle files the set was made from.

## Verification

* **Hash.** The export is deterministic: the same bundle and device give the same `params.bin`. Compare the sha256 that
  the tool prints with the one of the weights you expect (the weights shipped in the source tree document theirs in
  `model/weights/*/PROVENANCE.md`).
* **Test.** `tests/test_export.py` (`python -m pytest tests`) tests the rounding, the weight scales, the file layout and the
  mode parsing without data, and the whole export when a reference bundle is given:

  ```bash
  ML_CHEST_TEST_BUNDLE=<bundle> ML_CHEST_TEST_PARAMS_SHA256=<expected sha256> ML_CHEST_TEST_HC_HI_CLIP=4.25 \
      python -m pytest tests -k sha256
  ```

  For the reference bundle of the released weights (model trained and quantised with the original code base) the
  exported `params.bin` is byte-identical to the released file (sha256 `56e4393405359aba4f7c60270d0839a43b489e782da99f3ff24dfd0f677141e6`),
  `params.idx` is identical apart from the license header, and `hc_numerics.json` has the same configuration, sites and
  modes (the exporter writes `stage` instead of the stage label of the original file, shorter formula descriptions and
  no `numerics` field).

### Determinism

The weight scales and codes are computed on the device of the bundle. The released weights were produced on the GPU;
on the CPU a scale can differ by one ulp, which changes some codes. Use the default `--device cuda` for weights that
are to be compared with a reference.

## Not covered

* The production of the bundle is described in [QAT.md](QAT.md); the bundle format above is the interface.
* Bundles with `poly` clamp sites at the consumer-native boundaries (`PS1` / `PS2`) and with folded normalisations
  raise `NotImplementedError`.
* A bit-exact emulation of the runtime arithmetic: the fake-quantised network of [QAT.md](QAT.md) (`eval_prb.py
  --bundle`) uses fp32 arithmetic.
