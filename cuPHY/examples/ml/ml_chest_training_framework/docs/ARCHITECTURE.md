# Model architecture

`models/chest_net.py:ChestEstimator` with the defaults of `configs/model.py:ModelConfig`
(the released architecture). Building blocks are in `models/swin.py` (window attention),
`models/blocks.py` (conv-GeGLU, patch merging / splatting, skip fusions, stages) and
`models/layers.py` (convolutions, norms, block-dense convolution).

## Input and output

The network estimates the channel of **one Tx layer at one DMRS symbol** across all 4 Rx
antennas:

| tensor | shape | content |
|---|---|---|
| input | `[B, 8, F, 1]` | LS estimate at the layer's DMRS sub-carriers; channels Re0..Re3, Im0..Im3 (Rx antennas); F DMRS sub-carriers of the band (6 per PRB, up to 1638) |
| output | `[B, 8, F, 1]` | channel estimate at the same DMRS sub-carriers |

A layer's DMRS occupies every other sub-carrier (comb 0 = even, comb 1 = odd; per-layer
"pilot SC parity"). In training the target is the true channel on that comb. In inference
mode (`forward(..., raw_input=True)`, used by `eval_prb.py`) the model takes the complex LS
estimate `[B, F, P, R, T]`, folds the P layers into the batch, and returns `[B, R, P, 2F, T]`
on the full sub-carrier grid: the network output on the layer's comb, the other comb filled by a
4-tap Catmull-Rom midpoint `(-y0 + 9y1 + 9y2 - y3) / 16` (placed according to
`pilot_sc_parity`).

**Normalisation.** The input is divided by its RMS (per sample and layer, over antennas,
sub-carriers and symbols); the estimate is scaled back by the same factor. During training the
RMS is computed over the allocated band only; in inference mode over the whole padded grid,
as in the CUDA runtime.

**Padding.** F is padded (replicate, centred) to a multiple of 64 = the total frequency
down-sampling (2 x 4 x 4 x 2), so variable allocation widths run on a few fixed grids (192, 384,
768, 1664 DMRS sub-carriers in training; see [EVAL.md](EVAL.md)). The CUDA runtime places the
allocation at the centred start rounded down to a whole PRB, `((F - 6N) // 12) * 6`, and
`eval_prb.py` uses the same rule, so the offline per-PRB numbers match the deployed placement.
Training places a band on the same whole-PRB boundaries: the start is drawn in PRBs (`start = k * 6`
DMRS sub-carriers, for every sampler mode), never at an exact centre, so every start that evaluation
or the runtime uses (a multiple of 6) is one the model has been trained on. A start inside a PRB
would change the CDM pilot phase seen by the model. `tests/test_placement.py` checks both rules.

## Network

```
x [B,8,F]          LS, 8 = 4 Rx x (Re, Im)                       (time axis of size 1 omitted)
 |  even/odd sub-carrier split (space-to-depth x2)               [B,16,F/2]
 |  de-spreading block: PN -> conv3 -> 1x1 -> hard-swish (+res) ---------------------------+ d [16,F/2]
 |  body: block-dense conv3 16->32 -> 1x1 -> hard-swish          [B,32,F/2] ------------+  |
 v                                                                                      |  |
 L0  Swin  C32  2 heads x 16, window 16, MLP x2      ---skip0--------------------+      |  |
     patch merging x4 -> C64                         [64,F/8]                    |      |  |
 L1  conv-GeGLU C64, block-dense 25 taps            ---skip1--------------+     |      |  |
     patch merging x4 -> C128                        [128,F/32]           |     |      |  |
 L2  Swin  C128  6 heads x 16, window 16, MLP x2     ---skip2-------+     |     |      |  |
     patch merging x2                                [128,F/64]     |     |     |      |  |
 BN  conv-GeGLU C128, block-dense 19 taps                           |     |     |      |  |
 D2  patch splatting x2 + skip fusion (GeGLU)        [128,F/32] <---+     |     |      |  |
     Swin C128, 6 heads, window 32 (shift 16), MLP                        |     |      |  |
 D1  patch splatting x4 -> C64 + coarse skip fusion  [64,F/8]  <----------+     |      |  |
     conv-GeGLU C64, block-dense 25 taps                                        |      |  |
 D0  patch splatting x4 -> C32 + coarse skip fusion  [32,F/2]  <----------------+      |  |
     Swin C32, 2 heads, window 16 (shift 8), GeGLU FFN                                 |  |
 embedding skip: GELU(PN(dec + g * embed))           [32,F/2]  <-----------------------+  |
 head: 1x1 32->16, concat d -> conv5 GeGLU 32->16    [16,F/2]  <--------------------------+
       patch splatting x2 -> 8 channels              [8,F]  -> crop padding -> y
```

**De-spreading embedding** (`DespreadEmbedding`). The even/odd split packs adjacent DMRS
sub-carriers into channels. With frequency-domain OCC (CDM) such a pair carries
`h1 + h2, h1 - h2`, with FDM two samples of one channel, so the following convolution can
de-spread CDM layers without a CDM/FDM flag. Its output `d` (16 channels at F/2) also feeds the
output head directly. All embedding convolutions are identity-initialised.

**Encoder / decoder.** Three levels with channels 32 / 64 / 128 and frequency down-sampling
4 / 4 / 2 by patch merging (space-to-depth + 1x1 conv); the decoder mirrors it with patch
splatting (1x1 conv + depth-to-space). Levels 0 and 2 use Swin blocks, level 1 and the
bottleneck use conv-GeGLU blocks:

* **Swin block** (`SwinBlock`): `x + Attn(PN(x))`, `x + FFN(PN(x))`, each followed by a
  learnable smooth clamp of the residual stream. Window attention runs along frequency in
  non-overlapping windows of 16 or 32 tokens (head size 16), with a relative position bias and a
  learned per-head query scale. The softmax uses an fp16 approximate exponential (bit-exact
  with the inference kernel, no row-max subtraction); training back-propagates through the exact
  softmax. Decoder windows are shifted by half a window. FFN: Linear-GELU-Linear (x2), or GeGLU
  in the last decoder stage.
* **conv-GeGLU block** (`ConvGeGLUBlock`): `x + W_out(soft_clamp(v * GELU(g)))` with
  `[v | g] = W_pw(BlockDense(PN(x)))`. `BlockDense` is a k-tap frequency convolution whose channel
  mixing is block-diagonal (16-channel blocks), between a depthwise and a dense convolution.
* **Skip fusions** (`PatchSplatting`): the upsampled feature and the encoder skip are
  concatenated and power-normalised, then
  - level 2: block-dense conv (33 taps, dilation 2) -> 1x1 GeGLU -> soft clamp -> grouped conv3;
  - levels 1 and 0 ("coarse"): space-to-depth x4 -> block-dense reduce (33 / 15 taps) ->
    1x1 GeGLU (level 1) or 1x1 conv (level 0) -> block-dense expand -> depth-to-space x4.

**Attention key mask.** With `use_allocation_attention_mask` the model receives the allocated
band, `allocation_mask` `[B, F]` (training) or the edge-ramp `reliability_mask` `[B, 1, F]`
(inference, positive inside the band). It is binarised, zero-padded like the input and
max-pooled to each stage's resolution (a token is valid if any of its sub-carriers is); keys at
invalid tokens are excluded from every Swin softmax. Convolutions see the padded values.

**Normalisation layers** are power norms with running second-moment statistics (no mean
subtraction), i.e. a fixed per-channel affine at inference, followed by a learnable smooth
saturation in the 2-D variant.

**Re-parameterised block-dense convolutions.** Each conv-GeGLU block trains three parallel
block-dense branches with 25 (19 in the bottleneck), 9 and 1 taps and sums them. The sum is
linear, so the branches fold exactly into one block-dense convolution with the largest kernel
(`RepBlockDense.fold()`) for deployment.

**fp16 islands.** Training uses fp16 autocast; a few sensitive operations (norm statistics,
smooth clamps, the shift of the position bias) run in fp32. `set_fp16_islands(True)` (enabled by
`train.py` for validation, and by `eval_prb.py --fp16_accum`) runs them in fp16 in eval mode,
together with FP16 GEMM accumulation, matching the all-fp16 inference engine.

## Size and compute

**Training vs deployment.** The numbers depend on whether the re-parameterised block-dense
convolutions are unfolded or folded:

- **Training and PyTorch evaluation** (this framework, `train.py` and `eval_prb.py`): the
  3 `RepBlockDense` modules always run all their branches (kernels 25/9/1, bottleneck 19/9/1),
  in both `train()` and `eval()` mode — the framework never folds them itself.
- **Deployment** (CUDA runtime, after `RepBlockDense.fold()`): each module is one block-dense
  convolution with the largest kernel.

| | unfolded (training / PyTorch eval) | folded (deployment) |
|---|---|---|
| parameters | 907,216 | 865,744 (−41,472) |
| GFLOPs @ 192 / 256 / 384 / 768 / 1664 rows | 0.0232 / 0.0296 / 0.0423 / 0.0845 / 0.1788 | 0.0221 / 0.0281 / 0.0401 / 0.0801 / 0.1692 (−5%) |

Folding is exact in arithmetic (per module, max difference ~5e-6 in fp32); end to end under fp16
autocast the folded network differs from the unfolded one by ~1% relative RMS (fp16 rounding of
the changed summation order), so compare deploy-side numbers with a folded model. Report the
unfolded numbers for training cost and the folded numbers for inference cost.

Unfolded model, 907,216 parameters (+ 4,992 elements of norm statistics):

| module | parameters |
|---|---|
| embedding + embedding skip | 3,816 |
| encoder (3 levels) | 247,180 |
| bottleneck | 109,700 |
| decoder (3 levels) | 540,568 |
| head | 5,952 |

Compute of the unfolded model per DMRS symbol and layer (one sample), counted with
`torch.utils.flop_counter` (matrix multiplications and convolutions; FLOPs = 2 x MAC;
element-wise operations not counted; folded numbers in the table above):

| grid (DMRS sub-carriers) | 192 | 256 | 384 | 768 | 1664 (273 PRB) |
|---|---|---|---|---|---|
| GFLOPs | 0.023 | 0.030 | 0.042 | 0.085 | 0.179 |

## Deployment with the CUDA runtime

The CUDA inference runtime of the ML ChEst model is in `cuPHY/src/cuphy/ml_chest` (see its
[README](../../../../src/cuphy/ml_chest/README.md)); its model contract and inference grids are
documented there. The runtime is built against a weight set of FP8 weights and scales
(`params.bin`, `params.idx`, `hc_numerics.json`). A checkpoint trained here is used for deployment
after folding the re-parameterised block-dense convolutions (`RepBlockDense.fold()`, see above) and
quantisation; `eval_prb.py` evaluates the floating-point model on fixed padded grids (`--grid_plan`,
[EVAL.md](EVAL.md)) to match a given set of inference grids. `tools/export_runtime_weights.py`
writes the weight set from a quantised *deploy bundle*; the formats and the export are described in
[EXPORT.md](EXPORT.md). The stage that produces the bundle from a trained checkpoint is part of the framework: the
block folding (`quant/fold.py`), a fake-quantised reference of the deployed network (`quant/chain.py`), the
post-training calibration (`quant/calibrate.py`), the quantisation-aware fine-tuning (`qat.py`, `quant/qat.py`) and the
writer of the bundle (`quant/bundle.py`); see [QAT.md](QAT.md).
