# Quantisation: fold, fake-quantised chain, calibration, quantisation-aware fine-tuning

The CUDA runtime evaluates a quantised version of the network: FP8 (E4M3) operators with calibrated scales, a mixed
split with some operators in fp16, hard clamps instead of the smooth ones of the trained network, FP8 formats between
the fused kernel stages. This document describes the path from a trained checkpoint to the runtime weight set
([EXPORT.md](EXPORT.md)), how to run each stage, and how it was verified.

```
trained checkpoint --fold--> flat parameters --calibrate--> post-training bundle --fine-tune--> deploy bundle --export--> runtime weights
   (train.py)        quant/fold.py        quant/calibrate.py                    quant/qat.py     (EXPORT.md)   tools/export_runtime_weights.py
                          \________ quant/chain.py: fake-quantised network (differentiable for the fine-tuning) ________/
```

One command runs the quantisation: `python qat.py --config configs/examples/qat_released.json ...` (see "Running the stages"); the steps before and after it are in [TRAINING.md](TRAINING.md#steps).

| stage | module | status |
|---|---|---|
| fold the re-parameterised blocks | `quant/fold.py` | implemented, verified |
| fake-quantised network (numerics of the runtime) | `quant/chain.py`, `quant/boundary.py` | implemented, verified |
| post-training calibration | `quant/calibrate.py`, `tools/calibrate_quant.py` | implemented, verified |
| quantisation-aware fine-tuning | `quant/qat.py`, `qat.py` | implemented, verified (real validation data and synthetic data) |
| evaluation of a bundle per PRB | `quant/estimator.py`, `eval_prb.py --bundle` | implemented |
| writing a deploy bundle from a calibration result | `quant.bundle.write_bundle` | implemented, verified |
| runtime weight export | `quant/params.py`, `quant/writer.py`, `tools/export_runtime_weights.py` | implemented, verified |

The calibration also pulls smooth clamp bounds that a barely trained network still has near +-64 inside the range that the
runtime accepts (`quant.limit_smooth_bounds`, [TRAINING.md](TRAINING.md#steps)).

Without the fine-tuning, a calibration result is a post-training-quantised network, which is less accurate than a
fine-tuned one; the released fine-tuned model costs 0.13 dB (4 PRB) to 0.53 dB (273 PRB) NMSE against the
floating-point model (see "Released recipe"; measured gains of the fine-tuning below).

## From a checkpoint to runtime weights without fine-tuning

```python
from quant import CalibrationBatch, CalibrationConfig, calibrate_network, write_bundle
from quant.fold import folded_parameters

params = {k: v.cuda() for k, v in folded_parameters(model).items()}
result = calibrate_network(params, batches, CalibrationConfig(fp16_ops=fp16_ops, boundary_modes=modes))
write_bundle("my_bundle", result.params, result.clamp, result.act_scales, result.headroom,
             result.boundary_scales, fp16_ops, modes)
```

```bash
python tools/export_runtime_weights.py --bundle my_bundle --out my_weights --hc_hi_clip 4.25
```

This post-training-quantised path was run on the released checkpoint with the 1344 calibration rows of the verification
below. The exported weight set has 401 tensors; the weight set of the released bundle has 423: the 22 additional
tensors are the known-unused tensors of the original implementation that this framework drops when loading a checkpoint
(`models/checkpoint.py`; the runtime does not read them). All 401 shared tensors have the same name, shape and storage
type; the calibrated clamp tensors (`hc_*`) are written in a different order (the file is indexed by name), and
`hc_numerics.json` is byte-identical to the one exported from the released bundle (same clamp configuration and sites).
The values differ from the released bundle because the released bundle is fine-tuned.

## Running the stages

```bash
# 1. post-training quantisation only: checkpoint -> bundle
python tools/calibrate_quant.py --config configs/examples/qat_released.json --out my_bundle \
    --train.data_version uma --model.pretrain_path <checkpoint> --model.pretrain_use_ema true
python tools/export_runtime_weights.py --bundle my_bundle --out my_weights --hc_hi_clip 4.25

# 2. calibration + fine-tuning + bundle + runtime weights in one run (outputs in <output_dir>/<log_name>/)
python qat.py --config configs/examples/qat_released.json --train.data_version uma \
    --model.pretrain_path <checkpoint> --model.pretrain_use_ema true

# 3. per-PRB NMSE of a bundle (the fake-quantised network, run outside autocast)
python eval_prb.py --bundle <run>/bundle --config <run>/config_full.json --data_version uma \
    --prb_list 4,32,64,273 --grid_plan v2
```

`qat.py` loads the checkpoint (`model.pretrain_path`), folds it, calibrates on `quant.calibration_batches` validation
batches (cropped like validation batches), prints the validation NMSE of the post-training-quantised network, fine-tunes,
prints the validation NMSE of the fine-tuned (EMA) network, writes `<run>/bundle` (headroom recomputed for the
fine-tuned weights) and `<run>/weights`. The settings are the `quant` section of the config
([CONFIG.md](CONFIG.md#quant)) and the usual `train` / `opt` / `sched` sections.

## Fold

```python
from quant.fold import folded_parameters
params = folded_parameters(model)         # {name: fp32 tensor}; moved to the GPU for the next stages
```

The parallel block-dense branches of each `RepBlockDense` are summed into one convolution (`<block>.dense.weight`).
The function does not modify the model.

## The fake-quantised chain

`quant.chain.QuantizedChain` evaluates the deployed network as twelve explicit stages on the flat parameter dictionary of
a deploy bundle (stage list and tensor sizes in the module docstring). It reproduces the numerics of the runtime in fp32
arithmetic:

* **Clamp sites** (`ClampConfig`): the power normalisations, the residual guards of the attention blocks and the gated
  feed-forward clamp are `smooth` (square-root corners) or `hard` (`max(min(alpha * v + beta, hi), lo)`, per-channel
  calibrated bounds `hc_*`). `poly` sites, folded normalisations and hard replacements of the soft-clamp sites raise
  `NotImplementedError`.
* **FP8 operators**: the input of each quantised operator is rounded to E4M3 with its calibrated power-of-two activation
  scale; its weight is rounded to E4M3 with a per-output-channel scale `amax / 448` times a power-of-two accumulator
  headroom. Operators listed in `fp16_ops` (the *mixed split*) stay unquantised.
* **Boundary formats** (`abi8` modes string): between fused kernel stages the activations are FP8 codes. Mode `pt` is a
  per-tensor power-of-two scale; mode `qop` makes the producer emit exactly the FP8 input of its consumer (the consumer
  reads the codes directly). For the clamped consumer-native boundaries the consumer quantises `clamp(affine(T)) / scale`
  itself, so the boundary tensor is unchanged. The folded epilogue of the last producer (`p2_fold`) is not supported.
* **Geometry**: replicate padding of the attention windows, a per-sample key mask from the allocation (`key_range`) and
  a variable grid height `H` (multiple of 64; `forward_core` pads like the network core and processes the symbols
  independently).

```python
from quant import load_bundle
from quant.chain import QuantizedChain, key_range

chain = QuantizedChain.from_bundle(load_bundle("my_bundle", device="cuda"))
stages = chain(x0, keys=key_range(reliability_mask, pad_top))   # {"E": ..., "S0": ..., "Y": ...}
y = chain.forward_core(x, reliability_mask)                      # drop-in for the network core, [B, 8, F, T]
```

`QuantizedChain(..., quantize=False)` evaluates the network without any FP8 rounding; `chain.observer` receives the
clamp-site inputs, operator inputs, accumulators and raw boundaries (used by the calibration).

### Verification

Against the original implementation's reference chain, run on the same inputs and the released deploy bundle (real
validation data, exactly centred bands on both sides of the comparison, replicate padding, edge-ramp mask, 32 sample rows per batch):

* **Stage by stage**: all 13 stage boundaries (`E, D, S0, S1, S2, PS0, U0, PS1, U1, PS2, U2, DS2, Y`) are bit-identical
  (max |difference| 0.0, 100 % equal elements) at 4, 31, 64 and 273 PRB. The comparison is sensitive: leaving out the key
  mask, quantising the fp16-split operators or dropping the boundary quantisation each moves the output by 0.03 to 5.
* **End to end**: per-PRB NMSE of the chain against the bit-exact emulation of the runtime (same inputs, same
  post-processing, 96 to 192 samples per PRB):

| PRB | grid rows | chain (dB) | runtime emulation (dB) | difference (dB) |
|---|---|---|---|---|
| 4 | 192 | -11.0931 | -11.0849 | -0.0082 |
| 31 | 192 | -13.8524 | -13.8478 | -0.0046 |
| 64 | 384 | -14.9675 | -14.9684 | +0.0009 |
| 273 | 1664 | -16.5127 | -16.5088 | -0.0039 |

The absolute NMSE values depend on the small validation subset (mixed SNRs, quantised weights of the released bundle);
only the difference is meaningful. The emulation runs on a GPU other than the one the runtime was
developed for, where bit-exactness to the runtime is not claimed, so the differences are an upper bound of the numerics
gap of the chain.

## Calibration

```python
from quant import CalibrationBatch, CalibrationConfig, calibrate_network

batches = [CalibrationBatch(x0, (first, last)) for x0, first, last in rows]    # [B, 8, H] on the padded grid
result = calibrate_network(params, batches, CalibrationConfig(fp16_ops=fp16_ops, boundary_modes="S2:qop,..."))
# result.params, result.clamp, result.act_scales, result.headroom, result.boundary_scales
```

1. **Clamp bounds**: the smooth clamps are replaced by hard ones. For every linear site (`nonlinear_sites` keep their
   smooth form) `max(min(alpha * u + beta, hi), lo)` is fitted per channel to the smooth output on random samples
   (Adam, 600 steps); the affine of a normalisation is folded into its weight and bias. The final normalisation keeps its
   trained bounds as hard bounds.
2. **FP8 scales**: per operator input a power-of-two activation scale with the smallest quantisation MSE, then a
   power-of-two accumulator headroom per output channel such that the largest accumulator on the calibration batches
   stays below 2048 (fp16 accumulation in the runtime), iterated to a fixed point; the headroom is then balanced with the
   activation scale and searched again.
3. **Boundary scales**: per-tensor (`pt`), per-channel (`pc`) and per-channel power-of-two (`pc2`) MSE-optimal scales of the
   raw boundary tensors.

Calibration batches are rows of the padded grid with their allocated key range; use several allocation widths on the
grids of the plan, as the deployment sees them.

### Verification

The calibration was compared with the original implementation's calibration on the same folded parameters and batches
(1344 rows of validation data at 4, 31, 64 and 273 PRB):

* On a set small enough for neither side to subsample randomly (224 rows) the results are **identical**: all 40
  activation scales, all 5376 headroom channels, all 44 calibrated clamp tensors and all boundary scales (`pt`, `pc`,
  `pc2`).
* On the full 1344 rows both sides subsample randomly (the original does not seed its generators; the framework does, so
  its result is reproducible): all 40 activation scales are identical, about 1 % of the headroom channels (54 of 5376 in this run) differ by one
  power of two, 2 of 10 per-tensor boundary scales differ by one power of two, and the first normalisation's bounds
  differ (rel. 5 to 15 % of their range) with the same fit error (1.35 % relative RMS).

## Quantisation-aware fine-tuning

`quant.qat.QuantizedNetwork` is the chain as an `nn.Module`; `QATLightningModule` is the framework's training module
(variable-PRB cropping, loss, validation with the EMA weights, scheduler) with that network in place of the
floating-point one, so the data pipeline, loss, optimizer, learning-rate schedule, EMA and CSV logs are those of
`train.py`.

* **Differentiable chain** (`QuantizedChain(..., differentiable=True)`): the roundings to FP8 (activations, weights at
  every step with the scales of their current values and the fixed accumulator headroom, boundaries) pass gradients
  straight through; the approximate softmax of the attention keeps its approximate value in the forward pass and takes
  the gradient of the exact (masked) softmax. The forward values are bit-identical to the verified chain.
* **Trained**: all floating-point parameters of the deployed network except the normalisation statistics and the
  smooth-clamp parameters of sites that run hard; the calibrated clamp bounds (`hc_*`) are an own optimizer group without
  weight decay (`quant.learn_bounds`, `quant.bounds_lr_mult`). **Frozen**: the activation scales and the boundary scales.
* **Precision**: fp32 (`precision=32`); autocast would change the arithmetic of the chain.
* **After the fine-tuning**: the EMA weights are taken, the accumulator headroom is searched again on the calibration
  batches, and the bundle is written (`quant.bundle.write_bundle`).

### Verification

*Gradient checks* (`tests/test_qat.py`): the exact softmax with masked keys against finite differences (`gradcheck` in
float64); the rounding has an identity gradient and the forward value of the rounding; on a small network the gradients
of all trainable parameters are finite and a few optimizer steps decrease a regression loss; the differentiable network
equals the verified chain bit for bit (also on the released bundle).

*Real validation data* (the released model's checkpoint, calibration on 640 validation samples at 4, 10, 32, 64, 128 and
273 PRB, 3000 AdamW steps of one 16-sample batch at lr 1e-4 cosine to 1e-6, EMA 0.999, clamp bounds trained, mixed split
and boundary modes of the released recipe; NMSE in dB averaged per sample over 192 validation samples that are disjoint
from the training rows, exactly centred bands on the grids of plan 1):

| PRB | floating point | post-training quantisation | fine-tuned (EMA) | gain of the fine-tuning | exported bundle |
|---|---|---|---|---|---|
| 4 | -18.384 | -17.918 | -18.063 | 0.145 | -18.062 |
| 31 | -20.190 | -19.804 | -20.080 | 0.276 | -20.068 |
| 64 | -22.284 | -21.315 | -21.651 | 0.336 | -21.649 |
| 273 | -23.740 | -22.127 | -22.785 | 0.658 | -22.784 |

The fine-tuning closes 31 % (4 PRB) to 72 % (31 PRB) of the loss of the post-training quantisation and improves every
PRB; the exported bundle (headroom recomputed) agrees with the fine-tuned network to 0.011 dB. This short fine-tuning
(3000 small steps) is far shorter than the released recipe, so the remaining gap to the floating-point model is larger
than that of the released bundle.

*Synthetic data* (`tools/make_example_dataset.py`, 48 training samples, 8 validation samples, the released model's
checkpoint, 8 epochs of 6 steps): the training loss decreases every epoch (-0.0190 to -0.0205); the validation NMSE
(8 samples) improves in the first epoch (-21.84 to -22.27 dB) and drifts back to -21.61 dB afterwards, as expected when
a model is fine-tuned on 48 synthetic samples. Run end to end (`qat.py`), the bundle and the runtime weights are
written; the exported `params.idx` has the 401 tensors that the framework exports, with the names, shapes and storage
types of the shipped weight set (which has 22 more, the unused legacy tensors).

### Compute budget

Measured on one GH200 (fp32 chain, 874,600 trainable parameters), one forward and backward pass of a micro-batch of 128
samples (two DMRS symbols each) with the per-grid time and peak memory:

| grid rows | time per step | peak memory |
|---|---|---|
| 192 | 0.07 s | 1.0 GiB |
| 384 | 0.07 s | 1.9 GiB |
| 768 | 0.07 s | 3.7 GiB |
| 1638 | 0.10 s | 7.8 GiB |

Calibration of 240 batches (7,680 rows) took 67 s. The released recipe (25 epochs of 1000 steps with
4 accumulated micro-batches, i.e. up to 100,000 micro-batches) is about 2 to 3 hours of pure compute at these rates,
plus the data pipeline; this is an estimate from the measured step time, not a measured run. The short real-data
fine-tuning above (3000 steps of 16 samples) took 261 s.

## Pad mode

A network trained with `type_aware` (or `edge_pair`) padding ([TRAINING.md](TRAINING.md#two-stage-training-from-scratch-with-type-aware-padding))
is quantised with the same padding in the fine-tuning and in the evaluation of the bundle, so the quantised
network is trained and scored on the inputs that the runtime must produce for it:

* **Fine-tuning and its validation** use `train.random_freq_crop_pad_mode` (the QAT training module is the framework's
  training module). The `qat_released.json` run with `--train.random_freq_crop_pad_mode type_aware` uses `type_aware`; the data set supplies the per-sample CDM flag
  from the entry mode.
* **Calibration** uses `quant.calibration_pad_mode`; `null` (the default of every config) follows the training pad mode,
  the `type_aware` recipe sets `--quant.calibration_pad_mode replicate`: the post-training calibration stayed with replicate
  padding (it was not CDM-aware). Choose `type_aware` to calibrate on the padding of the fine-tuning; this was not
  compared.
* **Evaluation of the bundle**: `python eval_prb.py --bundle <run>/bundle --config <run>/config_full.json --pad_mode type_aware ...`
  ([EVAL.md](EVAL.md)). Without `--pad_mode` the bundle is scored with `replicate`.

```bash
python qat.py --config configs/examples/qat_released.json --train.log_name qat_type_aware \
    --train.random_freq_crop_pad_mode type_aware --quant.calibration_pad_mode replicate \
    --model.pretrain_path experiments/stage2/checkpoints/latest_epoch.ckpt --model.pretrain_use_ema true
python eval_prb.py --bundle experiments/qat_type_aware/bundle --config experiments/qat_type_aware/config_full.json \
    --data_version uma --prb_list 4,16,32,64,128,273 --grid_plan v2 --pad_mode type_aware
```

The runtime weights written by `qat.py` do not contain the padding: the cuPHY CUDA wrapper applies it, edge-pair padding
for CDM layers and replicate for SIMO / FDM layers, which matches a `type_aware` bundle (deployment note in
[TRAINING.md](TRAINING.md#deployment-note)).

## Released recipe

The released bundle was produced from the folded checkpoint of the floating-point model by calibration and a
quantisation-aware fine-tuning with these settings; `configs/examples/qat_released.json` has them (data: the framework's
`uma` data version, whose registration is that of the released training recipes):

| parameter | value |
|---|---|
| fine-tuning | 25 epochs of 1000 batches |
| learning rate | 1e-4 cosine to 1e-6, no warm-up |
| batch | 128, 4 gradient-accumulation steps |
| EMA | 0.999 |
| seed | 911 |
| trained | all parameters; the clamp bounds in their own group without weight decay; activation and boundary scales frozen at the calibrated values |
| quantised operators | 28 FP8 operators and 14 operators in fp16 (the mixed split: the whole first encoder attention block, the skip-connection layers of the two last decoder stages, the up-projection and the gated feed-forward of the last decoder stage) |
| boundary modes | `S2:qop,PS0:qop,U0:pt,PS1:qop,PS2:qop` |
| clamp numerics | `pn` and `guard` hard, `gmc` smooth; seven sites smooth |
| cost of the quantisation | 0.13 dB (4 PRB) to 0.53 dB (273 PRB) NMSE above the floating-point model on the main validation set |

## Numerics note: the "fp32 accumulation" of the block-dense convolution

`BlockDenseLocalMix(fp32_accum=True)` runs its matrix product in fp32 and, in this framework, shields it from
autocast (`torch.autocast(enabled=False)`), so it is a true fp32 accumulation. The original implementation did not shield
it: under autocast (as its evaluations ran) the product executes as an fp16 matrix multiplication. The two differ by one
fp16 rounding in some elements of that layer and therefore by about 0.4 to 1.7 % of the output amplitude after the
network (the approximate-exp softmax amplifies the rounding differences), but by at most 0.002 dB in NMSE per PRB on real
data (4, 31, 64 and 273 PRB; the original's own folded-versus-unfolded difference is 0.002 dB). With the shield removed
and the deployment numerics of `eval_prb.py --fp16_accum` the framework reproduces the original bit for bit. The
fake-quantised chain above is not affected (it runs outside autocast, in fp32).

## Not covered

* A full-length run of the released recipe: it was not run (the framework's `uma` data set is not generated here); the
  short real-data run above and the synthetic run exercise every stage.
* `poly` clamp sites, folded normalisations, the folded epilogue of the last boundary producer, and a bit-exact
  emulation of the runtime arithmetic.
