# Checkpoints

A run writes Lightning checkpoints to `<output_dir>/<log_name>/checkpoints/`:

| file | written |
|---|---|
| `best.ckpt` | when the aggregate `val_nmse_db` improves |
| `last.ckpt` | together with `best.ckpt` |
| `latest_epoch.ckpt` | at the end of every epoch (use this one for variable-PRB training, where the aggregate validation metric can peak early) |

Each holds the network weights without prefix in `state_dict` (next to the EMA copy
`ema_model.*` and the optimizer state) and the EMA weights in `state_dict_ema`.

```python
from models import ChestEstimator, load_weights
model = ChestEstimator(**model_kwargs)          # e.g. from config_full.json["model"]
load_weights(model, "checkpoints/latest_epoch.ckpt", use_ema=True)   # strict load
```

`init_from_ckpt` (used for `model.pretrain_path`) copies every parameter with a matching
name and shape and leaves the others at their initialisation (they form the "fresh"
parameter group, see `train.fresh_param_lr_mult`).

## Released checkpoint

The released checkpoint is the floating-point network of the ML ChEst model: the starting point of the recipes
(`model.pretrain_path`), the input of the quantisation stage ([QAT.md](QAT.md)) and a reference for `eval_prb.py`. It is
not stored in this directory.

**Where to get the current checkpoint.** The result of the quantisation-aware training is a set of `.pt` files (the
deploy bundle); the `.pt` file of the parameters (`hc_params_qat*.pt`) is what you use as the pretrain, see the next
section.

Location of the checkpoint file: **TO BE FILLED IN** (branch and path of the `.pt` file, and the command that fetches it).

<!--
Placeholder, to be filled in by the maintainers once the location is final: the branch (or the directory after the
merge request is merged) and the path of the parameter file, and, if it is stored with Git LFS, `git lfs pull`.
The file is used as `--model.pretrain_path <file>` (next section).
-->

A floating-point checkpoint in the form that `tools/slim_checkpoint.py` writes:

| property | value |
|---|---|
| contents | `state_dict` (raw weights), `state_dict_ema` (EMA weights), `epoch`, `global_step`; no optimizer state, no run paths or hyper-parameters |
| tensors | 236 per state dict, 908,624 elements (the 22 unused tensors of the original implementation are removed) |
| architecture | the `model` section of every config in `configs/examples/` (the default `ModelConfig`), grids 192 / 384 / 768 / 1664 |
| weights to use | EMA (`--model.pretrain_use_ema true`; `eval_prb.py` uses the EMA weights unless `--no_ema`) |

The quantised weights of the CUDA runtime are derived from the floating-point model with the stages in
[QAT.md](QAT.md) and [EXPORT.md](EXPORT.md).

```python
from models import ChestEstimator, load_weights
model = ChestEstimator(**model_kwargs)     # the "model" section of any config in configs/examples/
load_weights(model, "path/to/checkpoint.ckpt", use_ema=True)     # strict load
```

## Pretrain from the QAT parameter file

`model.pretrain_path` (of `train.py` and `qat.py`) and `eval_prb.py --ckpt` accept, besides
a Lightning checkpoint, the parameter file of a deploy bundle, or the bundle directory (it has a `deploy_meta.json`):

```bash
python train.py --config configs/examples/strat4_exact.json --model.pretrain_path path/to/hc_params_qat.pt
```

The file holds the folded parameters of the deployed network: the same names and shapes as
`quant.fold.folded_parameters` gives, plus the clamp bounds of the quantised network, which a training run ignores.
Loading puts each folded block-dense convolution into the largest branch of its `RepBlockDense` and zeroes the other
branches (`quant.fold.unfold_parameters`), so the network computes the function of the folded network and the extra
branches train from zero. All 907,216 parameters of the network are loaded (strict) from the file of the released
bundle. The weights were fine-tuned for the quantised chain; in the floating-point network they are within a few
tenths of a dB of the floating-point checkpoint. `use_ema` has no effect on this file. The file is read with
`torch.load(weights_only=True)`.

## Checkpoints of the original implementation

They contain 22 tensors the network never used: an unused output head `head.*` (16
parameters, 2 buffers) and one `*.window_attention.cross_kv_alpha` scalar per attention
stage, plus the training-module buffer `snr_loss_ema` in the raw weights. The loader drops
exactly this whitelist (`models/checkpoint.py`) before the strict load and logs how many keys
it dropped; any other missing or unexpected key is an error. With
`model.legacy_rng_compat: true` the model draws the random numbers those modules consumed, so
a from-scratch initialisation is identical to the original implementation.

## Slim checkpoints

```bash
python tools/slim_checkpoint.py in.ckpt out.ckpt
```

writes a weights-only checkpoint (`epoch`, `global_step`, `state_dict`, `state_dict_ema`)
without the legacy tensors, the `ema_model.*` copy and the optimizer state. The original code
base can still load it with `strict=False` (only the 22 legacy keys are reported missing).
