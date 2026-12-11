# ML ChEst — PUSCH DMRS channel estimator training

PyTorch Lightning code to train and evaluate a compact neural channel
estimator for 5G NR PUSCH DMRS. The network (`models/chest_net.py`, a frequency U-Net with
windowed-attention and block-dense convolution stages) refines the least-squares channel
estimate of one DMRS symbol across all receive antennas (~0.91 M parameters in training, 0.87 M after
folding for deployment; see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)), for any allocation width from 1 to
273 PRB; it is trained with randomly sampled allocation widths and positions.

This is the training side of the ML ChEst model; the CUDA inference runtime of the model is in
`cuPHY/src/cuphy/ml_chest` (see [its README](../../../src/cuphy/ml_chest/README.md)).
All commands below run from this directory (`cuPHY/examples/ml/ml_chest_training_framework`). The code is
pure Python and is not part of the CMake build.

Model overview: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Framework layout

```
train.py                      training entry point (Lightning trainer, checkpoints, early stopping, EMA)
qat.py                        calibration + quantisation-aware fine-tuning + deploy bundle + runtime weights
eval_prb.py                   per-PRB evaluation on fixed inference grids
configs/                      config dataclasses (train.py, model.py), data registry (data.py),
  examples/                   JSON config parser and overrides (io.py); example / recipe configs
models/
  chest_net.py                ChestEstimator: embedding, U-Net, head, complex I/O
  swin.py, blocks.py          window attention / Swin block; conv-GeGLU, patch merging/splatting, stages
  layers.py                   convolutions, power norms, block-dense convolution, fp16 islands
  lightning_module.py         variable-PRB sampling, loss, validation metrics, optimizer setup
  loss.py, checkpoint.py      log-NMSE + MSE loss; checkpoint loading
  pad.py                      band-edge padding modes (replicate, reflect, edge_pair, type_aware)
dataset/                      offline channel dataset + load-time SIMO / FDM / CDM LS preprocessing, multi-source
                              data module, input/target transform
tools/                        run_two_stage.sh (stage 1 and stage 2 with type-aware padding), generate_dataset.py (Sionna channel generator), make_example_dataset.py,
                              check_dataset.py, gen_config_doc.py, slim_checkpoint.py,
                              export_runtime_weights.py (deploy bundle -> runtime weight set), calibrate_quant.py
utils/                        Muon/AdamW optimizer, LR schedule, EMA, CSV logger, precision settings
qat.py                        quantisation-aware fine-tuning: calibrate, fine-tune, write the deploy bundle and runtime weights
quant/                        quantisation and runtime weight export: fold, fake-quantised network (chain.py), post-training
                              calibration (calibrate.py), fine-tuning (qat.py), FP8 weight quantiser, clamp sites, boundary
                              formats, bundle and weight writers
tests/                        unit tests (data registry, LS baseline, PRB placement, fold, fake-quantised network, calibration, fine-tuning,
                              export; the byte-exact export check is optional)
constraints.txt               exact versions the tests and the quickstart were run with (pip -c)
docs/                         architecture, configuration, data, evaluation, training budget and recipe, checkpoints,
                              runtime weight export
```

## Environment setup

* One NVIDIA GPU with CUDA; Python >= 3.11 (required by Sionna 2.2 for the data generator);
  PyTorch >= 2.6 with CUDA, PyTorch Lightning >= 2.4 and `sionna-no-rt` 2.2.0, all in one
  environment (`requirements.txt`; tested with Python 3.11, PyTorch 2.15 / CUDA 13.2 and
  Lightning 2.6; the unit tests and the quickstart were also run with Python 3.10, PyTorch 2.11 /
  CUDA 12.8 and Lightning 2.6.1, the versions in `constraints.txt`).
* GPU memory: the quickstart needs well under 1 GB; the example recipes (batch 128, grids up to
  1664 sub-carriers) peak at about 3 GB of tensors, plus the CUDA context.
* Outside a container:

  ```bash
  python3.11 -m venv .venv && source .venv/bin/activate
  pip install -r requirements.txt       # install a CUDA build of PyTorch first if needed (pytorch.org)
  ```

* `requirements.txt` installs the Muon optimizer (`muon-optimizer`) from a pinned commit of
  https://github.com/KellerJordan/Muon, so the install needs `git` and access to github.com.
* Upgrading an existing environment: the pinned commit reports the same version (0.1.0) as the older
  PyPI release, which does not work with this framework, and pip keeps an installed 0.1.0. Reinstall it
  explicitly, then run the optimizer test:

  ```bash
  python -m pip install --no-deps --force-reinstall \
    'muon-optimizer @ git+https://github.com/KellerJordan/Muon@f98f1cacc0263b04290753e32be8d498c1efc806'
  python -m unittest discover -s tests -p test_optimizer.py
  ```

* Inside the Aerial container: use the container's Python 3 (>= 3.11) and `pip install -r requirements.txt`
  there (add a CUDA build of PyTorch if the image has none); the framework does not depend on
  the cuPHY build.
* Data location: `export ML_CHEST_DATA_ROOT=/path/to/data` (or `train.data_root` /
  `--data_root`; default `./data`). Own data versions: `--data_registry FILE` (JSON, see
  [docs/DATA.md](docs/DATA.md)).
* Reproducible installs: `pip install -r requirements.txt -c constraints.txt` pins the versions the
  test suite was run with (see the comments in `constraints.txt`).

## Quickstart (synthetic data)

This directory ships no data. Write a small synthetic channel set (3.4 MB, no GPU needed), train
for two epochs and evaluate per PRB:

```bash
python tools/make_example_dataset.py --out data/example
python train.py --config configs/examples/example_quickstart.json
python eval_prb.py --run_dir experiments/example_quickstart --ckpt latest_epoch.ckpt \
    --data_version example --prb_list 4,32,64,273 --grid_plan v2 --batch_size 8
```

This only checks that the pipeline runs; the resulting numbers are meaningless.

## Steps: training, QAT, runtime weights

Run the steps in this order; each one starts from a checkpoint that you name, so run any subset (for example only
the quantisation of a checkpoint that you already have). All paths below are examples (`<output_dir>` is `experiments`
unless you set `--train.output_dir`); `--train.data_version`, `--train.data_root` and `--train.data_registry` select the
data of a step, and any other field can be overridden as `--<section>.<field> VALUE`.

| step | command | result |
|---|---|---|
| 1. stage 1: full allocation (273 PRB, no frequency cropping) | `python train.py --config configs/examples/stage1_full_allocation.json --train.log_name stage1` | `<output_dir>/stage1/checkpoints/latest_epoch.ckpt` |
| 2. stage 2: bucket training (`strat4_exact`: variable PRB widths on the deployed grids) from the stage 1 weights | `python train.py --config configs/examples/strat4_exact.json --train.log_name stage2 --model.pretrain_path <output_dir>/stage1/checkpoints/latest_epoch.ckpt --model.pretrain_use_ema true` | `<output_dir>/stage2/checkpoints/latest_epoch.ckpt` |
| 3. QAT: fold, calibration, quantisation-aware fine-tuning of the stage 2 weights ([docs/QAT.md](docs/QAT.md)) | `python qat.py --config configs/examples/qat_released.json --train.log_name qat --model.pretrain_path <output_dir>/stage2/checkpoints/latest_epoch.ckpt --model.pretrain_use_ema true` | `<output_dir>/qat/bundle` (deploy bundle), `<output_dir>/qat/weights` (runtime weights) |
| 4. export the runtime weights (`.bin`) of a deploy bundle ([docs/EXPORT.md](docs/EXPORT.md)) | `python tools/export_runtime_weights.py --bundle <output_dir>/qat/bundle --out runtime_weights --hc_hi_clip 4.25` | `params.bin`, `params.idx`, `params.json`, `hc_numerics.json` |

Step 3 already writes the runtime weights of its bundle to `qat/weights` (with the same `hc_hi_clip`, option
`quant.hc_hi_clip`); step 4 is for exporting a bundle again or elsewhere. `--model.pretrain_path` of steps 2 and 3
also accepts a Lightning checkpoint of your own, the released checkpoint, or the `.pt` parameter file of a QAT result
([docs/CHECKPOINTS.md](docs/CHECKPOINTS.md#pretrain-from-the-qat-parameter-file)); for example, to quantise the released
checkpoint that you already have run only step 3 with `--model.pretrain_path <checkpoint>`.

Details, the epochs and learning rates of the example configs and the compute budget: [docs/TRAINING.md](docs/TRAINING.md).

**Band-edge padding (CDM fix).** Replicate padding at the band edges breaks the CDM FD-OCC +1/-1 pattern (an error floor
at high SNR, worst for small allocations). `train.random_freq_crop_pad_mode` `edge_pair` / `type_aware` (and
`eval_prb.py --pad_mode`) repeat the edge pair of DMRS sub-carriers instead; `type_aware` does so for CDM samples only.
The default stays `replicate`. The cuPHY CUDA runtime pads type-aware (edge pair for CDM layers, replicate for SIMO / FDM).
The two-stage recipe with type-aware padding and the deployment note:
[docs/TRAINING.md](docs/TRAINING.md#two-stage-training-from-scratch-with-type-aware-padding).

## Train on your data

Step by step: [docs/DATA.md](docs/DATA.md#tutorial).

1. Generate clean channels: `python tools/generate_dataset.py --output_dir $ML_CHEST_DATA_ROOT/uma`
   (1.28M samples, about 67 GB; `--dry_run` / `--num_samples` / `--resume`).
2. Register the splits, either in a JSON file passed with `--data_registry` (no source edit,
   [docs/DATA.md](docs/DATA.md#3-register-train--val--test)) or in `configs/data.py` (the shipped `uma` version uses that directory:
   SIMO + CDM + FDM training, disjoint sample ranges for val / test). The loader builds the LS
   and the noise of every mode when loading the data.
3. Copy a config from `configs/examples/` (released recipes; all fields set) and run, with the
   data root in the config, `--data_root` or `$ML_CHEST_DATA_ROOT`:

```bash
export ML_CHEST_DATA_ROOT=/path/to/data
python train.py --config configs/examples/strat4_exact.json --log_name my_run \
    --model.pretrain_path /path/to/checkpoint.ckpt
```

Any config field can be overridden as `--<section>.<field> VALUE` (sections `train`,
`model`, `opt`, `sched`), e.g. `--train.epochs 10 --sched.lr 5e-4
--train.random_freq_crop_strat4_exact_k 0.6,0.4,0.2,0.2 --model.pretrain_path none`.
Precedence: dataclass default < JSON < short options < `--section.field`;
`python train.py --help` lists every field ([details](docs/CONFIG.md#how-a-runs-config-is-resolved)).

Outputs go to `<output_dir>/<log_name>/`: `config_full.json` (resolved config),
`checkpoints/{best,last,latest_epoch}.ckpt` and `csv_logs/{train_log,val_log}.csv`.
An interrupted training run cannot be resumed: `train.py` does not restore optimizer, scheduler or
EMA state, and `model.pretrain_path` only reloads the weights (a restarted run starts its schedule
at epoch 0).
`best.ckpt` follows the aggregate `val_nmse_db`; for variable-PRB training use
`latest_epoch.ckpt` (written every epoch). Early stopping uses `val_nmse_db_persample`.

| example config | data | PRB sampling |
|---|---|---|
| `strat4_exact.json` | `uma` | `strat4_exact`, gradient accumulation 4 |
| `strat4.json` | `uma` | `strat4`, gradient accumulation 4 |
| `batchmax_mask.json` | `uma` | `batchmax`, PRB >= 4 |
| `example_quickstart.json` | `example` (synthetic) | `strat4_exact` |
| `two_stage_stage1.json`, `two_stage_stage2.json` | `uma_reduced` (80,000 samples per mode) | the two-stage recipe with type-aware padding, run by `tools/run_two_stage.sh` ([docs/TRAINING.md](docs/TRAINING.md#two-stage-training-from-scratch-with-type-aware-padding)) |
| `qat_released.json` | `uma` | QAT of a floating-point checkpoint; `--train.random_freq_crop_pad_mode type_aware` for type-aware padding ([docs/QAT.md](docs/QAT.md)) |

The three recipes are fine-tuning schedules, but `model.pretrain_path` is `null` in them, so they train from random
weights unless you pass a checkpoint: the released checkpoint (location and format: [docs/CHECKPOINTS.md](docs/CHECKPOINTS.md#released-checkpoint)), the `.pt` file of
the QAT parameters ([docs/CHECKPOINTS.md](docs/CHECKPOINTS.md#pretrain-from-the-qat-parameter-file)) or your own weights,
with `--model.pretrain_path FILE`. For a from-scratch run use a longer schedule with a warm-up. How the released
checkpoint was trained (two stages) and how long a run takes on which hardware: [docs/TRAINING.md](docs/TRAINING.md).

## Evaluate

```bash
python eval_prb.py --run_dir experiments/my_run --ckpt latest_epoch.ckpt \
    --data_version uma --prb_list 4,16,32,64,128,273 --grid_plan v2
```

Each test row is cut into sub-bands of N PRB; every sub-band is placed in an inference
grid at the runtime's whole-PRB start `((Fb - 6N) // 12) * 6`, padded, fed with its reliability mask, and scored (NMSE on the band's DMRS comb, mean of
dB) per PRB and per SNR. Grid per PRB range (default without `--grid_plan`: smallest multiple of 64
sub-carriers):

| `--grid_plan` | grid (DMRS sub-carriers) per PRB range |
|---|---|
| `v2` (alias `strat4`: the `strat4` training grids) | <= 32: 192, <= 64: 384, <= 128: 768, <= 273: 1664 |
| `v1` | <= 32: 256, <= 48: 384, <= 116: 768, <= 273: 1664 |

All arguments and the output format: [docs/EVAL.md](docs/EVAL.md). Measured NMSE tables (SNR vs NMSE per PRB and mode): [docs/RESULTS.md](docs/RESULTS.md).

## Configuration

A run's JSON config has four sections: `train` (`TrainConfig`, `configs/train.py`), `model`
(`ModelConfig`, `configs/model.py`), `opt` (`OptimizerConfig`) and `sched` (`SchedulerConfig`).
Every field, the PRB sampling modes and an example: [docs/CONFIG.md](docs/CONFIG.md); data
format and data versions: [docs/DATA.md](docs/DATA.md).

## Checkpoints

Checkpoints hold the raw (`state_dict`) and EMA (`state_dict_ema`) weights and load strictly
with `models.load_weights`. Checkpoints of the original implementation load as well (a fixed
list of unused legacy tensors is dropped); `tools/slim_checkpoint.py` removes them for good.
See [docs/CHECKPOINTS.md](docs/CHECKPOINTS.md).

## Quantise and deploy

The CUDA runtime evaluates an FP8-quantised version of the network. The path from a checkpoint to the runtime
weight set is described in [docs/QAT.md](docs/QAT.md) and [docs/EXPORT.md](docs/EXPORT.md):

```
checkpoint --quant.fold--> flat parameters --quant.calibrate--> deploy bundle --tools/export_runtime_weights.py--> runtime weights
```

The framework contains the block folding, a fake-quantised reference of the deployed network (`quant/chain.py`,
verified stage by stage against the original reference), the post-training calibration (clamp bounds, FP8 scales,
boundary scales), the quantisation-aware fine-tuning, the writer of the deploy bundle and the export of a bundle to the
runtime weight set (byte-identical to the shipped weights for the shipped bundle):

```bash
python qat.py --config configs/examples/qat_released.json --train.data_version uma \
    --model.pretrain_path experiments/my_run/checkpoints/latest_epoch.ckpt --model.pretrain_use_ema true
# -> experiments/qat_released/{bundle,weights}; per-PRB NMSE of the bundle:
python eval_prb.py --bundle experiments/qat_released/bundle --config experiments/qat_released/config_full.json \
    --data_version uma --prb_list 4,32,64,273 --grid_plan v2
```

`tools/calibrate_quant.py` does the calibration alone (post-training quantisation). Details, the released recipe, the
measured gains and the compute budget: [docs/QAT.md](docs/QAT.md).

## Troubleshooting

* **`FileNotFoundError: <path>/manifest.json`** — the data root is `train.data_root`, else
  `$ML_CHEST_DATA_ROOT`, else `./data` (relative to the working directory); `uma` reads
  `<root>/uma` (`tools/generate_dataset.py --output_dir`), `example` reads `<root>/example`
  (`tools/make_example_dataset.py --out`). See [docs/DATA.md](docs/DATA.md).
* **CUDA out of memory** — lower `train.batch_size` and raise `train.accumulate_grad_batches`
  by the same factor to keep the effective batch (the `strat4*` modes cycle one grid per
  micro-batch, so keep the number of micro-batches per step a multiple of 4).
* **NaN / inf loss** — single non-finite steps are skipped automatically (`[loss-guard]` /
  `[grad-guard]` messages); persistent ones point to a too high `sched.lr` (lower it or add
  `sched.warmup_epochs`) or disabled gradient clipping (`train.clip_grad`).
* **Evaluation numbers differ between runs with `--max_batches`** — test entries are read one
  after the other (mode by mode), so a subset is not representative; use the whole test split
  for absolute numbers ([docs/EVAL.md](docs/EVAL.md)).
* **`Missing key(s)` / `Unexpected key(s)` when loading a checkpoint** — only a fixed list of
  known-unused legacy tensors is dropped automatically; other mismatches mean a different
  architecture config (check the `model` section). `tools/slim_checkpoint.py` writes a
  weights-only checkpoint ([docs/CHECKPOINTS.md](docs/CHECKPOINTS.md)).
* **Slow evaluation at small PRB** — each test row is cut into `1638 // (6N)` sub-bands
  (68 at 4 PRB), so small widths run many forwards; use `--max_batches` for quick checks.
* **Slow training steps with batch padding** — cuDNN autotuning is disabled because the grid
  size changes between batches; this is expected. Run-to-run results differ slightly (about
  1e-6 in the loss) because of non-deterministic GPU kernels; the data (order, SNR, noise) is
  fixed by the per-entry seeds of `configs/data.py`.

