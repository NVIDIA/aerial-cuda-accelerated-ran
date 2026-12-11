# Training: compute budget and the recipe of the released checkpoint

## Steps

The whole flow is four steps: training in two stages, quantisation-aware fine-tuning, and the export of the runtime
weight files (`.bin`).

Run the steps in this order; each one starts from a checkpoint that you name, so run any subset (for example only
the quantisation of a checkpoint that you already have). All paths below are examples (`<output_dir>` is `experiments`
unless you set `--train.output_dir`); `--train.data_version`, `--train.data_root` and `--train.data_registry` select the
data of a step, and any other field can be overridden as `--<section>.<field> VALUE`.

| step | command | result |
|---|---|---|
| 1. stage 1: full allocation (273 PRB, no frequency cropping) | `python train.py --config configs/examples/stage1_full_allocation.json --train.log_name stage1` | `<output_dir>/stage1/checkpoints/latest_epoch.ckpt` |
| 2. stage 2: bucket training (`strat4_exact`: variable PRB widths on the deployed grids) from the stage 1 weights | `python train.py --config configs/examples/strat4_exact.json --train.log_name stage2 --model.pretrain_path <output_dir>/stage1/checkpoints/latest_epoch.ckpt --model.pretrain_use_ema true` | `<output_dir>/stage2/checkpoints/latest_epoch.ckpt` |
| 3. QAT: fold, calibration, quantisation-aware fine-tuning of the stage 2 weights ([QAT.md](QAT.md)) | `python qat.py --config configs/examples/qat_released.json --train.log_name qat --model.pretrain_path <output_dir>/stage2/checkpoints/latest_epoch.ckpt --model.pretrain_use_ema true` | `<output_dir>/qat/bundle` (deploy bundle), `<output_dir>/qat/weights` (runtime weights) |
| 4. export the runtime weights (`.bin`) of a deploy bundle ([EXPORT.md](EXPORT.md)) | `python tools/export_runtime_weights.py --bundle <output_dir>/qat/bundle --out runtime_weights --hc_hi_clip 4.25` | `params.bin`, `params.idx`, `params.json`, `hc_numerics.json` |

Step 3 already writes the runtime weights of its bundle to `qat/weights` (with the same `hc_hi_clip`, option
`quant.hc_hi_clip`); step 4 is for exporting a bundle again or elsewhere. `--model.pretrain_path` of steps 2 and 3
also accepts a Lightning checkpoint of your own, the released checkpoint, or the `.pt` parameter file of a QAT result
([CHECKPOINTS.md](CHECKPOINTS.md#pretrain-from-the-qat-parameter-file)); for example, to quantise the released
checkpoint that you already have run only step 3 with `--model.pretrain_path <checkpoint>`.

For type-aware padding use the recipe configs `two_stage_stage1.json` / `two_stage_stage2.json` and `tools/run_two_stage.sh`
([below](#two-stage-training-from-scratch-with-type-aware-padding)).

The values in `stage1_full_allocation.json` (10 epochs, learning rate 8e-4 with 2 warm-up epochs, Muon, batch 128 x 4) and the
other example configs are starting values for your own data, not the settings of the released checkpoint. Override any
of them with `--<section>.<field> VALUE`, for example `--train.epochs 20 --sched.lr 5e-4`.

**Smooth clamp bounds in the QAT step.** The deployed network requires the smooth clamp of the skip normalisations of
the two last decoder stages (`dec_stages.1.up.skip_norm`, `dec_stages.2.up.skip_norm`) to satisfy
`max(hi, lo) + tlo / 2 <= 64` (`quant/boundary.py`). `hi` and `lo` are the learned parameters `clamp_b` and
`clamp_a`; they start at 64 and -64, with `tlo` about 1.3, and move towards the activation range while the network
trains (the released checkpoint has them at 0.5 to 1.1). A network that has not trained for long still has them
near 64. A bound that far from the activations does not saturate, so the calibration pulls it just inside the range
(`quant.limit_smooth_bounds`, default true, `quant.boundary.limit_smooth_bounds`) and prints each change
(`[calibration] smooth clamp bound pulled inside the guard range: ...`); the function of the network is kept, and
bounds that already satisfy the guard (a trained network) are not touched, so the export of the released
checkpoint is unchanged. With `--quant.limit_smooth_bounds false` such a network stops the calibration with an error
that names the site and the values. In a test on a network trained for a few hundred steps on synthetic data the bounds
were at 63.97, after 7,200 steps (batch 8, learning rate 8e-4, cosine schedule) at 63.17.

## Compute budget

The time of a run is `epochs x micro-batches per epoch / micro-batches per second`. The numbers below are
measurements on one machine, with the conditions that they depend on stated next to them. Treat them as a
reference for planning, not as a promise for other hardware or data.

### What the time depends on

| factor | effect |
|---|---|
| number of training samples | sets the micro-batches per epoch. Every micro-batch takes `batch_size // k` rows from each of the `k` entries of the `train` list (the first `batch_size % k` entries one more), and the epoch ends when the first entry runs out, so the epoch has `min over entries of (rows // rows taken per batch)` micro-batches. The shipped `uma` version has k = 3 entries of 1,250,000 rows (SIMO, CDM, FDM) |
| `train.batch_size` and `accumulate_grad_batches` | the micro-batch is `batch_size` samples; one optimizer step is `accumulate_grad_batches` micro-batches |
| number of epochs | linear |
| GPU | see "Where the time goes" below; the time of the network alone changes little with the grid width or with a small micro-batch |
| CPU and `train.num_workers` | the per-sample crop, the EMA update and the data loader run on the CPU |
| storage | rows are read from the shards in `<data_root>/<version>`; a data set that is not in the page cache is read from disk (not measured here) |
| validation | one pass over the validation split per epoch (included in the measured rate) |
| precision and the recipe | fp16 autocast is used in all example recipes; QAT has its own budget in [QAT.md](QAT.md#compute-budget) |

### Measured on one GH200

Conditions of every number in this section: NVIDIA GH200 480GB (one GPU used), 72 CPU cores, `num_workers` 8,
Python 3.10, PyTorch 2.11.0 with CUDA 12.8, Lightning 2.6.1, fp16 autocast, 907,216 trainable parameters,
the `strat4_exact` recipe (batch size 128, `accumulate_grad_batches` 4).

**End to end (`train.py`).** Data: 24 `train` entries of 1,792 rows each (taken from 2,048 generated `uma` samples), 256 validation rows;
the shard file is in the page cache. Each micro-batch takes 5 or 6 rows from each of the 24 entries, so one epoch
is 1,792 // 6 = 298 micro-batches (about 75 optimizer steps). Wall time: 1 epoch 53.4 s, 5 epochs 228.2 s, so one further epoch costs 43.7 s
(start-up about 10 s). That is **6.8 micro-batches per second**, about 146 ms per micro-batch of 128 samples,
including validation.

**Network alone** (forward and backward in fp16 autocast, random input, no data loader, no optimizer step):

| grid (DMRS sub-carriers) | ms per micro-batch of 128 | peak GPU memory |
|---|---|---|
| 192 | 67.2 | 0.45 GiB |
| 384 | 67.8 | 0.80 GiB |
| 768 | 68.2 | 1.52 GiB |
| 1664 | 68.4 | 3.18 GiB |

The second table is a separate run (timings differ by about 3 ms from the first between runs):

| micro-batch size | 32 | 64 | 128 | 256 |
|---|---|---|---|---|
| ms at grid 192 | 64.4 | 67.3 | 70.7 | 76.3 |
| ms at grid 1664 | 66.1 | 67.8 | 71.4 | 98.0 |
| peak memory at grid 1664 | 0.86 GiB | 1.64 GiB | 3.19 GiB | 6.29 GiB |

**Where the time goes.** The network alone takes about 70 ms per micro-batch whatever the grid is, and almost
whatever the micro-batch size up to 128, which points to kernel-launch and CPU overhead rather than arithmetic.
End to end takes about twice that (146 ms); the rest is the per-sample crop loop in Python, the EMA update, the data
loader and validation. This was not profiled further. Because the network time is flat, a faster GPU is not
expected to shorten a run much, and the number of CPU cores and the micro-batch size are the first things to try;
a larger micro-batch was only measured on the network alone, not end to end.

### ETA for a full run on the `uma` data version

Assumptions: the `uma` version as registered in `configs/data.py` (k = 3 training entries of 1,250,000 rows, 43 / 43 / 42
rows per micro-batch, so 1,250,000 // 43 = 29,069 micro-batches per epoch), micro-batch 128, the end-to-end rate above (6.8 micro-batches per second), GH200 as above, data
read at the rate the loader needs (a fast local disk or page cache; the 1.28M-sample set is 67 GB and its read
rate was not measured).

| quantity | value |
|---|---|
| micro-batches per epoch | 29,069 (7,267 optimizer steps with `accumulate_grad_batches` 4) |
| time per epoch | 29,069 / 6.8 = 4,275 s, about **71 min** |
| 20 epochs (`strat4`, `strat4_exact`) | about **24 h** |
| 40 epochs (`batchmax_mask`) | about **48 h** |
| 2 epochs (a short fine-tune) | about 2.4 h |

These ETAs are extrapolated from the small run above; a full run was not timed. They change in proportion to the
number of epochs, to the micro-batches per epoch (see the first table) and to the inverse of the measured rate, so
recompute them with `epochs x micro-batches per epoch / rate` for other data or hardware.

### Reference measurement on another GPU

An earlier run of the documented path on an RTX PRO 4500 (the quickstart in 17 s, 4,096 `uma` samples generated in
4 s) reached about 7 micro-batches per second on the `strat4_exact` recipe, that is about 70 min per epoch of the
`uma` split and about one day for 20 epochs. This is the same rate as on the GH200, which agrees with the network
time being limited by launch overhead and not by the GPU. The README gives the memory of the example recipes
(about 3 GB of tensors at the largest grid), which the 3.18 GiB measured above confirms.

Data generation (`tools/generate_dataset.py`): 2,048 `uma` samples took 7 s on the GH200; the full 1.28M samples are
estimated at about 74 min by linear extrapolation (not measured).

## Recipe of the released checkpoint

The released checkpoint ([CHECKPOINTS.md](CHECKPOINTS.md#released-checkpoint); the `.pt` file of the QAT parameters can be
used as the pretrain, see [CHECKPOINTS.md](CHECKPOINTS.md#pretrain-from-the-qat-parameter-file)) was trained in two stages:

1. **Stage 1:** training on the full allocation, 273 PRB.
2. **Stage 2:** bucket training (`random_freq_crop_batch_pad_mode` `strat4` / `strat4_exact`: variable PRB widths on
   the fixed grids of the deployed buckets), starting from the stage 1 weights.

The data of both stages were generated with a channel simulator and are not part of this framework (see "Data"
below).

## Two-stage training from scratch with type-aware padding

### Why

The runtime places an allocation of N PRB in a fixed grid. Padding the rest of the grid by replication
(repeating the edge sub-carrier, the default of this framework) is wrong for CDM: the two layers are separated by the frequency-domain OCC,
whose +1/-1 pattern alternates from one DMRS sub-carrier to the next; a replicated edge value breaks that pattern at
the band edge and leaves an error floor at high SNR, worst for small allocations, where the edges are a large part of
the band. **Edge-pair padding** repeats the edge *pair* of adjacent DMRS sub-carriers with period 2 outside the band
(`models/pad.py: edge_pair_src_index`), so the pattern continues. A network trained that way for every sample loses
accuracy on SIMO / FDM samples (they have no OCC pattern to continue); **type-aware padding** (`type_aware`, earlier
name `edge_pair_cdm`, still accepted) therefore pads only the CDM samples with the edge pair and the SIMO / FDM samples
by replication. The type of a sample is the `cdm_flag` of the batch, which the data set sets from the `mode` of its
entry (`cdm` = 1, `simo` / `fdm` = 0; the optional `cdm_flag` array in the shard files is not read). The flag only
chooses the padding: the network never sees it.

Pad modes (`train.random_freq_crop_pad_mode`, `eval_prb.py --pad_mode`, `quant.calibration_pad_mode`):

| mode | CDM samples | SIMO / FDM samples |
|---|---|---|
| `replicate` (framework default) | replicate | replicate |
| `reflect` | mirror | mirror |
| `edge_pair` | edge pair | edge pair |
| `type_aware` | edge pair | replicate |

The edge-pair modes need the band to start on an even DMRS row. The training crops and `eval_prb.py` place bands on
whole PRBs (6 DMRS rows), so this holds; the configuration is rejected with an error if
`random_freq_crop_align` is odd. The default (`replicate`) is bit-identical to the code before the pad modes
(`tests/test_pad_modes.py`).

### Recipe: two stages from scratch

The padding fix needs no extra training stages: it is the two-stage recipe of the steps above (stage 1 on the full
allocation, stage 2 with bucket training) with `type_aware` set as the training pad mode of both stages. Nothing is
started from a previously trained network. The two recipe configs are:

| | `configs/examples/two_stage_stage1.json` | `configs/examples/two_stage_stage2.json` |
|---|---|---|
| training allocation | full band, 273 PRB (no frequency cropping) | variable width, bucket sampler `strat4_exact` |
| warm start | none (random initialisation) | EMA weights of stage 1 |
| epochs | 25 | 20 |
| peak LR / schedule | 3e-3, 4 warm-up epochs, cosine to 6e-6 | 8e-4, no warm-up, cosine to 1e-6 |
| `accumulate_grad_batches` (batch 128) | 1 | 4 |
| loss | `lognmse`, `loss_log_weight` 0.001, `loss_nmse_add` 0.003, `loss_omega` 1 | the same |
| other | Muon (weight decay 0.01, betas 0.9 / 0.95), clip 1.0, EMA 0.999, seed 911 | the same |
| `random_freq_crop_pad_mode` | `type_aware` | `type_aware` |
| data | `uma_reduced`: 80,000 samples per mode (SIMO, CDM, FDM) | the same |

Both stages train with the re-parameterised block-dense convolutions of the network (parallel branches, 907,216
trainable parameters); the branches are summed into one convolution when the network is folded for quantisation and
deployment ([QAT.md](QAT.md#fold)), so nothing has to be switched on for it.

Why these values: the data version `uma_reduced` ([data_registry_uma_reduced.json](../configs/examples/data_registry_uma_reduced.json))
takes samples 0 to 80,000 of the generated `uma` source once per mode; a SIMO sample is one row, a CDM and an FDM sample two
(one per layer), so one pass over the data is 80,000 + 160,000 + 160,000 rows. Every micro-batch takes 43 / 43 / 42 rows from
the three entries and an epoch ends when the first entry is used up (SIMO: 80,000 // 43 = 1,860 micro-batches), so stage 1 is
25 x 1,860 = 46,500 optimizer steps (accumulation 1) and stage 2 is 20 x 1,860 = 37,200 micro-batches, 9,300 optimizer steps
(accumulation 4: `strat4_exact` visits its four bucket grids in turn, one per micro-batch, so every optimizer step sees all four). The noise is drawn again every
epoch, so a pass sees new noise on the same channels. At 273 PRB nothing is padded, so the pad mode matters in stage 2 only;
it is set in both configs so that the recipe is one consistent setting. In stage 2 the band of every sample starts on a
whole PRB (`random_freq_crop_align` 6), as the edge-pair modes require. The data set supplies the per-sample CDM flag
from the `mode` of its entry.

The optional sampler fields `random_freq_crop_strat4_cycle` (bucket visiting order), `random_freq_crop_strat4_b0_dist`
(`uniform` or `log_uniform` widths in bucket 0) and `random_freq_crop_strat4_exact_k` (fractions of exact-width samples)
change how stage 2 visits the PRB widths; the defaults keep the plain `strat4_exact` behaviour. `epochs` must be larger
than `warmup_epochs` (a run with `epochs` equal to the warm-up fails at the last step of the cosine schedule).

Judge a run by the per-PRB evaluation with the pad mode it was trained with (`eval_prb.py --pad_mode type_aware`), not by
`val_nmse_db_persample`, which does not show the effect of the padding on CDM data at small PRB. Evaluation tables
(SNR versus NMSE for SIMO, CDM and FDM at 4, 10, 50 and 273 PRB, of the deployed reference checkpoint) and the evaluation commands: [RESULTS.md](RESULTS.md),
[DATA.md](DATA.md#synthetic-data-of-the-two-stage-recipe).

### Commands

One script runs both stages (`tools/run_two_stage.sh`; `--help` lists the options, `--dry_run` prints the commands):

```bash
# 1. data: the training source (63 GB, about 8 min on a GH200) and evaluation source a for --eval (DATA.md; source b is not needed)
python tools/generate_dataset.py --output_dir $ML_CHEST_DATA_ROOT/uma
python tools/generate_dataset.py --output_dir $ML_CHEST_DATA_ROOT/uma_eval_a --num_samples 8192 --shard_size 4096 --seed 4242
# 2. stage 1 -> stage 2, then the per-PRB evaluation of stage 2 on SIMO, CDM and FDM with type_aware padding
tools/run_two_stage.sh --data_root $ML_CHEST_DATA_ROOT --output_dir experiments --eval 4,10,50,273

# QAT after stage 2, own data version and epochs
tools/run_two_stage.sh --data_root $ML_CHEST_DATA_ROOT --data_version my_data --data_registry my_registry.json \
    --stage1_epochs 40 --stage2_epochs 30 --qat --eval 4,10,50,273

# stage 2 only, from an existing stage 1 checkpoint
tools/run_two_stage.sh --data_root $ML_CHEST_DATA_ROOT --stages 2 --stage1_ckpt /path/to/stage1.ckpt

# smoke run (a few minutes): anything after `--` is appended to every train.py / qat.py call
tools/run_two_stage.sh --data_root $ML_CHEST_DATA_ROOT -- --train.epochs 1 --limit_train_batches 100 --limit_val_batches 8
```

Without the script each stage is one `train.py` call:

```bash
python train.py --config configs/examples/two_stage_stage1.json --train.log_name stage1 --train.data_root $ML_CHEST_DATA_ROOT
python train.py --config configs/examples/two_stage_stage2.json --train.log_name stage2 --train.data_root $ML_CHEST_DATA_ROOT \
    --model.pretrain_path experiments/stage1/checkpoints/latest_epoch.ckpt --model.pretrain_use_ema true
REGISTRY=configs/examples/data_registry_uma_reduced.json PREFIX=synth_eval_a_ CONFIG=experiments/stage2/config_full.json \
    tools/eval_modes.sh experiments/stage2/checkpoints/latest_epoch.ckpt type_aware experiments/stage2/eval $ML_CHEST_DATA_ROOT 4,10,50,273
```

A finished stage is skipped when the script is run again. The script writes `<output_dir>/<log_name>/.stage_done` after
the training script exited successfully, with a signature of the call (script, config, stage overrides, data version /
root / registry and output directory, the contents of the data registry file, warm-start checkpoint, extra arguments);
`latest_epoch.ckpt` alone does not count, because it is written after every epoch. A stage with a checkpoint but no marker
(interrupted), or whose marker has another signature (for example a smoke run with `--` extra arguments followed by a full
run, or an edited registry), is trained again; a `--dry_run` never changes the markers; delete the stage directory to redo
it from scratch. `--qat` needs stage 2 (`--stages 1,2` or `--stages 2`).

### Compute estimate

Micro-batches: stage 1 46,500, stage 2 37,200 (see above). The time is `micro-batches / rate`; the documented rate of one free
GH200 is 6.8 micro-batches per second (extrapolated, see "Measured on one GH200"), which gives about 1.9 h for stage 1 and
about 1.5 h for stage 2. A GPU shared by several runs is slower in proportion. More data (`uma` has 1.25 M samples per mode) or more epochs scale the time in proportion.

### Deployment note

The cuPHY CUDA wrapper applies type-aware padding (MR !6623): a CDM layer repeats the edge pair of DMRS sub-carriers
(period 2), SIMO and FDM layers repeat the edge row. A layer is CDM when its frequency-domain OCC partner port
(`port ^ 1`) is scheduled in the same UE group; for the allocations the runtime routes to the model (at most 2 layers,
single-symbol DMRS) this matches the entry-mode `cdm_flag` of the training data. The band starts on a whole PRB
(`((F - 6N) // 12) * 6`, an even DMRS row), as the edge-pair padding requires. A checkpoint or QAT bundle trained with
`type_aware` therefore runs in cuPHY with the padding it was trained with. The padding must match: evaluating a
`type_aware` network with replicate padding on CDM data is worse than with the edge pair, by 3.7 dB at 4 PRB in the
measurement of [RESULTS.md](RESULTS.md#padding-at-evaluation).

## Data

<!--
Placeholder, to be filled in by the maintainers. The data of the stages above are not part of this framework.
Suggested content: which data the released checkpoint saw (kinds, sizes, SNR range, channel models), and the
generator settings if they can be published.
-->

To train without those data, generate a data set with the framework's own tool and register it
([DATA.md](DATA.md)):

```bash
python tools/generate_dataset.py --output_dir $ML_CHEST_DATA_ROOT/uma
```

The `uma` version is registered in `configs/data.py`; for other splits or sizes, use a registry file
(`--data_registry`).
