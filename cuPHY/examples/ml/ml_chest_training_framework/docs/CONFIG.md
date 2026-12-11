# Configuration reference

A run is configured by one JSON file with four sections, each mapped to a dataclass:

| section | dataclass | file |
|---|---|---|
| `train` | `TrainConfig` | `configs/train.py` |
| `model` | `ModelConfig` | `configs/model.py` |
| `opt` | `OptimizerConfig` | `configs/train.py` |
| `sched` | `SchedulerConfig` | `configs/train.py` |

The tables below are generated from the dataclasses by `tools/gen_config_doc.py`
(`--check` verifies that this file is up to date).

## How a run's config is resolved

1. dataclass defaults (equal to those of the original code, so older config files that omit
   a field keep their meaning; complete recipes are in `configs/examples/`);
2. the JSON file (`--config`); unknown keys are ignored with a one-line warning;
3. short options: `--log_name --output_dir --seed --device_index --data_version
   --data_root --num_workers --batch_size --accumulate_grad_batches --epochs
   --random_freq_crop_batch_pad_mode` (train), `--pretrain_path` (model),
   `--lr --warmup_epochs` (sched);
4. `--<section>.<field> VALUE` for any field, e.g. `--train.epochs 10`,
   `--model.use_allocation_attention_mask false`, `--model.pretrain_path none`,
   `--train.random_freq_crop_strat4_exact_k 0.6,0.4,0.2,0.2` (or `[0.6,0.4,0.2,0.2]`).
   Booleans take `true/false`, optional fields `none`, lists/tuples JSON or comma-separated
   values. Applied overrides are printed.

`--limit_train_batches N` / `--limit_val_batches N` (batches per epoch, for quick tests) are
passed to the Lightning trainer and are not part of the config.

The resolved configuration is written to `<output_dir>/<log_name>/config_full.json`.
`python train.py --help` lists every option with its type and default.

## Numerics

`train.py` enables FP16 accumulation in FP16 GEMMs and runs the fp32 numerics islands (norm
statistics, smooth clamps, attention bias shift) in fp16 in eval mode, so validation matches an
all-fp16 inference engine; training uses fp16 mixed precision with fp32 islands. A step whose
loss or gradient is non-finite is skipped. `eval_prb.py --fp16_accum` uses the same numerics.

## `train`

<!-- BEGIN train -->
**Run**

| field | type | default | meaning |
|---|---|---|---|
| `log_name` | `str` | `"ml_chest_default"` | run name; outputs go to `<output_dir>/<log_name>/` |
| `output_dir` | `str` | `"experiments"` | parent directory of all runs |
| `seed` | `int` | `1234` | global seed (`pytorch_lightning.seed_everything`): model init, PRB sampling (data noise / order use the per-entry seeds of `configs/data.py`) |
| `device_index` | `int` | `0` | CUDA device index (single-GPU training) |

**Data**

| field | type | default | meaning |
|---|---|---|---|
| `data_version` | `Optional[str]` | `null` | **required**; key of `DATA_VERSIONS` in `configs/data.py` (see [DATA.md](DATA.md)) |
| `data_root` | `Optional[str]` | `null` | dataset root; if null: `$ML_CHEST_DATA_ROOT`, else `./data` |
| `data_registry` | `Optional[str]` | `null` | JSON file with extra data versions (same structure as `DATA_VERSIONS`, see [DATA.md](DATA.md)); if null: `$ML_CHEST_DATA_REGISTRY`, else built-in versions only |
| `num_workers` | `int` | `8` | DataLoader worker processes (validation uses at most 8) |
| `model_input_freq_len` | `int` | `1638` | DMRS sub-carriers of the full band (273 PRB x 6 = 1638); inputs are centre-cropped / zero-padded to it |
| `normalize_input` | `bool` | `true` | scale each sample's input to unit average power (over the allocated band); the target uses the same factor |

**Optimisation loop**

| field | type | default | meaning |
|---|---|---|---|
| `batch_size` | `int` | `128` | samples (rows) per micro-batch; multi-source data versions split it evenly across sources |
| `accumulate_grad_batches` | `int` | `1` | micro-batches per optimizer step (use 4 with `strat4*`: one batch per bucket) |
| `epochs` | `int` | `25` | maximum epochs; also sets the length of the LR schedule |
| `patience_epochs` | `int` | `10` | early stopping patience (epochs) on `val_nmse_db_persample` |
| `early_stop_min_delta` | `float` | `0.0001` | minimum improvement (dB) that resets the patience |
| `clip_grad` | `float` | `1.0` | gradient-norm clipping value |
| `log_interval` | `int` | `50` | Lightning logging interval (steps); the CSV train log records every step |
| `reload_dataloaders_every_n_epochs` | `int` | `1` | rebuild the loaders every n epochs; 0 = never |
| `use_ema` | `bool` | `true` | keep an exponential moving average of the weights; validation and `state_dict_ema` use it |
| `ema_decay` | `float` | `0.999` | EMA decay (warm-up `1 - (1 + step)^(-2/3)` capped at this value). The EMA is updated after every micro-batch, not once per optimizer step, so with `accumulate_grad_batches` = k the effective decay per optimizer step is about `ema_decay^k` (0.996 for 0.999 and k = 4). This is deliberate for the bucket-sampling recipes (`strat4*`) and is kept so that they stay reproducible |

**Loss**

| field | type | default | meaning |
|---|---|---|---|
| `loss_name` | `str` | `"mse"` | `lognmse`: `loss_log_weight * mean_i log(NMSE_i + loss_nmse_add) + loss_omega * MSE` (NMSE per sample); `mse`: plain MSE |
| `loss_eps` | `float` | `1e-08` | `lognmse`: floor of the per-sample target energy |
| `loss_omega` | `float` | `0.2` | `lognmse`: weight of the plain MSE term |
| `loss_nmse_add` | `float` | `0.0` | `lognmse`: constant added inside the log (limits the weight of very small, high-SNR NMSE) |
| `loss_log_weight` | `float` | `1.0` | `lognmse`: weight of the log-NMSE term |

**Warm start**

| field | type | default | meaning |
|---|---|---|---|
| `fresh_param_lr_mult` | `float` | `1.0` | `muon` only: LR multiplier for parameters NOT loaded from `model.pretrain_path` (1 = one LR for all) |
| `fresh_param_warmup_epochs` | `float` | `0.0` | warm-up epochs of those fresh parameters (0 = `sched.warmup_epochs`) |

**Variable-PRB sampling (see table below)**

| field | type | default | meaning |
|---|---|---|---|
| `random_freq_crop_min_prb` | `Optional[int]` | `null` | smallest allocation width (PRB); null together with `max_prb` = train on the full band |
| `random_freq_crop_max_prb` | `Optional[int]` | `null` | largest allocation width (PRB) |
| `random_freq_crop_align` | `int` | `6` | DMRS sub-carriers per PRB (6) |
| `random_freq_crop_dist` | `str` | `"uniform"` | width distribution for the full-band grid and `batchmax`: `uniform` or `log_uniform` |
| `random_freq_crop_full_prob` | `float` | `0.0` | probability of a full-band sample (full-band grid) or of the largest frame (`deployh_re`) |
| `random_freq_crop_pad_mode` | `str` | `"replicate"` | padding of the input outside the band: `replicate` (default), `reflect` (batch padding only), `edge_pair` (repeat the edge PAIR of DMRS sub-carriers, so the +1/-1 pattern of a CDM layer continues) or `type_aware` (`edge_pair` for CDM samples, `replicate` for SIMO / FDM; the per-sample flag comes from the entry mode, the network never sees it). The edge-pair modes need an even `random_freq_crop_align` (band start on an even DMRS row). `edge_pair_cdm` is the old name of `type_aware` and is accepted ([TRAINING.md](TRAINING.md#refinement-with-type-aware-padding)) |
| `random_freq_crop_batch_pad` | `bool` | `false` | pad each batch to a per-batch grid instead of the full band |
| `random_freq_crop_batch_pad_mode` | `str` | `"batchmax"` | per-batch grid: `batchmax`, `deployh_re`, `strat4`, `strat4_exact` |
| `random_freq_crop_strat4_exact_k` | `Tuple[float, float, float, float]` | `(0.4, 0.3, 0.2, 0.1)` | `strat4_exact`: fraction of the samples of each bucket (4 values) that use the bucket's maximum width |
| `random_freq_crop_strat4_cycle` | `Optional[Tuple[int, ...]]` | `null` | `strat4_exact`: bucket visiting order within a cycle of micro-batches, e.g. `[0, 3, 0, 1, 3, 0, 3, 2]` (bucket indices 0..3); null = `0, 1, 2, 3`. Use an `accumulate_grad_batches` that divides its length |
| `random_freq_crop_strat4_b0_dist` | `str` | `"uniform"` | `strat4_exact`: width law of bucket 0 (PRB 1..32) for the samples that do not use the maximum width: `uniform` or `log_uniform` |
| `edge_ramp_tau` | `float` | `8.0` | width (sub-carriers) of the edge ramp of the reliability mask |
| `val_masked_crop` | `bool` | `false` | validate on variable-PRB crops of the validation samples (same sampler, fixed seed per batch) instead of the full band |
<!-- END train -->

### PRB sampling modes

With `random_freq_crop_min_prb` / `max_prb` set, every sample gets its own allocation
width and position. Outside the band the input is padded, the target and the prediction
are zeroed (the loss sees the band only), the input normalisation uses the band only, and
the model receives the band as `allocation_mask` (attention key mask).

| mode | grid per batch (DMRS sub-carriers) | widths |
|---|---|---|
| per-sample (`random_freq_crop_batch_pad: false`) | full band (1638), padded with `random_freq_crop_pad_mode` (`reflect` acts as `replicate` here), band at a random position | `random_freq_crop_dist` in [min_prb, max_prb]; full band with prob. `random_freq_crop_full_prob` |
| `batchmax` | largest width of the batch, rounded up to a multiple of the model alignment (64) | `random_freq_crop_dist` in [min_prb, max_prb] |
| `deployh_re` | multiple of 64 drawn log-uniformly up to the full band (largest with prob. `random_freq_crop_full_prob`) | widths that map to that grid (pad < 64 sub-carriers); 30 % fill it exactly |
| `strat4` | cycles 192 / 384 / 768 / 1664 on consecutive batches | uniform in [1,32] / [33,64] / [65,128] / [129,273] PRB |
| `strat4_exact` | as `strat4` | as `strat4`, but a fraction `random_freq_crop_strat4_exact_k[b]` of the samples of bucket b uses its maximum width (32 / 64 / 128 / 273); optionally a bucket order `random_freq_crop_strat4_cycle` and log-uniform bucket-0 widths (`random_freq_crop_strat4_b0_dist`) |

With batch padding the band is cut from a random position of the full-band sample and
placed at a random position of the grid, padded with `random_freq_crop_pad_mode`.
`strat4*` are meant for `accumulate_grad_batches: 4` (one batch of each bucket per
optimizer step). `val_masked_crop: true` applies the same sampler to validation with a
fixed seed per batch.

## `model`

Per-stage lists have one entry per U-Net level. Ordering (kept from the original
configuration format): `enc_*` patterns, `stage_downsample_factors`,
`dec_channel_pattern`, `dec_num_heads_pattern` and `dec_feat_skip_mode` are shallow ->
deep; `dec_block_type_pattern`, `dec_head_dim_pattern`, `dec_window_h_pattern` and
`dec_ffn_pattern` are in decoder order, deep -> shallow.

<!-- BEGIN model -->
**Input**

| field | type | default | meaning |
|---|---|---|---|
| `num_signals` | `int` | `4` | Rx antennas R; the network input has 2R channels (R real, then R imaginary) |
| `embed_in_channels` | `int` | `2` | channels per antenna (2 = real, imaginary) |
| `embed_freq_factor` | `int` | `2` | frequency down-sampling of the embedding; must be 2 (even/odd sub-carrier split) |
| `single_symbol` | `bool` | `true` | the network processes one DMRS symbol; validation runs every symbol separately |

**U-Net**

| field | type | default | meaning |
|---|---|---|---|
| `enc_channel_pattern` | `List[int]` | `[32, 64, 128]` | channels per level (shallow -> deep) |
| `dec_channel_pattern` | `List[int]` | `[32, 64, 128]` | decoder channels per level (shallow -> deep); must equal `enc_channel_pattern` |
| `stage_downsample_factors` | `List[int]` | `[4, 4, 2]` | frequency down-sampling of each encoder level (shallow -> deep); inputs are padded to a multiple of max(32, 2 x their product) sub-carriers |
| `enc_block_type_pattern` | `List[str]` | `["swin", "conv_geglu", "swin"]` | encoder block per level (shallow -> deep): `swin` or `conv_geglu` |
| `dec_block_type_pattern` | `List[str]` | `["swin", "conv_geglu", "swin"]` | decoder block per stage (deep -> shallow): `swin` or `conv_geglu` |
| `conv_geglu_kernel` | `int` | `25` | frequency taps of the block-dense conv in conv-GeGLU stages (+ parallel 9- and 1-tap branches) |
| `bottleneck_conv_geglu_kernel` | `int` | `19` | frequency taps of the conv-GeGLU bottleneck |
| `dec_feat_skip_mode` | `List[str]` | `["concat_s2d4_bd16_k15_pwgate_bd32exp_coarse", "concat_s2d4_bd16_rk33_geglu_coarse", "concat_geglu_blockdense16_c3_k33_1tap"]` | decoder skip fusion per level (shallow -> deep); one of the keys of `SKIP_FUSIONS` in `models/blocks.py` |

**Swin stages**

| field | type | default | meaning |
|---|---|---|---|
| `enc_num_heads_pattern` | `List[int]` | `[2, 2, 6]` | attention heads per encoder level (shallow -> deep) |
| `dec_num_heads_pattern` | `List[int]` | `[2, 2, 6]` | attention heads per decoder level (shallow -> deep) |
| `enc_head_dim_pattern` | `List[int]` | `[16, 16, 16]` | head size per encoder level (shallow -> deep) |
| `dec_head_dim_pattern` | `List[int]` | `[16, 16, 16]` | head size per decoder stage (deep -> shallow) |
| `enc_window_h_pattern` | `List[int]` | `[16, 16, 16]` | attention window (tokens along frequency) per encoder level (shallow -> deep) |
| `dec_window_h_pattern` | `List[int]` | `[32, 32, 16]` | attention window per decoder stage (deep -> shallow); decoder windows are shifted by half a window |
| `enc_ffn_pattern` | `List[str]` | `["mlp", "mlp", "mlp"]` | feed-forward per encoder level (shallow -> deep): `mlp` or `geglu` |
| `dec_ffn_pattern` | `List[str]` | `["mlp", "mlp", "geglu"]` | feed-forward per decoder stage (deep -> shallow): `mlp` or `geglu` |
| `mlp_expansion` | `float` | `2` | feed-forward hidden width / channels |
| `pad_mode` | `str` | `"replicate"` | padding of partial attention windows (`replicate`, `reflect`, `constant`) |
| `use_allocation_attention_mask` | `bool` | `true` | attention ignores keys outside the allocated band (from `allocation_mask` / `reliability_mask`) |

**Initialisation**

| field | type | default | meaning |
|---|---|---|---|
| `legacy_rng_compat` | `bool` | `true` | reproduce the random-number draws of the original implementation (bit-identical random init); no effect on parameters or forward |
| `pretrain_path` | `Optional[str]` | `null` | checkpoint to warm-start from (Lightning `.ckpt` or state_dict); null = random init |
| `pretrain_use_ema` | `bool` | `false` | use the checkpoint's EMA weights (`state_dict_ema`) |
| `pretrain_reinit` | `Optional[str]` | `null` | comma-separated parameter-name substrings that are NOT loaded (kept at init, trained as fresh parameters) |
<!-- END model -->

## `opt`

<!-- BEGIN opt -->
**Optimizer**

| field | type | default | meaning |
|---|---|---|---|
| `opt` | `str` | `"muon"` | `muon`: Muon for the matrices (2-D) and convolution filters (4-D) of encoder/decoder/bottleneck, AdamW (lr x 0.45, eps 1e-10) for the rest, including the 3-D relative-position bias tables of the attention; `adamw`: AdamW for all (no decay on biases/norms/embedding) |
| `weight_decay` | `float` | `0.01` | decoupled weight decay |
| `betas` | `Tuple[float, float]` | `(0.9, 0.95)` | AdamW betas |
| `opt_eps` | `float` | `1e-08` | AdamW epsilon (`adamw` only) |
<!-- END opt -->

## `sched`

<!-- BEGIN sched -->
**Learning rate**

| field | type | default | meaning |
|---|---|---|---|
| `sched` | `str` | `"cosine"` | `cosine`: linear warm-up, then cosine decay to `min_lr`, stepped per optimizer step |
| `lr` | `float` | `0.015` | peak learning rate (Muon group / AdamW) |
| `min_lr` | `float` | `1e-06` | final learning rate |
| `warmup_epochs` | `int` | `5` | linear warm-up length (epochs) |
| `warmup_lr` | `float` | `1e-05` | learning rate at the start of the warm-up |
<!-- END sched -->

## `quant`

Used by `qat.py` and `tools/calibrate_quant.py` only ([QAT.md](QAT.md)); `train.py` ignores it.

<!-- BEGIN quant -->
**Quantisation**

| field | type | default | meaning |
|---|---|---|---|
| `fp16_ops` | `str` | `"enc_stages.0.swin.block.window_attention.to_qkv,enc_stages.0.swin.block.window_attention.to_out,enc_stages.0.swin.block.feed_forward.net.0,enc_stages.0.swin.block.feed_forward.net.2,dec_stages.2.up.cg_reduce,dec_stages.2.up.cg_pw,dec_stages.2.up.cg_expand,dec_stages.2.swin.block.feed_forward.value_proj,dec_stages.2.swin.block.feed_forward.gate_proj,dec_stages.2.up.linear,dec_stages.1.up.cg_reduce,dec_stages.1.up.cg_geglu_pw,dec_stages.1.up.cg_expand,dec_stages.2.swin.block.feed_forward.fc2"` | comma-separated quantised-operator names that stay in fp16 (the mixed split; default: the released split) |
| `boundary_modes` | `str` | `"S2:qop,PS0:qop,U0:pt,PS1:qop,PS2:qop"` | formats of the FP8 stage boundaries: `<boundary>:<mode>` list, mode `pt` (per-tensor scale) or `qop` (consumer-native codes) |
| `p2_fold` | `bool` | `true` | recorded in the bundle: the producer of the last boundary folds its epilogue into one fused multiply-add |

**Calibration**

| field | type | default | meaning |
|---|---|---|---|
| `calibration_batches` | `int` | `64` | validation batches used for the calibration (cropped like validation batches) |
| `calibration_seed` | `int` | `0` | seed of the random subsampling of the calibration |
| `calibration_pad_mode` | `Optional[str]` | `null` | band-edge padding of the calibration crops (`replicate`, `type_aware`, ...); null = `train.random_freq_crop_pad_mode`. The `type_aware` recipe calibrates with `replicate` and trains / evaluates with `type_aware` ([QAT.md](QAT.md#pad-mode)) |
| `clamp_fit_steps` | `int` | `600` | Adam steps of the per-site fit of the hard clamp bounds |

**Fine-tuning and output**

| field | type | default | meaning |
|---|---|---|---|
| `learn_bounds` | `bool` | `true` | train the calibrated clamp bounds in their own parameter group without weight decay |
| `bounds_lr_mult` | `float` | `1.0` | learning-rate multiplier of the clamp-bound group |
| `bundle_dir` | `Optional[str]` | `null` | output directory of the deploy bundle; if null: `<output_dir>/<log_name>/bundle` |
| `export` | `bool` | `true` | after the fine-tuning also write the runtime weight set to `<output_dir>/<log_name>/weights` |
| `limit_smooth_bounds` | `bool` | `true` | pull the smooth clamp bounds of the two last decoder skip normalisations that exceed the consumer's +-64 guard inside it (untrained bounds start at +-64; function kept, see TRAINING.md) |
| `hc_hi_clip` | `Optional[float]` | `4.25` | upper clip of the calibrated `hc_hi` bound in that export (the runtime's GELU domain, see EXPORT.md); none = no clip |
<!-- END quant -->

## Example

`configs/examples/example_quickstart.json` (the quickstart on synthetic data); the other
files in `configs/examples/` are the released fine-tuning recipes.

<!-- BEGIN example -->
```json
{
  "train": {
    "log_name": "example_quickstart",
    "output_dir": "experiments",
    "seed": 911,
    "device_index": 0,
    "data_version": "example",
    "data_root": null,
    "num_workers": 2,
    "model_input_freq_len": 1638,
    "normalize_input": true,
    "batch_size": 8,
    "accumulate_grad_batches": 4,
    "epochs": 2,
    "patience_epochs": 5,
    "early_stop_min_delta": 0.0,
    "clip_grad": 1.0,
    "log_interval": 5,
    "reload_dataloaders_every_n_epochs": 1,
    "use_ema": true,
    "ema_decay": 0.999,
    "loss_name": "lognmse",
    "loss_eps": 1e-08,
    "loss_omega": 1.0,
    "loss_nmse_add": 0.003,
    "loss_log_weight": 0.005,
    "fresh_param_lr_mult": 1.0,
    "fresh_param_warmup_epochs": 0,
    "random_freq_crop_min_prb": 1,
    "random_freq_crop_max_prb": 273,
    "random_freq_crop_align": 6,
    "random_freq_crop_dist": "log_uniform",
    "random_freq_crop_full_prob": 0.0,
    "random_freq_crop_pad_mode": "replicate",
    "random_freq_crop_batch_pad": true,
    "random_freq_crop_batch_pad_mode": "strat4_exact",
    "edge_ramp_tau": 8.0,
    "val_masked_crop": true,
    "random_freq_crop_strat4_exact_k": [0.4, 0.3, 0.2, 0.1]
  },
  "model": {
    "num_signals": 4,
    "embed_in_channels": 2,
    "embed_freq_factor": 2,
    "single_symbol": true,
    "enc_channel_pattern": [32, 64, 128],
    "dec_channel_pattern": [32, 64, 128],
    "stage_downsample_factors": [4, 4, 2],
    "enc_block_type_pattern": ["swin", "conv_geglu", "swin"],
    "dec_block_type_pattern": ["swin", "conv_geglu", "swin"],
    "conv_geglu_kernel": 25,
    "bottleneck_conv_geglu_kernel": 19,
    "enc_num_heads_pattern": [2, 2, 6],
    "dec_num_heads_pattern": [2, 2, 6],
    "enc_head_dim_pattern": [16, 16, 16],
    "dec_head_dim_pattern": [16, 16, 16],
    "enc_window_h_pattern": [16, 16, 16],
    "dec_window_h_pattern": [32, 32, 16],
    "enc_ffn_pattern": ["mlp", "mlp", "mlp"],
    "dec_ffn_pattern": ["mlp", "mlp", "geglu"],
    "mlp_expansion": 2,
    "pad_mode": "replicate",
    "use_allocation_attention_mask": true,
    "dec_feat_skip_mode": ["concat_s2d4_bd16_k15_pwgate_bd32exp_coarse", "concat_s2d4_bd16_rk33_geglu_coarse", "concat_geglu_blockdense16_c3_k33_1tap"],
    "legacy_rng_compat": true,
    "pretrain_path": null,
    "pretrain_use_ema": true,
    "pretrain_reinit": null
  },
  "opt": {
    "opt": "muon",
    "weight_decay": 0.01,
    "betas": [0.9, 0.95],
    "opt_eps": 1e-08
  },
  "sched": {
    "sched": "cosine",
    "lr": 0.001,
    "min_lr": 1e-06,
    "warmup_epochs": 0,
    "warmup_lr": 1e-05
  }
}
```
<!-- END example -->
