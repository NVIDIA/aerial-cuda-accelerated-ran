<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# ML beamformer (MLBF) training framework

This package trains the **M3 ML beamformer**. M3 is a neural downlink MU-MIMO
precoder that maps the channels of a co-scheduled UE group to a joint precoding
matrix. It is the learned alternative to regularized zero-forcing (rZF) and
iterative WMMSE. It is sized for the latency budget of the L1 runtime: about
18k parameters and two unfolded stages.

Two checkpoints can be reproduced:

| Model | Objective | Params | How it is trained |
|---|---|---|---|
| `m3` | Sum rate with a cap-aware training signal | 17,993 | From scratch, 6000 epochs |
| `m3_alpha` | Per-UE alpha-fairness (alpha = 0.1) | 17,993 | Fine-tune of `m3`, 2 x 400 epochs, rZF lambda = 0.3 K, CUDA-parity physics |

Everything here is self-contained. You generate channels, run the recipe, and
read the test table. Training reads only HDF5 and needs nothing from the rest
of the SDK.

The trainer writes PyTorch checkpoints (`.pt`). The CUDA runtime
(`cuPHY/src/cuphy/ml_bfw`) instead embeds an FP16 weight pack in the MLBFWPK1
format, chosen at build time. `training/export_weights.py` converts a
checkpoint into that pack (§7.3).

---

## 1. What the model solves

For one co-scheduled group, the gNB knows each UE's channel `H_k` and must
choose a precoder `V` within a total power budget. The goal is to maximize the
achievable rate of every UE at once. These rates conflict directly: power spent
nulling interference at one UE is power not delivered to another.

| | How it chooses `V` | Weakness |
|---|---|---|
| rZF | One matrix inverse of the stacked channel | Ill-conditioned when UEs are spatially close |
| WMMSE | Iterates to a local optimum of the weighted MSE | Tens of iterations per group, per PRG, per slot |
| **MLBF** | One forward pass, two unfolded stages | Needs training, and generalizes only over the group sizes it saw |

MLBF is trained **without precoder labels**. The loss is the mutual information
that the predicted precoder actually achieves, so the network is scored on the
objective itself. It is not scored on its distance to a WMMSE solution, which is
only a local optimum anyway.

---

## 2. Model architecture (M3)

The network never emits `V` directly. Per UE, it predicts the WMMSE auxiliary
variables: a Hermitian weight `S_k` and a matrix `T_k`. It also predicts one
scalar regularization `mu` per group. An analytic layer then solves for the
precoder:

```
V = (H^H S H + mu I)^-1 H^H T,    renormalized to unit total power
```

This is the exact WMMSE precoder update, with its weights predicted instead of
iterated. Because the matrix solve stays analytic, the output is a valid
precoder by construction. The body only has to learn the part that is expensive
to iterate.

### 2.1 Unfolded stages

Stage 1 starts from rZF (`V0`) and its analytic auxiliaries `(S0, T0)`. Each
stage runs in four steps:

1. The body predicts `S = S0 + dS`, `T = T0 + dT` and `mu`, as a residual on
   the previous auxiliaries.
2. The physics layer solves for `V`.
3. The analytic auxiliaries are recomputed from `V`.
4. The next stage runs with the same weights.

M3 uses **2 stages**, with the loss applied to both through
`--stage_weights 0.3,1.0`.

### 2.2 The body

| Part | M3 | Flag |
|---|---|---|
| Per-UE `H` features | 1x1 convolution `Linear(2 d_max -> 8)` shared over the 64 antennas, GELU, then mean-pool over antennas | `--h_conv_channels 8 --h_pool mean` |
| Token input | `[H_emb(8), S0 (32), T0 (32), SNR/30, rank one-hot (4)]` = 77 values | |
| Local encoder | `77 -> 32 -> 64`, split into `t_per_ue = 2` tokens of width 32 | `--local_hidden 32 --t_per_ue 2 --d_ue 32` |
| Token canvas | `16 UE x 2` = 32 tokens, zero-padded, with a key-padding mask | |
| SNR FiLM | Per token, from that UE's SNR | |
| Transformer | 1 pre-LN layer, 4 query heads and **1 K/V head (MQA)**, FFN 32 | `--n_tx_layers 1 --n_heads 4 --kv_heads 1 --d_ffn 32` |
| Output head | Per UE `64 -> 64 -> 48` = `dS` (16, made Hermitian) + `dT` (16 complex) | `--output_hidden 64` |
| `mu` head | Masked mean-pool `32 -> 16 -> 1`, `mu_rel = 0.01 + sigmoid(.)`, `mu = mu_rel * E + 1` with `E` the squared Frobenius norm of `H` over `N` | |

There is **no positional encoding**, so the body is permutation equivariant:
relabelling the UEs permutes the output identically. One model serves every
group size up to 16 UEs and every rank layout up to 4 layers per UE, with
`K = sum of ranks <= 32`.

### 2.3 Physics layer

`--physics_mode` selects how `V` is solved inside training:

| Mode | Solve | Used by |
|---|---|---|
| `fast` | `N x N` LU solve of the primal system (reference) | `m3` |
| `cuda_parity` | The deployed CUDA path: each `S_k` is projected to positive definite (eigenvalues floored at `1e-4` times the spectral norm of `S_k`), then the `K x K` Woodbury dual is solved by Cholesky with floored pivots | evaluation of `m3_alpha` |
| `cuda_parity_fastchol` | Same as `cuda_parity`, but with `torch.linalg.cholesky` (faster) | `m3_alpha` training |

With a `cuda_parity*` physics, the body also switches to CUDA's tanh-form GELU
(`--gelu tanh`). Training, evaluation and the kernel then compute the same
function.

### 2.4 Objective

| `--loss` | Per-stage loss | Used by |
|---|---|---|
| `sumrate` | `-sum_k MI_k / K` | `m3` |
| `alpha` | `-mean_k U(MI_k)`, `U(x) = (x^(1-a) - 1) / (1 - a)` | `m3_alpha` (`--alpha 0.1`) |

`alpha = 0` is sum rate and `alpha = 1` is proportional fairness. With
`alpha = 0.2`, the weak UEs improve further, but the model loses 1.6 Q points
and fails the capacity gate. `0.1` is the setting that keeps both.

**Cap-aware signal.** The deployment gate is a worst case: MI at `16x2` and
`8x4` @ 25 dB must both reach 180. An average loss does not see that, so three
mechanisms concentrate the gradient on it:

- `--cap_hinge 0.5`: adds `0.5 * relu(183 - MI)^2 / K` on batches with
  `K >= 32` at SNR >= 20 dB.
- `--cap_replay_prob 0.25`: forces a quarter of the batches onto `8x4` or
  `16x2` at `snr_max`.
- `--select_cap_aware`: prefers checkpoints that pass the gate.

**rZF regularizer.** By default, the rZF init uses the deployed
`lambda = 0.5 K / ||H||_F^2`, which is effectively plain ZF. `m3_alpha` instead
uses the MMSE form `lambda = 0.3 K` (`--rzf_lambda_c 0.3`). This value is stored
in the checkpoint, and the rZF that runs at inference must use the same
lambda. The weights and the regularizer belong together.

---

## 3. The channel dataset

The dataset follows TR 38.901 UMa: single sector, 3.5 GHz, 50 Hz max Doppler.
The gNB has 64 antennas (4x8, dual cross-pol, 38.901 element pattern). Each of
the 16 UEs has 2 RX (dual-pol, omni), so it can take 2 layers. Each drop is one
narrowband snapshot stored as `H [64, 32]` complex64, where each block of 2
consecutive columns is one UE. A training group with ranks `r_1..r_n` uses the
first `K = sum r_k` columns, with consecutive blocks of `r_k` columns per
scheduled UE. `K` therefore never exceeds the 32 stored columns.

A scheduled UE is therefore a block of `r_k` receive columns, not necessarily
one physical UE. A rank-1 UE can be one RX port of a physical UE, and a rank-4
UE spans two physical UEs. This is how `m3` and `m3_alpha` were trained and
scored, and the recipes keep it so that both reproduce. Grouping by physical
UE would need at least 4 RX per UE in the dataset, and new reference scores.

**Pathloss and shadow fading are disabled on purpose.** `H` therefore carries
only the spatial structure of the drop: cluster and ray geometry, LOS
condition, K-factor, array response and element patterns. The training loop
supplies the level. Each batch draws a base SNR from `U[--snr_min, --snr_max]`
(0..30 dB). Each UE then gets `base + U[-5, +5]` dB (`--snr_var`), and its
columns are scaled by `sqrt(10^(SNR/10))` against unit noise.

### 3.1 File format

The trainer reads every `channels_*.h5` file in `--channel_dir`, so channels
from any source train as long as they follow this layout. Each file (shard)
holds:

| Object | Type and shape | Meaning |
|---|---|---|
| `H/sample_<i>` | complex64 `[64, 32]` | One drop: 64 gNB antennas x 32 receive columns, 2 consecutive columns per UE |
| `seeds` | int64 `[n_drops]` | One ID per drop, unique across all shards |

Rules the trainer relies on:

- **At least 10 shards.** The 80/10/10 split is made by shard, over the file
  names in sorted order (§5).
- **Samples are read in sorted name order.** Zero-pad `<i>` to one width
  (`sample_0000` ... `sample_0999`) so the name order is the drop order.
- **`seeds` identifies drops.** The trainer refuses a dataset in which an ID
  appears twice, in one shard or across shards, because that drop could land
  in two splits. Any unique integer works; it need not be a simulator seed.
- **Level.** `H` carries no pathloss: the trainer scales it by the SNR against
  unit noise. The generated set has a mean `|h|^2` of about 1.8 per entry. A
  dataset at another level shifts every training and evaluation SNR by
  `10 log10` of the ratio, so normalise to a similar level.

The file attributes (`N_tx`, `N_ue`, `carrier_freq_ghz`, ...) and
`metadata.json` record how `generate_channels.py` made the data. The trainer
does not read them. Any shape other than `[64, 32]` is rejected (§10); see
§3.2 for other array sizes.

### 3.2 Other array sizes

The recipes, the reference scores and the CUDA runtime all assume 64 gNB
antennas and 32 receive columns (16 UEs x 2 RX). Other sizes are not
supported. Training one means changing code, not only flags, and the result
cannot run in the current runtime, which is built for 64 antennas
(`ML_BFW_MODEL_GNB_ANT` in `cuPHY/src/cuphy/ml_bfw/ml_bfw_model.h`).

The weight shapes do not depend on the antenna count: each UE's channel is
embedded antenna by antenna with shared weights and then mean-pooled. They do
depend on the per-UE block size (`--d_max 4`, ranks 1..4) and the token canvas
(16 UEs). For a research run at another size, these are the places to change:

| What | Where |
|---|---|
| Channels | `generate_channels.py`: `--gnb_ant_rows`, `--gnb_ant_cols`, `--gnb_polarization` set the antenna count; `--N_ue` and the UE array set the columns |
| Antenna count | `N_ANT` in `train_mlbf.py`, used by the physics layers and the dataset shape check |
| Column canvas | the `[N_ANT, 32]` shape check in `main()`, `max_k = 32` in `sample_config_mixed()`, `--cap_hinge_K` |
| UE canvas | `M3Config.n_ue_max` (16) and `--max_ue` |
| Evaluation | `EVAL_CONFIGS` (every layout must fit the canvas), `QUICK_EVAL_LABELS`, `CAP_BINS` and `CAP_THRESHOLD`, which is calibrated for 64 x 32 |

The scores in §6.3 do not carry over to another size, and a cached
`wmmse_references.json` is recomputed because its shard fingerprints differ.

---

## 4. Environment setup

Training and channel generation have different minimums:

| Task | Python | PyTorch | Other |
|---|---|---|---|
| Training (`training/`, `tests/`) | 3.10+ | 2.4+ | `numpy`, `h5py` |
| Generation (`dataset_gen/`) | 3.11+ | 2.9.1+ | `sionna>=2.0` |

The generation minimums are Sionna 2.0's own requirements. Training was last
tested with Python 3.13, PyTorch 2.12, NumPy 2.4 and h5py 3.16. Use a PyTorch
build that matches your CUDA runtime:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cu128 torch
pip install -r requirements.txt
pip install 'sionna>=2.0'        # only to generate channels; needs Python 3.11+
```

`requirements.txt` covers training only, which never imports Sionna. If you
already have a dataset, skip the last line. A GPU is assumed. CPU works, but it
is only useful for confirming that the pipeline runs.

### 4.1 Running the tests

The unit tests in `tests/` are not part of `cuPHY/test/cuphy_unit_test.sh`,
any CTest target or CI, so run them by hand after changing anything in this
package or in `../common/`.
They need only the training packages (`torch`, `numpy`, `h5py`), no GPU, no
dataset and no Sionna. A CPU-only PyTorch build is enough:

```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install numpy h5py
cd cuPHY/examples/ml/ml_bf_training_framework
python3 -m unittest discover -s tests -v
python3 -m unittest discover -s ../common/tests -v
```

Run the last two commands from this directory. The second covers the weight
pack container that the exporter shares with the other cuPHY ML runtimes. The
tests build tiny synthetic HDF5 shards in a temporary directory and run short
training and scoring passes on CPU, so they take about two minutes. They were
last run with Python 3.12, PyTorch 2.12, NumPy 2.4 and h5py 3.16.

One test re-exports the shipped weight pack
(`cuPHY/src/cuphy/ml_bfw/weights/ml_bfw_weights_conv_h_p4.bin`) and checks
that the result is byte for byte the same. It is skipped when that file is
missing, so run it from a full checkout after changing the exporter or the
weight pack.

---

## 5. Generating the dataset

```bash
cd dataset_gen
./generate_uma_dataset.sh                                       # 100000 drops, 1.6 GB, ~20 min
OUTPUT_DIR=/data/uma32 NUM_SEEDS=10000 ./generate_uma_dataset.sh # quick check
```

The output is `channels_<start>_<end>.h5` shards of 1000 drops, plus a
`metadata.json`. The trainer splits shards 80/10/10 into train/validation/test
under a fixed seed, so the split is stable across runs and no drop appears in
two splits, so a dataset needs at least 10 shards. The trainer rejects any
dataset that is not `[64, 32]`.

Each drop is identified by its seed, and each seed must live in exactly one
shard. A rerun into an existing directory overwrites only the shards it names
itself. The generator therefore refuses to start if an existing shard holds
some of its seeds under another name, for example an earlier run with another
`SAMPLES_PER_FILE`. The trainer reads every shard's `seeds` vector and refuses a
dataset that stores a seed twice. Neither deletes anything; move the stale
shards away or generate into a fresh directory.

---

## 6. Training

### 6.1 Quick check

Before a full run, check that the pipeline works end to end on your dataset
and GPU:

```bash
cd training
python3 train_mlbf.py --channel_dir /data/uma32 --output_dir /data/runs/check \
    --epochs 2 --eval_samples 32
```

It took about 8 minutes on one GPU, most of it the rZF and WMMSE references
(§7). With the default `--eval_samples 2000` the references alone take about
1.5 h per split, so even a 2-epoch run would take 3 h. The run trains,
evaluates, writes checkpoints and ends with the test table (§8). Its scores
mean nothing after 2 epochs: expect negative gap recovery and a cap FAIL. Only
check that every step completes and the output files are there.

Use a separate `--output_dir` for the check. Its `wmmse_references.json` was
computed with 32 samples, so a full run never reuses it.

### 6.2 The recipes

```bash
cd training
CHANNEL_DIR=/data/uma32 OUT_BASE=/data/runs ./run_curriculum.sh m3
CHANNEL_DIR=/data/uma32 OUT_BASE=/data/runs ./run_curriculum.sh m3_alpha
```

Or run `./run_curriculum.sh all` to chain both. `m3_alpha` warm-starts from
the raw weights (not the EMA weights) of `$OUT_BASE/m3/best_model.pt`, as the
shipped `m3_alpha` was. To fine-tune another `m3` checkpoint instead,
set `M3_CKPT=/path/to/m3.pt`. Each stage starts in an empty directory: when you
rerun a stage, the script moves the previous output to `<dir>.prev-<timestamp>`
and deletes nothing. A later stage therefore never picks up a checkpoint from an
earlier run.

| Stage | From | Loss | Physics | rZF lambda | LR (cosine) | Epochs | Selection |
|---|---|---|---|---|---|---|---|
| `m3` | scratch | sum rate | `fast` | deployed | 1e-3, T0 200, x2 per cycle, peak halves | 6000 | best gap, cap-aware |
| `m3_alpha` 1/2 | `m3` | alpha 0.1 | `cuda_parity_fastchol` | 0.3 K | 1e-4, one 400-epoch cycle | 400 | last epoch |
| `m3_alpha` 2/2 | 1/2 | alpha 0.1 | `cuda_parity_fastchol` | 0.3 K | 5e-5, one 400-epoch cycle | 400 | last epoch |

These settings are shared by all stages:

- SNR: uniform 0..30 dB, +/-5 dB per UE.
- Sampling: `rank_weights 1,4,2,5`, 2..16 UEs, mixed-rank probability 0.5.
- Batches: 256 per batch, 100 batches per epoch.
- Cap-aware signal (hinge 0.5, replay 0.25).
- EMA 0.999, with the `mu` head at 0.1x LR.

On one RTX PRO 4500, an `m3` epoch takes about 4 s, so 6000 epochs take about
7 hours plus evaluations. An alpha epoch takes about 6 s with the CUDA-parity
physics, so each 400-epoch pass takes about 40 minutes.

`m3_alpha` is the **last-epoch raw weights** of pass 2, copied to
`$OUT_BASE/m3_alpha/m3_alpha.pt`. They are not the EMA weights. The script
checkpoints the last epoch of each alpha pass for this purpose.

### 6.3 What to expect

On the test split, over 12 group layouts x 6 SNRs (0..25 dB), the shipped
checkpoints score as follows. These are the reference evaluation numbers: raw
weights, with `m3_alpha` on the CUDA-parity physics. The trainer's own test
table uses EMA weights and the training physics, so expect differences of a few
tenths.

| Model | Mean gap recovery (Q) | Cap (min 16x2/8x4 @ 25 dB) | Low-5% UE MI | Jain |
|---|---|---|---|---|
| `m3` | 86.1% | 180.3 (PASS) | 2.91 | 0.826 |
| `m3_alpha` | 87.7% | 180.7 (PASS) | 3.94 | 0.863 |

`m3_alpha` gives the weakest 5% of UEs +36% MI, without losing quality. The
lambda = 0.3 K rZF is a better initializer at low and mid SNR.

**Runs are not bit-reproducible.** Both stages are seeded (`--seed 1`), but
cuBLAS and cuSOLVER are not deterministic, so expect a few tenths of a point of
spread on Q between reruns. The shipped `m3` was trained unseeded.

**Limitation: no FP16-runtime robustness training.** The shipped `m3_alpha`
was also trained with CUDA-calibrated noise injected into the training loop,
to make it robust to the FP16 rounding of the CUDA runtime. This recipe leaves
that out and keeps only the alpha-fairness objective. As a result:

- A retrained `m3_alpha` will not match the shipped weights, even within the
  run-to-run spread above.
- The trainer scores a retrained model in PyTorch, in FP32. That says nothing
  about how it behaves in the FP16 CUDA runtime, and the size of that
  degradation has not been measured for models trained with this recipe.
- Before deploying a retrained model in place of the shipped weights, score it
  in the CUDA runtime itself, not only with this trainer.

### 6.4 Direct invocation

Every recipe flag can be passed straight to the trainer. For example, here is
pass 2 of `m3_alpha`:

```bash
cd training
python3 train_mlbf.py \
    --channel_dir /data/uma32 --output_dir /data/runs/m3_alpha \
    --loss alpha --alpha 0.1 \
    --physics_mode cuda_parity_fastchol --rzf_lambda_c 0.3 \
    --cap_hinge 0.5 --cap_replay_prob 0.25 --select_cap_aware \
    --select_mode latest --seed 1 \
    --epochs 400 --lr 5e-5 --lr_t0 400 --ckpt_every 400 \
    --resume /data/runs/m3_alpha_ft1/checkpoint_ep400.pt
```

The architecture flags default to M3. `python3 train_mlbf.py --help` lists every
flag, grouped by purpose.

### 6.5 Warm starts and collapse recovery

`--resume <ckpt>` is a warm start, not a resume. It loads only the checkpoint's
raw model weights. It is shape-safe: every tensor whose shape matches is
loaded, and the rest are re-initialised and listed. Everything else starts
fresh: the optimizer, the LR schedule, the EMA (from the loaded weights) and
the epoch count, so the run trains `--epochs` epochs from epoch 0. This is how
the `m3_alpha` passes chain, and the recipe depends on it.

A crashed run therefore cannot continue where it stopped. Warm-starting from
its last `checkpoint_ep<N>.pt` keeps the weights but restarts the LR schedule
and the EMA, so the result differs from an uninterrupted run. To reproduce a
recipe exactly, rerun the stage from the start.

Training also watches for collapse. If `16x2` MI at 25 dB falls below
`--collapse_threshold` (0.85) of the best seen, the trainer rolls back to the
best checkpoint and halves the LR, up to `--max_recoveries` times.

---

## 7. Evaluation

`train_mlbf.py` ends with a test pass over the held-out shards. The pass loads
the best checkpoint with its EMA weights and reports MI against rZF and
iterative WMMSE for every layout and SNR. Periodic evaluations during training
use the validation shards. Checkpoint selection always ranks the same bins: the
mean gap recovery of `16x2`, `8x4`, `16x1` and `8x2` at 25 dB, even on epochs
that evaluate the full grid.

Every bin compares the model, rZF and WMMSE on the same channels and the same
per-UE SNRs. Each bin takes the first `--eval_samples` (2000) samples of the
split. Every UE sits at the bin SNR unless `--eval_snr_var` adds a spread,
which is drawn from a fixed seed. The references are computed per split: val
for the periodic evaluations and checkpoint selection, test for the final test.
Both use 50 WMMSE iterations and always start from the deployed rZF. Expect
about 1.5 h per split on a recent GPU.

The references are cached to `wmmse_references.json` together with their
protocol: SNRs, spread, seed, sample count, iterations, and the name and content
fingerprint of every val and test shard. The recipe passes the `m3` file on to
`m3_alpha`, so both models are scored against the same numbers. To skip the
recomputation, pass the file back with `--ref_file`. A file whose protocol does
not match the run is recomputed rather than reused, including one computed on
another dataset whose shards share the same names.

### 7.1 Scoring a checkpoint

To score an existing checkpoint without training, pass it with `--eval_only`:

```bash
cd training
python3 train_mlbf.py --channel_dir /data/uma32 --output_dir /data/eval/m3_alpha \
    --eval_only /data/runs/m3_alpha/m3_alpha.pt --eval_weights raw \
    --ref_file /data/runs/m3_alpha/wmmse_references.json
```

This runs the test pass above on the checkpoint and writes `eval_results.txt`
and `eval_results.json`. The architecture, physics, GELU form and
`rzf_lambda_c` are taken from the checkpoint, so it is scored as it was
trained; any of these flags given on the command line is overridden and
reported. Only test references are needed: without a matching `--ref_file`,
only the test split references are computed.

`--eval_weights` selects which weights are scored, and the table header says
which:

- `ema` (the default) gives the EMA weights, so a `best_model.pt` scores
  exactly what the end-of-training test reported.
- `raw` gives the raw weights. These are the weights that are deployed, and
  the ones behind the reference scores in §6.3.

The two can differ, so compare a score only with one of the same kind.

### 7.2 Checkpoints and the runtime

A `best_model.pt` or `m3_alpha.pt` is a trainer artifact, not a runtime input.
It holds the weights with the tensor names and `args` keys of the reference
implementation (`arch m1`, `input_mode conv_h`), and its `args` record how it
was trained, including `rzf_lambda_c`. The CUDA runtime does not read `.pt`
files. It embeds an FP16 MLBFWPK1 weight pack of the same 38 tensors, selected
with the CMake option `ML_BFW_MODEL_WEIGHT_FILE`; §7.3 converts one into the
other.

Two things to check before a retrained model replaces the shipped one:

- The runtime's rZF initial precoder always uses the deployed regularizer,
  `0.5 K / ||H||_F^2`, which is the trainer's default. Any `--rzf_lambda_c`,
  even `0.5`, selects the other form, `rzf_lambda_c K / P_total`, so a model
  trained with it (as `m3_alpha` is) starts from a different precoder in
  training than in the runtime.
- The runtime computes in FP16, and this recipe does not train for it (§6.3).

### 7.3 Exporting a checkpoint to the runtime

`export_weights.py` writes the weight pack from a checkpoint:

```bash
cd training
python3 export_weights.py --ckpt /data/runs/m3_alpha/m3_alpha.pt --out /data/runs/m3_alpha/m3_alpha.bin \
    --compare ../../../../src/cuphy/ml_bfw/weights/ml_bfw_weights_conv_h_p4.bin
```

| Flag | Meaning |
|---|---|
| `--ckpt` | `best_model.pt`, `m3_alpha.pt`, `checkpoint_ep*.pt`, or a bare state_dict |
| `--out` | The `.bin` weight pack to write |
| `--weights` | `raw` (default) exports `model_state_dict`, the weights the shipped pack holds. `ema` exports the EMA weights, which are what the trainer scores (§7.1) |
| `--compare` | Also report, tensor by tensor, how the export differs from an existing pack |

The exporter casts each of the 38 tensors the kernels bind to FP16 in its
PyTorch layout, in the order the runtime reads them. It stops, listing every
problem, if a tensor is missing, has a shape other than the deployed M3
configuration, holds a non-finite value, or overflows FP16; if the checkpoint
holds parameters the runtime has no slot for (for example a second transformer
layer); or if its recorded architecture arguments (`--n_tx_layers`,
`--n_stages`, `--d_ue`, `--mu_min`, `--mu_max`, ...) differ from the deployed
model. It prints the largest FP16 rounding error, the training arguments the
checkpoint records, and a warning when the checkpoint was trained with any
`--rzf_lambda_c` (§7.2) or with `--gelu erf`, since the runtime computes the
tanh form. It writes through a temporary file, so a failed export never
leaves a truncated pack at `--out`. Exporting the shipped `m3_alpha` weights
reproduces `ml_bfw_weights_conv_h_p4.bin` byte for byte, and a test checks
that.

To run the exported model, configure the runtime build with the new pack and
rebuild the runtime library, which embeds the pack at build time. Run this
inside the Aerial container, from the SDK root (`/opt/nvidia/cuBB`, where
`CMakePresets.json` lives, not from `training/`), with the pack at a path the
container can read. Pass the same explicit build directory to both commands:
preset build directories differ between presets (`phase4-*` presets, for
example, do not use `build-<preset>`).

```bash
cd /opt/nvidia/cuBB
cmake --preset phase4-perf-x86_64 -B /tmp/mlbf-export-build \
      -DACAR_ENABLE_ML_BFW=ON \
      -DML_BFW_MODEL_WEIGHT_FILE=/data/runs/m3_alpha/m3_alpha.bin
cmake --build /tmp/mlbf-export-build --target ml_bfw_runtime
```

On an Arm (Grace) host use `phase4-perf-aarch64`. The build copies the pack
into `lib_ml_bfw_runtime.so`. After re-exporting to the same path, the build
step alone picks up the new weights; a pack at a new path needs the configure
step too.

The container format itself (header, manifest, FP16 payload) is shared with
the other cuPHY ML runtimes and lives in `../common/weight_pack.py`.

---

## 8. Reading the results

A run directory contains:

| File | Contents |
|---|---|
| `best_model.pt` | Selected checkpoint: raw weights, EMA weights, `config`, the full `args`, references |
| `checkpoint_ep<N>.pt` | Periodic checkpoints (`--ckpt_every`) |
| `m3_alpha.pt` | `m3_alpha` pass 2 only: the shipped weights |
| `final_results.json`, `results.txt` | Final test table, mean gap recovery and the cap check |
| `eval_results.json`, `eval_results.txt` | `--eval_only` runs only: the same table for the scored checkpoint (§7.1) |
| `wmmse_references.json` | Val and test rZF/WMMSE references and their protocol, reusable with `--ref_file` |
| `eval_history.jsonl` | One record per evaluation, for plotting curves |
| `milestones.log` | Start, each new best, collapses, early stop and completion |
| `training.log`, `state.json` | Per-epoch log and the latest evaluation state |
| `console.log` | Full stdout of the run, written by `run_curriculum.sh` |

The headline number is **gap recovery**: how much of the distance between rZF
and iterative WMMSE the model closes, per configuration. 100% means the model
matches WMMSE at a fraction of the cost. Above 100% is real at high SNR,
because WMMSE is only a local optimum. Read it per configuration. Gap recovery
looks extreme where rZF and WMMSE are close, for example in mixed-rank groups at
25 dB, so also check the cap line.

---

## 9. File map

```
ml_bf_training_framework/
├── README.md                          this file
├── requirements.txt
├── dataset_gen/
│   ├── generate_channels.py           TR 38.901 UMa drops -> HDF5 (needs Sionna)
│   ├── generate_uma_dataset.sh        the 16 UE x 2 layer geometry
│   └── shard_names.py                 shard naming and overlap check
├── training/
│   ├── train_mlbf.py                  M3 model, physics, losses, training, test pass
│   ├── run_curriculum.sh              the m3 and m3_alpha recipes
│   └── export_weights.py              checkpoint -> MLBFWPK1 runtime weight pack
└── tests/                             CPU-only, python -m unittest discover -s tests
    ├── test_train_mlbf.py             ranks, SNR prep, MI, gradients, eval bins, CLI, train/warm start/eval
    ├── test_run_curriculum.py         stage hand-off of run_curriculum.sh, with a stub trainer
    ├── test_shard_identity.py         no seed in two shards
    └── test_export_weights.py         tensor checks, raw/EMA, CLI, byte-exact shipped pack

../common/
├── weight_pack.py                     weight pack container shared by the cuPHY ML runtimes
└── tests/test_weight_pack.py          byte layout, round trip, malformed packs
```

To run the tests, see §4.1.

`train_mlbf.py` is deliberately one file. The model, the physics, the rate model
and the references have to agree exactly on block layout and normalization, and
splitting them has historically been where that agreement broke.

---

## 10. Troubleshooting

**`SystemExit: Sionna 2 is required to generate channels`**: only
`dataset_gen/` needs Sionna. Run `pip install 'sionna>=2.0'`, or obtain a
dataset and train without it.

**`no channels_*.h5 under <dir>`**: `--channel_dir` must point at the directory
that holds the shards, not at a shard or at its parent.

**`already holds ... shard(s) that overlap seeds`** or **`the same drop seeds
are stored in more than one shard`**: the directory mixes shards of two
generation runs. Move the stale ones away, or regenerate into an empty
directory.

**`expected [64, 32] channels`**: the dataset was generated with another UE
antenna layout. Regenerate it with `generate_uma_dataset.sh`.

**`m3_alpha` cannot find `m3/best_model.pt`**: train `m3` first, or point
`M3_CKPT` at an existing `m3` checkpoint.

**CUDA out of memory**: lower `--batch_size`, which is 256 by default. Halving
the batch size and halving the learning rate is usually a fair trade.

**`[skip] non-finite step`**: a batch produced a NaN or Inf loss or gradient and
was dropped. A few per run are harmless. Many in a row mean the learning rate is
too high for the stage.

**Repeated `COLLAPSE` events**: the model is diverging and being rolled back.
Lower `--lr`.

**`m3_alpha` cap fails**: the fine-tune traded too much sum rate. Check that
`--alpha` is 0.1 and the LRs are 1e-4 then 5e-5. Values above 0.1 fail the gate.
