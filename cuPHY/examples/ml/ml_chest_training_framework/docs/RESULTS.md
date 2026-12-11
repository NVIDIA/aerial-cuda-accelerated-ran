# Results: NMSE on framework-generated UMa data

## Purpose

This page records NMSE measurements (SNR versus NMSE, for several allocation sizes and for the three entry types SIMO, CDM
and FDM) made with the framework's own tools, on data that the framework generates. The measured model is the deployed
reference checkpoint, which defines the level that a model trained with the two-stage recipe
([TRAINING.md](TRAINING.md#two-stage-training-from-scratch-with-type-aware-padding)) is compared with. The same commands evaluate a
model of that recipe ([below](#evaluating-a-model-of-the-two-stage-recipe)).

## What is measured

**Data.** The evaluation source is generated with `tools/generate_dataset.py` and its default channel settings (3GPP TR 38.901 UMa,
3.5 GHz, 30 kHz SCS, 273 PRB, 4 Rx antennas, 2 UE ports, UE speed 0-34 m/s): 8,192 clean-channel samples, seed 4242
(`uma_eval_a`; the commands are under "Reproduce"; a second set `uma_eval_b` with seed 777 is registered the same way). The noise is
added when loading ([DATA.md](DATA.md)). The evaluation versions `synth_eval_a_{simo,cdm,fdm}` of
[`configs/examples/data_registry_uma_reduced.json`](../configs/examples/data_registry_uma_reduced.json) use samples 0 to 8,191 of the
source with fixed noise (`resample` false): SIMO has one row per sample (8,192 rows) with SNR uniform in -10..30 dB; CDM and FDM have
two rows per sample (16,384 rows, one per layer) with SNR uniform in -13..27 dB. The same generator call on two machines gave
channels that agree to float16 rounding (largest difference 0.002 in one shard), so a regenerated set is equivalent, not
bit-identical. The training and validation samples come from a source with another seed (6599).

**Metric.** `eval_prb.py` ([EVAL.md](EVAL.md)): a row is cut into `1638 // (6N)` sub-bands of N PRB, each sub-band is
placed in the `v2` grid (192 / 384 / 768 / 1664 DMRS sub-carriers) at the whole-PRB start of the runtime, padded,
and the NMSE `sum|H_hat - H|^2 / sum|H|^2` is computed per (row, sub-band) on the row's DMRS comb. The **overall** value
(`nmse_db` of `per_prb.csv`) is the mean of these per-entry NMSEs in dB over all entries; "LS input" is the same statistic of
the least-squares estimate that is the network input. The per-SNR tables give the mean in dB over the entries of an SNR
bin; bins are 5 dB wide (`--snr_step 5`, nearest multiple of 5), so the SIMO bins are -10..30 and the CDM and FDM bins -15..25 dB
(the end bins hold the edges of the range: few entries, see the "entries" columns). In the summaries "mean all" is the
unweighted mean of the bin values present, "20..30 dB" the mean of the bins 20, 25 and 30 present (CDM and FDM: 20 and 25) and
"-10..0 dB" the mean of the bins -10, -5 and 0. Models are evaluated with the EMA weights (the default of `eval_prb.py`), FP16 with FP16
accumulation (`--fp16_accum`), `--grid_plan v2`, with the pad mode that they were trained with (`type_aware`: CDM
rows edge pair, SIMO and FDM rows replicate).

**Reference checkpoint.** The currently deployed model: 907,216 parameters, trained with `type_aware` padding. It was not trained on
this framework's data, so the tables below are an evaluation of it on the framework's synthetic data. It is loaded strictly
into the framework `ChestEstimator` (`models/checkpoint.py`: 22 known-unused tensors of the checkpoint file are dropped, see
[CHECKPOINTS.md](CHECKPOINTS.md)). The model section of `configs/examples/strat4_exact.json` is used as `--config`.

## Reproduce

```bash
cd cuPHY/examples/ml/ml_chest_training_framework
export ML_CHEST_DATA_ROOT=/path/to/data
# 1. evaluation source a (chest-gen environment, Sionna 2.x): 8,192 samples, about 15 s on a GH200
python tools/generate_dataset.py --output_dir $ML_CHEST_DATA_ROOT/uma_eval_a --num_samples 8192 --shard_size 4096 --seed 4242
# 2. one evaluation = tools/eval_modes.sh CKPT PAD_MODE OUT_DIR DATA_ROOT PRB_LIST (simo, cdm, fdm); 4,10,50,273 PRB: about 35 min on a GH200 shared with other jobs
REGISTRY=configs/examples/data_registry_uma_reduced.json PREFIX=synth_eval_a_ \
    tools/eval_modes.sh /path/to/checkpoint.ckpt type_aware evals/reference $ML_CHEST_DATA_ROOT 4,10,50,273
# 3. tables (omit --detail_prbs for a per-SNR table of every evaluated PRB)
python tools/make_results_tables.py --col "reference checkpoint, type_aware=evals/reference" --detail_prbs 4,10,50,273
```

`tools/eval_modes.sh` runs, per test mode (the `--ls_despread` flag only for CDM):

```bash
python eval_prb.py --config configs/examples/strat4_exact.json --ckpt CKPT \
    --data_version synth_eval_a_<mode> --data_registry configs/examples/data_registry_uma_reduced.json \
    --data_root $ML_CHEST_DATA_ROOT --prb_list 4,10,50,273 --grid_plan v2 --pad_mode PAD \
    --fp16_accum --snr_step 5 [--ls_despread] --out_dir OUT/<mode>
```

**Repeatability.** The evaluation is deterministic: the same checkpoint on the same data, run twice, gives byte-identical
`per_prb.csv` and `per_prb_per_snr.csv`. This does not measure sampling noise: the 8,192 samples are one draw, and the same rows
(same channels, same noise) are scored for every model, so differences between models are paired. No confidence intervals were
computed.

## Reference checkpoint on the synthetic evaluation set a

Overall NMSE in dB (lower is better), `type_aware` padding, evaluation set a:

| PRB | SIMO | CDM | FDM | SIMO, LS input | CDM, LS input | FDM, LS input |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | -18.176 | -15.458 | -15.914 | -9.544 | -7.804 | -6.578 |
| 10 | -19.896 | -17.258 | -17.594 | -9.676 | -7.922 | -6.710 |
| 50 | -22.495 | -20.059 | -20.176 | -9.886 | -8.121 | -6.920 |
| 273 | -24.255 | -21.908 | -21.972 | -10.043 | -8.272 | -7.078 |

Per mode, the summary of the SNR bins for all four PRB values and the NMSE per SNR bin for 4, 10, 50 and 273 PRB:

### SIMO: summary (NMSE dB)

| PRB | stat | reference checkpoint, type_aware |
|---:|---|---:|
| 4 | mean all | -18.147 |
| 4 | 20..30 dB | -29.630 |
| 4 | -10..0 dB | -6.727 |
| 10 | mean all | -19.873 |
| 10 | 20..30 dB | -31.460 |
| 10 | -10..0 dB | -8.377 |
| 50 | mean all | -22.480 |
| 50 | 20..30 dB | -34.086 |
| 50 | -10..0 dB | -11.012 |
| 273 | mean all | -24.223 |
| 273 | 20..30 dB | -35.557 |
| 273 | -10..0 dB | -12.918 |

### SIMO, 4 PRB (NMSE dB; 557056 sub-band entries)

| SNR (dB) | reference checkpoint, type_aware | entries |
|---:|---:|---:|
| -10 | -3.752 | 34204 |
| -5 | -6.394 | 70380 |
| 0 | -10.034 | 69428 |
| 5 | -14.008 | 70720 |
| 10 | -18.143 | 68544 |
| 15 | -22.106 | 69224 |
| 20 | -26.299 | 65688 |
| 25 | -30.011 | 73440 |
| 30 | -32.580 | 35428 |

### SIMO, 10 PRB (NMSE dB; 221184 sub-band entries)

| SNR (dB) | reference checkpoint, type_aware | entries |
|---:|---:|---:|
| -10 | -5.329 | 13581 |
| -5 | -8.064 | 27945 |
| 0 | -11.737 | 27567 |
| 5 | -15.708 | 28080 |
| 10 | -19.829 | 27216 |
| 15 | -23.809 | 27486 |
| 20 | -28.032 | 26082 |
| 25 | -31.789 | 29160 |
| 30 | -34.560 | 14067 |

### SIMO, 50 PRB (NMSE dB; 40960 sub-band entries)

| SNR (dB) | reference checkpoint, type_aware | entries |
|---:|---:|---:|
| -10 | -7.919 | 2515 |
| -5 | -10.696 | 5175 |
| 0 | -14.421 | 5105 |
| 5 | -18.351 | 5200 |
| 10 | -22.402 | 5040 |
| 15 | -26.271 | 5090 |
| 20 | -30.570 | 4830 |
| 25 | -34.367 | 5400 |
| 30 | -37.320 | 2605 |

### SIMO, 273 PRB (NMSE dB; 8192 sub-band entries)

| SNR (dB) | reference checkpoint, type_aware | entries |
|---:|---:|---:|
| -10 | -9.757 | 503 |
| -5 | -12.621 | 1035 |
| 0 | -16.375 | 1021 |
| 5 | -20.298 | 1040 |
| 10 | -24.266 | 1008 |
| 15 | -28.021 | 1018 |
| 20 | -32.159 | 966 |
| 25 | -35.821 | 1080 |
| 30 | -38.691 | 521 |

### CDM: summary (NMSE dB)

| PRB | stat | reference checkpoint, type_aware |
|---:|---|---:|
| 4 | mean all | -14.128 |
| 4 | 20..30 dB | -26.478 |
| 4 | -10..0 dB | -6.477 |
| 10 | mean all | -15.896 |
| 10 | 20..30 dB | -28.531 |
| 10 | -10..0 dB | -8.119 |
| 50 | mean all | -18.660 |
| 50 | 20..30 dB | -31.841 |
| 50 | -10..0 dB | -10.707 |
| 273 | mean all | -20.497 |
| 273 | 20..30 dB | -33.550 |
| 273 | -10..0 dB | -12.613 |

### CDM, 4 PRB (NMSE dB; 1114112 sub-band entries)

| SNR (dB) | reference checkpoint, type_aware | entries |
|---:|---:|---:|
| -15 | -1.418 | 12444 |
| -10 | -3.132 | 135252 |
| -5 | -6.343 | 141508 |
| 0 | -9.957 | 142256 |
| 5 | -13.864 | 133892 |
| 10 | -17.821 | 141372 |
| 15 | -21.662 | 139400 |
| 20 | -25.044 | 142392 |
| 25 | -27.912 | 125596 |

### CDM, 10 PRB (NMSE dB; 442368 sub-band entries)

| SNR (dB) | reference checkpoint, type_aware | entries |
|---:|---:|---:|
| -15 | -2.877 | 4941 |
| -10 | -4.645 | 53703 |
| -5 | -8.018 | 56187 |
| 0 | -11.695 | 56484 |
| 5 | -15.624 | 53163 |
| 10 | -19.631 | 56133 |
| 15 | -23.514 | 55350 |
| 20 | -27.001 | 56538 |
| 25 | -30.061 | 49869 |

### CDM, 50 PRB (NMSE dB; 81920 sub-band entries)

| SNR (dB) | reference checkpoint, type_aware | entries |
|---:|---:|---:|
| -15 | -5.242 | 915 |
| -10 | -7.120 | 9945 |
| -5 | -10.623 | 10405 |
| 0 | -14.379 | 10460 |
| 5 | -18.317 | 9845 |
| 10 | -22.297 | 10395 |
| 15 | -26.280 | 10250 |
| 20 | -30.054 | 10470 |
| 25 | -33.628 | 9235 |

### CDM, 273 PRB (NMSE dB; 16384 sub-band entries)

| SNR (dB) | reference checkpoint, type_aware | entries |
|---:|---:|---:|
| -15 | -6.987 | 183 |
| -10 | -8.942 | 1989 |
| -5 | -12.544 | 2081 |
| 0 | -16.353 | 2092 |
| 5 | -20.286 | 1969 |
| 10 | -24.171 | 2079 |
| 15 | -28.086 | 2050 |
| 20 | -31.772 | 2094 |
| 25 | -35.328 | 1847 |

### FDM: summary (NMSE dB)

| PRB | stat | reference checkpoint, type_aware |
|---:|---|---:|
| 4 | mean all | -14.542 |
| 4 | 20..30 dB | -28.076 |
| 4 | -10..0 dB | -6.398 |
| 10 | mean all | -16.206 |
| 10 | 20..30 dB | -29.812 |
| 10 | -10..0 dB | -8.035 |
| 50 | mean all | -18.780 |
| 50 | 20..30 dB | -32.356 |
| 50 | -10..0 dB | -10.649 |
| 273 | mean all | -20.566 |
| 273 | 20..30 dB | -33.885 |
| 273 | -10..0 dB | -12.554 |

### FDM, 4 PRB (NMSE dB; 1114112 sub-band entries)

| SNR (dB) | reference checkpoint, type_aware | entries |
|---:|---:|---:|
| -15 | -1.085 | 14484 |
| -10 | -2.890 | 141508 |
| -5 | -6.346 | 130152 |
| 0 | -9.959 | 140488 |
| 5 | -14.014 | 139672 |
| 10 | -18.165 | 145520 |
| 15 | -22.267 | 136680 |
| 20 | -26.269 | 138516 |
| 25 | -29.883 | 127092 |

### FDM, 10 PRB (NMSE dB; 442368 sub-band entries)

| SNR (dB) | reference checkpoint, type_aware | entries |
|---:|---:|---:|
| -15 | -2.601 | 5751 |
| -10 | -4.424 | 56187 |
| -5 | -8.018 | 51678 |
| 0 | -11.664 | 55782 |
| 5 | -15.704 | 55458 |
| 10 | -19.842 | 57780 |
| 15 | -23.979 | 54270 |
| 20 | -27.989 | 54999 |
| 25 | -31.635 | 50463 |

### FDM, 50 PRB (NMSE dB; 81920 sub-band entries)

| SNR (dB) | reference checkpoint, type_aware | entries |
|---:|---:|---:|
| -15 | -5.097 | 1065 |
| -10 | -6.964 | 10405 |
| -5 | -10.654 | 9570 |
| 0 | -14.329 | 10330 |
| 5 | -18.340 | 10270 |
| 10 | -22.420 | 10700 |
| 15 | -26.505 | 10050 |
| 20 | -30.488 | 10185 |
| 25 | -34.224 | 9345 |

### FDM, 273 PRB (NMSE dB; 16384 sub-band entries)

| SNR (dB) | reference checkpoint, type_aware | entries |
|---:|---:|---:|
| -15 | -6.824 | 213 |
| -10 | -8.796 | 2081 |
| -5 | -12.583 | 1914 |
| 0 | -16.283 | 2066 |
| 5 | -20.298 | 2054 |
| 10 | -24.290 | 2140 |
| 15 | -28.254 | 2010 |
| 20 | -32.081 | 2037 |
| 25 | -35.689 | 1869 |

## Padding at evaluation

The same checkpoint on the CDM rows of set a with `replicate` instead of `type_aware` padding (overall NMSE in dB, 4 and 273 PRB
only; `eval_prb.py --pad_mode replicate`, same flags as above):

| PRB | `type_aware` (CDM rows: edge pair) | `replicate` |
|---:|---:|---:|
| 4 | -15.458 | -11.798 |
| 273 | -21.908 | -21.279 |

A network trained with edge-pair padding on CDM rows needs the same padding at inference: the loss of 3.7 dB at 4 PRB and 0.6 dB at
273 PRB is the deployment note of [TRAINING.md](TRAINING.md#deployment-note). SIMO and FDM rows use `replicate` in both modes.

## Evaluating a model of the two-stage recipe

A model trained with `tools/run_two_stage.sh` is evaluated with the same commands (`--eval 4,10,50,273` of the script runs them
for stage 2), and `tools/make_results_tables.py --col "reference checkpoint, type_aware=evals/reference"
--col "two-stage=experiments/stage2/prb_eval_type_aware" --delta 1-0` puts its table next to the reference with the difference column
(the script writes the three modes of stage 2 to `<output_dir>/stage2/prb_eval_type_aware/{simo,cdm,fdm}`, the layout that `make_results_tables.py` reads). The values of a run of the recipe are not part of
this page yet.
