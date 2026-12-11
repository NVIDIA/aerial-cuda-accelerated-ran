# Per-PRB evaluation

`eval_prb.py` measures the estimation NMSE per allocation width (PRB) the way the model is
used at inference: a band of N PRB is padded to a fixed grid and the model receives the
band's reliability mask.

```bash
python eval_prb.py --run_dir experiments/my_run --ckpt latest_epoch.ckpt \
    --data_version uma --prb_list 4,16,32,64,128,273 --grid_plan v2
```

## What is measured

For every N in `--prb_list` and every test row (full band, 1638 DMRS sub-carriers):

1. the sample is cut into `1638 // (6N)` non-overlapping sub-bands of `6N` DMRS sub-carriers,
   starting at sub-carrier 0 (the remainder at the top of the band is not used);
2. each sub-band is placed in a grid of `Fb` sub-carriers (see grid plans) at the start row
   `((Fb - 6N) // 12) * 6`, i.e. the centred start rounded down to a whole PRB (the padding
   remainder lies on the right), and padded with `--pad_mode` (see the arguments). This is the placement of the CUDA
   runtime: a start that is a multiple of 6 rows keeps the even / odd pilot phase of a CDM group
   (an exactly centred start would be odd for odd PRB counts, e.g. row 13 instead of 12 for 273 PRB);
3. the model runs on the complex LS estimate (`raw_input=True`, EMA weights unless `--no_ema`,
   fp16) with the edge-ramp `reliability_mask` of the band (interior 1, ramp over 8
   sub-carriers at the edges, -1 outside) and a binary attention key mask that is valid on band
   rows 1 .. 6N-2 (with `use_allocation_attention_mask`; it equals the reliability mask > 0.5 for
   N >= 2 and keeps 1-PRB bands from having no valid key);
4. the output is mapped to the full sub-carrier grid (DMRS comb from the network, the other
   comb interpolated) and compared with `H_gt` on the band, **on the row's DMRS comb only**
   (`6N` sub-carriers `pilot_sc_parity + 2k`, all antennas): the clean-channel data stores one
   comb, so the other comb of `H_gt` is a copy and is not scored.
   `NMSE = sum |H_hat - H|^2 / sum |H|^2` per (row, sub-band).

Every (row, sub-band) is one entry; the reported value is the mean of the entries in dB,
per PRB and per PRB x SNR bin.

## Grid plans

| option | grid `Fb` (DMRS sub-carriers) for N PRB |
|---|---|
| default | `6N` rounded up to a multiple of `--align_sc` (64), at most 1638, optionally at least `--min_bucket_prb` PRB |
| `--grid_plan v2` (aliases `strat4`, `--strat4_bucket`) | N <= 32: 192, <= 64: 384, <= 128: 768, else 1664 (the `strat4` training grids) |
| `--grid_plan v1` | N <= 32: 256, <= 48: 384, <= 116: 768, else 1664 |

## Arguments

| argument | default | meaning |
|---|---|---|
| `--run_dir` | | training run directory (`config_full.json`, `checkpoints/`) |
| `--config` | `<run_dir>/config_full.json` | config JSON; its `model` section and `train.normalize_input` are used (a network trained with `normalize_input` false is evaluated without the RMS normalisation of the input) |
| `--ckpt` | `best.ckpt` | checkpoint path, or a file name in `<run_dir>/checkpoints/` (prefer `latest_epoch.ckpt` for variable-PRB runs) |
| `--no_ema` | off | use the raw instead of the EMA weights |
| `--data_version` | `uma` | data version whose `test` split is evaluated (see [DATA.md](DATA.md)) |
| `--data_root` | `$ML_CHEST_DATA_ROOT` or `./data` | data root |
| `--prb_list` | `4,16,64,128,273` | comma-separated allocation widths (PRB, 1-273) |
| `--batch_size` | 64 | test rows per batch |
| `--num_workers` | 4 | DataLoader workers |
| `--max_batches` | 0 | evaluate only the first batches (0 = whole test split) |
| `--snr_step` | 1 | SNR bin width (dB) of the per-SNR table |
| `--align_sc` | 64 | default grid alignment (sub-carriers) |
| `--min_bucket_prb` | 0 | default grid: minimum grid width in PRB (0 = off) |
| `--grid_plan` | none | `v1`, `v2` or `strat4` (see above); overrides `--align_sc` / `--min_bucket_prb` |
| `--strat4_bucket` | off | alias of `--grid_plan v2` |
| `--pad_mode` | `replicate` | padding of the grid outside the band: `replicate`, `reflect`, `edge_pair` (repeat the edge pair of DMRS sub-carriers, keeps the CDM OCC pattern) or `type_aware` (`edge_pair` for CDM rows, `replicate` for SIMO / FDM rows; the CDM rows are the rows of `cdm` test entries, batch key `cdm_flag`); `edge_pair_cdm` is the old name of `type_aware`. Use the pad mode the network was trained with; the edge-pair modes need the even band start that the placement above gives |
| `--fp16_accum` | off | FP16 accumulation in FP16 GEMMs and fp16 numerics islands (inference-engine numerics); default: PyTorch FP32 accumulation |
| `--bundle` | none | evaluate the fake-quantised network of a deploy bundle ([QAT.md](QAT.md)) instead of a checkpoint (run outside autocast; the model configuration comes from `--config` / `--run_dir`) |
| `--ls_gain` | `sqrt(2)` | gain of the LS input relative to the channel (DMRS power boost, `ls_gain` of the data entry), divided out of the LS baseline |
| `--ls_despread` | off | LS baseline: average adjacent pilot pairs (removes the OCC of a CDM group); use it with CDM data |
| `--out_dir` | `<run_dir>/prb_eval` | output directory (without `--run_dir`: `prb_eval` next to the checkpoint; `--config` and a checkpoint file path are then required) |
| `--device` | `cuda` | torch device |

The checkpoint is loaded strictly (known-unused keys of older checkpoints are dropped and
counted in the log).

## Output

* `per_prb.csv`: `prb`, `grid_sc` (grid `Fb`), `nmse_db` (mean per-entry NMSE, dB), `ls_nmse_db`
  (the same metric of the least-squares baseline, see below), `n_samples` (number of sample x
  sub-band entries);
* `per_prb_per_snr.csv`: one row per PRB, one column `snr_<bin>` per SNR bin (mean NMSE in dB,
  empty if the bin has no entry);
* `per_prb_per_snr_n.csv`: the same layout with the number of (row, sub-band) entries of every bin;
* the per-PRB table is also printed.

**Least-squares baseline.** `ls_nmse_db` scores the unrefined LS estimate on exactly the same
sub-bands, DMRS comb and targets as the model: the model input with the DMRS power boost
(`--ls_gain`) divided out. On SIMO and FDM rows it equals the thermal-noise limit (about -SNR dB). A
CDM row's LS also contains the other port; `--ls_despread` averages adjacent pilot pairs to
remove it (this also averages the noise), which is the conventional estimator for CDM data. Without
the flag, CDM rows are scored with the leakage, so use it for CDM data when you want a fair
baseline. A trained model should be clearly below this column; a model that is not has not learned.

## Absolute numbers need the whole test split

Test splits may be stored in SNR order and multi-source test sets are read source by source,
so `--max_batches` covers only part of the SNR range (or of the sources) and its mean is not
comparable across settings. Use the whole split (`--max_batches 0`) for absolute numbers;
`--max_batches` is meant for smoke tests and for comparing models on the same batches.

Measured per-mode, per-PRB, per-SNR tables made with this tool: [RESULTS.md](RESULTS.md) (`tools/eval_modes.sh`, `tools/make_results_tables.py`).
