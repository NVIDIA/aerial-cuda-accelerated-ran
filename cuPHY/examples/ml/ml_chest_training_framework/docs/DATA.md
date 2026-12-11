# Data

The framework trains on **clean channels** generated with Sionna. The DMRS least-squares (LS)
estimate and the noise are synthesised while loading, so one set of 2-layer channels serves
SIMO, FDM and CDM training with new noise every epoch.

```
tools/generate_dataset.py  ->  <root>/uma/{manifest.json, shard_*.npz}   clean channels, no noise
configs/data.py            ->  data_version "uma": train / val / test entries (mode, seed, sample range)
dataset/offline_dataset.py  ->  rows: LS + AWGN (input), channel (target), SNR, DMRS comb
```

## Tutorial

### 1. Environment

One environment for generation, training and evaluation (Python >= 3.11, required by Sionna 2.2):

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt      # install a CUDA build of PyTorch first if needed (pytorch.org)
export ML_CHEST_DATA_ROOT=/path/to/data
```

### 2. Generate channels

```bash
# layout and storage estimate only
python tools/generate_dataset.py --output_dir $ML_CHEST_DATA_ROOT/uma --dry_run
# small test run (a few seconds)
CUDA_VISIBLE_DEVICES=0 python tools/generate_dataset.py --output_dir /tmp/uma_small \
    --num_samples 256 --shard_size 128
# full set: 1,280,000 samples, about 67 GB (float16)
CUDA_VISIBLE_DEVICES=0 python tools/generate_dataset.py --output_dir $ML_CHEST_DATA_ROOT/uma
# continue an interrupted run (keeps finished shards)
CUDA_VISIBLE_DEVICES=0 python tools/generate_dataset.py --output_dir $ML_CHEST_DATA_ROOT/uma --resume
```

Default recipe: 3GPP TR 38.901 UMa (`--channel_type UMi|RMa` selectable, V16.1 tables),
3.5 GHz, 30 kHz SCS, 273 PRB, DMRS symbol 2, 4 gNB Rx antennas (1x2 dual-polarised panel),
2 UE Tx ports (1x1 dual-polarised), UE speed 0-34 m/s, a new single-sector topology every
batch, pathloss and shadow fading off. `python tools/generate_dataset.py --help` lists every
option; the seed (`--seed`) makes the output deterministic: shard `i` seeds PyTorch and Sionna
with `seed + i`, so a run (or a resumed shard) regenerates bit-identical shards. `--resume` keeps the
finished shards only if every recorded setting (channel, antennas, OFDM grid, array format,
sample counts, seed) is unchanged, and checks free space for the remaining shards only.

Output (`--output_dir`):

| file | content |
|---|---|
| `manifest.json` | recipe, array contract, `completed_shards` (file names), `complete` (true once every shard is written) |
| `shard_00000.npz`, ... | `channel_ri` float16 `[n, 4, 2, 1638, 2]`: real / imag of the channel `[sample, rx, tx, DMRS sub-carrier]` on the even DMRS comb, RMS-normalised per sample; `scale` float32 `[n]`: channel = `complex(channel_ri) * scale`; `cdm_flag` uint8 `[n]` (optional metadata, unused: the flag of a row comes from the entry mode) |

No noise is stored; the dataset adds it when loading.

### 3. Register train / val / test

`configs/data.py` maps a `data_version` to its splits. Every list element is one dataset
instance = one (source, mode, seed). The shipped `uma` version:

```python
from configs.data import entry, FIXED

_TRAIN, _VAL, _TEST = (0, 1_250_000), (1_250_000, 1_265_000), (1_265_000, 1_280_000)
DATA_VERSIONS["uma"] = {
    "train": [entry("uma", "simo", 101, sample_range=_TRAIN),
              entry("uma", "cdm", 102, sample_range=_TRAIN),
              entry("uma", "fdm", 103, sample_range=_TRAIN)],
    "val": [entry("uma", "simo", 201, sample_range=_VAL, **FIXED)],
    "test": [entry("uma", m, 301 + j, sample_range=_TEST, **FIXED) for j, m in enumerate(("simo", "cdm", "fdm"))],
}
```

* `path` is relative to the data root (`train.data_root`, `--data_root`, `$ML_CHEST_DATA_ROOT`
  or `./data`).
* `sample_range` keeps train, val and test on disjoint samples of one source (or point the
  splits to different generator outputs).
* `**FIXED` (`shuffle=False, resample=False`) gives val / test the same noise every run.
* Mixing: each batch takes an equal share from every entry (`batch_size // k`, the first
  `batch_size % k` entries one more); an epoch ends when the shortest entry is exhausted. List
  an entry twice (with another seed) to double its share, e.g. CDM : FDM : SIMO = 2 : 2 : 1.
* Give every entry its own seed.

**Your own data versions, without editing the source.** Put them in a JSON file with the same
structure (a version maps `train` / `val` / `test` to an entry or a list of entries; an entry holds
the keyword arguments of `OfflineDmrsDataset`) and pass it with `--data_registry FILE`,
`train.data_registry` or `$ML_CHEST_DATA_REGISTRY`. Its versions are merged over the built-in ones
(a same-named version replaces the built-in one); the file is validated on load (unknown split or
mode, entry without `path` / `mode` / `seed`). Example:
[`configs/examples/data_registry_example.json`](../configs/examples/data_registry_example.json).

```bash
python train.py --config configs/examples/example_quickstart.json \
    --data_version my_data --data_registry configs/examples/data_registry_example.json
python eval_prb.py --run_dir experiments/example_quickstart --ckpt latest_epoch.ckpt \
    --data_version my_data --data_registry configs/examples/data_registry_example.json --prb_list 4,32
```

### 4. Train

```bash
python train.py --config configs/examples/strat4_exact.json --log_name my_run \
    --data_version uma --model.pretrain_path /path/to/checkpoint.ckpt
```

### 5. Evaluate

```bash
python eval_prb.py --run_dir experiments/my_run --ckpt latest_epoch.ckpt \
    --data_version uma --prb_list 4,16,32,64,128,273 --grid_plan v2
```

The NMSE is scored on the DMRS comb of every row ([EVAL.md](EVAL.md)).

### 6. Check reproducibility

```bash
python tools/check_dataset.py --data_version uma
```

Prints the recipe and fingerprint of every entry and checks: the same entry gives the same rows,
any number of DataLoader workers gives identical rows, `resample=False` keeps the data fixed
across epochs, `resample=True` draws new noise, another seed gives other data, and the noise
level matches the SNR.

## Reference

### Modes

`H0`, `H1` = channels of the two Tx ports on the stored comb, `g` = `ls_gain`, `n` = AWGN, `k` =
DMRS sub-carrier index.

| mode | LS of the row | target | DMRS comb | rows per sample |
|---|---|---|---|---|
| `simo` | `g H0 + n` | H0 | 0 (even) | 1 |
| `fdm` | `g H_l + n` (the layers use different combs, no overlap) | H_l | l | 2 (l = 0, 1) |
| `cdm` | `g (H_p + w_k H_other) + n`, `w_k` = +1 (k even) / −1 (k odd) | H_p | 0 | 2 (p = 0, 1) |

Every row carries `cdm_flag` (float32, 1 for a `cdm` entry, 0 for `simo` / `fdm`), derived from the entry `mode`; the
shard files' own `cdm_flag` array is optional metadata and is not read. The flag selects the band-edge padding of the
`type_aware` mode ([TRAINING.md](TRAINING.md#two-stage-training-from-scratch-with-type-aware-padding)); the network never receives it.

`w_k` is the frequency-domain OCC of the second port of a CDM group ([+1, +1] / [+1, −1] over
adjacent pilots), so the LS of one port contains the other layer; the network de-spreads it. The
DMRS symbols are unit-modulus, so `Y / X` equals the channel plus noise and no DMRS sequence is
needed.

**SNR.** Drawn uniformly from `snr_db` per row and defined relative to that row's own LS signal
power (`mean |g H_target|^2` over antennas and sub-carriers): every row has exactly the drawn
SNR, whatever the channel power of the source.

### Entry arguments (`OfflineDmrsDataset`)

| argument | default | meaning |
|---|---|---|
| `path` | required | generator output directory, relative to the data root |
| `mode` | required | `simo`, `fdm` or `cdm` |
| `seed` | required | seed of every SNR, noise and order draw of the entry |
| `snr_db` | (−10, 30) | uniform SNR range (dB) |
| `sample_range` | all | `(start, stop)`: samples of the source used by this entry |
| `row_stride` | 1 | use every n-th sample of that range |
| `layers` | `simo`: [0], else [0, 1] | layers (`fdm`) / ports (`cdm`) that become rows |
| `shuffle` | train: true | shard-grouped random order, re-drawn every epoch |
| `resample` | true | new SNR / noise every epoch; `False` = identical data every run |
| `noise` | true | `False` = noiseless LS (checks) |
| `ls_gain` | √2 | LS / channel gain (DMRS power boost with two CDM groups without data) |

Rows: `clean_input` `[1638, 1, 4, 1]` complex64 (LS), `H_gt` `[1, 4, 3276, 1]` complex64
(target on the full sub-carrier grid), `snr` (dB), `pilot_sc_parity` (DMRS comb).

### Reproducibility

Everything random in row `k` comes from `numpy.random.Generator(PCG64([seed, epoch, k]))` and the
visiting order from `PCG64([seed, epoch])`. With the same channels and entries the rows are
bit-identical for any DataLoader worker layout; `resample=False` fixes epoch 0.
`OfflineDmrsDataset.recipe()` lists the arguments and `fingerprint()` hashes the first rows.

### Limitations

* One DMRS symbol per sample (single-symbol model).
* Four receive antennas: the generator, the data format and the CUDA runtime are fixed at 4 Rx
  antennas, even though `model.num_signals` is a configurable field.
* Only the even comb is stored. For `fdm` layer 1 the even-comb channel of port 1 stands in for
  its odd-comb channel (one sub-carrier apart) and is labelled comb 1. The other comb of `H_gt`
  is a copy: training and `eval_prb.py` score the DMRS comb only.

## Synthetic data of the two-stage recipe

The recipe ([TRAINING.md](TRAINING.md#two-stage-training-from-scratch-with-type-aware-padding)) and its evaluation use only data that
`tools/generate_dataset.py` writes; no data of another origin is needed. Three generator calls, all with the default channel
settings (3GPP TR 38.901 UMa, 3.5 GHz, 30 kHz SCS, 273 PRB, 4 Rx antennas, UE speed 0-34 m/s):

```bash
cd cuPHY/examples/ml/ml_chest_training_framework      # chest-gen environment (Sionna 2.x)
export ML_CHEST_DATA_ROOT=/path/to/data
# training and validation source: 1,280,000 samples (63 GB, 79 shards, about 8 min on a GH200), default seed 6599
python tools/generate_dataset.py --output_dir $ML_CHEST_DATA_ROOT/uma
# evaluation sources a and b: 8,192 samples each, other seeds than the training source
python tools/generate_dataset.py --output_dir $ML_CHEST_DATA_ROOT/uma_eval_a --num_samples 8192 --shard_size 4096 --seed 4242
python tools/generate_dataset.py --output_dir $ML_CHEST_DATA_ROOT/uma_eval_b --num_samples 8192 --shard_size 4096 --seed 777
```

The registry `configs/examples/data_registry_uma_reduced.json` turns the sources into train / validation / test entries (SIMO, CDM and FDM, [Modes](#modes)):

| versions | content |
|---|---|
| `uma_reduced` | training: samples 0-80,000 of `uma` for each of SIMO, CDM and FDM (SNR -10..30 dB, new noise every epoch); validation: SIMO samples 1,250,000-1,265,000 |
| `uma_test_{simo,cdm,fdm}` | test: samples 1,265,000-1,273,000 of `uma`, SNR -10..30 dB, fixed noise |
| `synth_eval_a_{simo,cdm,fdm}`, `synth_eval_b_{simo,cdm,fdm}` | evaluation sets a (`uma_eval_a`, seed 4242) and b (`uma_eval_b`, seed 777): samples 0-8,191, fixed noise; SNR -10..30 dB for the SIMO entry and -13..27 dB for the CDM and FDM entries |

The CDM and FDM entries of the evaluation sets use an SNR range 3 dB below the SIMO entry; their rows carry two layers
whose SNR is defined per row ([SNR](#modes)), and this range sets the difficulty of the two-layer test sets. The
training version uses -10..30 dB for all three entries. Set the `snr_db` argument of an entry to change a range
([Entry arguments](#entry-arguments-offlinedmrsdataset)). Training and validation samples are separated by sample range inside the one source `uma` (seed 6599: training 0-80,000,
validation 1,250,000-1,265,000, default test 1,265,000-1,273,000), the evaluation sets by their own sources (seeds 4242 and 777),
so no sample is shared between them.

## Synthetic example data

`tools/make_example_dataset.py` writes a small source in the generator's format without
Sionna or a GPU (numpy multipath channel: 3-6 taps, exponential power-delay profile, delays up to
1.5 us); the `example` data version uses it. It only exercises the pipeline.

```bash
python tools/make_example_dataset.py --out $ML_CHEST_DATA_ROOT/example [--seed 0] [--n 64]
```

64 samples (3.4 MB): `example` uses samples 0-47 for training (SIMO + CDM + FDM), 48-55 for
validation (SIMO) and 56-63 for testing (three modes).
