<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Channel-estimation model

`aerial_lls.chest_model` measures native receiver estimates against physical
channel truth. One campaign engine owns deterministic draws, prepared estimators,
checkpoints, independent-drop statistics, result validation and publication.
SRS-only and DMRS-only studies select families of the same engine.

The default received-SNR UMa NLOS matrix contains **201 curves in 47 compatible
groups**:

| Family | Coordinates | Curves |
| --- | --- | ---: |
| SRS | 7 BS panels × 3 cyclic-shift counts × 3 estimators | 63 |
| DMRS | 7 BS panels × 2 layer counts × 3 pilot patterns × 3 estimators | 126 |
| CSI-RS | 2 BS panels × 6 UE panels | 12 |

DMRS is measured through the **uplink PUSCH estimator**. These curves are also
the selected proxy for downlink DMRS; this experiment does not execute a PDSCH
receiver or establish numerical equivalence between uplink and downlink
estimators. CSI-RS remains a separate downlink sounding/beam experiment.

## Run, select and resume

Use Python 3.12 with aerial_lls's dependencies installed. Builds and qualification in
this repository use the Aerial development container. Print the plan without
running any estimator:

```bash
python -m aerial_lls.chest_model.cli --plan
```

A bounded CPU example runs two independent drops at two SNRs:

```bash
OMP_NUM_THREADS=1 python -m aerial_lls.chest_model.cli \
  --families dmrs csirs --bs-rx 4 --ue-rx 2 --csirs-bs-tx 4 \
  --layers 1 --dmrs-patterns 2 2,11 --dmrs-estimators ms-mmse dft rkhs \
  --resource-blocks 4 --drops 2 --snr 0 20 \
  --bootstrap-replicates 32 --output-dir /tmp/channel-error-example
```

Defaults are 1,000 independent drops, SNR −10 through 30 dB in 5 dB steps,
272 allocated PRBs, FP32, native PyTorch UMa and eager estimators. The full SRS
allocation requires 272 PRBs. Select a single family for a smaller study:

```bash
OMP_NUM_THREADS=1 python -m aerial_lls.chest_model.cli \
  --families srs --bs-rx 4 64 --cyclic-shifts 1 2 4 \
  --srs-estimators mmse dft rkhs --drops 1000 --snr=-10:5:30 \
  --devices cuda:0 --estimator-backend graph \
  --output-dir /tmp/srs-error-campaign
```

`--bs-rx` supports 4/8/16/32/64/128/256 physical BS ports, including
polarization. `--ue-rx` supports 1/2/4/8/16/32 physical UE ports. Arrays use their
actual spatial bases rather than padding to a larger panel. `--devices cuda:0
cuda:1` starts one worker per selected device. A worker retains only its current
compatible group's prepared state and graphs. CPU execution uses one worker.

Every channel/noise coordinate depends on the master seed and physical drop,
not the estimator/SNR selection or iteration order. Compatible estimators,
pilot patterns and SNRs share paired draws. A device-specific Torch population
means CPU and CUDA runs are separate random populations.

Checkpoints default to 25 independent drops. Resume using the same command and
`--resume`. Physical configuration, source/data hashes, numerical runtime and
chunk size must match the saved manifest; compatible GPU IDs/count may change.
Each checkpoint verifies its checksum, exact curve/SNR/drop coverage, physical
sample budgets and finite energies before reuse. Missing chunks are measured;
completed valid chunks are not redrawn.

## Conditional UMa profiles

Select `--channel-model uma-los` for outdoor LOS or `--channel-model uma-o2i`
for native indoor O2I NLOS across SRS, uplink DMRS and CSI-RS. The default remains
`uma-nlos`. Each run records its selected condition and realized physical
settings. These conditional profiles keep UE height at 1.5 m. Building
penetration loss is disabled (`building_penetration_loss=0`); the indoor profile
uses native O2I fading at controlled received pilot SNR and does not reproduce a
complete indoor placement or building-loss population.
Native O2I forces NLOS, so indoor LOS is not represented. Keep condition runs
separate when comparing tables; averaging requires an explicit population model.
Arrays remain canonical physical-port panels.

## What is measured

The experiment applies a diagonal OFDM frequency-grid channel and samples its
CFR at CP-aware useful-symbol centers. It excludes intra-symbol ICI, CP
overflow, added timing/CFO, fronthaul quantization and production data decoding.
These are channel-error diagnostics, not BLER/CQI calibration or population
qualification.

UMa uses 3.5 GHz, 30-kHz SCS, a 4096-point FFT, 122.88-MHz sampling and 3-km/h
motion by default. Original channel geometry, physical arrays, seeds and power
control remain in the raw result. Common pathloss/shadow-fading gain is removed.
One scalar normalizes each desired received pilot configuration before
combining, preserving relative frequency/spatial structure. Standard proper
complex Gaussian noise is scaled by `10**(-snr_db/20)` and is never empirically
renormalized. The measured receive SNR can therefore differ from its target.

- **SRS:** one-port UEs multiplex cyclic shifts `(0)`, `(0,6)` or `(0,3,6,9)`.
  Sounding uses comb 4, symbol 13, PRG size 4 and sequence ID 3. Truth is the
  complex physical sounding-tone mean per PRG. All MMSE/DFT/RKHS estimates use
  the matching physical projection, including native delay-phase restoration
  and the authored 64-port RKHS port-order adapter. Other UEs remain structured
  signal contributions; this is not an external-interference SINR sweep.
- **DMRS:** one/two layers, type-1 comb-2 pilots, symbol patterns `(2)`, `(2,11)`
  and `(2,7,11)` (zero-based), measured with MS-MMSE/DFT/RKHS. Physical truth
  includes the transmitter's layer-power normalization. Pilot NMSE and the
  separate data-RE complex-linear interpolation diagnostic have independent
  raw energies and statistics; the latter is not a decoder result.
- **CSI-RS:** native row-2, one-port LS/despreading on symbol 2 in the slot after
  sounding. A noisy 20-dB SRS MMSE estimate produces a unit-norm MRT beam per
  four PRBs. The later reciprocal physical CFR supplies `H_DL(t_CSI) W_SRS`
  truth. There is no oracle beam fallback.

SRS-only controls include `--channel-model awgn`, `--snr-reference transmit`,
`--slots-per-drop` and FP64. DMRS-only four-port controls support AWGN, TDL-A/B/C
and mixed UMa with `--channel-model uma`. The explicit UMa NLOS/LOS/O2I profiles
support the configured panels across all three measurement families. The optional
`--backend gpu3gppchan` is a DMRS-only reference-wheel control and requires its
matching optional dependencies and the qualified four-port BS panel. Native
execution does not import that wheel. Resume identity includes the reference
wheel version/binary hashes and CuPy version when that provider is selected.
DMRS/CSI-RS campaign measurements use one slot per drop. Lower-level channel
providers retain explicit multi-frame queries for reference qualification.

## Results and replotting

Every family uses the versioned `aerial_lls.chest-campaign.v2` contract:

- `manifest`: configuration, physical conventions, source/data hashes, runtime
  and resume identity.
- `tables`: family coordinates, ordered SNR points, raw per-drop measurements,
  linear energy totals and independent-drop statistics.
- `profiles`: native receiver/allocation configuration for each compatible
  group, separate from measured channel realizations.
- `channel_drops`: per-drop physical configuration, seeds and power controls.

`results.json` retains full raw drops. `summary.json` explicitly marks
`summary_only: true` and omits raw drops. `results.csv`, `nmse.png` and `nmse.svg`
are presentation views of that same summary. Assembly retains only one group's
raw data in memory. No stored TV or coefficient resource is rewritten.

Aggregate NMSE is **sum(error energy) / sum(reference energy)**, followed by
conversion to dB. It differs from the separately reported mean of per-drop
ratios. Bootstrap confidence intervals resample whole paired independent drops;
reuse of ordered drops/seed preserves comparisons across estimators and SNRs.
Zero error has a null dB value with an explicit status, never an artificial
finite floor. One-drop results explicitly lack a population uncertainty
estimate. The projected sample count for 5% relative standard error is a
planning estimate, not a guarantee.

```bash
python -m aerial_lls.chest_model.cli \
  --replot /tmp/srs-error-campaign/summary.json --summary \
  --output-dir /tmp/srs-error-replot
```

The strict reader verifies saved raw energies, derived statistics, physical
counts, coverage and provenance. Summary reading requires its explicit marker.
Archived nonempty producer hashes may differ from installed source; archive
replot and exact-source campaign resume have different purposes.

All writers share one directory reservation through publication; competing
writers fail even with `--overwrite`. Replotting may explicitly replace files
with `--overwrite`; campaign execution requires `--resume` or a fresh directory.
After a killed process, confirm no writer remains before removing its lock.
Individual files are staged and replaced; this is not a crash-atomic snapshot
of every presentation file for concurrent readers.

The earlier standalone PUSCH/SRS applications and their result dialects are
replaced by this one command and schema. Older campaign checkpoints must be
regenerated because their manifest/source/schema identities differ.
Archives require the current v2 manifest with `manifest_revision=1` and complete
condition metadata. Unversioned or incomplete manifests and contradictory
realized conditions are rejected. Replot validates the saved data without
rerunning measurements.

## Validation

```bash
python -m pytest tests/integration/chest_model -q
```

Tests exercise actual native measurements, physical truth and panel order,
paired randomness, power normalization, graph replay, energy aggregation,
strict result/checkpoint reading, publication ownership and simulation-free
replotting. Optional real-wheel tests require the declared reference stack and
GPU. Missing optional environments are reported as skips.

## Dedicated aerial-sls runtime export

Complete explicit-condition campaigns also publish a compact
`lls.chest-runtime.v1` calibration with 201 curves and nine SNR points.
The full campaign remains a separate audit artifact. See
[the runtime schema and exporter](chest_runtime_export.md) for metric selection,
validation evidence, provenance, conversion and packaging requirements.
