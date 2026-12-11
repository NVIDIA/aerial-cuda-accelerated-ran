# PHY tables in two steps

Run `python -m aerial_lls.phy_abstraction.workflow` from `simulators/lls`, or use
the installed `aerial-lls-phy-abs` command. The interface has only `generate` and
`calibrate`. No frozen protocol, hand-authored SHA fields, campaign manifest,
separate publication command or export command is required.

## 1. Generate AWGN curves

Choose Table-2 artifact MCS indices 0–27, PRB widths 1–273, and layers 1–4:

```bash
CUDA_VISIBLE_DEVICES=6 PYTHONPATH=src .venv/bin/python -m aerial_lls.phy_abstraction.workflow \
  generate --mcs 0,10 --prbs 1 --layers 1 \
  --snr=-6,-4,-2,0,5,10,15 --output output/awgn_curves.json
```

Use comma-separated coordinates or inclusive integer ranges (`--mcs 0:27`).
SNR input accepts comma-separated points or `start:stop:step`, including
both ends when the step lands on the stop. It must be finite and increasing.
The default accounting budget is 142 data RE per PRB, matching the existing
py6G/Aerial-SLS envelope. `--data-re-per-prb` can select another budget.

The generator derives native TBS, LDPC segmentation and rate-matching lengths.
When multiple requested grants have the same five-field identity, the
smallest requested PRB width supplies that curve's representative measurement;
its allocation and lengths remain provenance, not extra lookup fields.
RV0, eight decoder iterations, fp64 and native Threefry are retained.
`--replicas`, `--max-trials` (CB trials per SNR), `--target-errors` and `--seed`
control the sampling budget. Whole transports are retained, so a cap can be
rounded down by fewer than one transport's CB count. One visible GPU is used;
CPU generation is also available with `--device cpu`. No performance tuning
or multi-worker campaign is part of this delivery.

The output is ready-to-read `awgn_curves.json`, containing sorted SNR arrays
and actual integer error/trial counts. No synthetic endpoints are inserted.
Use a new output path: existing files are never overwritten. To update an
existing bank, add `--base path/to/existing/awgn_curves.json`; requested keys
are replaced in the NEW output and all other stored records are retained.

## 2. Calibrate channel betas

Calibrate against AWGN measurements for the SAME native coding budget.
For a 13-symbol native SISO allocation with one full DMRS symbol this is
144 RE/PRB, not the imported envelope's 142 accounting RE/PRB:

```bash
# First step, with broad measured support and matching native allocation.
CUDA_VISIBLE_DEVICES=6 PYTHONPATH=src .venv/bin/python -m aerial_lls.phy_abstraction.workflow \
  generate --mcs 0:27 --prbs 24 --layers 1 --data-re-per-prb 144 \
  --snr=-20:40:1 --output native/awgn_curves.json

# Second step: measurement and fitting are one command.
CUDA_VISIBLE_DEVICES=6 PYTHONPATH=src .venv/bin/python -m aerial_lls.phy_abstraction.workflow \
  calibrate --awgn native/awgn_curves.json --channel tdl-a \
  --prbs 24 --output native/beta_tdl_a.json
```

Use `--channel uma --output native/beta_uma.json` to calibrate the sole
500 m ISD / 6° mechanical-downtilt UMa reference. Install optional dependencies
with `uv sync --extra uma` (CUDA 13; gpu3gppchan 0.1.6). AWGN and TDL-A do not
import the optional UMa stack. No nearest-deployment selector, averaging or
four-condition requirement is introduced.

Calibration automatically chooses exact matching AWGN/native profiles.
It measures native SISO PUSCH with known-channel MMSE reception and actual
segmentation, then fits one positive linear EESM beta per MCS. TDL-A uses
the native 23-tap profile at 30/100 ns and 3 km/h. UMa retains the physical
gpu3gppchan serving-link generator and removes reported large-scale gain,
not each fading realization's power. These native paths are not claimed
bit-identical to py6G's propagation models.

New physical parents record `gpu3gppchan` in their software identity. Historical
`cu3gppchan` identities retain their original package/version validation; the
rename does not relabel frozen metadata or regenerate packaged calibration
tables. The SISO panel, serving geometry, and reported antenna/pathloss/shadowing
gain removal remain unchanged. The separate MIMO channel-estimation study removes
only common pathloss/shadowing, so its normalization is a different contract.

`--channels`, `--validation-channels`, `--trials` (whole transports per
channel/SNR), `--symbols`, `--prbs` and `--seed` select the study budget.
Training and validation channel seeds are disjoint. The fit uses the existing
mean squared log10-CB-BLER objective and exact AWGN support. Training tail bins
that cannot remain supported throughout the beta search are counted and
excluded before fitting, keeping one fixed set for every candidate beta.
If a family has no supported bins, calibration stops early with instructions
to widen measured AWGN support. Boundary fits or missing MCS families are
errors, not valid beta tables. Validation support/RMSE is recorded; generation
does not imply complete physical-channel qualification.

The output is `beta_tdl_a.json` or `beta_uma.json`, with 28 ordered finite
positive linear values. Nothing else is written by default. Add
`--report diagnostics/measurements.json` when you want raw calibration counts,
SINR and fit-support diagnostics; this optional report is not a runtime input.
Keep it outside Aerial-SLS's runtime table folder. Requested evidence remains
if fitting fails; no partial beta table is published.

## Use directly in Aerial-SLS

The installed reference data are flat under `src/aerial_lls/data/phy_abstraction/`:

- `awgn_curves.json`: all 6,899 original measured records, including stored
  rank-3/4 data. The aerial_lls runtime derives 4,807 rank-1/2 keys from 15,288
  scheduling cases at 142 RE/PRB; storing higher ranks does not activate them.
- `beta_tdl_a.json`: unchanged py6G TDL-A reference values and provenance.
- `beta_uma.json`: unchanged py6G 500 m / 6° reference values, shared for UMa.

Copy these THREE files into Aerial-SLS's `src/aerial_sls/phy/tables/`.
They were checked with the actual finalized MR251 loader. There is no separate
runtime manifest/index, beta subfolder or decompression requirement.
These are the only packaged PHY tables. Campaign and benchmark reports are
not runtime inputs and do not ship with this workflow.

The implementation has no campaign workspace, checkpoint protocol, release
publisher or deployment-selection layer. The optional
`tools/smoke_phy_abstraction.py` compares three curves at up to five points each
for development; it is not another step in table generation.

Generated subsets have the same schema but do not magically satisfy
Aerial-SLS's complete 4,807-key envelope. In particular, a newly generated
144-RE native calibration study is NOT a replacement for the complete
142-RE imported bank. Use explicit studies or a separately validated update;
do not silently substitute partial/native measurements for the reference.

The identities remain `(mcs_table, mcs, layers, base_graph, cbs)`. CBS is
the segmented payload size before LDPC filler bits. Consumers reconstruct
counts with Jeffreys/count-weighted decreasing PAVA and use logit-BLER
interpolation, EESM and `TB BLER = 1 - (1 - CB BLER)^C`. PUSCH measurements
remain labelled PUSCH; use for PDSCH is a consumer surrogate policy.

The shared UMa beta is an approximation outside its reference deployment,
not validation of other ISDs/downtilts. Imported values were not refitted or
promoted to fresh native-qualified measurements by this port.
