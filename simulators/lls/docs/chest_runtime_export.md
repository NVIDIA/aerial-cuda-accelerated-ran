# Consolidated runtime calibration

`lls.chest-runtime.v1` is a dedicated aerial-sls calibration format. It is
separate from the full campaign archive and from `summary.json`. Generation
projects the existing aggregate statistics without resampling, fitting,
averaging configurations, or recomputing the exported floating-point values.

A complete native campaign automatically publishes one additional artifact:

| Condition profile | Runtime artifact |
| --- | --- |
| `uma-nlos` | `chest_error_outdoor_nlos.json` |
| `uma-los` | `chest_error_outdoor_los.json` |
| `uma-o2i` | `chest_error_indoor_o2i.json` |

For example, run this once per condition, in a separate output directory:

```bash
python -m aerial_lls.chest_model.cli --channel-model uma-los --output-dir calibration/los
```

The API returns its path under `paths["runtime"]`. All existing audit artifacts
and checkpoints remain available. Subset/SNR diagnostics and one-drop runs
publish their usual audit artifacts without claiming complete runtime coverage.
Runtime publication requires available uncertainty and finite positive energies.

## Convert existing campaign artifacts

The standalone converter also accepts the historical
`lls-antenna-expansion-v1` and `lls.chest-campaign.v1` aggregate exports:

```bash
python -m aerial_lls.chest_model.runtime_export audit/results.json \
  --output-dir calibration/runtime --source-commit <40-character-producer-commit>
```

The producer commit is taken from the original artifact when present; supply
`--source-commit` when it is absent. A conflicting commit is rejected. New
native campaigns record the producer package version and a digest of their
implementation content; conversion preserves that identity. The exporter has
its own version, separate from the measurement producer. The converter never
replaces its input, including with `--overwrite`.

## Schema contract

The top-level `schema` string is exactly `lls.chest-runtime.v1`. Consumers must
reject unknown versions. JSON is UTF-8, minified, with lexically sorted object
keys and a trailing newline. Python's round-trip float serialization preserves
the original binary64 numbers without decimal truncation. Curve records have a
deterministic order by their canonical coordinates; consumers identify them by
coordinates rather than array position.

| Top-level member | Meaning |
| --- | --- |
| `condition_profile` | One of the three explicit profiles above |
| `snr_db` | One shared ordered grid: `[-10,-5,0,5,10,15,20,25,30]` |
| `manifest` | Shared physical configuration and interpretation copied from the source; family layout follows the source schema |
| `units` | Units for every numerical column |
| `normalization` | Energy-ratio/dB definitions and source power, noise, SNR and pairing conventions |
| `source_metrics` | Selected source field path for each family |
| `uncertainty` | Common uncertainty method, status and bootstrap settings |
| `curves` | Exactly 201 unique curve records |
| `provenance` | Original artifact identity, producer identity and exporter version |

The manifest retains physical settings such as frequency, spacing, allocation,
pilot patterns, antenna panels, channel condition, precision, truth definitions
and model qualifications when present in that source format. Source-specific
absence is preserved rather than filled with inferred measurement facts. It
omits execution timing, repeated receiver profiles, implementation-file maps,
completion counters and unconsumed downlink settings. The original manifest
and its complete configuration remain accessible through the audit checksum.
The received SNR is desired pilot power averaged over occupied pilot REs and
receive ports, with one scalar normalization per drop/configuration, rather
than per-antenna equalization. Each family's physical truth definition and the
PUSCH data interpolation convention remain in the source manifest fields.

### Curves and aligned columns

Every curve has `coordinates` and the following nine-element arrays. Position
`i` in every array refers to `snr_db[i]`:

| Array | Meaning |
| --- | --- |
| `aggregate_nmse_db` | Original selected aggregate NMSE in dB |
| `sample_count` | Number of independent drops used by the selected statistics |
| `error_energy` | Original pooled selected error energy |
| `reference_energy` | Original pooled selected reference energy |
| `relative_sem` | Original relative standard error from the ratio delta method |
| `bootstrap_ci_95_db` | Original `[lower, upper]` 95% paired-drop bootstrap interval in dB |

The supported coordinate sets are:

| Family | Coordinates | Count | Selected source metric |
| --- | --- | ---: | --- |
| `srs` | BS Rx 4/8/16/32/64/128/256; shifts 1/2/4; estimators mmse/dft/rkhs; UE Tx 1; symbol 13 | 63 | `statistics.aggregate_nmse_db` |
| `pusch-dmrs` | Same BS Rx; layers = UE Tx 1/2; estimators ms-mmse/dft/rkhs; symbols `[2]`, `[2,11]`, `[2,7,11]` | 126 | `data_symbol_statistics.aggregate_nmse_db` |
| `csirs` | BS Tx 4/64; UE Rx 1/2/4/8/16/32; one port; symbol 2; ls-despreading; per-PRG-normalized-MRT-from-SRS-MMSE; sounding SNR 20 dB | 12 | `statistics.aggregate_nmse_db` |

Native `dmrs` coordinates become `pusch-dmrs`; shared condition coordinates are
stored once. PUSCH's energies, counts and uncertainty all come from the **data
symbol** metric. Pilot NMSE and the mean of individual drop ratios never
substitute for that metric. The 33 historical `pdsch-dmrs` curves remain in their
original audit artifact and are omitted from runtime output.

Energy units are squared channel magnitude summed across the selected samples
and drops; they are not physical joules. Linear aggregate NMSE is derivable as
`error_energy / reference_energy`, and dB as `10*log10(ratio)`. The exporter
checks agreement within `1e-10` dB while retaining the exact original NMSE.
This tolerance accommodates the original floating-point summation order.

### Uncertainty settings and overrides

`uncertainty` contains these six required keys, copied from the most frequent
source settings tuple (lexical tie-breaking makes ties deterministic):

- `method`: the independent-drop paired percentile bootstrap and ratio delta method.
- `status` and `relative_sem_status`: both `available` for runtime calibration.
- `bootstrap_replicates`: integer of at least two; qualified current campaigns use 2,000.
- `bootstrap_seed`: nonnegative integer.
- `bootstrap_rng`: the source RNG identifier, currently `numpy.PCG64`.

A curve may have `uncertainty_overrides`, a nine-element array of objects.
Allowed keys are the same six settings. For point `i`, merge
`{**uncertainty, **uncertainty_overrides[i]}`: the point's values take precedence.
An empty object inherits all defaults; the entire array is omitted when every
point inherits everything. No seed or replicate difference is discarded.

Whole independent drops are resampled together, preserving each error/reference
pair. Current campaigns use NumPy's linear quantiles at 0.025 and 0.975 for
percentile bounds. Relative SEM describes uncertainty in the ratio of pooled
energies, rather than dispersion of individual ratios. The original raw drops
are needed to reproduce the bootstrap draws; the runtime evidence supports
validation without packaging those raw drops. Single-drop, undefined, zero-error
and missing-uncertainty inputs cannot be published as runtime calibrations.
Redundant linear intervals/SEM, per-drop quantiles and sample-size planning
projections stay in the audit artifact.

### Provenance and packaging migration

`provenance` contains:

- `source_sha256`: SHA-256 of the **exact input audit artifact bytes**, including formatting.
- `source_schema`: the original campaign schema.
- `source_manifest_identity`: the identity recorded by the original manifest.
- `producer`: the original measurement commit and/or package version; new campaigns also retain their implementation-content digest.
- `exporter`: `name: "aerial_lls.chest_model.runtime_export"`, `version: "1"`.

Current v1/v2 campaign manifest identities are checked during projection. The
historical antenna-expansion identity predates additions to its manifest and is
retained as an opaque identifier; `source_sha256` covers the entire artifact.

The compact file's SHA-256 is computed by the consumer/packager over the final
bytes. It is a **different identity** from `provenance.source_sha256`; there is
no self-referential checksum inside the JSON. Keep the original campaign as a
separate audit artifact. On migration, update loader schema validation, expected
compact byte hashes and wheel/sdist checks together, preserving the original
source hash and producer identity in reported provenance. Existing public
lookup tensor shapes and selected numerical values can remain unchanged.
Package only the three compact files. Reassess any LFS rule for these paths;
ordinary Git storage can accommodate the compact assets.

## Equivalence checks

The integration suite covers exact selected-value/evidence preservation,
complete curve and SNR coverage, pooled energy agreement, malformed input,
bootstrap overrides, deterministic bytes, source preservation and publication.
To additionally test the three original external artifacts, place them under
their three filenames in an audit directory and run:

```bash
LLS_CHEST_AUDIT_DIR=/path/to/originals python -m pytest \
  tests/integration/chest_model/test_chest_runtime_export.py -q
```

That acceptance lane compares all 5,427 selected NMSE values, pooled energies,
counts, relative SEMs, intervals and effective bootstrap settings exactly, then
repeats export to check byte determinism. The originals are external audit
artifacts; no measurements or identifying fixture data are embedded in tests.
