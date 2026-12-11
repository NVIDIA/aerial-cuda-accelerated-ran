# `run_perfsim` validation

Report date: 2026-10-19

Campaign date: 2026-10-10–12 (qualification rerun); 2026-10-19 (SRS NMSE)

## 1. Scope and execution profile

This report is the current aerial_lls performance-simulation qualification record.
It covers every maintained campaign for Groups 1-4: conformance, required
TBER boundaries, post-SNR diagnostics, channel-estimation error,
estimated/perfect post-SINR, and fixed highest-MCS verification.

The latest MMSE, DFT, RKHS, and perfect-channel campaigns used this execution
profile unless noted below:

- four workers on GPUs 4, 5, 6, and 7;
- fast execution, FP32 precision, and Torch noise;
- CUDA graph backend with `--require-graph`;
- backend-decision reporting enabled;
- no graph fallback, CUDA error, worker exit, or runtime exception in any
  qualifying run.

Group 2 and Group 3 RKHS required-boundary verification used four workers
on four GPUs with required CUDA graphs, as did the RKHS post-SNR sweep. The
other qualification campaigns also used four workers on GPUs 4–7. The SRS
NMSE diagnostic used GPUs 0–3 for MMSE and DFT and GPUs 4–7 for RKHS; its
RKHS sweep used the original backend. The CLI default selects four
least-loaded eligible GPUs. The fixed-point verifiers used the
already-qualified SNR or MCS in the tables.

Boundary campaigns evaluate both the qualified point and the point 0.25 dB
lower. Group 2 uses the MMSE catalog SNR for MMSE and separately qualified
SNRs for DFT and RKHS. A lower-point TBER at or above 0.3 is the expected negative control,
not a campaign failure.

The four performance groups have the following scope:

| Group | Scope |
|---:|---|
| 1 | 3GPP gNB conformance test |
| 2 | 64TR mMIMO PDSCH and PUSCH |
| 3 | 4TR PUSCH |
| 4 | 1TR AWGN PUSCH |

The common command shape was:

```bash
cd simulators/lls
mkdir -p /tmp/perfsim-validation

.venv/bin/python -m aerial_lls.test.run_perfsim \
  --test-group <group> --campaign <campaign> \
  --workers 4 --gpu-ids 4,5,6,7 \
  --execution fast --precision fp32 --noise-backend torch \
  --backend graph --require-graph --report-backend-decisions \
  --output <log> --result-json <json>
```


Group 2 `required` uses five frames, worst-UE TBER, the seven
estimated-channel cases with `srsSlotUpdate = 20`, and MCS 10. Group 3
fixed-MCS verification uses five frames at each listed MCS and
`--perfect-channel` for the perfect-channel branch.

## 2. Result summary

`run_perfsim --level` runs the 23 qualification campaign rows in Table 2 in
section order. The three Section 5.2 NMSE diagnostic rows are run separately
and are excluded from the level presets and runtime totals. MMSE, DFT, RKHS, and
perfect qualifications use characterized SNR points stored with the code;
Section 6.4 replays the listed MCS choices. No search campaign or
search-result JSON is needed.
Level 1 runs Sections 4 and 7 plus only the MMSE campaigns in 5.1 and
6.1–6.4 (seven campaigns). Level 2 runs Sections 4 and 7 (two campaigns).
From `simulators/lls`, run:

```bash
.venv/bin/python -m aerial_lls.test.run_perfsim --level <0/1/2> --workers 4 --gpu-ids 4,5,6,7

```


| Section | Group scope | Campaign | Coverage | Result | Runtime (s) |
|---|---|---|---:|---:|---:|
| 4 | Group 1: 3GPP gNB conformance test | Required | 37 cases | 37 pass, 0 fail | 716.515 |
| 5.1 | Group 2: 64TR mMIMO PDSCH and PUSCH | Required TBER qualification (MMSE) | 7 cases x 2 SNRs | 7 pass, 0 fail | 802.696 |
| 5.1 | Group 2: 64TR mMIMO PDSCH and PUSCH | Required TBER qualification (DFT) | 7 cases x 2 SNRs | 7 pass, 0 fail | 787.650 |
| 5.1 | Group 2: 64TR mMIMO PDSCH and PUSCH | Required TBER qualification (RKHS) | 7 cases x 2 SNRs; 2 requalified | 7 pass, 0 fail | 1,490.431 |
| 5.2 | Group 2: 64TR mMIMO PDSCH | SRS ChEst NMSE diagnostic (MMSE) | 4 cases x 7 SNRs | 28 points complete | 47.785 |
| 5.2 | Group 2: 64TR mMIMO PDSCH | SRS ChEst NMSE diagnostic (DFT) | 4 cases x 7 SNRs | 28 points complete | 39.104 |
| 5.2 | Group 2: 64TR mMIMO PDSCH | SRS ChEst NMSE diagnostic (RKHS) | 4 cases x 7 SNRs | 28 points complete | 134.153 |
| 5.3 | Group 2: 64TR mMIMO PDSCH and PUSCH | post-SNR (MMSE) | 28 cases x 7 SNRs | 196 points complete | 2,806.176 |
| 5.3 | Group 2: 64TR mMIMO PDSCH and PUSCH | post-SNR (DFT) | 7 cases x 7 SNRs | 49 points complete | 1,125.824 |
| 5.3 | Group 2: 64TR mMIMO PDSCH and PUSCH | post-SNR (RKHS) | 7 cases x 7 SNRs | 49 points complete | 1,359.968 |
| 6.1 | Group 3: 4TR PUSCH | Required TBER qualification (MMSE) | 75 boundaries x 2 SNRs | 75 pass, 0 fail | 304.526 |
| 6.1 | Group 3: 4TR PUSCH | Required TBER qualification (DFT) | 75 boundaries x 2 SNRs | 75 pass, 0 fail | 242.946 |
| 6.1 | Group 3: 4TR PUSCH | Required TBER qualification (RKHS) | 75 boundaries x 2 SNRs | 75 pass, 0 fail | 501.908 |
| 6.1 | Group 3: 4TR PUSCH | Required TBER qualification (perfect) | 75 boundaries x 2 SNRs | 75 pass, 0 fail | 1,643.316 |
| 6.2 | Group 3: 4TR PUSCH | Estimation error (MMSE) | 8 cases x 7 SNRs | 56 pass, 0 fail | 66.335 |
| 6.2 | Group 3: 4TR PUSCH | Estimation error (DFT) | 8 cases x 7 SNRs | 56 pass, 0 fail | 53.854 |
| 6.2 | Group 3: 4TR PUSCH | Estimation error (RKHS) | 8 cases x 7 SNRs | 56 pass, 0 fail | 105.731 |
| 6.3 | Group 3: 4TR PUSCH | Estimated post-SINR (MMSE) | 8 cases x 7 SNRs | 56 points complete | 74.668 |
| 6.3 | Group 3: 4TR PUSCH | Estimated post-SINR (DFT) | 8 cases x 7 SNRs | 56 points complete | 58.872 |
| 6.3 | Group 3: 4TR PUSCH | Estimated post-SINR (RKHS) | 8 cases x 7 SNRs | 56 points complete | 117.840 |
| 6.3 | Group 3: 4TR PUSCH | Perfect post-SINR | 8 cases x 7 SNRs | 56 points complete | 341.523 |
| 6.4 | Group 3: 4TR PUSCH | Fixed listed MCS (MMSE) | 8 cases x 7 SNRs | 56 pass, 0 fail | 141.205 |
| 6.4 | Group 3: 4TR PUSCH | Fixed listed MCS (DFT) | 8 cases x 7 SNRs | 56 pass, 0 fail | 113.942 |
| 6.4 | Group 3: 4TR PUSCH | Fixed listed MCS (RKHS) | 8 cases x 7 SNRs | 56 pass, 0 fail | 232.682 |
| 6.4 | Group 3: 4TR PUSCH | Fixed listed MCS (perfect) | 8 cases x 7 SNRs | 56 final points verified | 668.000 |
| 7 | Group 4: 1TR AWGN PUSCH | Required TBER qualification | 34 cases x 2 SNRs | 34 pass, 0 fail | 135.172 |
| **MMSE/perfect total** |  | **Eleven campaigns** |  | **complete** | **7,700.132** |
| **DFT total** |  | **Six campaigns** |  | **complete** | **2,383.088** |
| **RKHS total** |  | **Six campaigns** |  | **all listed points pass** | **3,808.560** |
| **Total** |  | **Twenty-three campaigns** |  | **complete** | **13,891.780** |


![Latest run_perfsim command runtimes](figures/perfsim_runtime.png)

The Section 5.2 diagnostic rows show three separate sweeps. Their runtimes
are excluded from the qualification campaign totals.
The Section 5.1 RKHS runtime sums the original seven-case qualification
(893.263 s, four workers) and the two-case requalification (597.168 s, two
workers). The separate SNR search is excluded, as it is for the other
estimators. The 5.1 and 5.3 four-worker reruns used GPUs 2–5 in graph mode;
the RKHS requalification used GPUs 6–7 in graph mode.

## 4. Group 1: 3GPP gNB conformance test

```bash
.venv/bin/python -m aerial_lls.test.run_perfsim \
  --test-group 1 --campaign required \
  --workers 4 --gpu-ids 4,5,6,7 \
  --execution fast --precision fp32 --noise-backend torch \
  --backend graph --require-graph --report-backend-decisions \
  --output /tmp/perfsim-validation/group1_required.log
```

Group 1 contains 37 Release-16 gNB conformance tasks at 100 MHz, numerology
mu = 1, and 4T4R. The qualified PRACH overlay uses `thr0 = 8.2`; Family 19
uses 959 frames. All 37 tasks passed.

| Family | Case | Channel/campaign | Required SNR (dB) | Metric target | Frames | Trials | Errors | Measured rate | Result | Runtime (s) |
|---:|---:|---|---:|---:|---:|---:|---:|---:|:---:|---:|
| 1 | 7004 | PUSCH data detection | -5.8 | TBER < 0.3 | 12 | 240 | 3 | 0.0125 | PASS | 24.353 |
| 1 | 7005 | PUSCH data detection | 6.5 | TBER < 0.3 | 12 | 240 | 1 | 0.0041667 | PASS | 11.983 |
| 1 | 7006 | PUSCH data detection | 9.0 | TBER < 0.3 | 12 | 240 | 25 | 0.10417 | PASS | 14.082 |
| 1 | 7012 | PUSCH data detection | -2.2 | TBER < 0.3 | 12 | 240 | 0 | 0 | PASS | 26.309 |
| 1 | 7013 | PUSCH data detection | 11.6 | TBER < 0.3 | 12 | 240 | 0 | 0 | PASS | 15.082 |
| 2 | 7051 | PUSCH CSI Part 1 | 5.4 | CSI1 BER < 0.001 | 960 | 19,200 | 5 | 0.00026042 | PASS | 276.174 |
| 2 | 7052 | PUSCH CSI Part 1 | 4.3 | CSI1 BER < 0.001 | 240 | 4,800 | 0 | 0 | PASS | 73.480 |
| 3 | 7053 | PUSCH CSI Part 2 | -0.2 | CSI2 BER < 0.01 | 238 | 4,760 | 11 | 0.0023109 | PASS | 68.862 |
| 3 | 7054 | PUSCH CSI Part 2 | 2.4 | CSI2 BER < 0.01 | 24 | 480 | 0 | 0 | PASS | 7.928 |
| 4 | 7056 | PUSCH transform-precoded data | -5.7 | TBER < 0.3 | 12 | 240 | 23 | 0.095833 | PASS | 18.853 |
| 4 | 7059 | PUSCH transform-precoded data | -5.7 | TBER < 0.3 | 23 | 230 | 35 | 0.15217 | PASS | 17.384 |
| 6 | 6003 | PUCCH format-0 DTX-to-ACK | 3.3 | Error rate < 0.01 | 10 | 10,000 | 10 | 0.001 | PASS | 7.949 |
| 6 | 6004 | PUCCH format-0 DTX-to-ACK | -0.8 | Error rate < 0.01 | 10 | 10,000 | 12 | 0.0012 | PASS | 8.108 |
| 7 | 6003 | PUCCH format-0 NACK-to-ACK | 3.3 | Error rate < 0.001 | 96 | 96,000 | 0 | 0 | PASS | 42.332 |
| 7 | 6004 | PUCCH format-0 NACK-to-ACK | -0.8 | Error rate < 0.001 | 96 | 96,000 | 0 | 0 | PASS | 43.813 |
| 8 | 6003 | PUCCH format-0 ACK missed | 3.3 | Error rate < 0.01 | 10 | 10,000 | 36 | 0.0036 | PASS | 9.906 |
| 8 | 6004 | PUCCH format-0 ACK missed | -0.8 | Error rate < 0.01 | 10 | 10,000 | 6 | 0.0006 | PASS | 10.221 |
| 9 | 6015 | PUCCH format-0 DTX-to-ACK with UCI | 3.3 | Error rate < 0.01 | 10 | 10,000 | 23 | 0.0023 | PASS | 6.400 |
| 9 | 6016 | PUCCH format-0 DTX-to-ACK with UCI | -0.8 | Error rate < 0.01 | 10 | 10,000 | 23 | 0.0023 | PASS | 6.115 |
| 10 | 6015 | PUCCH format-0 NACK-to-ACK with UCI | 3.3 | Error rate < 0.001 | 96 | 96,000 | 0 | 0 | PASS | 36.481 |
| 10 | 6016 | PUCCH format-0 NACK-to-ACK with UCI | -0.8 | Error rate < 0.001 | 96 | 96,000 | 0 | 0 | PASS | 37.389 |
| 11 | 6015 | PUCCH format-0 ACK missed with UCI | 3.3 | Error rate < 0.01 | 10 | 10,000 | 26 | 0.0026 | PASS | 8.380 |
| 11 | 6016 | PUCCH format-0 ACK missed with UCI | -0.8 | Error rate < 0.01 | 10 | 10,000 | 11 | 0.0011 | PASS | 8.705 |
| 12 | 6102 | PUCCH format-1 DTX-to-ACK | -8.0 | Error rate < 0.01 | 5 | 10,000 | 6 | 0.0006 | PASS | 2.135 |
| 12 | 6108 | PUCCH format-1 DTX-to-ACK | -8.3 | Error rate < 0.01 | 5 | 10,000 | 7 | 0.0007 | PASS | 2.166 |
| 13 | 6102 | PUCCH format-1 NACK-to-ACK | -8.0 | Error rate < 0.001 | 48 | 96,000 | 7 | 0.000072917 | PASS | 23.964 |
| 14 | 6108 | PUCCH format-1 ACK missed | -8.3 | Error rate < 0.01 | 5 | 10,000 | 6 | 0.0006 | PASS | 7.834 |
| 15 | 6202 | PUCCH format-2 DTX-to-ACK | 0.4 | Error rate < 0.01 | 24 | 9,600 | 3 | 0.0003125 | PASS | 4.774 |
| 16 | 6202 | PUCCH format-2 ACK missed | 0.4 | Error rate < 0.01 | 24 | 9,600 | 24 | 0.0025 | PASS | 3.984 |
| 17 | 6212 | PUCCH format-2 UCI BLER | -3.4 | BLER < 0.01 | 96 | 9,600 | 9 | 0.0009375 | PASS | 27.447 |
| 18 | 6303 | PUCCH format-3 UCI BLER | -3.5 | BLER < 0.01 | 96 | 9,600 | 24 | 0.0025 | PASS | 30.128 |
| 18 | 6304 | PUCCH format-3 UCI BLER | -4.2 | BLER < 0.01 | 96 | 9,600 | 13 | 0.0013542 | PASS | 29.989 |
| 18 | 6308 | PUCCH format-3 UCI BLER | -3.0 | BLER < 0.01 | 96 | 9,600 | 15 | 0.0015625 | PASS | 23.624 |
| 19 | 5003 | PRACH missed-preamble detection | -19.0 | PMD < 0.001 | 959 | 9,590 | 0 | 0 | PASS | 39.389 |
| 19 | 5004 | PRACH missed-preamble detection | -14.5 | PMD < 0.001 | 959 | 9,590 | 3 | 0.00031283 | PASS | 53.137 |
| 20 | 5003 | PRACH false-preamble detection | -19.0 | PFD < 0.01 | 951 | 9,510 | 38 | 0.0039958 | PASS | 37.781 |
| 20 | 5004 | PRACH false-preamble detection | -14.5 | PFD < 0.01 | 951 | 9,510 | 35 | 0.0036803 | PASS | 51.373 |
| **Total** | — | **37 cases** | — | — | — | — | — | — | **37 PASS** | **716.515** |



## 5. Group 2: 64TR mMIMO PDSCH and PUSCH

### 5.1 Required TBER qualification

Search the seven Section 5.1 boundaries for one SRS estimator. This MMSE
example uses table-2 MCS 10 and strict worst-UE TBER; replace `mmse` and the
output filenames to search with DFT or RKHS:

```bash
.venv/bin/python -m aerial_lls.test.run_perfsim \
  --test-group 2 --campaign snr-search \
  --case 3704,3720,3736,3752,7704,7720,7736 \
  --srs-channel-estimator mmse \
  --snr-search-mcs 10 --snr-search-tber-reduction worst-ue \
  --workers 4 --gpu-ids 4,5,6,7 \
  --execution fast --precision fp32 --noise-backend torch \
  --backend graph --require-graph \
  --output /tmp/group2_mmse_snr_search.log \
  --result-json /tmp/group2_mmse_snr_search.json
```

Run the final qualification with the synchronized defaults:

```bash
.venv/bin/python -m aerial_lls.test.run_perfsim \
  --test-group 2 --campaign required-snr \
  --case 3704,3720,3736,3752,7704,7720,7736 \
  --srs-channel-estimator mmse \
  --required-snr-mcs 10 \
  --workers 4 --gpu-ids 4,5,6,7 \
  --execution fast --precision fp32 --noise-backend torch \
  --backend graph --require-graph --report-backend-decisions \
  --output /tmp/perfsim-validation/group2_mmse_required.log
```

To qualify a different table-2 MCS, set matching `--case` and
`--srs-channel-estimator` values in both commands. Set `--snr-search-mcs` in
the search and `--required-snr-mcs` in qualification to the chosen MCS, then
add `--group2-boundaries-json <search-result.json>` to qualification.
The boundaries file must contain a bounded, worst-UE result at the selected
MCS for every selected case.


The current command selects PUSCH TC7704, TC7720, and TC7736 and PDSCH TC3704,
TC3720, TC3736, and TC3752. All seven use estimated channel knowledge and
`srsSlotUpdate = 20`. Qualification uses five frames at the selected
estimator's SNR and five at `SNR - 0.25 dB`; a case passes only when its
strict worst-UE TBER is below 0.3 at the qualified point and at least 0.3 at the
lower point.

All three estimators passed all seven two-point qualifications: the qualified
point passed and the point 0.25 dB lower failed the strict `TBER < 0.3`
boundary for every case. The first RKHS rerun failed at its old bounds for
TC3720 and TC3752. A new search found -7.90 and -1.80 dB, respectively;
both passed a separate two-point requalification. The RKHS runtime in Table 2
includes both qualification runs.

| TC | Channel | UEs x layers | MCS level | srsSlotUpdate | MMSE SNR | DFT SNR | RKHS SNR | MMSE TBER | DFT TBER | RKHS TBER |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3704 | PDSCH | 1 x 2 | 10 | 20 | -6.50 | -7.50 | -7.50 | 0.07 | 0.15 | 0.24 |
| 3720 | PDSCH | 2 x 1 | 10 | 20 | -4.40 | -7.90 | -7.90 | 0.05 | 0.04 | 0.04 |
| 3736 | PDSCH | 8 x 1 | 10 | 20 | -2.45 | -7.45 | -7.45 | 0.15 | 0.28 | 0.16 |
| 3752 | PDSCH | 16 x 1 | 10 | 20 | 4.20 | -1.30 | -1.80 | 0.28 | 0.28 | 0.29 |
| 7704 | PUSCH | 1 x 2 | 10 | 20 | -0.60 | -2.35 | -2.35 | 0.13 | 0.17 | 0.13 |
| 7720 | PUSCH | 2 x 1 | 10 | 20 | -4.40 | -6.65 | -6.90 | 0.25 | 0.20 | 0.28 |
| 7736 | PUSCH | 8 x 1 | 10 | 20 | -0.65 | -2.15 | -2.15 | 0.28 | 0.17 | 0.14 |
| **Current scope** | — | **7 cases** | **MCS 10** | **20** | **7 qualified** | **7 qualified** | **7 qualified** | — | — | — |


![Group 2 MMSE, DFT, and RKHS required SNR by case](figures/perfsim_group2_required_snr.png)

The figure shows the seven five-frame qualified SNRs in the table above.


### 5.2 SRS channel-estimation NMSE

The four estimated-channel PDSCH cases were measured at seven input SNRs with
one SRS-bearing slot per case and SNR point. Each table entry is
**MMSE / DFT / RKHS** NMSE in dB; more-negative values mean lower error.
NMSE is `10 log10(sum(|HestPhysical-Htrue|²) / sum(|Htrue|²))`, summed across sounding
PRGs, receive antennas, SRS ports, and UEs. The physical CDL channel is
sampled at each UE's SRS symbol and comb tones, then averaged within each
PRG. All three estimators use the sounding-tone PRG-average diagnostic
`HestPhysical`; MMSE restores the physical phase before averaging. The
beamforming estimate `Hest` is unchanged. This one-slot diagnostic is separate
from the 23 qualification campaigns in Table 2.

```bash
.venv/bin/python -m aerial_lls.test.run_perfsim \
  --test-group 2 --campaign srs-nmse \
  --srs-channel-estimator mmse \
  --mcs-snr-db=-6,0,6,12,18,24,30 \
  --workers 4 --gpu-ids least-loaded \
  --execution fast --precision fp32 --noise-backend torch \
  --backend graph --require-graph \
  --result-json /tmp/perfsim-validation/group2-srs-nmse-mmse.json
```

Repeat with `--srs-channel-estimator dft` and a separate result file. For
RKHS, use `--srs-channel-estimator rkhs --backend original` and omit
`--require-graph`; this avoids the longer graph-capture setup for a one-slot
measurement.

| TC | UEs x L | -6 dB | 0 dB | 6 dB | 12 dB | 18 dB | 24 dB | 30 dB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3704 | 1 x 2 | -10.70 / -19.95 / -23.67 | -16.67 / -23.27 / -28.20 | -22.65 / -26.07 / -32.19 | -28.60 / -28.08 / -35.88 | -34.41 / -29.06 / -39.07 | -39.71 / -29.36 / -41.02 | -43.68 / -29.45 / -41.50 |
| 3720 | 2 x 1 | -8.75 / -18.95 / -21.60 | -14.58 / -22.14 / -25.91 | -20.53 / -25.04 / -29.87 | -26.51 / -27.22 / -34.01 | -32.49 / -28.45 / -37.80 | -38.39 / -28.95 / -41.07 | -44.00 / -29.13 / -43.20 |
| 3736 | 8 x 1 | -3.62 / -14.52 / -13.93 | -9.37 / -18.03 / -18.13 | -15.30 / -21.45 / -22.48 | -21.28 / -24.55 / -26.91 | -27.27 / -26.95 / -31.00 | -33.24 / -28.35 / -34.52 | -39.11 / -28.90 / -36.88 |
| 3752 | 16 x 1 | -3.97 / -14.82 / -14.28 | -9.72 / -18.40 / -18.46 | -15.63 / -21.76 / -22.85 | -21.61 / -24.81 / -27.27 | -27.60 / -27.07 / -31.27 | -33.56 / -28.35 / -34.27 | -39.42 / -28.87 / -36.27 |

![Group 2 SRS channel-estimation NMSE by PDSCH case and estimator](figures/perfsim_group2_srs_nmse.png)

DFT and RKHS have lower NMSE at low SNR. With matched PRG averaging, RKHS
is below MMSE through 24 dB for one and two UEs, while MMSE has the lowest
NMSE at 30 dB in all four cases. DFT retains a roughly -29 dB high-SNR
floor from its filtering and tap selection. The four-worker sweeps took
47.8 s (MMSE, graph), 39.1 s (DFT, graph), and 134.2 s (RKHS, original).


### 5.3 Post-SNR campaign

```bash
.venv/bin/python -m aerial_lls.test.run_perfsim \
  --test-group 2 --campaign post-snr \
  --srs-channel-estimator <mmse/dft/rkhs> \
  --mcs-snr-db=-6,0,6,12,18,24,30 --frames 2 \
  --workers 4 --gpu-ids 4,5,6,7 \
  --execution fast --precision fp32 --noise-backend torch \
  --backend graph --require-graph --report-backend-decisions \
  --output /tmp/perfsim-validation/group2_post_snr.log \
  --result-json /tmp/perfsim-validation/group2_post_snr.json
```

Each result cell below is the data-EVM post-EQ SNR in dB. Cells in
`Estimated (MMSE / DFT / RKHS)` rows use that order.
The rerun reproduced all 49 DFT entries to two decimals. MMSE changed by at
most 0.01 dB; the largest RKHS change was 0.29 dB for TC3720.

| TC | Channel | UEs x L | srsSlotUpdate | Channel knowledge | -6 dB | 0 dB | 6 dB | 12 dB | 18 dB | 24 dB | 30 dB |
|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 3703 | PDSCH | 1 x 2 | 20 | Known | 11.00 | 17.03 | 23.03 | 29.03 | 35.01 | 40.92 | 46.57 |
| 3704 | PDSCH | 1 x 2 | 20 | Estimated (MMSE / DFT / RKHS) | 10.25 / 10.97 / 11.00 | 16.82 / 17.01 / 17.00 | 22.98 / 23.02 / 23.00 | 29.02 / 29.02 / 28.99 | 35.00 / 34.99 / 34.97 | 40.92 / 40.90 / 40.88 | 46.57 / 46.56 / 46.54 |
| 3711 | PDSCH | 1 x 2 | 1 | Known | 11.05 | 17.08 | 23.09 | 29.09 | 35.06 | 40.97 | 46.62 |
| 3712 | PDSCH | 1 x 2 | 1 | Estimated | 10.29 | 16.88 | 23.04 | 29.07 | 35.06 | 40.97 | 46.62 |
| 3719 | PDSCH | 2 x 1 | 20 | Known | 11.53 | 17.54 | 23.45 | 29.09 | 33.99 | 37.59 | 39.71 |
| 3720 | PDSCH | 2 x 1 | 20 | Estimated (MMSE / DFT / RKHS) | 8.09 / 11.40 / 11.27 | 16.36 / 17.35 / 17.32 | 22.87 / 23.18 / 23.18 | 28.73 / 28.62 / 28.75 | 33.79 / 33.35 / 33.76 | 37.52 / 36.86 / 37.53 | 39.70 / 38.88 / 39.61 |
| 3727 | PDSCH | 2 x 1 | 1 | Known | 11.51 | 17.54 | 23.53 | 29.44 | 35.13 | 40.19 | 44.14 |
| 3728 | PDSCH | 2 x 1 | 1 | Estimated | 8.08 | 16.36 | 22.91 | 29.00 | 34.77 | 39.94 | 44.02 |
| 3735 | PDSCH | 8 x 1 | 20 | Known | 11.31 | 16.63 | 20.72 | 23.10 | 24.11 | 24.44 | 24.53 |
| 3736 | PDSCH | 8 x 1 | 20 | Estimated (MMSE / DFT / RKHS) | 5.18 / 10.93 / 11.03 | 13.05 / 16.14 / 16.28 | 18.42 / 20.19 / 20.35 | 21.91 / 22.65 / 22.85 | 23.65 / 23.79 / 23.98 | 24.30 / 24.20 / 24.38 | 24.49 / 24.33 / 24.49 |
| 3743 | PDSCH | 8 x 1 | 1 | Known | 11.73 | 17.72 | 23.63 | 29.26 | 34.07 | 37.30 | 38.85 |
| 3744 | PDSCH | 8 x 1 | 1 | Estimated | 5.48 | 13.71 | 20.15 | 26.08 | 31.48 | 35.71 | 38.16 |
| 3751 | PDSCH | 16 x 1 | 20 | Known | 9.69 | 12.78 | 14.14 | 14.57 | 14.69 | 14.72 | 14.73 |
| 3752 | PDSCH | 16 x 1 | 20 | Estimated (MMSE / DFT / RKHS) | 1.43 / 8.50 / 8.40 | 7.84 / 11.87 / 11.89 | 11.86 / 13.57 / 13.64 | 13.81 / 14.24 / 14.35 | 14.48 / 14.46 / 14.61 | 14.67 / 14.53 / 14.68 | 14.72 / 14.55 / 14.71 |
| 3759 | PDSCH | 16 x 1 | 1 | Known | 11.67 | 17.50 | 22.85 | 26.95 | 29.20 | 30.05 | 30.30 |
| 3760 | PDSCH | 16 x 1 | 1 | Estimated | 1.85 | 9.09 | 15.28 | 20.96 | 25.66 | 28.60 | 29.86 |
| 7703 | PUSCH | 1 x 2 | 20 | Known | 6.96 | 12.72 | 18.67 | 24.65 | 30.64 | 36.60 | 42.47 |
| 7704 | PUSCH | 1 x 2 | 20 | Estimated (MMSE / DFT / RKHS) | 3.67 / 6.71 / 6.77 | 11.27 / 12.59 / 12.64 | 18.25 / 18.61 / 18.64 | 24.54 / 24.63 / 24.64 | 30.61 / 30.63 / 30.64 | 36.60 / 36.60 / 36.60 | 42.46 / 42.46 / 42.47 |
| 7711 | PUSCH | 1 x 2 | 1 | Known | 6.98 | 12.75 | 18.69 | 24.68 | 30.67 | 36.63 | 42.49 |
| 7712 | PUSCH | 1 x 2 | 1 | Estimated | 3.69 | 11.30 | 18.27 | 24.57 | 30.64 | 36.62 | 42.49 |
| 7719 | PUSCH | 2 x 1 | 20 | Known | 10.33 | 16.24 | 22.22 | 28.21 | 34.18 | 40.10 | 45.78 |
| 7720 | PUSCH | 2 x 1 | 20 | Estimated (MMSE / DFT / RKHS) | 6.57 / 10.06 / 10.12 | 14.84 / 16.11 / 16.16 | 21.82 / 22.15 / 22.18 | 28.10 / 28.18 / 28.19 | 34.16 / 34.17 / 34.17 | 40.09 / 40.09 / 40.09 | 45.78 / 45.77 / 45.78 |
| 7727 | PUSCH | 2 x 1 | 1 | Known | 10.35 | 16.26 | 22.23 | 28.22 | 34.20 | 40.12 | 45.80 |
| 7728 | PUSCH | 2 x 1 | 1 | Estimated | 6.60 | 14.86 | 21.84 | 28.12 | 34.17 | 40.10 | 45.79 |
| 7735 | PUSCH | 8 x 1 | 20 | Known | 9.47 | 15.50 | 21.52 | 27.51 | 33.48 | 39.37 | 44.96 |
| 7736 | PUSCH | 8 x 1 | 20 | Estimated (MMSE / DFT / RKHS) | 6.03 / 9.20 / 9.21 | 14.49 / 15.39 / 15.40 | 21.26 / 21.46 / 21.47 | 27.45 / 27.49 / 27.50 | 33.47 / 33.47 / 33.48 | 39.37 / 39.36 / 39.37 | 44.96 / 44.94 / 44.95 |
| 7743 | PUSCH | 8 x 1 | 1 | Known | 9.68 | 15.72 | 21.73 | 27.73 | 33.70 | 39.59 | 45.17 |
| 7744 | PUSCH | 8 x 1 | 1 | Estimated | 6.29 | 14.73 | 21.48 | 27.66 | 33.68 | 39.58 | 45.17 |

![Group 2 MMSE, DFT, RKHS, and known-channel data-EVM post-SNR by MIMO configuration](figures/perfsim_group2_data_post_snr_by_mimo.png)

The six data-EVM curves in each panel rise nearly linearly at low and medium
channel SNR. DFT and RKHS improve the estimated-channel result most at low
input SNR; their curves nearly coincide at high SNR. Several large-MIMO
configurations flatten at high input SNR, consistent with interference- and
estimator-limited behavior rather than a thermal-noise limitation.

![Group 2 data-EVM post-EQ SNR differences by MIMO configuration](figures/perfsim_group2_post_snr_gaps_by_mimo.png)

Each of the seven panels plots four differences: known SRS 1 minus known SRS
20, then known SRS 20 minus each of MMSE, DFT, and RKHS at SRS 20. Positive
values mean the first profile has higher data-EVM post-EQ SNR. Panels use
independent y scales to make small estimation gaps visible.

## 6. Group 3: 4TR PUSCH

DFT channel estimation uses `--pusch-channel-estimator dft`. The DFT campaigns
ran in required CUDA graph mode on four A100 GPUs (2, 3, 6, 7). Their SNR
boundaries and selected MCS values are reported separately from the authored
MMSE and RKHS tables in the corresponding sections below. Elapsed times
include graph capture, warmup, and campaign orchestration.

### 6.1 Required TBER boundary qualification

Set `--pusch-channel-estimator` to `mmse`, `dft`, `rkhs`, or `perfect`.
Use distinct output filenames for each run.

Search the Section 6.1 SNR boundaries for one estimator:

```bash
.venv/bin/python -m aerial_lls.test.run_perfsim \
  --test-group 3 --campaign snr-search \
  --case 7911,7912,7913,7914,7915,7916,7917,7918 \
  --pusch-channel-estimator mmse --snr-step 0.25 \
  --workers 4 --gpu-ids 4,5,6,7 \
  --execution fast --precision fp32 --noise-backend torch \
  --backend graph --require-graph --report-backend-decisions \
  --output /tmp/perfsim-validation/group3_mmse_snr_search.log \
  --result-json /tmp/perfsim-validation/group3_mmse_snr_search.json
```

Run qualification with the stored boundaries for the selected estimator:
MMSE, DFT, RKHS, and perfect all use their characterized SNR tables. The
SNR-search result is a separate characterization record.

Qualify the selected boundaries:

```bash
.venv/bin/python -m aerial_lls.test.run_perfsim \
  --test-group 3 --campaign required-snr \
  --pusch-channel-estimator mmse \
  --workers 4 --gpu-ids 4,5,6,7 \
  --execution fast --precision fp32 --noise-backend torch \
  --backend graph --require-graph --report-backend-decisions \
  --output /tmp/perfsim-validation/group3_required.log \
  --result-json /tmp/perfsim-validation/group3_required.json
```

All 75 characterized boundaries passed with no graph fallback, and their
qualified SNRs match all 75 populated table cells. Each boundary
used five frames at the qualified SNR and at `SNR - 0.25 dB`; PASS requires
strict TBER `< 0.3` at the qualified point and TBER `>= 0.3` at the
lower point. MCS 0, 3, 6, 9, 12, 15, 18, and 21 cover all eight cases;


Each populated cell gives the qualified passing SNR (dB) as
`MMSE / DFT / RKHS / perfect`. An em dash means that MCS is absent from the
case's authored table.

| TC | Channel | L | MCS 0 | MCS 3 | MCS 6 | MCS 9 | MCS 12 | MCS 15 | MCS 18 | MCS 21 | MCS 24 | MCS 27 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 7911 | AWGN | 1 | -9.25 / -11.75 / -11.75 / -11.75 | -4.00 / -5.00 / -5.00 / -5.00 | 0.50 / 0.00 / -0.25 / -0.25 | 3.00 / 2.75 / 2.50 / 2.50 | 5.75 / 5.75 / 5.50 / 5.50 | 8.25 / 8.25 / 8.00 / 8.00 | 11.25 / 11.25 / 10.75 / 10.75 | 14.00 / 14.00 / 13.50 / 13.50 | 17.00 / 17.25 / 16.75 / 16.75 | 20.75 / 21.00 / 20.25 / 20.25 |
| 7912 | TDLA30-10-Low | 1 | -9.75 / -11.75 / -11.75 / -12.25 | -4.00 / -4.75 / -4.75 / -4.75 | 0.75 / 0.50 / 0.50 / 0.50 | 3.25 / 3.00 / 2.75 / 2.75 | 6.50 / 6.50 / 6.25 / 6.25 | 9.50 / 9.50 / 9.50 / 9.25 | 13.25 / 13.00 / 13.00 / 13.00 | 16.25 / 16.00 / 16.00 / 16.00 | 19.75 / 19.50 / 19.50 / 19.50 | 24.25 / 24.25 / 24.25 / 24.00 |
| 7913 | TDLB100-400-Low | 1 | -8.75 / -10.75 / -10.25 / -11.00 | -3.00 / -3.75 / -3.75 / -3.75 | 1.50 / 1.25 / 1.25 / 1.50 | 4.25 / 4.00 / 4.00 / 4.25 | 7.50 / 7.25 / 7.25 / 7.25 | 10.25 / 10.25 / 10.25 / 9.75 | 15.25 / 15.25 / 15.00 / 13.25 | 20.00 / 20.25 / 19.75 / 16.00 | 26.25 / 26.50 / 26.50 / 20.50 | — |
| 7914 | TDLC300-100-Low | 1 | -8.75 / -10.75 / -10.50 / -11.50 | -3.00 / -4.00 / -4.00 / -4.25 | 1.50 / 1.00 / 1.00 / 0.75 | 4.00 / 3.50 / 3.75 / 3.50 | 7.00 / 6.75 / 6.75 / 6.50 | 10.00 / 9.50 / 9.75 / 9.25 | 13.75 / 12.75 / 13.00 / 12.50 | 16.75 / 15.50 / 16.25 / 15.25 | 20.75 / 18.75 / 20.00 / 18.50 | 27.00 / 23.50 / 25.25 / 23.00 |
| 7915 | AWGN | 2 | -6.00 / -8.50 / -8.50 / -8.75 | -0.25 / -1.50 / -1.50 / -1.50 | 4.50 / 3.75 / 3.75 / 3.75 | 7.00 / 6.50 / 6.25 / 6.25 | 10.00 / 9.75 / 9.25 / 9.25 | 12.50 / 12.25 / 12.00 / 12.00 | 15.50 / 15.50 / 14.75 / 14.75 | 18.25 / 18.50 / 17.50 / 17.50 | 21.25 / 21.50 / 20.50 / 20.50 | 25.00 / 26.00 / 24.25 / 24.25 |
| 7916 | TDLA30-10-Low | 2 | -5.25 / -7.50 / -7.50 / -8.00 | 1.00 / -0.25 / 0.00 / -0.25 | 6.00 / 5.50 / 5.50 / 5.25 | 9.25 / 8.75 / 8.50 / 8.50 | 12.25 / 11.75 / 11.75 / 11.50 | 15.00 / 14.50 / 14.50 / 14.25 | 18.50 / 18.00 / 18.00 / 18.00 | 20.75 / 20.50 / 20.50 / 20.25 | 24.50 / 24.00 / 24.25 / 23.75 | 29.75 / 29.50 / 29.50 / 29.25 |
| 7917 | TDLB100-400-Low | 2 | -5.25 / -7.50 / -7.25 / -7.75 | 1.00 / 0.00 / 0.25 / 0.25 | 6.25 / 5.75 / 5.75 / 6.00 | 9.25 / 9.00 / 9.00 / 9.00 | 13.25 / 13.00 / 13.00 / 12.50 | 19.00 / 19.00 / 18.75 / 15.75 | 31.75 / 32.75 / 32.00 / 20.00 | 38.00 / 39.00 / 38.50 / 24.50 | — | — |
| 7918 | TDLC300-100-Low | 2 | -5.50 / -7.50 / -7.50 / -8.25 | 0.75 / -0.25 / -0.25 / -0.50 | 5.75 / 5.00 / 5.25 / 5.00 | 9.25 / 8.25 / 8.25 / 8.00 | 12.50 / 11.50 / 11.75 / 11.00 | 16.00 / 14.50 / 15.00 / 14.00 | 20.50 / 17.75 / 19.00 / 17.25 | 25.00 / 20.75 / 22.50 / 20.00 | — | — |
No MCS-27 passing boundary was found for TC7913 through 72 dB or for TC7917
and TC7918 through 70 dB, so those points remain unqualified.

![Group 3 MMSE, DFT, RKHS, and perfect-channel qualified SNR versus MCS by channel](figures/perfsim_group3_required.png)

Each panel shows one channel (AWGN, TDLA, TDLB, or TDLC), with separate MMSE,
DFT, RKHS, and perfect-channel curves for one and two layers. Colors identify the
channel-knowledge modes; solid
and dashed lines identify one and two layers. Missing MCS 24 and 27 points
denote boundaries that were not qualified.

![Group 3 MMSE, DFT, and RKHS required-SNR gaps to perfect channel by case](figures/perfsim_group3_required_gap_to_perfect.png)

The eight panels show the qualified required-SNR difference from perfect
channel knowledge for MMSE, DFT, and RKHS in each case. Positive values mean
that the estimated-channel receiver needs more input SNR. Each panel uses its
own y scale; missing MCS points had no qualified boundary.

### 6.2 Estimation-error campaign

The current rerun used the default DMRS LS/delay-spread/MMSE PUSCH estimator
and RKHS after the TDL genie reference was aligned with the active fading batch.
RKHS includes overlapping reconstruction at 64-PRB seams, high-SNR
pilot-residual refinement for one- and two-layer allocations, and the
frequency-flat pilot guard for two-layer allocations.
The MMSE, RKHS, and DFT runs cover the same eight cases, seven SNR points, and
two frames per point. The RKHS run is diagnostic; it does not replace the
qualifying MMSE results in Section 2.
Set `--pusch-channel-estimator` to `mmse`, `dft`, or `rkhs`, and use distinct
output filenames for each run.

```bash
.venv/bin/python -m aerial_lls.test.run_perfsim \
  --test-group 3 --campaign estimation-error \
  --pusch-channel-estimator mmse \
  --frames 2 \
  --workers 4 --gpu-ids 4,5,6,7 \
  --execution fast --precision fp32 --noise-backend torch \
  --backend graph --require-graph --report-backend-decisions \
  --output /tmp/perfsim-validation/group3-estimation-error-mmse.log \
  --result-json /tmp/perfsim-validation/group3-estimation-error-mmse.json
```

The table reports aggregate channel-estimation NMSE in dB as
`MMSE / DFT / RKHS` for each SNR. More-negative values indicate lower
estimation error; a better NMSE does not by itself guarantee that every Mode-10
measurement limit passes.

| TC | Channel | Layers | -6 dB | 0 dB | 6 dB | 12 dB | 18 dB | 24 dB | 30 dB |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 7911 | AWGN | 1 | -5.750 / -18.098 / -20.529 | -11.750 / -19.842 / -26.133 | -17.749 / -22.242 / -31.633 | -23.747 / -25.889 / -37.097 | -29.737 / -30.605 / -42.843 | -35.701 / -35.898 / -48.808 | -41.561 / -41.569 / -54.927 |
| 7912 | TDLA30-10-Low | 1 | -5.871 / -14.373 / -14.754 | -11.871 / -18.265 / -19.620 | -17.870 / -21.341 / -24.971 | -23.868 / -25.488 / -29.503 | -29.858 / -30.362 / -34.571 | -35.821 / -35.749 / -39.541 | -41.675 / -41.127 / -44.257 |
| 7913 | TDLB100-400-Low | 1 | -5.706 / -13.908 / -12.100 | -11.692 / -18.505 / -17.086 | -17.635 / -21.371 / -21.537 | -23.412 / -25.208 / -25.955 | -28.613 / -29.241 / -30.606 | -32.383 / -32.435 / -33.328 | -34.229 / -34.150 / -34.530 |
| 7914 | TDLC300-100-Low | 1 | -5.328 / -12.740 / -11.513 | -10.784 / -17.400 / -15.661 | -15.116 / -20.587 / -18.424 | -17.559 / -24.768 / -19.835 | -18.474 / -29.072 / -20.790 | -18.739 / -33.217 / -21.360 | -18.808 / -37.038 / -21.609 |
| 7915 | AWGN | 2 | -2.760 / -16.894 / -18.677 | -8.760 / -19.190 / -24.111 | -14.760 / -20.927 / -29.599 | -20.759 / -23.702 / -34.928 | -26.754 / -28.257 / -40.312 | -32.735 / -33.173 / -45.546 | -38.660 / -38.759 / -49.730 |
| 7916 | TDLA30-10-Low | 2 | -1.977 / -10.907 / -11.656 | -7.978 / -16.231 / -16.083 | -13.978 / -19.442 / -21.071 | -19.977 / -22.512 / -25.391 | -25.973 / -27.084 / -30.146 | -31.957 / -31.990 / -35.056 | -37.893 / -37.440 / -37.974 |
| 7917 | TDLB100-400-Low | 2 | -2.888 / -11.223 / -9.735 | -8.878 / -16.649 / -14.893 | -14.843 / -20.012 / -19.708 | -20.706 / -23.155 / -24.219 | -26.202 / -27.354 / -28.877 | -30.631 / -30.915 / -32.197 | -33.193 / -33.175 / -33.664 |
| 7918 | TDLC300-100-Low | 2 | -2.848 / -10.617 / -9.763 | -8.539 / -15.736 / -14.336 | -13.487 / -19.209 / -17.675 | -16.801 / -22.786 / -19.647 | -18.274 / -27.131 / -20.708 | -18.738 / -31.302 / -21.225 | -18.863 / -35.060 / -21.442 |

![Group 3 MMSE, DFT, and RKHS channel-estimation NMSE](figures/perfsim_group3_nmse_mmse_dft_rkhs.png)

#### 6.2.1 Six-PRB PUSCH allocation

Repeat the Section 6.2 command with `--pusch-allocation-prbs 6` for each
estimator. The carrier grid and BWP remain 273 PRBs; only the PUSCH allocation
changes. The eight cases use the same seven SNRs and two frames per point.
Each entry is **MMSE / DFT / RKHS** aggregate NMSE in dB.

| TC | Channel | L | -6 dB | 0 dB | 6 dB | 12 dB | 18 dB | 24 dB | 30 dB |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 7911 | AWGN | 1 | -4.579 / -7.550 / -11.624 | -10.609 / -13.367 / -17.023 | -16.617 / -18.860 / -22.031 | -22.615 / -23.731 / -27.465 | -28.602 / -29.007 / -32.937 | -34.545 / -33.962 / -38.264 | -40.331 / -37.669 / -43.759 |
| 7912 | TDLA30-10-Low | 1 | -4.839 / -7.849 / -11.503 | -10.870 / -13.590 / -16.533 | -16.867 / -18.711 / -21.259 | -22.858 / -23.865 / -25.958 | -28.833 / -29.153 / -30.353 | -34.748 / -34.009 / -34.935 | -40.454 / -37.603 / -39.380 |
| 7913 | TDLB100-400-Low | 1 | -4.697 / -7.147 / -8.802 | -10.774 / -12.580 / -12.979 | -16.744 / -17.861 / -18.437 | -22.593 / -23.028 / -21.772 | -28.030 / -27.873 / -24.213 | -32.308 / -31.671 / -27.017 | -34.673 / -33.801 / -28.957 |
| 7914 | TDLC300-100-Low | 1 | -4.002 / -5.924 / -6.897 | -9.683 / -10.361 / -10.406 | -14.398 / -14.823 / -13.952 | -17.340 / -19.608 / -16.853 | -18.559 / -22.755 / -18.773 | -18.932 / -24.185 / -19.997 | -19.034 / -24.635 / -20.571 |
| 7915 | AWGN | 2 | -1.525 / -4.530 / -8.767 | -7.551 / -10.441 / -14.642 | -13.556 / -16.001 / -19.206 | -19.556 / -20.875 / -22.897 | -25.548 / -26.379 / -24.239 | -31.515 / -31.687 / -23.698 | -37.392 / -36.114 / -23.583 |
| 7916 | TDLA30-10-Low | 2 | -1.677 / -4.456 / -8.010 | -7.680 / -10.040 / -13.172 | -13.680 / -15.430 / -17.655 | -19.676 / -20.540 / -21.146 | -25.665 / -26.021 / -23.872 | -31.626 / -31.301 / -24.070 | -37.485 / -35.976 / -23.800 |
| 7917 | TDLB100-400-Low | 2 | -1.581 / -4.351 / -6.531 | -7.606 / -9.572 / -10.313 | -13.585 / -14.893 / -15.079 | -19.470 / -20.107 / -18.704 | -25.045 / -25.217 / -20.751 | -29.697 / -29.444 / -21.867 | -32.576 / -32.073 / -22.388 |
| 7918 | TDLC300-100-Low | 2 | -2.366 / -4.539 / -6.198 | -8.143 / -8.982 / -9.454 | -13.291 / -13.597 / -12.888 | -16.949 / -18.419 / -16.315 | -18.696 / -22.254 / -18.143 | -19.271 / -24.442 / -19.060 | -19.426 / -25.256 / -19.274 |

![Group 3 channel-estimation NMSE with a 6-PRB PUSCH allocation](figures/perfsim_group3_nmse_6prb.png)

All 56 points were measured for each estimator on four GPUs in graph mode.
The original Mode-10 limits were not recalibrated for six PRBs: MMSE and DFT
passed 36/56 points each, and RKHS passed 33/56. These are diagnostic
measurements, so the failures do not change the Section 2 qualification
results. The MMSE, DFT, and RKHS sweeps took 28.887 s, 27.429 s, and
31.478 s, respectively.





### 6.3 Estimated/perfect post-SINR comparison

```bash
.venv/bin/python -m aerial_lls.test.run_perfsim \
  --test-group 3 --campaign post-sinr \
  --pusch-channel-estimator mmse \
  --mcs-snr-db=-6,0,6,12,18,24,30 --frames 2 \
  --workers 4 --gpu-ids 4,5,6,7 \
  --execution fast --precision fp32 --noise-backend torch \
  --backend graph --require-graph --report-backend-decisions \
  --output /tmp/perfsim-validation/group3-post-sinr-mmse.log \
  --result-json /tmp/perfsim-validation/group3-post-sinr-mmse.json
```

Each table cell is `MMSE estimated / DFT estimated / RKHS estimated / perfect`
in dB. The **first value** in every -6 dB and 0 dB cell is already the
gain-compensated MMSE result, not the raw `data_evm_post_eq_sinr_db` from the
run JSON. For example, TC7911's raw MMSE values are 0.35 and 5.91 dB;
after the group-gain compensation they are -1.55 and 5.38 dB in the table. The
latest rerun reproduced the raw values, so no replacement of the compensated
table entries is needed.

| TC | Channel | L | -6 dB | 0 dB | 6 dB | 12 dB | 18 dB | 24 dB | 30 dB |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 7911 | AWGN | 1 | -1.55 / -0.57 / 0.02 / 0.02 | 5.38 / 5.32 / 6.04 / 6.02 | 11.80 / 11.15 / 12.04 / 12.02 | 17.77 / 17.43 / 18.02 / 18.02 | 23.76 / 23.33 / 24.01 / 24.02 | 29.75 / 29.38 / 30.01 / 30.02 | 35.72 / 35.54 / 36.01 / 36.02 |
| 7912 | TDLA30-10-Low | 1 | -2.73 / -2.16 / -2.33 / -1.98 | 3.63 / 3.79 / 3.82 / 4.01 | 9.85 / 9.69 / 9.92 / 10.01 | 15.78 / 15.75 / 15.92 / 16.01 | 21.76 / 21.71 / 21.92 / 22.01 | 27.75 / 27.72 / 27.90 / 28.01 | 33.72 / 33.69 / 33.86 / 34.00 |
| 7913 | TDLB100-400-Low | 1 | -2.25 / -1.31 / -1.52 / -1.23 | 4.31 / 4.49 / 4.57 / 4.74 | 10.41 / 10.17 / 10.40 / 10.72 | 15.66 / 15.59 / 15.70 / 16.62 | 19.72 / 19.63 / 19.77 / 22.28 | 23.01 / 22.89 / 23.01 / 27.35 | 27.38 / 27.21 / 27.35 / 31.68 |
| 7914 | TDLC300-100-Low | 1 | -2.50 / -1.51 / -1.71 / -1.32 | 4.06 / 4.26 / 4.42 / 4.66 | 10.22 / 10.06 / 10.35 / 10.66 | 15.70 / 16.24 / 16.03 / 16.65 | 20.91 / 22.20 / 21.45 / 22.61 | 25.93 / 27.99 / 26.88 / 28.46 | 30.37 / 33.27 / 32.16 / 33.92 |
| 7915 | AWGN | 2 | -5.92 / -3.80 / -3.28 / -3.26 | 1.30 / 1.83 / 2.49 / 2.47 | 7.86 / 7.54 / 8.29 / 8.27 | 13.73 / 13.65 / 14.20 / 14.20 | 19.69 / 19.51 / 20.17 / 20.18 | 25.68 / 25.44 / 26.15 / 26.18 | 31.66 / 31.52 / 32.12 / 32.17 |
| 7916 | TDLA30-10-Low | 2 | -6.84 / -5.15 / -5.48 / -5.03 | -0.52 / 0.00 / -0.01 / 0.16 | 5.43 / 5.44 / 5.59 / 5.71 | 11.03 / 11.15 / 11.32 / 11.47 | 16.91 / 16.99 / 17.20 / 17.39 | 22.88 / 22.90 / 23.13 / 23.37 | 28.86 / 28.85 / 28.90 / 29.36 |
| 7917 | TDLB100-400-Low | 2 | -6.31 / -4.35 / -4.88 / -4.35 | 0.23 / 0.82 / 0.71 / 1.01 | 6.09 / 6.00 / 6.12 / 6.48 | 11.02 / 11.05 / 11.15 / 12.10 | 14.94 / 14.95 / 15.06 / 17.63 | 17.36 / 17.32 / 17.38 / 22.48 | 19.62 / 19.52 / 19.59 / 26.17 |
| 7918 | TDLC300-100-Low | 2 | -6.43 / -4.50 / -4.86 / -4.36 | 0.08 / 0.68 / 0.72 / 1.03 | 6.00 / 6.04 / 6.19 / 6.56 | 11.08 / 11.81 / 11.56 / 12.29 | 15.60 / 17.59 / 16.41 / 18.15 | 19.18 / 23.22 / 20.55 / 23.94 | 21.45 / 28.22 / 23.78 / 29.28 |

![Group 3 gain-compensated MMSE, DFT, RKHS, and perfect-channel data-EVM post-EQ SNR](figures/perfsim_group3_data_post_sinr_mmse_dft_rkhs_perfect.png)

![Group 3 MMSE, DFT, and RKHS data-EVM post-EQ SNR gaps to perfect channel by case](figures/perfsim_group3_data_post_sinr_gap_to_perfect.png)

The eight panels show estimated minus perfect data-EVM post-EQ SNR for MMSE,
DFT, and RKHS. Negative values mean the estimator has lower post-EQ SNR than
perfect channel knowledge. The MMSE curves use the table's gain-compensated
values at -6 and 0 dB; each panel uses its own y scale.

As a low-SNR gain diagnostic, the MMSE equalized data symbols were compared
with the known transmitted symbols at -6 and 0 dB. The two-frame mean
constellation-gain magnitudes, averaged over all cases and layers in each
group, are:

| Cases | -6 dB gain | 0 dB gain |
|---|---:|---:|
| 7911-7914 (1 layer) | 0.7909 | 0.9369 |
| 7915-7918 (2 layers) | 0.6582 | 0.8860 |

For each case, the MMSE value at -6 and 0 dB in the first table recomputes
`10 log10(sum(|x|²) / sum(|x_hat / g_group - x|²))` from the measured
data-RE energies and symbol cross-correlation. It is not a fixed dB offset.
The gain uses the known transmitted data and is therefore an **oracle
diagnostic**, not a receiver setting. The table and figures leave all other
SNR points and the DFT, RKHS, and perfect profiles unmodified.



#### 6.3.1 Six-PRB PUSCH allocation

Repeat the Section 6.3 command with `--pusch-allocation-prbs 6` for MMSE,
DFT, and RKHS. For perfect knowledge, use `--post-sinr-channel perfect` and
omit `--pusch-channel-estimator`. The carrier grid and BWP remain 273 PRBs.
All four graph-mode sweeps measured eight cases at seven SNRs, two frames per
point, and MCS 0. Each entry is **MMSE / DFT / RKHS / perfect** data-EVM
post-EQ SNR in dB.

| TC | Channel | L | -6 dB | 0 dB | 6 dB | 12 dB | 18 dB | 24 dB | 30 dB |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 7911 | AWGN | 1 | -1.74 / -0.48 / -0.48 / 0.02 | 5.28 / 5.69 / 5.85 / 6.02 | 11.73 / 11.69 / 11.90 / 12.02 | 17.70 / 17.70 / 17.89 / 18.02 | 23.69 / 23.62 / 23.85 / 24.02 | 29.67 / 29.39 / 29.80 / 30.02 | 35.59 / 34.45 / 35.78 / 36.02 |
| 7912 | TDLA30-10-Low | 1 | -1.85 / -0.92 / -0.89 / -0.45 | 4.96 / 5.22 / 5.39 / 5.55 | 11.32 / 11.25 / 11.41 / 11.55 | 17.26 / 17.26 / 17.34 / 17.55 | 23.24 / 23.18 / 23.20 / 23.55 | 29.21 / 28.96 / 29.11 / 29.55 | 35.12 / 34.14 / 35.05 / 35.54 |
| 7913 | TDLB100-400-Low | 1 | -2.13 / -1.23 / -1.50 / -0.55 | 4.80 / 5.03 / 4.89 / 5.45 | 11.04 / 10.96 / 10.97 / 11.43 | 16.39 / 16.38 / 16.27 / 17.34 | 20.58 / 20.55 / 20.25 / 23.02 | 23.88 / 23.83 / 23.31 / 28.13 | 27.97 / 27.80 / 26.60 / 32.52 |
| 7914 | TDLC300-100-Low | 1 | -3.47 / -2.78 / -3.49 / -2.28 | 3.03 / 3.06 / 2.76 / 3.60 | 9.17 / 9.09 / 8.88 / 9.60 | 14.65 / 14.95 / 14.46 / 15.59 | 19.81 / 20.50 / 19.65 / 21.55 | 24.78 / 25.65 / 24.72 / 27.41 | 29.18 / 30.29 / 29.34 / 32.91 |
| 7915 | AWGN | 2 | -6.06 / -4.34 / -4.33 / -3.27 | 1.06 / 1.89 / 2.07 / 2.45 | 7.69 / 7.74 / 7.99 / 8.25 | 13.56 / 13.64 / 13.76 / 14.18 | 19.53 / 19.57 / 18.91 / 20.16 | 25.51 / 25.44 / 21.81 / 26.15 | 31.48 / 30.99 / 22.91 / 32.15 |
| 7916 | TDLA30-10-Low | 2 | -6.23 / -4.53 / -4.84 / -3.78 | 0.06 / 0.73 / 0.69 / 1.22 | 5.83 / 5.84 / 5.93 / 6.33 | 11.32 / 11.40 / 11.43 / 11.94 | 17.18 / 17.23 / 16.84 / 17.82 | 23.14 / 23.10 / 20.89 / 23.79 | 29.10 / 28.84 / 22.95 / 29.77 |
| 7917 | TDLB100-400-Low | 2 | -6.39 / -4.72 / -5.51 / -4.39 | 0.04 / 0.54 / 0.13 / 0.97 | 5.86 / 5.79 / 5.62 / 6.35 | 10.76 / 10.78 / 10.57 / 11.91 | 14.79 / 14.79 / 14.23 / 17.45 | 17.29 / 17.28 / 16.14 / 22.38 | 19.56 / 19.47 / 17.05 / 26.21 |
| 7918 | TDLC300-100-Low | 2 | -6.53 / -4.57 / -5.34 / -4.11 | 0.03 / 0.23 / -0.28 / 1.13 | 6.09 / 5.90 / 5.61 / 6.74 | 11.21 / 11.54 / 11.05 / 12.58 | 15.78 / 16.93 / 15.55 / 18.49 | 19.42 / 21.55 / 18.98 / 24.32 | 21.70 / 24.86 / 20.72 / 29.73 |

![Group 3 MMSE, DFT, RKHS, and perfect post-EQ SNR with a 6-PRB PUSCH allocation](figures/perfsim_group3_post_sinr_6prb.png)

![Group 3 post-EQ SNR gap to perfect with a 6-PRB PUSCH allocation](figures/perfsim_group3_post_sinr_gap_to_perfect_6prb.png)

The MMSE entries at -6 and 0 dB use an **oracle group-gain diagnostic**, as
in the catalog-allocation table above. The one-layer gains were 0.7658 and
0.9286; the two-layer gains were 0.6379 and 0.8718. The correction uses
known transmitted symbols and is not a receiver setting. The new raw MMSE
values matched the gain diagnostic's raw values within 0.03 dB; all other
table entries are direct measurements. The MMSE, DFT, RKHS, and perfect
sweeps took 27.441 s, 27.876 s, 31.736 s, and 35.605 s, respectively.

The measured per-case energies and adjusted points used in the table and
figures are saved in
[`data/group3_6prb_mmse_gain_adjustment.json`](data/group3_6prb_mmse_gain_adjustment.json).
Here `S` is reference-symbol energy, `C` is the real cross-correlation with
equalized symbols, and `H` is equalized-symbol energy. For each layer group
and SNR, `g = sum(C)/sum(S)`; the adjusted value is
`10 log10(S / (H/g² - 2C/g + S))`. The artifact includes all 16 case/SNR
points, their raw graph values, and the four group gains. To reproduce it
from a Section 6.3 MMSE result JSON, run:

```bash
.venv/bin/python tools/measure_group3_oracle_gain.py \
  --post-sinr-json /tmp/perfsim-validation/section6_3_mmse.json \
  --output-json /tmp/perfsim-validation/section6_3_mmse_gain_adjustment.json \
  --device cuda:0
.venv/bin/python tools/plot_group3_allocation_experiment.py \
  --input-dir /tmp/perfsim-validation --output-dir /tmp/perfsim-validation/figures \
  --allocation-prbs 6 \
  --gain-adjustment-json /tmp/perfsim-validation/section6_3_mmse_gain_adjustment.json
```

The producer replays two frames per point in prepared mode to capture
equalized-symbol energies, verifies each raw result against the graph-mode
JSON within 0.03 dB, and writes the plotter's adjustment schema.

### 6.4 Highest confirmed MCS

Search the Group 3 cases over -6 to 30 dB with four GPUs. Set
`--pusch-channel-estimator` to `mmse`, `dft`, `rkhs`, or `perfect`, and use a
distinct result file for each estimator:

```bash
.venv/bin/python -m aerial_lls.test.run_perfsim \
  --test-group 3 --campaign mcs-search \
  --pusch-channel-estimator perfect \
  --mcs-snr-db=-6,0,6,12,18,24,30 \
  --workers 4 --gpu-ids 4,5,6,7 \
  --execution fast --precision fp32 --noise-backend torch \
  --backend graph --require-graph --report-backend-decisions \
  --result-json /tmp/perfsim-validation/group3-mcs-search-perfect.json
```

Qualify the selected MCS values with `run_perfsim --campaign required-mcs`.
Pass the completed search file as `--result-json`; the command reads its MCS
choices and checks that its channel profile matches
`--pusch-channel-estimator`. Write qualification results to a separate file
with `--qualification-json`. If `--result-json` is omitted, qualification uses
the stored Section 6.4 table instead. Each TC/SNR point is replayed with five
frames and requires TBER < 0.3. Where no MCS passed the search, it tests MCS 0
and requires TBER >= 0.3. It does not test MCS + 1, so the replay alone does
not prove that a selected MCS is the highest possible.

```bash
.venv/bin/python -m aerial_lls.test.run_perfsim \
  --test-group 3 --campaign required-mcs \
  --pusch-channel-estimator perfect \
  --workers 4 --gpu-ids 4,5,6,7 \
  --execution fast --precision fp32 --noise-backend torch \
  --backend graph --require-graph --report-backend-decisions \
  --result-json /tmp/perfsim-validation/group3-mcs-search-perfect.json \
  --qualification-json /tmp/perfsim-validation/group3-fixed-mcs-perfect.json
```

Each cell is `MMSE / DFT / RKHS / perfect`; `--` means that estimator found no
passing MCS at that SNR.

| TC | Channel | L | -6 dB | 0 dB | 6 dB | 12 dB | 18 dB | 24 dB | 30 dB |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 7911 | AWGN | 1 | 1 / 2 / 2 / 2 | 5 / 6 / 6 / 6 | 12 / 12 / 12 / 12 | 18 / 18 / 19 / 19 | 25 / 24 / 25 / 25 | 27 / 27 / 27 / 27 | 27 / 27 / 27 / 27 |
| 7912 | TDLA30-10-Low | 1 | 2 / 2 / 2 / 2 | 5 / 5 / 5 / 5 | 11 / 11 / 11 / 11 | 16 / 17 / 17 / 17 | 22 / 22 / 22 / 22 | 26 / 26 / 26 / 27 | 27 / 27 / 27 / 27 |
| 7913 | TDLB100-400-Low | 1 | 1 / 2 / 2 / 2 | 4 / 5 / 5 / 4 | 11 / 11 / 11 / 11 | 16 / 16 / 16 / 16 | 18 / 18 / 18 / 21 | 22 / 22 / 22 / 26 | 26 / 26 / 26 / 27 |
| 7914 | TDLC300-100-Low | 1 | 1 / 2 / 2 / 2 | 4 / 5 / 5 / 5 | 11 / 11 / 11 / 11 | 16 / 17 / 17 / 17 | 21 / 23 / 22 / 23 | 26 / 27 / 26 / 27 | 27 / 27 / 27 / 27 |
| 7915 | AWGN | 2 | 0 / 1 / 1 / 1 | 3 / 3 / 3 / 3 | 7 / 8 / 8 / 8 | 14 / 14 / 15 / 15 | 20 / 20 / 21 / 21 | 26 / 26 / 26 / 26 | 27 / 27 / 27 / 27 |
| 7916 | TDLA30-10-Low | 2 | -- / 0 / 0 / 0 | 2 / 3 / 3 / 3 | 6 / 6 / 6 / 6 | 11 / 12 / 12 / 12 | 17 / 18 / 18 / 18 | 23 / 24 / 23 / 24 | 27 / 27 / 27 / 27 |
| 7917 | TDLB100-400-Low | 2 | -- / 0 / 0 / 0 | 2 / 3 / 2 / 2 | 5 / 6 / 6 / 6 | 11 / 11 / 11 / 11 | 14 / 14 / 14 / 16 | 15 / 15 / 15 / 20 | 17 / 17 / 17 / 22 |
| 7918 | TDLC300-100-Low | 2 | -- / 0 / 0 / 1 | 2 / 3 / 3 / 3 | 6 / 7 / 6 / 7 | 11 / 12 / 12 / 12 | 16 / 18 / 17 / 18 | 20 / 23 / 21 / 24 | 22 / 26 / 24 / 27 |

![Group 3 highest confirmed MCS with MMSE, DFT, RKHS, and perfect channels](figures/perfsim_group3_mcs_mmse_dft_rkhs_perfect.png)


#### Weighted throughput for the Group-3 case mix

Assume the SNR probabilities for `[-6, 0, 6, 12, 18, 24, 30]` dB are
`[5, 10, 20, 30, 20, 10, 5]%`, independent of the case mix. Assign
TC7911-TC7914 15% each and TC7915-TC7918 10% each. These are population
weights, so the result is mean per-UE throughput, not aggregate cell capacity.

Use the selected MCS's confirmed transport-block size (TBS) from the four
qualification records. All eight resolved cases use 273 PRBs, 14 scheduled
symbols, and numerology 1 (2,000 slots/s). With one TB per slot and HARQ
disabled, scheduled rate is `TBS * 2,000 / 1e6` Mbps. A point with no MCS
passing the strict TBER `< 0.3` criterion contributes zero. The optional
delivered-rate estimate multiplies that scheduled rate by `1 - TBER`, using
the five-frame confirmation TBER for each final selected point. For either
metric, the
population mean is the sum of `case weight * SNR weight * point rate`. The DFT
columns use the search JSON's five-frame confirmation TBS and TBER; the
separate five-frame replay reproduced every DFT TBER exactly.

The per-SNR rows below are averaged over the eight weighted cases; only the
last row also applies the SNR probabilities.

| Input SNR (dB) | Scheduled: MMSE (Mbps) | Scheduled: DFT (Mbps) | Scheduled: RKHS (Mbps) | Scheduled: perfect (Mbps) | Delivered: MMSE (Mbps) | Delivered: DFT (Mbps) | Delivered: RKHS (Mbps) | Delivered: perfect (Mbps) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| -6 | 24.1 | 45.3 | 45.3 | 47.6 | 21.6 | 42.1 | 41.2 | 43.6 |
| 0 | 104.9 | 128.6 | 124.0 | 120.4 | 99.9 | 109.7 | 108.5 | 111.7 |
| 6 | 239.4 | 249.6 | 246.4 | 249.6 | 208.4 | 221.6 | 224.3 | 224.2 |
| 12 | 389.5 | 406.6 | 413.6 | 413.6 | 351.2 | 350.6 | 353.2 | 370.5 |
| 18 | 550.0 | 569.6 | 568.0 | 593.4 | 492.8 | 482.4 | 492.6 | 532.1 |
| 24 | 680.0 | 704.6 | 683.2 | 750.9 | 616.3 | 628.2 | 654.3 | 630.5 |
| 30 | 749.3 | 767.3 | 759.1 | 801.7 | 681.4 | 723.7 | 696.9 | 755.9 |
| **Weighted mean** | **391.9** | **409.8** | **407.9** | **422.3** | **352.4** | **358.0** | **362.5** | **376.6** |

DFT increases weighted scheduled throughput by 17.9 Mbps (4.6%) over MMSE
and is 1.9 Mbps (0.5%) above RKHS. RKHS increases scheduled throughput by
16.0 Mbps (4.1%) over MMSE, leaving a 14.4 Mbps (3.4%) gap to perfect
channel knowledge. Applying each selected MCS's measured TBER gives DFT a
5.6 Mbps (1.6%) delivered-rate gain over MMSE; it is 4.5 Mbps (1.2%) below
RKHS. RKHS gains 10.2 Mbps (2.9%) over MMSE and remains 14.1 Mbps (3.9%)
below perfect. At individual SNRs, delivered-rate ordering can differ from
scheduled-rate ordering because
confirmation TBER also changes. These delivered figures are short-run no-HARQ
estimates, not long-term HARQ throughput predictions; the MCS-27 ceiling
also limits measured high-SNR gain.

## 7. Group 4: 1TR AWGN PUSCH

The required campaign uses 273 PRBs for TC7950-TC7977 and 24 PRBs for
TC7978-TC7983. All 34 cases use the ten-frame, two-point acceptance rule.
Their qualified SNRs are synchronized in the MATLAB and aerial_lls
authored catalogs.

To search all 34 boundaries from their authored SNRs, run the ten-frame
Group 4 SNR search. It brackets in 1 dB steps and refines to the adjacent
0.25 dB failing and passing points; the JSON records the measured boundaries.

```bash
.venv/bin/python -m aerial_lls.test.run_perfsim \
  --test-group 4 --campaign snr-search \
  --workers 4 --gpu-ids 4,5,6,7 \
  --execution fast --precision fp32 --noise-backend torch \
  --backend graph --require-graph --report-backend-decisions \
  --output /tmp/perfsim-validation/group4_snr_search.log \
  --result-json /tmp/perfsim-validation/group4_snr_search.json
```

Pass the completed search JSON to qualification so it replays the measured
minimum passing SNR and the adjacent 0.25 dB lower point for each case.
Omit `--result-json` to qualify the authored catalog SNRs instead.

```bash
.venv/bin/python -m aerial_lls.test.run_perfsim \
  --test-group 4 --campaign required-snr \
  --workers 4 --gpu-ids 4,5,6,7 \
  --execution fast --precision fp32 --noise-backend torch \
  --backend graph --require-graph --report-backend-decisions \
  --output /tmp/perfsim-validation/group4_required.log \
  --result-json /tmp/perfsim-validation/group4_snr_search.json
```

The table below records the authored-catalog qualification results. A new
search-based replay reports its measured boundaries in the validation log;
those values can differ from this table. Every row below has a strict passing
TBER `< 0.3`, while the adjacent quarter-dB lower point has TBER `>= 0.3`.
TC7950-TC7977 use 273 PRBs; TC7978-TC7983 use 24 PRBs.

| TC | Table | MCS | PRBs | Qualified SNR (dB) | Passing TBER | Verdict |
|---:|---:|---:|---:|---:|---:|:---:|
| 7950 | 1 | 0 | 273 | -4.50 | 0.035 | PASS |
| 7951 | 1 | 1 | 273 | -2.75 | 0.020 | PASS |
| 7952 | 1 | 2 | 273 | -0.50 | 0.090 | PASS |
| 7953 | 1 | 3 | 273 | 1.50 | 0.030 | PASS |
| 7954 | 1 | 4 | 273 | 3.25 | 0.010 | PASS |
| 7955 | 1 | 5 | 273 | 5.25 | 0.030 | PASS |
| 7956 | 1 | 6 | 273 | 6.25 | 0.140 | PASS |
| 7957 | 1 | 7 | 273 | 7.25 | 0.030 | PASS |
| 7958 | 1 | 8 | 273 | 8.00 | 0.130 | PASS |
| 7959 | 1 | 9 | 273 | 9.00 | 0.045 | PASS |
| 7960 | 1 | 10 | 273 | 9.50 | 0.025 | PASS |
| 7961 | 1 | 11 | 273 | 10.75 | 0.130 | PASS |
| 7962 | 1 | 12 | 273 | 12.00 | 0.015 | PASS |
| 7963 | 1 | 13 | 273 | 13.00 | 0.015 | PASS |
| 7964 | 1 | 14 | 273 | 13.75 | 0.065 | PASS |
| 7965 | 1 | 15 | 273 | 14.50 | 0.030 | PASS |
| 7966 | 1 | 16 | 273 | 15.50 | 0.050 | PASS |
| 7967 | 1 | 17 | 273 | 16.25 | 0.205 | PASS |
| 7968 | 1 | 18 | 273 | 17.25 | 0.015 | PASS |
| 7969 | 1 | 19 | 273 | 18.25 | 0.030 | PASS |
| 7970 | 1 | 20 | 273 | 19.50 | 0.055 | PASS |
| 7971 | 1 | 21 | 273 | 20.00 | 0.075 | PASS |
| 7972 | 1 | 22 | 273 | 21.25 | 0.130 | PASS |
| 7973 | 1 | 23 | 273 | 22.25 | 0.055 | PASS |
| 7974 | 1 | 24 | 273 | 23.00 | 0.105 | PASS |
| 7975 | 1 | 25 | 273 | 24.00 | 0.005 | PASS |
| 7976 | 1 | 26 | 273 | 24.50 | 0.170 | PASS |
| 7977 | 1 | 27 | 273 | 26.75 | 0.060 | PASS |
| 7978 | 5 | 0 | 24 | -8.50 | 0.235 | PASS |
| 7979 | 5 | 1 | 24 | -7.75 | 0.150 | PASS |
| 7980 | 5 | 2 | 24 | -7.25 | 0.240 | PASS |
| 7981 | 5 | 3 | 24 | -6.50 | 0.285 | PASS |
| 7982 | 5 | 4 | 24 | -5.75 | 0.210 | PASS |
| 7983 | 5 | 5 | 24 | -5.00 | 0.280 | PASS |

![Group 4 minimum passing SNR](figures/perfsim_group4_boundaries.png)


## 8. Conclusion

All required-SNR campaigns passed: Group 1 37/37, Group 2 MMSE, DFT, and RKHS
7/7 each, Group 3 MMSE, DFT, RKHS, and perfect channel 75/75 each, and Group 4
34/34. The diagnostic reruns completed 196 Group-2 MMSE, 49 DFT, and 49 RKHS
post-SNR points. Group 2 DFT found all seven boundaries within the 10 dB search
range, and all seven passed an independent five-frame replay. Group 3 passed
all 56 MMSE, RKHS, and DFT
estimation-error checks and completed 112 post-SINR rows per estimator. All
56 MMSE, RKHS, and DFT fixed-MCS points passed, and the final perfect-channel
table was verified in the main replay. The Group-2 and Group-4 authored SNR catalogs remain
synchronized across MATLAB and aerial_lls.
