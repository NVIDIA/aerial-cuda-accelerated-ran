---
title: TDL / CDL
description: Native channel outputs compared with NumPy reconstructions and focused profile checks.
---

The native TDL/CDL verification run passed **40 generation cases**, **109
verification checks**, the same-seed repeatability check and **113 focused
pytest tests** on the [reference GH200 environment](/calibration/methodology#run-environment).
The complete stage took **155.399 s**, including its incremental build,
example execution, HDF5 I/O and verification. This is a regression-stage wall
time rather than a channel-latency benchmark.

## What is compared

The examples export configuration, random state, channel responses and signal
buffers to HDF5. NumPy implementations reconstruct the expected response from
that configuration and random state, then compare tap layout, powers, CIRs,
requested CFRs and available processed signals. This checks numerical
implementation agreement. It does not independently test the random-number
generator or establish distribution calibration for every channel setting.

| Coverage | Cases exercised |
| --- | --- |
| Baseline TDL / CDL | Four topology/antenna/output combinations. TDL uses simplified A30, CDL uses full A. CIR-only and CIR/CFR modes. 1–2 cells, 1–2 UEs and 2×2 or 4×4 antennas. |
| Full LOS profiles | Full D/E with CIR, CFR and processed samples. Comparisons at saved TTIs 0, 2 and 3. |
| Simplified TDL | A10, D10 and D30. The D30 case uses 8×8 antennas. |
| K-factor controls | Full D/E at −10, 0 and 10 dB in FP32 and FP16. Invalid and non-finite selections must be rejected. |
| CDL customization | Profile C with per-link AOD means, ASD spreads, scale factors, ray angles and path-loss gains. |
| Repeatability | Equal-seed TDL/CDL mode-0 reruns. Exported random state and CIRs must match bit for bit. |
| Focused tests | Antenna matrices, statistical K-factors, profile and CLI boundary checks. |

## Numerical results

The tables and plot summarize **101 HDF5 numerical comparisons**. Each
file contributes the largest absolute comparison error across the available
checks. Limits are unchanged: strictly below **0.002 for FP32** and **0.015
for FP16**. The 109 verification checks also include explicit rejection and
customized-angle/path-loss checks, so that count differs from the file count.
K-factor metadata, power normalization and RMS delay spread are checked
separately from the absolute output-error statistic.

| Model | Precision | HDF5 comparisons | Largest absolute error | Limit | Result |
| --- | --- | ---: | ---: | ---: | --- |
| TDL | FP32 | 37 | 2.519890e-06 | < 0.002 | PASS |
| TDL | FP16 | 18 | 2.953896e-03 | < 0.015 | PASS |
| CDL | FP32 | 28 | 1.917929e-06 | < 0.002 | PASS |
| CDL | FP16 | 18 | 2.612101e-03 | < 0.015 | PASS |

![CDF of maximum absolute TDL/CDL comparison errors by precision](../../figures/calibration/tdl-cdl-errors.png)

These CDFs summarize a selected regression matrix of numerical errors. They are
not channel-power or delay-spread distributions. The error aggregates the
verifier's available numeric checks, rather than representing a relative error
or a single physical quantity.

The documentation source includes `figures/calibration/tdl-cdl-errors.csv`
with every per-file comparison and `figures/calibration/tdl-cdl-verification.json`
with counts, limits and the focused-test summary.

## Reproduce

Prepare the component environment and a Release 19 build using
[Installation](/installation) and the [test prerequisites](/user-guide/testing/test-suite#prerequisites).
From the SDK root inside the Aerial container:

```bash
export PYTHON_BIN="$PWD/simulators/channels/gpu3GPPChan/python/.venv/bin/python"
case "$(uname -m)" in
  aarch64) GPU3GPPCHAN_PRESET=gpu3gppchan-arm ;;
  x86_64) GPU3GPPCHAN_PRESET=gpu3gppchan-x86 ;;
  *) echo "Unsupported architecture" >&2; exit 1 ;;
esac
RESULTS_DIR=$(mktemp -d "$PWD/gpu3gppchan-link-verification.XXXXXXXX")
bash simulators/channels/gpu3GPPChan/test/run_tdl_cdl.sh \
  --build-dir "$PWD/build-$GPU3GPPCHAN_PRESET" \
  --output-dir "$RESULTS_DIR" --keep-h5
```

`--build-dir` accepts the configured SDK build root or a standalone component
build. The recorded run used a standalone Release build with native CUDA
architecture selection. The runner builds the TDL/CDL examples, generates fresh
outputs and preserves HDF5 files with `--keep-h5`. It runs the selected quick
matrix plus the LOS, simplified-profile, K-factor and focused checks above.
Baseline checks select TTI 0. Full D/E and the explicit simplified-profile cases
also compare later saved TTIs.

## Expected output

A successful run exits with code 0 and ends with:

```text
  TDL runs   : 21 total, 21 passed, 0 failed
  CDL runs   : 19 total, 19 passed, 0 failed
  Verify     : 109 total, 109 passed, 0 failed
  Repeatable : 1 total, 1 passed, 0 failed
  Focused    : 1 suite, 1 passed, 0 failed
TDL/CDL verification: PASS
```

This is an excerpt: separator lines and artifact paths are omitted. The focused
pytest summary separately reports `113 passed`. Counts describe this selected
matrix. Use the exit status and individual checks to assess a new run.
