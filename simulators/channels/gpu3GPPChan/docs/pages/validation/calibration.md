---
title: Methodology
description: Compare system-level distributions with reference CDFs and verify TDL/CDL numerical outputs.
---

Calibration compares selected UMa and ISAC channel statistics with 3GPP reference distributions using Kolmogorov–Smirnov (KS) limits. The separate [TDL/CDL verification](/calibration/tdl-cdl) compares native outputs with NumPy reconstructions and checks profiles, K-factors and repeatability. Passing these selected checks does not establish coverage of every configuration.

## Run the calibration example

Prepare the component Python environment and analysis dependencies as described
in the [Test Suite](/user-guide/testing/test-suite#prerequisites).
From the SDK root inside the Aerial container, run:

```bash
export PYTHON_BIN="$PWD/simulators/channels/gpu3GPPChan/python/.venv/bin/python"
case "$(uname -m)" in
  aarch64) GPU3GPPCHAN_PRESET=gpu3gppchan-arm ;;
  x86_64)  GPU3GPPCHAN_PRESET=gpu3gppchan-x86 ;;
  *) echo "Unsupported architecture" >&2; exit 1 ;;
esac
COMPONENT_BUILD_DIR="$PWD/build-$GPU3GPPCHAN_PRESET/simulators/channels/gpu3GPPChan"
RESULTS_DIR=$(mktemp -d "$PWD/gpu3gppchan-calibration.XXXXXXXX")
bash simulators/channels/gpu3GPPChan/test/run_cicd_calibration.sh \
  --build-dir "$COMPONENT_BUILD_DIR" --output-dir "$RESULTS_DIR"
```

The script uses the Release 19 build configured by the prerequisite setup,
builds its `sls_chan_ex` target, and configures and builds a separate Release 18
variant. It runs all six calibration legs and checks the repository KS limits.
It can take tens of minutes on a GH200. Use a GPU visible to the container.
Use the separate [TDL/CDL verification command](/calibration/tdl-cdl#reproduce)
to generate and check the link-level outputs.

## Expected output

A successful run exits with code 0. The reference run completed with
**24 PASS and 0 FAIL out of 24 comparisons**. Its final KS summary was:

```text
KS gate: 24 metrics checked, 0 failure(s), 0 warning(s)
```

Each system-level case directory under `RESULTS_DIR` contains simulation and analysis logs
and CDF figures. Compare the KS statistics against their configured limits.
Individual channel samples and timing values can vary. The UMa and ISAC pages below
include the reference tables, all 28 CDF figures, and timing/memory summaries.

| Case | Coverage | Results |
| --- | --- | --- |
| TDL / CDL | Numerical reference comparisons, profile controls and repeatability | [TDL / CDL](/calibration/tdl-cdl) |
| UMa | Phase 1 large-scale and Phase 2 large-/small-scale propagation | [UMa](/calibration/uma) |
| ISAC | Phase 1 and Phase 2 UAV target/background propagation | [ISAC](/calibration/isac) |

The UMa cases used Release 18 parameters and seeds 0–4. The ISAC cases used Release 19 parameters and seeds 0–49 separately for target and background, in CPU-only mode. UMa antenna virtualization used steering `[12.0, 0.0]` degrees. Each case page contains the regenerated KS statistics, CDFs, per-TTI timing summaries and case wall time. The four supplemental UMa phase-2 plots are separate from the KS-gated comparisons.

## Run environment

| Setting | Recorded value |
| --- | --- |
| CPU | NVIDIA Grace, 72 logical CPUs, aarch64 |
| Host memory | 573 GiB reported by the operating system |
| GPU | NVIDIA GH200 480GB. 97,871 MiB device memory reported by the driver |
| Operating system | Ubuntu 24.04.5 LTS container |
| Host NVIDIA kernel driver | 610.57.04 |
| CUDA Toolkit | 13.5.37 |
| Native builds | Release. SDK Release 19 uses SM 80/90 code, standalone Release 18 uses native architecture selection. Eight build jobs |
| Host compiler / CMake | GCC 13.3.0 / CMake 3.28.3 |
| Python | CPython 3.12.3, component `python/.venv` |
| Analysis libraries | NumPy 2.4.4, SciPy 1.18.0, Matplotlib 3.10.8, h5py 3.16.0 |
| Random seeds | UMa 0–4. ISAC 0–49 per case |
| KS limits | `test/ks_thresholds.yaml`, unchanged for this run |
| Calibration stage | Six legs PASS. 1503.650 s summed case time, excluding build/setup |

The GPU was idle before validation started. Tutorials, TDL/CDL verification and calibration ran sequentially. Calibration is a regression run rather than the isolated scaling experiment on the [Performance](/performance/results) page. The Release 19 build reused its configured SDK tree, and the runner configured and built a separate Release 18 variant. Per-case wall times include initialization, simulation, HDF5 I/O and analysis. CPU-clock and CUDA-event averages have different boundaries and must not be divided to claim a CPU/GPU speedup. Device-used memory is a whole-device snapshot rather than per-model allocation or peak memory.

## Reproduce and inspect

Follow the [Test Suite](/user-guide/testing/test-suite) to prepare the component Python environment, run the complete suite in a new results directory, and generate its PDF/HTML/Markdown/CSV/JSON report. Both parameter vintages are also built automatically by the dedicated calibration command above. Preserve the input YAMLs and KS limits with the raw logs for comparisons.

The documentation source includes `figures/calibration/recorded-run.json` with the environment, KS comparisons, timings and SHA-256 hashes of all 28 CDF figures. The [reference validation results](/performance/results#reference-results) separate this documentation validation pass from the broader regression record. The [TDL/CDL page](/calibration/tdl-cdl) records numerical checks in addition to these system-level distribution comparisons.

The launching process was interrupted (exit 143) before saving its final summary. All six per-leg logs record successful completion and the expected seeds. The KS gate was rerun against those fresh analyses and passed all 24 comparisons. Full wrapper wall time is unavailable. The six measured case times above remain available.
