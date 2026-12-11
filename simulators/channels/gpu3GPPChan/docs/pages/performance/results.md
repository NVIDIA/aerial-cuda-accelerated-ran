---
title: Results
description: Recorded runtime, maximum GPU memory and reference validation results by platform.
---

The results below use the shared [methodology](/performance/methodology).

## GH200

The recorded sweep completed all 16 configurations and all 48 processes.
Each process completed ten measured TTIs after the example's untimed warm-up.
The results apply to the [methodology](/performance/methodology) on the [reference GH200 environment](/calibration/methodology#run-environment).

### Measured results

The idle baseline before each process ranged from 3 to 27 MiB. Memory was sampled every 100 ms.
Short peaks can fall between samples.

The 4- and 16-element runtime curves nearly overlap. Green solid lines with
hollow circles show 4 BS elements. Blue dashed lines with crosses show 16.
Orange dash-dot lines with triangles show 64 elements. Purple dotted lines
with squares show 128. Distinct markers keep similar values visible.

![Channel runtime versus UE count, by physical BS antenna count](../../figures/performance/runtime-scaling.png)

![Maximum GPU memory versus UE count](../../figures/performance/memory-scaling.png)

<Tabs>

<Tab title="4 BS elements">

| UEs | Active links | CUDA event (ms/TTI) | Host elapsed (ms/TTI) | Max GPU memory (MiB) |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 30 | 6.41 [6.39, 6.41] | 6.41 [6.40, 6.42] | 779 |
| 100 | 300 | 7.25 [7.25, 7.41] | 7.25 [7.25, 7.42] | 824 |
| 1,000 | 3,000 | 18.41 [18.32, 18.55] | 18.42 [18.33, 18.56] | 914 |
| 10,000 | 30,000 | 187.83 [187.65, 188.19] | 187.84 [187.66, 188.20] | 1800 |


</Tab>

<Tab title="16 BS elements">

| UEs | Active links | CUDA event (ms/TTI) | Host elapsed (ms/TTI) | Max GPU memory (MiB) |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 30 | 6.41 [6.39, 6.44] | 6.41 [6.40, 6.45] | 784 |
| 100 | 300 | 7.35 [7.17, 7.39] | 7.36 [7.18, 7.40] | 827 |
| 1,000 | 3,000 | 18.84 [18.76, 18.93] | 18.85 [18.77, 18.93] | 944 |
| 10,000 | 30,000 | 186.85 [186.35, 187.01] | 186.86 [186.36, 187.02] | 2074 |


</Tab>

<Tab title="64 BS elements">

| UEs | Active links | CUDA event (ms/TTI) | Host elapsed (ms/TTI) | Max GPU memory (MiB) |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 30 | 6.35 [6.33, 6.35] | 6.36 [6.34, 6.36] | 781 |
| 100 | 300 | 7.51 [7.48, 7.55] | 7.52 [7.49, 7.56] | 839 |
| 1,000 | 3,000 | 43.48 [43.45, 43.51] | 43.48 [43.46, 43.52] | 1045 |
| 10,000 | 30,000 | 421.64 [421.47, 421.79] | 421.65 [421.48, 421.80] | 3119 |

</Tab>

<Tab title="128 BS elements">

| UEs | Active links | CUDA event (ms/TTI) | Host elapsed (ms/TTI) | Max GPU memory (MiB) |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 30 | 6.45 [6.45, 6.64] | 6.46 [6.45, 6.65] | 787 |
| 100 | 300 | 10.81 [10.75, 10.82] | 10.82 [10.76, 10.83] | 857 |
| 1,000 | 3,000 | 63.50 [63.46, 63.55] | 63.51 [63.47, 63.56] | 1195 |
| 10,000 | 30,000 | 603.25 [603.18, 603.45] | 603.26 [603.19, 603.46] | 4534 |

</Tab>

</Tabs>

The documentation source includes `figures/performance/scaling-summary.csv`
and `figures/performance/scaling-results.json` with all per-process measurements.

These measurements establish successful execution for this selected matrix.
They do not establish maximum capacity, a CPU/GPU speedup ratio, or scaling for
other topologies, spatial-consistency settings or output modes.

### Reference results

#### Documentation validation

The tutorial, TDL/CDL, calibration and scaling stages below were freshly
executed in the Aerial container. GPU workloads ran sequentially.

| Check | Observed result | Wall time (s) |
| --- | --- | ---: |
| C++ UMa | Ten TTIs completed. Exit 0 | 0.465 |
| C++ TDL-A | Channel generation completed. Exit 0 | 0.414 |
| C++ CDL-A | Channel generation completed. Exit 0 | 0.415 |
| Python UMa | One finite-path-loss link. Exit 0 | 0.615 |
| Python TDL-A | Shape `(1, 1, 1, 14, 3276)`. Finite samples | 0.715 |
| Python CDL-A | Shape `(1, 1, 1, 14, 3276)`. Finite samples | 0.665 |
| Octave MEX UMa | 3 cells, 20 UEs, 60 links. Finite CIR/path loss. Handle released | 0.465 |
| Octave MEX TDL-A | One link, four BS/UE antennas. Finite CIR. Handle released | 0.414 |
| Octave MEX CDL-A | One link, four BS/UE antennas. Finite CIR. Handle released | 0.414 |
| Native example build | Incremental Release build. Exit 0 | 0.364 |
| Component build with MEX enabled | Incremental Release build. Exit 0 | 0.364 |
| [TDL/CDL verification](/calibration/tdl-cdl) | 40 generation cases, 109 verification checks, repeatability and 113 focused tests passed | 155.399 |
| [UMa/ISAC calibration](/calibration/methodology) | Six legs completed. Follow-up gate passed 24 KS comparisons. 28 CDFs regenerated | 1503.650 |
| [GPU scaling](/performance/results) | 16 configurations, 48 processes, ten measured TTIs each. All passed | — |

An additional instruction-by-instruction check passed the tutorial setup steps
and all nine model/interface examples in sequence, plus Quickstart, the native
help commands and optional TDL/CDL HDF5 diagnostics. Both diagnostic files
contained finite CIR and CFR coefficients. These checks used the existing
build and installed environment. Clean builds and package installation were
not repeated. MATLAB runtime execution remains unavailable. The documentation
source records these step outcomes in `figures/validation/tutorial-step-results.json`.

The language-tabbed Quickstart also passed in C++, Python and Octave. Python
TDL/CDL tutorials were rerun with unit-expected-power Gaussian inputs. Shape,
finiteness and input-power checks passed. An existing GPU process was present
for this follow-up, so its process times are execution observations rather than
isolated performance measurements. Results are recorded in
`figures/validation/quickstart-results.json`.

The calibration wall value sums the six measured case durations and excludes build/setup. The launcher was interrupted (exit 143) before its final summary. All per-leg logs completed and a fresh KS gate passed. Full wrapper wall time is unavailable.

Tutorial wall times include process startup and are not channel-latency targets.
Build trees were reused. MATLAB was unavailable. The MEX result was verified
with GNU Octave 8.4.0. The scaling matrix combines the initial 4/16-element sweep and the subsequent
64/128-element sweep. A single wrapper wall time is not reported. The scaling
page defines its separate timing and memory
boundaries. These checks do not establish a CPU/GPU speedup ratio.

#### Regression coverage

| Test | Current harness coverage |
| --- | --- |
| Calibration | UMa phase 1/2 and ISAC target/background phase 1/2, KS gates for selected metrics |
| Parameter sweep | One-parameter variants of a baseline, sanitizer where applicable, without reference-curve comparisons |
| TDL/CDL | Baseline and full D/E CIR/CFR comparisons against independent NumPy references, simplified profiles, FP32/FP16 K-factors, repeatability and focused regressions |
| Python | Python API, configuration and selected execution tests |
| Native | CPU/GPU wrap-around, Clause 7.5, OFDM timing, error handling, ISAC selection, batch timing, Linux ABI and entry-point checks |

#### Broader regression record

The following full-suite result is a separate recorded run. The complete suite
was not rerun as part of the documentation validation above. Its original
evidence is retained in `figures/calibration/regression-record.json`. Current
calibration and TDL/CDL results are linked above.

The reference full-suite run finished **FAIL** because of the sanitizer environment issue described below. Its total wall time was **3950 s (65 min 50 s)**. Its calibration stage recorded 24 PASS and 0 FAIL across 24 KS comparisons against the repository limits. These historical results validate only the code and configurations exercised in that full-suite run. They do not establish coverage of later channel-model changes. The fresh [calibration run](/calibration/methodology#run-environment) provides separate evidence for the current channel-model corrections, and [TDL/CDL verification](/calibration/tdl-cdl) covers the current profiles and K-factor controls. Further model or configuration changes require fresh validation.

| Stage | Result | Wall time (s) |
| --- | --- | ---: |
| build | PASS | 5.673 |
| calibration | PASS | 1527.858 |
| sweep | FAIL | 79.246 |
| python | PASS | 1588.852 |
| tdl/cdl | PASS | 159.507 |
| native | PASS | 588.232 |

The native build reused an existing tree. Its wall time does not represent a clean build. Stage wall times include setup, I/O and verification, and nested case/seed timings must not be added to them. Dependency preparation and follow-up validation overlapped parts of this local run, so these measurements are not an isolated performance benchmark.

| Lane | PASS | FAIL | SKIP |
| --- | ---: | ---: | ---: |
| sweep | 4 | 16 | 2 |
| python | 401 | 0 | 0 |
| tdl/cdl | 42 | 0 | 0 |
| native | 10 | 0 | 0 |

The counts above reflect report case records, including parameterized Python tests and named TDL/CDL checks. The TDL/CDL stage also reported 113 focused pytest passes in 86.87 s. Its stage total includes example generation and reference verification as well. Skips are reported separately. See the [Test Suite](/user-guide/testing/test-suite) for execution and report-generation commands.

#### Follow-up verification

The original sweep had 16 failures at `cudaStreamCreate`, with Compute Sanitizer reporting PTX JIT compilation errors under the default CUDA 13.3 user-mode driver. The same code and build were rerun using the container's CUDA 13.5 compatibility libraries (`libcuda` 620.70.06. Kernel driver still 610.57.04). The full follow-up sweep finished **PASS**: **20 passes, 2 expected RMa skips and 0 failures**, in 77.244 s. The instrumented logs report zero sanitizer errors. The initial full-suite result above remains FAIL. The follow-up is a separate verified run.

See [sanitizer setup](/user-guide/testing/test-suite#sanitizer-ptx-jit-compatibility) for the tested environment. That sweep rerun overlapped the suite's remaining CPU-only RMa case, so its wall time is a regression observation rather than an isolated performance benchmark.
