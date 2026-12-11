# `runRegression` validation

Report date: 2026-10-14

## 1. Qualification status

MATLAB R2026a and aerial_lls CPU passed GenTV, compliance, and performance at all
three levels. Exact comparison found **17,220/17,220** matching final TV
artifacts and no unapproved performance differences.

| Level | Scope | MATLAB | aerial_lls CPU | Exact TV coverage | Compliance checks, MATLAB / aerial_lls | Performance coverage | Unapproved differences |
|---:|---|:---:|:---:|---:|---:|---|---:|
| 1 | Full channel coverage with compact case selectors | PASS | PASS | 16,073 / 16,073 | 2,161 / 2,163 | 345 ordinary + 8 mMIMO cases; 4 BLER curves | 0 |
| 2 | Representative 10% of compact cases | PASS | PASS | 1,053 / 1,053 | 175 / 175 | 42 ordinary + 4 mMIMO cases | 0 |
| 3 | Representative 1% of compact cases | PASS | PASS | 94 / 94 | 17 / 17 | 7 ordinary cases | 0 |

Note: the October 14 aerial_lls Level 1 compliance run included PUSCH DFT cases
7377 and 7378, which are absent from the MATLAB catalog. Both passed,
explaining the 2,161-versus-2,163 check counts. These two cases have since
been removed from the active aerial_lls GenTV and compliance catalog.

## 2. Execution and evidence

The latest logs, generated TVs, and comparison reports are under `/tmp/aerial_lls-validation-20261014`. MATLAB and aerial_lls CPU ran concurrently where possible. Both used 32 process workers. MATLAB used its default native thread setting (`ThreadsPerWorker=0`); aerial_lls used one native thread per worker, fast execution, FP64, Threefry noise, and the original backend.

| Level | MATLAB logs | aerial_lls CPU logs | Exact comparison reports |
|---:|---|---|---|
| 1 | GenTV (`matlab/level1/gentv.log`), compliance (`matlab/level1/compliance_20261014.log`), performance (`matlab/level1_performance/performance.log`) | GenTV (`lls_cpu/level1/gentv.log`), compliance (`lls_cpu/level1/compliance_outside_20261014.log`), performance (`lls_cpu/level1/performance.log`) | TVs (`level1_gentv.md`), performance (`level1_performance.md`) |
| 2 | Full run (`matlab/level2/runRegression.log`) | GenTV (`lls_cpu/level2/gentv.log`), compliance (`lls_cpu/level2/compliance_outside_20261014.log`), performance (`lls_cpu/level2/performance.log`) | TVs (`level2_gentv.md`), performance (`level2_performance.md`) |
| 3 | Full run (`matlab/level3/runRegression.log`) | Full 32-worker rerun (`lls_cpu/level3_rerun32/runRegression.log`) | TVs (`level3_rerun32_gentv.md`), performance (`level3_rerun32_performance.md`) |

The `runRegression` mode was `gentv`, `compliance`, or `performance` for
the separate Level 1 runs and aerial_lls Level 2 runs. MATLAB Level 2 and both
Level 3 runs used `all`. The aerial_lls compliance reruns ran outside the sandbox
because they launch MATLAB subprocesses. The common commands were:

```matlab
% From 5GModel/nr_matlab after startup
runRegression2(Level=<N>,Channel='all',Mode='<MODE>',Workers=32, ...
    ThreadsPerWorker=0,WorkDir='<WORKDIR>',Output='<LOG>');
```

```bash
# From simulators/lls
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 \
.venv/bin/python -m aerial_lls.test.runRegression \
  --level <N> --channel all --mode <MODE> --device cpu \
  --workers 32 --native-threads 1 --execution fast --precision fp64 \
  --noise-backend threefry --backend original \
  --workdir <WORKDIR> --output <LOG>
```

Exact TV validation checks final YAML and H5 inventory, values, shapes, and dtypes. Performance validation compares case coverage and result fields in `refPerf.txt`, `refMmimoPerf.txt`, and Level 1 `refPuschBler.txt`. Approved statistical-boundary and CB-only differences are documented in the linked reports; unrelated differences fail.

The comparisons used `aerial_lls.test.validate_runregression` with `--fidelity exact`
and `--mode gentv` or `--mode performance`. For Level 3, the candidate TV
directory was `lls_cpu/level3_rerun32/GPU_test_input`; Levels 1 and 2 used
`lls_cpu/level<N>/GPU_test_input`. The reference was the corresponding
`matlab/level<N>/GPU_test_input` directory.

## 3. Runtime summary

These observed times are from a busy host with some overlapping MATLAB and
aerial_lls commands. MATLAB stage times sum attributed channel times; aerial_lls stage
times are phase wall times. The final column sums command wall times for each
implementation and level. For split runs, it is the sum of separate commands,
not the elapsed time of the concurrent campaign.

| Level | Implementation | GenTV | Compliance | Performance | Sum of command wall times |
|---:|---|---:|---:|---:|---:|
| 1 | MATLAB | 3,447.0 s | 212.1 s | 1,568.7 s | 5,227.8 s |
| 1 | aerial_lls CPU | 1,347.2 s | 800.7 s | 1,009.5 s | 3,162.1 s |
| 2 | MATLAB | 435.3 s | 92.6 s | 516.0 s | 1,044.2 s |
| 2 | aerial_lls CPU | 256.5 s | 738.9 s | 364.6 s | 1,364.8 s |
| 3 | MATLAB | 154.6 s | 33.3 s | 72.6 s | 260.7 s |
| 3 | aerial_lls CPU | 78.3 s | 342.0 s | 35.9 s | 458.5 s |

## 4. Level 1

### 4.1 GenTV

The exact Level 1 TV report (`level1_gentv.md`) compared 426 YAML, 9,003 cuPHY H5, and 6,644 FAPI H5 artifacts per implementation: **16,073/16,073 coverage, zero mismatches**. Counts reflect the final inventory after disabled TVs were removed.

| Channel | MATLAB attributed | aerial_lls CPU stage |
|---|---:|---:|
| RUNSIM | 265.8 s | 102.6 s |
| SSB | 10.4 s | 7.7 s |
| PDCCH | 5.3 s | 4.0 s |
| PDSCH | 72.9 s | 34.9 s |
| CSI-RS | 8.6 s | 2.0 s |
| DLMIX | 1,699.2 s | 249.6 s |
| PRACH | 11.4 s | 16.8 s |
| PUCCH | 36.9 s | 14.4 s |
| PUSCH | 198.1 s | 91.1 s |
| SRS | 37.7 s | 34.4 s |
| ULMIX | 912.0 s | 607.4 s |
| BFW | 188.5 s | 170.1 s |
| **Attributed / phase wall** | **3,447.0 s** | **1,347.2 s** |

### 4.2 Compliance

The October 14 compliance reruns passed **2,161/2,161** MATLAB checks and
**2,163/2,163** aerial_lls checks. The two extra aerial_lls PUSCH checks are DFT cases
7377 and 7378, which are absent from the MATLAB catalog. Both passed.

| Channel | Checks, MATLAB / aerial_lls | MATLAB attributed | aerial_lls CPU stage |
|---|---:|---:|---:|
| SSB | 44 / 44 | 11.0 s | 86.7 s |
| PDCCH | 82 / 82 | 3.6 s | 3.8 s |
| PDSCH | 478 / 478 | 81.5 s | 430.9 s |
| CSI-RS | 77 / 77 | 3.7 s | 1.3 s |
| PRACH | 71 / 71 | 10.3 s | 11.3 s |
| PUCCH | 544 / 544 | 15.3 s | 25.5 s |
| PUSCH | 648 / 650 | 67.3 s | 204.6 s |
| SRS | 217 / 217 | 19.5 s | 35.2 s |
| **Checks / phase wall** | **2,161 / 2,163** | **212.1 s** | **800.7 s** |

### 4.3 Performance

The exact Level 1 performance report (`level1_performance.md`) passed **345 ordinary cases**, eight mMIMO cases, and four BLER curves (12 points, 2,400 TBs). Ordinary coverage was 111 PUSCH, 132 PUCCH, 48 PRACH, and 54 SRS cases. Five ordinary PUSCH differences (7801, 7802, 7805, 7806, 7978) and one mMIMO PUSCH CB-only difference (7720) were approved; there were **zero unapproved differences**.

The separate aerial_lls GPU performance run (`aerial_lls-runregression-gpu-20261014/level1-performance/runRegression.log`) passed on four workers across GPUs 2–5 using the original backend, FP64, and Threefry noise. Its command wall time was 393.3 s.

| Workload | Coverage | MATLAB attributed | aerial_lls CPU stage | aerial_lls GPU stage (4 GPUs) |
|---|---:|---:|---:|---:|
| PUSCH ordinary + BLER + mMIMO | 111 cases + 4 curves + 4 cases | 387.5 + 417.4 + 211.9 s | 649.8 s combined | 231.9 s combined |
| PUCCH ordinary | 132 cases | 150.8 s | 106.3 s | 53.3 s |
| PRACH ordinary | 48 cases | 21.3 s | 36.8 s | 3.9 s |
| SRS ordinary | 54 cases | 15.9 s | 34.7 s | 13.1 s |
| PDSCH mMIMO | 4 cases | 340.4 s | 178.6 s | 87.0 s |
| **Performance phase** | **345 ordinary + 8 mMIMO + 4 BLER curves** | **1,568.7 s attributed** | **1,009.5 s** | **392.9 s** |

## 5. Level 2

### 5.1 GenTV

The exact Level 2 TV report (`level2_gentv.md`) compared 198 YAML, 563 cuPHY H5, and 292 FAPI H5 artifacts per implementation: **1,053/1,053 coverage, zero mismatches**.

| Channel | MATLAB attributed | aerial_lls CPU stage |
|---|---:|---:|
| RUNSIM | 98.7 s | 41.7 s |
| SSB | 5.6 s | 2.8 s |
| PDCCH | 4.7 s | 1.2 s |
| PDSCH | 18.7 s | 13.5 s |
| CSI-RS | 3.3 s | 5.2 s |
| DLMIX | 18.8 s | 6.0 s |
| PRACH | 3.5 s | 2.2 s |
| PUCCH | 6.5 s | 2.8 s |
| PUSCH | 36.0 s | 41.0 s |
| SRS | 36.4 s | 23.7 s |
| ULMIX | 143.1 s | 109.7 s |
| BFW | 60.0 s | 4.4 s |
| **Attributed / phase wall** | **435.3 s** | **256.5 s** |

### 5.2 Compliance

Both October 14 runs passed **175/175** active checks. The aerial_lls compliance
run was separate from its GenTV and performance runs.

| Channel | Checks | MATLAB attributed | aerial_lls CPU stage |
|---|---:|---:|---:|
| SSB | 7 | 5.3 s | 85.9 s |
| PDCCH | 9 | 2.3 s | 2.6 s |
| PDSCH | 31 | 23.0 s | 348.6 s |
| CSI-RS | 8 | 1.2 s | 1.2 s |
| PRACH | 10 | 3.4 s | 18.6 s |
| PUCCH | 42 | 4.5 s | 8.4 s |
| PUSCH | 49 | 34.6 s | 165.2 s |
| SRS | 19 | 18.3 s | 106.8 s |
| **Checks / phase wall** | **175** | **92.6 s** | **738.9 s** |

### 5.3 Performance

The exact Level 2 performance report (`level2_performance.md`) passed 42 ordinary cases and four mMIMO PUSCH cases. Two ordinary PUSCH statistical boundary differences (7801, 7978) and one mMIMO PUSCH CB-only difference (7720) were approved; there were **zero unapproved differences**.

| Workload | Cases | MATLAB attributed | aerial_lls CPU stage |
|---|---:|---:|---:|
| PUSCH ordinary + mMIMO | 16 + 4 | 149.9 + 289.1 s | 343.5 s combined |
| PUCCH ordinary | 13 | 63.4 s | 9.6 s |
| PRACH ordinary | 4 | 5.5 s | 1.8 s |
| SRS ordinary | 9 | 8.1 s | 7.2 s |
| **Cases / phase wall** | **42 + 4 mMIMO** | **516.0 s** | **364.6 s** |

## 6. Level 3

### 6.1 GenTV

The exact Level 3 TV report (`level3_rerun32_gentv.md`) compared four YAML, 56 cuPHY H5, and 34 FAPI H5 artifacts per implementation: **94/94 coverage, zero mismatches**. The aerial_lls timings are from the successful 32-worker rerun.

| Channel | MATLAB attributed | aerial_lls CPU stage |
|---|---:|---:|
| RUNSIM | 23.6 s | 7.4 s |
| SSB | 3.7 s | 1.0 s |
| PDCCH | 1.4 s | 0.2 s |
| PDSCH | 6.2 s | 4.0 s |
| CSI-RS | 1.0 s | 0.1 s |
| DLMIX | 13.0 s | 4.3 s |
| PRACH | 1.1 s | 0.2 s |
| PUCCH | 4.0 s | 0.7 s |
| PUSCH | 8.3 s | 5.2 s |
| SRS | 12.3 s | 16.1 s |
| ULMIX | 17.1 s | 14.9 s |
| BFW | 62.9 s | 21.4 s |
| **Attributed / phase wall** | **154.6 s** | **78.3 s** |

### 6.2 Compliance

Both October 14 runs passed **17/17** active checks. RUNSIM, DLMIX, ULMIX, and BFW have no independent compliance backend.

| Channel | Checks | MATLAB attributed | aerial_lls CPU stage |
|---|---:|---:|---:|
| SSB | 1 | 1.9 s | 79.2 s |
| PDCCH | 1 | 0.8 s | 2.3 s |
| PDSCH | 3 | 10.5 s | 92.3 s |
| CSI-RS | 1 | 0.7 s | 0.3 s |
| PRACH | 1 | 1.1 s | 0.9 s |
| PUCCH | 4 | 3.2 s | 0.8 s |
| PUSCH | 4 | 10.1 s | 81.9 s |
| SRS | 2 | 5.0 s | 84.3 s |
| **Checks / phase wall** | **17** | **33.3 s** | **342.0 s** |

### 6.3 Performance

The exact Level 3 performance report (`level3_rerun32_performance.md`) passed all seven ordinary cases, with no approved or unapproved differences.

| Workload | Cases | MATLAB attributed | aerial_lls CPU stage |
|---|---:|---:|---:|
| PUSCH | 3 | 54.4 s | 21.7 s |
| PUCCH | 1 | 4.9 s | 5.5 s |
| PRACH | 2 | 6.1 s | 0.9 s |
| SRS | 1 | 7.2 s | 6.4 s |
| **Cases / phase wall** | **7** | **72.6 s** | **35.9 s** |

## 7. Conclusion

The latest MATLAB and aerial_lls CPU GenTV, compliance, and performance runs passed
at all three levels. All **17,220** final TV artifacts matched, and performance
comparison found zero unapproved differences. Level 1 aerial_lls compliance included
two additional passing DFT PUSCH cases (7377 and 7378), so its check total is
2,163 versus MATLAB's 2,161.
