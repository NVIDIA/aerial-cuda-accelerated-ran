---
title: UMa
description: Phase 1 and Phase 2 calibration results for UMa.
---

Select a calibration phase to view its configuration, KS comparisons, figures
and recorded timing. See [run details](/calibration/methodology#run-environment) for the
shared environment and reproduction commands.

<Tabs>
<Tab title="Phase 1">

## Phase 1

19 sites, three sectors per site, 570 UEs, one TTI, BS antenna size `[1, 1, 10, 1, 1]`. The recorded case compares channel statistics with 3GPP reference distributions. The UMa case uses Release 18 parameters.

The tables and figures below show the reference calibration output. See [run details](/calibration/methodology#run-environment) for hardware, software and reproduction commands.

### Expected output

A successful run generates the CDF figures and a PASS for each KS comparison below. These values are from the reference run. Use the repository limits in `test/ks_thresholds.yaml` to assess a new run. A PASS means this selected regression limit was met. It does not establish exact agreement with the reference distribution.

| Case | Metric | KS statistic | Limit | Result |
| --- | --- | ---: | ---: | --- |
| UMa phase 1 | Coupling Loss | 0.0244 | 0.1164 | PASS |
| UMa phase 1 | SINR | 0.0441 | 0.1038 | PASS |
| UMa phase 1 | SIR | 0.0834 | 0.1986 | PASS |

### Calibration figures

#### Coupling loss

![Coupling loss CDF for uma-phase1](../../figures/calibration/uma-phase1-coupling-loss.png)

#### SINR

![SINR CDF for uma-phase1](../../figures/calibration/uma-phase1-sinr.png)

#### SIR

![SIR CDF for uma-phase1](../../figures/calibration/uma-phase1-sir.png)

### Recorded timing and memory

| Case | GPU mean (ms/TTI) | CPU-clock mean (ms/TTI) | Maximum device-used snapshot (MiB) | Case wall time (s) |
| --- | ---: | ---: | ---: | ---: |
| UMa phase 1 | 2.378 | 54.040 | 29453.88 | 65.700 |

These values are averages of logged per-invocation means. CPU-clock time can include debug output or HDF5 I/O. Device-used memory is a whole-GPU snapshot, including other processes, rather than a per-model allocation or measured peak. These measurements do not establish a controlled CPU/GPU speedup.

Case wall time includes simulation, startup, HDF5 I/O and analysis. It is separate from the logged per-TTI averages and is not a controlled CPU/GPU comparison.

</Tab>
<Tab title="Phase 2">

## Phase 2

19 sites, three sectors per site, 570 UEs, ten TTIs, BS antenna size `[1, 1, 8, 4, 2]`. The recorded case compares channel statistics with 3GPP reference distributions. The UMa case uses Release 18 parameters.

The tables and figures below show the reference calibration output. See [run details](/calibration/methodology#run-environment) for hardware, software and reproduction commands.

### Expected output

A successful run generates the CDF figures and a PASS for each KS comparison below. These values are from the reference run. Use the repository limits in `test/ks_thresholds.yaml` to assess a new run. A PASS means this selected regression limit was met. It does not establish exact agreement with the reference distribution.

| Case | Metric | KS statistic | Limit | Result |
| --- | --- | ---: | ---: | --- |
| UMa phase 2 | ASA | 0.0686 | 0.0969 | PASS |
| UMa phase 2 | ASD | 0.0788 | 0.0956 | PASS |
| UMa phase 2 | Coupling Loss | 0.0255 | 0.0358 | PASS |
| UMa phase 2 | DS | 0.0954 | 0.1632 | PASS |
| UMa phase 2 | SIR | 0.0655 | 0.1421 | PASS |
| UMa phase 2 | ZSA | 0.2646 | 0.4058 | PASS |
| UMa phase 2 | ZSD | 0.0369 | 0.0489 | PASS |

### Calibration figures

#### ASA

![ASA CDF for uma-phase2](../../figures/calibration/uma-phase2-asa.png)

#### ASD

![ASD CDF for uma-phase2](../../figures/calibration/uma-phase2-asd.png)

#### Coupling loss

![Coupling loss CDF for uma-phase2](../../figures/calibration/uma-phase2-coupling-loss.png)

#### Delay spread

![Delay spread CDF for uma-phase2](../../figures/calibration/uma-phase2-delay-spread.png)

#### Largest singular value (supplemental)

![Largest singular value CDF for uma-phase2](../../figures/calibration/uma-phase2-largest-singular-value.png)

#### SINR (supplemental)

![SINR CDF for uma-phase2](../../figures/calibration/uma-phase2-sinr.png)

#### SIR

![SIR CDF for uma-phase2](../../figures/calibration/uma-phase2-sir.png)

#### Smallest singular value (supplemental)

![Smallest singular value CDF for uma-phase2](../../figures/calibration/uma-phase2-smallest-singular-value.png)

#### Singular-value ratio (supplemental)

![Singular-value ratio CDF for uma-phase2](../../figures/calibration/uma-phase2-singular-value-ratio.png)

#### ZSA

![ZSA CDF for uma-phase2](../../figures/calibration/uma-phase2-zsa.png)

#### ZSD

![ZSD CDF for uma-phase2](../../figures/calibration/uma-phase2-zsd.png)

### Recorded timing and memory

| Case | GPU mean (ms/TTI) | CPU-clock mean (ms/TTI) | Maximum device-used snapshot (MiB) | Case wall time (s) |
| --- | ---: | ---: | ---: | ---: |
| UMa phase 2 | 229.342 | 250.086 | 34011.19 | 179.117 |

These values are averages of logged per-invocation means. CPU-clock time can include debug output or HDF5 I/O. Device-used memory is a whole-GPU snapshot, including other processes, rather than a per-model allocation or measured peak. These measurements do not establish a controlled CPU/GPU speedup.

Case wall time includes simulation, startup, HDF5 I/O and analysis. It is separate from the logged per-TTI averages and is not a controlled CPU/GPU comparison.

</Tab>
</Tabs>
