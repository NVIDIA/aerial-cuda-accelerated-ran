---
title: ISAC
description: Phase 1 and Phase 2 calibration results for ISAC.
---

Select a calibration phase to view its configuration, KS comparisons, figures
and recorded timing. See [run details](/calibration/methodology#run-environment) for the
shared environment and reproduction commands.

<Tabs>
<Tab title="Phase 1">

## Phase 1

One site, one sector, one UE, one TTI, BS antenna size `[1, 1, 1, 1, 2]`. The recorded case compares channel statistics with 3GPP reference distributions. The ISAC case uses Release 19 parameters and evaluates UAV target and background channels separately.

The tables and figures below show the reference calibration output. See [run details](/calibration/methodology#run-environment) for hardware, software and reproduction commands.

### Expected output

A successful run generates the CDF figures and a PASS for each KS comparison below. These values are from the reference run. Use the repository limits in `test/ks_thresholds.yaml` to assess a new run. A PASS means this selected regression limit was met. It does not establish exact agreement with the reference distribution.

| Case | Metric | KS statistic | Limit | Result |
| --- | --- | ---: | ---: | --- |
| ISAC phase 1 background | Coupling Loss | 0.1281 | 0.1748 | PASS |
| ISAC phase 1 target | Coupling Loss | 0.1451 | 0.2779 | PASS |

The ISAC cases ran in CPU-only mode. The plotting utility uses the generic legend “Simulation GPU”. It does not describe the execution mode of these cases.

### Calibration figures

#### Background coupling loss

![Background coupling loss CDF for isac-phase1](../../figures/calibration/isac-phase1-background-coupling-loss.png)

#### Target coupling loss

![Target coupling loss CDF for isac-phase1](../../figures/calibration/isac-phase1-target-coupling-loss.png)

### Recorded timing and memory

| Case | GPU mean (ms/TTI) | CPU-clock mean (ms/TTI) | Maximum device-used snapshot (MiB) | Case wall time (s) |
| --- | ---: | ---: | ---: | ---: |
| Background | N/A | 1.912 | N/A | 312.173 |
| Target | N/A | 1.918 | N/A | 311.956 |

N/A indicates that GPU timing and device memory measurements do not apply to these CPU-only cases. CPU-clock values are averages of logged per-invocation means and can include debug output or HDF5 I/O.

Case wall time includes simulation, startup, HDF5 I/O and analysis. It is separate from the logged per-TTI averages and is not a controlled CPU/GPU comparison.

</Tab>
<Tab title="Phase 2">

## Phase 2

One site, one sector, one UE, ten TTIs, BS antenna size `[1, 1, 1, 1, 2]`. The recorded case compares channel statistics with 3GPP reference distributions. The ISAC case uses Release 19 parameters and evaluates UAV target and background channels separately.

The tables and figures below show the reference calibration output. See [run details](/calibration/methodology#run-environment) for hardware, software and reproduction commands.

### Expected output

A successful run generates the CDF figures and a PASS for each KS comparison below. These values are from the reference run. Use the repository limits in `test/ks_thresholds.yaml` to assess a new run. A PASS means this selected regression limit was met. It does not establish exact agreement with the reference distribution.

| Case | Metric | KS statistic | Limit | Result |
| --- | --- | ---: | ---: | --- |
| ISAC phase 2 background | ASA | 0.4048 | 0.6081 | PASS |
| ISAC phase 2 background | ASD | 0.4576 | 0.6972 | PASS |
| ISAC phase 2 background | Coupling Loss | 0.0586 | 0.1919 | PASS |
| ISAC phase 2 background | DS | 0.1397 | 0.2192 | PASS |
| ISAC phase 2 background | ZSA | 0.1820 | 0.1904 | PASS |
| ISAC phase 2 background | ZSD | 0.3273 | 0.3657 | PASS |
| ISAC phase 2 target | ASA | 0.3638 | 0.5011 | PASS |
| ISAC phase 2 target | ASD | 0.3933 | 0.5460 | PASS |
| ISAC phase 2 target | Coupling Loss | 0.1257 | 0.1622 | PASS |
| ISAC phase 2 target | DS | 0.1861 | 0.3951 | PASS |
| ISAC phase 2 target | ZSA | 0.2927 | 0.4125 | PASS |
| ISAC phase 2 target | ZSD | 0.3224 | 0.4152 | PASS |

The ISAC cases ran in CPU-only mode. The plotting utility uses the generic legend “Simulation GPU”. It does not describe the execution mode of these cases.

### Calibration figures

#### Background ASA

![Background ASA CDF for isac-phase2](../../figures/calibration/isac-phase2-background-asa.png)

#### Background ASD

![Background ASD CDF for isac-phase2](../../figures/calibration/isac-phase2-background-asd.png)

#### Background coupling loss

![Background coupling loss CDF for isac-phase2](../../figures/calibration/isac-phase2-background-coupling-loss.png)

#### Background delay spread

![Background delay spread CDF for isac-phase2](../../figures/calibration/isac-phase2-background-delay-spread.png)

#### Background ZSA

![Background ZSA CDF for isac-phase2](../../figures/calibration/isac-phase2-background-zsa.png)

#### Background ZSD

![Background ZSD CDF for isac-phase2](../../figures/calibration/isac-phase2-background-zsd.png)

#### Target ASA

![Target ASA CDF for isac-phase2](../../figures/calibration/isac-phase2-target-asa.png)

#### Target ASD

![Target ASD CDF for isac-phase2](../../figures/calibration/isac-phase2-target-asd.png)

#### Target coupling loss

![Target coupling loss CDF for isac-phase2](../../figures/calibration/isac-phase2-target-coupling-loss.png)

#### Target delay spread

![Target delay spread CDF for isac-phase2](../../figures/calibration/isac-phase2-target-delay-spread.png)

#### Target ZSA

![Target ZSA CDF for isac-phase2](../../figures/calibration/isac-phase2-target-zsa.png)

#### Target ZSD

![Target ZSD CDF for isac-phase2](../../figures/calibration/isac-phase2-target-zsd.png)

### Recorded timing and memory

| Case | GPU mean (ms/TTI) | CPU-clock mean (ms/TTI) | Maximum device-used snapshot (MiB) | Case wall time (s) |
| --- | ---: | ---: | ---: | ---: |
| Background | N/A | 8.037 | N/A | 319.637 |
| Target | N/A | 0.593 | N/A | 315.067 |

N/A indicates that GPU timing and device memory measurements do not apply to these CPU-only cases. CPU-clock values are averages of logged per-invocation means and can include debug output or HDF5 I/O.

Case wall time includes simulation, startup, HDF5 I/O and analysis. It is separate from the logged per-TTI averages and is not a controlled CPU/GPU comparison.

</Tab>
</Tabs>
