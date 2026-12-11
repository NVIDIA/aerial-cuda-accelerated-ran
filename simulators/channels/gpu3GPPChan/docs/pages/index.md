---
title: gpu3GPPChan
description: CUDA-accelerated 3GPP channel models for link-level and system-level simulations.
---

**gpu3GPPChan** is a CUDA-accelerated 3GPP channel-model library for link-level and system-level wireless simulations. It runs channel generation on the GPU for applications that need link- or system-level propagation responses. The system-level channel also supports CPU execution when a GPU is not available. The gpu3GPPChan library is part of [Aerial CUDA-Accelerated RAN](https://github.com/NVIDIA/aerial-cuda-accelerated-ran) (ACAR) and provides C++/CUDA implementations, Python bindings, and MATLAB/Octave MEX interfaces.

A network simulator can call the gpu3GPPChan library through its APIs to accelerate channel generation while providing its own scheduling, traffic, receiver, and results processing. Within ACAR, cuPHY and cuMAC examples use the gpu3GPPChan library for PHY and scheduling simulations. The system-level simulator in `simulators/sls` uses it as a channel backend, and the link-level simulator in `simulators/lls` uses it in selected validation and simulation workflows.

## Get started

<div className="overview-starting-points">

<CardGroup cols={2}>
  <Card title="Install gpu3GPPChan" icon="solid download" href="/installation">
    Choose an SDK build, standalone source, Python or MEX installation.
  </Card>
  <Card title="Check model coverage" icon="solid list-check" href="/capabilities">
    Find supported 3GPP capabilities and their restrictions.
  </Card>
  <Card title="Run a first channel" icon="solid rocket" href="/tutorials/quickstart">
    Generate a small TDL channel and inspect its output.
  </Card>
  <Card title="Compare reference curves" icon="solid chart-line" href="/calibration/methodology">
    Review calibration CDFs, KS comparisons and reproduction commands.
  </Card>
</CardGroup>

</div>

## Workflows and entry points

| Goal | Where to go |
| --- | --- |
| Install and run a first channel | [Installation](/installation) and [Quickstart](/tutorials/quickstart) |
| Check 3GPP support and restrictions | [Capabilities](/capabilities) |
| Run through a particular interface | [C++, Python and MATLAB/Octave tutorials](/tutorials/quickstart) |
| Understand interfaces and data flow | [Architecture](/architecture) |
| Integrate with an application | [API Reference](/api-reference/cpp) |
| Compare distributions with references | [Calibration](/calibration/methodology) |
| Compare runtime and GPU memory scaling | [Performance](/performance/results) |

## Models and scope

gpu3GPPChan provides GPU TDL/CDL profiles A–E, CPU/GPU system-level UMa, UMi
and RMa channels, and selected CPU UAV sensing behavior. It also provides
OFDM, Gaussian-noise and combined-fading operations.

The library implements selected models from TR 38.901 with Release 18 and
Release 19 parameter sets, and selected aerial propagation models from
TR 36.777. The [coverage table](/capabilities#3gpp-coverage) identifies supported
subsets, specification applicability and implementation restrictions.

See the [Glossary](/glossary) for abbreviations used throughout this documentation.
