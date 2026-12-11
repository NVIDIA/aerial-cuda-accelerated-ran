---
title: Architecture
description: How application interfaces connect to channel generation and signal processing.
---

gpu3GPPChan supplies channel generation and signal-processing components to a
simulation application. The application selects a model, configures its inputs,
advances simulation time and consumes the outputs. Scheduling, traffic,
receiver algorithms and sensing detection remain in the application.

## Interfaces and execution

The C++/CUDA library implements the models. Python native bindings and
MATLAB/Octave MEX gateways expose those implementations to their runtimes.
Python also provides higher-level `FadingChannel` and `StatisticalChannel`
wrappers for configuration and array handling.

| Interface | Entry points | Typical use |
| --- | --- | --- |
| [C++ API](/api-reference/cpp) | `statisChanModel`, TDL/CDL and signal-processing classes | Integrate native channel generation and signal processing. |
| [Python API](/api-reference/python) | Native bindings, `StatisticalChannel`, `FadingChannel` | Configure and run models from Python. |
| [MATLAB and Octave API](/api-reference/matlab) | `mex_tdl_chan`, `mex_cdl_chan`, `mex_sls_chan` | Create, run, and destroy persistent channel objects. |

Build and analysis [utilities](/user-guide/utilities) and
[testing](/user-guide/testing) live at the end of User Guide. For runnable
interface examples, use [Quickstart](/tutorials/quickstart) or the
[Example Programs](/tutorials/cpp#example-programs) catalogue.

| Layer | Components | Responsibility |
| --- | --- | --- |
| Application | A simulator, a tutorial or a user program | Supply topology or signal samples, select active links, advance time and process results. |
| Interface | C++ API, Python bindings and wrappers, MATLAB/Octave MEX | Translate configuration and buffers into native model calls. Expose results to the caller. |
| Channel generation | System-level UMa/UMi/RMa, link-level TDL/CDL, selected ISAC extensions | Generate propagation state and channel responses for the selected model. |
| Signal processing | Combined fading, OFDM and Gaussian noise | Apply the selected operations to signal buffers. |
| Validation and analysis | Example programs, calibration runners and analysis tools | Exercise the APIs, export diagnostic data and compare statistics with reference curves. |

System-level communication channels support CPU and GPU execution. TDL/CDL and
the signal-processing components use the GPU. The supported ISAC path uses
the CPU system-level implementation. See [Capabilities](/capabilities) for
model coverage and execution-specific restrictions.

## Channel lifecycle

1. **Configure.** Select the scenario or delay profile, antennas, carrier,
   output mode and random seed. The system-level example reads these settings
   from YAML. Applications can also populate API configuration objects.
2. **Construct.** Allocate model state and initialize the channel. The
   system-level model prepares topology, propagation parameters and the
   random state for a drop.
3. **Run and update.** Reuse the channel across TTIs. System-level calls can
   select active cell/UE links and update state at the requested time.
   Link-level fading calls process the configured signal buffers.
4. **Consume outputs.** Retrieve CIR/CFR data or processed samples, depending
   on the interface and output mode. Example programs can export HDF5 data
   for analysis. Applications need not use file-based output.
5. **Release.** Keep retained configuration, buffers and CUDA streams valid
   until their operations complete, then release the channel. MEX gateways
   expose explicit `create`, `run` and `destroy` operations.

System-level `reset()` starts a new drop. State retained between ordinary
updates depends on the selected mobility, continuous-fading and
spatial-consistency settings. See the [system-level guide](/user-guide/system-level-channel)
for those controls and [C++ API](/api-reference/cpp#buffers-and-cuda-streams) for buffer ownership.

## Source layout

Paths below are relative to `simulators/channels/gpu3GPPChan/`.

| Path | Contents |
| --- | --- |
| `src/gpu3gppchanApi.hpp` | Public C++ system-level facade. |
| `src/sls_chan_src/` | System-level topology, propagation, fading and sensing implementations. |
| `src/tdl_chan_src/`, `src/cdl_chan_src/` | Link-level fading implementations. |
| `src/ofdm_src/`, `src/fading_chan.*`, `src/gauNoiseAdder.*` | OFDM, combined fading and Gaussian-noise processing. |
| `python/` | Native bindings and the `gpu3gppchan` Python package. |
| `matlab/` | MATLAB/Octave MEX gateways. |
| `config/`, `examples/` | Supplied configurations and executable API examples. |
| `test/`, `util/` | Regression tests, calibration and analysis tools. |

## Aerial integration

The channel library can supply channel responses or processed signals to other simulations. The caller defines the surrounding PHY or scheduling experiment. The channel library itself does not determine BLER or scheduling throughput.

### cuPHY link-level experiments

The SDK's PUSCH BLER, PUCCH performance, and PRACH performance examples link `gpu3gppchan` and construct `fadingChan`. Depending on the channel inputs and mode, the fading path can apply TDL/CDL, OFDM processing and noise before the receiver. See `cuPHY/examples/gen_pusch_bler_curve`, `gen_pucch_perf_curve`, and `prach_test` in the same SDK checkout for executable options and input-vector requirements.

### cuMAC scheduler examples

`cuMAC/examples/network.cu` constructs native TDL/CDL channels. The `multiCellMuMimoScheduler` example constructs `statisChanModel`. Several cuMAC examples link the library. The channel outputs can feed scheduling simulations, where the scheduler and test harness determine throughput and comparisons. Check the particular example's code and command-line help for current options and input/output layout.

### Link-Level Simulator (LLS)

LLS uses `gpu3gppchan.StatisticalChannel` as the GPU reference for UMa
validation and to generate UMa serving-link channels for PHY-abstraction
calibration. Its regular UMa sampling and TDL/CDL primitives use native
PyTorch implementations. The LLS receiver and measurement workflow determine
BLER and other link-level metrics. See `simulators/lls/docs/UMa.md` and
`simulators/lls/docs/phy_abstraction_workflow.md` in the ACAR checkout for
reference comparisons, optional dependencies and calibration commands.

### System-Level Simulator (SLS)

SLS provides a `gpu3gpp` backend built on `gpu3gppchan.StatisticalChannel` for
UMa and UMi channel generation. It generates channel state for each drop and
channel responses for each slot. The SLS simulation supplies scheduling,
beamforming, receiver processing and performance measurements. Its `auto`
backend prefers `gpu3gpp` and can fall back to native PyTorch for UMa. UMi
requires `gpu3gpp`. See `simulators/sls/docs/guide/channel.md` and
`simulators/sls/docs/reference/channel.md` in the ACAR checkout for backend
selection and channel interfaces.

Use [Quickstart](/tutorials/quickstart) for a first run and
[Tutorials](/tutorials/quickstart) for complete commands and expected outputs.
