# C++ API

Use the C++ interfaces to generate channel responses, process signals, and inspect propagation state. The component provides a system-level facade, native TDL and CDL engines, and signal-processing helpers. Configuration fields and their defaults are documented in [channel configuration](/api-reference/cpp/configuration). The accepted values and required output buffers depend on the model and run mode.

## Available interfaces

| Function | Purpose | Inputs | Outputs | Notes |
| --- | --- | --- | --- | --- |
| `statisChanModel` | Construct the statistical facade. | `SimConfig`,<br />`SystemLevelConfig`,<br />`LinkLevelConfig`,<br />`ExternalConfig` pointers. Seed. Optional stream. | A system-level or link-level model. |  |
| `tdlChan` | Construct a TDL channel. | `tdlConfig_t` pointer, seed, stream. | A TDL channel object. |  |
| `cdlChan` | Construct a CDL channel. | `cdlConfig_t` pointer, seed, stream. | A CDL channel object. |  |
| `ofdmModulate` | Construct an OFDM modulator. | Carrier parameters, frequency input buffer, stream. | A modulator with time-domain output storage. |  |
| `ofdmDeModulate` | Construct an OFDM demodulator. | Carrier parameters, time input and frequency output buffers, flags, stream. | A demodulator bound to the supplied buffers. |  |
| `GauNoiseAdder` | Construct a noise adder. | Thread count, seed, stream. | A Gaussian-noise generator. |  |
| `fadingChan` | Construct a fading/noise pipeline. | Transmit and receive buffers, stream, optional mode, seed and physical-channel selection. | A fading-channel object. |  |


## Reference pages

- [Channel configuration](/api-reference/cpp/configuration)
- [Link-Level](/api-reference/cpp/link-level)
- [System-Level](/api-reference/cpp/system-level)
- [ISAC](/api-reference/cpp/isac)
- [Signal-processing APIs](/api-reference/cpp/signal-processing)

## Buffers and CUDA streams

The native channel and signal-processing interfaces use buffers to hold input
and output data. Keep retained configuration objects and caller-owned buffers
valid while the model uses them. GPU operations execute on CUDA streams, so
synchronize work across streams before passing data between components. Keep
streams and buffers valid until the operations using them have completed.

For the other language interfaces, see [Python API](/api-reference/python) and
[MATLAB / Octave API](/api-reference/matlab).
