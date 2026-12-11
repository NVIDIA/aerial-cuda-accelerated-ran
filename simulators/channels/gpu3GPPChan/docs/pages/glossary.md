---
title: Glossary
description: Common abbreviations used in the gpu3GPPChan documentation, in alphabetical order.
---

| Abbreviation | Meaning | Usage |
| --- | --- | --- |
| 3GPP | 3rd Generation Partnership Project | Organization that develops the specifications and technical reports referenced by the channel models. |
| ACAR | [Aerial CUDA-Accelerated RAN](https://github.com/NVIDIA/aerial-cuda-accelerated-ran) | NVIDIA software repository that includes gpu3GPPChan. |
| AoA | Angle of arrival | Azimuth arrival angle at the receiver. |
| AoD | Angle of departure | Azimuth departure angle at the transmitter. |
| API | Application programming interface | Functions and data structures used to integrate the library. |
| ASA | Azimuth spread of arrival | Angular spread of arrival directions in the azimuth plane. |
| ASD | Azimuth spread of departure | Angular spread of departure directions in the azimuth plane. |
| AWGN | Additive white Gaussian noise | Noise added to signal samples in the link-level processing path. |
| BS | Base station | Network-side transmitter or receiver. |
| CDF | Cumulative distribution function | Distribution curve used to compare model and reference results. |
| CDL | Clustered delay line | Link-level fading model with clusters, rays and antenna-array geometry. |
| CFO | Carrier frequency offset | Frequency difference applied between transmit and receive signals. |
| CFR | Channel frequency response | Channel coefficients represented over frequency. |
| CI | Continuous integration | Automated build and regression execution. The test suite can also run manually. |
| CIR | Channel impulse response | Channel coefficients represented by delay taps. |
| CP | Cyclic prefix | OFDM symbol prefix used in modulation and removed during demodulation. |
| CPU | Central processing unit | Host processor. Also executes the supported CPU channel-model path. |
| CUDA | NVIDIA parallel computing platform and programming model | Platform used by the GPU channel and signal-processing implementations. |
| dB | Decibel | Logarithmic unit for power ratios, gains and losses. |
| DL | Downlink | Transmission from the base station to the user terminal. |
| DS | Delay spread | Measure of channel delay dispersion. The profile setting is an RMS delay spread. |
| FFT | Fast Fourier transform | Transform used for frequency-domain processing. |
| FIR | Finite impulse response | Filter/tap representation used by link-level channel processing. |
| FP16 | 16-bit floating point | Half-precision numerical representation. |
| FP32 | 32-bit floating point | Single-precision numerical representation. |
| GPU | Graphics processing unit | Accelerator used for GPU channel generation and signal processing. |
| HDF5 | Hierarchical Data Format, version 5 | Format used for test vectors, channel outputs and diagnostics. |
| IFFT | Inverse fast Fourier transform | Transform used by the OFDM modulator. |
| ISAC | Integrated sensing and communications | System-level mode that includes sensing-target and background channel contributions. |
| KS | Kolmogorov–Smirnov | Statistic used by calibration gates to compare cumulative distributions. |
| LLS | Link-level simulation | Simulation of a radio link and its signal-processing behavior. |
| LOS | Line of sight | Propagation state with a direct path between transmitter and receiver. |
| LSP | Large-scale parameter | Propagation quantities such as shadow fading, delay spread and angular spreads. |
| MAC | Medium access control | Protocol layer associated with cuMAC scheduling examples. |
| MEX | MATLAB executable | Compiled gateway used by the MATLAB and Octave interfaces. |
| MIMO | Multiple input, multiple output | Transmission and reception using multiple antennas. |
| NLOS | Non-line of sight | Propagation state without a direct line-of-sight path. |
| NR | New Radio | 3GPP radio-access technology used by the 5G waveform and resource definitions. |
| O2I | Outdoor to indoor | Propagation or penetration loss for an indoor terminal served from outdoors. |
| OFDM | Orthogonal frequency-division multiplexing | Waveform representation used by the modulation and demodulation helpers. |
| PDP | Power-delay profile | Relative path powers and delays of a channel profile. |
| PHY | Physical layer | Radio signal-processing layer associated with cuPHY examples. |
| PRACH | Physical random access channel | Physical channel supported by the combined fading interface. |
| PRB | Physical resource block | Frequency resource containing 12 subcarriers in NR. |
| PRBG | Physical resource block group | Grouping used for reduced frequency-response outputs. |
| PUCCH | Physical uplink control channel | Physical channel selectable in the combined fading interface. |
| PUSCH | Physical uplink shared channel | Physical channel selectable in the combined fading interface. |
| RAN | Radio access network | Radio network connecting user equipment to the mobile network. |
| RCS | Radar cross section | Target scattering property used by sensing channels. |
| RMa | Rural macro | 3GPP rural macrocell propagation scenario. |
| RMS | Root mean square | Measure used for delay and angular spreads. |
| RNG | Random number generator | Generates random states and samples for model realizations. |
| RX | Receive / receiver | Receive direction or receiving endpoint. |
| SDK | Software development kit | Build tools, libraries and interfaces used for application development. |
| SF | Shadow fading | Large-scale variation around the path-loss model. |
| SINR | Signal-to-interference-plus-noise ratio | Desired signal power divided by interference plus noise power. |
| SIR | Signal-to-interference ratio | Desired signal power divided by interference power. |
| SLS | System-level simulation | Simulation of topology, propagation and channels across multiple links. |
| SNR | Signal-to-noise ratio | Signal power divided by noise power. |
| TDL | Tapped delay line | Link-level fading model represented by delay taps and their powers. |
| TRP | Transmission and reception point | Radio endpoint used in the monostatic sensing description. |
| TTI | Transmission time interval | Simulation execution interval referenced by the example programs. |
| TX | Transmit / transmitter | Transmit direction or transmitting endpoint. |
| UAV | Unmanned aerial vehicle | Aerial sensing-target type supported by the ISAC implementation. |
| UE | User equipment | Communication terminal in the simulated network. |
| UL | Uplink | Transmission from the user terminal to the base station. |
| UMa | Urban macro | 3GPP urban macrocell propagation scenario. |
| UMi | Urban micro | 3GPP urban microcell propagation scenario. |
| UT | User terminal | Terminal identifier used by native configuration and model interfaces. |
| ZoA | Zenith angle of arrival | Arrival angle measured from the zenith direction. |
| ZoD | Zenith angle of departure | Departure angle measured from the zenith direction. |
| ZSA | Zenith spread of arrival | Angular spread of arrival directions in the zenith dimension. |
| ZSD | Zenith spread of departure | Angular spread of departure directions in the zenith dimension. |
