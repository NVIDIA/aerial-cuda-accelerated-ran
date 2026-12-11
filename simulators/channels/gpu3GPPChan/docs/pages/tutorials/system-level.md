# C++ tutorials

Run TDL, CDL and UMa using the native C++ examples. The commands below use
one shared standalone build inside the Aerial container.

## Setup

Start from the SDK root inside the container:

```bash
cd /opt/nvidia/cuBB/simulators/channels/gpu3GPPChan
bash tooling/build.sh --cuda-archs native
BUILD_DIR="${GPU3GPPCHAN_STANDALONE_BUILD_DIR:-build.$(uname -m)}"
```

`--cuda-archs native` builds for the visible GPU. Omit it when preparing the
build script's default portable architecture matrix. An existing build selected
by `GPU3GPPCHAN_STANDALONE_BUILD_DIR` is reused incrementally.

<Tabs>
<Tab title="TDL">

## TDL

Generate the full TDL-A profile with 30 ns delay spread, one cell, one UE,
four BS and four UE antennas:

```bash
"${BUILD_DIR}/examples/tdl_chan/tdl_chan_ex" -a -P A -S 30 -c 1 -u 1 -t 4 4 -n 1 -m 2 -l 0
```

For this executable, `-a` selects full TR 38.901 profiles instead of the default
simplified profiles. `-m 2` generates CIR, subcarrier CFR and PRB-group CFR.
`-l 0` skips transmit-signal processing, so this example demonstrates channel
response generation. One measured TTI follows the warm-up.

The program first prints the link and antenna counts, run mode, full-profile
selection, numerology, precision and GPU memory usage. Near the end, it prints
`TDL channel test done:`, followed by CUDA-event and host-clock timing summaries
for one iteration. A successful run completes these summaries and exits with
code 0. Timing and memory values vary with the build and hardware.

Add `-d` to print channel samples and save the TTI's HDF5 channel data in the
working directory.

</Tab>
<Tab title="CDL">

## CDL

Generate full CDL-A with the same delay spread and link count, using explicit
four-element BS and UE arrays:

```bash
"${BUILD_DIR}/examples/cdl_chan/cdl_chan_ex" -P A -S 30 -c 1 -u 1 -t 1 1 2 1 2 -r 1 1 2 2 1 -n 1 -m 2 -l 0
```

`-t` and `-r` specify BS and UE dimensions in `[M_g, N_g, M, N, P]` order.
Both products are four. As in the TDL command, `-m 2` requests CIR and both
CFR granularities, and `-l 0` generates responses without processing samples.

The program prints the link count, BS/UE antenna dimensions, run mode,
numerology, precision, polarization settings and GPU memory usage. Near the
end, it prints `CDL channel test done:`, followed by CUDA-event and host-clock
timing summaries for one iteration. A successful run completes these summaries
and exits with code 0. Timing and memory values vary with the build and hardware.

Add `-d` for printed channel samples and HDF5 diagnostics.

</Tab>
<Tab title="UMa">

## UMa

Generate a system-level urban macro channel using the supplied configuration:

```bash
"${BUILD_DIR}/examples/sls_chan/sls_chan_ex" config/statistic_channel_config.yaml
```

Expected output includes the following lines. Initialization details and
intermediate TTIs are omitted:

```text
  Scenario: UMa
  Sites: 1, Sectors/site: 3, UTs: 20
  Number of TTIs: 10
TTI 0: channel model run completed
...
TTI 9: channel model run completed
```

The example also prints average CUDA-event and host-clock times. All ten TTIs
must complete and the process must exit successfully. No HDF5 dump is requested.

</Tab>
</Tabs>

## Example programs

The channel commands above use three of the component's C++/CUDA examples.
The complete executable catalogue also includes signal-processing examples:

| Directory | CMake target | Purpose |
| --- | --- | --- |
| `fading_chan/` | `fading_chan_ex` | Run the GPU AWGN/TDL/CDL link-level path using an HDF5 test vector. |
| `ofdm/` | `ofdm_mod_demod` | Exercise GPU OFDM modulation/demodulation and compare round-trip or test-vector samples. |
| `tdl_chan/` | `tdl_chan_ex` | Run configurable GPU TDL time- and frequency-domain channels. |
| `cdl_chan/` | `cdl_chan_ex` | Run configurable GPU CDL channels and antenna-array layouts. |
| `gauNoiseAdder/` | `gau_noise_adder_ex` | Add GPU-generated Gaussian noise at a selected SNR. |
| `sls_chan/` | `sls_chan_ex` | Run the YAML-configured CPU or GPU system-level UMa, UMi, or RMa stochastic channel model, including CPU ISAC support. |

The native regression targets and CTest commands are described in [Unit tests](/user-guide/testing/unit-tests).

The directory names are relative to the component's `examples/` directory.
The corresponding binaries are under `$BUILD_DIR/examples/`. Some examples
require HDF5 test vectors or optionally save diagnostic HDF5 files. Generated
files are test artifacts, not source files. Use the verification runners under
`test/` for pass/fail comparisons against reference behavior.

## Verification

The setup and all three model commands were also rerun in one shell. The help
commands and optional TDL/CDL `-d` runs passed. Their HDF5 CIR/CFR datasets
contained finite values.


All three commands were verified successfully against the existing native build.
See the [reference results](/performance/results#reference-results) for recorded outcomes
and process wall times on the reference GH200 environment.

These are execution checks, not calibration or performance benchmarks. Timing
values depend on hardware and load. For numerical CIR/CFR comparisons, see
[TDL/CDL verification](/calibration/tdl-cdl). For distribution accuracy, see
[Calibration](/calibration/methodology).

Use `-h` with each executable for its options. To build the examples within the
SDK instead, use the `gpu3gppchan_examples` target described in
[Installation](/installation). See [Link-Level](/user-guide/link-level-channels),
[System-Level](/user-guide/system-level-channel) and the
[C++ API](/api-reference/cpp) for model settings and integration details.
