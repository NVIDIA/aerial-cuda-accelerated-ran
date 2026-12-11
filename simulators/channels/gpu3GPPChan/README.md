<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Channel Models

GPU-accelerated 3GPP channel models based on TR 38.901 and TR 36.777. This
directory can be built as part of Aerial SDK or as a standalone CMake project.

> **Disclaimer:** The standalone build and packaging workflow is experimental
> and provided for development use at your own risk.

It provides system-level stochastic channel models, C++ examples,
and an optional standalone `gpu3gppchan` Python package implemented with
nanobind. pyAerial consumes this package and re-exports its high-level channel
API instead of compiling a second channel-model binding.

## Numerical precision

Native TDL, CDL, system-level and ISAC reference times use double-precision
seconds, including the Python and MATLAB binding boundaries. Stored batch offsets and
Doppler/CFO time and phase calculations also use double precision through
trigonometry. Existing channel power analysis promotes complex samples before
squaring and accumulates in double precision.

Signal samples, channel coefficients, geometry and configured channel parameters
retain their existing types. This precision policy preserves the channel models,
path selection, timing formulas, normalization and random-number generation.
Python call syntax is unchanged. Native clients and Python bindings must be
rebuilt against the matching headers and libraries. HDF5 `tBatch` and runtime
`refTime` datasets use 64-bit floating-point values.

## Highlights

- Calibrated against 3GPP TR 38.901 channel-model specifications, with Release
  18 and Release 19 parameter support.
- Provides GPU-accelerated native CUDA/C++ implementations and `gpu3gppchan`
  Python bindings.
- Supports link-level TDL/CDL models and system-level UMa, UMi, and RMa models.
- Includes ISAC UAV support for the CPU system-level model.
- Includes supporting utilities such as AWGN addition and OFDM modulation and
  demodulation.
- Includes C++ sources, example applications, Python support, calibration
  runners, regression tests, and reference data.
- Exposes C++ and Python APIs, plus build tools for Aerial-container and
  standalone-host use.

## Channel models and utilities

cuPHY and cuMAC use this library for channel simulation; pyAerial consumes its
Python package.

| Component | Implementation | Example or analysis |
| --- | --- | --- |
| System-level UMa, UMi, RMa, and CPU ISAC UAV | [SLS sources](src/sls_chan_src/) | [SLS example](examples/sls_chan/README.md), YAML configuration, and H5 output |
| Tapped delay line (TDL) | [TDL sources](src/tdl_chan_src/) | [TDL example](examples/tdl_chan/) |
| Clustered delay line (CDL) | [CDL sources](src/cdl_chan_src/) | [CDL example](examples/cdl_chan/) |
| OFDM modulation and demodulation | [OFDM sources](src/ofdm_src/) | [OFDM example](examples/ofdm/) |
| AWGN and fading channels | `src/gauNoiseAdder.*` and `src/fading_chan.*` | [Noise](examples/gauNoiseAdder/) and [fading](examples/fading_chan/) examples |
| Channel statistics | [Utilities](util/README.md) | Analysis of the SLS example's H5 output |

ISAC currently supports CPU TRP-monostatic sensing of UAV targets with one
sensing cell. Target and background channels use the communication model's
element patterns, panel-local geometry, and polarization basis transforms.
Path pruning is relative to each sensing target across its scattering points;
LOS–LOS paths are retained. The existing sparse-CIR capacity is preserved:
when target delay bins exceed the space available alongside the background,
retain LOS–LOS bins and then the bins with highest summed expected path power
(including path loss, before antenna/polarization factors). Delay breaks ties.
The generator reports the omitted bin count and discarded expected power once
per drop (re-armed by `reset()`), without renormalizing retained coefficients. This capacity approximation is
separate from the per-target path-pruning threshold. Unrepresentable delay
indices or an insufficient capacity for required LOS–LOS components raise an
error.

Compatibility note: `isac_type=1` with `n_st=0` now generates the monostatic
background instead of falling back to a communication-only channel. Set
`isac_type=0` for communication-only behavior. The CPU, UAV and single-cell
restrictions also apply with zero targets; bistatic sensing (`isac_type=2`)
and GPU sensing remain unsupported. Indoor/InF sensing is outside the supported
UMa/UMi/RMa scenarios, even though internal RP parameter tables include those
entries. The virtual RP heights in supported TRP scenarios have positive Gamma
offsets and are not clamped to deployment terrain limits.

The system-level calibration covers the 6 GHz UMa and UMa-AV monostatic
sensing cases. Full monostatic coupling-loss calibration sums individual
ray/path powers and averages TX/RX port pairs. Target powers include the full
polarization matrices (Table 7.9.6.2-1); background powers are summed over the
three reference points with polarization not considered (Eq. 7.5-22 NOTE). It
requires the native `ray_power_sum_antennas` (target) and
`scalar_ray_power_sum_antennas` (background) H5 exports rather than coherent CIR
energy. Physical
CIR coefficients remain coherent, and spread metrics retain modeled path-power
weights. Calibration uses all model paths retained after the specified path
dropping, independently of sparse-CIR capacity and rounded delay bins.
See the [calibration guide](util/CALIBRATION_GUIDE.md) for
reference curves and supported workflows. Python TDL/CDL reference
implementations are available in LLS:
[`genTDL()`](../../../simulators/lls/src/aerial_lls/channel/tdl_generator.py) and
[`genCDL()`](../../../simulators/lls/src/aerial_lls/channel/cdl_legacy.py).
The component's CI verifies link-level H5 output with its own
[NumPy verifier](util/tdl_cdl_verification/verify_tdl_cdl.py).

## Link-level timing and delays

Full TDL/CDL profiles A through E are supported. D/E use the default TR 38.901
LOS/diffuse powers (first-tap K factors 13.3 dB and 22 dB respectively).
TDL uses specular Doppler `0.7 * maxDopplerShift` with a seeded initial phase
per antenna pair. CDL uses a single ray at the LOS cluster angles, polarization
matrix `diag(1, -1)`, antenna spatial phase and direction-dependent Doppler.
CDL's relative-delay model uses zero initial LOS propagation phase; no absolute
link-distance phase is modeled.

Full D/E support an optional `k_factor_db` (`kFactorDb` in native TDL/CDL
configs) per TR 38.901 §7.7.6. This is the LOS power divided by **all diffuse
power**, expressed in dB; it is distinct from the first-tap K factors above.
The unmodified tables give approximately 8.98 dB (D) and 9.27 dB (E) for this
whole-channel ratio. Setting `k_factor_db=13.3` therefore changes the default D
profile rather than reproducing its table powers.
The implementation scales diffuse powers, normalizes total power, and
renormalizes delays to preserve the requested RMS delay spread. Scaling occurs
once during initialization. `None`/`std::nullopt` retains the original tables
and outputs. The supported override range is [-100, 100] dB, an implementation
limit rather than a 3GPP restriction. A–C, simplified TDL, nonfinite values, and
values outside this range are rejected. Stored float32 profile amplitudes must
preserve the requested K-factor within 1e-4 dB; this does not guarantee that
precision for FP16 channel coefficients. Large positive K can also require
large delay buffers after delay-spread renormalization.

```python
tdl_config = TdlChannelConfig(delay_profile="D", delay_spread=100.0, k_factor_db=6.0)
cdl_config = CdlChannelConfig(delay_profile="E", delay_spread=100.0, k_factor_db=10.0)
# The statistical-channel link-level configuration exposes a writable attribute:
link_config = LinkLevelConfig(1, "D", 100.0)
link_config.k_factor_db = 6.0
```

The link-level YAML key is `link_level.k_factor_db`; omit it or set it to `null`
to retain table powers. The examples accept `tdl_chan_ex -a -P D -K 6` and
`cdl_chan_ex -P E -K 10`. H5 dumps with an override include a `kFactorDb`
dataset so the NumPy verifier can reconstruct its scaled powers and delays.

Simplified TDL profiles follow [TS 38.141-2 V18.13.0 Annex J.2.1](https://www.etsi.org/deliver/etsi_ts/138100_138199/13814102/18.13.00_60/ts_13814102v181300p.pdf):

| Profile | Selection with `use_simplified_pdp=True` | Delay taps |
|---|---|---|
| TDLA10 / TDLA30 | `delay_profile='A'`, `delay_spread=10` / `30` ns | 16 / 12 |
| TDLB100 | `delay_profile='B'` (fixed 100 ns) | 12 |
| TDLC300 | `delay_profile='C'` (fixed 300 ns) | 12 |
| TDLD10 / TDLD30 | `delay_profile='D'`, `delay_spread=10` / `30` ns | 10 |

TDLA10, TDLD10 and TDLD30 are the FR2 profiles in Tables J.2.1.2-2a, -2b and -3.
TDLD10/30 use 11 internal components: the first delay tap contains separate LOS
(-0.2 dB) and Rayleigh (-12.4 dB) contributions. Their first-tap K factor is 12.2 dB.
The initial LOS matrix follows TS 38.101-4 V18.13.0 Annex B.1 for 1/2/4/8 antennas
per end (unity for SISO); other antenna counts, including BS arrays of 16 or
more, are rejected for simplified D. The stored matrix uses the downlink
convention `[UE receive antenna][BS transmit antenna]` from Annex B.1.
`enableSwapTxRx=1` processes uplink signals with the transpose of this same
channel, without conjugation; it does not select a new matrix with UE as the
Annex B.1 transmitter. This convention should be checked when configuring a
BS uplink conformance test under TS 38.141-2.
The diffuse component uses the existing uncorrelated fading model.
Simplified E has no specified table and is rejected; use the full 38.901 profile.
For compatibility, simplified A selects A30 unless 10 ns is requested; B/C retain
their fixed delay spreads. Simplified D accepts only 10 or 30 ns.
Example: `tdl_chan_ex -P D -S 10` selects TDLD10; add `-a` for full TDL-D.

`LinkLevelConfig.use_simplified_pdp` selects fixed 38.141 TDL profiles;
its default is false, matching the high-level Python API's full 38.901 profiles.
Existing YAML/facade configurations that omitted this option previously used
a hard-coded simplified PDP; they now use the full 38.901 profile (for example,
TDL-A has 23 model paths instead of the simplified profile's 12). Set
`use_simplified_pdp: true` explicitly to retain that profile selection. The
native `tdlConfig_t` legacy default remains simplified for existing callers.
Python `n_path` is the number of sinusoids per TDL tap, not the tap count.
CDL velocity direction is `(zenith, azimuth)` in degrees, with `(90, 0)`
representing horizontal motion along +x; maximum Doppler sets speed independently.
Legacy three-element Python directions emit a `DeprecationWarning`: migrate to
explicit `(zenith, azimuth)` angles and set speed using `max_doppler_shift`.

`FadingChannel` evaluates fading at the start of each useful OFDM symbol,
including the selected cyclic prefix and slot position in its physical timing.
Native callers can supply `batchTimes` or call `setBatchTimes()` to separate
physical offsets in seconds from packed buffer lengths. Each
offset marks the first sample of its batch relative to the run reference time.
The native C++ facade's normal-CP waveform batches begin at each CP start;
`FadingChannel` packs frequency-domain samples and explicitly supplies useful
FFT-window starts. At 30 kHz both slots in a subframe have their long CP at
local symbol 0; at 15 kHz the long CPs are at symbols 0 and 7.
Time-domain CFO uses the output sample's batch after the common cyclic delay is
applied. Batch-time inputs and HDF5 timestamps use double precision.

Set `fractional_delays=True` in Python or `fractionalDelays=true` in a native
TDL/CDL configuration to preserve continuous path delays. The C++ facade and
YAML link-level configuration expose `fractional_delays`. This option defaults
to false to preserve the existing sampled-CIR representation. When enabled,
paths remain separate even if they round to the same sample. CFR generation
uses the continuous delays directly; time-domain processing uses a symmetric
33-point Lanczos interpolator with zero padding outside the input signal.
The finite filter approximates an ideal fractional delay, especially near
Nyquist and signal boundaries; frequency-domain processing does not model ICI/ISI.
HDF5 `firDelaySamples` contains the continuous path delays in samples;
`firNzIdx` is only their rounded display index in this mode. Consumers must use
the continuous metadata to reconstruct a fractional-delay CFR.
Rebuild native consumers and bindings with the matching configuration headers.

## Layout

- `tooling/` contains user-facing dependency, build, and packaging entry
  points. See [tooling](tooling/README.md).
- `CMakeLists.txt` is the component CMake entry point; standalone CMake helpers
  are under `tooling/cmake/`.
- `config/` contains system-level YAML inputs. See
  [configuration](config/README.md).
- `examples/` contains C++/CUDA example executables. See
  [examples](examples/README.md).
- `python/` contains the Python package and bindings. See
  [Python package](python/README.md).
- `src/` contains the C++/CUDA library implementation. See
  [source](src/README.md).
- `test/` contains regression orchestration, calibration runners, and gates.
  Focused native diagnostics may live beside their corresponding example; see
  [tests](test/README.md) and [examples](examples/README.md).
- `util/` contains analysis, inspection, and comparison helpers plus
  calibration reference data. See [utilities](util/README.md).

## Quick start in the Aerial container

The Aerial container supplies CUDA, MathDx, and the required system build
dependencies.

### C++ only

Build the component as part of the full Aerial SDK when it must use the SDK's
configured toolchain and dependency graph. Choose the appropriate SDK profile:

```bash
cd /opt/nvidia/cuBB
./testBenches/phase4_test_scripts/build_aerial_sdk.sh --targets gpu3gppchan_examples
```

In an SDK build configured with `ENABLE_TESTS=ON` or
`ACAR_GPU3GPPCHAN_BUILD_TESTS=ON`, build all channel examples with
`cmake --build <build-dir> --target gpu3gppchan_examples`, or select
`sls_chan_ex`, `tdl_chan_ex`, or `cdl_chan_ex` individually. Run an example
with `-h` for its usage instructions.

For a standalone gpu3gppchan library and its example executables, use the
component build script instead:

```bash
cd /opt/nvidia/cuBB/simulators/channels/gpu3GPPChan
bash tooling/build.sh
```

This creates `build.<architecture>/`; for example, the AArch64 system-level
example is `build.aarch64/examples/sls_chan/sls_chan_ex`.

Run the component CICD workflow to build and execute all five legs:
calibration, sanitizer sweep, Python package tests, TDL/CDL verification, and
native CTests:

```bash
test/run_cicd_all.sh
```

### Python development

For source development, build the C++/Python targets and install an editable
package. A venv is recommended for Python installs and tests, although the
container already provides the native build dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r tooling/requirements.txt

bash tooling/build.sh --python
python -m pip install -e python
python -c 'import gpu3gppchan; print(gpu3gppchan.__version__)'
```

`build.sh --python` validates the standalone CMake Python-binding target. The
editable install configures its own native extension, so it may also be used by
itself when C++ examples are not needed.

### Python wheel

For an end-user-style installation, build and install a wheel instead. Linux
uses `build_wheel.sh`; Windows uses `build_wheel.ps1`:

```bash
bash tooling/build_wheel.sh --clean

python3 -m venv .venv-wheel
source .venv-wheel/bin/activate
python -m pip install dist/gpu3gppchan-*.whl
python tooling/use_python_wheel.py
```

The repaired Linux wheel is in `dist/`. `use_python_wheel.py` is a
fast import and configuration smoke test.

## More documentation

The [documentation site source](docs/README.md) covers installation, models,
APIs, tutorials, calibration and performance. It also explains how to preview
the site locally.

For standalone or host builds outside the Aerial container, dependency
installation, environment detection, advanced build options, and detailed
Linux/Windows wheel instructions, see [tooling](tooling/README.md).

For the Python API, see [python](python/README.md). For calibration and CICD
execution, see [test](test/README.md) and [utilities](util/README.md).

### Native ABI compatibility

The optional K-factor controls use native ABI 4 (`libgpu3gppchan.so.4` on
Linux) because direct channel classes and configuration layouts changed.
The SONAME prevents older binaries from loading this runtime without rebuilding.
Rebuild C++ consumers when upgrading from the previous unversioned library;
this release is not a drop-in replacement for that runtime. The concrete SLS
class remains named `slsChan`; the `gpu3gppchan` namespace gives it distinct
native symbols, so an old direct-construction binary cannot invoke the new
constructor with an undersized allocation. Direct construction and
`delete` are supported. All C++ consumers must rebuild with matching headers,
library, and compatible compiler settings on every SDK update; replacing only
the shared library under an existing compiled application is unsupported.
The link-level configuration type is also versioned as
`gpu3gppchan::abi_v3::LinkLevelConfig`, with `LinkLevelConfig` retained as a
source alias. Its factory and constructor symbols therefore reject binaries
built for the previous configuration layout; rebuild those consumers too.
Python wheels bundle the matching extension and ABI-4 runtime together.

For native link-level facade calls, a null `SimConfig::tx_sig_in` requests
coefficients only. For a non-null input, set `tx_sig_in_samples` to the total
number of complex samples allocated across links and transmit antennas.
Time-domain input spans one FFT or a full normal-CP slot; frequency-domain
input packs `n_snapshot_per_slot * n_prb * 12` samples per antenna. Undersized
inputs are rejected by `run()` before signal processing, using the BS antenna
count for downlink or the UE antenna count when swapping TX/RX for uplink.

Internal SLS output growth retains old CIR/CFR buffers until all replacements
are allocated. Budget for the old plus new output footprints during growth
(nearly twice the final footprint for a small increase). Allocation failure
preserves the prior buffers and selection. To avoid growth during a simulation,
run the maximum intended active selection once before reducing the selection;
capacity is retained. External output mode (`internal_memory_mode=0`) lets the
caller control CIR/CFR allocation directly.

Explicit `utNewLoc` updates must be empty or contain one coordinate for every
UE. Partial location arrays are rejected before simulation state changes;
partial velocity arrays remain supported.

Native tests use the independent `gpu3gppchan` CTest label. In a standalone
build configured with `BUILD_TESTING=ON`, run
`ctest --test-dir <build-dir> -L gpu3gppchan --output-on-failure`.
SDK builds can use the dedicated
`gpu3gppchan-x86` / `gpu3gppchan-arm` test presets; these do not select the
cuPHY-CP test lane. These presets enable `ACAR_GPU3GPPCHAN_BUILD_TESTS` while
leaving repository-wide `ENABLE_TESTS` off, and build only the Python wheel
setup and the wrap-around and Clause 7.5 native regression executables.
