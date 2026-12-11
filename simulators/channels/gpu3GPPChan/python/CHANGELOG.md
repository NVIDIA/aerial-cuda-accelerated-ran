<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Changelog

## 0.1.8

### Added

- Full TDL-D/E and CDL-D/E LOS profiles, plus standardized simplified
  TDLA10, TDLD10 and TDLD30 profiles. Simplified D supports 1, 2, 4 or 8
  antennas per end with the prescribed LOS matrices. Simplified E remains
  unsupported.
- Optional whole-channel LOS-to-diffuse power control for full TDL/CDL D/E:
  `k_factor_db` in Python/YAML and `kFactorDb` in native configurations,
  with CLI, MATLAB and HDF5 support. Scaling preserves total power and the
  requested RMS delay spread. Omitting the option retains the profile tables.
  A-C and simplified TDL reject custom K-factors.
- Opt-in `fractional_delays` for TDL/CDL, using continuous delays for CFR
  and normalized 33-point Lanczos interpolation for time-domain signals.
  Rounded-delay processing remains the default.
- `LinkLevelConfig.use_simplified_pdp` selects full or simplified TDL profiles,
  defaulting to `False` like the high-level Python TDL configuration. Direct
  native TDL configurations retain their simplified-profile default.
- `SystemLevelConfig.allow_model_extrapolation`: `1` (default) permits finite
  geometry outside scenario applicability limits. Setting `0` enforces those
  limits.
- Construction-time `isac_allocation_mode` in C++, Python, YAML and HDF5:
  `0` (default) grows cluster/path storage as needed and retains capacity.
  Mode `1` preallocates maximum capacity in both target-link buffers. This
  avoids allocations during compatible target-link updates, including the
  first update after a LOS/NLOS transition. New-realization generation and
  CIR rendering still use separate scratch allocations.
- Docker-based Linux wheel building for native x86_64 and aarch64 hosts
  against glibc 2.34, with pinned builder images, ABI selection and configurable
  smoke-test GPU selection.
- C++/Python/MATLAB API guides and tutorials, calibration and performance
  documentation, timing/reporting tools, and reproducible scaling benchmarks.
  Expanded regression coverage includes profile/K-factor behavior, long-run
  precision, failed-update recovery and ISAC continuity in both allocation modes.

### Fixed

- Corrected CDL velocity/antenna geometry, CP-aware TDL/CDL batch timing,
  CFO phase, packed frequency-domain batch lengths and padded final-batch
  processing. Large link indices no longer wrap at 65,535.
- Corrected system-level Doppler evolution across velocity changes and LOS
  reevaluation, with a new epoch after time rewind. Aligned UMa/UMi/RMa model
  validation, aerial alternative-3 behavior and O2I excess-delay correlation.
  Failed state updates restore clocks, selections and random state for retry.
  Failed CPU/GPU buffer growth retains previously allocated buffers.
- Corrected ISAC antenna transforms, reciprocal angles, absolute/subcluster
  delays, path pruning and bounded CIR selection. Calibration exports retain
  modeled target/background powers before sparse-CIR packing and use the
  appropriate power aggregation and antenna normalization. Zero-target
  background-only monostatic sensing is supported.
- Fixed ISAC continuous-fading discontinuities by retaining compatible target
  clusters, coupling, polarization and stochastic RCS factors. Doppler phase
  advances using the previous Doppler through each batch boundary. K-dependent
  powers are reweighted from their original reference to avoid cumulative
  drift. Cluster/ray capacity is retained across LOS/NLOS transitions.
- Corrected OFDM cyclic-prefix arithmetic and configuration validation.
  Configuration, CUDA and HDF5 failures propagate as exceptions with resource
  cleanup. Random uploads use bounded staging. Failed HDF5 writes can be
  retried without closing caller-owned files.
- Reduced GPU random-field generation memory pressure by packing retained
  fields, reusing field-bank space for FFT workspace and temporarily staging
  overlapping fields through host memory when needed. Generation stays on
  the GPU and retains the same seeded field values.
- Python test wheels now target the worker GPU by default, avoiding incompatible
  inherited binaries on Blackwell. Explicit architecture overrides remain
  available.

### Changed

- The source component moved from `testBenches/gpu3GPPChan` to
  `simulators/channels/gpu3GPPChan`. Build, example and tooling paths follow
  the new location. The Python package/import name is unchanged.
- Standalone builds accept CUDA Toolkit 13.5.x alongside 13.3.x and 13.4.x.
- Python `CdlChannelConfig.v_direction` uses `(zenith_deg, azimuth_deg)` and
  defaults to `(90, 0)`. Speed is controlled by `max_doppler_shift`. A legacy
  third tuple element is ignored with a deprecation warning.
- `SystemLevelConfig.o2i_car_penetr_loss_ind` now defaults to `1` (basic car
  penetration loss), previously `0` (disabled). Set `0` explicitly to retain
  the previous default.

### Compatibility and limitations

- The native library ABI is now 4 (`libgpu3gppchan.so.4` on Linux), and
  `LinkLevelConfig` uses the versioned `gpu3gppchan::abi_v3` layout. Rebuild
  native clients and bindings with matching headers and libraries.
- Native link-level callers supplying `SimConfig.tx_sig_in` must also set
  `tx_sig_in_samples` to the total number of complex samples. Unsupported
  near-field and non-stationarity flags are rejected rather than ignored.
- ISAC remains CPU-only, single-cell TRP monostatic sensing with UAV targets.
  Compatible continuous fading retains diffuse cluster delays and ray angles.
  Continuous spatial evolution of those quantities is not introduced. Resets,
  actual LOS/NLOS changes and independent-fading runs renew the realization.
- Corrected propagation, phase and calibration behavior can change numerical
  results relative to 0.1.7.

## 0.1.7

### Fixed

- Corrected spatial large-scale-parameter random fields to use isotropic
  `exp(-r/d_cor)` covariance and preserve variance between grid points. Indoor
  fields are independent across occupied floors at the default spatial
  consistency level, while co-sited sectors still share fields and LSP
  cross-correlation is preserved.
- Separated GPU Philox field-generation and per-link random streams, removing
  overlapping streams for seeds separated by 1000. Field identities include
  seed, drop, site, propagation category, floor, and parameter; `reset()`
  starts a new drop.
- Corrected the RMa LOS path-loss breakpoint calculation, UMi LOS zenith-spread
  height term, RMa zenith-offset conversion from radians to degrees, and RMa
  indoor zenith-parameter selection. RMa intra-cluster delay spread now uses
  the 3.91 ns fallback for its sub-cluster delays.
- Corrected O2I shadow-fading selection independently of the outdoor segment's
  LOS state, RMa indoor building-loss selection, and metallized-car penetration
  loss (20 dB mean, 5 dB standard deviation). Legacy Table 7.4.3-3 penetration
  draws are now specific to each site/UE link and shared by co-sited sectors.
- CPU weak-cluster pruning and strongest diffuse-cluster selection now use
  powers before K-factor scaling, matching the GPU path.
- Included horizontal and vertical antenna-panel offsets in CPU/GPU and sensing
  geometry. ISAC random-field lookup now maps cell endpoints to physical site
  IDs, including co-sited sectors.
- A moving UT's LOS ray now turns at the TR 38.901 eq. 7.5-25 Doppler frequency.
  The LOS phase `exp(-j2π·d3D/λ0)` is evaluated at the 3D distance of the LOS
  state draw, exposed as `LinkParams.d3d_los_phase`, instead of the distance
  after each mobility update. Using the updated distance turned the LOS ray a
  second time for the same motion, doubling its Doppler frequency.
- Failed channel construction and CRN regeneration release partially allocated
  resources. TDL/CDL channel-size products and batch counts are checked before
  overflow or narrowing can invalidate the allocation sizes.
- UMa phase-1 analysis now derives serving-cell association, coupling loss,
  SIR, and SINR from the same native deterministic CRS powers. Phase-2 analysis
  reads virtualized ports directly without applying electrical steering twice.

### Added

- `SystemLevelConfig.spatial_consistency_level`, available through C++, Python,
  YAML, and HDF5: `0` caches independent per-link draws without spatial grids;
  `1` correlates horizontal locations with one shared indoor layer; `2`
  (default) uses independent full-map grids per occupied indoor floor. Levels
  `0` and `1` offer memory-saving approximations to the full floor model.
- Configurable `crn_fft_memory_budget_gib` with a 32 GiB default. The GPU FFT
  buffer and scratch requirements are checked before allocation; retained CRN
  fields, metadata, and other channel buffers are additional to this budget.
- Independent mechanical mounting and electrical steering through C++, Python,
  and YAML, including negative and fractional angles. Python/YAML expose
  `mechanical_downtilt_deg` and `antenna_virtual_steering_deg`; explicit
  per-cell mounting orientations retain precedence.
- CPU/GPU Clause 7.5 regression examples covering model equations, random-field
  statistics, floor/seed independence, repeatability, and configuration checks.

### Changed

- Native reference-time APIs and Python/MATLAB binding boundaries now use
  double-precision seconds. Rebuild native clients and bindings together.
  HDF5 `tBatch` and `/runtimeMetadata/refTime` datasets now use F64 instead of
  F32; dataset names and units (seconds) are unchanged. Existing F32 files
  remain readable. Readers should preserve the stored type or convert to
  double (`numpy.asarray(dataset, dtype=numpy.float64)` or
  `double(h5read(...))` in MATLAB); forcing F32 discards the extra precision.
- FFT plans and generation buffers are reused within each random-field
  regeneration and released afterward, including on failure. CPU generation
  reuses FFT weights and tiled column transforms to reduce initialization time.
  Logs distinguish field payload, temporary FFT workspace, metadata, and pinned
  host staging. Spatial field generation adds a cuFFT runtime dependency.
- RMa `o2i_building_penetr_loss_ind` accepts only `0` (disabled) and `1`
  (low-loss). Mixed/high-loss settings `2` and `3` are rejected during
  construction, including configurations with only outdoor UEs.
- Communications YAML examples use zero mechanical tilt and 12-degree
  electrical downtilt. These are example settings; API users can configure
  their own mounting and steering angles.
- Windows builds select unmodified MathDx 26.06.1/cuFFTDx 1.7.3 and use compiler
  options plus a configure-time compatibility check instead of rewriting
  cuFFTDx and CUTLASS headers. The FFT kernels and Linux SDK selection are unchanged.

### Compatibility and limitations

- Seeded realizations differ from the previous random-field generator. CPU and
  GPU realizations are not required to be bit-identical.
- At spatial-consistency level `2`, each additional occupied indoor floor adds
  a full-map field bank. Floor banks are prepared from the initial indoor UE
  and sensing-point heights. Runtime updates can select prepared floors;
  using an unprepared floor requires recreating the public channel with updated
  external initialization. See the [configuration guide](../config/README.md)
  for memory estimates and the low-level setup/reset workflow.

## 0.1.6

First release under the name `gpu3gppchan`. The package was previously
published on PyPI as `cu3gppchan` (last release 0.1.4); the import name changes
from `cu3gppchan` to `gpu3gppchan`.

### Changed

- Renamed the distribution and import package from `cu3gppchan` to
  `gpu3gppchan` and the bundled native library to `libgpu3gppchan`.
- Fixed the sign of the CFR delay phase.
- The default CUDA stream is now rejected.
- Python 3.12 or newer is now required (`python_requires=">=3.12"`). Wheels are
  published for cp312-abi3 and the cp314 free-threaded build; Python 3.10 and
  3.11 are no longer supported.
- The selected Linux release wheels are tagged `manylinux_2_34` for x86_64
  and aarch64, requiring glibc 2.34 or newer. Locally built wheels may require
  a newer glibc depending on their build environment.
- The extension module declares free-threaded support (nanobind `FREE_THREADED`)
  instead of re-enabling the GIL. Bound methods and attributes use per-object
  locks. Constructors copy configurations under their source object's lock;
  nested coordinates and configuration lists return detached values. Assign
  edited nested values back to their parent to update the configuration.
- On free-threaded Python, OFDM time output and TDL/CDL receive-array getters
  return synchronized, independently owned GPU snapshots. Fetch outputs after
  `run()` and reconnect OFDM demodulators to each new snapshot. Ordinary Python
  keeps live zero-copy output views. Raw pointers and caller-owned buffers
  require caller synchronization.
- Linux wheels link a source-built, static, thread-safe HDF5 (no S3/curl
  support) and no longer bundle any third-party shared libraries. Windows
  wheels bundle a source-built, thread-safe `gpu3gppchan_hdf5.dll` because
  Windows HDF5 thread safety requires DLL lifecycle hooks. Free-threaded
  extension builds reject HDF5 providers without thread-safety support. HDF5 symbols are private
  to `libgpu3gppchan` so they cannot clash with `h5py`'s HDF5. Building a
  Linux wheel therefore needs network access to GitHub. Set
  `GPU3GPPCHAN_STATIC_HDF5=0` to use the system HDF5 instead.
- Source-built wheel dependencies use unmodified HDF5 2.2.0 on Linux and
  Windows. Removed the Windows preprocessor source patch and refreshed the
  bundled upstream license notice. System HDF5 providers remain unchanged.
- Default CUDA architectures are `80;86;89;90;100;120;121`. Turing (`75`) is no
  longer built.

### Added

- Standalone build support outside the Aerial SDK (`tooling/build.sh`).
- Antenna virtualization.
- Wrap-around support in the GPU channel model.
- CDL angle scaling.
- TDL/CDL verification utilities and MATLAB MEX examples.
- Linux manylinux wheels (x86_64 and aarch64) in addition to Windows wheels.
