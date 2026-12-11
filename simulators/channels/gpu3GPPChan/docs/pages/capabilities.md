---
title: Capabilities
description: Supported 3GPP channel capabilities, model coverage and implementation limits.
---

gpu3GPPChan implements selected 3GPP channel-model capabilities. Coverage is
model- and mode-specific: support does not imply every procedure or optional
extension in the referenced clause is implemented or calibrated.

## 3GPP coverage

**✓ Supported** applies within the stated scope. **◐ Partial** identifies a
supported subset. **— Unsupported** identifies an unimplemented capability.
Specification applicability rules and profiles that the cited specification does
not define are not counted as implementation gaps.

| Capability | Reference | Coverage | Supported scope and restrictions |
| --- | --- | --- | --- |
| Urban macro, urban micro and rural macro | TR 38.901 §7.2 | ✓ | UMa, UMi and RMa communication models with CPU and GPU execution |
| Antenna panels and patterns | TR 38.901 §7.3 | ✓ | Configurable geometry, polarization and supported antenna patterns |
| LOS probability, path loss, shadow fading and building penetration | TR 38.901 §7.4 | ✓ | Scenario-specific propagation and configurable overrides. Low/high-loss buildings for UMa/UMi and low-loss buildings for RMa, as specified in §7.4.3.1 |
| System-level multipath coefficients | TR 38.901 §7.5 | ✓ | CIR generation with selectable CFR outputs and execution-specific restrictions |
| Spatial consistency | TR 38.901 §7.6.3 | ◐ | Spatial fields, continuous state and levels 0/1/2. Level 0 has per-link draws without spatial evolution. This is not complete coverage of all spatial-consistency procedures. |
| UE mobility and wrap-around | System-level implementation | ◐ | Built-in 1-, 7- and 19-site maps. Seam retention approximates cluster/ray continuity |
| CDL profiles A–E | TR 38.901 §7.7.1 | ✓ | GPU link-level generation with custom whole-channel K-factor support for full D/E profiles |
| TDL profiles A–E | TR 38.901 §7.7.2 | ✓ | Full profiles. Disable simplified mode for TDL-E |
| Simplified TDL profiles | TS 38.141-2 Annex J.2.1–J.2.2 | ✓ | A10/A30/B100/C300/D10/D30. D10/D30 support 1, 2, 4 or 8 antennas at each end |
| UMa distribution calibration | TR 38.901 §7.8 | ◐ | Selected phase-1/phase-2 CDFs and KS comparisons. See [Calibration](/calibration/methodology) |
| TDL/CDL numerical verification | Link-level implementation checks | ◐ | Selected native outputs are compared with NumPy reconstructions, with checks for profiles, K-factors and repeatability. See [TDL/CDL verification](/calibration/tdl-cdl). |
| UAV target/background sensing | TR 38.901 §7.9 | ◐ | Single-cell monostatic ISAC on CPU with selected target/background calibration cases |
| Aerial-user propagation | TR 36.777 Annex B | ◐ | Selected propagation behavior with fast-fading alternative 3 |
| Bistatic or GPU ISAC | ISAC implementation | — | Bistatic mode and GPU sensing execution are unavailable |
| Near-field and spatial non-stationarity | System-level implementation | — | These options are unsupported |

The simplified TDL conformance profiles in TS 38.141-2 V18.7.0, Annex
J.2.1–J.2.2, comprise A10, A30, B100, C300, D10 and D30. This profile set does
not define TDL-E. Full TDL-E is defined in TR 38.901, Table 7.7.2-5, and is
supported with `useSimplifiedPdp=false` (Python: `use_simplified_pdp=False`).
CDL uses the full A–E profiles in TR 38.901 §7.7.1, including CDL-E. The CDL
interface has no simplified-profile selector.

## Interfaces and outputs

| Interface or operation | Coverage |
| --- | --- |
| C++ / CUDA | Native channel generation, CIR/CFR buffers and signal-processing APIs |
| Python | Native bindings and high-level channel wrappers |
| MATLAB / Octave | Persistent TDL, CDL and system-level MEX gateways |
| Signal processing | OFDM modulation/demodulation, Gaussian noise and combined fading |
| Antenna virtualization | Supported for communication configurations. Monostatic ISAC does not support antenna virtualization. |

See the [User Guide](/user-guide/system-level-channel) for model behavior and
the [API Reference](/api-reference/cpp) for configuration fields and ownership rules.

## Implementation limits

See the [API reference](/api-reference/cpp) for configuration and interface details.

| Area | Constraint and basis |
| --- | --- |
| Simplified TDL-D support | This implementation supports D10 and D30, requiring a 10 ns or 30 ns delay spread and 1, 2, 4, or 8 antennas at each end. |
| System-level channel | Available outputs depend on the configuration and execution mode. CPU execution does not support full-FFT CFR generation with `run_mode: 4`. |
| ISAC | Sensing supports one cell, monostatic UAV targets, and CPU execution. Antenna virtualization is unsupported in monostatic ISAC. |
| Model applicability | Geometry outside scenario limits is permitted by default and is not calibrated. Set `allow_model_extrapolation` to `0` to enforce applicability limits. Near-field and spatial non-stationarity options are unsupported. |
| Spatial random fields | Level 0 retains per-link draws without spatial evolution. Levels 1 and 2 use spatially correlated fields. Level 1 shares one indoor layer across floors. Level 2 (default) uses an independent indoor layer per occupied floor. |
| Mobility wrap-around | External topology must satisfy the layout requirements. Cluster and ray retention across continuous seam crossings is an approximation. |
| Native interface | Rebuild consumers with matching headers, runtime, and compatible compiler settings when updating the SDK. |
| MATLAB/Octave | Call MEX gateways on the MATLAB or Octave main thread. Their handle registries are not synchronized. |

## Configuration dimensions and GPU resources

The limits below follow from configuration checks and kernel launch dimensions. They are upper bounds or launch conditions, not validated maximum simulation sizes. Available device memory, shared memory, output selection, antenna dimensions, and other settings can impose lower limits.

| Area | Limit or condition |
| --- | --- |
| Built-in system-level layout | The generated topology describes up to 19 sites. The supported built-in wrap-around layouts have 1, 7, or 19 sites. |
| Sectors per site | The system-level model accepts 1 or 3 sectors. A multi-site, single-sector deployment requires an external cell topology. |
| System-level antenna panels | Each of the five array dimensions must be positive and their product must fit in an unsigned 16-bit count, at most 65,535 elements. This is a representation limit, not a tested or guaranteed operational antenna count. |
| Antenna virtualization | The physical panel must have `M_g=N_g=1`. The number of physical elements combined into one virtual port is limited to 64. |
| System-level subcarriers | `n_prb * 12` must not exceed 65,535, giving an input bound of 5,461 PRBs. `n_prbg` must be between 1 and `n_prb`. Other configuration and resource constraints still apply. |
| Link-level batches | TDL/CDL configurations allow fewer than 65,536 batches, subject to GPU launch and memory constraints. |
| Link-level PRB groups | The kernel-dimension selection requires the number of PRB groups to be less than 1,024. Antenna scaling, block dimensions, and GPU resources impose additional constraints. |
| System-level CIR taps | Communication-channel CIR storage uses up to 24 taps per link. ISAC uses a separate effective tap capacity. |

For system-level GPU CIR generation, each physical UE antenna contributes to the per-thread shared-memory requirement. The kernel reduces its thread count and iterates over BS antennas, but rejects a configuration if one thread's UE-antenna slice exceeds the device's configured shared-memory budget. A fixed 1,024-element antenna limit therefore cannot be inferred from the CUDA thread-block limit.

The default link-level direct CFR path launches a grid with dimensions `(n_links, ue_scale * n_batches, bs_scale)`. The scale factors depend on the antenna counts and PRB-group count. These dimensions must fit the selected GPU's grid limits. For the architectures listed in the [CUDA compute-capability reference](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html), the maximum grid Y and Z dimensions are 65,535. Large antenna configurations require validation for the selected model, output mode, and GPU.
