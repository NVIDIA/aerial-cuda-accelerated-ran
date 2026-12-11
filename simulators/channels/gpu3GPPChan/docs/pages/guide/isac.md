# ISAC

The system-level channel supports integrated sensing and communications (ISAC) for UAV sensing. It models the channel between a sensing transmitter and receiver and the surrounding environment, following selected parts of [3GPP TR 38.901 Release 19](https://www.3gpp.org/ftp/Specs/archive/38_series/38.901/). The aerial propagation settings also refer to [TR 36.777](https://portal.3gpp.org/desktopmodules/Specifications/SpecificationDetails.aspx?specificationId=3231).

The current implementation supports a single sensing cell with a co-located transmitter and receiver, known as transmission and reception point (TRP) monostatic sensing. It supports UAV targets and runs in CPU mode. Bistatic sensing, other sensing target types, and antenna virtualization in monostatic ISAC are not supported by this implementation.

## Target and background channels

| Channel | Description |
| --- | --- |
| Target | Propagation from the sensing transmitter to the UAV target and back to the receiver, including the target's radar cross section (RCS). |
| Background | Returns from the surrounding environment, modeled using monostatic reference points. |

The model can combine target and background contributions or produce either contribution separately. Separate outputs are useful for calibration, where the target and background channel statistics are compared independently. The channel model provides propagation responses for a sensing application. Detection and other sensing processing are the application's responsibility.

## Configure ISAC

ISAC uses the same system-level YAML sections as the communication channel. Set the sensing options in `system_level`, select CPU execution in `simulation`, and configure the antenna panels and test-bench settings for the scenario. See [system-level configuration](/user-guide/system-level-channel#configuration) for the common sections.

| YAML field | Purpose |
| --- | --- |
| `system_level.isac_type` | Set to `1` for monostatic sensing. `0` disables ISAC. |
| `simulation.cpu_only_mode` | Set to `1` for ISAC execution. |
| `system_level.n_st` | Number of sensing targets. |
| `system_level.st_target_type` | Target type. Set to `0` for UAV. |
| `system_level.st_size_ind` | UAV size. `0` selects large and `1` selects small. |
| `system_level.st_distribution_option` | Horizontal and vertical target distribution options. |
| `system_level.st_height` | Minimum and maximum target height in meters. |
| `system_level.st_drop_radius` | Radius used when dropping targets. |
| `system_level.st_min_dist_from_tx_rx` | Minimum 3D distance between the target and sensing transmitter or receiver. |
| `system_level.st_vertical_velocity`, `system_level.st_horizontal_speed` | Target vertical velocity and horizontal speed range. |
| `system_level.isac_disable_background` | Set to `1` to exclude the background contribution. |
| `system_level.isac_disable_target` | Set to `1` to exclude the target contribution. |
| `system_level.isac_allocation_mode` | `0` (default) grows cluster/path storage as needed and retains capacity; `1` preallocates maximum storage. |
| `system_level.aerial_ue_fast_fading_alt` | Selects the aerial UE fast-fading alternative. |
| `system_level.aerial_ue_height_min`, `system_level.aerial_ue_height_max` | Aerial UE height limits in meters. |

For combined target and background channels, set both disable flags to `0`. For target-only results, set `isac_disable_background` to `1` and `isac_disable_target` to `0`. For background-only results, use `0` and `1`, respectively.

With `isac_type: 1`, setting `n_st: 0` generates the background channel without target reflections. Set `isac_type: 0` for communication-only behavior.

Set `isac_allocation_mode` before constructing the channel. Adaptive mode (`0`) saves
initial memory, with possible allocations after a reset or LOS/NLOS transition
and during the first compatible update that follows. Preallocated mode (`1`)
reserves both target buffers so compatible updates do not grow cluster/path
storage. Both modes retain capacity and produce identical channel results.
New-realization generation and CIR rendering still use separate scratch allocations;
this option does not change communication-only behavior or CIR/CFR output ownership.

This allocation policy covers sensing-target cluster/ray/path storage and the
shared cluster storage used by ISAC background generation. It is independent of
`simulation.internal_memory_mode`, which selects who provides CIR/CFR output
buffers. See the [C++ ISAC API](/api-reference/cpp/isac#allocation-policy) and
[Python native API](/api-reference/python/native#isac-allocation-policy) for usage.

The aerial UE is a communication user, while the UAV sensing target is the object being sensed. Configure target placement through the `st_*` fields and aerial communication users through the `aerial_ue_*` fields.

## Example configurations and calibration

The component's `simulators/channels/gpu3GPPChan/config/` folder includes these calibration inputs:

| Calibration case | Target channel | Background channel |
| --- | --- | --- |
| Phase 1 | `statistic_channel_config_isac_phase1.yaml` | `statistic_channel_config_isac_phase1_background.yaml` |
| Phase 2 | `statistic_channel_config_isac_phase2.yaml` | `statistic_channel_config_isac_phase2_background.yaml` |

The examples use a UMa-AV scenario with one sensing cell and a small UAV target. Phase 1 disables small-scale fading for large-scale calibration. Phase 2 includes fast fading. The files show the antenna, carrier, target geometry, and channel selection settings for each case.

For phase 2 calibration, target coupling loss sums individual coupled-path powers with antenna and polarization factors. Background coupling loss sums individual ray powers across reference points without polarization. Both average antenna-port pairs. The generated physical CIR combines complex path coefficients coherently. Calibration uses retained model paths before sparse-CIR capacity selection.

See the [configuration guide](/api-reference/cpp/configuration) for the YAML inputs, the [ISAC API](/api-reference/cpp/isac) and [Python native API](/api-reference/python/native) for configuration fields, and [calibration results](/calibration/methodology) for the evaluated target and background cases.
