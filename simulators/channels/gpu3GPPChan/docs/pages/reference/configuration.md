# Channel configuration

## Configuration fields

These tables list fields and their declarations for the current C++ defaults. Array and vector values are written as declared. Constructors that accept explicit values can override those defaults.

### `tdlConfig_t`

| Field | Type | Default | Purpose |
| --- | --- | --- | --- |
| `useSimplifiedPdp` | `bool` | `true` | true for simplified pdp in 38.141, false for 38.901 |
| `delayProfile` | `char` | `'A'` | Delay profile. The native TDL and CDL constructors accept A through E. Full TDL profiles require `useSimplifiedPdp=false`. |
| `delaySpread` | `float` | `30` | RMS delay spread in nanoseconds. |
| `maxDopplerShift` | `float` | `5` | Maximum Doppler shift in Hz. |
| `f_samp` | `float` | `4096 * 15e3 * 2` | default numerology 1, 4096 * scSpacingHz |
| `nCell` | `uint16_t` | `1` | number of cells |
| `nUe` | `uint16_t` | `1` | number of UEs |
| `nBsAnt` | `uint16_t` | `4` | number tx antennas |
| `nUeAnt` | `uint16_t` | `4` | number rx antennas |
| `fBatch` | `uint32_t` | `15e3` | update rate of quasi-static channel, will be used if batchLen is not provided |
| `numPath` | `uint16_t` | `48` | number sin waves to super impose, generate TDL CIR |
| `cfoHz` | `float` | `200.0f` | cfo in Hz |
| `delay` | `float` | `0.0f` | delay in second |
| `sigLenPerAnt` | `uint32_t` | `4096` | tx sample length per antenna per ue per cell |
| `N_sc` | `uint16_t` | `68*4*12` | number of Sc |
| `N_sc_Prbg` | `uint16_t` | `4*12` | number of Sc per Prbg |
| `scSpacingHz` | `float` | `15e3 * 2` | subcarrier spacing in Hz, default numerology 1 |
| `freqConvertType` | `uint8_t` | `1` | Select how subcarrier CFR is reduced to PRB-group CFR. |
| `scSampling` | `uint8_t` | `1` | whether to only calculate CFR for a subset of Scs, within a Prbg, only Scs for 0:scSampling:N_sc_Prbg-1 wil be calculated, only appliable when not using FFT and freqConvertType = 3 or 4 |
| `runMode` | `uint8_t` | `0` | Select time-domain and frequency-domain output generation. |
| `procSigFreq` | `uint8_t` | `0` | Select time-domain (0) or frequency-domain (1) transmit-signal processing. |
| `saveAntPairSample` | `uint8_t` | `0` | save per antenna pair data, to be used to generate genie channel when CFO presents |
| `kFactorDb` | `std::optional<float>` | `std::nullopt` | Whole-channel LOS-to-diffuse power ratio in dB for full D/E. |
| `fractionalDelays` | `bool` | `false` | Preserve continuous path delays and use waveform interpolation. |
| `batchTimes` | `std::vector<double>` | `{}` | Optional first-sample offsets in seconds relative to the run reference time. |
| `batchLen` | `std::vector<uint32_t>` | `{}` | each elements represents length of samples for a new CIR. If set, will sepersede fBatch |
| `txSigIn` | `void *` | `nullptr` | GPU address of the transmit signal buffer. |

### `cdlConfig_t`

| Field | Type | Default | Purpose |
| --- | --- | --- | --- |
| `delayProfile` | `char` | `'A'` | Delay profile. CDL supports profiles A through E. |
| `delaySpread` | `float` | `30` | RMS delay spread in nanoseconds. |
| `maxDopplerShift` | `float` | `10` | Maximum Doppler shift in Hz. |
| `f_samp` | `float` | `4096 * 15e3 * 2` | default numerology 1, 4096 * scSpacingHz |
| `nCell` | `uint16_t` | `1` | number of cells |
| `nUe` | `uint16_t` | `1` | number of UEs |
| `bsAntSize` | `std::vector<uint16_t>` | `{1,1,1,2,2}` | \{M_g,N_g,M,N,P\} 3GPP TR 38.901 Section 7.3 |
| `bsAntSpacing` | `std::vector<float>` | `{1.0f, 1.0f, 0.5f, 0.5f}` | [d_g_h, d_g_v, d_h, d_v] in wavelengths |
| `bsAntPolarAngles` | `std::vector<float>` | `{45.0,-45.0}` | BS antenna polarization angles |
| `bsAntPattern` | `uint8_t` | `1` | 0: isotropic, 1: 38.901 |
| `ueAntSize` | `std::vector<uint16_t>` | `{1,1,2,2,1}` | \{M_g,N_g,M,N,P\} 3GPP TR 38.901 Section 7.3 |
| `ueAntSpacing` | `std::vector<float>` | `{1.0f, 1.0f, 0.5f, 0.5f}` | [d_g_h, d_g_v, d_h, d_v] in wavelengths |
| `ueAntPolarAngles` | `std::vector<float>` | `{0.0, 90.0}` | UE antenna polarization angles |
| `ueAntPattern` | `uint8_t` | `0` | 0: isotropic, 1: 38.901 |
| `vDirection` | `std::vector<float>` | `{90, 0}` | UE travel direction as `[zenith, azimuth]` in degrees. `[90, 0]` is horizontal along +x. |
| `desiredAodDeg` | `std::vector<float>` | `{}` | Optional per-link desired AoD center in degrees. |
| `desiredAoaDeg` | `std::vector<float>` | `{}` | Optional per-link desired AoA center in degrees. |
| `desiredZodDeg` | `std::vector<float>` | `{}` | Optional per-link desired ZoD center in degrees. |
| `desiredZoaDeg` | `std::vector<float>` | `{}` | Optional per-link desired ZoA center in degrees. |
| `desiredAsdDeg` | `std::vector<float>` | `{}` | Optional per-link desired RMS AoD spread in degrees. |
| `desiredAsaDeg` | `std::vector<float>` | `{}` | Optional per-link desired RMS AoA spread in degrees. |
| `desiredZsdDeg` | `std::vector<float>` | `{}` | Optional per-link desired RMS ZoD spread in degrees. |
| `desiredZsaDeg` | `std::vector<float>` | `{}` | Optional per-link desired RMS ZoA spread in degrees. |
| `externalPathlossDb` | `std::vector<float>` | `{}` | Optional per-link attenuation in dB. |
| `fBatch` | `uint32_t` | `15e3` | update rate of quasi-static channel, will be used if batchLen is not provided |
| `numRay` | `uint16_t` | `20` | fixed 20 ray offsets from 3GPP TR 38.901 Table 7.5-3 |
| `cfoHz` | `float` | `200.0f` | cfo in Hz |
| `delay` | `float` | `0.0f` | delay in second |
| `sigLenPerAnt` | `uint32_t` | `4096` | tx sample length per antenna per ue per cell |
| `N_sc` | `uint16_t` | `68*4*12` | number of Sc |
| `N_sc_Prbg` | `uint16_t` | `4*12` | number of Sc per Prbg |
| `scSpacingHz` | `float` | `15e3 * 2` | subcarrier spacing in Hz, default numerology 1 |
| `freqConvertType` | `uint8_t` | `1` | Select how subcarrier CFR is reduced to PRB-group CFR. |
| `scSampling` | `uint8_t` | `1` | whether to only calculate CFR for a subset of Scs, within a Prbg, only Scs for 0:scSampling:N_sc_Prbg-1 wil be calculated, only appliable when not using FFT and freqConvertType = 3 or 4 |
| `runMode` | `uint8_t` | `0` | Select time-domain and frequency-domain output generation. |
| `procSigFreq` | `uint8_t` | `0` | Select time-domain (0) or frequency-domain (1) transmit-signal processing. |
| `saveAntPairSample` | `uint8_t` | `0` | save per antenna pair data, to be used to generate genie channel when CFO presents |
| `kFactorDb` | `std::optional<float>` | `std::nullopt` | Whole-channel LOS-to-diffuse power ratio in dB for full D/E. |
| `fractionalDelays` | `bool` | `false` | Preserve continuous path delays and use waveform interpolation. |
| `batchTimes` | `std::vector<double>` | `{}` | Optional first-sample offsets in seconds relative to the run reference time. |
| `batchLen` | `std::vector<uint32_t>` | `{}` | each elements represents lenghth of samples for a new CIR. If set, will sepercede fbatch |
| `txSigIn` | `void *` | `nullptr` | GPU address of the transmit signal buffer. |

### `SystemLevelConfig`

| Field | Type | Default | Purpose |
| --- | --- | --- | --- |
| `scenario` | `Scenario` | `Scenario::UMa` | Propagation scenario. |
| `isd` | `float` | `-1.0f` | Inter-site distance in meters. A value of -1 selects the scenario default. |
| `n_site` | `uint32_t` | `1` | Number of sites |
| `n_sector_per_site` | `uint8_t` | `3` | Sectors per site |
| `n_ut` | `uint32_t` | `100` | Total number of UTs |
| `n_ut_drop_cells` | `uint32_t` | `0` | Number of configured drop cells, 0 means all cells [0, n_site * n_sector_per_site) |
| `ut_drop_cells[kMaxUtDropCells]` | `uint32_t` | `{0}` | Allowed UE drop cell IDs |
| `ut_drop_option` | `uint8_t` | `0` | 0: randomly across whole region, 1: same number of UTs per site, 2: same number of UTs per sector |
| `ut_cell_2d_dist[2]` | `float` | `{-1.0f, -1.0f}` | UT-to-serving-cell 2D distance range [min, max] in meters, [-1, -1] means default model behavior |
| `isac_type` | `uint8_t` | `{0}` | `0`: communication only. `1`: monostatic sensing. Bistatic mode is unsupported. |
| `n_st` | `uint32_t` | `0` | Number of sensing targets. With monostatic sensing, zero targets still generates the background channel. |
| `st_horizontal_speed[2]` | `float` | `{8.33f, 8.33f}` | Horizontal speed range [min, max] in m/s for ISAC sensing targets |
| `st_vertical_velocity` | `float` | `0.0f` | Vertical velocity in m/s (vz component) |
| `st_distribution_option[2]` | `uint8_t` | `{0, 0}` | Distribution option for STs: [horizontal, vertical] |
| `st_height[2]` | `float` | `{100.0f, 100.0f}` | ST height range [min, max] for vertical Option B per TR 38.901 Table 7.9.1-1 |
| `st_drop_radius` | `float` | `-1.0f` | Override ST drop radius in meters, &lt;= 0 uses default cell radius (ISD/sqrt(3)) |
| `st_override_k_db` | `float` | `std::numeric_limits<float>::quiet_NaN()` | LOS K-factor override (dB) for aerial ST links, NaN disables override |
| `st_minimum_distance` | `float` | `0.0f` | Minimum distance between STs in meters |
| `st_size_ind` | `uint8_t` | `{0}` | UAV size option: 0 = large, 1 = small |
| `st_min_dist_from_tx_rx` | `float` | `{MIN_ST_DIST_FROM_TX_RX_METERS}` | Minimum ST-to-STX/SRX 3D distance (m) |
| `st_target_type` | `SensingTargetType` | `SensingTargetType::UAV` | Default target type for auto-generated STs |
| `st_rcs_model` | `uint8_t` | `{1}` | Non-UAV RCS model selector. UAV model is derived |
| `optional_pl_ind` | `uint8_t` | `0` | 0: standard pathloss, 1: optional pathloss |
| `path_drop_threshold_db` | `float` | `40.0f` | Path power drop threshold (dB) for ISAC ray/path pruning |
| `isac_disable_background` | `uint8_t` | `0` | 0: combine target with background, 1: target CIR only (for calibration) |
| `isac_disable_target` | `uint8_t` | `0` | 0: include target CIR, 1: background CIR only (for calibration) |
| `isac_allocation_mode` | `uint8_t` | `0` | ISAC cluster/path storage: 0=grow as needed and retain capacity, 1=preallocate maximum; set before channel construction |
| `o2i_building_penetr_loss_ind` | `uint8_t` | `1` | 0: none, 1: low-loss, 2: 50% low-loss/50% high-loss, 3: high-loss (Table 7.4.3-2), 4: legacy Table 7.4.3-3, &lt; 6 GHz only |
| `o2i_car_penetr_loss_ind` | `uint8_t` | `1` | RMa vehicle penetration loss: 0: none, 1: basic, 2: mixed, 3: metallized. |
| `enable_near_field_effect` | `uint8_t` | `0` | Reserved. Only `0` is accepted. |
| `enable_non_stationarity` | `uint8_t` | `0` | Reserved. Only `0` is accepted. |
| `force_los_prob[2]` | `float` | `{-1, -1}` | LOS probabilities in `[indoor, outdoor]` order. `-1` selects model defaults. |
| `force_ut_speed[2]` | `float` | `{-1, -1}` | `[indoor, outdoor]` speed overrides in km/h. `-1` selects scenario defaults. |
| `allow_model_extrapolation` | `uint8_t` | `1` | Allow finite geometry outside scenario applicability when `1`. Set to `0` to enforce applicability limits. |
| `force_indoor_ratio` | `float` | `-1` | Force indoor ratio |
| `disable_pl_shadowing` | `uint8_t` | `0` | 0: calculate, 1: disable |
| `disable_small_scale_fading` | `uint8_t` | `0` | 0: calculate, 1: disable |
| `enable_per_tti_lsp` | `uint8_t` | `1` | 0: disable, 1: update PL/O2I/shadowing, 2: update all |
| `enable_propagation_delay` | `uint8_t` | `1` | 0: disable propagation delay in CIR generation, 1: enable propagation delay in CIR generation. Propagation delay is link-specific, distance / speed of light |
| `enable_ue_mobility_wraparound` | `uint8_t` | `0` | 0: disable wrap-around, 1: enable wrap-around (only for 1, 7, or 19 sites) |
| `enable_st_mobility_wraparound` | `uint8_t` | `0` | Enable wrap-around for sensing targets on supported site layouts. |
| `spatial_consistency_level` | `uint8_t` | `2` | 0: cached independent links, 1: spatial/shared floors, 2: spatial/independent floors. |
| `aerial_ue_ratio` | `float` | `0.0f` | Ratio of aerial UEs to terrestrial UEs (default: 0.0 = no aerial UEs) |
| `aerial_ue_height_min` | `float` | `1.5f` | Minimum aerial UE height in meters (default: 1.5m per TR 36.777) |
| `aerial_ue_height_max` | `float` | `300.0f` | Maximum aerial UE height in meters (default: 300m per TR 36.777) |
| `aerial_ue_indoor_ratio` | `float` | `0.0f` | Indoor aerial UE ratio. Only `0` is supported. |
| `aerial_ue_fast_fading_alt` | `uint8_t` | `3` | Only alternative 3 (B.1.3) is currently supported |
| `crn_fft_memory_budget_gib` | `uint16_t` | `32` | GPU FFT working-storage budget in GiB, [1, 65535], excludes retained CRN fields. |

### `LinkLevelConfig`

`LinkLevelConfig` configures the TDL or CDL path of `statisChanModel` when `SimConfig.link_sim_ind` is `1`. The facade maps these fields into its native channel configuration. Its current link-level path uses one cell and one UE. For multi-cell or multi-UE TDL/CDL simulations, use the [native TDL and CDL APIs](/api-reference/cpp/link-level).

When `link_sim_ind` is `0`, the system-level channel does not use these fields. Some interfaces still accept a `LinkLevelConfig` object as a constructor argument.

| Field | Type | Default | Purpose |
| --- | --- | --- | --- |
| `fast_fading_type` | `int` | `0` | Set to `1` for TDL or `2` for CDL in the facade's link-level mode. The default value `0` is rejected in that mode. |
| `delay_profile` | `char` | `'A'` | TDL or CDL profile, A through E. |
| `delay_spread` | `float` | `30.0f` | RMS delay spread in nanoseconds. |
| `velocity[3]` | `float` | `{0, 0, 0}` | Cartesian velocity `[vx, vy, vz]` in m/s. |
| `use_simplified_pdp` | `bool` | `false` | Select the simplified TDL power-delay profile when true. |
| `fractional_delays` | `bool` | `false` | Preserve continuous path delays when true. |
| `k_factor_db` | `std::optional<float>` | `std::nullopt` | Whole-channel LOS-to-diffuse power ratio in dB for full D/E. |
| `num_ray` | `int` | `20` | Number of rays or paths used by the link-level configuration. |
| `cfo_hz` | `float` | `200.0f` | carrier frequency offset in Hz |
| `delay` | `float` | `0.0f` | delay in seconds |

### `SimConfig`

| Field | Type | Default | Purpose |
| --- | --- | --- | --- |
| `link_sim_ind` | `int` | `0` | Link simulation indicator |
| `center_freq_hz` | `float` | `3e9f` | Center frequency |
| `bandwidth_hz` | `float` | `100e6f` | Bandwidth |
| `sc_spacing_hz` | `float` | `15e3f * 2` | Subcarrier spacing |
| `fft_size` | `int` | `4096` | FFT size |
| `n_prb` | `int` | `273` | Number of PRBs |
| `n_prbg` | `int` | `137` | Number of PRBGs |
| `n_snapshot_per_slot` | `int` | `1` | Channel realizations per slot |
| `run_mode` | `int` | `0` | 0: CIR only, 1: CIR+CFR on PRBG, 2: CIR+CFR on PRB/Sc |
| `internal_memory_mode` | `int` | `0` | Select external or internal CIR and CFR storage. |
| `freq_convert_type` | `int` | `1` | Frequency conversion type |
| `sc_sampling` | `int` | `1` | Subcarrier sampling |
| `tx_sig_in` | `float *` | `nullptr` | Input signal for link-level transmission. A null pointer requests coefficients only. |
| `tx_sig_in_samples` | `std::size_t` | `0` | Total complex input samples across links and transmit antennas. Required when `tx_sig_in` is non-null. |
| `proc_sig_freq` | `int` | `0` | Signal processing frequency indicator |
| `optional_cfr_dim` | `int` | `0` | Optional CFR dimension: 0: [nActiveUtForThisCell, n_snapshot_per_slot, nUtAnt, nBsAnt, nPrbg / nSc], 1: [nActiveUtForThisCell, n_snapshot_per_slot, nPrbg / nSc, nUtAnt, nBsAnt] |
| `cpu_only_mode` | `int` | `0` | 0: GPU mode, 1: CPU only mode |
| `h5_dump_level` | `std::uint8_t` | `1` | 0: minimal (topology + CIR/CFR + config), 1: full (includes link/cluster params, etc.) |

### `ExternalConfig`

| Field | Type | Default | Purpose |
| --- | --- | --- | --- |
| `cell_config` | `std::vector<CellParam>` | `{}` | Externally supplied cell configurations. |
| `ut_config` | `std::vector<UtParamCfg>` | `{}` | Externally supplied UE configurations. |
| `ant_panel_config` | `std::vector<AntPanelConfig>` | `{}` | Externally supplied antenna-panel configurations. |
| `st_config` | `std::vector<StParam>` | `{}` | Externally supplied sensing-target configurations. |

## System-level YAML configuration

The system-level example reads YAML inputs from `simulators/channels/gpu3GPPChan/config/`. The following sections describe the example configuration and its controls.

## Configuration sections

The configurations use a common top-level shape:

| Section | Contents |
| --- | --- |
| `system_level` | Scenario, site/sector/UT topology, mobility, LOS behavior, and ISAC target settings. |
| `simulation` | Carrier, bandwidth, subcarrier spacing, execution mode, and memory controls. |
| `antenna_panels` | Base-station, UT, and sensing antenna-panel geometry. |
| `test_bench` | Iteration count, random seed, precision, and example-runner controls. |

`../src/config_reader.hpp` maps the model sections into the C++ configuration
types. `../examples/sls_chan/sls_chan_ex.cpp` additionally reads the
`test_bench` section.

## Mechanical and electrical downtilt

Mechanical mounting and electrical steering are independent antenna settings.
Both accept fractional angles. Positive elevation-down angles point downward
and negative angles point upward. Configure them before constructing the channel.

```yaml
antenna_panels:
  panel_0:
    mechanical_downtilt_deg: 5.5
    antenna_virtual_enable: true
    antenna_virtual_size: [1, 1, 1, 1, 2]
    antenna_virtual_steering_deg: [7.25, 0.0]
    antenna_virtual_coe: -1
```

This fragment uses 5.5-degree mechanical mounting and 7.25-degree electrical
steering relative to the mounted panel. Keep the existing physical `ant_size`
and choose compatible output-port dimensions. Electrical steering requires
multiple spatial elements within each port. The general communications example
uses two vertical elements per polarization and exports two BS ports.

`mechanical_downtilt_deg` sets the BS mounting angle for generated cells, which
use `panel_0`. Any finite angle is accepted, including negative and fractional
values. Omit the key or use `null` to retain the legacy generated-cell defaults:
12 degrees for UMa/UMi and 10 degrees for RMa. Explicit
`external_config.cell_config` entries own their mounting orientations. Their
`ant_panel_orientation[0]` takes precedence over this default. For an
electrical-only setup, set the mechanical angle to zero.

The same settings are available through the public APIs. In Python, set
`AntPanelConfig.mechanical_downtilt_deg` to a finite float or `None` for the
legacy default. In C++, set `AntPanelConfig::mechanicalDowntiltDeg` to a finite
float or NaN for the legacy default. Explicit per-cell mounting remains
available through `CellParam::antPanelOrientation` in C++ and
`CellParam.ant_panel_orientation` in Python.

Electrical `antenna_virtual_steering_deg` contains
`[elevation_down_deg, azimuth_deg]` in panel-local coordinates. The C++ field is
`AntPanelConfig::antennaVirtualSteeringDeg`. Python uses
`AntPanelConfig.antenna_virtual_steering_deg`. Use `antenna_virtual_coe: -1` to
generate normalized weights from the steering angles. An explicit coefficient
array supplies its own weights. The legacy YAML value `-1` or `[-1, -1]` means
no electrical steering. The direct APIs accept any finite steering angles.

The communications YAML examples select zero mechanical tilt and 12-degree
electrical downtilt. TR 38.901 Table 7.8-1 expresses the UMa/UMi calibration
angle as 102-degree zenith steering. Table 7.8-2 Config 1 inherits it. These are
example settings, not restrictions on the API. The phase-2 example retains its
supported single-panel geometry and eight output ports.

The UAV ISAC calibration configurations retain the single dual-polarized
isotropic antennas specified by Tables 7.9.6.1-1 and 7.9.6.2-1. They do not use
electrical steering. The general ISAC example also retains its antenna setup.
Antenna virtualization is currently unsupported with monostatic ISAC.

## Building penetration loss

For RMa, `system_level.o2i_building_penetr_loss_ind` accepts only `0` (disabled)
or `1` (low-loss). Values `2` (mixed low/high-loss) and `3` (high-loss) are
rejected during construction, including all-outdoor and empty-UT configurations.
TR 38.901 clause 7.4.3.1, below Table 7.4.3-2, limits RMa to the low-loss model.
`0` is the implementation's switch to disable building loss. Setting `4` remains
restricted to legacy UMa/UMi simulations below 6 GHz.

## Spatial consistency and memory

Set `system_level.spatial_consistency_level` before constructing a channel:

| Value | LSP random values | Storage |
| --- | --- | --- |
| `0` | Independent across site–UE links. Cached upfront and reused as a UE moves. | Small per-link arrays. No spatial grids or FFT workspace. |
| `1` | Correlated across horizontal locations. Indoor floors share one layer. | Spatial grids. Temporary FFT workspace during generation. |
| `2` (default) | Correlated across horizontal locations. Each occupied indoor floor has independent fields. | Full-map grids per occupied indoor floor. Temporary FFT workspace during generation. |

All modes keep LSP cross-correlation and sharing across co-sited sectors.
`reset()` starts a new drop and regenerates values. Level 0 caches separate
LOS/NLOS/indoor banks. A state change selects a cached bank. Repeated updates
reuse the draws. Level 0 provides no spatial evolution of those draws, while
`enable_per_tti_lsp` independently controls geometry-dependent LSP updates.
Levels 0 and 1 are memory-saving approximations to the full floor model.
Only values `0`, `1`, and `2` are accepted. An omitted key selects `2`.

For communications, level 0 stores `sites * UTs * 19 * 4` bytes of random
values, or `sites * UTs * 22 * 4` when propagation delay is enabled. Level 1
stores `sites * (13 + 6) * nx * ny * 4` bytes, or
`sites * (15 + 7) * nx * ny * 4` with propagation delay. Level 2 replaces
`6`/`7` by `6 * F`/`7 * F`, where `F` is the number of occupied floor layers
(at least one). Each additional occupied floor therefore adds
`sites * 6 * nx * ny * 4` bytes, or `sites * 7 * nx * ny * 4` with propagation
delay. Every floor bank spans the full map, including areas with no indoor UEs.
This preserves coverage as UEs and sensing points move horizontally.

For example, the built-in seven-site, three-sector UMa layout at 500 m ISD has
a 1445-by-1501 grid. With eight occupied floors and propagation delay enabled,
level 2 stores 497 grids: 4.31 GB (4.02 GiB), adding about 405 MiB for each
additional occupied floor. Co-sited sectors share these grids. Level 1 uses one
indoor layer and stores 1.34 GB (1.24 GiB) in the same layout, while sharing
indoor random fields across floors.

These formulas count only the stored random values. Generation also needs:

- **FFT workspace:** padded noise and covariance-spectrum arrays plus FFT
  scratch memory. Buffers and GPU FFT plans are reused across fields within
  one `regenerate()` call and released before it returns, including on errors.
  A later reset recreates them. CPU FFT buffers are also temporary. Level 0
  needs no FFT workspace.
- **Metadata:** field pointers, correlation distances, and the floor-ID list
  used to select the right bank of random values.
- **Pinned host staging (GPU mode):** reusable CPU memory for asynchronous
  metadata uploads and spectrum-status readback.

Initialization prints stored random values, retained FFT workspace (zero),
temporary FFT generation workspace, metadata, and pinned host staging separately.
Releasing FFT storage reduces memory held between resets. Initialization still
needs the fields and temporary FFT workspace together. CIR/CFR buffers and other
allocations are separate from these counts.

Set `system_level.crn_fft_memory_budget_gib` to bound GPU FFT buffers and
cuFFT scratch space before allocating them:

```yaml
system_level:
  spatial_consistency_level: 2
  crn_fft_memory_budget_gib: 32
```

The budget defaults to 32 GiB and accepts integers from 1 through 65535. Zero
does not disable the guard. Retained CRN fields, metadata and other channel
buffers are additional. A larger budget permits larger FFTs but does not reserve
device memory or change the generated fields. Set the same field on the C++ or
Python `SystemLevelConfig` before constructing the channel. CPU generation and
level 0 allocate no GPU FFT buffers.

Initial external indoor UE heights are included automatically when preparing
floor banks. At level 2, recreate the public channel object with updated external
coordinates before moving to an unprepared floor. The low-level `slsChan` API
also supports `setup(updatedExternalConfig)` followed by `reset()`. Reset alone
does not reread external coordinates. The floor-to-bank mapping stays fixed
between resets. See the
system-level random-field section below for sensing cache
entries and the three-metre floor convention.

## Toroidal mobility wrap-around

Set `system_level.enable_ue_mobility_wraparound: 1` to use a periodic 1-, 7-,
or 19-site 3GPP hexagonal map (also called a torus). Here, “torus” means that
copies of the original finite service map tile the plane: after a UE crosses
an outer service edge, the model translates it to the equivalent coordinate in
the original cluster's union of nominal site-service hexagons.
Each physical UE-to-cell link uses its nearest virtual cell image for distance
and angles. The model refreshes that UE's geometry-dependent large-scale
quantities at a re-entry and keeps its current cluster/ray realization. Other
UEs that did not cross a seam this TTI are unaffected.

`system_level.isd` controls built-in site placement, distance-derived drop
bounds, external-topology validation, UE/ST wrapping, and nearest virtual-cell
link geometry. Omit it or set it to `-1` to select the scenario default:
UMa 500 m, UMi 200 m, or RMa 1732 m. Explicit values must be finite and
supported by the implementation: UMa and UMi 200–500 m inclusive, or RMa
1000–5000 m inclusive. The UMa evaluation range follows TR 38.901 Table 7.2-1,
Note 1. UMi distances other than 200 m and RMa distances other than 1732 or
5000 m are custom evaluation layouts.
A `WARNING` with the uppercase scenario name (`UMA`, `UMI`, or `RMA`) is emitted
when the configured distance differs from the nominal value (UMa 500 m,
UMi 200 m, RMa 1732 or 5000 m). The configured distance is still honored. C++ and Python
`SystemLevelConfig.isd` use the same `-1` default sentinel. The resolved distance is available as topology `ISD` in diagnostic
outputs. An explicit unsupported value raises a validation error.

For `external_config.cell_config`, set `site_id` on every cell. It identifies
the physical site, so all co-sited sectors use the same value and each cell's
value must equal `cid / n_sector_per_site`. With wrap-around enabled, the site
coordinates must be the built-in 3GPP layout or a translated, unrotated
equivalent. IDs must be the contiguous range `0` through `n_site - 1`.
`site_id: 0` must be the central site because it establishes the lattice
origin. The remaining IDs select positions in the built-in ring order. The
configured lattice is validated before wrap-around is enabled.

With `system_level.enable_ue_mobility_wraparound: 0` (the default), UE
coordinates are not bounded or redirected by wrap-around. Set
`system_level.enable_st_mobility_wraparound: 1` to apply the same
original-service-map rule to sensing-target coordinates.

## Files

| File | Intended use |
| --- | --- |
| `statistic_channel_config.yaml` | General UMa baseline and parameter-sweep input. |
| `statistic_channel_config_phase1.yaml` | UMa phase-1 calibration input. |
| `statistic_channel_config_phase2.yaml` | UMa phase-2 calibration input. |
| `statistic_channel_config_isac.yaml` | ISAC example input. |
| `statistic_channel_config_isac_phase1.yaml` | ISAC phase-1 target calibration input. |
| `statistic_channel_config_isac_phase1_background.yaml` | ISAC phase-1 background calibration input. |
| `statistic_channel_config_isac_phase2.yaml` | ISAC phase-2 target calibration input. |
| `statistic_channel_config_isac_phase2_background.yaml` | ISAC phase-2 background calibration input. |

## Usage

From the component root, run a configuration with the standalone SLS example:

```bash
BUILD_DIR="${GPU3GPPCHAN_STANDALONE_BUILD_DIR:-build.$(uname -m)}"
"${BUILD_DIR}"/examples/sls_chan/sls_chan_ex \
  config/statistic_channel_config.yaml
```

Run the maintained calibration matrix through its owning test entry point:

```bash
test/run_cicd_calibration.sh
```

Keep configurations reproducible and synthetic. Do not put real user names,
host names, addresses, credentials, or other identifying data in these files.
Local backup files and generated experiment variants are not regression inputs
unless a test runner explicitly selects them. Keep them out of commits unless
they are intentionally reviewed additions.

## System-level random fields

`sls_chan_src/sls_chan_crn.*` owns the Gaussian values used by the large-scale
parameters. `SystemLevelConfig.spatial_consistency_level` selects their storage
and sampling behavior before channel construction:

| Level | Behavior |
| --- | --- |
| 0 | Independent site–UE values generated and cached upfront per drop. No spatial grid or FFT workspace. Values follow the link during mobility. |
| 1 | Spatial grids with one indoor layer shared across floors. |
| 2 (default) | Spatial grids with an independent indoor layer per occupied floor. |

`SpatialCrnFields` owns CPU arrays in CPU mode, or per-field device allocations
and a device pointer table in GPU mode. It retains sampling metadata and uses
temporary FFT resources during generation. Destruction synchronizes
pending GPU work and releases the owned allocations. The channel's advancing
per-link Philox states are managed separately.

All levels retain Table 7.5-6 LSP cross-correlation and sharing across co-sited
sectors. Separate cached banks cover LOS, NLOS, and indoor states, so changing
state selects that state’s existing values. Sensing reference points and SPSTs
have separate cache entries. `reset()` regenerates the values for a new drop.
Level 0 does not provide spatial evolution of these random values. The existing
`enable_per_tti_lsp` option still controls which geometry-dependent quantities
are recomputed.

For levels 1 and 2, CPU and GPU generators use a padded circulant
embedding of `exp(-r/d_cor)` on the one-metre grid. The GPU implementation
uses cuFFT. The CPU reference uses a fixed-order radix-two FFT with weights
precomputed once per generation and a small tile for contiguous column
transforms. The tile and weight tables are temporary and included in the
reported CPU FFT workspace. Seed/drop identities and the covariance are
unchanged. Floating-point roundoff can differ from the former strided FFT.
Meaningful negative covariance eigenvalues are rejected. Field variance is set by the
covariance, rather than by normalizing the empirical RMS of each drop.
Bilinear sampling includes an analytic variance correction between nodes.
The Table 7.5-6 Cholesky transformation still supplies LSP cross-correlation.
Spatial correlations of its mixed outputs can combine multiple field scales.

At level 2, indoor fields are independent per occupied floor. Floor identity follows the deployment's three-metre convention:
`floor(z/3)`, so UT heights 1.5, 4.5, and 7.5 metres select floors 0, 1,
and 2. External indoor coordinates must use this convention too. Outdoor
fields have no floor dimension. An all-outdoor drop retains one fallback
indoor layer for later indoor updates on floor 0. Construction and `reset()`
prepare all occupied indoor UT and sensing-SPST floors before channel updates.
External UE heights supplied at construction are included automatically. A
separate floor configuration is not needed. A sorted floor-ID array maps each
prepared floor to its field banks, with matching metadata uploaded in GPU mode.
Floor banks remain fixed until the next configuration/reset: an update to an
unprepared floor is rejected rather than allocating or rebuilding fields.
Recreate the public `statisChanModel` with the updated external coordinates
before using another floor. Low-level `slsChan` users can instead apply
`setup(updatedExternalConfig)` and then `reset()`. Reset alone regenerates
fields for the current internal locations. It does not reread changed external
coordinates. Explicit `run()` location updates are checked
before changing time or UE state. Existing prepared floors can be visited
without regenerating fields.

Field identities include seed, drop, site, propagation category, floor,
and parameter. They do not depend on allocation/generation order. The GPU
uses Philox subsequences separate from the advancing link RNG. CPU field
generation has its own seeded engine. CPU and GPU realizations need not be
bit-identical. Seeded outputs differ from the former convolution/XORWOW model.

`SystemLevelConfig.crn_fft_memory_budget_gib` limits GPU FFT working storage
per random-field owner. It accepts integer GiB values from 1 through 65535 and
defaults to 32. Set it before channel construction through C++, Python, or
`system_level.crn_fft_memory_budget_gib` in YAML. The budget includes the complex
noise buffer, real spectrum, validation flag, and cuFFT scratch workspace.
Oversized fixed buffers are rejected during construction. The
cuFFT plan has automatic allocation disabled. Its actual scratch requirement
is checked before allocating field banks, device metadata, or FFT buffers during
each regeneration. The limit does not include the
retained fields, metadata, or other channel buffers, and does not guarantee
that sufficient device memory is currently free. Increase the configured budget
only when enough device memory is available, reduce map bounds, or use level 0
when FFT storage exceeds the budget. CPU FFT sizing is unchanged. Level 0 does
not allocate FFT buffers. GPU FFT plans, noise/spectrum buffers, validation
storage, and scratch are scoped to each `regenerate()` call and released after
the caller's stream completes, including on errors. A later reset recreates
them. Ordinary CIR/CFR updates use only the retained fields and metadata.
HDF5 output records the configured budget.

Host validation rejects unprepared level-2 indoor floors before updates.
An unchecked `CrnView::sample` request with a missing floor or invalid indoor
height returns NaN on CPU/GPU instead of reading the first floor's field.
Levels 0 and 1 retain their floor-independent/shared-floor behavior.

At levels 1 and 2, field storage without propagation-delay fields is
`sites * (13 + 6 * floor_layers) * nx * ny * sizeof(float)`. With propagation
delay enabled, replace the field count by `15 + 7 * floor_layers`. Level 1
always has one floor layer. At level 0, storage is
`sites * 19 * link_points * sizeof(float)` (22 instead of 19 when propagation
delay is enabled), with no FFT workspace. For communications, `link_points`
is the UT count (at least one). Sensing adds three background reference points
and one entry per SPST. These are payload sizes per CPU or GPU implementation.
Generation prints field payload, retained FFT workspace (zero), temporary
generation workspace, metadata, pinned host staging, and link-RNG allocation
sizes. `memoryUsage().workspaceBytes` counts retained FFT storage.
`generationWorkspaceBytes` reports its temporary requirement, including actual
FFT scratch after generation (fixed buffers only before the first generation).
Pinned staging is reused for asynchronous GPU
metadata uploads and spectrum validation. Its size equals the metadata size
and it is allocated only during configuration/reset. CPU generation does not
allocate pinned staging. These sizes exclude allocator overhead, FFT-library internals,
and CIR/CFR/signal buffers. GPU FFT buffers are reused across fields within
one regeneration and released before returning. CPU FFT workspace is also
temporary. Reset recreates the GPU FFT resources. This reduces memory held
between resets. The initialization peak still includes fields plus FFT
working storage. Measure process peak GPU memory separately when benchmarking.

Legacy O2I setting 4 uses a site/UT-specific indoor-loss draw, shared across
co-sited sectors, instead of the UT-wide building-loss cache. Modern
Table 7.4.3-2 building loss and car loss remain UT-specific. The legacy
UT-wide distance/loss fields remain in the public aggregate for compatibility.
The link path loss contains the applied legacy draw. Antenna element
coordinates include horizontal/vertical panel offsets, using the same y-z
panel plane for communication and ISAC paths.

Directional and supplied antenna-element patterns use nearest-neighbor lookup
of their one-degree gain tables. Zenith and azimuth are rounded to the nearest
whole degree for this lookup, giving up to half a degree of quantization per
axis. This is an intentional precision/performance tradeoff. Ray angles and
geometric phase calculations retain floating-point angles.

## Shared model equations

`sls_chan_src/sls_chan_model_math.cuh` contains ordinary inline free functions
for equations and antenna coordinates used by multiple CPU, GPU, ISAC, and
regression paths. CUDA host/device annotations let those paths use the same
formula. The `gpu3gppchan::detail` namespace marks implementation helpers. It
does not introduce a class or allocate state. Existing caller-side wrappers
retain calibration range checks and diagnostics where needed.
