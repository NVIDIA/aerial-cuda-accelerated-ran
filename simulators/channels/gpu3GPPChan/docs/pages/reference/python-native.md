# Python native API

The `gpu3gppchan` package exposes native configuration objects and engines through nanobind. These interfaces provide control over native settings, buffers, and streams. For the higher-level `StatisticalChannel` and `FadingChannel` wrappers, see the [Python wrapper API](/api-reference/python/wrappers).

## Available objects

| Object | Function |
| --- | --- |
| `SimConfig` | Select carrier, output format, device mode, and channel storage. |
| `SystemLevelConfig` | Select scenario, topology, mobility, spatial consistency, and sensing options. |
| `LinkLevelConfig` | Configure the link-level mode used by the statistical facade. |
| `ExternalConfig` | Supply cells, users, antenna panels, and sensing targets. |
| `StatisChanModel` | Construct and run the native statistical model and retrieve channel data. |
| `TdlConfig`, `TdlChan` | Configure and execute the native TDL engine. |
| `CdlConfig`, `CdlChan` | Configure and execute the native CDL engine. |
| `CarrierParams`, `OfdmModulate`, `OfdmDeModulate` | Configure the OFDM carrier and process signals on the GPU. |
| `GauNoiseAdder` | Add Gaussian noise to a GPU signal in place. |
| `Coordinate`, `AntPanelConfig`, `CellParam`, `UtParamCfg` | Describe positions, antenna panels, cells, and user terminals. |
| `StParam`, `SpstParam`, `SensingTargetType` | Describe sensing targets and scattering points. |
| `LinkParams`, `ClusterParams`, `UtMobilitySnapshot` | Inspect copied channel and mobility information. |

## Geometry and antenna objects

| Python object and field | What it describes |
| --- | --- |
| `Coordinate.x`, `y`, `z` | A position in the global coordinate system. |
| `AntPanelConfig.ant_size` | Array dimensions `[M_g, N_g, M, N, P]`. |
| `AntPanelConfig.ant_spacing` | Array spacing in wavelengths. |
| `AntPanelConfig.ant_model`, `ant_theta`, `ant_phi` | Element-pattern selection and pattern data. |
| `AntPanelConfig.mechanical_downtilt_deg` | Mechanical mounting angle for generated cells. Explicit per-cell orientation takes precedence. |
| `AntPanelConfig.antenna_virtual_enable`, `antenna_virtual_size`, `antenna_virtual_steering_deg`, `antenna_virtual_coe` | Virtual port dimensions, steering, and optional direct coefficients. |
| `CellParam.cid`, `site_id`, `loc` | Cell identity, site identity, and location. |
| `CellParam.ant_panel_idx`, `ant_panel_orientation` | Cell antenna panel and orientation. |
| `UtParamCfg.uid`, `loc`, `outdoor_ind`, `ue_type` | UE identity, position, indoor/outdoor status, and UE type. |
| `UtParamCfg.ant_panel_idx`, `ant_panel_orientation`, `velocity` | UE antenna panel, orientation, and velocity. |
| `StParam` and `SpstParam` | Sensing-target and scattering-point parameters. |

Supply these through `ExternalConfig` when using an external topology. The [configuration guide](/api-reference/cpp/configuration) describes spatial consistency and antenna settings.

## System-level configuration

The C++ fields and their declared defaults are documented in the [C++ configuration tables](/api-reference/cpp/configuration#configuration-fields). Python exposes many of the same fields with the names below. Python constructor overloads and exposed properties need not match every C++ field, so use the Python names shown here.

| Object and field | What it controls | Declared C++ default |
| --- | --- | --- |
| `SystemLevelConfig.scenario` | UMa, UMi, or RMa scenario selection. | `UMa` |
| `SystemLevelConfig.isd` | Inter-site distance in meters. `-1` selects the scenario default. | `-1` |
| `SystemLevelConfig.n_site`, `n_sector_per_site`, `n_ut` | Site count, sectors per site, and total user count. | `1`, `3`, `100` |
| `SystemLevelConfig.spatial_consistency_level` | `0` uses cached per-link values. `1` shares the indoor spatial layer across floors. `2` uses per-floor indoor layers. | `2` |
| `SystemLevelConfig.allow_model_extrapolation` | Allow finite geometry outside scenario applicability with `1`, or enforce applicability limits with `0`. | `1` |
| `SystemLevelConfig.crn_fft_memory_budget_gib` | GPU FFT working-storage budget in GiB. It excludes retained fields and other channel buffers. | `32` |
| `SystemLevelConfig.enable_ue_mobility_wraparound` | Enable periodic UE mobility for supported site layouts. | `0` |
| `SystemLevelConfig.isac_type`, `n_st` | Choose the sensing mode and number of sensing targets. Mode `1` is single-cell monostatic CPU sensing. Bistatic mode is rejected. | `0`, `0` |
| `SystemLevelConfig.isac_disable_background`, `isac_disable_target` | Select target-only or background-only generation for calibration. | `0`, `0` |
| `SystemLevelConfig.isac_allocation_mode` | ISAC cluster/path storage: `0` grows and retains capacity; `1` preallocates maximum storage. Set before construction. | `0` |
| `SimConfig.center_freq_hz`, `bandwidth_hz`, `sc_spacing_hz` | Carrier center frequency, bandwidth and subcarrier spacing in Hz. | `3e9`, `100e6`, `30e3` |
| `SimConfig.fft_size`, `n_prb`, `n_prbg`, `n_snapshot_per_slot` | Frequency dimensions and number of snapshots per slot. | `4096`, `273`, `137`, `1` |
| `SimConfig.run_mode` | Select CIR and CFR outputs. | `0` |
| `SimConfig.internal_memory_mode` | Select external or internal CIR/CFR storage. | `0` |
| `SimConfig.cpu_only_mode` | Select GPU mode with `0` or CPU-only mode with `1`. | `0` |
| `LinkLevelConfig.fast_fading_type` | Select TDL (`1`) or CDL (`2`) for the facade's link-level path. The default `0` is rejected in that mode. | `0` |
| `LinkLevelConfig.use_simplified_pdp`, `fractional_delays` | Select the simplified TDL profile or continuous path delays. | `False`, `False` |
| `LinkLevelConfig.k_factor_db` | Set the whole-channel LOS-to-diffuse ratio for full D/E. | `None` |
| `LinkLevelConfig.delay_profile`, `delay_spread` | Select the profile and delay spread in nanoseconds. | `A`, `30` |
| `ExternalConfig.cell_config`, `ut_config`, `ant_panel_config`, `st_config` | Supply external geometry and antenna or sensing configuration. | Empty collections |

`LinkLevelConfig` is used when `SimConfig.link_sim_ind` is `1`. Its fields do not configure the system-level model when `link_sim_ind` is `0`. The facade's link-level path currently uses one cell and one UE. Use `TdlConfig`/`TdlChan` or `CdlConfig`/`CdlChan` for direct native configuration, including multiple cells and UEs.

The defaults above are the C++ member defaults used by default-constructed objects. Constructor arguments can override them. The high-level TDL/CDL Python dataclasses have their own defaults.

### ISAC allocation policy

Set the property before constructing `StatisChanModel`:

```python
from gpu3gppchan import SystemLevelConfig

system_config = SystemLevelConfig()
system_config.isac_type = 1
system_config.isac_allocation_mode = 1  # Preallocate maximum ISAC cluster/path capacity.
```

`isac_allocation_mode` is a read/write property, not a constructor keyword. It
accepts `0` (default, grow as needed and retain capacity) and `1` (preallocate
maximum capacity); other integer values raise `ValueError` on assignment.
It controls sensing-target cluster/ray/path storage and shared ISAC background
cluster storage, independently of CIR/CFR output ownership selected by
`SimConfig.internal_memory_mode`. Both modes produce the same channel results.
See [Allocation policy](/api-reference/cpp/isac#allocation-policy) for allocation
timing and the remaining scratch allocations.

## `StatisChanModel`

| Function | Purpose | Inputs | Outputs | Notes |
| --- | --- | --- | --- | --- |
| `StatisChanModel` (minimal constructor) | Construct a native statistical model. | `sim_config`,<br />`system_level_config`,<br />`rand_seed` (integer),<br />`stream_handle` (stream owner). | A `StatisChanModel` object. | Stream owner must expose `handle` or `ptr`. |
| `StatisChanModel` (full constructor) | Construct with explicit external/link configuration. | `sim_config`,<br />`system_level_config`,<br />`link_level_config`,<br />`external_config`,<br />`rand_seed`,<br />`stream_handle`. | A `StatisChanModel` object. | Copies configuration snapshots and retains the stream owner. |
| `run` | Generate system-level channels. | `ref_time=0.0` seconds,<br />`continuous_fading=1`.<br />`active_cell`,<br />`active_ut`,<br />`ut_new_loc`,<br />`ut_new_velocity`,<br />`cir_coe`,<br />`cir_norm_delay`,<br />`cir_n_taps`,<br />`cfr_sc`,<br />`cfr_prbg` all default to `None`. | `None`. Fills supplied CIR/CFR arrays. | Buffer memory must match the configured storage and execution modes. |
| `get_cir` | Copy internal CIR. | `cir_coe=None`,<br />`cir_norm_delay=None`,<br />`cir_n_taps=None`: output arrays. | `None`. Fills supplied arrays. | Requires internal CIR storage and a preceding run with explicit `active_ut` selectors. |
| `get_cfr` | Copy internal CFR. | `cfr_sc=None`,<br />`cfr_prbg=None`: output arrays. | `None`. Fills supplied arrays. | Requires internal CFR storage and a preceding run with explicit `active_ut` selectors. |
| `run_link_level` | Run the facade link-level path. | `ref_time0=0.0` seconds,<br />`continuous_fading=1`,<br />`enable_swap_tx_rx=0`,<br />`tx_column_major_ind=0`. | `None`. Updates the configured TDL/CDL model. | Swap: `0` DL, `1` UL. Input layout: `0` row-major, `1` column-major. Continuous-fading argument is unused. |
| `reset` | Start a new drop. | None. | `None`. Regenerates channel state. |  |
| `set_los_override` | Override per-link LOS state. | `los_ind=None`. Values `0` NLOS, `1` LOS, `255` model draw. | `None`. | One value per site-to-UE link. `None` clears overrides. |
| `clear_los_override` | Clear LOS overrides. | None. | `None`. |  |
| `get_num_site_ut_links` | Inspect link count. | None. | Integer site-to-UE link count. |  |
| `get_link_params_host` | Inspect propagation state. | None. | List of copied `LinkParams` snapshots. |  |
| `get_cluster_params_host` | Inspect cluster state. | None. | List of copied `ClusterParams` snapshots. |  |
| `get_ut_mobility_snapshots` | Inspect mobility. | None. | List of copied `UtMobilitySnapshot` objects. | Includes UE locations, velocities and seam-crossing flags. |
| `dump_topology_to_yaml` | Export topology. | `filename`: output path string. | `None`. Writes YAML. |  |
| `save_sls_chan_to_h5_file` | Export channel diagnostics. | `filename_ending` (string, default empty). | `None`. Writes HDF5. |  |
| `dump_los_nlos_stats` | Export LOS state. | `los_nlos_stats=None`: optional host output array. | `None`. Fills a supplied array. | Shape: `(total_cells, n_ut)`. No output array means no write. |
| `dump_pl_sf_stats` | Export path loss and shadow fading. | `pl_sf`: host output array.<br />`active_cell=None`,<br />`active_ut=None`. | `None`. Fills `pl_sf` in dB. | Shape: `(selected_cells, selected_ues)`. |
| `dump_pl_sf_ant_gain_stats` | Export propagation gain including element gain. | `pl_sf_ant_gain`: host output array.<br />`active_cell=None`,<br />`active_ut=None`. | `None`. Fills the output array in dB. | Same shape. Excludes array/beamforming gain. |

## Native TDL and CDL channels

| Function | Purpose | Inputs | Outputs | Notes |
| --- | --- | --- | --- | --- |
| `TdlChan` (constructor) | Construct a GPU TDL engine. | `tdl_cfg` (`TdlConfig`),<br />`rand_seed` (integer),<br />`stream_handle` (stream owner). | A `TdlChan` object. |  |
| `CdlChan` (constructor) | Construct a GPU CDL engine. | `cdl_cfg` (`CdlConfig`),<br />`rand_seed` (integer),<br />`stream_handle` (stream owner). | A `CdlChan` object. |  |
| `run` | Generate the channel and process GPU input. | `tx_signal_in`: GPU array.<br />`ref_time0=0.0` seconds,<br />`enable_swap_tx_rx=0`,<br />`tx_column_major_ind=0`. | `None`. Updates channel and receive buffers. | Input layout and enabled outputs follow the configuration. |
| `get_rx_signal_out_array` | Retrieve processed receive samples. | `enable_swap_tx_rx=0`: select DL or UL. | CUDA-array-compatible GPU output. |  |
| `get_time_chan` | Access time-domain coefficients. | None. | Integer device address. | Layout: `[link, batch, ue_ant, bs_ant, tap]`. |
| `get_freq_chan_sc` | Access subcarrier CFR pointers. | None. | Integer address of a device array of device pointers, one per link. | Requires subcarrier CFR generation. |
| `get_freq_chan_prbg` | Access PRB-group CFR. | None. | Integer device address. | Requires PRB-group CFR generation. |
| `get_time_chan_size` | Inspect output size. | None. | Integer count: Total complex time-channel samples. | Counts samples, not bytes. |
| `get_freq_chan_sc_per_link_size` | Inspect output size. | None. | Integer count: Complex subcarrier-CFR samples per link. | Counts samples, not bytes. |
| `get_freq_chan_prbg_size` | Inspect output size. | None. | Integer count: Total complex PRB-group CFR samples. | Counts samples, not bytes. |
| `set_batch_times` | Set batch timing. | Sequence of batch first-sample offsets in seconds, relative to the run reference time. | `None`. | Count must match the configured batches. |
| `reset` | Regenerate random state. | None. | `None`. |  |
| `dump_cir` | Copy channel output to the host. | `cir_out`: writable, contiguous NumPy `complex64` output array. | `None`. Fills the supplied array. | Sizes are listed below. CIR output must be enabled. |
| `dump_cfr_sc` | Copy channel output to the host. | `cfr_sc_out`: writable, contiguous NumPy `complex64` output array. | `None`. Fills the supplied array. | Sizes are listed below. The requested CFR must be enabled. |
| `dump_cfr_prbg` | Copy channel output to the host. | `cfr_prbg_out`: writable, contiguous NumPy `complex64` output array. | `None`. Fills the supplied array. | Sizes are listed below. The requested CFR must be enabled. |
| `save_tdl_chan_to_h5_file` | Export channel diagnostics. | `pad_file_name_ending` (string, default empty). | `None`. Writes HDF5. | Use the method matching the engine. |
| `save_cdl_chan_to_h5_file` | Export channel diagnostics. | `pad_file_name_ending` (string, default empty). | `None`. Writes HDF5. | Use the method matching the engine. |

Both engines support full profiles A through E. `TdlConfig` defaults to simplified profiles, which do not include E. Use the [C++ configuration tables](/api-reference/cpp/configuration#configuration-fields) for the underlying fields and defaults. Python field names use snake case, such as `delay_profile` and `max_doppler_shift`.

For either engine, allocate `cir_out` with `get_time_chan_size()` elements and
`cfr_prbg_out` with `get_freq_chan_prbg_size()` elements. Allocate `cfr_sc_out`
with `n_cell * n_ue * get_freq_chan_sc_per_link_size()` elements. The dump calls
fill these arrays in place.

## Native TDL and CDL configuration fields

These fields use the native configuration defaults. They differ from the high-level Python dataclass defaults.

### `TdlConfig`

| Python field | Default | Purpose |
| --- | --- | --- |
| `use_simplified_pdp` | `true` | true for simplified pdp in 38.141, false for 38.901 |
| `delay_profile` | `'A'` | Delay profile. The native TDL and CDL constructors accept A through E. Full TDL profiles require `use_simplified_pdp=false`. |
| `delay_spread` | `30` | RMS delay spread in nanoseconds. |
| `max_doppler_shift` | `5` | Maximum Doppler shift in Hz. |
| `f_samp` | `4096 * 15e3 * 2` | default numerology 1, 4096 * scSpacingHz |
| `n_cell` | `1` | number of cells |
| `n_ue` | `1` | number of UEs |
| `n_bs_ant` | `4` | number tx antennas |
| `n_ue_ant` | `4` | number rx antennas |
| `f_batch` | `15e3` | update rate of quasi-static channel, will be used if batchLen is not provided |
| `n_path` | `48` | number sin waves to super impose, generate TDL CIR |
| `cfo_hz` | `200.0f` | cfo in Hz |
| `delay` | `0.0f` | delay in second |
| `signal_length_per_ant` | `4096` | tx sample length per antenna per ue per cell |
| `n_sc` | `68*4*12` | number of Sc |
| `n_sc_prbg` | `4*12` | number of Sc per Prbg |
| `sc_spacing_hz` | `15e3 * 2` | subcarrier spacing in Hz, default numerology 1 |
| `freq_convert_type` | `1` | Select how subcarrier CFR is reduced to PRB-group CFR. |
| `sc_sampling` | `1` | whether to only calculate CFR for a subset of Scs, within a Prbg, only Scs for 0:scSampling:N_sc_Prbg-1 wil be calculated, only appliable when not using FFT and freqConvertType = 3 or 4 |
| `run_mode` | `0` | Select time-domain and frequency-domain output generation. |
| `proc_sig_freq` | `0` | Select time-domain (0) or frequency-domain (1) transmit-signal processing. |
| `save_ant_pair_sample` | `0` | save per antenna pair data, to be used to generate genie channel when CFO presents |
| `k_factor_db` | `None` | Whole-channel LOS-to-diffuse power ratio in dB for full D/E. |
| `fractional_delays` | `false` | Preserve continuous path delays when enabled. |
| `batch_times` | `{}` | Optional first-sample offsets in seconds relative to the run reference time. |
| `batch_len` | `{}` | each elements represents length of samples for a new CIR. If set, will sepersede fBatch |
| `tx_signal_in` | `nullptr` | GPU address of the transmit signal buffer. |

### `CdlConfig`

| Python field | Default | Purpose |
| --- | --- | --- |
| `delay_profile` | `'A'` | Delay profile. CDL supports profiles A through E. |
| `delay_spread` | `30` | RMS delay spread in nanoseconds. |
| `max_doppler_shift` | `10` | Maximum Doppler shift in Hz. |
| `f_samp` | `4096 * 15e3 * 2` | default numerology 1, 4096 * scSpacingHz |
| `n_cell` | `1` | number of cells |
| `n_ue` | `1` | number of UEs |
| `bs_ant_size` | `{1,1,1,2,2}` | \{M_g,N_g,M,N,P\} 3GPP TR 38.901 Section 7.3 |
| `bs_ant_spacing` | `{1.0f, 1.0f, 0.5f, 0.5f}` | [d_g_h, d_g_v, d_h, d_v] in wavelengths |
| `bs_ant_polar_angles` | `{45.0,-45.0}` | BS antenna polarization angles |
| `bs_ant_pattern` | `1` | 0: isotropic, 1: 38.901 |
| `ue_ant_size` | `{1,1,2,2,1}` | \{M_g,N_g,M,N,P\} 3GPP TR 38.901 Section 7.3 |
| `ue_ant_spacing` | `{1.0f, 1.0f, 0.5f, 0.5f}` | [d_g_h, d_g_v, d_h, d_v] in wavelengths |
| `ue_ant_polar_angles` | `{0.0, 90.0}` | UE antenna polarization angles |
| `ue_ant_pattern` | `0` | 0: isotropic, 1: 38.901 |
| `v_direction` | `{90, 0}` | UE travel direction as `[zenith, azimuth]` in degrees. `[90, 0]` is horizontal along +x. |
| `desired_aod_deg` | `{}` | Optional per-link desired AoD center in degrees. |
| `desired_aoa_deg` | `{}` | Optional per-link desired AoA center in degrees. |
| `desired_zod_deg` | `{}` | Optional per-link desired ZoD center in degrees. |
| `desired_zoa_deg` | `{}` | Optional per-link desired ZoA center in degrees. |
| `desired_asd_deg` | `{}` | Optional per-link desired RMS AoD spread in degrees. |
| `desired_asa_deg` | `{}` | Optional per-link desired RMS AoA spread in degrees. |
| `desired_zsd_deg` | `{}` | Optional per-link desired RMS ZoD spread in degrees. |
| `desired_zsa_deg` | `{}` | Optional per-link desired RMS ZoA spread in degrees. |
| `external_pathloss_db` | `{}` | Optional per-link attenuation in dB. |
| `f_batch` | `15e3` | update rate of quasi-static channel, will be used if batchLen is not provided |
| `n_ray` | `20` | fixed 20 ray offsets from 3GPP TR 38.901 Table 7.5-3 |
| `cfo_hz` | `200.0f` | cfo in Hz |
| `delay` | `0.0f` | delay in second |
| `signal_length_per_ant` | `4096` | tx sample length per antenna per ue per cell |
| `n_sc` | `68*4*12` | number of Sc |
| `n_sc_prbg` | `4*12` | number of Sc per Prbg |
| `sc_spacing_hz` | `15e3 * 2` | subcarrier spacing in Hz, default numerology 1 |
| `freq_convert_type` | `1` | Select how subcarrier CFR is reduced to PRB-group CFR. |
| `sc_sampling` | `1` | whether to only calculate CFR for a subset of Scs, within a Prbg, only Scs for 0:scSampling:N_sc_Prbg-1 wil be calculated, only appliable when not using FFT and freqConvertType = 3 or 4 |
| `run_mode` | `0` | Select time-domain and frequency-domain output generation. |
| `proc_sig_freq` | `0` | Select time-domain (0) or frequency-domain (1) transmit-signal processing. |
| `save_ant_pair_sample` | `0` | save per antenna pair data, to be used to generate genie channel when CFO presents |
| `k_factor_db` | `None` | Whole-channel LOS-to-diffuse power ratio in dB for full D/E. |
| `fractional_delays` | `false` | Preserve continuous path delays when enabled. |
| `batch_times` | `{}` | Optional first-sample offsets in seconds relative to the run reference time. |
| `batch_len` | `{}` | each elements represents lenghth of samples for a new CIR. If set, will sepercede fbatch |
| `tx_signal_in` | `nullptr` | GPU address of the transmit signal buffer. |

## OFDM and noise

| Function | Purpose | Inputs | Outputs | Notes |
| --- | --- | --- | --- | --- |
| `CarrierParams` | Create carrier/OFDM settings. | None. Set fields after construction. | A `CarrierParams` object. | Fields include `n_sc`, `n_fft`, `n_bs_layer`, `n_ue_layer`, `mu`, `cp_type`, `f_samp`, `n_symbol_slot`. |
| `OfdmModulate` (GPU-input constructor) | Create an OFDM modulator. | `carrier_params`,<br />`freq_data_in_gpu` (GPU array),<br />`stream_handle` (stream owner). | An `OfdmModulate` object. |  |
| `OfdmModulate` (host-input constructor) | Create an OFDM modulator. | `carrier_params`,<br />`freq_data_in_cpu` (NumPy complex array),<br />`stream_handle`. | An `OfdmModulate` object. |  |
| `OfdmModulate.run` | Perform IFFT and insert CP. | `freq_data_in_cpu=None`,<br />`enable_swap_tx_rx=0`. | `None`. Updates internal time-domain output. | Optional host input replaces the input samples. |
| `OfdmModulate.get_time_data_out` | Retrieve time samples. | None. | CUDA-array-compatible GPU output. |  |
| `OfdmModulate.get_time_data_length` | Inspect output length. | None. | Integer complex-sample count. |  |
| `OfdmModulate.get_each_symbol_len_with_cp` | Inspect symbol lengths. | None. | List of per-symbol sample lengths including CP. | Lengths are for one layer. |
| `OfdmDeModulate` (GPU-output constructor) | Create an OFDM demodulator. | `carrier_params`,<br />`time_data_in_gpu`,<br />`freq_data_out_gpu`,<br />`prach=0`,<br />`per_ant_samp=0`, required `stream_handle`. | An `OfdmDeModulate` object. | Output GPU array must be writable and contiguous. |
| `OfdmDeModulate` (host-output constructor) | Create an OFDM demodulator. | `carrier_params`,<br />`time_data_in_gpu`,<br />`freq_data_out_cpu`,<br />`prach=0`,<br />`per_ant_samp=0`, required `stream_handle`. | An `OfdmDeModulate` object. | Host output is a NumPy complex array. |
| `OfdmDeModulate.run` | Remove CP and perform FFT. | `freq_data_out_cpu=None`,<br />`enable_swap_tx_rx=0`. | `None`. Updates frequency-domain output and copies to a supplied host output. |  |
| `OfdmDeModulate.get_freq_data_out` | Retrieve frequency samples. | None. | Integer device address of the frequency-domain output. |  |
| `GauNoiseAdder` (constructor) | Create a Gaussian-noise generator. | `num_threads`,<br />`rand_seed` (integers),<br />`stream_handle` (stream owner). | A `GauNoiseAdder` object. | Retains the stream owner. |
| `add_noise` | Add noise in place. | `d_signal` (integer GPU address),<br />`signal_size` (complex-sample count),<br />`snr_db` (float, dB). | `None`. Modifies the signal buffer. | Uses the AWGN unit-power convention. See the C++ signal-processing reference. |

Native GPU buffers and streams must remain valid during execution. Ordinary Python OFDM and fading getters may return views that change after another run. Free-threaded Python getters return owned GPU snapshots. Synchronize external CUDA work before handing buffers to the model.
