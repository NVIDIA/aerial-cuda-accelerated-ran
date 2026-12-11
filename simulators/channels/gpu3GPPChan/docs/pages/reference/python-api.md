# Python wrapper API

The `gpu3gppchan` package provides high-level Python wrappers for link-level fading and system-level channel generation. The wrappers manage native model objects and CUDA streams. For direct access to native configuration, buffers, and streams, see [Python native bindings](/api-reference/python/native).

| Function | Purpose | Inputs | Outputs | Notes |
| --- | --- | --- | --- | --- |
| `TdlChannelConfig` | Configure a TDL channel. | Optional configuration fields and defaults listed below. | A `TdlChannelConfig` object. |  |
| `CdlChannelConfig` | Configure a CDL channel and its antenna arrays. | Optional configuration fields and defaults listed below. | A `CdlChannelConfig` object. |  |
| `FadingChannel` | Construct a link-level signal processor. | TDL/CDL configuration and carrier, stream and noise settings. | A `FadingChannel` object. |  |
| `StatisticalChannel` | Construct a system-level channel wrapper. | Simulation, system-level, link-level and external configurations. Optional stream and seed. | A `StatisticalChannel` object. |  |
| `create_antenna_pattern` | Generate an antenna element pattern. | `ant_model`: `0` isotropic or `1` directional. | `(ant_theta, ant_phi)` lists in dB. | Lengths: 181 and 360. |

## Link-level channel configuration

`TdlChannelConfig` and `CdlChannelConfig` inherit these fields from `FadingChannelConfig`. The base class is abstract and is not instantiated directly. Both native channel constructors currently support full delay profiles A through E.

| Field | Default | Description |
| --- | --- | --- |
| `delay_profile` | `'A'` | TDL or CDL delay profile. |
| `delay_spread` | `30.0` | RMS delay spread in nanoseconds. |
| `max_doppler_shift` | `5.0` | Maximum Doppler shift in Hz. |
| `n_cell` | `1` | Number of cells. |
| `n_ue` | `1` | Number of UEs per cell. |
| `cfo_hz` | `0.0` | Carrier frequency offset in Hz. |
| `delay` | `0.0` | Propagation delay in seconds. |
| `save_ant_pair_sample` | `0` | Set to `1` to retain per-antenna-pair samples. |
| `rand_seed` | `0` | Random seed passed to the channel model. |
| `fractional_delays` | `False` | Preserve continuous path delays when enabled. |
| `k_factor_db` | `None` | Whole-channel LOS-to-diffuse power ratio in dB for full D/E. |

### `TdlChannelConfig`

In addition to the common fields, TDL provides the following settings:

| Field | Default | Description |
| --- | --- | --- |
| `n_bs_ant` | `1` | Number of base-station antennas. |
| `n_ue_ant` | `1` | Number of UE antennas. |
| `n_path` | `23` | Number of sinusoids used by the native TDL fading generator. |
| `use_simplified_pdp` | `False` | Select simplified A10/A30/B100/C300/D10/D30 profiles. TS 38.141 does not define a simplified TDL-E profile in the conformance profiles used here. Use `False` for full TDL-E as defined in TR 38.901, Table 7.7.2-5. See [specification references](/capabilities). |


For full D/E, `k_factor_db` accepts finite values from -100 to 100 dB. It is rejected for A–C and simplified TDL. See [link-level channels](/user-guide/link-level-channels#los-k-factor) for the power and delay scaling.

### `CdlChannelConfig`

CDL adds antenna-array geometry, ray settings, and optional per-link controls to the common fields.

| Field | Default | Description |
| --- | --- | --- |
| `bs_ant_size` | `(1, 1, 1, 2, 2)` | Base-station array dimensions. |
| `ue_ant_size` | `(1, 1, 2, 2, 1)` | UE array dimensions. |
| `bs_ant_spacing`, `ue_ant_spacing` | `(1.0, 1.0, 0.5, 0.5)` | Panel and element spacing in wavelengths. |
| `bs_ant_polar_angles` | `(45.0, -45.0)` | Base-station polarization angles in degrees. |
| `ue_ant_polar_angles` | `(0.0, 90.0)` | UE polarization angles in degrees. |
| `bs_ant_pattern`, `ue_ant_pattern` | `0` | Antenna pattern: `0` for isotropic, `1` for the 3GPP directional pattern. |
| `n_ray` | `20` | Number of rays per cluster. The implementation requires `20`. |
| `v_direction` | `(90.0, 0.0)` | UE direction as `(zenith, azimuth)` in degrees. `(90, 0)` is horizontal along +x. Speed is set independently by `max_doppler_shift`. |
| `desired_aod_deg`, `desired_aoa_deg`, `desired_zod_deg`, `desired_zoa_deg` | Empty lists | Optional per-link mean departure and arrival angles in degrees. |
| `desired_asd_deg`, `desired_asa_deg`, `desired_zsd_deg`, `desired_zsa_deg` | Empty lists | Optional per-link RMS angular spreads in degrees. |
| `external_pathloss_db` | Empty list | Optional per-link path-loss attenuation in dB. |

A three-element `v_direction` is deprecated. The third element is ignored and emits a `DeprecationWarning`.

Array dimensions use the order `(M_g, N_g, M, N, P)`. Three-element `(M, N, P)` inputs are accepted and normalized to a single panel. Spacing accepts four values `(d_g_h, d_g_v, d_h, d_v)` or two element-spacing values `(d_h, d_v)`. The `n_bs_ant` and `n_ue_ant` properties return the product of the corresponding array dimensions.

Each optional per-link list must be empty or contain `n_cell * n_ue` finite values, ordered by `cell_index * n_ue + ue_index`. Zenith angles must be in `[0, 180]` degrees. Angular spreads and path-loss values must be nonnegative. Path loss scales the complex channel coefficient by `10 ** (-pathloss_db / 20)`.

## `FadingChannel`

Construct `FadingChannel` with a TDL or CDL configuration. Constructor arguments are keyword-only.

| Argument | Default | Description |
| --- | --- | --- |
| `channel_config` | Required | `TdlChannelConfig` or `CdlChannelConfig`. |
| `n_sc` | `3276` | Number of subcarriers. |
| `numerology` | `1` | Numerology index from 0 to 6. |
| `n_fft` | `4096` | FFT size. The native channel requires `4096`. |
| `n_symbol_slot` | `14` | Number of leading symbols to simulate, from 1 to 14 for normal CP or 1 to 12 for extended CP. |
| `n_sc_prbg` | `48` | Number of subcarriers per PRB group. |
| `cp_type` | `0` | `0` selects normal CP. `1` selects extended CP, supported only for numerology 2. |
| `cuda_stream` | `None` | CUDA stream. A stream is created when omitted. |
| `disable_noise` | `False` | Set to `True` to omit AWGN noise addition. |

### Operations

| Function | Purpose | Inputs | Outputs | Notes |
| --- | --- | --- | --- | --- |
| `FadingChannel` (constructor) | Create a link-level signal-processing wrapper. | Keyword-only: `channel_config` (TDL/CDL configuration). Optional carrier, noise and stream settings listed above. | A `FadingChannel` object. |  |
| `run` | Apply fading and optional noise for one TTI. | Keyword-only: `freq_in` (NumPy/CuPy complex array),<br />`tti_idx` (nonnegative integer),<br />`snr_db` (float, dB),<br />`enable_swap_tx_rx=False`,<br />`input_stream=None`. | Frequency-domain receive array, with the same NumPy/CuPy array type as the input. | Input: `(n_cell, n_ue, n_tx_ant, n_symbol_slot, n_sc)`. Output replaces the transmit antenna dimension with `n_rx_ant`. |
| `__call__` | Run the channel through a callable object. | Same keyword arguments as `run`. | Same receive array as `run`. |  |
| `reset` | Regenerate channel state. | None. | `None`. |  |
| `get_channel_frequency_response` | Retrieve the generated CFR. | `granularity` (string, default `'subcarrier'`). Also accepts `'prbg'`. | NumPy `complex64` array. | Shape: `(n_cell, n_ue, n_symbol_slot, n_ue_ant, n_bs_ant, n_frequency)`. Generate the channel first. |

The input to `run()` has shape `(n_cell, n_ue, n_tx_ant, n_symbol_slot, n_sc)`. The returned array has shape `(n_cell, n_ue, n_rx_ant, n_symbol_slot, n_sc)`. NumPy inputs are transferred to the GPU and return NumPy outputs. CuPy inputs return CuPy outputs. `tti_idx` must be nonnegative and determines the slot reference time. Fading is evaluated at each useful OFDM symbol start, including cyclic-prefix and slot timing. `snr_db` is ignored when noise is disabled. Set `enable_swap_tx_rx=True` to swap transmit and receive roles.

The CFR output has shape `(n_cell, n_ue, n_symbol_slot, n_ue_ant, n_bs_ant, n_frequency)`. The final dimension is `n_sc` for subcarriers or `ceil(n_sc / n_sc_prbg)` for PRB groups. Generate the channel before retrieving its response.


## `StatisticalChannel`

`StatisticalChannel` wraps the system-level model. Construct it with keyword arguments `sim_config`, `system_level_config`, `link_level_config`, and `external_config`. The optional `cuda_stream` defaults to `None`, which creates a stream. `rand_seed` defaults to `0`. The configuration objects are described in [Python native bindings](/api-reference/python/native).

For system-level execution, `link_level_config` is accepted by the wrapper but does not configure the system-level channel. The native facade uses it for its separate link-level mode. See [channel configuration](/api-reference/cpp/configuration#linklevelconfig).

### Operations

| Function | Purpose | Inputs | Outputs | Notes |
| --- | --- | --- | --- | --- |
| `StatisticalChannel` (constructor) | Create a system-level wrapper. | Keyword-only: `sim_config`,<br />`system_level_config`,<br />`link_level_config`,<br />`external_config`.<br />`cuda_stream=None`,<br />`rand_seed=0`. | A `StatisticalChannel` object. |  |
| `run` | Generate the channel and write requested outputs. | Keyword-only reference time, fading mode, selectors, mobility updates and CIR/CFR buffers. Arguments and defaults are listed below. | `None`. Fills supplied arrays. | Per-cell shapes are listed below. |
| `__call__` | Run the channel through a callable object. | Same keyword arguments as `run`. | `None`. Fills supplied arrays. |  |
| `get_cir` | Copy internally stored CIR. | `cir_coe=None`,<br />`cir_norm_delay=None`,<br />`cir_n_taps=None`: output arrays. | `None`. Fills supplied arrays. | Requires internal CIR storage and an earlier run with explicit `active_ut` selectors. |
| `get_cfr` | Copy internally stored CFR. | `cfr_sc=None`,<br />`cfr_prbg=None`: output arrays. | `None`. Fills supplied arrays. | Requires memory mode 2 and an earlier run with explicit `active_ut` selectors. |
| `get_link_params_host` | Inspect propagation state. | None. | List of copied `LinkParams` snapshots. | One per site-to-UE link. |
| `get_cluster_params_host` | Inspect cluster state. | None. | List of copied `ClusterParams` snapshots. | One per site-to-UE link. |
| `get_ut_mobility_snapshots` | Inspect UE mobility. | None. | List of copied `UtMobilitySnapshot` objects. | Includes locations, velocities and seam-crossing flags. |
| `set_los_override` | Override LOS state. | `los_ind`: array of `1` LOS, `0` NLOS or `255` model draw. | `None`. | One value per site-to-UE link. |
| `clear_los_override` | Clear LOS overrides. | None. | `None`. |  |
| `dump_los_nlos_stats` | Export LOS state. | `los_nlos_stats=None`: optional output array. | `None`. Fills a supplied array. | Shape: `(total_cells, n_ut)`. No output array means no write. |
| `dump_pl_sf_stats` | Export path loss and shadow fading. | `pl_sf`: output array.<br />`active_cell=None`,<br />`active_ut=None`. | `None`. Fills `pl_sf` in dB. | Shape: `(selected_cells, selected_ues)`. |
| `dump_pl_sf_ant_gain_stats` | Export propagation gain including element gain. | `pl_sf_ant_gain`: output array.<br />`active_cell=None`,<br />`active_ut=None`. | `None`. Fills the output array in dB. | Same shape as path-loss output. Excludes array/beamforming gain. |
| `reset` | Start a new channel drop. | None. | `None`. Regenerates channel state. |  |

### Run inputs and outputs

`run()` uses keyword-only arguments. It returns `None` and writes requested results to the supplied arrays.

| Argument | Default | Description |
| --- | --- | --- |
| `ref_time` | `0.0` | Channel reference time in seconds. |
| `continuous_fading` | `1` | Select continuous (`1`) or discontinuous (`0`) fading. |
| `active_cell` | `None` | Active cell IDs. An omitted selector selects all cells. |
| `active_ut` | `None` | UE-ID lists aligned with the active cells. An omitted selector selects all UEs. |
| `ut_new_loc` | `None` | UE locations with shape `(n_ut, 3)`. A supplied array must include every UE. |
| `ut_new_velocity` | `None` | UE velocities with shape `(n_ut, 3)`. |
| `ut_update_stream` | `None` | Stream that produced the mobility-update arrays. |
| `cir_coe`, `cir_norm_delay`, `cir_n_taps` | `None` | Per-active-cell output arrays for CIR coefficients, normalized delays, and tap counts. |
| `cfr_sc`, `cfr_prbg` | `None` | Per-active-cell output arrays for subcarrier and PRB-group CFR. |

For the default `optional_cfr_dim=0`, the output shapes for each active cell are:

| Output | Shape |
| --- | --- |
| `cir_coe` | `(active_ues, snapshots, ue_antennas, bs_antennas, max_taps)` |
| `cir_norm_delay` | `(active_ues, max_taps)` |
| `cir_n_taps` | `(active_ues,)` |
| `cfr_sc` | `(active_ues, snapshots, ue_antennas, bs_antennas, n_subcarriers)` |
| `cfr_prbg` | `(active_ues, snapshots, ue_antennas, bs_antennas, n_prbg)` |

For `cfr_sc`, `n_subcarriers` is `n_prb * 12` in run modes 2 and 3, or `fft_size` in run mode 4. The output arrays must satisfy the selected memory mode and native buffer contract. `get_cir()` requires `internal_memory_mode` 1 or 2. `get_cfr()` requires mode 2. Both getters require a preceding `run()` with explicit `active_ut` selectors. See the [system-level API](/api-reference/python/native#statischanmodel) and [system-level guide](/user-guide/system-level-channel#active-link-selection) for selection and ownership details.

The path-loss statistics output uses shape `(selected_cells, selected_ues)`. Omitted selectors use all cells or UEs. `dump_pl_sf_stats()` reports `-pathloss + shadow_fading` in dB. The antenna-gain variant adds per-element gain and does not include array or beamforming gain.

## Antenna-pattern helper

Import `create_antenna_pattern` from `gpu3gppchan.channel_config`.

| Function | Purpose | Inputs | Outputs | Notes |
| --- | --- | --- | --- | --- |
| `create_antenna_pattern` | Generate an antenna element pattern. | `ant_model` (integer): `0` isotropic or `1` directional. | `(ant_theta, ant_phi)`: two lists of 181 and 360 values in dB. | Other selections raise `ValueError`. Supply custom arrays directly for a direct pattern. |
