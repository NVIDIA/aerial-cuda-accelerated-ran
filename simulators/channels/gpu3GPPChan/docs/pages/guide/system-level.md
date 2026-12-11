# System-Level

The system-level channel generates link realizations for a topology of sites, sectors and user terminals. UMa, UMi and RMa models are available in CPU and GPU modes. Large-scale propagation and small-scale fading feed per-link channel impulse and frequency responses. Optional sensing is described separately in [ISAC](/user-guide/integrated-sensing-and-communications).

## Supported capabilities

The model creates a wireless channel for links between base stations and user terminals. It can generate a topology or use externally supplied cell and UE locations, calculate propagation conditions, and update channel state over time. An application can use the resulting channel responses to simulate transmission through those links.

| Capability | Description |
| --- | --- |
| UMa, UMi and RMa scenarios | Model urban macro, urban micro and rural macro environments with configurable sites, sectors and users. |
| Large-scale propagation | Calculate line-of-sight (LOS) or non-line-of-sight conditions, path loss, shadow fading and outdoor-to-indoor penetration losses. |
| Small-scale fading | Generate multipath channel coefficients using the link's propagation and antenna settings. |
| Antenna panels | Configure base-station and UE arrays, polarization, antenna patterns and supported virtual antenna ports. |
| Mobility | Advance UE positions and channel state over time, with optional wrap-around for supported layouts. |
| Active-link selection | Select the cells and UEs for which CIR/CFR outputs are generated on each run. |
| Channel outputs | Generate channel impulse responses (CIRs) and, when selected, channel frequency responses (CFRs) on subcarriers and/or physical resource block groups (PRBGs). Inspect link and cluster parameters or save diagnostic data. |
| CPU and GPU execution | Run the system-level model in the selected execution mode. Available output modes have execution-specific restrictions. |

## From topology to channel

1. Configure the scenario, sites, sectors, users, carrier, antennas and random seed. The component's `simulators/channels/gpu3GPPChan/config/` folder contains example YAML configurations. See the [configuration guide](/api-reference/cpp/configuration) for their contents and the [API reference](/api-reference/cpp) for detailed configuration fields.
2. Construct the channel and generate topology and propagation state for a drop.
3. Advance channel state and, when enabled, mobility for each TTI.
4. Retrieve requested CIR/CFR outputs or link and cluster information.

The `sls_chan_ex` example reads YAML sections `system_level`, `simulation`, `antenna_panels`, `test_bench`, and optional `external_config`. It can select active cell and UE links. An HDF5 dump can contain topology, mappings, link and cluster parameters, and requested outputs.

## Initialization and channel evolution

When the system-level channel is constructed, it creates the topology and initializes the random state, large-scale propagation parameters, and cluster and ray parameters for the drop. Depending on the spatial-consistency level, the model generates spatial random fields or caches per-link random values. These values support correlated channel behavior as UEs move through the simulated environment.

On subsequent `run` calls, the model updates channel state at the requested reference time. Setting `continuous_fading` to `1` retains channel state for time-correlated evolution. Setting it to `0` regenerates the realization. The `enable_per_tti_lsp` setting controls periodic large-scale parameter updates. Calling `reset()` starts a new drop and regenerates the random state.

## Active-link selection

Select links at runtime by passing `activeCell` and `activeUt` to the C++ `run` method. `activeCell` lists cell IDs, and `activeUt` supplies a list of UE IDs for each selected cell in the same order. The Python API uses `active_cell` and `active_ut` for the same selection. The selection can change between calls.

For example, the following C++ call selects UEs 0 and 2 for cell 0 and UE 1 for cell 1. It assumes a topology containing those cells and UEs, CIR-only output (`run_mode = 0`), and internal CIR storage (`internal_memory_mode = 1` or `2`):

```cpp
model.run(0.0f, 1, {0, 1}, {{0, 2}, {1}});
```

If `activeCell` is empty, all cells are selected. If `activeUt` is empty, all UEs are selected for each selected cell. When both are provided, their outer lists must have the same length. When only `activeUt` is provided, it must contain one list per cell.

Selecting fewer links limits CIR/CFR generation and output storage to the requested links, which can reduce per-run work. The model still maintains topology and propagation state for the configured system. See the [C++ system-level API](/api-reference/cpp/system-level) and [Python native API](/api-reference/python/native) for buffer and selector requirements.

A `run()` reference time must be finite and nonnegative. Doppler integrates the previous velocity up to that time before applying a new velocity. Rewinding time starts a new phase epoch and redraws link state, so it does not reproduce the previous channel at that time.

When internally managed CIR/CFR output buffers grow, the old and replacement buffers coexist until allocation completes. Budget for both footprints, or run the maximum intended active selection first to establish retained capacity.

## Configuration

The system-level example reads a YAML file. The component's `simulators/channels/gpu3GPPChan/config/` folder contains examples for different scenarios and calibration cases.

| Section | Purpose |
| --- | --- |
| `system_level` | Scenario, sites, sectors, users, mobility, LOS and sensing settings |
| `simulation` | Carrier, bandwidth, execution, outputs and memory options |
| `antenna_panels` | BS, UE and sensing antenna geometry |
| `test_bench` | Example-runner seed, TTI count and run controls |
| `external_config` | Optional externally supplied geometry and settings |

See the [configuration guide](/api-reference/cpp/configuration) for example inputs and the [API reference](/api-reference/cpp) for configuration fields. For reproducible results, retain the full input, random seed and build options.

### Propagation and channel controls

The following settings are YAML keys in `system_level`. The C++ and Python APIs provide the corresponding fields in `SystemLevelConfig`.

| Setting | What it controls |
| --- | --- |
| `scenario`, `isd`, `n_site`, `n_sector_per_site`, `n_ut` | The propagation scenario, inter-site distance, site and sector counts, and number of users. |
| `ut_drop_option`, `ut_drop_cells`, `ut_cell_2d_dist` | How users are distributed, which cells can contain them, and the allowed user-to-serving-cell distance. |
| `optional_pl_ind` | Selects the standard path-loss equation with `0` or the optional equation with `1`, where applicable to the scenario and link conditions. |
| `o2i_building_penetr_loss_ind`, `o2i_car_penetr_loss_ind` | Select building and vehicle penetration loss settings. Available choices depend on the scenario. RMa accepts only disabled or low-loss building penetration. |
| `force_los_prob`, `force_indoor_ratio`, `force_ut_speed` | Override LOS probabilities, indoor ratio, or user speeds. LOS and speed pairs use `[indoor, outdoor]` order, speeds are in km/h, and `-1` selects defaults. |
| `allow_model_extrapolation` | Allow finite geometry outside scenario applicability with `1`, or enforce applicability limits with `0`. |
| `disable_pl_shadowing` | Set to `1` to disable path-loss and shadow-fading application. Set to `0` to calculate them. |
| `disable_small_scale_fading` | Set to `1` to disable small-scale fading. Set to `0` to calculate it. |
| `enable_propagation_delay` | Include or omit the link's propagation delay in the CIR. |
| `enable_per_tti_lsp` | Choose whether to update large-scale parameters each TTI: `0` disables periodic updates, `1` updates path loss, penetration and shadowing, and `2` updates all large-scale parameters. |

For example, to use optional path loss while retaining large-scale effects and disabling small-scale fading, set these fields in the `system_level` section of an existing YAML configuration:

```yaml
system_level:
  optional_pl_ind: 1
  disable_pl_shadowing: 0
  disable_small_scale_fading: 1
```

Keep the topology, simulation and antenna settings from a complete example when running `sls_chan_ex`.

### Execution and output controls

In the `simulation` section, set the carrier frequency, bandwidth, subcarrier spacing and output mode. Set `cpu_only_mode` to `0` for GPU execution or `1` for CPU execution. `run_mode` selects CIR-only or CIR and CFR output, and `internal_memory_mode` controls whether the model or the caller provides output storage. CPU execution does not support the full-FFT CFR option `run_mode: 4`.

The `antenna_panels` section defines the physical arrays, element patterns and polarization. Supported virtual antenna settings can combine physical elements into output ports. The `test_bench` section supplies example-runner options such as the random seed and number of TTIs.

See the [C++ API](/api-reference/cpp) and [Python native API](/api-reference/python/native) for field defaults, method inputs and output buffer details. The [system-level tutorial](/tutorials/cpp) shows how to run an example.

## Example configurations and calibration

The following files are in `simulators/channels/gpu3GPPChan/config/`. These files provide inputs for the system-level example.

| Configuration | Purpose |
| --- | --- |
| `statistic_channel_config.yaml` | General UMa configuration for running the system-level channel. |
| `statistic_channel_config_antVirtual.yaml` | UMa example with virtual antenna settings. |
| `statistic_channel_config_phase1.yaml` | UMa phase 1 calibration at 6 GHz, with small-scale fading disabled. |
| `statistic_channel_config_phase2.yaml` | UMa phase 2 calibration at 6 GHz, with small-scale fading enabled. |

The UMa calibration examples use 19 sites and 570 UEs. The calibration workflow uses a Release 18 parameter build for these cases. See [calibration results](/calibration/methodology) for the recorded comparisons and [Test Suite](/user-guide/testing/test-suite) for the build and run procedure. The [ISAC guide](/user-guide/integrated-sensing-and-communications#example-configurations-and-calibration) lists the UAV target and background configurations.

## Mobility and spatial consistency

The optional UE wrap-around uses a periodic hexagonal service map. The current implementation supports built-in 1-, 7-, and 19-site layouts and constrains external layouts. A wrapped image represents the geometry of a real cell rather than an extra transmitter. Continuous seam crossings retain the existing cluster/ray realization as a model approximation. See the source component's `examples/sls_chan/README.md` for layout requirements and update semantics.

Spatial consistency controls how large-scale random values are stored and sampled. Levels 0, 1, and 2 use per-link values, spatial grids with a shared indoor layer, and spatial grids with per-floor indoor layers, respectively. Level 0 does not provide spatial evolution of those draws. Reset regenerates drop state. See the [configuration guide](/api-reference/cpp/configuration) for memory implications.

## Inter-cell interference

The channel model creates one CIR/CFR per selected real sector-to-UE link. It
does not choose a serving cell, schedule PRBs, assign transmit power, or sum
interference. A caller performs that last step for sectors that overlap in
time and frequency:

```text
I(u, r) = sum over scheduled non-serving sectors c and layers l of
          P(c, r, l) * |w(u)^H * H(c, u, r) * v(c, r, l)|^2

SINR(u, r) = S(u, r) / (I(u, r) + N(u, r))
```

Use the per-sector CFR (`getFreqChanPrbg()` or `getFreqChanSc()`) for a
beamforming-aware calculation. For a large-scale-only estimate, use
`dump_pl_sf_ant_gain_stats()` and sum received powers in linear units. Do not
apply path loss a second time when using the generated CIR/CFR: it is already
contained in the channel coefficients.

For cuPHY receiver experiments and cuMAC scheduler integration, see
[Aerial integration](/architecture#aerial-integration).
