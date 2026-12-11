# System-Level

For sensing-specific configuration and output dimensions, see the
[ISAC API](/api-reference/cpp/isac), which reuses these functions.

Construct `statisChanModel` with pointers to `SimConfig`, `SystemLevelConfig`, `LinkLevelConfig`, and `ExternalConfig`, followed by a random seed and optional CUDA stream. A null stream lets the facade create one. The C++ object retains configuration pointers, so keep the configuration objects alive while the model uses them. The model is not copyable.

For system-level execution (`link_sim_ind = 0`), `LinkLevelConfig` does not configure the channel. It is used by the facade's separate link-level mode (`link_sim_ind = 1`), which maps its fields to a TDL or CDL model for one cell and one UE. See [channel configuration](/api-reference/cpp/configuration#linklevelconfig).

## Functions

| Function | Purpose | Inputs | Outputs | Notes |
| --- | --- | --- | --- | --- |
| `statisChanModel` | Construct | `sim_config` (`const SimConfig*`),<br />`system_level_config` (`const SystemLevelConfig*`),<br />`link_level_config` (`const LinkLevelConfig*`),<br />`external_config` (`const ExternalConfig*`),<br />`randSeed` (`uint32_t`),<br />`strm` (`cudaStream_t`, default `nullptr`). | A configured channel model. | Retains configuration pointers. A null stream creates an internal stream. |
| `run` (system-level overload) | Generate system-level channel | `refTime` (`double`, default `0.0` seconds),<br />`continuous_fading` (`uint8_t`, default `1`).<br />`activeCell`,<br />`activeUt`,<br />`utNewLoc`,<br />`utNewVelocity`. Output-buffer vectors `cir_coe`,<br />`cir_norm_delay`,<br />`cir_n_taps`,<br />`cfr_sc`,<br />`cfr_prbg`. All vectors default to empty. | `void`. Updates channel state and fills configured CIR/CFR buffers. | Selector, update and buffer types are listed below. A nonempty location update must include every UE. |
| `run` (link-level overload) | Generate link-level channel | `refTime0` (`double`, default `0.0` seconds),<br />`continuous_fading` (`uint8_t`, default `1`),<br />`enableSwapTxRx` (`uint8_t`, default `0`),<br />`txColumnMajorInd` (`uint8_t`, default `0`). | `void`. Runs the configured TDL/CDL facade path. | `continuous_fading` is unused by this overload. Swap: `0` DL, `1` UL. Input layout: `0` row-major, `1` column-major. |
| `reset` | New drop | None. | `void`. Regenerates channel state. | Starts a new channel drop. |
| `getCirCoe` | Access channel output | `cellIdx` (`uint32_t`, default `0`): position in the last run's active-cell order. | `Tcomplex*`: CIR coefficient buffer. | Host or device memory according to execution mode. Null when no system-level model exists. |
| `getCirIndex` | Access channel output | `cellIdx` (`uint32_t`, default `0`): position in the last run's active-cell order. | `uint16_t*`: Normalized CIR delay-index buffer. | Host or device memory according to execution mode. Null when no system-level model exists. |
| `getCirNtaps` | Access channel output | `cellIdx` (`uint32_t`, default `0`): position in the last run's active-cell order. | `uint16_t*`: Nonzero CIR tap counts per active link. | Host or device memory according to execution mode. Null when no system-level model exists. |
| `getFreqChanPrbg` | Access channel output | `cellIdx` (`uint32_t`, default `0`): position in the last run's active-cell order. | `Tcomplex*`: CFR buffer on PRB groups. | Null when the run mode does not provide PRB-group CFR. Null when no system-level model exists. |
| `getFreqChanSc` | Access channel output | `cellIdx` (`uint32_t`, default `0`): position in the last run's active-cell order. | `Tcomplex*`: CFR buffer on subcarriers. | Null when the run mode does not provide subcarrier CFR. Null when no system-level model exists. |
| `getEffectiveMaxTaps` | Inspect dimensions | None. | `uint32_t`: Effective CIR tap capacity. | May increase for ISAC. Returns zero without a system-level model. |
| `getNumActiveLinks` | Inspect dimensions | None. | `uint32_t`: Active-link count after the last run. | Use with the selected cell/UE outputs. Returns zero without a system-level model. |
| `getNBsAnt` | Inspect dimensions | None. | `uint16_t`: BS-side antenna count used by the model. | Effective STX count for monostatic ISAC, virtual port count with antenna virtualization, or physical communication count otherwise. Returns zero without a system-level model. |
| `getNUeAnt` | Inspect dimensions | None. | `uint16_t`: UE-side antenna count used by the model. | Effective SRX count for monostatic ISAC, virtual port count with antenna virtualization, or physical communication count otherwise. Returns zero without a system-level model. |
| `getEffectiveNBsAnt` | Inspect dimensions | None. | `uint32_t`: Effective BS antenna count. | Includes monostatic sensing expansion. Returns zero without a system-level model. |
| `getEffectiveNUeAnt` | Inspect dimensions | None. | `uint32_t`: Effective receive antenna count. | Includes monostatic sensing expansion. Returns zero without a system-level model. |
| `getNumSiteUtLinks` | Inspect dimensions | None. | `uint32_t`: Site-to-UE link count represented in host snapshots. | Distinct from the active sector-to-UE link count. Returns zero without a system-level model. |
| `getLinkParamsHost` | Inspect propagation | None. | `const LinkParams*`: Per-link large-scale parameters. | Model-owned host array, valid after a run until the next run or destruction. Null without a system-level model. |
| `getClusterParamsHost` | Inspect propagation | None. | `const ClusterParams*`: Per-link cluster parameters. | Model-owned host array, valid after a run until the next run or destruction. Null without a system-level model. |
| `getUtMobilitySnapshotsHost` | Inspect mobility | None. | `std::vector<UtMobilitySnapshot>`: UE locations, velocities and seam-crossing flags, returned by value. | Empty without a system-level model. |
| `setLosOverride` | Override LOS | `losInd` (`const uint8_t*`): `0` NLOS, `1` LOS, `255` model draw.<br />`nLinks` (`size_t`): array length. | `bool`: whether accepted or cleared. | One entry per site-to-UE link. Null pointer with zero count clears overrides. False without a system-level model. |
| `dump_los_nlos_stats` | Export LOS state | `los_nlos_stats` (`float*`, default `nullptr`): caller-allocated host output. | `void`. Fills `[total_cells, n_ut]` with LOS indicators. | Null output is a no-op. Cells are site sectors. |
| `dump_pl_sf_stats` | Export path loss | `pl_sf` (`float*`): host output.<br />`activeCell`,<br />`activeUt` (`const std::vector<uint16_t>&`, default empty). | `void`. Writes path-loss and shadow-fading gain in dB to `[selected_cells, selected_ues]`. | Empty selectors include all cells or UEs. Values are `-(pathloss - shadow_fading)`. |
| `dump_pl_sf_ant_gain_stats` | Export propagation gain | `pl_sf_ant_gain` (`float*`): host output.<br />`activeCell`,<br />`activeUt` (`const std::vector<uint16_t>&`, default empty). | `void`. Writes path loss, shadowing and antenna gain to `[selected_cells, selected_ues]`. | Antenna gain is per element. Array gain is excluded. Empty selectors include all. |
| `dump_topology_to_yaml` | Export topology | `filename` (`const std::string&`): output path. | `void`. Writes topology YAML. | System-level diagnostic. |
| `saveSlsChanToH5File` | Export channel | `filenameEnding` (`std::string_view`, default empty): filename suffix. | `void`. Writes channel diagnostics to HDF5. | System-level diagnostic. |

## System-level run arguments

| Argument | Type | Meaning |
| --- | --- | --- |
| `activeCell` | `const std::vector<uint16_t>&` | Selected cell IDs. Empty selects all cells. |
| `activeUt` | `const std::vector<std::vector<uint16_t>>&` | UE IDs per selected cell. Empty selects all UEs. A nonempty outer vector must match the selected cell count. |
| `utNewLoc` | `const std::vector<Coordinate>&` | Empty, or one location per UE. |
| `utNewVelocity` | `const std::vector<float3>&` | Empty, or velocity updates for the first entries in UE order, at most one per UE. |
| `cir_coe`, `cfr_sc`, `cfr_prbg` | `const std::vector<Tcomplex*>&` | Caller-provided output pointers per active cell when external storage is required. |
| `cir_norm_delay`, `cir_n_taps` | `const std::vector<uint16_t*>&` | Caller-provided normalized-delay and tap-count output pointers per active cell when external CIR storage is required. |

`internal_memory_mode` determines who supplies CIR and CFR storage. Mode `0` uses external CIR and CFR. Mode `1` keeps CIR internally and uses external CFR. Mode `2` keeps both internally. External arrays reside in host memory in CPU-only mode and device memory in GPU mode. Use the effective counts when allocating output buffers and follow the synchronization and buffer-lifetime requirements of the calling interface.

## System-level output buffers

With the default `optional_cfr_dim=0`, output arrays are provided per active cell. Their dimensions depend on the active UE count for that cell.

| Output | Shape | Contents |
| --- | --- | --- |
| `cir_coe` | `[active_ues, snapshots, ue_antennas, bs_antennas, max_taps]` | Complex CIR coefficients. |
| `cir_norm_delay` | `[active_ues, max_taps]` | Normalized delay indices. |
| `cir_n_taps` | `[active_ues]` | Number of nonzero taps per active link. |
| `cfr_sc` | `[active_ues, snapshots, ue_antennas, bs_antennas, n_subcarriers]` | CFR on subcarriers when enabled. |
| `cfr_prbg` | `[active_ues, snapshots, ue_antennas, bs_antennas, n_prbg]` | CFR on PRB groups when enabled. |

For `cfr_sc`, `n_subcarriers` is `n_prb * 12` in run modes 2 and 3, or `fft_size` in run mode 4. Setting `optional_cfr_dim=1` moves the frequency dimension before the antenna dimensions. Allocate the effective tap and antenna dimensions for the selected model, especially for sensing.

For per-cell output getters, `cellIdx` is a selector position rather than a
physical cell ID. If the last run selected `activeCell = {1, 0}`, then
`getCirCoe(0)` returns cell 1's CIR and `getCirCoe(1)` returns cell 0's CIR.
The same ordering applies to the delay, tap-count and CFR getters. An empty
active-cell selection uses the default cell order.
