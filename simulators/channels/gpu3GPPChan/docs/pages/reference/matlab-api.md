# MATLAB and Octave API

The MEX interfaces use persistent channel handles. Create a channel, call `run` for each reference time, then destroy the handle. Call the gateways on the MATLAB or Octave main thread because their registries are not synchronized.

| Function | Purpose | Inputs | Outputs | Notes |
| --- | --- | --- | --- | --- |
| `mex_tdl_chan` — `create` | Create a persistent channel. | `nCell`,<br />`nUe`,<br />`nBsAnt`,<br />`nUeAnt`,<br />`delayProfile`,<br />`delaySpread`,<br />`maxDopplerShift`,<br />`scSpacingHz`,<br />`randSeed`. Optional trailing `kFactorDb`. | `h`: persistent channel handle. | Antenna-array dimensions and units are listed below. |
| `mex_tdl_chan` — `run` | Generate the channel. | `h`,<br />`refTime` (seconds). | `cir`: complex double array. Optional `info` struct with dimensions and timing. | CIR layout: `[tap, bsAnt, ueAnt, batch, link]`. |
| `mex_tdl_chan` — `save_h5` | Export channel diagnostics. | `h`. Optional filename suffix. | No return value. Writes HDF5. |  |
| `mex_tdl_chan` — `destroy` | Release one channel. | `h`. | No return value. |  |
| `mex_tdl_chan` — `destroy_all` | Release all channels in this gateway. | None. | No return value. |  |
| `mex_cdl_chan` — `create` | Create a persistent channel. | `nCell`,<br />`nUe`,<br />`bsAntSize`,<br />`ueAntSize`,<br />`delayProfile`,<br />`delaySpread`,<br />`maxDopplerShift`,<br />`scSpacingHz`,<br />`randSeed`. Optional trailing `kFactorDb`. | `h`: persistent channel handle. | Antenna-array dimensions and units are listed below. |
| `mex_cdl_chan` — `run` | Generate the channel. | `h`,<br />`refTime` (seconds). | `cir`: complex double array. Optional `info` struct with dimensions and timing. | CIR layout: `[tap, bsAnt, ueAnt, batch, link]`. |
| `mex_cdl_chan` — `save_h5` | Export channel diagnostics. | `h`. Optional filename suffix. | No return value. Writes HDF5. |  |
| `mex_cdl_chan` — `destroy` | Release one channel. | `h`. | No return value. |  |
| `mex_cdl_chan` — `destroy_all` | Release all channels in this gateway. | None. | No return value. |  |
| `mex_sls_chan` — `create` | Create a persistent system-level channel. | `configFile` (YAML path),<br />`randSeed`. | `h`: persistent channel handle. |  |
| `mex_sls_chan` — `run` | Generate the system-level channel. | `h`,<br />`refTime` (seconds). | `cir_coe` (complex double), `cir_delay` and `cir_ntaps` (`uint16`), optional `info` struct. | Coefficient layout: `[tap, bsAnt, ueAnt, snapshot, activeLink]`. |
| `mex_sls_chan` — `dump_pl_sf` | Export path loss and shadow fading. | `h`. | Double matrix `pl_sf` in dB. | Shape: `[nCell, nUt]`. |
| `mex_sls_chan` — `dump_pl_sf_ant_gain` | Export propagation gain including element gain. | `h`. | Double matrix `pl_sf_ant_gain` in dB. | Shape: `[nCell, nUt]`. Excludes array/beamforming gain. |
| `mex_sls_chan` — `save_h5` | Export channel diagnostics. | `h`. Optional filename suffix. | No return value. Writes HDF5. |  |
| `mex_sls_chan` — `destroy` | Release one channel. | `h`. | No return value. |  |
| `mex_sls_chan` — `destroy_all` | Release all channels in this gateway. | None. | No return value. |  |

## Inputs and outputs

| Value | Meaning |
| --- | --- |
| `delayProfile` | Full TDL or CDL profile `A` through `E`. |
| `kFactorDb` | Optional trailing scalar for full D/E. Sets the whole-channel LOS-to-diffuse power ratio in dB. Omit it to use tabulated powers. |
| `delaySpread`, `maxDopplerShift`, `scSpacingHz` | Delay spread in nanoseconds, Doppler in Hz, and subcarrier spacing in Hz. |
| `bsAntSize`, `ueAntSize` | Five-element antenna dimensions `[M_g, N_g, M, N, P]`. |
| `refTime` | Reference time for channel generation, in seconds. |
| TDL/CDL `cir` | Complex array indexed as `[tap, bsAnt, ueAnt, batch, link]`. |
| SLS `cir_coe` | Complex array indexed as `[tap, bsAnt, ueAnt, snapshot, activeLink]`. |
| SLS `cir_delay`, `cir_ntaps` | Normalized delay indices and active tap counts. |
| `info` | Information about the generated channel and timing. Available fields depend on the gateway. |

For build and runtime setup, see the [MATLAB and Octave guide](/installation#matlab-and-octave). The [tutorial](/tutorials/matlab) shows a complete TDL call sequence.
