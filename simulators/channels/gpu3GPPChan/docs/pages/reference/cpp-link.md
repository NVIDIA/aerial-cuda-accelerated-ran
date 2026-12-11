# Link-Level

`tdlChan` and `cdlChan` take a pointer to their configuration, a `uint16_t` seed, and a CUDA stream. Both support full profiles `A` through `E`. Direct TDL configuration defaults to simplified profiles, which do not include E. The channels copy their configuration at construction. Caller-owned input buffers must remain valid while in use.

## Functions

Functions are shared by both engines unless marked otherwise. Output buffers
are on the GPU unless explicitly described as host arrays. Complete stream
work before reading results on the host or releasing buffers.

| Function | Purpose | Inputs | Outputs | Notes |
| --- | --- | --- | --- | --- |
| `tdlChan` | Construct TDL | `tdlCfg` (`tdlConfig_t*`),<br />`randSeed` (`uint16_t`),<br />`strm` (`cudaStream_t`). All required. | A TDL channel object with internally allocated output buffers. | Copies configuration. Referenced input sample buffers remain caller-owned. |
| `cdlChan` | Construct CDL | `cdlCfg` (`cdlConfig_t*`),<br />`randSeed` (`uint16_t`),<br />`strm` (`cudaStream_t`). All required. | A CDL channel object with internally allocated output buffers. | Copies configuration. Referenced input sample buffers remain caller-owned. |
| `run` | Generate and process | `refTime0` (`double`, default `0.0` seconds),<br />`enableSwapTxRx` (`uint8_t`, default `0`),<br />`txColumnMajorInd` (`uint8_t`, default `0`). | `void`. Generates channel coefficients and processes configured transmit samples. | Swap: `0` DL, `1` UL. Input layout: `0` row-major, `1` column-major. `runMode` controls CFR outputs. |
| `setBatchTimes` | Set batch timing | `times` (`const std::vector<double>&`): batch first-sample offsets in seconds relative to the run reference time. | `void`. Updates batch timestamps. | Invalid count or timestamps throw `std::invalid_argument`. |
| `reset` | Reset fading state | None. | `void`. Regenerates channel random state. | Available on both engines. |
| `setTxSigIn` | Replace transmit input | `txSigIn` (`Tcomplex*`): caller-owned GPU input. | `void`. Updates the input pointer and copies the descriptor to GPU. | Keep the input buffer valid while in use. |
| `getTimeChan` | Access output | None. | `Tcomplex*`: GPU time-domain channel coefficients. | Layout: `[link, batch, ue_ant, bs_ant, tap]`. Output storage is channel-owned. |
| `getFirNzIdx` | Access output | None. | `uint16_t*`: GPU nonzero FIR tap indices. | Use with the sparse time-domain channel. Output storage is channel-owned. |
| `getFreqChanSc` | Access output | None. | `Tcomplex**`: Device array of device pointers, one per link. | Requires a run mode that generates subcarrier CFR. Output storage is channel-owned. |
| `getFreqChanScHostArray` | Access output | None. | `Tcomplex**`: Host array of device pointers, one per link. | The array is on the host. Its coefficient buffers are on the GPU. Output storage is channel-owned. |
| `getFreqChanPrbg` | Access output | None. | `Tcomplex*`: GPU PRB-group CFR coefficients. | Requires a run mode that generates PRB-group CFR. Output storage is channel-owned. |
| `getRxSigOut` | Access output | None. | `Tcomplex*`: GPU processed receive samples. | Available when configured input samples are processed. Output storage is channel-owned. |
| `getRxTimeAntPairSigOut` | Access output | None. | `Tcomplex*`: GPU receive samples per antenna pair. | Requires `saveAntPairSample`. Output storage is channel-owned. |
| `getTimeChanSize` | Inspect output size | None. | `uint32_t`: Total complex time-channel samples across all links. | Sample count, not bytes. |
| `getFreqChanScPerLinkSize` | Inspect output size | None. | `uint32_t`: Complex subcarrier-CFR samples per link. | Sample count, not bytes. |
| `getFreqChanPrbgSize` | Inspect output size | None. | `uint32_t`: Total complex PRB-group CFR samples across all links. | Sample count, not bytes. |
| `saveTdlChanToH5File` | Export TDL | `padFileNameEnding` (`const std::string&`, default empty): filename suffix. | `void`. Writes TDL channel diagnostics to HDF5. | TDL only. Requires a successful run for the current state. |
| `saveCdlChanToH5File` | Export CDL | `padFileNameEnding` (`const std::string&`, default empty): filename suffix. | `void`. Writes CDL channel diagnostics to HDF5. | CDL only. Requires a successful run for the current state. |
| `printGpuMemUseMB` | Inspect GPU memory | None. | `void`. Prints GPU memory accounting in MB. | Counts explicit channel allocations. Not a whole-device peak. |
| `printTimeChan` | Print diagnostics | `cid`,<br />`uid` (`uint16_t`, default `0`): cell and UE IDs.<br />`printLen` (`int`, default `10`): samples to print. | `void`. Prints time-channel coefficients. | Select an output enabled by the configuration. |
| `printFreqScChan` | Print diagnostics | `cid`,<br />`uid` (`uint16_t`, default `0`): cell and UE IDs.<br />`printLen` (`int`, default `10`): samples to print. | `void`. Prints subcarrier CFR. | Select an output enabled by the configuration. |
| `printFreqPrbgChan` | Print diagnostics | `cid`,<br />`uid` (`uint16_t`, default `0`): cell and UE IDs.<br />`printLen` (`int`, default `10`): samples to print. | `void`. Prints PRB-group CFR. | Select an output enabled by the configuration. |
| `printSig` | Print diagnostics | `cid`,<br />`uid` (`uint16_t`, default `0`): cell and UE IDs.<br />`printLen` (`int`, default `10`): samples to print. | `void`. Prints processed signal samples. | Select an output enabled by the configuration. |

For full D/E profiles, `kFactorDb` sets the optional whole-channel LOS-to-diffuse power ratio in dB. See [link-level channels](/user-guide/link-level-channels#los-k-factor) for valid values and simplified-profile restrictions.

## Link-level output controls

| Field | Value | Result |
| --- | --- | --- |
| `runMode` | `0` | Generate the time-domain channel and process configured transmit samples. |
| `runMode` | `1` | Generate the time-domain channel and PRB-group CFR. |
| `runMode` | `2` | Generate the time-domain channel plus subcarrier and PRB-group CFR. |
| `freqConvertType` | `0`, `1`, or `2` | Select the first, center, or last subcarrier of each PRB group. |
| `freqConvertType` | `3` or `4` | Average subcarriers, with frequency-ramp removal requested by `4`. |
| `procSigFreq` | `0` or `1` | Process transmit samples in the time or frequency domain. |

The available frequency conversion options depend on the chosen processing path. Check the selected processing path before enabling frequency-ramp removal.
