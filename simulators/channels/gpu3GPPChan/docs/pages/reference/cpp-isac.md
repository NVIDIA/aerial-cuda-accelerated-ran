# ISAC

ISAC reuses `statisChanModel` and the [System-Level API](/api-reference/cpp/system-level).
The constructor, `run`, `reset`, output getters and buffer-ownership rules are
the same. The differences are the sensing configuration, target/background
contributions, and effective output dimensions described below.

## Configuration differences

| Setting | ISAC selection | Purpose |
| --- | --- | --- |
| `SimConfig.link_sim_ind` | `0` | Use the system-level model. |
| `SystemLevelConfig.isac_type` | `1` | Enable monostatic sensing. `0` selects communication only. |
| `SimConfig.cpu_only_mode` | `1` | Run the supported CPU ISAC path. External output arrays reside in host memory. |
| `SystemLevelConfig.n_st`, `st_*` | Configure sensing-target count, placement, type and motion. | Generate UAV targets. Zero targets still permits the background channel. |
| `ExternalConfig.st_config` | Supply `StParam` entries for external sensing targets. | Provide explicit target geometry and properties. |
| `SystemLevelConfig.isac_disable_background` | `0` includes background. `1` excludes it. | Select combined or target-only output. |
| `SystemLevelConfig.isac_disable_target` | `0` includes targets. `1` excludes them. | Select combined or background-only output. |
| `SystemLevelConfig.isac_allocation_mode` | `0` grows and retains storage (default). `1` preallocates maximum cluster/path storage. | Set before channel construction; channel results are identical. |

Set both disable flags to `0` for combined target and background contributions.
For the full field definitions and defaults, see [Configuration](/api-reference/cpp/configuration#configuration-fields).

## Allocation policy

Set `SystemLevelConfig::isac_allocation_mode` before constructing the channel:

```cpp
SystemLevelConfig systemConfig{};
systemConfig.isac_type = 1;
systemConfig.isac_allocation_mode = 1;  // Preallocate maximum ISAC cluster/path capacity.
```

The `uint8_t` field accepts `0` (default, grow as needed and retain capacity) or
`1` (preallocate maximum capacity); other values are rejected at construction.
It applies to sensing-target cluster/ray/path storage and shared ISAC background
cluster storage. `SimConfig::internal_memory_mode` independently selects who
provides CIR/CFR output buffers. The allocation policy does not change channel
results or communication-only behavior.

Adaptive mode can allocate after a reset or LOS/NLOS transition, including the
first compatible update afterward. Preallocated mode reserves both target buffers
so compatible updates do not grow cluster/path storage. New-realization generation
and CIR rendering still use scratch allocations in either mode.

## Shared functions used for ISAC

Use the [System-Level function table](/api-reference/cpp/system-level#functions)
for the complete arguments and return types. These shared functions are
particularly relevant when configuring sensing output buffers.

| Function | Purpose | Inputs | Outputs | Notes |
| --- | --- | --- | --- | --- |
| `statisChanModel` | Construct the sensing model. | The same configuration pointers, seed and optional stream as System-Level, with the ISAC settings above. | A statistical channel model configured for sensing. | |
| `run` (system-level overload) | Generate the selected sensing contributions. | The same reference time, fading mode, selectors, mobility updates and output-buffer vectors as System-Level. | `void`. Updates state and fills configured CIR/CFR buffers. | Target and background paths contribute to the generated channel according to the disable flags. |
| `getEffectiveMaxTaps` | Determine CIR tap capacity. | None. | `uint32_t`: effective maximum tap count. | May exceed the communication-channel tap capacity. |
| `getEffectiveNBsAnt` | Determine the transmit dimension. | None. | `uint32_t`: effective BS antenna count. | Use the effective count when allocating sensing output buffers. |
| `getEffectiveNUeAnt` | Determine the receive dimension. | None. | `uint32_t`: effective receive antenna count. | Includes monostatic sensing expansion. |
| `getCirCoe` | Access generated CIR coefficients. | `cellIdx` (`uint32_t`, default `0`): position in the last run's active-cell order. | `Tcomplex*`: stored CIR coefficients. | CPU ISAC returns a host pointer. Use effective tap and antenna dimensions. |
| `getCirIndex` | Access normalized CIR delays. | `cellIdx` (`uint32_t`, default `0`): position in the last run's active-cell order. | `uint16_t*`: normalized delay indices. | Shape: `[active_ues, effective_max_taps]`. |
| `getCirNtaps` | Access active tap counts. | `cellIdx` (`uint32_t`, default `0`): position in the last run's active-cell order. | `uint16_t*`: nonzero tap counts. | One count per active link. |

The [System-Level output layouts](/api-reference/cpp/system-level#system-level-output-buffers)
also apply to ISAC. Allocate the effective tap and antenna dimensions rather
than assuming the physical BS/UE antenna counts are sufficient. In external-CIR
mode, supply coefficients, normalized delays and tap counts for every selected
cell with active UEs.

## Supported scope

The current implementation supports a single sensing cell, a co-located
transmitter and receiver, and UAV targets. Bistatic sensing, other target types,
GPU ISAC execution and antenna virtualization in monostatic ISAC are not
supported. See [Capabilities](/capabilities) for coverage and
[ISAC](/user-guide/integrated-sensing-and-communications) for model behavior.

Accuracy checks are documented in [ISAC phase 1](/calibration/isac#phase-1)
and [ISAC phase 2](/calibration/isac#phase-2).

For per-cell output getters, `cellIdx` is a selector position rather than a
physical cell ID. If the last run selected `activeCell = {1, 0}`, then
`getCirCoe(0)` returns cell 1's CIR and `getCirCoe(1)` returns cell 0's CIR.
The same ordering applies to the delay, tap-count and CFR getters. An empty
active-cell selection uses the default cell order.
