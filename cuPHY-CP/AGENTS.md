# cuPHY-CP - Control Plane

## Purpose

cuPHY-CP is the integrated control plane for NVIDIA Aerial's 5G L1 software
stack, bridging the 5G MAC layer to the GPU-accelerated cuPHY signal-processing
engine via three main components:

- **cuphydriver**: the PHY driver; manages GPU memory allocation, per-slot GPU
  task scheduling, IQ compression configuration, UL packet ordering, fronthaul
  I/O integration (aerial-fh-driver), and cell/worker lifecycle.
- **L2 adapter** (`cuphyl2adapter` / `scfl2adapter`): terminates the SCF FAPI
  MAC-PHY interface from L2 over nvIPC (which provides transport and memory
  buffers); handles both data path (TX_DATA / PDU transport) and control path
  (DL_TTI / UL_TTI scheduling); translates to the internal cuPHY API and the
  ORAN C-Plane.
- **Fronthaul driver** (`aerial-fh-driver`): implements the ORAN fronthaul
  interface (O-DU ↔ O-RU) using DOCA APIs to interface with the Mellanox NIC.

Also contains OAM and supporting libraries for slot commands and performance
metrics.

**Test framework (not production runtime):** `testMac` simulates the L2 MAC
layer; `ru-emulator` simulates the O-RU - both are for end-to-end Aerial
system validation only.

Key executables:

- `cuphycontroller_scf` (`cuphycontroller/examples/`): production cuPHY controller; full OAM, CUDA, DPDK, and PTP integration; the deployment artifact.
- `l2_adapter_cuphycontroller_scf` (`scfl2adapter/scf_app/cuphycontroller/`): lightweight scfl2adapter integration app; drives PHY via SCF FAPI without OAM/DPDK/CUDA profiling.

## Data flow (high level)

Per-slot tick: the `tti_gen` timer thread (`cuphyl2adapter/lib/nvPHY/nv_tick_generator.cpp`) fires each slot into `PHY_module::tick_received`, which sends SLOT.indication upstream to L2.
L2 replies with FAPI DL_TTI/UL_TTI/TX_DATA, dispatched by the SCF adapter `phy::` handlers (`scfl2adapter/lib/scf_5g_fapi/`), which translate the FAPI MAC-PHY interface to the internal cuPHY API and the ORAN C-Plane.
Those populate per-cell `slot_command` objects (`gt_common_libs/slot_command/.../slot_command.hpp`).
`PHY_module::process_phy_commands` hands each to the driver via `PHYDriverProxy::l1_enqueue_phy_work` -> `cuphydriver`.
The driver walks `sc->cells`, builds per-cell channel aggregates (`Phy*Aggr`) and schedules GPU L1 work + fronthaul TX (`aerial-fh-driver`).

## Key Files (read these first)

- `cuphydriver/include/cuphydriver_api.hpp` - PHY driver public API
- `cuphydriver/include/context.hpp` - driver context / state management
- `scfl2adapter/lib/scf_5g_fapi/scf_5g_fapi_phy.cpp` - SCF FAPI PHY-side message dispatch (`phy::on_msg`); `scf_5g_fapi.cpp` is only the factory/registration file.
- `gt_common_libs/slot_command/include/slot_command/slot_command.hpp` - slot
  command model
- `cuphycontroller/include` - controller wiring

## Invariants (never violate)

- `phydriver_handle` and `phydriverwrk_handle` are opaque `void*` handles. Never
  cast or dereference them outside the driver implementation.
- `l1_task_work_fn_t` callbacks receive the cell range
  `[first_cell, first_cell + num_cells)` and must not access cells outside that
  range.
- cuPHY-CP accesses all cuPHY functionality exclusively through the `libcuphy`
  C ABI (`cuphy_api.h`). Never include cuPHY internal headers directly.
- When the cuPHY API changes (e.g. a struct gains a new field), explicitly
  initialize the new member to a stable value at every call site in cuPHY-CP;
  do not rely on implicit zero-initialization or aggregation defaults.

## Patterns Specific to This Area

- Opaque-handle pattern: adapters hold `void*` (e.g. `PHYDriverProxy`), not the
  concrete `PhyDriverCtx*`. Adding `l1_*` functions to the C-style API is the
  correct extension point.

## Testing

Run inside the Aerial container (launch with `cuPHY-CP/container/run_aerial.sh`; for a
persistent detached container and attach workflow, see root `AGENTS.md` ->
Container -> Detached mode). cuPHY-CP
unit/integration tests carry the CTest label `cuphy-cp`. Configure a test
preset, build, then run the lane:

```bash
cmake --preset cicd-test-x86
cmake --build build-cicd-test-x86
ctest --preset cicd-test-x86        # runs the `cuphy-cp`-labelled tests
```

Sanitizer lanes (CPU-side: ASan/TSan) reuse the same label (`ctest --preset asan-x86-debug` /
`tsan-x86-debug`). FAPI-macro coverage varies by preset: the plain
`cicd-test-x86` / `-arm` presets build the SCF FAPI 10.04 macros OFF
(`SCF_FAPI_10_04` defaults OFF in the root `CMakeLists.txt`), and the only
*test* preset that turns them ON is `cicd-test-arm-perf` - which is ARM-only.
On x86 the 10.04 tests are still exercised via the direct `phase4-perf-x86_64`
preset (or any preset plus `-DSCF_FAPI_10_04=ON`): `ENABLE_TESTS` defaults ON,
so `test_scfl2adapter` builds and registers with CTest there. Net effect:
whether `#ifdef`-gated FAPI tests actually run depends on the lane, and
locally-green can differ from a given CI preset - see
`scfl2adapter/lib/scf_5g_fapi/AGENTS.md` for the gating.

The C-Plane test bench has a dedicated ARM lane: build preset
`cplane-test-bench-arm-perf` (configure preset `cicd-test-arm-perf`, target
`cplane_test_bench`), then `ctest --preset cplane-test-bench-arm-perf` (name
filter `^cplane_tb_`; `-4t4r` / `-mmimo` variants run one phase), or the
one-shot workflow preset of the same name. Its `cplane_tb_*` tests are
labelled `requires-tvs;cuphy-cp` and register in every `cicd-test-*` build
tree (the gate is `ENABLE_TESTS` + `AERIAL_METRICS`, ON in all three;
`ACAR_BUILD_ORAN_TESTS` is ARM-only but gates only `oran/`'s own unit
tests, not this bench). Among the test presets, only `asan-arm-debug` /
`tsan-arm-debug` exclude `requires-tvs`; `cicd-test-x86`, `cicd-test-arm`
and `cicd-test-arm-perf` all pick the bench up via `cuphy-cp` - 2 h timeout
each, test vectors required. The
`cuphy_cp_ctest` CI job runs `cicd-test-arm-perf`, so the bench runs on
merge trains. Pass `-LE requires-tvs` for a quick local run; that also skips
`testmac_core.copy_tv` and `testmac_core.unit_tests` (label `cuphy-cp;requires-tvs`),
so use `-R testmac_core` as the quick GPU check only with the full generated test
vector set (`copy_testmac_ctest_tv.sh` copies launch patterns `60` and `66c` from
`TESTVECTOR_DIR` or its default location). See
`tests/cplane_test_bench/AGENTS.md`.

## Subdirectory guides

- `scfl2adapter/lib/scf_5g_fapi/AGENTS.md`: SCF 5G FAPI library build, error
  handling (`SlotParseResult`), packed-struct/TLV invariants, C++ patterns, and
  the `test_scfl2adapter` test binary.
- `data_lake/AGENTS.md`: telemetry capture + E3/dApp streaming; `e3::StreamType`
  and `SharedMemoryHeader` are a wire/ABI contract with an out-of-tree consumer
  and no in-tree test.
- `e3agent-standalone/AGENTS.md`: standalone harness that runs the production
  E3 agent (staged from `data_lake/` via the `AERIAL_DATA_LAKE_DIR` override
  and a shadowing `data_lake.hpp` stub) without the RAN; synth vs replay data
  sources, the Docker/compose run flow, and the `E3RT` replay trace format.
- `gt_common_libs/README.md`: L2/MAC partner packaging guide for the nvIPC
  library (`pack_nvipc.sh` source-tarball flow);
  `gt_common_libs/nvIPC/AGENTS.md` documents the nvIPC shared-memory
  transport contract (primary/secondary roles, memory pools, ring
  semantics, message+data buffer split).
- `aerial-fh-driver/AGENTS.md`: ORAN fronthaul driver (O-DU ↔ O-RU C/U-plane
  data path); the `aerial-fh` shared library vs `fh_generator` app split,
  the mandatory DOCA/DPDK dependencies, and why the `ut_rmax` target and the
  unbuilt `aerial_fh_tests.cpp` are dormant (no live `cuphy-cp` coverage).
- `ru-emulator/AGENTS.md`: O-RU emulator for end-to-end validation; the
  normal/standalone/debug build variants, YAML configuration, and the
  `cuphy-cp`-labeled `ru_emulator_test` lane.
- `testMAC/AGENTS.md`: the `test_mac` L2 MAC emulator (SCF FAPI replay over
  nvIPC, launch patterns, `test_mac` invocation, `scripts/run_mac.sh`
  wrapper); test harness, not a production scheduler.
- `cuphydriver/AGENTS.md`: the PHY driver that orchestrates all GPU/FH work;
  the two caller paths into the `l1_*` API (`PHYDriverProxy` and the
  controller app), where the per-slot task functions live, and the
  `cuphydriver.unit_tests` lane.
- `cuphycontroller/AGENTS.md`: the controller app hosting the
  `cuphycontroller_scf` deployment artifact; `src/` compiled into three
  targets, L2-adapter config selection via `l2adapter_filename`, and the
  `test_cuphycontroller_config` tests that pin `ulpi_profiles.yaml`.
- `tests/cplane_test_bench/AGENTS.md`: C-Plane test bench; the
  fapi_source/testMAC + RU-emulator fixture stack, CSV pattern phases
  registered as `cplane_tb_4t4r/mmimo/nrsim` (serialized by a resource lock,
  labelled `requires-tvs`), and the `CPLANE_TB_SKIP_COPY` env knob.
- `tests/dlc_test_bench/AGENTS.md`: DL C-plane send-path bench (sibling of
  the C-Plane bench, with diverged forked helpers); not CTest-registered,
  manual runs via `run_all_pattern_tests.sh`, whose cleanup `git restore`s
  shared configs.
- `oran/AGENTS.md`: ORAN C/U-plane message-generation library (`aerial::oran`);
  FAPI->C-plane and C-plane->U-plane mapping, the bfw store, the PRIVATE DPDK
  link pattern, and the `oran_fapi_tests` lane gated by
  `ACAR_BUILD_ORAN_TESTS` (ARM presets only).
- `cuphyoam/AGENTS.md`: OAM service library `cuphyoamlib`; the P9/SCF FAPI
  gRPC contract in `proto/`, build-time proto codegen with system `protoc`,
  and the `ENABLE_YANG_PARSER` libyang dependency.
- `compression_decompression/AGENTS.md`: header-only `comp_decomp_lib` IQ
  compression (block-FP, fixed-point, uLaw, QAM packing) consumed by
  cuphydriver and the C-plane/order-kernel/DLC test benches.
