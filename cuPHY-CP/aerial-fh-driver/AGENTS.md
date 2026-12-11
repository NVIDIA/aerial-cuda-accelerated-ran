# aerial-fh-driver - ORAN Fronthaul Driver

Implements the ORAN fronthaul interface (O-DU ↔ O-RU) for the Aerial L1 stack:
it (de)packetizes eCPRI C-plane/U-plane traffic to/from the RU (or
`ru-emulator`), per a subset of O-RAN.WG4.CUS.0-v05.00, using DPDK/DOCA to
drive the Mellanox NIC. See the repo-root `AGENTS.md` slot data-flow for where
it sits in the per-slot spine.

## Layout

- `lib/` - fronthaul library implementation (`fronthaul.hpp`, `peer.hpp`,
  ...).
- `include/aerial-fh-driver/` - public headers (`api.hpp`, `oran.hpp`,
  `packet_stats.hpp`, `doca_structs.hpp`, ...).
- `app/fh_generator/` - `fh_generator` executable: an O-RAN fronthaul traffic
  generator built on the `aerial-fh` library; transmits C-plane/U-plane
  packets on configured eCPRI flows and runs in either DU or RU mode (see its
  `README.md`).
- `test_rmax/` - the `ut_rmax` gtest lane (see Testing below).
- `test/` - `aerial_fh_tests.cpp` unit tests. `test/CMakeLists.txt` is
  currently empty (license header only), so no binary is built from it; the
  `sudo -E ./test/ut` recipe in `README.md` is stale. The tests expect
  `UT_NIC` set to the NIC port's PCIe address.
- `scripts/` - `phy_latencies` and `rx_pcap_capture` tooling; `docs/` holds
  the Doxygen config (doc generation is disabled in `CMakeLists.txt`).

## Build

- Targets: `aerial-fh` (SHARED library; CMake project `aerial-fh`) and the
  header-only `oran_h` (alias `aerial-fh::oran_h`). Built as part of cuPHY-CP.
- **DOCA is mandatory:** configure FATAL_ERRORs when `DOCA_PATH` is unset; the
  build defines `DOCA_ALLOW_EXPERIMENTAL_API` and defaults
  `ENABLE_DOCA_GPU_COMM=ON`.
- `aerial-fh` links `CUDA::cudart`/`CUDA::cuda_driver`, `nvlog`,
  `cuphyoamlib`, `app_config`, `slot_command`, `cuphy_pti`, `aerial_utils`,
  and `cuda_driver_utils`, plus the DPDK and DOCA libraries.

## Testing

- `ut_rmax` (`test_rmax/`): guarded by `ENABLE_RIVERMAX AND ENABLE_TESTS`, and
  CTest-registered via `gtest_discover_tests` with the `cuphy-cp` label only
  when `GTEST_POPULATE_CMAKE_TESTS` is also ON. **No preset or `option()` in
  the tree sets `ENABLE_RIVERMAX`**, so this lane is not built by any current
  preset (and `AERIAL_FH_MOCKED_TARGET`, which it links, is never assigned) -
  treat it as dormant rather than as live coverage.
- `test/aerial_fh_tests.cpp` has no CMake target (see Layout); it is not part
  of any CTest lane.
- Practically, this subsystem has **no automated test coverage in the
  `cuphy-cp` lane**; changes here are exercised through the end-to-end
  `ru-emulator` / `testMAC` rigs.
