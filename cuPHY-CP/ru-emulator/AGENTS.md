# ru-emulator - O-RU Emulator for Aerial System Validation

`ru-emulator` simulates the O-RU (Radio Unit) in an end-to-end test rig: it
terminates the ORAN fronthaul from `cuphycontroller`, replaying static I/Q
samples from test-vector files instead of live RF, and validates the received
downlink payloads (checksums, throughput/timing). Configurable for TDD and FDD
multicell scenarios. It is test framework, not production runtime (see
`cuPHY-CP/AGENTS.md`).

## Build variants

`ru_emulator/CMakeLists.txt` builds one source set three ways - a mode-specific
static library plus an executable on the same `main.cpp`:

- `ru_emulator` - normal build (`ru_emulator_common`).
- `ru_standalone` - functional-test build with `STANDALONE=1`
  (`ru_emulator_standalone_common`).
- `ru_debug` - UL-timing instrumentation with `RU_EM_UL_TIMERS_ENABLE=1`
  (`ru_emulator_debug_common`).

Keep compile definitions isolated per variant library; do not add them to the
shared source list.

## Configuration

YAML-driven: `config/` holds the emulator configs (`config.yaml`,
`config_2_PORT.yaml`, `config_40c.yaml`, `config_CA_ROYB.yaml`, plus
`ecpri_hdr_cfg.yaml` for eCPRI header setup).
`scripts/set_unique_mac_addresses.py` (with `mac_addresses.yaml`; NIC
hardcoded to `ens6f0`) rewrites `config/config.yaml` and every
`cuphycontroller_*.yaml` in `cuPHY-CP/cuphycontroller/config/` in place
via `yaml.dump`. Do not treat it as a per-port edit: it rewrites and
reformats each whole file.

`RU_Emulator::oam_init` (`ru_emulator/ru_emulator.cpp`) binds
`0.0.0.0:50052` only when `oam_cell_ctrl_cmd` is 1; every shipped config
sets 0, so the gRPC server stays down by default. testMAC's
`wait_for_ru_emulator` (`testMAC/testMAC/test_mac.cpp`) polls that port
only when `--ru_emulator_host` is set, then continues on timeout; the
ru-emulator never waits for testMAC. Leave the port at 50052 so it does
not collide with CuphyOAM's default 50051 - see `testMAC/AGENTS.md`.

## Testing

`tests/CMakeLists.txt` builds two binaries:

- `ru_emulator_test` - gtest suite over `utils.cpp` / `timing_utils.cpp`;
  registered with CTest under the `cuphy-cp` label, so it runs in the cuPHY-CP
  lane (see `cuPHY-CP/AGENTS.md` -> Testing). Note its CTest entry pins
  `GTEST_FILTER=-RUEmulatorTest.CalculateT0ToAWithDifferentFrames` to skip a
  pre-existing timing-assertion failure; drop the filter, do not extend it,
  once that bug is fixed.
- `compression_test` - a standalone `main()` benchmark (not gtest, not
  CTest-registered) timing the BFP beamforming-weight decompress/compare path.

System-level runs are script-driven as part of the
`ru-emulator -> cuphycontroller -> testMAC` chain (see `testMAC/AGENTS.md` ->
Building and testing).
