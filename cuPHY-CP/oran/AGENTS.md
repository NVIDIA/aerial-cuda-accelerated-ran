# oran - ORAN C/U-Plane Message Generation Library

## Purpose

`oran` builds the O-RAN fronthaul C-plane and U-plane message content for the
Aerial L1 stack: it maps SCF FAPI scheduling messages to ORAN C-plane
sections/extensions and derives U-plane payloads, including beamforming-weight
handling and IQ compression (modulation-compression) parameters. It is a
STATIC library (`oran`, alias `aerial::oran`, namespace `aerial::oran`) consumed by `cuphydriver`
(PRIVATE link) and the C-plane test bench.

## Behavior inspection

Start with the default `ENABLE_FAPI_STORE_REPLAY=ON` build and trace the
store-replay dispatch in `cuPHY-CP/cuphyl2adapter/lib/nvPHY/`.
`cuphycontroller_scf` sets `fapi_to_cplane_direct` from that build macro:
`true` when ON, `false` when OFF. It is not an independent YAML option
(see `cuPHY-CP/cuphycontroller/examples/cuphycontroller_scf.cpp`). Check the
build configuration and driver initialization before following legacy L2A
or C-plane handlers; do not infer the active path from their presence alone.

## Layout

- `lib/src/` - the library: `cplane_generator.cpp` / `cplane_message.cpp`
  (C-plane packet assembly), `fapi_to_cplane{,_dl,_ul}.cpp` (FAPI -> C-plane
  mapping), `cplane_to_uplane.cpp` (C-plane -> U-plane derivation),
  `bfw_store.cpp` / `bfw_utils.cpp` (beamforming-weight store), the
  per-channel utils (`ssb_`, `pdcch_`, `prach_`, `srs_`, `csi_rs_`,
  `pmi_beam_`, `modcomp_`), plus `numerology.cpp`, `tlv_helpers.cpp`, and
  `dpdk_buf.cpp`.
- `lib/include/oran/` - public headers, including `oran_common.hpp` (the
  strong types `CellId`, `AntennaPortId` and `FrequencyKhz`, their literals,
  `INVALID_ORAN_CELL_ID`, `as_bit_index` and `from_fapi_msg`).
- `tests/` - the gtest lane (see Testing).

## Build

- **The library links DPDK PRIVATE**, yet its public
  `cplane_generator.hpp` includes `<rte_ether.h>`, so every consumer must wire
  DPDK itself. Inside `oran/`, call `target_link_dpdk(<tgt> PRIVATE)` (defined
  in `oran/cmake/Dpdk.cmake`, only in scope under `oran/`) as `tests/` does;
  outside consumers must supply DPDK include/link dirs themselves (the C-plane
  bench adds `${DPDK_INCLUDE_DIRS}` as SYSTEM includes plus
  `${DPDK_LIBRARY_DIRS}`).
- The target links `sdk::warnings`/`sdk::options`; warnings are errors here.

## Logging

- oran logs only through nvlog (`NVLOG*_FMT`), using four tags: `ORAN` (750),
  `ORAN.CPLANE` (751), `ORAN.BUFFER` (752) and `ORAN.FAPI` (753). They are
  registered in `cuPHY/nvlog/include/nvlog_fmt.hpp` and
  `cuPHY/nvlog/config/nvlog_config.yaml`; `NVLOG_TAG_BASE_ORAN` is in `nvlog.h`.
  `ORAN` is only the module base id: no call site uses it, and nvlog has no tag
  hierarchy, so set `shm_level` on 751-753.
- Set levels per tag with `shm_level` in `nvlog_config.yaml` (6 = debug).
  `NVLOGE_FMT` errors are not tag-gated.
- The tag follows the source file, not the message's domain: `fapi_to_cplane*.cpp`
  mostly logs with `ORAN.CPLANE` even for FAPI parse errors, and `ORAN.FAPI` is
  used in a few files (`bfw_utils`, `prach_utils`, `pmi_beam_utils`, parts of
  `fapi_to_cplane`/`fapi_to_cplane_ul`). Raising `ORAN.FAPI` alone does not show
  every FAPI-related message.
- **Host contract**: the process must call `nvlog_fmtlog_init` (a `nullptr` yaml
  is fine) before the first oran call. Without it `g_nvlog_component_levels`
  stays zero (= `fmtlog::VEB`), every debug gate passes, `cplane_debug_enabled()`
  returns true (a per-slot debug walk in the deadline path), and nothing drains
  the log queue.
- The tag constants (`log_tag::CPLANE`, ...) live in the private
  `lib/src/oran_log.hpp`. **Public headers under `lib/include/` must not include
  nvlog or use `NVLOG*`**: consumers can compile without `NVIPC_FMTLOG_ENABLE`,
  where those macros expand differently. Public headers only provide
  `fmt::formatter`s for `PrbChunk`, `PortMaskConfig` and `PrachConfig`.
- Logging is asynchronous: arguments are copied into a ring buffer and formatted
  later by a collector thread. `std::string_view`, `std::string` and
  `const char*` arguments are deep-copied and are safe. A raw pointer to an
  object (`T*`, other than `char*` and `void*`) is **not**: fmtlog dereferences
  it at format time, so the pointee must outlive the log call. Log the address
  as an integer or the value instead. `std::span` is copied shallowly (pointer
  plus size) and also dangles; logging one is a compile error (`oran_log.hpp`).
  Log `.size()` or the elements.
- Values used only by log calls are marked `[[maybe_unused]]`: with
  `NVIPC_FMTLOG_ENABLE=OFF` the log macros expand to nothing, and the build
  would otherwise fail on unused variables and parameters.
- `tests/dpdk_env.cpp` calls `nvlog_fmtlog_init`, raises the oran tags to debug
  and checks that the binary shares nvlog's level array. Output goes to
  `/tmp/oran_unit_tests_<pid>.log`.

## Testing

- One gtest binary, `oran_fapi_tests` (alias `aerial::oran_fapi_tests`), built
  from `tests/` only when `ENABLE_TESTS AND ACAR_BUILD_ORAN_TESTS`. It also
  holds the `oran_common.hpp` strong-type tests (`oran_common_tests.cpp`) and
  links the helper library `fapi_test_helpers` (alias
  `aerial::fapi_test_helpers`).
  `ACAR_BUILD_ORAN_TESTS` defaults OFF (declared in
  `aerial_common/CMakeLists.txt`); in `CMakePresets.json` only
  `cicd-test-arm` (and the ARM presets inheriting it) turns it ON, so an x86
  configure silently skips this lane.
- It registers as a single CTest entry `oran_fapi.all_tests` with labels
  `parallel;cuphy-cp;oran_lib` - filter with `-L oran_lib` or `-R oran_fapi`.
- This lane is distinct from the C-plane test bench
  (`tests/cplane_test_bench/`): the bench is NOT gated by
  `ACAR_BUILD_ORAN_TESTS`.
