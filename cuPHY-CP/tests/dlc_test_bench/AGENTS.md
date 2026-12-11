# dlc_test_bench - DL C-Plane Test Bench

## Purpose

gtest bench for the DL C-plane send path, sibling of `tests/cplane_test_bench`.
Per slot, testMAC-generated FAPI is turned into cell commands through a
`PhyDriverCtx`, pushed through the `aerial-fh` C-plane send path, and caught by
`MockPeer` (`sendCplaneUnitTest.hpp`) just before the NIC send. Each packet is
checked by an in-process RU emulator (`ru_emulator_verify_dl_cplane_content`),
and per-channel slot counts are asserted against testMAC's expected values. It
compiles the cuphycontroller sources (`cuphydriver.cpp`, `yamlparser.cpp`,
`ulpi_profile_parse.cpp`) directly. Test framework, not production runtime.

Unlike the C-Plane bench it is **not CTest-registered**: runs are manual by
design, driven by `run_all_pattern_tests.sh`.

`ru_emulator_wrapper.cpp` and `pcap_writer.cpp` here are forked copies that
have diverged from the C-Plane bench's files of the same name, and
`testmac_setup_service.cpp` exists only here. A fix to one bench's copy does
not reach the other: port it by hand.

## Build

Target `dlc_test_bench`, built in any tree with `ENABLE_TESTS` and
`AERIAL_METRICS` on. It provides its own `main()` (links `gtest`, not
`gtest_main`), so a new test file must not add `gtest_main`. Build with
`run_all_pattern_tests.sh -b` (runs `build_aerial_sdk.sh --preset perf
--build_dir "$BUILD_DIR" --targets dlc_test_bench`) or any preset build.

## Running

`run_all_pattern_tests.sh` is the entry point; `--help` is authoritative. It
reads one pattern per line (`#` comments ignored) from
`test_patterns_4t4r.csv`, `test_patterns_mmimo.csv`, and
`test_patterns_nrsim.csv`, and wraps each pattern in the phase4 setup scripts
(`copy_test_files.sh`, `setup1_DU.sh`, `setup2_RU.sh`, `test_config*.sh`)
before running `sudo -E dlc_test_bench -p <pattern>`.

- No flags: runs the 4T4R and mMIMO phases with cleanup, without building.
  `-4`, `-m`, `-n` select phases (they combine), `-b/--build` builds first,
  `-c/--cleanup` forces cleanup, `--skip-copy` skips the test-vector copy.
- Cleanup runs `git restore` on the shared cuphycontroller, ru-emulator,
  testMAC, and nvlog YAMLs plus `testVectors/cuPhyChEstCoeffs.h5` (or copies
  them into `$CUBB_HOME` when that differs from `$cuBB_SDK`). A default run
  discards uncommitted edits to those files, so commit or stash first.
- The binary is looked up at `$cuBB_SDK/$BUILD_DIR/...`, with `BUILD_DIR`
  defaulting to `build.$(uname -m)` (not the C-Plane bench's
  `build.perf.<arch>`). Set `BUILD_DIR` when the bench was built elsewhere.
- Set `TESTVECTOR_DIR` to the GPU test-vector source directory.

The binary finds its configs through `$CUBB_HOME` if set, otherwise four
directories above its own path, so it works only from a build tree directly
under the repo root unless `CUBB_HOME` is set. Required flag: `-p <pattern>`;
`--enable-pcap`, `--pcap-file`, `--benchmark` and gtest flags are optional.

`README_run_dlc_tests.md` is stale: its runner (`run_dlc_tests.sh`), flags
(`--skip-build`, `--skip-config`, `--pattern`), and aarch64-only check do not
match the in-tree script. Use it for background only.
