# cplane_test_bench - C-Plane Test Bench

## Purpose

gtest bench that drives the ORAN C-Plane path end to end inside one process:
`CPlaneTestFixture` runs each slot through
`FapiTestMacSource` (testMAC-side FAPI source, `fapi_source_testmac.cpp`) ->
`oran::CPlaneGenerator` -> generated packets verified by an RU-emulator
wrapper (`ru_emulator_wrapper.cpp`), with optional packet capture
(`pcap_writer.cpp`). Test framework, not production runtime.

Scope: **single cell only.** `run_all_pattern_tests.sh` configures one
cell (`--num-cells=1 --max_cells 1`); the bench exercises 4T4R and MMIMO
patterns one cell at a time and multi-cell is not supported or validated
today. For MMIMO patterns the beam weights come from data, not from a GPU
kernel: the static weights derive from the launch-pattern DBT and the
beam-ID ranges and send policy from the cuphycontroller YAML
(`configure_mmimo_bfw`, `cplane_test_fixture.cpp`), and the dynamic BFW IQ
comes from the test vector (`construct_bfw_pdus`,
`ru_emulator_wrapper.cpp`).

## Patterns and CTest registration

Patterns come from the phase CSVs, one per line (`#` comments ignored):
`test_patterns_4t4r.csv` / `test_patterns_mmimo.csv` hold bench-scaled F08
strings (`F08_1C_<pattern>[_BFP9|_MODCOMP]_1P`), `test_patterns_nrsim.csv`
holds bare pattern numbers in two categories (the CSV header documents both):
nrSim `90xxx` entries, and sub-90000 entries (e.g. `0103`, `8001`) which fall
outside the 90000-99999 range `TestConfig::is_nrsim()` detects and therefore
take the non-nrSim config path (though the fixture still probes for a
`launch_pattern_nrSim_<p>.yaml` first and uses it when present). Add a pattern
by editing the CSV;
no CMake change is needed. Execution is delegated to
`run_all_pattern_tests.sh`, whose aggregate exit code is the pass/fail signal;
`register_tests.cmake` registers one CTest entry per phase -
`cplane_tb_4t4r` / `cplane_tb_mmimo` / `cplane_tb_nrsim` - each labelled
`requires-tvs;cuphy-cp;cplane_tb_<phase>` with a 2 h timeout. `requires-tvs`
means the GPU test vectors must be reachable: without them the copy step
fails and the test fails (it is not skipped). The tests register in every
`cicd-test-*` build tree (gate: `ENABLE_TESTS` + `AERIAL_METRICS`;
`ACAR_BUILD_ORAN_TESTS` covers only `oran/`'s own unit tests). Only the ARM
ASan/TSan presets exclude the `requires-tvs` label; `cicd-test-x86`,
`cicd-test-arm` and `cicd-test-arm-perf` all include the tests via
`cuphy-cp`.

All three share `RESOURCE_LOCK cplane_tb_global_config`: per-pattern setup
rewrites shared configs in place (cuphycontroller, ru-emulator, testMAC and
nvlog YAMLs, plus `testVectors/cuPhyChEstCoeffs.h5`), so the phases can never
run concurrently today (`ctest -j` included). Every new registration
MUST take `RESOURCE_LOCK cplane_tb_global_config`; dropping it requires
first making per-pattern setup isolated per run. The serialization is a
known limitation the bench owner may revisit; update this paragraph if it
changes. Cleanup (`--cleanup`, which every CTest registration passes) runs
`git restore` on exactly those files (or copies the originals back when
`CONFIG_DIR` differs from `$cuBB_SDK`), so uncommitted local edits to them
are discarded by a bench run - commit or stash first.

Configure fails unless `cuBB_SDK` is set in the environment. Runtime knobs are
process environment, not CLI flags, because `cmake --workflow` /
`ctest --preset` cannot forward arguments:

- `CPLANE_TB_SKIP_COPY=1` - skip the test-vector copy step (vectors already in
  `$cuBB_SDK/testVectors`).
- `TESTVECTOR_DIR=<path>` - source directory the copy step pulls vectors from.
- `BUILD_DIR=<rel>` - where under `$cuBB_SDK` the `cplane_test_bench` binary
  lives; the CTest registration computes this from the configure preset, so
  only set it for manual script runs into a non-default build tree.

## Running one pattern directly

CTest is the harness; when iterating on a specific pattern, invoke the
binary the way `run_all_pattern_tests.sh` does:

```bash
sudo -E "$cuBB_SDK/${BUILD_DIR:-build.perf.$(uname -m)}/cuPHY-CP/tests/cplane_test_bench/cplane_test_bench" -p <pattern> [--enable-pcap [--pcap-file <name.pcap>]]
```

`-p/--pattern` is required and gtest flags (e.g. `--gtest_filter`) pass
through. The binary does not run the per-pattern setup itself: the
script's `copy_test_files`, `setup1_DU.sh`, `setup2_RU.sh` and
`test_config.sh` steps (or the nrSim variants for nrSim patterns) must
have run first. A direct run leaves the rewritten configs in place until
the script's `--cleanup` restores them, and `RESOURCE_LOCK` does not
protect a manual run, so do not run the binary while ctest is running.
The default matches the bench's own build flow: `run_all_pattern_tests.sh`
passes `--build_dir build.perf.$(uname -m)` to `build_aerial_sdk.sh`, and
the direct `phase4-perf-<arch>` CMake presets also use `build.perf.<arch>`.
A bare `build_aerial_sdk.sh --preset perf` (no `--build_dir`) instead
produces `build.<arch>`, and the `cplane-test-bench-arm-perf` preset lane
builds to `build-cicd-test-arm-perf`; for either, set `BUILD_DIR`
accordingly.
With `--enable-pcap` the generated C-Plane MBUFs are dumped under `/tmp/`
for offline viewing and analysis (`cplane_tb_packets.pcap` unless
`--pcap-file` says otherwise). A run overwrites that file on its first
capture and appends within the run, so rename the file beforehand if you
want to keep a previous capture.

## Preset lane

Dedicated ARM-only lane in the repo-root `CMakePresets.json`: build preset
`cplane-test-bench-arm-perf` (configure preset `cicd-test-arm-perf`, target
`cplane_test_bench`), then test preset `cplane-test-bench-arm-perf` (filter
`^cplane_tb_`; `-4t4r` / `-mmimo` variants for a single phase), or the
one-shot `cmake --workflow --preset cplane-test-bench-arm-perf`. See
`cuPHY-CP/AGENTS.md` -> Testing.
