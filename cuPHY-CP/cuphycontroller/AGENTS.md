# cuphycontroller - cuPHY Controller Application

## Purpose

Hosts `cuphycontroller_scf` (`examples/cuphycontroller_scf.cpp`), the
production cuPHY controller and the deployment artifact. It brings up the
cuphydriver context, workers, GPU and FH resources from a YAML config and
manages cell lifecycle. `README.md` has the startup description.

## Build

Own CMake project added by the root `CMakeLists.txt`; it builds
`examples/` (`cuphycontroller_scf`) and `tests/` (under `ENABLE_TESTS`) through
the repo-wide presets, see root `AGENTS.md`. `lib/` is added only if
`lib/cuphydriver/CMakeLists.txt` exists, which it does not in-tree: the real
driver is `cuPHY-CP/cuphydriver`, so edit that, not `lib/`.

There is no controller library target. `src/` (`cuphydriver.cpp`,
`yamlparser.cpp`, `ulpi_profile_parse.cpp`) is compiled directly into
`cuphycontroller_scf`, `tests/dlc_test_bench`, and (for
`ulpi_profile_parse.cpp` only) `test_cuphycontroller_config`. A signature
change in `src/` must build in all three.

## Configuration (`config/`)

`cuphycontroller_scf <name>...` loads `cuphycontroller_<name>.yaml`, with
multiple arguments joined by `_` and `F08` as the default when none is
given. `<name>` encodes the FAPI profile and platform (`F08_CG1`, `P5G_GH`,
`P5G_WNC_DGX`, `nrSim_SCF_MGX1`, ...). The L2-adapter config is chosen by
the controller YAML's `l2adapter_filename` key, not by matching names
(`cuphycontroller_P5G_WNC_DGX.yaml` uses `l2_adapter_config_P5G_DGX.yaml`),
so check that key when adding or renaming a deployment. The repo-root
`./run_l1.sh` picks a config by platform when given no name (root
`AGENTS.md` -> How to start L1).

The phase4 `test_config.sh` used by the C-Plane and DL test benches rewrites
`cuphycontroller_*.yaml` and the paired L2-adapter YAMLs in place, and bench
cleanup `git restore`s them, so commit or stash local YAML edits first.

## Tests

`tests/` builds `test_cuphycontroller_config` (`test_pucch_capacity_config`,
`test_ulpi_profile_parse`, `test_yaml_checked`), gtest-discovered with the
single label `cuphy-cp`, so it runs in the `cuphy-cp` ctest lane.
`test_ulpi_profile_parse.cpp` reads the shipped `config/ulpi_profiles.yaml`
and pins its expected contents, so any edit to that file must be mirrored in
the test's constants.
