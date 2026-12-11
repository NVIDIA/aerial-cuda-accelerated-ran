# cuphydriver - PHY Driver

## Purpose

The PHY driver orchestrates all GPU and fronthaul work for the L1. Per slot
it takes a `slot_command` from the L2 adapter, builds per-cell channel
aggregates (`Phy*Aggr`), and schedules the DL/UL cuPHY GPU tasks and
fronthaul I/O (via `aerial-fh-driver`). `README.md` has the architecture
overview.

## Public API

`include/cuphydriver_api.hpp` is the handle-based free-function API (`l1_*`;
C-style, but it uses C++ types). Two kinds of caller use it: the L2 adapter
through `PHYDriverProxy` (`cuphyl2adapter/lib/nvPHY/nv_phy_driver_proxy.cpp`)
and the controller app directly (`cuphycontroller/src/cuphydriver.cpp` calls
`l1_init`, `l1_cell_create`, `l1_enqueue_phy_work`, ...). Check both before
changing an `l1_*` signature. The opaque-handle and cell-range invariants
and the `l1_*` extension-point pattern in `cuPHY-CP/AGENTS.md` apply here
unchanged.

## Where the per-slot work lives

`l1_enqueue_phy_work` (`src/common/cuphydriver_api.cpp`) assembles each
slot's task lists from the `task_work_function_*` workers in
`src/downlink/task_function_dl_aggr.cpp` and
`src/uplink/task_function_ul_aggr.cpp`. The per-channel aggregators are
`src/downlink/phy*_aggr.cpp` and `src/uplink/phy*_aggr.cpp`; context, cell,
worker, task, MPS, and FH glue are in `src/common/`.

## Testing

`tests/CMakeLists.txt` builds `test_cuphydriver` (under `ENABLE_TESTS`) and
registers it as `cuphydriver.unit_tests` with labels `parallel;cuphy-cp`, so
it runs in the `cuphy-cp` ctest lane. Scope is deliberate: the driver's own
objects need a `phydriver_handle`, a `GpuDevice`, and a CUDA stream to
construct, so these tests cover only header-only logic and helpers extracted
to take plain values. A new test that needs the whole `cuphydriver` library
linked in is a sign the logic under test has not been extracted far enough:
extract it instead of linking the driver.

The test is registered with `add_test` + `set_tests_properties`, not
`gtest_discover_tests`, because `gtest_discover_tests` drops the second
label of a multi-label `LABELS` list and the tests silently fall out of the
`cuphy-cp` lane. Keep that pattern when adding labelled tests.
