# Unit tests

Native C++/CUDA tests use CTest. Enable native tests with `ACAR_GPU3GPPCHAN_BUILD_TESTS=ON` in an SDK build or `BUILD_TESTING=ON` in a standalone build. Build the targets before running their registered CTest entries.

| Test target | CTest entries | Coverage |
| --- | --- | --- |
| `gpu3gppchan_clause75_test` | `gpu3gppchan_clause75`, `gpu3gppchan_clause75_gpu` | Spatial random fields, model equations, penetration loss, antenna geometry, and cluster pruning. |
| `gpu3gppchan_wraparound_mobility_test` | `gpu3gppchan_wraparound_mobility`, `gpu3gppchan_wraparound_mobility_gpu` | CPU/GPU mobility and wrap-around behavior. |
| `gpu3gppchan_ofdm_cp_test` | `gpu3gppchan_ofdm_cp` | OFDM cyclic-prefix timing. |
| `gpu3gppchan_error_handling_test` | `gpu3gppchan_error_handling` | Error handling and recovery on Linux. |
| `gpu3gppchan_isac_selection_test` | `gpu3gppchan_isac_selection` | ISAC sparse-path selection. |
| `gpu3gppchan_batch_timing_test` | `gpu3gppchan_batch_timing` | Link-level batch timing. |
| No separate build target | `gpu3gppchan_sls_abi` | Linux public-structure ABI checks. |
| No separate build target | `gpu3gppchan_cicd_entrypoint` | Regression-runner entry-point behavior. |

Run these commands inside the Aerial container using the actual configured build directory:

```bash
cmake --build <build-dir> --target gpu3gppchan_native_tests
ctest --test-dir <build-dir> -L '^gpu3gppchan$' --output-on-failure
```

The label selects the same ten CTest entries used by the full regression suite
in the recorded Linux build, including ABI and entry-point checks.

GPU test entries require a compatible GPU. A skipped GPU test does not establish GPU coverage. The component also provides Python package and configuration tests under `python/tests/`. The CI runner executes them through `test/run_python_tests.sh`. See [Test Suite](/user-guide/testing/test-suite) for prerequisites and execution options.

## Expected results

CTest reports the result of each selected test. A successful complete run reports zero failed tests, and the GPU entries must execute rather than skip to establish GPU coverage. The Python runner reports individual test outcomes and returns a nonzero status on failure.
