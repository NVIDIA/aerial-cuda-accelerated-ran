# Focused CTest build targets

Run the CPU-only module and preset contract tests:

```bash
python3 cmake/tests/test_test_build_targets.py
```

The CI presets `cicd-test-arm-perf`, `asan-arm-debug`, and `tsan-arm-debug`
compile CUDA architecture `90` (native code and PTX). Regular CTest retains its
existing `cuphy-cp` selection and default full build. The two sanitizer presets
explicitly enable ORAN tests and build `sdk_selected_tests` instead of `all`.

## Registering a sanitizer-vetted test

In the directory that calls `add_test`, set both properties and register the
directory for collection:

```cmake
set_tests_properties(my_test PROPERTIES
    LABELS "cuphy-cp;sanitizer-oran"
    PROJECT_BUILD_TARGETS my_test_executable)
sdk_register_test_build_targets()
```

`PROJECT_BUILD_TARGETS` is a CMake list of real build targets. CMake builds
those targets and their transitive dependencies. Labels select tests; they do
not themselves make a test sanitizer-safe. Only add the sanitizer label after
vetting the test. Missing metadata, unknown targets, and empty selections fail
configuration. Unrelated legacy tests are not required to migrate in this MR.
Collection is deferred until the end of the registering directory; the root
assembles the aggregate after all subdirectories have completed. This supports
CMake 3.25 without cross-directory test-property queries introduced in 3.28.

Both sanitizer CTest presets retain the `requires-tvs` exclusion. A selected
`sanitizer-oran` test must not also carry `requires-tvs`; configuration fails on
that combination. This preserves the no-test-vector rule and prevents an
excluded test from entering the selected build aggregate.

For GoogleTest discovery, register a configure-time `add_test` entry for the
suite executable, as ORAN already does. Post-build-discovered individual cases
are not available to this configure-time collector. Do not label discovered
cases alone and expect them to create build dependencies.

```mermaid
flowchart TD
    P["Three CI presets - CUDA architecture 90"] --> R["Regular - full build"]
    P --> S["ASan and TSan - enable ORAN tests"]
    S --> M["Test labels plus PROJECT_BUILD_TARGETS"]
    M --> B["Generated sdk_selected_tests dependency aggregate"]
    B --> C["Build ORAN tests and dependency closure"]
    C --> T["CTest selects the same sanitizer label"]
    R --> U["Existing cuphy-cp CTest selection"]
```

The module tests validate the selection/dependency contract, not the SDK runtime
under sanitizers. Clean ARM container builds and live CI runs are still required
to establish sanitizer correctness and measure build-time savings. Preserve
separate build directories for ASan and TSan.
