# aerial_common

## Purpose

Shared C++ utilities used across the SDK: header-only containers/helpers under
`include/aerial/` and `containers/`. They do no logging. Consumed by cuPHY-CP
and other subsystems via namespaced CMake targets.

## Targets and layout

- `aerial_common` (INTERFACE, alias `aerial::common`) - root target; adds
  `include/` to the include path, links `gsl-lite::gsl-lite`, and exports the
  gsl-lite contract config (below). Public headers live in
  `include/aerial/{casts,containers,span_helpers}`.
- `containers/` - `aerial_containers` (INTERFACE, alias `aerial::containers`);
  header `aerial/containers/flat_map.hpp` under `containers/include/`,
  namespace `aerial::containers`.

## gsl-lite failure contract

`aerial::common` exports `gsl_CONFIG_CONTRACT_VIOLATION_THROWS` as an
INTERFACE compile definition (`CMakeLists.txt`). Bounds-sensitive utilities
such as `include/aerial/containers/static_vector.hpp` are *narrow contracts*:
violating a precondition triggers `gsl_Expects`, which is configured to throw
`gsl_lite::fail_fast`. Do not relax this to a no-op/abort configuration for
new code here.

## Tests

CTest registrations (built when `ENABLE_TESTS=ON`):

- `aerial_common.unit_tests` (`tests/`) - labels `parallel;cuphy-cp`.
- `containers.all_tests` (`containers/tests/`) - labels `parallel;cuphy-cp`.

Run the labeled ones via the cuPHY-CP `cuphy-cp` CTest lane (see
`cuPHY-CP/AGENTS.md` -> Testing).

Gotcha: the `ACAR_BUILD_ORAN_TESTS` option is declared here
(`CMakeLists.txt`) with the help text "Build cuPHY-CP/oran unit tests". It
only gates `cuPHY-CP/oran/tests`; the tests above are gated on
`ENABLE_TESTS` alone.
