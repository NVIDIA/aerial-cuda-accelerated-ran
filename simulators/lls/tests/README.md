# aerial_lls tests

Unit tests mirror the source tree. Each source module has one canonical unit
test file, containing tests for that module's behavior:

| Source | Unit test |
|---|---|
| `src/aerial_lls/channel/noise.py` | `tests/unit/channel/test_noise.py` |
| `src/aerial_lls/pdcch/dci/downlink.py` | `tests/unit/pdcch/dci/test_downlink.py` |
| `src/aerial_lls/pucch/_mapping_resources.py` | `tests/unit/pucch/test__mapping_resources.py` |
| `src/aerial_lls/catalogs/patterns/__init__.py` | `tests/unit/catalogs/patterns/test___init__.py` |
| `tools/check_tests.py` | `tests/unit/tools/test_check_tests.py` |

The source package's `tools` name is reserved in this test layout for developer
tools outside `src/aerial_lls`. Repeated basenames across packages are supported by
pytest's configured importlib mode.

Tests that exercise several modules together have a separate home:

- `integration/`: composed channel behavior, simulator workflows, CLI contracts,
  artifact round trips and installed-package checks, grouped by subject.
- `regression/`: named numerical cases and multi-case sweeps with pinned oracles.
- `architecture/`: package-wide import rules, ownership and migration contracts.

Use `tests._paths.PROJECT_ROOT` and `tests._paths.TEST_ROOT` for checkout and
fixture paths. Keep shared fixtures in `conftest.py`; reusable test builders
belong in support modules, with no collected `test_` prefix. Avoid adding new
imports from one collected test module into another.

## Running tests

Run inside the Aerial container, from `simulators/lls`, after
`uv sync --locked --extra dev --extra quality`:

```bash
uv run --no-sync python -m pytest tests/unit -q
uv run --no-sync python -m pytest tests/integration -q
uv run --no-sync python -m pytest tests/regression -q
uv run --no-sync python -m pytest tests/architecture -q
uv run --no-sync python -m pytest -q
```

Add `--extra excel` to the sync command to run the spreadsheet tests or
generate performance configurations from XLSM files.

Directories describe ownership and scope, not hardware or duration. Continue
using the existing `gpu`, `matlab` and `slow` markers for selection; selecting
`unit` does not guarantee that every test is CPU-only or fast. GPU, MATLAB and
external reference checks require their respective resources. Frozen binary
fixtures require Git LFS, as described in the component README.

The standalone CI policy checks remain runnable without loading numerical
fixtures:

```bash
uv run --no-sync python -m pytest --noconftest -q tests/unit/tools/test_check_ruff.py
uv run --no-sync python -m pytest --noconftest -q tests/unit/tools/test_check_complexity.py
```

## Finding gaps

Generate the ownership and assertion-review inventory:

```bash
uv run --no-sync python tools/check_tests.py --output-root /tmp/aerial_lls-test-inventory
```

The command writes `tests.json` and `tests.md`. It fails for orphan unit tests,
unit files without test definitions, and tests outside the documented suites.
The static CI job also checks this layout and retains the inventory as an artifact.
Missing dedicated unit files are reported as debt, without making the existing
suite fail or creating placeholder tests. A docstring-only initializer is
reported as having no behavior; initializers that export names are included in
the list of modules that need tests.

Measure execution separately, using the test selection you want to assess:

```bash
uv run --no-sync python -m coverage run -m pytest tests/unit -q
uv run --no-sync python -m coverage json -o /tmp/aerial_lls-unit-coverage.json
uv run --no-sync python tools/check_tests.py \
  --coverage-json /tmp/aerial_lls-unit-coverage.json \
  --output-root /tmp/aerial_lls-unit-inventory
```

Branch coverage is enabled. The JSON report retains missing lines and branches
per source file. Collect coverage and generate the inventory from this component
root in the same checkout; absolute paths from other checkouts are not matched.
An absent entry is unknown; a recorded zero is zero execution. The report only
describes the tests actually run, so CPU-only measurements do not establish CUDA
coverage. A matching unit filename does not establish execution coverage, and
execution coverage does not establish correct numerical assertions.

## Reviewing test value

For every test, identify the real regression it would catch:

- Numerical checks need independent reference values, known vectors, analytically
  derived expectations or invariant checks that can detect an incorrect result.
  Round trips alone can miss matching bugs on both sides.
- Cover relevant boundaries, invalid inputs, shapes, dtypes, device behavior,
  RNG advancement and state ownership where these are part of the contract.
- Test a wrapper's dispatch or error propagation when that is its responsibility.
  Repeating the implementation or only checking that a mock was called usually
  provides weaker evidence than checking arguments and observable results.
- Import boundaries and public export contracts can justify structural tests.
  Exact source spelling, file-length limits and historical source digests need
  an explicit reason: they may reject valid refactors without catching a defect.
- Constants, a value compared with itself, and empty test bodies deserve review.
  Do not create such tests to fill the mirrored tree or improve a percentage.

The inventory's review candidates are heuristics, not deletion instructions.
Preserve numerical and compatibility assertions while reviewing them. Replace a
brittle check with a meaningful assertion before removing its protection.

The initial layout migration preserves the existing assertions. It does not
claim complete numerical coverage or certify every assertion as valuable.
