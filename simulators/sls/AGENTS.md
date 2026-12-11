# aerial-sls — Agent Guide

## Project

`aerial-sls` is a vectorized PyTorch 5G system-level simulator. The public API
lives in `src/aerial_sls/api/`; the CLI loads the same blocks from TOML.

Use these sources of truth instead of duplicating their contents here:

- `README.md` for user-facing setup and examples
- `params.toml` for configuration fields and defaults
- `src/aerial_sls/api/` for the public Python API
- `docs/tutorials/walkthrough.py` for the canonical end-to-end notebook

## Environment

Always use `uv`; never install project dependencies with `pip` directly.

```bash
uv sync
uv run pytest -q
uv run pytest -m slow -n 0
uv run ruff check .
uv run ruff format --check .
uv run ty check
uv run mkdocs build --strict
```

Run `uv run ruff format .` before committing Python or Markdown changes.

## Layout

```text
src/aerial_sls/api/        public blocks and orchestration
src/aerial_sls/api/_params_builder.py private config-to-runtime parameter builder
src/aerial_sls/channel/    channel backends
src/aerial_sls/scheduler/  MU-MIMO scheduling and OLLA
src/aerial_sls/receiver/   MMSE-IRC and PHY abstraction
src/aerial_sls/feedback/   CSI feedback
src/aerial_sls/geometry/   sites, UEs, and path loss
src/aerial_sls/sim.py      slot loop
src/aerial_sls/sim_params.py dependency-free runtime parameter schema
tests/                     offline test suite
docs/                      MkDocs documentation and design notes
benchmarks/                manual measurement scripts
```

## Implementation rules

- Read the source, not tests, to understand model behavior.
- Title merge requests as `type(module): concise description`.
- Keep inline comments to one sentence and at most three source lines. Explain
  only a non-obvious invariant or reason; do not narrate the implementation,
  derivation, review discussion, or test evidence. If more explanation is
  needed, improve the names or extract a helper, then put the longer rationale
  in the MR or documentation.
- Keep `__init__.py` files declarative: imports and exports only. Put classes,
  functions, constants, and validation logic in their owning modules.
- Preserve tensor shape, index-order, unit, dtype, and device contracts. Document
  them where they are not evident from names and type annotations.
- Keep optional backends behind their existing interfaces and import gates.
- Use the package device/dtype configuration rather than introducing independent
  globals.
- Public functions, methods, and classes (names not starting with `_`) must
  have clear, complete Google-style docstrings. Document every input argument
  in `Args:` (constructor arguments for classes), and every returned or yielded
  value in `Returns:` or `Yields:`, including types, shapes, units, and meaning
  where relevant. Use `Raises:` for documented error conditions.
- Update `params.toml` and user documentation when changing public configuration.
- Keep runtime imports consistent with the acyclic layer map enforced by
  `tests/test_architecture.py`.
- Aim for production cognitive complexity ≤20; the ComplexiPy CI check is advisory.

## Validation

Before committing, run:

```bash
uv run ruff check .
uv run ruff format --check .
uv run ty check
uv run pytest -q
uv run mkdocs build --strict
```

Run focused tests while iterating and the slow suite when the change affects an
integration path. Channel-math changes also need a comparison against the
unchanged baseline for geometry-SINR and throughput distributions.
