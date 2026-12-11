# 5GModel

## Purpose

For the 26-3 release, this directory retains the MATLAB 5G NR reference model.
The converted Python model is in `../simulators/lls/`. A future release is
planned to remove `5GModel/` and keep `simulators/lls/`.

The MATLAB reference model is used to:

1. Validate waveform compliance against the MATLAB 5G Toolbox.
2. Generate test vectors (H5 files in `GPU_test_input/`) for cuPHY and cuBB
   verification.
3. Run receiver performance simulations based on 3GPP specifications.

This is a reference model implementation used primarily for offline testing and
analysis.

## Components

- **`nr_matlab/`**: MATLAB 5G NR reference implementation. Run `startup` then
  `runRegression2` from `nr_matlab/` to generate TVs and verify waveform
  compliance. With an explicit `WorkDir`, TVs land under its `GPU_test_input/`.
- **`../simulators/lls/`**: CPU- and GPU-capable converted Python model. Set up
  its locked environment from that directory with `uv sync --locked --extra dev`
  and use `import aerial_lls`. Its regression and performance CLIs are documented
  in `../simulators/lls/README.md`.
- **`aerial_mcore/`**: Python API bindings to the compiled MATLAB model. The
  `aerial_mcore` wheel in `aerial_mcore/aerial_pkg/dist/` generates TVs via
  `aerial_mcore/examples/example_5GModel_regression.py`. See
  `aerial_mcore/QuickStart.md` for the install and run flow.

## Relationship to cuPHY / testBenches

TVs produced by either model (`GPU_test_input/*.h5`) are consumed by cuPHY
unit tests and the testBenches perf harness (`testBenches/perf/`,
`$TEST_VECTOR_DIR`). Stale or missing TVs cause cuPHY tests to skip or fail.

## Key files

- `README.md` - 26-3 transition, MATLAB reference workflow, and Python model link.
- `aerial_mcore/QuickStart.md` - Python API install and TV generation steps.
- `aerial_mcore/aerial_pkg/pyproject.toml` / `setup.py` - Python package
  metadata.
- `nr_matlab/cfg_template.yaml` - base config template for simulation runs.
- `nr_matlab/runRegression2.m` - MATLAB regression entry point.
- `nr_matlab/test/` - test case definitions.
- `nr_matlab/gNBreceiver.m` / `nr_matlab/gNBtransmitter.m` - gNB transmitter
  and receiver reference implementations.
