# 5GModel MATLAB reference

For the 26-3 release, `5GModel/` retains the MATLAB 5G NR reference model.
The Python conversion lives in [`simulators/lls/`](../simulators/lls/README.md)
as `aerial_lls`. Use the Python model for new Python simulations and test-vector
generation. The MATLAB model remains available for reference runs, MATLAB 5G
Toolbox compliance checks, and comparisons with Python output. A future release
is planned to remove `5GModel/` and keep `simulators/lls/`; no removal is part
of 26-3.

## MATLAB reference workflow

The MATLAB model generates H5 test vectors for cuPHY and cuBB verification,
checks waveform compliance against MATLAB 5G Toolbox, and runs receiver
performance simulations. See the [nr_matlab guide](nr_matlab/README.md) for
requirements, regression levels, modes, and channel selection.

From `5GModel/nr_matlab/`, initialize MATLAB and run a regression profile:

```matlab
startup
runRegression2(Level=1, Channel="all", Mode="all", WorkDir="/tmp/nr_matlab_L1")
```

Generated test vectors are written under the selected work directory's
`GPU_test_input/`.

## Python model

From the repository root, set up the Python 3.12 environment:

```bash
cd simulators/lls
uv sync --locked --extra dev
uv run --no-sync python -m aerial_lls.test.runRegression --help
```

See the [Aerial LLS guide](../simulators/lls/README.md) for GenTV, compliance,
performance, and installation workflows. The
[validation report](../simulators/lls/docs/runRegression_validation.md) documents
Level 1–3 comparisons against MATLAB; Level 0 has not yet been qualified.

`aerial_mcore/` contains Python bindings to the compiled MATLAB model. It is
separate from the converted `aerial_lls` implementation; see its
[QuickStart](aerial_mcore/QuickStart.md) if that MATLAB-backed API is needed.

## Major Functional Gap between Matlab and Python

`simulators/lls/` supports ML-BF and ML-ChEst integration and test-vector (TV)
generation. `nr_matlab/` uses classical beamforming and channel-estimation
algorithms; it does not run either learned model.

- **ML-BF:** `nr_matlab` generates the base BFW-1–5 TVs with regularized
  zero-forcing weights. `aerial_lls` can generate TVs with learned coefficients
  using its optional [M3 model](../simulators/lls/ml/bf/m3/README.md) or a
  supplied model through the [BFW interface](../simulators/lls/docs/bfw_interface.md).
- **ML-ChEst:** `aerial_lls` defines multi-UE PUSCH TV cases 7994–7999 and
  supports custom estimation for existing PUSCH GenTV cases through its
  [estimator interface](../simulators/lls/docs/channel_estimation_interface.md).
  It includes an optional [AI-RAN learned model](../simulators/lls/ml/chest/airan/README.md)
  and a separate analytic example. The repository TV launcher generates ML
  variants for cases 7994–7999 at Level 0/1 on CUDA. `nr_matlab` has no GenTV
  definitions for those cases and uses classical estimation for its existing
  PUSCH TVs.

The qualified Level 1–3 regression selections have exact TV parity; see the
[validation report](../simulators/lls/docs/runRegression_validation.md). Other
optional GenTV differences exist: `aerial_lls` includes disabled SRS DFT cases
8568–8575 that are absent from the MATLAB SRS GenTV table.
