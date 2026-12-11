# MLBF benchmark functional validation

`perf_func_ml_bfw.sh` runs the eight MLBF scenarios in stream and graph modes.
It checks native exit status, PDSCH references and routing diagnostics.
Set `ENABLE_ML_BFW_MI=1` to also check DLBFW MI with PyTorch reference TVs.

Build with MLBF and full-rank support, and provision the eight BFW TVs plus the
PDSCH/PUSCH anchor TVs named in the scenario YAMLs. For MI, the native runtime
must match the reference model's checkpoint and initialization settings.

```bash
./testBenches/perf/ml_bfw/perf_func_ml_bfw.sh \
  /path/to/provisioned/tvs /path/to/build/testBenches 0 /path/to/python
```

The build argument contains `cubb_gpu_test_bench/cubb_gpu_test_bench`. The runner
uses the existing performance-driver dependencies and manages MPS as before.

## Opt-in native MI checks

Any caller of `cubb_gpu_test_bench` enables DLBFW MI by setting
`ENABLE_ML_BFW_MI=1`, selecting an MLBF configuration with `--F`, and requesting
DLBFW reference checks with `--c DLBFW`
(or a comma-separated list including DLBFW). The performance driver's
`--enable_ref_check` supplies that request. There is no separate capture option.

After each measured iteration, the benchmark scores every executed DLBFW slot,
cell and UE group, outside the measured GPU interval. It uses the actual
consumed FP16 channel estimates and decompressed CUDA BFP9 outputs, with unit
total precoder power per PRG and noise variance 1. Each UE's layers are decoded
jointly, treating other UEs as interference. Group means include every PRG.

Reference selection follows the native module's actual setup decision:

- ML-processed MU group: uncompressed PyTorch `bfwMlUeGrp<N>`.
- SU groups within a mixed invocation: existing classical `bfwBuf<N>`.
- Whole-invocation rZF fallback: MLBF MI is `NOT_APPLICABLE`; existing scenario
  routing checks still run.

Thus two MU cells that cause whole-invocation rZF fallback are not marked as
MLBF failures. MU `bfwBuf<N>` in a model-generated TV can itself contain ML
output, so the checker does not assume it is a classical reference. No TV IDs
determine whether scoring runs. The same behavior applies to other benchmark callers,
multiple cells and multiple patterns. Missing references or invalid inputs are
execution errors; they are never silently replaced with another reference.

The one-sided per-group gate remains **mean MI loss at most 1%**. Improved CUDA
MI passes. Numerical failures are accumulated across the native invocation;
its final `DLBFW MI reference check` verdict controls the process exit status.
The functional suite also retains numerical failures while running later cases
and modes, then returns failure at completion. Native errors and other channel
reference failures stop it immediately.

Without DLBFW reference checking, MLBF inference runs without MI work. Without
MLBF configuration, the existing classical coefficient checks are unchanged.
MI evaluation creates no temporary capture files and needs no Python scorer
inside the benchmark. Native verdicts remain on the console and in `mlbf_mi.log`
in the functional runner's original working directory.

The performance parser reports beamforming MI under
`ref_check_channels.PDSCH.checks.mlbf_mi`, alongside the existing PDSCH checks
under `checks.reference`. A failure in either check fails PDSCH. Whole-invocation
rZF fallback marks only `mlbf_mi` as `NOT_APPLICABLE`; passing PDSCH reference
checks still yield a PDSCH `PASS`. Without MI output, the PDSCH result format is
unchanged.

## CPU regressions

```bash
python testBenches/perf/ml_bfw/test_perf_ml_bfw_mi.py
```

These tests verify the generic performance log parser, native MI failure
propagation, missing results, fallback references, multiple cells and
interruption handling without starting CUDA or MPS. CTest registers them as
`cubb_ml_bfw_mi_cpu`. `cubb_bfw_mi_math_cpu` separately checks the native BFP9
decoder, rank-1 through rank-4 joint MI, interference, complex transpose,
normalization, invalid data and the one-sided gate without requiring a GPU.
