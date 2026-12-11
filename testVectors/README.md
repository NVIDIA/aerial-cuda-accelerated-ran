# testVectors

Aerial SDK test vectors.

A test vector (TV) is an H5 file with the configuration, input data and reference output data for one
channel or one slot pattern. The cuPHY examples, `cubb_gpu_test_bench` and the tests labeled `requires-tvs`
read TVs from this directory. Inside the container it is mounted at `/opt/nvidia/cuBB/testVectors`.

## Getting test vectors

- **Generate them** with the MATLAB 5GModel in `5GModel/nr_matlab` (see `5GModel/README.md`). The generated files
  are written to `GPU_test_input/`; copy the ones you need into this directory.
- **Copy a set listed in a YAML config** with `testBenches/perf/copy_tvs_from_yaml.sh`
  (see `testBenches/README.md`).

## Tests that use this directory

The `cplane_tb_*` and `testmac_core.*` tests copy the vectors they need into this directory and generate
configuration files in the source tree, so a run leaves modified and untracked files in `git status`. To skip these
tests, run `ctest --preset <preset> -LE requires-tvs` (see the top-level `README.md`).
