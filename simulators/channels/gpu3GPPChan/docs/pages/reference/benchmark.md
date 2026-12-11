---
title: Benchmark
description: Run the GPU scaling benchmark and inspect runtime and maximum GPU memory measurements.
---

`test/run_scaling.py` measures channel runtime and maximum sampled GPU memory
across UE and BS antenna counts. Full-suite runs include the benchmark
automatically as a separate final test leg. It requires an idle GPU throughout
the sweep. Python-only package tests run independently. The standalone commands
below run the same workload.

## Prerequisites

Use an idle GPU, `nvidia-smi`, PyYAML and a configured Release 19 build of
`sls_chan_ex`. The commands below run inside the Aerial container with the
Python environment selected in [Select a Python environment](/installation#select-a-python-environment).
Install PyYAML in that environment with `python -m pip install pyyaml`.
An existing `PYTHON_BIN` override is preserved. Otherwise, the commands use
the activated environment's `python`. See [Installation](/installation) for build
setup and [Methodology](/performance/methodology) for the workload and timing
and memory boundaries. Standalone execution requires matching dependencies.

## Test suite and report

`test/run_cicd_all.sh` runs scaling automatically after the other five test
legs, before report generation. Filtered `--case` and `--leg` invocations run
only their selected sweep or calibration tests and omit scaling.

The scaling leg uses the analysis Python interpreter and the `sls_chan_ex`
from the suite's selected native build. It saves raw benchmark artifacts under
`scaling/`, with console output in `scaling.log`. Benchmark failures fail the
scaling leg and overall suite. The Python package stage retains its own result.
Scaling is not a pytest test and does not produce a separate JUnit file.

After all test legs finish, `run_cicd_all.sh` calls `util/generate_report.py`
automatically. When benchmark measurements are available, it includes the scaling table, runtime-versus-UE plot and
maximum whole-device GPU memory plot in the PDF and HTML reports under `<suite-results>/report/`.
The report also exports `scaling_summary.csv` and both PNG figures. To regenerate
it, run `util/generate_report.py --results <suite-results>` with the prepared
Python interpreter. Report generation reads saved measurements and does not
rerun the benchmark.

## Run the sweep

From the ACAR root, reuse the build directory prepared by
[ACAR installation](/installation#aerial-sdk-build). The default is
`build.$(uname -m)`. If installation used a custom `--build_dir`, set
`GPU3GPPCHAN_SDK_BUILD_DIR` to that directory before running these commands:

```bash
PYTHON_BIN="${PYTHON_BIN:-python}"
SDK_BUILD_DIR="${GPU3GPPCHAN_SDK_BUILD_DIR:-$PWD/build.$(uname -m)}"
cmake --build "$SDK_BUILD_DIR" --target sls_chan_ex
RESULTS_DIR=$(mktemp -d "$PWD/gpu3gppchan-scaling.XXXXXXXX")
"$PYTHON_BIN" simulators/channels/gpu3GPPChan/test/run_scaling.py \
  --binary "$SDK_BUILD_DIR/simulators/channels/gpu3GPPChan/examples/sls_chan/sls_chan_ex" \
  --output-dir "$RESULTS_DIR" --bs-antennas 4 16 64 128 --gpu 0 --timeout 900
```

The runner and report share UE counts and repeat IDs from
`config/scaling_matrix.yaml`. The default matrix covers 10, 100, 1,000 and 10,000 UEs with 4, 16, 64 and
128 BS elements. Each configuration runs in three fresh processes with one
untimed warm-up call and ten measured TTIs. The runner checks that the selected
GPU has no active compute processes before each run.

## Runner options

| Option | Purpose | Default |
| --- | --- | --- |
| `--binary` | Path to the built Release 19 `sls_chan_ex`. | Required |
| `--output-dir` | New or empty directory for measurements and logs. | Required |
| `--bs-antennas` | Distinct positive even BS antenna counts. | `4 16 64 128` |
| `--gpu` | GPU index or UUID accepted by `nvidia-smi`. | `0` |
| `--timeout` | Maximum seconds per process. | `900` |

Use `python test/run_scaling.py --help` from the component root to inspect the
options with your prepared Python interpreter.

## Expected output

A successful default sweep prints 48 process records with `status: "PASS"`,
`exit_code: 0` and `completed_ttis: 10`. The runner exits with status 0.
Memory samples must fall after the child has launched and no later than the
last poll that confirmed it was alive. Polls are at most 50 ms apart during
normal execution. This conservative window can omit the final part of a run.
Pre-launch and post-exit samples do not count. A process with no eligible sample has an
unavailable memory peak and fails measurement.

A timeout, incomplete TTI sequence or missing measurement marks the process as
failed and causes a nonzero final exit status.

| Artifact | Contents |
| --- | --- |
| `measurements.json` | Run metadata and all completed process records, including failure outcomes. |
| `summary.csv` | Timing and sampled whole-device-memory summaries for the 16 configurations. |
| `bs<antennas>-ue<count>/config.yaml` | Complete input configuration for each case. |
| `bs<antennas>-ue<count>/repeat-<n>.log` | Native process output for each repeat. |
| `bs<antennas>-ue<count>/memory-<n>.csv` | Whole-device memory samples taken every 100 ms. |

Memory is sampled across the whole GPU, including baseline usage and any
concurrent allocations. It is not the channel model's allocation total.

The files remain available when a measurement fails. If the GPU is occupied,
the runner stops immediately. Review existing evidence before retrying in a
new output directory.

Use [Methodology](/performance/methodology) to interpret the measurements and
[Results](/performance/results) to compare with the recorded GH200 sweep.
