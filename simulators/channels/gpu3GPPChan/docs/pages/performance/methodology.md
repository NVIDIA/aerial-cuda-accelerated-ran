---
title: Methodology
description: Workload, timing and memory measurements, and commands for reproducing GPU scaling results.
---

Use this procedure for each GPU platform, then report its measurements under
[Results](/performance/results).

## Execution environment

The published measurements were collected inside the Aerial container using
CUDA Toolkit 13.5. The container uses the host NVIDIA kernel driver.

The same benchmark can also run outside the container with a standalone
installation. Use the same GPU, source, Release 19 parameters, build options
and workload, with matching CUDA libraries and other dependencies. Equivalent
channel results are expected under matching conditions. Runtime and maximum
GPU memory can vary with the software environment and system load, so record
standalone measurements separately when comparing performance.

## Scaling workload

| Setting | Workload |
| --- | --- |
| Model | UMa communication channel. Release 19 parameters |
| Topology | One site, three sectors. All sector-to-UE links active |
| UE counts | 10, 100, 1,000 and 10,000. Total links are three times the UE count |
| BS antennas | 4, 16, 64 and 128 physical elements. Virtualization disabled |
| UE antennas | 4 physical elements |
| Carrier / bandwidth | 6 GHz / 100 MHz. 30 kHz subcarrier spacing |
| Output | CIR only, `run_mode: 0`. No HDF5/debug dumping during measurement |
| Precision / execution | FP32, GPU. `cpu_only_mode: 0` |
| Spatial state | Level 2 spatial consistency, continuous fading enabled |
| Sampling | One channel snapshot per slot |
| Random seed | 0 for every timed repeat |
| Repeats | Three fresh processes per configuration |
| Warm-up / measurement | One untimed channel call followed by ten timed TTIs per process |

Use the same input configuration and binary for each repeat, varying only UE
count and BS antenna geometry. Disable BS virtualization so the antenna sweep
actually changes generated antenna-pair outputs. Save the complete YAML inputs.

All four arrays use geometry `[1, 1, BS_elements / 2, 1, 2]`. This sweep
changes the vertical element count while keeping two polarizations.

## Metrics and boundaries

Runtime values are medians of three per-process means over ten TTIs.
Brackets show the minimum and maximum of those three means, rather than
per-TTI quantiles. The native example prints times to 0.01 ms precision.
Maximum GPU memory is the largest sampled whole-device usage across all three
processes for each configuration. The runner accepts only timestamped samples
within the workload process interval. A run without an eligible memory sample
fails measurement.

| Metric | Measurement boundary | Report |
| --- | --- | --- |
| GPU execution time | CUDA events around the example's channel-run interval, after warm-up | Median of three per-process TTI means, plus minimum and maximum |
| Host elapsed time | Host clock around the GPU-mode run and completion | Separate from GPU time. This is not CPU-only execution |
| Maximum GPU memory | Whole-GPU used memory sampled every 100 ms during each process | Maximum across all three processes. Sampling can miss short peaks |
| Process wall time | Process launch through exit | Keep separate from per-TTI channel time |

Record GPU model, available device memory, driver, toolkit, compiler, build
options and output mode with the measurements. Check for other GPU workloads
before each configuration. Whole-device memory includes runtime/context state
and other GPU users. It is not an allocation count for this model.

## Reproduce the sweep

Follow [Benchmark](/user-guide/testing/performance-sweep) for build and
run commands, runner options and expected artifacts. Use a Release 19 build
and the workload and measurement boundaries defined on this page.

The runner is `test/run_scaling.py` under the component root. It requires
PyYAML, `nvidia-smi` and a built Release 19 `sls_chan_ex`. Full-suite runs
through `run_cicd_all.sh` run it automatically as a separate final test leg.
Python-only package tests do not run the benchmark. It can also be invoked
directly. Use an idle GPU for either benchmark workflow.

The recorded sweep used a standalone Release build of the same example with
native CUDA architecture selection. `--gpu` accepts an `nvidia-smi` index or
UUID. The runner selects that device for the child process, checks it has no
active compute processes before each run, and preserves YAMLs, full process
logs, raw memory samples and machine-readable measurements. Use an idle GPU
and keep other workloads off it for the duration. The timeout is per process.
A timeout or incomplete TTI sequence is a failure, even if the example prints
averages or exits with code 0. The CSV and JSON retain failure outcomes.

Expected output: 48 per-process JSON records with `status: "PASS"`,
`exit_code: 0` and `completed_ttis: 10`, followed by process exit 0.
Actual timing and memory values vary with hardware and load.

## Artifacts and expected output

A complete sweep produces 16 configuration records and 48 successful
process logs. Each record identifies UE count, active-link count, physical
antenna dimensions, output mode, repeat count, timing statistics and memory
observations. Preserve raw inputs and logs alongside a machine-readable summary.

The report should include runtime-versus-UE and memory-versus-UE plots, with
separate series for 4, 16, 64 and 128 BS elements. Tables must remain readable without
the plots. If a case fails or exceeds the available resources, report that
outcome explicitly. Do not extrapolate a capacity number or substitute zero.

## Comparing CPU and GPU

A speedup claim requires separately measured CPU-only execution with matching
topology, antenna dimensions, seed, output mode and update behavior. Compare
equivalent host-completion intervals. A host timer around GPU work is not a
CPU baseline. Confirm the CPU implementation supports the selected output mode
before scheduling that comparison.

See [Capabilities](/capabilities#configuration-dimensions-and-gpu-resources) for
representation and launch constraints, and [Calibration](/calibration/methodology) for
accuracy checks that remain separate from performance measurements.

## Comparing GPUs

Keep the model configuration, precision, output mode, seeds, warm-up, repeat
count and timing boundaries the same across platforms. Build the same source
revision and release parameter set for each target GPU architecture, and record
the compiler, CUDA libraries, driver and host CPU with each result. Keep the
GPU idle throughout the sweep. Report unsupported cases or unavailable memory
metrics explicitly. Do not substitute zero or compare different memory measures
under the same label.
