# GPU Perf Profile

Turns Nsight Systems and Nsight Compute captures into an objective account of
what a GPU workload did with the hardware: how much of the wall clock it was
busy (D), how hard it drove each engine while busy (S), how many warps were
resident (O), where the warps were stalled, what the DRAM traffic was, and
how all of that moves with load.

What you get is a JSON document in which every field is a quantity read off
the hardware or computed from ones that were, and a dashboard that draws it.
Nothing in it is an opinion about whether those numbers are good, and none of
this project's tuned constants is baked in anywhere: the thresholds a chart
marks are the ones you supply, via `--reference-line` to
`python3 -m gpu_perf_profile.measure.run_measure`.

`common/layers.py` is where that is made checkable rather than claimed. It
lists every field the document can contain, and the test suite fails on any
field that appears without being listed -- so a number cannot enter the
output without someone recording what it is.

## Install

Run this inside the Aerial container, which already has Nsight Systems,
Nsight Compute and all of these but `bokeh`:

```bash
pip install -r requirements.txt
```

Then make the package importable -- every command below runs one of its
modules with `python3 -m`. Either of these, from this directory:

```bash
export PYTHONPATH=$(dirname "$PWD")   # no install; per shell
pip install -e .                      # once; also installs the gpp-* commands
```

Editable (`-e`) keeps `runs/` in this directory. A plain `pip install .`
also works: `nsys_config/` and `experiments/` are installed with the
modules, and `runs/` goes in the working directory instead. The install
puts these commands on `PATH`; each is the `python3 -m` form beside it:

<!-- BEGIN GENERATED: commands -- do not edit; regenerate with `python3 -m gpu_perf_profile.common.doc_sections` -->
| Command | Same as | What it does |
|---|---|---|
| `gpp-run-all` | `python3 -m gpu_perf_profile.capture.run_all` | Single-command, end-to-end GPU-utilization study |
| `gpp-preflight` | `python3 -m gpu_perf_profile.capture.preflight` | Verify the machine can actually run the study, before it runs |
| `gpp-capture-sweep` | `python3 -m gpu_perf_profile.capture.run_capture_sweep` | Orchestrate the 6-pass GPU-utilization capture sweep + analysis |
| `gpp-cotenant` | `python3 -m gpu_perf_profile.capture.cotenant_harness` | Measured co-tenant sweep: RAN latency tails with a second workload on the GPU |
| `gpp-validate` | `python3 -m gpu_perf_profile.capture.validate_on_hardware` | Validate the metric-dependent measurement code against a real GPU |
| `gpp-synthetic-capture` | `python3 -m gpu_perf_profile.capture.make_synthetic_capture` | Generate a synthetic Nsight-Systems-style SQLite DB for testing |
| `gpp-measure` | `python3 -m gpu_perf_profile.measure.run_measure` | Measurement entry point: captures in, objective quantities out |
| `gpp-dashboard` | `python3 -m gpu_perf_profile.measure.viz.plot_measurement` | Bokeh dashboard for the measurement document |
<!-- END GENERATED: commands -->

Nsight Systems is needed to produce captures; the analysis itself needs only
the Python dependencies. `pandas` is optional and only used for Nsight
Compute reports.

To check that this copy works, with no GPU and no Nsight:

```bash
python3 -m gpu_perf_profile.selftest.selftest_suite   # exit 0 passed, 1 failed, 77 skipped something
```

It imports every module, runs every command's `--help`, and checks this README
against the tree. It does not check measured values. In the SDK build, configure with
`-DENABLE_GPU_PERF_PROFILE_SELFTEST=ON` and run it as
`ctest -R gpu_perf_profile_selftest`.

**Start with [docs/QUICKSTART.md](docs/QUICKSTART.md)** -- it covers the two things a
fresh clone does not have (test vectors and GPU counter access), where to
configure them, and how to read what comes out.

## Run

From captures you already have:

```bash
python3 -m gpu_perf_profile.measure.run_measure --nsys pass1.sqlite --cells 8 \
        --label mylabel --slot-budget-us 500 --out-dir out
python3 -m gpu_perf_profile.measure.viz.plot_measurement out/measurement_mylabel.json \
        -o out/dashboard.html
```

End to end, driving the workload and capturing as it goes:

```bash
python3 -m gpu_perf_profile.capture.run_all --experiment experiment.json
```

`capture/preflight.py` checks the machine first -- profiler permissions, the
NVTX scope, GPU counter access -- and says what to do about each thing it
finds.

To see the whole thing work without a GPU:

```bash
python3 -m gpu_perf_profile.capture.make_synthetic_capture /tmp/synthetic.sqlite --slots 50
python3 -m gpu_perf_profile.measure.run_measure --nsys /tmp/synthetic.sqlite --cells 1 \
        --label demo --slot-budget-us 500 --peak-dram-bw 896 --out-dir /tmp/out
```

## Your own workload

`capture/adapters/workload_adapters.py` defines `WorkloadAdapter`: what the
framework needs to know to drive a workload, capture it, and read its latency
sweep. One concrete adapter ships as a worked example: `CuBBAdapter`, which
drives `cubb_gpu_test_bench`. Subclass it, register your subclass, and name it
in the experiment's `workload` field. The
framework holds no constant belonging to any particular workload -- if a
method is not implemented you get an error naming it, rather than someone
else's default.

## Reference lines

The dashboard draws no thresholds, because a threshold is a judgement and
this half does not make them. It will draw yours:

```bash
python3 -m gpu_perf_profile.measure.run_measure ... --reference-line resource_knee=0.7
```

These are recorded in the measurement document under `config.reference_lines`
and annotated on the charts. They are your budgets, and nothing in the
analysis reads them.

## Layout

<!-- BEGIN GENERATED: layout -- do not edit; regenerate with `python3 -m gpu_perf_profile.common.doc_sections` -->
| Directory | What is in it |
|---|---|
| `common/` | The field and module manifests, the percentile ladder and the colour palette |
| `capture/` | Driving the workload and collecting captures; `capture/run_all.py` is the entry point |
| `capture/adapters/` | Per-workload integration, and the `WorkloadAdapter` base class |
| `measure/` | Captures in, objective measurements out |
| `measure/viz/` | The measurement dashboard |
| `selftest/` | A self-test for an installed copy: no GPU, no Nsight |
| `experiments/` | Experiment configs, one per board and test case |
| `nsys_config/` | Nsight Systems GPU-metric pass configs, per GPU family |
| `docs/` | Documentation; start with `docs/QUICKSTART.md` |
<!-- END GENERATED: layout -->

`common/layers.py` is worth reading first. It is the manifest that says which
fields are measurements and which are judgements, and it is what makes the
statement "there are no judgements in this tree" checkable rather than a
claim.

## Methodology

[`docs/methodology_measurement.md`](docs/methodology_measurement.md). It covers what is measured — duty cycle, % of
peak and occupancy — why the live nsys
timeline rather than Nsight Compute's counterfactual is the source of truth,
how the concurrent warp-stall mix is obtained without serialising the
workload, and how each metric is derived from raw counters.
