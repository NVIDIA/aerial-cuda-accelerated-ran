# PUSCH RX Frontend Optimization

## Objective

Optimize the GPU runtime of the PUSCH RX frontend in NVIDIA Aerial cuPHY.

The metric is `total_run_gpu_time_us`: the sum, across the evaluated patterns,
of each pattern's average GPU time for its three run phases: early-HARQ
sub-slot processing (`Run-P1`), full-slot processing (`Run-P2`) and the copy of
the results to the host (`Run-P3`). The benchmark runs in the processing mode
cuphydriver uses in production: CUDA graphs with early-HARQ sub-slot processing
(`-m 3`). All three phases count, so moving work between them does not lower
the metric. Setup is timed but not scored, because cuphydriver runs it before
the slot's samples arrive; the benchmark mirrors that by giving setup a
scrambled copy of the samples, so work that needs the samples cannot move into
setup. The `Total` row of the benchmark's GPU timing table includes setup; the
metric does not. Each
pattern runs 500 iterations; the first is a warmup that executes normally but
is excluded, so each average covers 499 iterations. Lower is better.

## Workloads

The task configuration selects which of these patterns are evaluated and
profiled. Call `mcp__tools__get_metric_info()` and read its `patterns` field
to see the active set; the `run_evaluation` output also lists a result for
each evaluated pattern. Tools reject any `pattern` value outside the active
set.

| Pattern | Cells | Antennas | UEs/cell | Layers | Slot | PUSCH PRBs/cell |
|---------|-------|----------|----------|--------|------|-----------------|
| `103` | 20 | 4T4R (`nRx=4`) | 8 FDM | 2 | 14 | 252 |
| `79` | 6 | mMIMO (`nRx=64`, 16 Rx ports) | 8 | 1 | 15 | 263 |

All patterns use MCS 27 and 256QAM. Pattern 103 includes UCI-on-PUSCH.

## Platform

`mcp__tools__get_metric_info()` also reports the platform:

- `eval_gpus` — the GPU that evaluation and profiling run on, with its SM
  architecture. Timings and profiles come from this GPU.
- `build_cuda_archs` — every SM architecture the build compiles device code
  for.

Tune for the eval GPU, but every change must compile and stay correct for all
build architectures. Guard architecture-specific code so the other targets
still build.

## In-scope frontend

Paths below are relative to `/opt/nvidia/cuBB/cuPHY/src/cuphy/`.

- Channel estimation: `ch_est/ch_est.cu`
- Noise/interference estimation: `pusch_noise_intf_est/pusch_noise_intf_est.cu`
- CFO/TA estimation: `cfo_ta_est/cfo_ta_est.cu`
- RSRP/RSSI: `pusch_rssi/pusch_rssi.cu`
- Equalizer and soft demapper: `channel_eq/channel_eq.cu` and related headers
- Soft-demapper helpers: `soft_demapper/soft_demapper.cuh`
- UCI-on-PUSCH: `uci_on_pusch/`
- De-rate matching: `rate_matching/rate_matching.cu`
- Pipeline graph construction: `/opt/nvidia/cuBB/cuPHY/src/cuphy_channels/pusch_rx.cpp`

Hotspots differ between workloads. Establish a kernel and stage breakdown for
each evaluated pattern before selecting an optimization.

## Evaluation

Run:

```
mcp__tools__run_evaluation()
```

Evaluation rebuilds cuPHY incrementally, runs each evaluated pattern with CUDA
graphs and early-HARQ sub-slot processing, checks frontend precision and
end-to-end BLER, and returns the summed `Run-P1` + `Run-P2` + `Run-P3` metric
with a per-pattern breakdown. Complete logs are saved to
`/workspace/benchmark_<pattern>.log`.

Correctness has three levels, checked for every evaluated pattern:

1. Equalizer coefficients and soft-demapper LLRs are compared with the
   reference values stored in the test vectors. EQ-coefficient SNR must be at
   least 65 dB and LLR SNR at least 61 dB.
2. Every reported PUSCH transport block and every reported UCI result,
   including the early-HARQ results of the sub-slot phase, must have zero
   BLER and match the test vector. Every UCI that cuPHY's setup classifies as
   early-HARQ (all 160 in pattern 103) must stay early-HARQ, and the number of
   validated TBs, UCIs and frontend checks must match the pattern's test
   vectors (exact counts are set for pattern 103).
3. Results must come from the iteration that is checked, within its timed
   phases. Before every iteration the benchmark fills the host outputs with
   junk. The early-HARQ results are captured when `Run-P1` ends, and every
   result must be final when `Run-P3` ends. Before the checked iteration, a
   decoy iteration runs on scrambled samples, so leftover state from earlier
   iterations cannot stand in for fresh results; every TB that passes its CRC
   in the checked iteration must fail it in the decoy.

Evaluation fails if frontend validation is missing, incomplete, or below
threshold, or if the benchmark reports a fatal check.

The benchmark and its validation (`cuPHY/examples/`), the HDF5 reader it loads
the test vectors with (`cuPHY/src/cuphy_hdf5/`), the logging it reports through
(`cuPHY/nvlog/`) and the test vectors (`testVectors/`), all relative to
`/opt/nvidia/cuBB`, are fixed: `run_evaluation` refuses a change to them, and
the scored evaluation runs on a fresh copy of the tree.

If you add files, stage them (`git add <file>`) before evaluation so they are
included in the generated solution patch. `run_evaluation` refuses to run while
the source tree has untracked source files (`.cu`, `.cuh`, `.h`, `.cpp`, CMake
files and the like) and lists them.

## GPU Access Policy

The GPU is shared and access is serialized across workers. Any ad-hoc GPU run
you launch yourself—a custom test binary, microbenchmark, `nvidia-smi`,
`compute-sanitizer`, or quick correctness check—must use the GPU-lock tool:

```
mcp__tools__run_on_gpu(command="<GPU command>", cwd="/opt/nvidia/cuBB")
```

This acquires the same exclusive lock used by evaluation and profiling.
Do not run GPU work directly in the shell because that bypasses the lock and
can corrupt timing measurements. `run_on_gpu` returns the command exit code,
lock timing, stdout, and stderr, and is hard-capped at 15 seconds. Use it only
for quick staging tests; `run_evaluation` and the profiler tools manage their
own longer GPU-locked runs. CPU-only builds and inspection may run directly in
the shell.

## Profiling workflow

Start with:

- `mcp__tools__run_nsys_profile()` — complete kernel timing.
- `mcp__tools__run_ncu_profile(kernels="<kernel names>")` — throughput,
  occupancy, registers, and stalls.
- `mcp__tools__run_ncu_source(source="<cu basename>")` — source-correlated PC
  sampling.
- `mcp__tools__run_cuda_disasm(source="<cu basename>", mode="both")` — PTX
  and source-annotated SASS.

Profiling tools default to the first evaluated pattern. Pass
`pattern="<pattern>"` to profile a different one.

Use the nsys result to identify the active hotspots. Inspect generated SASS
before making claims about register pressure, spills, instruction selection,
or occupancy.

For roofline analysis, compare measured kernel time with the larger of the
memory-bandwidth and compute-throughput lower bounds. Treat PC sampling as a
within-kernel localization tool; use nsys for cross-stage prioritization.

## Measurement

Run-to-run noise can obscure small changes. Repeat evaluations before claiming
a marginal improvement, compare per-pattern results rather than only the sum,
and confirm that frontend SNR and BLER remain valid.
