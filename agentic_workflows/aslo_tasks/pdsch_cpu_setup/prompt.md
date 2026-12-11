# PDSCH TX CPU Setup Optimization

## Objective

Optimize the CPU-side latency of `cuphySetupPdschTx` in the NVIDIA Aerial
cuPHY downlink pipeline.

The metric is `total_cpu_setup_us`: the sum of average CPU-Setup times across
the evaluated slot cases, each measured for 500 iterations. Lower is better.

## Workloads

The task configuration selects which of these slot cases are evaluated and
profiled. Call `mcp__tools__get_metric_info()` and read its `patterns` field
to see the active set; the `run_evaluation` output also lists a result for
each evaluated case. Tools reject any `pattern` value outside the active set.

| Case | Cells | UEs/cell | Layers | PRBs per cell | PDSCH symbols | TBs | Notes |
|------|-------|----------|--------|---------------|---------------|-----|-------|
| `103_a` | 20 | 6 FDM | 4 | 5×46 + 43 | 1–12 | 120 | TRS + CQI CSI-RS |
| `103_b` | 20 | 6 FDM | 4 | 5×46 + 43 | 1–13 | 120 | TRS |
| `103_c` | 20 | 6 FDM | 4 | 5×46 + 43 | 1–5 | 120 | S slot |
| `79_a` | 6 | 16 MU-MIMO | 1 | 253 shared | 1–13 | 96 | SSB |
| `79_b` | 6 | 16 MU-MIMO | 1 | 273 shared | 2–13 | 96 | |
| `79_c` | 6 | 16 MU-MIMO | 1 | 273 shared | 1–5 | 96 | Short burst |
| `79_d` | 6 | 16 MU-MIMO | 1 | 273 shared | 1–13 | 96 | Bulk DL |
| `79_e` | 6 | 16 MU-MIMO + 1 | 1 | 265 shared + 8 | 1–13 | 102 | Control-channel UE |

All cases use MCS 27 and 256QAM. Pattern 103 is 4T4R with identity precoding;
Pattern 79 is mMIMO.

## Platform

`mcp__tools__get_metric_info()` also reports the platform:

- `eval_gpus` — the GPU that evaluation and profiling run on, with its SM
  architecture.
- `build_cuda_archs` — every SM architecture the build compiles device code
  for.

Every change must compile and stay correct for all build architectures. Guard
architecture-specific device code so the other targets still build.

## Primary source

Paths are relative to `/opt/nvidia/cuBB/`.

- `cuPHY/src/cuphy_channels/pdsch_tx.cpp` — `cuphySetupPdschTx`,
  `expandParametersMultipleCells`, and the `prepare*MultipleCells` functions.
- `cuPHY/src/cuphy_channels/pdsch_tx.hpp` — PDSCH state and batching data.
- `cuPHY/src/cuphy/utils.cuh` — per-TB parameter derivation.
- `cuPHY/src/cuphy/crc/crc.cu` — CRC setup.
- `cuPHY/src/cuphy/error_correction/ldpc_encode.cu` — LDPC setup.
- `cuPHY/src/cuphy/dl_rate_matching/dl_rate_matching.cu` — rate matching.
- `cuPHY/src/cuphy/pdsch_dmrs/pdsch_dmrs.cu` — DMRS setup.

The setup path performs parameter extraction, TB parameter derivation, CRC
batch construction, rate-matching setup, LDPC batching, DMRS setup, CSI-RS RE
map computation, descriptor copies, and CUDA graph-node updates. The cost
breakdown differs between workloads, so profile before choosing a target.

## Correctness

Evaluation checks CRC, LDPC, modulation status, and final PDSCH output against
the HDF5 golden data for every cell in every evaluated case. When a case uses
precoding, the benchmark reports that the intermediate modulation comparison
is unavailable; the final-output comparison still applies.

## Evaluation

Run:

```
mcp__tools__run_evaluation()
```

The tool incrementally rebuilds cuPHY, runs each evaluated case in CUDA graph
mode, performs correctness checks, reports each case, and returns their summed
CPU-Setup metric. Full logs are written to `/workspace/benchmark_<case>.log`.

If you add files, stage them (`git add <file>`) before evaluation so they are
included in the generated solution patch. `run_evaluation` refuses to run while
the source tree has untracked source files (`.cu`, `.cuh`, `.h`, `.cpp`, CMake
files and the like) and lists them.

## Profiling

Profiling tools run one case at a time. Replace `<case>` with an exact case
name from the Workloads table that is in the active set, such as `103_a`,
`103_b`, or `103_c`:

- `mcp__tools__run_nsys_profile(pattern="<case>")`
- `mcp__tools__run_ncu_profile(pattern="<case>", kernels="convert_bits_to_bits_kernel")`
- `mcp__tools__run_perf_profile(pattern="<case>")`
- `mcp__tools__run_perf_hotspots(pattern="<case>")`
- `mcp__tools__run_perf_cache_misses(pattern="<case>")`
- `mcp__tools__run_perf_annotate(pattern="<case>", symbol="<hot symbol>")`

Omitting `pattern` profiles only the first evaluated case. A family name such
as `103` also profiles only that family's first case (`103_a`), not every case
in the family. To profile each case, call the tool once per case name.
Evaluation always runs every evaluated case; profile more than one case when
an optimization is sensitive to symbol count or allocation shape.

For temporary phase attribution, add NVTX ranges around candidate setup
regions, profile, and remove the instrumentation from the final solution.

## Measurement

CPU setup timing has scheduler and driver jitter. Confirm small improvements
with repeated evaluations and compare per-case results, not only the summed
metric.
