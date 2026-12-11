# Phase 2 Test Scripts

Phase 2 measures the standalone cuPHY example:

```bash
./build.x86_64/cuPHY/examples/pusch_rx_multi_pipe/cuphy_ex_pusch_rx_multi_pipe \
    -i ./testVectors/TVnr_7201_PUSCH_gNB_CUPHY_s0p0.h5
```

Two measurements, each a separate run of the binary (so nsys overhead never
pollutes the power numbers):

1. **Power/GPU run** — a background `nvidia-smi` sampler (10 ms period, same
  query as `testBenches/perf/measure/TDD/execute.py`: sm/mem clocks, power
   draw, memory used, GPU/memory utilization, temperature) runs while the
   binary executes `-r` iterations. The CSV capture is converted to a
   `*_power_graphs_avg_*.json` in the exact schema consumed by the unchanged
   perf plot scripts.
2. **nsys run** — the binary runs under low-overhead `nsys profile`
  (`-s none --cpuctxsw=none --cuda-event-trace=false -t cuda --cuda-graph-trace node`)
   using the same `-m` proc mode as the power run; per-kernel latency stats
   (count/sum/mean/min/max/p50/p90/p99) are extracted with
   `nsys_parser.py` (the Phase 2 parser in this directory), which captures
   all GPU kernels unconditionally — no static name map. This makes the
   output directly comparable across NN model implementations (TensorRT,
   ML-based ChEst, etc.) without any parser changes. Both stream mode (proc-mode 0)
   and graph mode (proc-mode 1) are supported: `--cuda-graph-trace node`
   causes nsys to expand CUDA graph nodes so CUPTI captures individual
   kernel launches in both modes.

In both runs the GPU state (graphics clock lock, power limit, persistence
mode) is saved → applied → restored, mirroring `testBenches/perf/measure.py`.

## Prerequisites

- Aerial container on a GPU machine; `cuphy_ex_pusch_rx_multi_pipe` built.
- `nvidia-smi` on PATH; root or passwordless `sudo` for the state-change
commands (`-lgc`, `-pl`, `-pm`).
- `nsys` on PATH (Nsight Systems, ships in the container) unless `--skip-nsys`.
Hardware-based CUDA tracing (`-t cuda`) requires that the CUDA userspace
version matches the host kernel driver (no `cuda-compat-*` version split).
nsys is run under `sudo -E` when not root, since `RmProfilingAdminOnly=1`
denies perf counters to non-root processes even in a privileged container
(host-wide alternative: `options nvidia NVreg_RestrictProfilingToAdminUsers=0`
in `/etc/modprobe.d/` + reboot). When either requirement is unmet, CUPTI
silently produces no `CUPTI_ACTIVITY_KIND_KERNEL` rows.
- Python 3 with `matplotlib`/`numpy` for the plot stage.

## Usage

```bash
cd $cuBB_SDK

# All defaults (proc-mode 1 for both power and nsys)
python3 testBenches/phase2_test_scripts/run_perf_tests.py

# Custom iteration count and run ID
python3 testBenches/phase2_test_scripts/run_perf_tests.py \
    --run-id smoke1 -r 500

# Skip power limit change; both runs in graph mode (default)
python3 testBenches/phase2_test_scripts/run_perf_tests.py \
    --power none -m 1

# Kernel latency only (skip power stage)
python3 testBenches/phase2_test_scripts/run_perf_tests.py --skip-power

# ML-based ChEst channel estimator: the binary's -t (and any other binary flag)
# is passed through verbatim
python3 testBenches/phase2_test_scripts/run_perf_tests.py \
    -i testVectors/TVnr_ULMIX_8605_PUSCH_gNB_CUPHY_s0p7.h5 \
    -m 0 -t cuPHY/config/ml_chest_config.yaml
```

### Binary options — pass-through

The harness forwards unrecognized `cuphy_ex_pusch_rx_multi_pipe` parameters
verbatim
(`-t`, `-H`, `-K`, `-L`, `--H`, …; see the binary's `-h` for the full list),
so new binary flags need no harness changes.

The binary executes from `runs/<run-id>/*_run/`, not from the invocation
directory, so the managed `-i` path and forwarded `-t` YAML path are resolved
to absolute paths first. Other pass-through paths remain relative to the stage
work directory. A bare `--` separator is accepted and dropped. Managed binary
flags (`-i`, `-g`, `-m`, and `-r`) are still parsed by the harness from the
remaining arguments; only unrecognized options are forwarded to the binary.
Harness-only options (`--freq`, `--skip-nsys`, …) must appear *before* the `--`
or they are treated as unrecognized binary pass-through options.

Four binary flags are also read by the harness itself, with defaults applied
when omitted:

| Flag | Default                                         | Used by the harness for                              |
| ---- | ----------------------------------------------- | ---------------------------------------------------- |
| `-i` | `testVectors/TVnr_7201_PUSCH_gNB_CUPHY_s0p0.h5` | Preflight check + artifact usecase tag               |
| `-g` | 0                                               | `nvidia-smi` clock lock / telemetry GPU selection    |
| `-m` | 1 (graphs)                                      | Run metadata; same mode for power and nsys runs      |
| `-r` | 1000                                            | Run metadata; same count for power and nsys runs     |

Each managed flag must use the separate `-x <value>` form and may appear only
once. Missing values, attached forms such as `-m1`, and duplicates are rejected
before a run directory is created. `-t` receives the same malformed/duplicate
checks, and its YAML path must exist.

The previous long spellings remain available as deprecated aliases and print a
migration warning: `--tv` → `-i`, `--gpu` → `-g`, `--proc-mode` → `-m`, and
`--iterations` → `-r`. Mixing an alias with its short form is a duplicate error.

### Harness-only options (no binary counterpart)

| Option         | Default                                         | Description                                                 |
| -------------- | ----------------------------------------------- | ----------------------------------------------------------- |
| `--sdk-root`   | `$cuBB_SDK` or `/opt/nvidia/cuBB`               | SDK root directory                                          |
| `--binary`     | `build.x86_64/…/cuphy_ex_pusch_rx_multi_pipe`   | Example binary                                              |
| `--run-id`     | `manual_<timestamp>`                            | Run directory name                                          |
| `--freq`       | 1610 MHz                                        | Graphics clock lock (same as `run_p3_test.sh`)              |
| `--power`      | 165 W                                           | Power limit; `none` to leave untouched                      |
| `--skip-power` | off                                             | Skip the power/GPU measurement stage                        |
| `--skip-nsys`  | off                                             | Skip the nsys per-kernel latency stage                      |


## Artifacts

All artifacts land in `testBenches/phase2_test_scripts/runs/<run-id>/`, which
is excluded from git (see `.gitignore`):

```text
testBenches/phase2_test_scripts/runs/<run-id>/
├── charts/
│   ├── power.png                        # testBenches/perf/power.py       (freq CDF + power vs time)
│   ├── memory.png                       # testBenches/perf/memory_plot.py (mem-freq CDF + mem used)
│   ├── temperature.png                  # testBenches/perf/temperature_plot.py
│   └── utilization.png                  # ./utilization_plot.py (GPU + memory utilization vs time)
├── p2_power_graphs_avg_PUSCH7201.json   # telemetry samples; plottable by perf scripts
├── p2_summary.json                      # binary-reported pipeline total GPU/CPU time [usec]
├── p2_kernel_latency.json               # per-kernel latency stats from nsys_parser.py
├── p2_PUSCH7201.nsys-rep                # raw Nsight Systems capture
├── run.log                              # tee'd log of all stages
├── perf_run/                            # work dir: power.txt raw CSV, binary stdout
└── nsys_run/                            # work dir: binary stdout of the profiling run
```

Final artifacts are **moved** from the work dirs to the run root; the work
dirs keep only raw/intermediate files.

The `PUSCH7201` usecase tag in the artifact names is derived from the `-i`
test vector filename (channel + TV id, e.g. `TVnr_ULMIX_8605_PUSCH_…`
→ `PUSCH8605`); unrecognized filenames fall back to the full stem.

### `p2_kernel_latency.json` schema

```json
{
  "source": "p2_PUSCH7201.nsys-rep",
  "kernel_count": 13000,
  "total_kernel_busy_us": 223640.3,
  "kernels": [
    {
      "kernel": "ldpc2_BG2_split_index_bp_x2_desc_dyn_highp_tb",
      "count": 1000,
      "latency": {
        "sum_us": 163080.1,
        "mean_us": 163.08,
        "min_us": 162.59,
        "max_us": 163.59,
        "p50_us": 163.01,
        "p90_us": 163.36,
        "p99_us": 163.46
      }
    }
  ]
}
```

Kernels are sorted by total GPU time descending. Infrastructure kernels
(`convert_kernel`, `delay_kernel_us`, `graphs_empty_kernel`) are excluded
from the output.

### Power JSON compatibility

The `p2_power_graphs_avg_*.json` schema matches `measure/TDD/run.py`'s power
output — `{"testConfig": {"gpuName", "sweeps", …}, "01": [[7 string fields], …]}`
— so any perf plot script can be re-run standalone:

```bash
python3 $cuBB_SDK/testBenches/perf/power.py \
    --filenames p2_power_graphs_avg_PUSCH7201.json --cells 1
```



## Notes

- `testConfig.sweeps` carries the iteration count (used only in plot legends).
- The nsys trace includes all iterations; p50/p90/p99 at N ≥ 500 are robust
against startup variance.
- To compare TensorRT vs ML-based ChEst kernel latency: run each configuration with the
same `-r` and `--freq` (varying only the binary flags under test, e.g.
`-t cuPHY/config/ml_chest_config.yaml`), then diff the two `p2_kernel_latency.json` outputs.
The parser captures all kernels by name, so new ML-based ChEst-specific kernels appear
automatically without any parser changes.
