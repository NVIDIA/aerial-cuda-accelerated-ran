# Breakdown

The published profile runs **10 FDD downlink slots**, all of which are active.
With the MR !292 receiver implementation, one complete run takes **15.64 s**
on the reference server, averaging **0.80 s per active slot**.

!!! info "Laptop rerun pending"

    The laptop column retains the earlier 58.96 s complete-run and 3.62 s
    active-slot measurements. Its post-MR !292 rerun will update these values
    before comparing the machines.

## Scenario

Each measurement uses a cold process with no unreported warm-up simulation:

| Setting | Value |
|---|---|
| Topology | 21 cells (7 three-sector sites) |
| UEs | 10 per cell, 210 total |
| Channel | gpu3gpp UMa, `freq_granularity="prbg"` |
| PHY | 100 MHz, 30 kHz SCS |
| Direction | FDD downlink; all 10 slots are active |
| CSI | CSI-RS, rank up to 2, 10 ms availability |
| Scheduler | greedy proportional-fair MU-MIMO |
| Scheduler threads | 21; automatic, one per cell on free-threaded Python |
| Receiver threads | 3; automatic on free-threaded Python |
| Traffic / HARQ | full buffer / off |
| Seed | 0 |
| Device / dtype | CUDA, `float32` / `complex64` |

## Machines

Both machines use gpu3gppchan 0.1.6, cuPHY, and a 64-entry TBS sizing cache.
Results come from three independent cold-process runs: the server breakdown
uses the median complete-run sample, while laptop figures use component means.

| Setting | Reference server | Laptop |
|---|---|---|
| CPU | 2 × 24-core Intel Xeon Gold 6336Y; 48 physical cores; SMT off | Intel Core Ultra 7 165H, 16 cores / 22 threads |
| Host memory | 540 GB | 32 GB |
| GPU | NVIDIA RTX PRO 6000 Blackwell Server Edition, 96 GB | NVIDIA RTX 1000 Ada Generation Laptop GPU, 6 GB |
| Environment | Linux | Windows 11 |
| Python | 3.14.7, free-threaded with the GIL disabled | 3.14.0, free-threaded with the GIL disabled |
| PyTorch | 2.13.0+cu132 | 2.13.0+cu132 |
| CuPy | 14.1.1 | 14.2.0 |
| CUDA runtime | 13.2 | 13.2 |
| NVIDIA driver | 610.43.02 | 596.41 |
| CPU worker use | Up to 21 scheduler workers or 3 receiver workers; the phases do not overlap | Same configured limits |
| Pre-run load | Host otherwise idle; both GPUs at 0% utilization with no allocated memory | GPU at 0–1% utilization with 10 MiB used; background host load uncontrolled |

The worker counts describe configured parallelism, not sampled CPU utilization.
With SMT off on the server, one active worker thread occupies up to one physical
core; 24 threads would therefore mean up to 24 cores, not 12.

!!! info "Linux / WSL"

    Earlier measurements on this laptop were about 15–20% faster under WSL
    than native Windows. The figures here use native Windows.

## Complete-run breakdown

Each percentage is relative to the immediately enclosing phase. Child rows are
exclusive and add up to their parent, apart from displayed rounding. Laptop
times and shares use the mean timing for each component across the three runs.

![Complete-run wall times for the reference server and laptop, split by phase.](../img/complete-run-breakdown.svg)

| Component | Server time | Server share | Laptop time | Laptop share |
|---|---:|---:|---:|---:|
| **Complete run** | **15.64 s** | — | **58.96 s** | — |
| &nbsp;&nbsp;`gen_drop()` | 6.16 s | 39.4% | 19.60 s | 33.2% |
| &nbsp;&nbsp;`run()` | 9.49 s | 60.6% | 39.36 s | 66.7% |
| &nbsp;&nbsp;&nbsp;&nbsp;Initialization and CSI warm-up | 1.51 s | 15.9% | 3.15 s | 8.0% |
| &nbsp;&nbsp;&nbsp;&nbsp;All 10 slots | 7.96 s | 83.9% | 36.21 s | 92.0% |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Scheduler | 5.33 s | 67.0% | 11.58 s | 32.0% |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Channel generation | 0.55 s | 6.9% | 6.15 s | 17.0% |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Receiver and CSI processing | 1.47 s | 18.5% | 16.45 s | 45.4% |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Remaining slot orchestration | 0.60 s | 7.6% | 2.03 s | 5.6% |
| &nbsp;&nbsp;&nbsp;&nbsp;Finalization and results | 0.02 s | 0.2% | 0.00 s | 0.0% |

## Per-slot view

Because every slot in this FDD downlink run is active, the 10-slot totals can be
reported directly as mean wall time per active slot:

<div class="performance-slot-charts" markdown="span">
![Reference-server active-slot time split among scheduler, channel, receiver and CSI, and remaining orchestration.](../img/active-slot-server.svg)
![Laptop active-slot time split among scheduler, channel, receiver and CSI, and remaining orchestration.](../img/active-slot-laptop.svg)
</div>

| Active-slot component | Server time | Server share | Laptop time | Laptop share |
|---|---:|---:|---:|---:|
| **Complete active slot** | **0.80 s** | **100.0%** | **3.62 s** | **100.0%** |
| Scheduler | 0.53 s | 67.0% | 1.16 s | 32.0% |
| Channel generation | 0.05 s | 6.9% | 0.62 s | 17.0% |
| Receiver and CSI processing | 0.15 s | 18.5% | 1.65 s | 45.4% |
| Remaining slot orchestration | 0.06 s | 7.6% | 0.20 s | 5.6% |

The active-slot figures exclude one-time work. Amortized across this specific
10-slot run, `run()` takes 0.95 s per slot on the server and 3.94 s per slot on
the laptop after including initialization and CSI warm-up. The complete run
takes 1.56 s per slot on the server and 5.90 s per slot on the laptop after also
including `gen_drop()`.

`gen_drop()` includes parameter and table construction, memory checks, UE
placement, propagation state, attachment, and initial channel generation.
Initialization and CSI warm-up covers runtime-state construction and the initial
CSI-RS report for every UE. The channel row measures gpu3gpp chunk generation
during active slots. The receiver row excludes that nested channel time and
includes covariance construction, MMSE-IRC, PHY abstraction, and CSI updates.
Remaining slot orchestration includes traffic, HARQ-off state transitions, link
adaptation feedback, statistics, and Python control flow.

This run configures CSI-RS only, not SRS. At 30 kHz SCS, the 10 ms feedback
period spans 20 slots, so slot 0 is the only periodic CSI-RS occasion inside this
10-slot measurement.

The scheduler now accounts for 67.0% of server active-slot time.
Receiver and CSI processing consumes 18.5%, and PRBG-level channel generation
accounts for 6.9%.

!!! note "Comparing with CPU–GPU split"

    [CPU–GPU split](cpu-gpu.md#compared-with-breakdown) uses subcarrier channels,
    which select serial per-UE receiver assembly. This PRBG reference uses batched
    assembly with up to three workers. Its shorter receiver time is not directly
    comparable; the linked page includes a matched 20 MHz diagnostic.

The retained laptop breakdown attributes 17.0% of active-slot time to channel
generation and 1.65 s/slot to receiver and CSI processing. The pending rerun will
show how receiver batching affects that machine.

## Reproduce the profile

Install the declared GPU channel dependency, confirm the selected GPU is idle,
and run the benchmark harness:

```bash
uv sync
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
nvidia-smi pmon -c 1
uv run python benchmarks/bench_slot_breakdown.py
```

The script fixes every scenario value listed above, uses the installed channel
and current PHY model, synchronizes CUDA at each timed boundary, and prints a
Markdown-ready table. It restores all instrumented functions after the run.

This measurement is a reference point, not a portable performance guarantee.
GPU sharing, CPU contention, clocks, driver and library versions, and thermal
state all affect the result. The scheduler runs on the CPU during this CUDA
simulation, so host load can change its time even when receiver time is stable.

## Other profiling tools

Use `cProfile` to investigate the CPU-offloaded scheduler and NVIDIA Nsight
Systems to inspect CUDA kernels, transfers, and host gaps. PyTorch Profiler
attributes torch operations but cannot see every allocation owned by the gpu3gpp
extension.

For memory measurements, `torch.cuda.max_memory_allocated()` covers only the
torch allocator. Use `nvidia-smi` or CUDA free-memory APIs when process-level
gpu3gpp allocations matter.

!!! tip "Hardware sensitivity"

    - **Scheduler:** CUDA simulations offload scheduling to the CPU, so worker
      count and per-thread performance affect the largest server slot phase.
    - **Channel generation:** This phase is GPU-sensitive; finer granularity,
      especially subcarrier-level channels, can make it much slower.
    - **Receiver and CSI:** Processing combines CPU metadata work with GPU
      covariance, MMSE and PHY abstraction. Compare the machines after the
      laptop rerun uses the same receiver implementation.
