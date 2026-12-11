# Trade-offs

The simulator favors an explicit 3GPP channel, CSI feedback, greedy MU-MIMO
scheduling, MMSE-IRC reception, link adaptation, and HARQ.
Faster system-level simulators often make different modeling choices,
so runtime comparisons are meaningful only after matching those features.

## Greedy scheduling remains sequential within each cell

Every accepted UE changes the joint precoder and therefore the score of the next
candidate. The decision order is part of the scheduling model; replacing it
with a fully batched policy would change results rather than merely accelerate
the same algorithm. Cells can run in parallel, but each cell preserves this
greedy decision sequence.

The loop operates on small complex matrices and ragged candidate sets. Whole-
function `torch.compile` encounters data-dependent graph breaks, while launching
the individual operations on a GPU adds more overhead than useful parallelism.
The current CUDA path therefore moves the scheduler working set to the CPU,
runs each cell's decisions there, and returns the resulting schedule and
precoders to the configured device.

The [breakdown](profiling.md) shows the cost of this choice in the
complete system rather than quoting an isolated microbenchmark.

## Channel and receiver are streamed together

gpu3gpp produces one UE chunk at a time and the receiver consumes it immediately.
This avoids keeping an all-UE channel tensor resident and lets large topologies
run with bounded channel memory. The receiver batches effective channels and
covariance pages across eligible UEs before the MMSE solve, then scatters the
post-combining SINR back to the relevant UEs and HARQ processes.

Streaming makes channel generation a nested part of the receive phase. The
profiling harness times chunk production separately and subtracts it from the
receiver row so the published component times remain exclusive.

Within a slot, scheduled-precoder layouts are constructed once per occupied
cell/allocation and shared read-only by the per-UE assembly work. On
free-threaded Python, that assembly uses a small ordered worker pool. It is not
scaled to the cell count: the workers submit CUDA work to the same default stream,
and measurements show diminishing returns after three or four workers. CSI
feedback occasions retain serial UE order for deterministic report and RNG
updates.

## SRS signaling without uplink payload

Enabling SRS in a downlink-only TDD run adds uplink measurement preparation,
feedback warmup, and periodic sounding without enabling uplink payload
processing. The cost depends on the channel dimensions and reporting cadence;
the [feedback guide](../guide/feedback.md#timing) describes the timing and
[measurement assumptions](../guide/feedback.md#srs-measurement-assumptions).

`benchmarks/bench_srs_signaling.py` compares otherwise identical TDD runs with
CSI-RS alone and with CSI-RS plus SRS. Both use `greedy`, float32/complex64,
and two PyTorch threads. The scheduler uses CSI-RS in both runs, so the comparison
measures the cost of producing SRS reports. Choose one of these scenarios:

| Setting | Default small scenario | `--scenario reference-21` |
| --- | --- | --- |
| Cells / UEs per cell | 3 / 1 | 21 / 10 |
| Channel / bandwidth | Native UMa / 20 MHz | gpu3gpp UMa, PRBG / 100 MHz |
| BS / UE antenna ports | 8 / 2 | 64 / 4 |
| Scheduler / receiver workers | 1 / 1 | Automatic, as in the reference profile |
| TDD slots | 11, repeating `DDDSU` | 10, repeating `DDDSU` |
| CSI-RS / SRS periods | 2.5 ms / 2.5 ms | 10 ms / 10 ms |
| CSI-RS / SRS update slots | 0, 5, 10 / 4, 9 | 0 / 4 |

The larger scenario reuses the [21-cell reference configuration](profiling.md#scenario)
with TDD timing. Its ten slots contain six downlink slots, two special slots,
and two uplink slots. Compare its paired runs to measure the incremental SRS
cost; their totals are not directly comparable with the published FDD profile,
which has ten active downlink slots.

```bash
uv run python benchmarks/bench_srs_signaling.py \
  --device cpu --repeats 3
uv sync
uv run python benchmarks/bench_srs_signaling.py \
  --scenario reference-21 \
  --device cuda --seed 0 --repeats 3
```

Each configuration runs in a fresh process for every repetition, and the script
reports medians. The primary comparison is **slot-execution time** (`slot_loop_s`),
measured directly around the complete slot loop. It includes downlink processing,
serving-channel preparation for SRS, periodic feedback production, and slot
orchestration. It excludes initialization and result finalization.

Run initialization (`setup_s`) includes runtime-state allocation and both feedback
warmups. It is paid once per `Simulation.run()` call. Drop preparation (`drop_s`)
is reported separately, while `run_s` includes initialization, slot execution,
and finalization. Warmup times are subsets of initialization; periodic producer
time is a subset of slot execution. These nested times must not be added to
their containing totals.

Timing excludes initial imports and configuration construction; lazy backend
initialization and first-use solver costs are included. CUDA is synchronized at
each measurement boundary. Each pair checks geometry and downlink results for
exact equality on CPU or PyTorch's default dtype tolerances on CUDA, plus
feedback occasions and the absence of uplink payload results.

Host memory is whole-process peak RSS, including imports, or `null` when
unavailable. CUDA memory is PyTorch's peak allocated and reserved memory across
drop generation and execution. It excludes cu3gpp/CuPy allocations and the
CUDA driver and context, so it does not measure total GPU memory. See the
[profiling guidance](profiling.md#other-profiling-tools) for backend-specific
accounting. Measurements from the small scenario do not establish a scaling
limit or predict the larger scenario's runtime and memory requirements.

For the 21-cell TDD scenario, three paired runs with seed 0 on an AMD EPYC 7742
host and one NVIDIA A100-SXM4-40GB produced the following medians. These measurements
used runtime commit `a55da95`, PyTorch 2.13.0+cu132, and cu3gppchan 0.1.3.

| Measurement | CSI-RS only | CSI-RS and SRS | Absolute increase | Relative increase |
| --- | ---: | ---: | ---: | ---: |
| **Slot execution, excluding initialization (s)** | **6.29** | **7.30** | **1.01** | **16.1%** |
| Run initialization, including feedback warmup (s) | 1.25 | 39.56 | 38.31 | 3,060.8% |
| SRS warmup, included in initialization (s) | 0.00 | 38.33 | 38.33 | — |
| Drop preparation (s) | 5.40 | 5.54 | 0.14 | 2.6% |
| Total `run()` time, including initialization (s) | 7.54 | 46.87 | 39.33 | 521.4% |
| PyTorch peak allocated GPU memory (MiB) | 1952.64 | 3217.38 | 1264.74 | 64.8% |
| PyTorch peak reserved GPU memory (MiB) | 4214.00 | 7156.00 | 2942.00 | 69.8% |

Percentage increases are relative to the CSI-RS-only median and are calculated
before rounding. A dash indicates a zero baseline, for which the percentage
increase is undefined.

Slot execution increased by approximately 16% over this ten-slot run, which
contains one SRS occasion. The periodic producer took 0.76 s; its preceding
serving-channel preparation and surrounding orchestration are also included in
the slot-execution total. Warmup currently generates reports one UE at a time,
whereas periodic production batches UEs. Its separate startup cost should not
be applied to every slot. Component medians need not sum to the median total.

All paired geometry, downlink result, feedback occasion, and no-uplink-payload
checks passed. This short measurement includes first-use costs and describes
one host and revision; it does not establish steady-state overhead or a scaling
limit.

## Fidelity choices are not implementation optimizations

Channel frequency coarsening, strong-interferer selection, channel freezing,
and changes to scheduler decision order alter the model. Chunked generation,
cached tables, batched MMSE pages, and choosing the faster execution device for
an unchanged kernel preserve the selected model.

The [controls](tricks.md) page labels these categories explicitly.
Report every fidelity-affecting setting with benchmark results and compare KPI
distributions as well as runtime.

## Why keep this simulator?

[Sionna](https://nvlabs.github.io/sionna/) and Aerial SLS optimize for different
research loops. Sionna emphasizes modularity, GPU acceleration, and
differentiability. Aerial SLS emphasizes explicit system mechanisms and maximum
performance within a known hardware budget.

| Dimension | Aerial SLS | Sionna |
|---|---|---|
| Modeling focus | An explicit slot loop joining CSI feedback, greedy MU-MIMO scheduling, MMSE-IRC, link adaptation, HARQ, traffic, and wall-clock results | A broader differentiable communication stack; [Sionna SYS](https://nvlabs.github.io/sionna/sys/) provides physical-layer abstraction, link adaptation, power control, scheduling, and network topologies |
| Channel focus | TR 38.901 channel evolution through native or gpu3gpp backends, with the same channel state consumed by feedback and reception | 3GPP channel models in Sionna PHY and environment-specific propagation through [Sionna RT](https://nvlabs.github.io/sionna/rt/) |
| Execution objective | Fit the selected model to the available hardware through streaming, chunking, bounded intermediates, and selective CPU offload | Keep blocks differentiable and highly accelerated for simulation, learning, and gradient-based optimization |
| GPU strategy | Use CUDA for large tensor kernels, but move small sequential work to the CPU when that is faster and use chunk sizes that respect available VRAM | Sionna PHY and SYS use PyTorch; Sionna RT uses Mitsuba 3 and Dr.Jit to JIT-compile differentiable ray-tracing kernels |
| CPU support | The same public API supports a portable CPU/native path and a high-precision float64 profile | Sionna can run without a GPU; Sionna RT uses Dr.Jit's LLVM backend for CPU execution |
| Differentiability | Not an interface requirement; implementations can optimize freely around stateful system procedures | A core design goal that enables end-to-end gradient flow and trainable components |

The Dr.Jit trade-off applies specifically to Sionna RT, not to Sionna PHY or
SYS. Sionna RT uses JIT-compiled differentiable workloads; Aerial SLS does not
make differentiability an interface requirement. It instead treats peak memory
as an explicit constraint and chunks work to fit heterogeneous hardware. This
is a difference in design objective, not a universal claim about which project
uses fewer resources.

Keep this simulator when the current system mechanisms or
bounded-memory execution are part of the experiment. Prefer Sionna when
differentiable optimization, trainable communication blocks, or
environment-specific ray tracing is central. In either direction, align the
models first and compare shared scenarios distributionally rather than treating
runtime alone as an equivalent-model benchmark.
