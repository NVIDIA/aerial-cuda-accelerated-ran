# Performance

A simulation has two lifecycle phases with different scaling behavior:

- `gen_drop()` creates geometry, propagation state, attachment, and the initial
  channel. It normally runs once per trial.
- `run()` initializes runtime state and CSI, advances every slot, and assembles
  the results. Active downlink slots perform scheduling, channel evolution,
  reception, link adaptation, HARQ, feedback, and KPI bookkeeping.

Measure both phases when estimating experiment turnaround time. A per-slot number
alone hides one-time costs, while `results.run_seconds / results.num_slots`
includes initialization and CSI warm-up.

## Read this section

- [Breakdown](profiling.md) presents one complete, reproducible run and
  shows where its time is spent.
- [CPU–GPU split](cpu-gpu.md) compares native UMa and GPU3GPP with CPU/CUDA
  tensors across four workloads, with complete-run and active-slot components.
- [Scaling](scaling.md) measures how time and GPU memory change with frequency
  granularity, bandwidth, antennas, UEs, cells, and run length.
- [Controls](tricks.md) explains the configuration choices that
  affect runtime, memory, and model fidelity.
- [Trade-offs](alternatives.md) explains why the channel, scheduler, and
  receiver use their current execution strategies.

## Execution profiles

CUDA `float32`/`complex64` is the scale-oriented path. CPU
`float64`/`complex128` is the high-precision path. The downlink greedy scheduler
is CPU-offloaded during CUDA simulations because its sequential, small-matrix
workload is faster on the host.

Performance depends on the complete scenario: topology, UE density, bandwidth,
channel frequency granularity, antenna dimensions, CSI process, traffic, HARQ,
device, and dtype. Report those settings with every measurement.

!!! note "Future performance history"
    Time-series plots for tracking regressions remain future work. When added,
    plot assets must use transparent backgrounds and theme-aware text: white in
    dark mode and the standard foreground color in light mode.
