# Scaling

Simulation cost depends on both the physical scenario and the numerical
resolution used to represent it. The measurements below vary one setting at a
time around the [reference scenario](profiling.md): 21 cells, 10 UEs per cell,
100 MHz, 64 BS ports, 4 UE ports, PRBG channel granularity, and 10 active FDD
downlink slots.

These are measured trends on the reference system, not portable performance
guarantees or equivalently accurate alternatives. Frequency granularity,
bandwidth, antenna dimensions, UE density, and topology all change the modeled
system. Run length is the only sweep that changes experiment duration without
changing the per-slot physical model.

## Method

Each point is the median of three runs, with every run launched in a fresh
process. The tables separate the complete lifecycle from `gen_drop()` and mean
active-slot time. Scheduler, channel, and receiver / CSI rows are exclusive
components of the active-slot time; the difference is remaining orchestration.
GPU memory is the peak process allocation observed by polling `nvidia-smi` at
100 ms intervals, so short-lived peaks may be missed.

All sweeps use seed 0, CUDA `float32` / `complex64`, and the software and
hardware listed under [Breakdown](profiling.md#scenario). The reference point is
remeasured independently in every sweep; small differences between its rows
show run-to-run variation. “Slot vs reference” normalizes mean active-slot time
to that sweep's reference row.

## Frequency granularity

| Value | Derived scale | Complete run | `gen_drop()` | Active slot | Scheduler | Channel | Receiver / CSI | GPU memory | Slot vs reference |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Subcarrier | 3264 channel bins | 30.33 s | 4.43 s | 2.41 s | 0.33 s | 0.25 s | 1.65 s | 72.25 GiB | 2.60× |
| PRB | 272 channel bins | 13.82 s | 4.13 s | 0.82 s | 0.29 s | 0.06 s | 0.39 s | 17.10 GiB | 0.89× |
| **PRBG** | **17 channel bins** | **14.85 s** | **4.12 s** | **0.93 s** | **0.38 s** | **0.05 s** | **0.42 s** | **7.60 GiB** | **1.00×** |

Subcarrier resolution is the clear cost outlier: it uses 9.5× the observed GPU
memory and takes 2.60× as long per active slot as PRBG.

!!! note "PRB was faster here, not inherently"

    PRB was faster only because this seed produced cheaper downstream scheduling
    and receiver work, not because its channel generation was faster. Runtime is
    scenario-dependent, while PRBG clearly used less GPU memory (7.60 GiB versus
    17.10 GiB).

## Bandwidth

| Value | Derived scale | Complete run | `gen_drop()` | Active slot | Scheduler | Channel | Receiver / CSI | GPU memory | Slot vs reference |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 MHz | 48 scheduled RBs / 3 allocations | 9.44 s | 4.20 s | 0.38 s | 0.09 s | 0.05 s | 0.16 s | 3.76 GiB | 0.41× |
| 50 MHz | 128 scheduled RBs / 8 allocations | 11.38 s | 4.12 s | 0.59 s | 0.20 s | 0.05 s | 0.25 s | 4.50 GiB | 0.64× |
| **100 MHz** | **272 scheduled RBs / 17 allocations** | **14.79 s** | **4.12 s** | **0.92 s** | **0.38 s** | **0.05 s** | **0.41 s** | **7.60 GiB** | **1.00×** |

!!! info "Bandwidth cost follows allocations, approximately"

    Scheduler and receiver costs grow roughly with allocation count, not
    strictly 1:1 with bandwidth. PRBG channel generation remained 0.05 s at the
    displayed precision.

## Antenna ports

The BS-port sweep keeps the 12 × 8 physical panel fixed and changes its
subarray grouping. The UE-port sweep changes the dual-polarized UE array.

### BS ports

| Value | Derived scale | Complete run | `gen_drop()` | Active slot | Scheduler | Channel | Receiver / CSI | GPU memory | Slot vs reference |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 BS ports | 12×8 panel / 6×2 subarray | 12.14 s | 3.33 s | 0.74 s | 0.28 s | 0.02 s | 0.36 s | 5.05 GiB | 0.80× |
| 32 BS ports | 12×8 panel / 3×2 subarray | 12.82 s | 3.58 s | 0.79 s | 0.30 s | 0.03 s | 0.37 s | 5.87 GiB | 0.85× |
| **64 BS ports** | **12×8 panel / 3×1 subarray** | **14.85 s** | **4.12 s** | **0.92 s** | **0.38 s** | **0.05 s** | **0.41 s** | **7.60 GiB** | **1.00×** |

### UE ports

| Value | Derived scale | Complete run | `gen_drop()` | Active slot | Scheduler | Channel | Receiver / CSI | GPU memory | Slot vs reference |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 UE ports | 1×1 dual-polarized UE array | 13.98 s | 4.11 s | 0.84 s | 0.35 s | 0.02 s | 0.39 s | 10.30 GiB | 0.91× |
| **4 UE ports** | **1×2 dual-polarized UE array** | **14.85 s** | **4.12 s** | **0.93 s** | **0.38 s** | **0.05 s** | **0.42 s** | **7.60 GiB** | **1.00×** |
| 8 UE ports | 2×2 dual-polarized UE array | 15.95 s | 4.21 s | 1.02 s | 0.37 s | 0.14 s | 0.43 s | 12.38 GiB | 1.10× |

BS-port scaling is visible across setup, slot time, and memory. UE-port wall
time grows more mildly. The UE-port memory samples are non-monotonic, so they
should be treated as observed peaks rather than a reliable memory model.

## UE density

| Value | Derived scale | Complete run | `gen_drop()` | Active slot | Scheduler | Channel | Receiver / CSI | GPU memory | Slot vs reference |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 UEs/cell | 105 total UEs | 10.90 s | 4.02 s | 0.60 s | 0.22 s | 0.03 s | 0.28 s | 5.39 GiB | 0.64× |
| **10 UEs/cell** | **210 total UEs** | **14.95 s** | **4.13 s** | **0.93 s** | **0.38 s** | **0.05 s** | **0.42 s** | **7.60 GiB** | **1.00×** |
| 20 UEs/cell | 420 total UEs | 21.03 s | 4.32 s | 1.43 s | 0.63 s | 0.09 s | 0.61 s | 16.82 GiB | 1.54× |

Doubling from 10 to 20 UEs per cell increases active-slot time by 1.54×, not
2×, because fixed per-cell work and remaining orchestration are amortized. The
scheduler and receiver both grow, and the largest case more than doubles the
observed GPU memory.

## Topology

| Value | Derived scale | Complete run | `gen_drop()` | Active slot | Scheduler | Channel | Receiver / CSI | GPU memory | Slot vs reference |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 cells | 30 total UEs | 4.79 s | 1.50 s | 0.28 s | 0.15 s | 0.01 s | 0.09 s | 2.77 GiB | 0.30× |
| **21 cells** | **210 total UEs** | **14.88 s** | **4.12 s** | **0.93 s** | **0.38 s** | **0.05 s** | **0.42 s** | **7.60 GiB** | **1.00×** |
| 57 cells | 570 total UEs | 44.05 s | 16.06 s | 2.25 s | 0.74 s | 0.33 s | 1.03 s | 38.36 GiB | 2.43× |

Topology affects more than the number of independent serving cells. Increasing
the cell count also increases the total UE population and the serving-plus-
interfering channel state. The 57-cell case therefore reaches 38.36 GiB and
spends more time in every measured phase.

!!! warning "Memory becomes the limiting resource"

    At 57 cells, GPU memory reached 38.36 GiB because every UE carries serving
    and interfering channel state. Memory may limit topology scaling before
    compute does.

## Run length

The run-length sweep is reported separately because it changes amortization,
not scenario fidelity.

| Value | Derived scale | Complete run | `gen_drop()` | Active slot | Scheduler | Channel | Receiver / CSI | GPU memory | Slot vs reference |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 slot | 1 active slot | 7.13 s | 4.14 s | 1.57 s | 0.24 s | 0.05 s | 1.16 s | 5.98 GiB | 1.68× |
| **10 slots** | **10 active slots** | **15.02 s** | **4.19 s** | **0.93 s** | **0.38 s** | **0.05 s** | **0.42 s** | **7.60 GiB** | **1.00×** |
| 100 slots | 100 active slots | 94.82 s | 4.13 s | 0.89 s | 0.38 s | 0.05 s | 0.37 s | 10.12 GiB | 0.95× |

The fixed `gen_drop()` cost is about 4.1 s at every run length. Mean active-slot
time is stable between 10 and 100 slots, while the complete-run cost per
simulated slot falls from 7.13 s for one slot to 0.95 s for 100. Observed GPU
memory rises with retained per-slot results.

!!! caution "One slot is not steady state"

    The first active slot carries extra CSI work, so it is not representative of
    steady state. Use multi-slot runs for performance comparisons.

## Reproduce the sweeps

Install the GPU channel dependency and run one axis at a time:

```bash
uv sync
uv run python benchmarks/bench_slot_breakdown.py scaling frequency --repeats 3
```

Replace `frequency` with `bandwidth`, `bs_ports`, `ue_ports`, `ue_density`,
`topology`, or `run_length`. The zero-argument command remains the fixed
[Breakdown](profiling.md) profile.
