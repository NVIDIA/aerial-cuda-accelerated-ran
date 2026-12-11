# Controls

These controls fall into two groups: choices that change the modeled
system and implementation choices that preserve it. Treat fidelity changes as
experiment parameters, not transparent optimizations.

| Control | Main resource effect | Fidelity effect |
|---|---|---|
| Scheduler threads | Reduces per-cell scheduler wall time on free-threaded Python | None for per-cell schedulers |
| Receiver threads | Reduces per-UE matrix-assembly wall time on free-threaded Python | None |
| Channel frequency granularity | Large channel-memory reduction at `prb` or `prbg` | Changes frequency resolution |
| Strong-interferer selection | Less receiver work and memory | Approximates weak interference |
| Channel coherence | Less channel evolution work | Changes the mobility model if chosen incorrectly |
| gpu3gpp chunk size | Trades peak memory for call and transfer overhead | None |
| Device and dtype | CUDA `float32` favors scale; CPU `float64` favors parity | Precision changes |
| Cached tables | Avoids repeated construction in one process | None |

## Scheduler threads

`Scheduler.num_threads` controls cross-cell scheduling parallelism. The default
`0` selects one worker per cell on a free-threaded Python build and one worker on
a GIL-enabled build. Explicit values are capped at the number of cells.

| Setting | Performance effect | Guideline |
|---:|---|---|
| `0` | Automatic; parallel without the GIL, serial with it | Recommended |
| `1` | Serial scheduler | Debugging or controlled comparisons |
| `2` … number of cells | Partial cross-cell parallelism | Cap workers on CPU-constrained hosts |
| Above number of cells | Capped; no additional parallel work | Do not use |

On the 21-cell [breakdown](profiling.md), automatic mode selected 21
workers:

| Workers | Scheduler |
|---:|---:|
| 1 | 2.91 s/slot |
| 21 | **0.35 s/slot** |

This control applies because `greedy` schedules cells independently. A future
joint, network-wide scheduler cannot use cell-level parallelism and should run as
one scheduler task instead.

## Receiver threads

`Phy.receiver_num_threads` controls the CPU-side per-UE matrix assembly in the
CUDA `prb`/`prbg` receiver. The default `0` selects three workers on a
free-threaded Python build and one worker when the GIL is enabled. Explicit
values are capped at the number of eligible UEs. CSI feedback occasions remain
serial because they update a shared report and consume RNG state in UE order.

| Setting | Performance effect | Guideline |
|---:|---|---|
| `0` | Automatic; three workers without the GIL, otherwise serial | Recommended |
| `1` | Serial receiver assembly | Parity checks and controlled comparisons |
| `2` | Most of the benefit with lower CPU demand | CPU-constrained hosts |
| `3` | Best balance in the reference run | Explicit scale-oriented setting |
| `4` or more | Diminishing returns and eventual contention | Use only after profiling |

One cold-process run per setting produced the following results. The bold row
is the automatic default, not the lowest measured time.

| Workers | Receiver and CSI | Complete active slot |
|---:|---:|---:|
| 1 | 0.80 s/slot | 1.29 s/slot |
| 2 | 0.52 s/slot | 1.06 s/slot |
| 3 | **0.41 s/slot** | **0.95 s/slot** |
| 4 | 0.37 s/slot | 0.91 s/slot |
| 21 | 0.47 s/slot | 1.01 s/slot |

Three workers capture about 89% of the four-worker receiver and complete-slot
reductions while using one fewer CPU. Four workers were fastest in this sweep,
but scaling to the 21-cell topology regressed. Receiver workers overlap host
preparation and CUDA dispatch; they do not create one independent GPU execution
stream per worker.

## Channel frequency granularity

Scheduling is always per PRB group. `Channel.freq_granularity` independently
controls how many channel-frequency samples the receiver and feedback blocks
use. Set it with `Channel(freq_granularity=...)`:

| Setting | Performance effect | Guideline |
|---|---|---|
| `subcarrier` | Highest memory and receiver work | Maximum frequency resolution |
| `prb` | Lower memory; intermediate receiver work | Per-PRB frequency selectivity is required |
| `prbg` | Lowest memory and frequency-axis work | Large-topology runs after KPI validation |

`prbg` is the practical large-topology setting and is used by the
[breakdown](profiling.md). It changes the modeled frequency selectivity,
so compare KPI distributions with `subcarrier` before adopting it for a study.
Use native CPU `float64` with `subcarrier` for a high-precision comparison.

## Strong-interferer selection

`select_strong_interferers=True` retains spatial channel matrices for the
serving cell and strongest interferers, folding weaker interference into a
scalar covariance term. This reduces receiver work and memory but approximates
weak interference as spatially white. Set it with
`Phy(select_strong_interferers=...)`.

| Setting | Performance effect | Guideline |
|---|---|---|
| `False` | More receiver work and memory | Reference runs and maximum fidelity |
| `True` | Less covariance work and memory | Large studies after validating KPI drift |

## Channel coherence

`Channel(coherence_slots=K)` holds a channel realization fixed within each
`K`-slot block. Choose `K` from the simulated mobility. A value appropriate for
pedestrian motion can be inaccurate for vehicular motion, so this is primarily
a model setting rather than a general speed switch.

| Setting | Performance effect | Guideline |
|---:|---|---|
| `1` | Channel evolves every slot | Reference or high-mobility runs |
| Small `K > 1` | Amortizes channel evolution over `K` slots | Low mobility, after correlation/KPI checks |
| Large `K` | Maximum reuse | Only when the channel is effectively static |

## gpu3gpp chunk size

gpu3gpp generates and consumes channel tensors in UE chunks during drop and slot
processing. Attachment reduces each chunk to per-link powers before releasing
it, including when uplink measurements are needed for payload or DL-only TDD
with SRS. Uplink attachment keeps one additional real-valued `(cell, UE)` power
table until transmit powers and interference estimates are complete. Its storage
scales with cells, UEs, and real precision, independently of frequency bins and
antenna counts. The memory estimate reserves this table on every backend and
160 MiB of uplink feedback workspace before selecting a gpu3gpp chunk size.

The default size is chosen
from available VRAM; a smaller chunk reduces peak memory, while a larger chunk
reduces orchestration and transfer overhead. Automatic sizing is the supported
public behavior; manual overrides are reserved for benchmark diagnostics.

Dense inspection APIs such as `gen_drop(keep_channel=True)` and `gen_slot()`
materialize the complete tensor and retain their separate dense-memory checks.
Prefer `gen_slot_chunks()` for scale-oriented diagnostics.

| Chunk size | Performance effect | Guideline |
|---|---|---|
| Automatic | Balances available VRAM and call count | Recommended |
| Smaller | Lower peak memory, more calls/transfers | Use to avoid memory pressure |
| Larger | Higher peak memory, fewer calls/transfers | Use only with measured VRAM headroom |

## Device and dtype

Pass an immutable context to the simulation, for example
`Simulation(runtime=sls.RuntimeContext(device="cpu", dtype=torch.float64))`.
With `runtime=None`, each new simulation selects CUDA when visible, otherwise
CPU, with `float32`/`complex64`. Existing simulations keep their context when
another simulation is constructed. Standalone builders default to CPU float32;
pass `runtime=sim.runtime` when their tables will be used by that simulation.

- CUDA `float32`/`complex64` is the scale-oriented path.
- CPU `float64`/`complex128` is the high-precision path.
- Small MMSE covariance matrices are promoted to `complex128` for numerical
  stability; larger matrices stay in the configured dtype.
- The downlink greedy scheduler is CPU-offloaded during CUDA simulations because
  its sequential small-tensor workload is faster on the host.

Changing dtype can change numerical outcomes near decision thresholds. Compare
KPI distributions when moving a study between execution profiles.

| Setting | Performance effect | Guideline |
|---|---|---|
| CUDA `float32` | Fastest scale-oriented path; lowest tensor memory | Large simulations and sweeps |
| CPU `float64` | Substantially slower; no GPU-memory limit | High-precision validation |

## Cached configuration tables

Codebooks and PHY tables are cached per device and dtype. Repeated experiments
in one Python process avoid rebuilding identical tables. A cold-process profile,
such as the reference run, retains the first construction cost.

| Run style | Performance effect | Guideline |
|---|---|---|
| Cold process | Pays table construction once | End-to-end startup measurements |
| Reused process | Reuses identical cached tables | Parameter sweeps; report that the run is warm |

## Recommended starting points

For large exploratory GPU runs, start with gpu3gpp, CUDA `float32`, and `prbg`.
For high precision and maximum frequency resolution, use native, CPU `float64`,
and `subcarrier`. Change one fidelity control at a time and compare throughput
and fairness distributions as well as runtime.
