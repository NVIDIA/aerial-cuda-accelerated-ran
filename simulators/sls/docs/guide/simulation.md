# Simulation

`Simulation` is the top-level experiment. It joins the scene, channel, feedback,
scheduler, receiver, link adaptation, HARQ, traffic, and PHY abstraction, then
advances their shared state through wall-clock slots.

## What a simulation runs

Every run starts from a channel drop: base-station and UE geometry, attachment,
large-scale propagation, and a small-scale channel realization. The slot loop then
repeats scheduling, channel evolution, reception, and state updates.

![Simulation orchestrates replaceable radio, control, outcome, and reporting blocks.](../img/simulation-system.svg)

The Python-object default is an FDD downlink with automatic backend selection
for UMa, perfect CSI, greedy proportional-fair scheduling, MMSE-IRC reception,
full-buffer traffic, and HARQ disabled. Each public component has a default, so you
only configure the parts that distinguish an experiment. TDD is available with
`SimConfig(duplex="TDD")`, which selects the `DDDSU` pattern.

## Device and precision

Set `runtime=sls.RuntimeContext(device="cpu", dtype=torch.float64)` on `Simulation`.
Omitting it or passing `None` selects current CUDA if available, otherwise CPU,
with `float32`/`complex64`. Read-only `sim.runtime` replaces `sls.configure()`;
see [Parameters](../parameters.md) for precision pairs and CLI configuration.

Use `SimConfig(seed=...)` for reproducibility; unseeded runs own independent RNGs.
Use separate simulations for concurrent runs. UE placement is copied privately,
leaving `scene.ues` unchanged. GPU3GPP computes in complex64 even for float64 output.

## How a run is organized

Each public run executes one trial: a setup phase followed by the repeated slot
loop. Result tensors retain a leading size-one trial dimension. Run the simulation
repeatedly and aggregate externally when an experiment needs multiple trials.

![Each trial has one setup phase followed by the repeated wall-clock slot lifecycle.](../img/simulation-lifecycle.svg)

### Trial setup

Before transmission starts, the simulator:

1. lowers the public configuration to derived `SimParams`;
2. places base-station sites and UEs;
3. generates path loss, attachment, and channel state;
4. creates mutable per-link simulation state;
5. initializes feedback reports, traffic, HARQ, and scheduler history.

Separating setup from the slot loop avoids repeating slow geometry and
large-scale-channel work.

Feedback initialization happens during setup, before simulated slot 0. It supplies
the first scheduler report but does not consume a frame slot or create a result
entry; every simulated slot is retained in results and statistics by default.

### Wall-clock slot execution

The configured frame assigns every wall-clock slot a type: downlink (`D`), uplink
(`U`), or special/guard (`S`). FDD runs one payload direction in every slot.
In TDD, `SimConfig.direction` selects the enabled payload directions, while
the frame determines when each direction can transmit.

For a downlink-only TDD run with CSI-RS and SRS, slot processing is:

| Slot type | Payload | Feedback generation |
|---|---|---|
| `D` | Downlink scheduling and reception | CSI-RS, when due, after reception |
| `U` | None | SRS, when due |
| `S` | None | None; the whole slot is treated as a guard interval |

See the [feedback guide](feedback.md#timing) for warmup, report reuse,
measurement assumptions, and a runnable example.

See the [traffic guide](traffic.md#implementations) for finite-file arrival
timing across TDD slots.

Conceptually, a slot with payload executes:

```python
for slot, slot_type in frame:
    link = active_link(slot_type)
    active_ues = traffic.detect_active_ues(slot)
    harq.prepare_for_scheduling(harq_state, slot)
    schedule = scheduler.schedule(active_ues, csi_report, harq_state)
    harq.commit_schedule(harq_state, schedule)

    for ue_ids, channel in channel_model.gen_slot_chunks(slot):
        outcomes = receiver.receive(schedule, channel)

    harq.update(outcomes)
    link_adaptation.update(outcomes)
    traffic.update(outcomes)
    feedback.update_if_due(slot, channel)
    results.record(link, schedule, outcomes)
```

HARQ prepares the current process state before scheduling. The scheduler does not
mutate that HARQ state; it writes schedule and precoder state and updates its
scheduled-data and buffer accounting. HARQ then records the chosen processes.
Reception produces ACK/NACK outcomes, which update HARQ, OLLA, traffic, and
results for later slots. A
feedback occasion similarly creates a persistent report for a later scheduling
decision.

Channel coefficients are streamed in batches/chunks of UEs. The receiver consumes
one batch before the next is generated, avoiding an all-UE channel tensor during
normal runs. gpu3gpp sizes each batch from available VRAM; native generation uses
available host RAM or VRAM on the selected device. Call `gen_slot()` only when
code specifically requires a dense tensor.

## Component interfaces

Each block exposes a narrow contract. The current implementation can be replaced
without changing its consumers as long as that contract is preserved.

| Component | Consumes | Produces |
|---|---|---|
| [Scene](scene.md) | Topology configuration | Site and UE geometry |
| [Channel](channel.md) | Geometry and slot index | Frequency-domain channel chunks |
| [CSI feedback](feedback.md) | Channel observations | Persistent scheduler reports |
| [Scheduler](scheduler.md) | Reports, queues, and HARQ state | Completed resource allocation |
| [Receiver](receiver.md) | Allocation and channel | Post-combining SINR samples |
| [PHY abstraction](phy.md) | SINR samples and MCS | BLER and ACK/NACK |
| [Link adaptation](la.md) | SINR predictions and outcomes | MCS and OLLA offset |
| [HARQ](harq.md) | Allocation and outcomes | Retransmission state and combined SINR |
| [Traffic](traffic.md) | Arrivals and delivered bits | Active-UE mask and queue state |

`SimulationState` contains the serving-cell assignment, one shared `FeedbackState`,
and an optional `LinkState` for each enabled payload direction. `FeedbackState`
holds the latest reports and their successful production slots; directional
runners and standalone signaling producers share this same object. At the end
of a run, its history is copied into the common `FeedbackStats` result;
directional `TrialStats` contain payload and scheduling statistics. Every
`LinkState` uses the same traffic, HARQ, OLLA, schedule, precoder, and PF fields;
only the algorithms that consume those fields are direction-specific.

## Directional output

`run()` returns `SimResults`. Common timing lives in `results.metadata`; directional
data lives in `results.downlink` and `results.uplink`. A single-direction result
also supports convenience accessors such as `results.cell_tbs`.

Successful feedback occasions are reported separately in
`results.feedback.occasion_slots`; see [feedback timing](feedback.md#timing).

Per-slot link tensors contain `NaN` in slots not assigned to that direction.
Throughput is divided by the full wall-clock run time, so a TDD link's duty cycle is
reflected in its KPI rather than silently removed.

!!! warning "Uplink validation boundary"
    The uplink and bidirectional engines are wired for continued validation, but
    the public `Simulation.run()` entry point currently rejects
    `direction="ul"` and `direction="both"`. Public runs should use downlink FDD
    or downlink TDD until the uplink path has been manually validated. This
    restriction applies to payload transmission; configured SRS signaling is
    supported in downlink-only TDD. Full-buffer and finite-file traffic are
    supported by greedy in FDD/TDD and baseline in TDD; see the
    [traffic capability matrix](traffic.md#supported-public-configurations).

## Configure and run

The smallest complete experiment is:

```python
import aerial_sls as sls

results = sls.Simulation(
    scene=sls.Scene(num_tiers=0, num_ues_cell=2),
    channel=sls.Channel(backend="native"),
).run(num_slots=5)
results.summary()
```

Construct components explicitly to make a reproducible baseline:

```python
sim = sls.Simulation(
    scene=sls.Scene(num_tiers=1, num_ues_cell=10),
    channel=sls.Channel(backend="native", model="UMa"),
    csi=sls.Csi(type="csirs", max_rank=2),
    scheduler=sls.Scheduler(algorithm="greedy"),
    harq=sls.Harq(mode="chase", max_retx=3),
    traffic=sls.Traffic(model="full_buffer"),
    phy=sls.Phy(bandwidth_mhz=100),
    sim=sls.SimConfig(duplex="FDD", direction="dl", seed=42),
)

results = sim.run(num_slots=100)
```

The memory preflight checks GPU memory and host RAM for scheduler decision
history and slot statistics on CUDA runs; CPU runs check their combined host
requirements. Baseline scheduler history starts with one allocation position and grows as completed schedules
require more positions. The hard check reserves that initial history, including
all retained slots, rather than its maximum possible capacity. Greedy history
reserves the complete configured allocation grid.

`scheduler_history_bytes` reports initial history storage, while
`scheduler_history_max_bytes` reports the maximum retained size for information
only. `host_bytes` includes memory headroom. On CUDA, `total_bytes` describes
the GPU requirement separately.

`slot_statistics_bytes` reports CPU storage for cell throughput, scheduled
layers and UEs, downlink PF weights and scheduled PRBG counts, and NFB resource
use when enabled. These accumulators retain every wall-clock slot and use the
configured real precision. Both payload directions are counted for a
bidirectional run. Their storage consumes host RAM even on CUDA, so it does
not reduce the VRAM available for gpu3gpp channel chunks.

Before dynamic history grows, the simulator checks available host RAM for all
replacement tensors, which coexist with the old tensors while data is copied.
Insufficient RAM raises `MemoryError` with the zero-based slot index and requested
capacity before changing the history. The check is skipped if available RAM
cannot be determined.

Use `--skip-memory-check` in the CLI, or `skip_memory_check=True` on Python
`gen_drop()` and `run()` calls, to bypass the preflight estimate. This option has
no TOML key and leaves runtime history-growth checks enabled.

Generate the drop separately when you want to inspect it before running:

```python
sim.gen_drop(seed=0)
sim.drop.prop_loss  # (numCells, numUEs), dB
sim.drop.geometry_sinr  # (numUEs,), dB
sim.plot_sinr_cdf(label="Initial drop")
sim.plot_ues(color_by="sinr")
sim.plot_channel_slot(ue_id=3, slot=10)
```

Both channel backends stream by default and can retain `sim.drop.H` with
`gen_drop(keep_channel=True)`; request a dense channel only when inspection requires it:

```python
sim.gen_drop(seed=0, keep_channel=True)
sim.drop.H
```

The [channel-quality distributions](channel.md#channel-quality-distributions)
plots use only stored per-UE SNR/SINR metrics and never materialize or regenerate
a channel; they remain available after `run()` releases `drop.H`.

!!! note "Channel amplitude plots materialize a dense channel"
    A gpu3gpp simulation may fit in memory while a dense amplitude plot does not. Use a
    smaller topology or `freq_granularity="prbg"` if plotting raises a
    `MemoryError`.

Reuse the same dropped scene and seeds when comparing one component at a time. See
[Results & Plots](results.md) for analysis and [Parameters](../parameters.md) for
the Python and TOML configuration schema.
