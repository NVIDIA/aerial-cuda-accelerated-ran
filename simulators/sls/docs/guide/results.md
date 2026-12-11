# Results & Plots

`sim.run()` returns `SimResults`: common wall-clock metadata plus one
`LinkResults` object for each simulated direction.

## Interface

```python
results.metadata.num_slots  # number of wall-clock slots
results.metadata.slot_duration  # seconds per slot
results.metadata.slot_types  # exact D/U/S wall-clock sequence

dl_results = results.downlink
ul_results = results.uplink
```

A direction that was not simulated is `None`. When exactly one direction is
present, convenience accessors such as `results.cell_tbs`, `results.summary()`,
and `results.plot_throughput_cdf()` delegate to it. Select `results.downlink` or
`results.uplink` explicitly when working with bidirectional results.

Public `Simulation.run()` currently produces downlink results only. The directional
container also represents the wired uplink and bidirectional engines while those
paths remain under manual validation.

This common/directional split is the result contract: analysis code can select a
link once and remain independent of the algorithms that populated it.

![SimResults separates common metadata and feedback history from directional tensors, scheduler statistics, KPIs, and plots.](../img/results-map.svg)

## Directional fields

```python
dl_results.user_tbs  # (trials, UEs), cumulative delivered bits
dl_results.cell_tbs  # (trials, cells, wall-clock slots), bits
dl_results.num_layers  # (trials, scheduler PRBGs, cells, slots)
dl_results.num_ues  # (trials, scheduler PRBGs, cells, slots)
dl_results.active_slot_mask  # (slots,), bool
dl_results.ru_factor  # (trials, cells, slots) | None, NFB downlink only
dl_results.traffic  # TrafficResults | None, finite-file outcomes by trial

dl_results.scheduler  # SchedulerStats | None
dl_results.scheduler.pf_weights  # (UEs, slots)
dl_results.scheduler.ues_scheduled  # (cells, slots)
dl_results.scheduler.olla_offset  # (UEs, OLLA width), final linear multipliers
```

`num_layers` and `num_ues` use the fixed scheduler grid, whose size is the
runtime parameter `num_prbgs`. For the baseline scheduler, these counts are averages
over the physical PRBs in each scheduler PRBG. A rank-one UE occupying half
of an otherwise idle scheduler PRBG contributes 0.5 to both counts.

Downlink runs also retain the scheduler's completed decision for every slot.
This is passive result metadata: the scheduler returns its normal decision,
and the slot runtime copies the compact fields needed by plots or downstream
analysis. It does not retain candidate-pairing attempts or an internal trace.

```python
scheduler = dl_results.scheduler
scheduler.algorithm  # configured policy name
scheduler.eligible  # (UEs, slots), eligibility before the candidate limit
scheduler.priority  # (UEs, slots), raw policy score; NaN when ineligible
scheduler.queue_position  # (UEs, slots); -1 if absent
scheduler.harq_pending  # (UEs, slots)
scheduler.transmission_state  # (UEs, slots), prepared transmission candidates
scheduler.buffer_bits  # (UEs, slots), inf for full-buffer traffic

# Final completed allocation, indexed by UE, frequency allocation, and slot.
scheduler.spatial_position  # (UEs, allocations, slots); -1 when unscheduled
scheduler.process_id  # (UEs, allocations, slots); -1 when unscheduled
scheduler.is_retransmission  # (UEs, allocations, slots)
scheduler.prb_start  # baseline scheduler: (UEs, allocations, slots); -1 when unscheduled
scheduler.prb_length  # baseline scheduler: (UEs, allocations, slots); 0 when unscheduled

# Per-transport-block decisions add a max-TB axis after the UE axis.
scheduler.rank  # (UEs, maxTBs, allocations, slots); 0 for an unused TB
scheduler.mcs  # (UEs, maxTBs, allocations, slots); 0–27, -1 for an unused TB
scheduler.tbs  # (UEs, maxTBs, allocations, slots); whole-TB bits
```

For the baseline scheduler, the decision-history allocation axis starts at one position and
reserves spare capacity as it grows, up to the scheduler's allocation-capacity
bound. If RAM cannot hold the spare capacity, growth is limited to the width
required by the completed schedule. Both sizes use the same memory headroom;
if neither fits, recording raises `MemoryError` and leaves prior history unchanged.
Its length can differ between runs. Before stacking results across seeds, pad
this axis with each field's value for unused entries: for example, `-1` for MCS
and process IDs, and zero for rank and TBS. Group indices identify layout
positions; use `prb_start` and `prb_length` to determine their physical frequency
ranges.

All decision tensors are retained on the CPU. `priority` is the policy's raw
score; `queue_position` records each UE's position in the HARQ-promoted candidate
order offered to the grouping phase. HARQ promotion gives retransmissions
precedence over new data, and the baseline scheduler queue capacity may then trim this
order. For greedy, `allocation_size_rbs` converts the allocation index to a PRB
range. The baseline scheduler records each dynamic allocation's exact range in `prb_start` and
`prb_length`; these fields are `None` for greedy. `max_spatial_layers` records
the spatial grid width used by the scheduler.
The transport-block axis keeps each TB's rank, MCS, and TBS together; entries
whose rank is zero are unused. These tensors remain allocation-indexed so they
align directly with the completed scheduling grid, but each nonzero `tbs` value
is the size of the whole transport block. When one HARQ process spans multiple
allocations, the same TBS is repeated in each of them and must not be summed
across the allocation axis.

Eligibility, raw priority, pending HARQ, and buffered bits are retained for every
eligible UE using values from before queue alignment and frequency allocation.
A UE excluded by the candidate limit retains this scheduling information and has
`queue_position == -1`. Buffered bits describe the data available before
scheduling consumes any of the buffer.

The directional metric tensors listed above contain `NaN` outside the selected
direction's slots. `user_tbs` remains numeric because it is cumulative. This
distinguishes inactive slots from active slots that delivered zero bits while
preserving the original wall-clock axis. Scheduler history is recorded separately
and is not masked this way. `olla_offset` preserves the final internal state for
every UE and MU-order position; its values are linear multipliers, not dB.

Feedback timing is recorded independently:

```python
results.feedback.occasion_slots  # source name -> tuple of wall-clock slots
```

## KPIs and time basis

```python
dl_results.num_active_slots
dl_results.duty_cycle
dl_results.ue_throughput()  # bits/s over full wall-clock time
dl_results.cell_throughput()  # bits/s over full wall-clock time
dl_results.cell_rate_per_active_slot()  # rate in each active DL slot
dl_results.mean_scheduled_layers()
dl_results.mean_scheduled_ues_per_cell()
dl_results.mean_ru()
dl_results.summary()
```

Throughput uses `num_slots * slot_duration`, not only active-link time, so a TDD
direction's duty cycle is included in its system throughput. Use
`cell_rate_per_active_slot()` when studying only slots assigned to that direction.

Scheduling statistics include every simulated active slot by default. Pass a
one-based `since_slot` to start them later, for example
`dl_results.summary(since_slot=101)`. The boundary applies to scheduled-layer and
scheduled-UE statistics; throughput continues to use the complete wall-clock run.

## Finite-file results

Downlink non-full-buffer runs expose `TrafficResults` through `link.traffic`.
Full-buffer runs use `None`. Uplink results also use `None` because uplink
packet outcomes are not tracked. A downlink non-full-buffer run with no arrivals
still has a traffic result, with an empty file tuple for that trial.

Finite-traffic runs record buffer history automatically at every slot end.
`plot_profile()` shows arriving, acknowledged and discarded payload rates:

```python
ax = traffic.plot_profile(cell=0, time_unit="slot")
```

![Single-slot arrival and acknowledgement rates in overloaded cell 0.](../img/traffic-profile.png)

`plot_buffer_state()` shows queued, in-flight and total outstanding payload.
Acknowledged or discarded bits leave the buffers:

```python
ax = traffic.plot_buffer_state(cell=0, time_unit="slot")
```

![Queued, in-flight and outstanding payload in overloaded cell 0.](../img/traffic-buffer-state.png)

These examples use Poisson arrivals at 500 packets/s per UE, 20,000-byte packets,
two UEs per cell and TDD `DDDSU`: a configured mean load of 160 Mbps per cell.
Over 100 ms, cell 0 receives 14.56 Mbit and acknowledges 3.01 Mbit, leaving
11.55 Mbit outstanding. The growing buffer is unserved payload.

Both methods return one `ax` and accept `ax=`, `ue=` or `cell=`. Use `bin_slots`
to average rates and retain each bin's final buffer state, or
`slot_range=(start, stop)` to select a window with the stop excluded.
`profile_data()` returns the numeric data. Padding and HARQ retries add no payload.

Each traffic plot shows one quantity on one Matplotlib axis. Select a
population with `trial=`, `ue=` or `cell=`; `ue` and `cell` are mutually
exclusive. Pass `ax=` to reuse an existing axis. Cell selection requires a
recorded UE-to-cell mapping. Titles identify the observed slot window rather
than a trial number.

Plot completed, failed and unfinished file counts, with percentages of
selected arrivals:

```python
ax = traffic.plot_outcomes()
```

![File outcome counts from a seeded native FDD simulation.](../img/nfb-outcomes.png)

Plot completion latency in milliseconds separately. Every completed file has
equal weight, including when pooling trials with different durations or file
counts. Failed and unfinished files are excluded; an empty completed
population displays a message. The annotations give sample p50/p95/p99 values.

```python
ax = traffic.plot_latency_cdf()
```

![Completion-latency CDF for completed files from the same simulation.](../img/nfb-completion-latency-cdf.png)

Plot payload accounting in Mbit. Acknowledged, discarded, queued and in-flight
payload add up to the selected arrival payload:

```python
ax = traffic.plot_payload()
```

![Acknowledged, discarded, queued and in-flight payload totals.](../img/nfb-payload.png)

Plot delivery within a deadline. Only arrivals observed for at least the
requested time enter the met fraction. More recent arrivals are counted
separately, including recent successes. Misses include terminal failures,
slow completions and unfinished files older than the deadline. With no
eligible arrivals, the fraction is unavailable:

```python
ax = traffic.plot_deadline(deadline_ms=10)
```

![Met, missed and too-recent file counts for a 10-ms delivery deadline.](../img/nfb-deadline.png)

These figures use one native UMa FDD run with three cells, two UEs per cell,
20 MHz, greedy scheduling and Chase HARQ. Each UE receives Poisson arrivals
with a 20-ms mean inter-arrival time and 5,120-byte files; the run lasts 100 ms.
The figures illustrate the result API rather than a performance baseline.
A file is one configured arrival payload and may span multiple transport blocks.

Use `traffic.service_summary(trial=0, cell=0, deadline_ms=10)` for the numeric
payload, latency, age and deadline statistics without plotting.

Each file has one outcome:

| Outcome | Meaning |
|---------|---------|
| `completed` | Every payload bit was acknowledged. |
| `failed` | At least one payload range was discarded after terminal loss. |
| `unfinished` | No payload was discarded, but some remains queued or in flight. |

A failed file may still have other ranges queued or in flight. Its outcome is
counted once, while those outstanding bits remain in the payload totals. The
four payload states are disjoint and satisfy
`size_bits = queued_bits + in_flight_bits + delivered_bits + discarded_bits`.
Padding and repeated HARQ attempts do not add file payload.

See the [`FileResult` API reference](../reference/results.md#fileresult) for
field definitions and units.

Successful reception in zero-based slot `s` completes at
`(s + 1) * slot_duration`. Latency is measured from the original arrival time,
so it includes waiting through TDD U/S slots and HARQ delays.

Packets follow the [scheduling availability rules](traffic.md#implementations).
With 0.5-ms slots, a packet arriving at 0.2 ms first becomes available at
0.5 ms. If successfully delivered in slot 1, it completes at 1.0 ms and has
a latency of 0.8 ms.

Deferring availability can change contention or the next TDD opportunity,
so the latency difference can exceed one slot.

The summary reports `arrived_files`, `completed_files`, `failed_files` and
`unfinished_files`. Its outcome fractions all use `arrived_files` as their
denominator; they are `None` when no files arrived. Completion-latency samples
contain only the `completed_files` records. Always report the failed and
unfinished counts alongside a completion-latency distribution. Outstanding
ages are measured to run end and include failed files with unresolved ranges;
they are separate from completion latency.

`delivered_payload_throughput()` counts all acknowledged useful payload,
including delivered parts of failed or unfinished files.
`completed_file_goodput()` counts only the full sizes of completed files.
Both return bits per second over the sum of full trial durations, including
TDD U/S slots. The scheduler's `tbs` records coded capacity; these traffic
metrics exclude padding and repeated transmission attempts.

To combine independent trials, concatenate their traffic results:

```python
combined = sls.TrafficResults.combine(result.downlink.traffic for result in trial_results)
combined.summary()
```

The outer index of `combined.files` identifies the trial, so local file IDs
may repeat across trials. Completed, failed and unfinished records are all
retained. Aggregation pools payload totals and elapsed time rather than
averaging trial rates with different durations. Records scale with the number
of file arrivals; no file-by-slot history is stored. The result contains no
mutable traffic or HARQ state.

## Plots

### Channel distributions

Plot either initial geometry SNR or SINR as a CDF or histogram. Each method
returns one Matplotlib axis with one sample per UE. These figures show SINR
from a single native UMa drop with three cells and 150 UEs.

```python
ax = sim.plot_sinr_cdf(label="Native UMa")
```

![Initial geometry SINR CDF for one native UMa drop with 150 UEs.](../img/channel-sinr-cdf.png)

Plot the same drop as a histogram of UE counts:

```python
ax = sim.plot_sinr_hist(bins=20, label="Native UMa")
```

![Initial geometry SINR histogram for the same native UMa drop with 150 UEs.](../img/channel-sinr-hist.png)

Use `plot_snr_cdf()` or `plot_snr_hist(bins=20)` for SNR. All four methods
accept `ax=` to reuse an existing axis and `label=` to identify the samples.

### Traffic latency comparison

Compose a comparison from existing traffic results and Matplotlib. Here
`traffic_500` and `traffic_1000` are the `downlink.traffic` results from two
non-full-buffer runs with offered loads of 500 and 1,000 arrivals/s/UE. Both
results contain completed files.

```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
for load, traffic in ((500, traffic_500), (1000, traffic_1000)):
    latencies_ms = [1000 * value for value in traffic.completion_latencies()]
    ax.ecdf(latencies_ms, label=f"{load} arrivals/s/UE")
ax.set(xlabel="Completion latency (ms)", ylabel="Cumulative fraction")
ax.grid(True, alpha=0.25)
ax.legend(title="Completed files only")
```

Each curve includes completed files only; failed and unfinished files are
excluded. Check each result's `summary()` for those counts when interpreting
latency.

The example compares different offered loads, so it illustrates plotting rather
than establishing a performance difference at matched load. The recorded runs
use the native channel backend with TDD, 100 ms, three cells, two UEs per cell
and 20,000-byte files. At 500 arrivals/s/UE, 67 of 295 arrivals completed and
228 remained unfinished; at 1,000 arrivals/s/UE, 69 of 595 completed and 526
remained unfinished. Neither run had failed files.

![Completion-latency comparison composed from existing traffic results.](../img/traffic-comparison-example.png)

### Link results

```python
dl_results.plot()  # summary figure; layer histogram includes every slot
dl_results.plot(since_slot=101)  # start the layer histogram at slot 101
dl_results.plot_throughput_cdf()  # per-UE throughput CDF
dl_results.plot_slot_metrics()  # per-slot cell rate and MU-MIMO layers
dl_results.plot_harq_timeline(ue_ids=[0, 1, 5])  # scheduling activity per UE
dl_results.plot_scheduler_stats()  # PF weights and scheduling frequency
dl_results.plot_scheduler_grid(slot=0, cell=0)  # frequency-space allocation
dl_results.plot_scheduler_priorities(slot=0, cell=0)  # stored candidate order
```

The scheduler grid colors each UE consistently and gives every spatial layer
its own adjacent tile and MCS/TBS label. Frequency runs down the plot and
spatial layers run across it. Identical decisions in adjacent frequency bins
are joined; UE, layer, rank, MCS, TBS, HARQ process, and retransmission state
must all match. The RB tick labels remain at the original scheduler-allocation
resolution, so a joined rectangle does not hide its frequency extent.

![Scheduler frequency-space grid](../img/scheduler-frequency-space-grid.png)

The candidate-order table uses the same UE colors and shows the stored
post-HARQ, post-capacity order, priorities (four significant digits), and buffers.
**Transmissions** lists prepared inputs, not outcomes: **Initial**, **RETX**,
**Initial + RETX**, **N× RETX**, **Initial + N× RETX**, or **None**; missing
metadata shows a dash. Here N is the prepared retry count when it exceeds one.
Initial requires a free process and buffered data; RETX counts only retries
prepared for this slot. Frequency allocation can still defer these candidates.
Print the same information as an aligned table with lowercase labels and
preserved SI units (`kbit` and `Mbit`):

```python
dl_results.print_scheduler_priorities(slot=0, cell=0)
```

![Scheduler priority queue](../img/scheduler-priority-queue.png)

The individual plot methods accept an optional `ax=` argument.
