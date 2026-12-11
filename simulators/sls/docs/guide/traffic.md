# Traffic

The traffic block decides which UEs have data to send in each slot.

## Interface

```python
traffic = sls.Traffic(model="full_buffer")  # default
traffic = sls.Traffic(model="nfb")  # independent arrivals; 5,120-byte packets
traffic = sls.Traffic(model="nfb", file_size_bytes=20_480)  # override to 20 KiB
```

`Traffic` is a frozen configuration dataclass. Pass it to `Simulation`; its
`model` selects the implementation, rather than a separate profile class.

Finite-traffic runs automatically retain queued and in-flight payload at every
slot end for [traffic plots](results.md). History storage is
`16 * num_ues * num_slots + 8 * num_ues` bytes on the CPU.

At runtime, each packet arrival has a unique identifier, a global UE
identifier, its original arrival time, and a payload length. Multiple packets
may arrive in the same cell and slot. Every arrival is retained, including
packets arriving while their UE still has queued data. Each UE has an independent
arrival stream, and its packets are appended to its FIFO queue. The existing
names `FileArrival`, `file_id`, `FileQueues`, and `file_size_bytes` refer to
packets in this model.

Packet boundaries do not define transport-block boundaries: the scheduler can
place part of a packet or bytes from several packets in one transport block.

`detect_active_ues()` ingests one zero-based wall-clock slot at a time into
the per-link `TrafficState`. Packet queues own the backlog; the scheduler's
`file_size_remaining` tensor is an aggregate demand view. In the supported
downlink paths, candidate evaluation leaves the queue unchanged. Only a
finalized transport block removes its FIFO payload from new-data demand;
any unused TB capacity is padding.

```python
detect_active_ues(traffic_state, params, slot, arrivals)
```

![Full-buffer and non-full-buffer models update shared traffic state and expose active UEs to the scheduler.](../img/traffic-flow.svg)

## Implementations

| Name | Status | Description |
|------|--------|-------------|
| `full_buffer` | ✅ Implemented | All UEs always active — the default |
| `nfb` | Implemented for the downlink configurations below | Lossless Poisson arrivals, FIFO payload, and SU/MU file accounting with HARQ off, Chase combining, or incremental redundancy |

For each UE, non-full-buffer traffic follows an independent Poisson process.
The time \(T\) between consecutive packet arrivals is exponentially distributed:

\[
T\sim\operatorname{Exponential}(\lambda),\qquad
\Pr(T>t)=e^{-\lambda t},
\]

where `arrival_lambda` is measured in packets per second per UE. Its default
value is 50, so the mean inter-arrival time is \(1/50\) s, or 20 ms. Each arrival
represents one packet whose payload length is set by `file_size_bytes`, a
positive integer defaulting to 5,120 bytes (5 KiB). This single configured size
applies to every packet across all UEs. Arrivals continue independently of
whether earlier packets are queued, transmitting, or awaiting HARQ feedback.

The expected offered load is `8 * file_size_bytes * arrival_lambda` bits/s
per UE. The defaults give 2.048 Mbps per UE, or 20.48 Mbps for ten UEs in a
cell. These values describe offered payload. Interpreting measured throughput
and resource use also requires the [model boundaries](#model-boundaries) below.

`arrived_bits` excludes packets that become available at or after run end.
For Poisson traffic, this reduces the expected recorded arrival rate over the
full run by a fraction `1 / num_slots` relative to the total nominal offered load.

The generator draws a Poisson packet count separately for each UE over the run
and sorts uniformly distributed arrival times within that interval. This is
equivalent to exponential inter-arrival times and allows multiple arrivals
per UE in one slot. A cell with \(N\) attached UEs therefore has a combined
expected rate of \(N\lambda\) packets/s; there is no per-cell arrival mode.
An explicit seed reproduces the arrival sequence.

The generator retains each packet's physical arrival time and the slot containing
that arrival. Scheduling availability is a separate field, `available_slot`: the
first slot whose start is at or after the arrival time. With 0.5-ms slots, a
packet arriving at 0.6 ms becomes available in the slot starting at 1.0 ms. An
arrival exactly on a boundary is available at that boundary. Packets whose
availability falls at or after the run's end are excluded.

Queues ingest packets by availability slot, including U and S slots in TDD;
downlink payload waits for a D slot. New arrivals remain in FIFO order while
older packets are queued or awaiting HARQ feedback. Completion latency starts at
the original arrival time, so it includes the initial wait for availability.
These rules apply to both greedy and baseline. `file_size_bytes` is the total
number of bytes offered for delivery; include any desired headers in that
value, since the traffic model adds none.

Full-buffer traffic keeps every UE active with infinite demand and allocates
neither packet queues nor an arrival sequence.

In TDD, packet arrivals are processed in every D, U, and S slot. Downlink payload
can be transmitted only in D slots. Packets arriving during U/S slots keep their
original arrival times while waiting for service. Delivered throughput uses the
duration of the entire run, including U/S slots.

## Payload lifecycle

`FilePayloadState` provides shared bookkeeping for packet payload.
Selecting FIFO bits leaves the queues unchanged. Committing a finalized
transport block associates its file ranges with the TB identity and removes
those bits from new-data demand. A packet may span several TBs, and one TB may
contain ranges from several packets.

An ACK moves the associated bits from in flight to delivered. A retry leaves
them in flight; a terminal failure marks them as discarded without returning
them to the queue. Padding and retransmissions do not add payload. A packet
completes only after all its bits have been acknowledged.

The payload association for a TB remains available after its terminal outcome
until the same HARQ process starts a new TB. Process reuse retires the previous
association: subsequent lookups or outcomes for that older identity are
rejected. Per-file delivery totals and completion records remain available.

The payload of a new TB is limited by both its finalized capacity and the
UE's queued demand. Rejecting a proposed new-data allocation leaves the
payload queued.

With HARQ enabled, emptying the new-data queue does not cancel a pending
retransmission. Other queued packets may use an available HARQ process while
an earlier TB remains in flight. Retransmissions that cannot be scheduled
remain pending.

Reported delivered throughput counts acknowledged useful payload. Each TB
contributes its payload once, when an ACK is received. Padding and failed
attempts do not increase delivered throughput. The baseline PF window credits
acknowledged payload in the ACK slot, including successful retransmissions.
The greedy PF denominator retains its existing scheduled-TBS accumulator.
With HARQ disabled, a failed reception discards that attempt's payload; with
HARQ enabled, discard occurs only after the retransmission limit. Queued and
in-flight bits remain outstanding when the run ends.

## File results

The directional result's `traffic` field contains a detached record for every
arrived file, including its delivered, discarded, queued and in-flight payload.
It distinguishes completed files from failed and unfinished files. Only
completed files contribute to completion latency; their reception time is the
end of the slot that acknowledges the final bytes. See
[finite-file results](results.md#finite-file-results) for fields, units and
aggregation across trials.

## Supported public configurations

All supported payload paths are downlink-only (`direction="dl"`):

| Scheduler | Duplex | Traffic | HARQ |
|---|---|---|---|
| `greedy` (RAT 0) | FDD | Full buffer or finite files | Off, Chase, or IR |
| `greedy` (RAT 0) | TDD | Full buffer or finite files | Off, Chase, or IR |
| `baseline` (RAT 1) | TDD | Full buffer or finite files, with SU and MU scheduling | Off, Chase, or IR |

The baseline scheduler requires both CSI-RS and SRS feedback and selects
CSI-RS as its downlink report source. Its SRS beams use TDD reciprocity, so
baseline FDD is unsupported. See the [scheduler guide](scheduler.md) for
configuration and the [feedback guide](feedback.md#timing) for report timing.
Other payload-direction limits are described in the
[simulation boundary](simulation.md#directional-output).

## Run finite-file traffic

Configure the arrival rate and packet size in the `Traffic` block:

```python
traffic = sls.Traffic(model="nfb", arrival_lambda=5.0, file_size_bytes=512 * 1024)
```

Pass this block to `Simulation`. After the run, inspect the file outcomes:

```python
files = results.downlink.traffic
assert files is not None
print(files.summary())
print("completed-file latencies [s]:", files.completion_latencies())
```

Completion samples can be empty in a short run; the summary still reports
delivered payload and outstanding work. The
[baseline scheduler tutorial](../tutorials/baseline_scheduler.ipynb#5-run-finite-file-traffic)
provides a complete simulation and compares sparse and saturated arrivals.

## Model boundaries

Greedy checks whether a UE has queued data when selecting candidates, but it
does not limit its allocation count to the queued payload. A small packet can
therefore occupy most of the band, with unused transport-block capacity filled
by padding. Resource utilization and modeled interference follow the occupied
resources; they are not proportional to offered payload. This allocation policy
is unchanged by payload delivery accounting.

Baseline limits initial SU allocation widths using queued demand, but MU
admission and pruning compare coded TBS without limiting that value to the
queued payload. A UE with little data may therefore occupy additional PRBs
mainly for padding. Sharing transmit power with that UE can reduce the
payload delivered to other UEs.

File latency includes queueing and [HARQ retry waits](harq.md#retry-timing).
Completion is recorded at the end of the reception slot that acknowledges
the final bytes; see [file results](results.md#finite-file-results).

### Inspecting file and HARQ progress

For finite-file downlink runs, `results.downlink.traffic.report()` connects each
file's payload accounting to the transport blocks that carried it. Use it to
inspect actual transmission attempts, reception outcomes, pending retry dates
and recorded scheduling deferrals. `summary()` provides compact aggregate
metrics; `report()` returns detailed JSON-compatible data without printing or
plotting. Each `Simulation.run()` produces one trial, so the default `trial=0`
is sufficient for an ordinary run.

```python
report = results.downlink.traffic.report()
if report["files"]:
    file = report["files"][0]
    file_tbs = [
        (tb["identity"], tb["bits"], tb["outcome"], tb["attempts_sent"], tb["next_retry_slot"])
        for tb in file["transmissions"]
    ]
```

After combining independent runs with `TrafficResults.combine()`, use `trial=...`
to select one of the combined trials. The report describes state at that trial's
end, including completed, failed and unfinished files.

The report retains separate queued, in-flight, acknowledged and discarded bit
counts. A file can have both queued and in-flight bytes. FIFO positions are
derived from the file records in ingestion order by summing preceding queued
bits for the same UE; in-flight payload does not block the new-data queue.
The associated TB records include both unresolved and terminal transmissions.
FIFO position remains available without scheduling observations; missing timing
metadata leaves retry timing unknown.

`attempts_sent` counts actual transmissions with receiver outcomes, including
the initial transmission. `retransmissions_sent` excludes the initial attempt.
Deferral counts describe due downlink scheduling opportunities without a
transmission. Uplink and special slots do not increase these counters. Retry due
dates and `max_due_wait_slots` use wall-clock slot indices and durations.
A terminal NACK discards the TB's payload; unresolved payload remains in flight
at the simulation boundary. TB age describes unresolved transmissions only.

Eligibility, candidate selection, new-data/retry slot counts and distinct PRB
occupancy are derived once from completed scheduler history when results are
assembled. Compact immutable summaries preserve these values when traffic
results are detached or combined. Exact queue observations, reception outcomes,
retry dates and explicit scheduling reasons are collected during the run.
Reasons for queued payload receiving no new TB include a candidate
limit, an unavailable HARQ process, a deferred retry, or an unsupported
transmission estimate. `no_accepted_allocation` means no allocation survived
resource selection and admission; it does not identify a unique physical cause.
Retry reasons distinguish known resource constraints from invalid layouts or
unavailable estimates, with `not_scheduled` as the fallback when no specific
reason is available.

These counters describe the UE's service history, not the entire waiting history
of each of its files. `last_wait_reason` refers to the last backlogged downlink
opportunity; a file arriving afterward may not yet have had a service opportunity.
`max_no_delivery_dl_slots` counts consecutive backlogged downlink opportunities
ending without acknowledged payload, with idle intervals breaking the sequence.

Per-cell records include offered and acknowledged payload rates over the full
elapsed trial duration, queue sizes and frequency occupancy over downlink slots.
MU layers sharing a PRB count that PRB once. Outstanding file ages are censored
observations, not completion latencies. These observations do not by themselves
establish the cause of unfinished work.

Reporting retains one record per committed TB, including ACKed TBs, so memory
grows with the number of transport blocks.

#### Report schema

Every record in a collection has the same keys. Unavailable observations and
inapplicable values are `None` (`null` in JSON); an observed count of zero remains
zero. Slot indices are zero-based wall-clock indices, including U/S slots.
Fields counting downlink opportunities count D slots only. IDs are local to the
selected trial; UE IDs are global within that trial.

| Top-level key | Type and meaning |
| --- | --- |
| `duration_s` | Number: elapsed trial duration in seconds, including all slot types. |
| `scheduling_observed` | Boolean: detached scheduling observations were supplied. |
| `totals` | Payload and outcome totals defined below. |
| `files` | List of file records in ingestion order, including ties in arrival time. |
| `ues` | List of UE records in UE-ID order. |
| `cells` | List of cell records with available cell observations, in cell-ID order. |
| `transmissions` | List of TB records in commit order, including terminal TBs. |

`totals`, each UE record and each cell record contain the following integer
fields. UE and cell totals include only files belonging to that UE or cell;
files without a known serving cell remain in the trial totals.

| Total fields | Meaning |
| --- | --- |
| `arrived_files`, `completed_files`, `failed_files`, `unfinished_files` | File counts at trial end; a file with discarded bits is failed even if other bits remain unresolved. |
| `arrived_bits` | Sum of original file sizes. |
| `queued_bits`, `in_flight_bits`, `delivered_bits`, `discarded_bits` | Disjoint payload totals in bits; their sum equals `arrived_bits`. |

File records contain these keys:

| Fields | Type and meaning |
| --- | --- |
| `file_id`, `ue_id` | Integer file and UE identifiers. |
| `arrival_time`, `arrival_slot` | Original arrival time in seconds and its integer slot index. |
| `available_slot` | Integer index of the first slot whose start is at or after arrival. |
| `size_bits` | Integer original file size. |
| `queued_bits`, `in_flight_bits`, `delivered_bits`, `discarded_bits` | Integer payload totals for this file. |
| `completion_slot`, `completion_time` | Integer slot and time in seconds acknowledging the final bytes; both are null unless the whole file completed. |
| `outcome` | `"completed"`, `"failed"` or `"unfinished"`. |
| `cell_id` | Integer serving-cell ID, or null when unknown. |
| `outstanding_age_s` | Seconds since arrival when queued or in-flight bits remain; otherwise null. |
| `queued_ahead_bits` | Integer queued bits preceding this file for its UE; zero if this file has no queued bits. |
| `queued_state` | `"at_queue_head"` or `"waiting_behind_queued_payload"`; null if no bits remain queued. |
| `in_flight_state` | `"unresolved_harq"` when bits remain in flight; otherwise null. |
| `ue_last_wait_reason` | Last observed UE waiting reason when this file has queued bits, or null; this is not a file-specific cause. |
| `transmissions` | List of TB associations, defined below. |

Each file's TB association contains `identity`, `bits`, `outcome`,
`attempts_sent`, `last_tx_slot`, `next_retry_slot` and `last_deferral_reason`.
`bits` is the integer portion of this file carried by the TB. The other fields
have the same meanings as in the top-level TB records:

| TB fields | Type and meaning |
| --- | --- |
| `identity` | Object with integer `ue_id`, `process_id` and `initial_slot`; process reuse creates a different identity. |
| `file_bits` | Sequence of `(file_id, bits)` pairs; JSON encodes each pair as a two-element array. |
| `outcome` | `"pending"`, `"retry"`, `"ack"` or `"drop"`, reflecting the latest recorded outcome. |
| `attempts_sent`, `retransmissions_sent` | Integer actual-attempt counts, respectively including and excluding the initial transmission. |
| `last_tx_slot`, `next_retry_slot` | Integer most recent actual-transmission slot and current retry due slot; null when unavailable or inapplicable. |
| `due_dl_opportunities`, `deferred_dl_opportunities` | Integer due retry opportunities and those without an actual transmission. |
| `max_due_wait_slots` | Integer maximum lateness relative to a retry due date, measured in wall-clock slots. |
| `deferral_reasons`, `last_deferral_reason` | Map from recorded reason strings to integer counts, and latest reason or null; the latest reason clears when a retry is sent. |
| `pending` | Boolean indicating an unresolved TB (`"pending"` or `"retry"` outcome). |
| `pending_state` | `"awaiting_retry_date"`, `"retry_not_yet_due"` or `"retry_due"`; null for terminal TBs or when a recorded date cannot be interpreted without slot timing. |
| `terminal_reason` | `"terminal_nack"` for a dropped TB; otherwise null. |
| `tb_age_s` | Seconds since the initial transmission for a pending TB; null for terminal TBs or missing slot timing. |

UE records add these keys to the totals:

| UE fields | Type and meaning |
| --- | --- |
| `ue_id`, `cell_id` | Integer UE and serving-cell IDs; the cell ID can be null. |
| `backlogged_dl_slots` | Integer D slots with queued or in-flight payload; null without observations. |
| `eligible_dl_slots`, `selected_dl_slots` | Integer D slots considering the UE or admitting it to the candidate queue; null without scheduler history. |
| `new_data_slots`, `retry_slots` | Integer D slots scheduling at least one new TB or retry; a slot can count in both, and multiple allocations count once. Null without scheduler history. |
| `waiting_reasons`, `last_wait_reason` | Map of reason strings to integer counts, and latest reason or null. The map is null without observations and empty when no waiting reason was recorded. |
| `last_observed_slot`, `last_delivery_slot` | Integer last backlogged D slot and successful reception slot; null when unavailable. |
| `max_no_delivery_dl_slots` | Integer longest backlogged D-slot sequence without delivery; null without observations. |
| `delivered_bps` | Acknowledged payload bits divided by full trial duration. |

Cell records add these keys to the totals:

| Cell fields | Type and meaning |
| --- | --- |
| `cell_id` | Integer cell identifier. |
| `dl_slots` | Integer D-slot count, including idle slots; null without scheduler history. |
| `occupied_prb_slots`, `available_prb_slots` | Integer occupied and schedulable physical PRBs summed over D slots; null without scheduler history. |
| `first_queued_bits`, `last_queued_bits`, `peak_queued_bits` | Integer pre-scheduling queue observations for this cell. |
| `queue_change_bits` | Final queued bits minus the first pre-scheduling observation. |
| `offered_bps`, `delivered_bps` | Arrived and acknowledged payload bits divided by full trial duration. |
| `dl_prb_utilization` | Occupied divided by available PRB-slots; null when unavailable or no D slots occurred. |
