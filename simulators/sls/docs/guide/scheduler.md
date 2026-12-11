# Scheduler

The scheduler turns eligible UEs, feedback, traffic, and HARQ state into the
frequency-space groups transmitted by one cell in one slot. `greedy` is the
default downlink policy. The `baseline` scheduler uses contiguous frequency
allocations for downlink TDD. Both support full-buffer and finite-file traffic,
MU-MIMO pairing, and optional non-adaptive HARQ (`"chase"` or `"ir"`).
Start with the [baseline scheduler tutorial](../tutorials/baseline_scheduler.ipynb).

## Interface

The public `Scheduler` block selects a policy and contains settings shared by
all policies. The runtime `SchedulerModel` owns the fixed call sequence. A
concrete algorithm fills in the three policy decisions without replacing that
sequence.

| Stage | Owner | Responsibility |
|---|---|---|
| Validate and clear cell state | Common model | Check the context and reset slot-local outputs |
| `compute_priorities` | Algorithm | Identify eligible UEs and assign one score per UE |
| Order and trim | Common model | Put HARQ retransmissions first, sort stably, and apply any UE limit |
| `init_mu_groups` | Algorithm | Create the initial frequency groups |
| `pair_mu_layers` | Algorithm | Admit spatial layers to frequency groups |
| Commit and finalize | Common model | Complete transmission parameters and record the cell schedule |

The scheduler reads state owned by other blocks; it does not generate feedback
or advance HARQ attempts itself. After the completed schedule is recorded,
the slot runner invokes the shared HARQ lifecycle to update retry ownership
and timing and clear slot-local process selections.

| Input | Owned by | Scheduler use |
|---|---|---|
| Eligible UEs and buffers | [Traffic](traffic.md) | Decide which UEs can carry data |
| Directional channel report | [CSI feedback](feedback.md) | Estimate rank, precoder, SINR, MCS, and TBS |
| Pending processes | [HARQ](harq.md) | Restore required retransmissions before new data |
| ILLA service | [Link adaptation](la.md) | Convert predicted SINR into MCS and TBS |

The greedy scheduler and the baseline scheduler record UE/process assignments,
ranks, MCSs, transport-block sizes and precoders in the cell schedule for
reception and HARQ processing.

## Algorithms at a glance

| | `greedy` | `baseline` |
|---|---|---|
| Resource allocation | RAT 0, non-contiguous | RAT 1, contiguous |
| Feedback | Selected directional report; optional CSI-RS quality plus SRS channel | CSI-RS CQI plus SRS beams |
| PF history | Cumulative scheduled TBS | Sliding window of delivered payload |
| Initial groups | One group for every PRBG | Restored HARQ groups, then contiguous new-data SU groups |
| HARQ resource adaptation | Original PRBG positions, rank, and MCS retained | [PRB positions may change](#harq-allocation-restoration); allocation widths, rank, and MCS retained |
| MU-MIMO pairing | Greedy trial additions | Joint RZF and strict summed-PF improvement |
| Complete slot | Yes; FDD/TDD, full-buffer or finite files | Yes; TDD, full-buffer or finite files |

Both current algorithms use proportional-fair priority metrics, but PF is an
algorithm choice, not a requirement of `SchedulerModel`. A future policy can
implement the same three methods with another objective.

## Scheduler frequency grid

`Scheduler.allocation_size_rbs` sets the number of physical PRBs per fixed
scheduler PRBG. The derived runtime field `num_prbgs` counts complete
groups: `max_rbs_allowed // allocation_size_rbs`. With 273 available PRBs and
16 PRBs per group, the grid contains 17 PRBGs covering 272 PRBs. Both the group
size and count remain fixed throughout a simulation run.

The baseline scheduler's dynamic allocation groups record their own PRB starts and lengths;
one group can span several scheduler PRBGs while using one history position.
Channel sampling is also separate: with `freq_granularity="prbg"`, setting
`Channel.rbs_per_prbg=4` gives 68 channel samples across those 17 scheduler PRBGs.

## Greedy downlink algorithm

`GreedyPfScheduler` is the operational RAT 0 scheduler. It evaluates PRBGs in
frequency order and can assign one UE to separated PRBGs.

![The greedy policy scores UEs, builds every PRBG group, finalizes the cell, and feeds receiver outcomes into later slots.](../img/scheduler-pipeline.svg)

The outer cycle—read state, construct a schedule, finalize it, then consume
receiver outcomes—can support other schedulers. The PF scoring and green
frequency-ordered PRBG loop are the greedy policy's implementation of that
shared lifecycle.

<details class="info" markdown="1">
<summary>Greedy algorithm details</summary>

### Proportional-fair objective

For candidate UE \(u\), the greedy metric is

\[
M_u = \frac{\operatorname{TBS}_u}{\bar T_u^{\alpha}},
\]

where \(\operatorname{TBS}_u\) is the predicted transport-block size and
\(\bar T_u\) is the accumulated scheduled throughput. This history retains
earlier transmissions rather than removing them after a fixed window.

The parameter `pf_exponent` sets \(\alpha\). At zero, scores depend only on
predicted TBS. Values between zero and one reduce the influence of throughput
history; one is the default PF metric. Values above one give greater relative
priority to UEs with less accumulated service.

### 1. Score candidates

UEs are grouped by reported rank. For every rank group and PRBG, the algorithm
computes the single-user precoder, post-beamforming SINR, best MCS, TBS, and PF
score. Rate prediction uses the same [PHY abstraction](phy.md) as reception.
The feedback and link-adaptation guides describe the
[source power conventions](feedback.md#downlink-power-conventions) and
[OLLA correction](la.md#outer-loop-olla).

### 2. Apply HARQ constraints

The common ordering puts UEs with due retransmissions ahead of new-data-only
UEs. It retains all retransmission UEs, even when their number exceeds
`max_total_ues`. New-data-only UEs fill the remaining positions up to that
candidate target.

For each UE, the greedy scheduler considers at most two due or overdue
retransmissions in due-date order, breaking ties by process ID. Additional
retries remain pending. Each retransmission uses its complete original set of
PRBGs and retains its rank, MCS, transport-block size, and payload size.

If a UE's two retransmissions share any PRBG, only the first in due-date order
is considered for this slot. If their PRBG sets do not overlap, both proceed
to the capacity check.

Across all UEs in the cell, retransmissions are considered in due-date order,
with ties broken by UE ID and then process ID. Each accepted retransmission
reserves one UE position on every PRBG in its original allocation. If any of
those PRBGs already has `max_mu_ues` reserved positions, the entire
retransmission is deferred to a later downlink slot.

A deferred retry retains its due date, transmission parameters, attempt count,
and combining history. It remains eligible in later downlink slots. After it
is transmitted, future retry dates are calculated from its actual transmission
slot. HARQ records the completed schedule only after the scheduler returns it.

### 3. Add UEs per PRBG

For each PRBG, the algorithm places due retransmissions, seeds the group with
the best standalone candidate, and tries additional UEs up to `max_mu_ues` in
the group. Seed eligibility and PF ranking use the MCS estimated from each UE's
earlier allocations and the current PRBG. If no eligible candidate supports an
MCS and there are no due retransmissions, the allocation remains empty. Every
trial rebuilds the joint effective channel and RZF precoder. It is accepted
only when the Gram matrix is usable, the MCS is supported (0–27), and the summed
PF score increases.

Adding a UE changes the precoder, power sharing, and interference for every
member of the group. Each trial therefore recalculates every member's SINR,
MCS, TBS, and PF contribution. An accepted trial replaces the existing members'
SINR samples for the current PRBG and retains their samples from earlier PRBGs.
A trial is rejected if a member has no supported MCS or if a
retransmission's retained MCS fails the BLER target; accepted trials preserve
the retransmission's MCS and TBS.

An optional capacity-based admission rule accounts for MCS changes across the
complete transport block and requires a positive capacity gain for the seed
or appended UE. Spatial conditioning can use normalized channel directions
while precoding and SINR evaluation retain channel power. These policies are
independent of the channel model; keep them unchanged when comparing CSI-RS
and SRS channel estimation.

See the [greedy parameter reference](../reference/scheduler.md#aerial_sls.scheduler.greedy.config.GreedyParameters)
for defaults, available settings, and admission-rule limitations, and the
[RZF derivation](#measurements-available-to-the-scheduler) for the precoding equations.

![A greedy candidate must pass conditioning, supported-MCS, and summed-PF gates before it is committed.](../img/scheduler-prbg-decision.svg)

SINR samples accumulate across accepted PRBGs, so later decisions see each
UE's complete frequency-selective profile through EESM. This dependency is why
the inner loop is sequential rather than a PRBG-wide `topk`.

### 4. Finalize the cell

Finalization enforces one MCS per UE and HARQ process, writes beamformers and
TBS, and advances the greedy PF accumulator.

![A RAT 0 schedule can assign the same UE to separated PRBGs.](../img/scheduler-rat0-grid.svg)

The uplink greedy scheduler follows the same PF idea with uplink-specific
allocation and receive beamforming. See the
[simulation validation boundary](simulation.md#directional-output).

### Optional SRS channel estimation

Setting `greedy.use_srs_channel=true` combines CSI-RS quality and reported rank
with a channel estimate obtained from uplink SRS through TDD reciprocity. This
option requires a downlink-only TDD run, configured CSI-RS and SRS processes,
and `dl_report_source="csirs"`. It defaults to `false`, which preserves the
selected-report channel model. It changes neither `admission_metric` nor
`conditioning_basis`.

CSI-RS remains the source of downlink signal quality; the scheduler does not
use the SRS report's uplink SINR or selected uplink rank. SRS singular vectors
and singular values supply spatial directions and their variation across PRBs.
The CSI-RS CQI sets the signal scale. Greedy retains its default
`per_allocation` CQI; an explicit `wideband` report is also supported.

For a report at rank \(r\), let \(q\) be its linear CQI and \(\sigma_l(f)\)
the SRS singular value of mode \(l\) at frequency sample \(f\). The calibration
first averages squared singular values over the report's frequency region,
then takes the geometric mean over its reported layers:

\[
m_l = \operatorname{mean}_f\!\left[\sigma_l(f)^2\right],\qquad
\alpha^2 = \frac{r q}{\left(\prod_{j=1}^{r}m_j\right)^{1/r}},\qquad
h_l(f) = v_l(f)\,\sigma_l(f)\,\alpha.
\]

Here \(v_l(f)\) is a unit-norm reciprocal SRS direction. The frequency mean
covers one nominal allocation for per-allocation CQI, or the entire scheduled
band for wideband CQI. The squared channel norms are dimensionless,
CQI-calibrated full-power gains; transmit-power sharing and OLLA are applied
later. If the geometric-mean reference is zero, every mode in that frequency
region is set to zero. With a nonzero reference, modes beyond the reported
rank remain available for evaluating retained HARQ transmissions.

The fixed RAT 0 resource grid is unchanged. The scheduler derives one RZF
precoder per PRBG from the SRS estimate at that group's central PRB and holds
it constant over the group. It evaluates that same precoder against each PRB's
estimated channel, including interference from the other co-scheduled UEs.
The resulting layer SINRs, with each UE's OLLA adjustment applied once, enter
EESM for transport-block MCS selection and the complete group's PF score.
Trials retain samples from earlier PRBGs and replace the current group's whole
PRB sample block. HARQ retransmissions retain their original rank, MCS and TBS.

These estimates remain approximate. One CQI does not identify each layer's
interference or codebook loss, and SRS and CSI-RS can describe different slots.
The model also inherits the simulator's SRS measurement and interference
assumptions. More detailed frequency sampling alone does not guarantee accurate
BLER prediction or increased throughput. See the
[SRS signaling model](feedback.md#srs-measurement-assumptions).

</details>

## Baseline scheduler

The baseline scheduler (`BaselinePfScheduler`) implements contiguous RAT 1
resource allocation. It uses proportional-fair priorities to select UEs and
supports single-user and MU-MIMO transmissions, including HARQ retransmissions.

!!! warning "Public run requirements"
    Public runs using the baseline scheduler require downlink TDD with CSI-RS
    and SRS feedback. Both full-buffer and finite-file traffic are supported,
    with HARQ disabled or using Chase or incremental-redundancy combining.
    See the [traffic capability matrix](traffic.md#supported-public-configurations)
    and [feedback timing](feedback.md#timing) for the public model boundaries.

Initial allocation creates contiguous single-user ranges before MU-MIMO pairing:

![The baseline scheduler converts the PF queue into contiguous single-user groups.](../img/scheduler-baseline-grid.svg)

<details class="info" markdown="1">
<summary>Baseline algorithm details</summary>

### Time-domain priorities

The baseline scheduler evaluates each eligible UE at every supported rank and nominal
frequency allocation. It orders UEs by the rank-one PF metric, promotes pending
HARQ retransmissions, and retains every UE with a due retransmission. New-data-only
UEs fill the remaining positions up to `max_total_ues`; retransmission UEs can
exceed that target. The target counts distinct UEs; a restored HARQ process can
occupy several groups.

Its denominator is the mean delivered throughput over the last
`pf_window_slots` slots. Failed transport blocks do not count as delivered, and
old service eventually leaves the window, allowing a starved UE to recover
priority.

`baseline.pf_window_slots` must be a positive integer; boolean and floating-point
values are rejected when the scheduler configuration is constructed.

### Spatial-layer capacity

`baseline.max_layers_per_allocation` limits the total number of spatial layers
transmitted simultaneously on an allocation's PRBs. It defaults to 16 and must
be a positive integer; boolean and floating-point values are rejected. For
example, eight UEs transmitting two layers each use all 16 layers. This count
is independent of the 17 nominal frequency allocations in a 272-PRB band.

The effective limit is the minimum of the configured value, the BS-port count
in the stored channel estimates, and the existing BS rank capacity. Each UE
can use at most two layers, further restricted by the configured maximum rank
and the rank and layer dimensions available in TDS. A UE's selected CSI-RS
report rank does not itself prevent evaluation of another supported rank.
The number of distinct UEs in an allocation must also fit the schedule and
OLLA state capacities. Increasing the configured layer limit does not enlarge
these capacities or add antenna ports.

Candidate generation and direct layer admission enforce these limits before
joint beamforming. A candidate within the limits must still pass the PF and
HARQ checks. HARQ restoration applies the same limits to original-partner
reuse. When sharing would exceed a limit, it tries a separate contiguous
placement; if no complete placement is possible, it defers the process while
preserving its original rank and transmission history.

### Initial contiguous allocation

After restoring due HARQ processes, the algorithm walks the retained queue
once and creates at most one rank-one group per usable new-data UE. Let \(T_{u,1,a}\) be UE \(u\)'s rank-one TBS
estimate on nominal allocation \(a\), \(N\) the number of nominal allocations,
and \(A\) the allocation size in PRBs. Its estimated bit density is

\[
\rho_u = \frac{1}{AN}\sum_{a=1}^{N} T_{u,1,a}.
\]

For buffer demand \(B_u\) and \(R\) remaining PRBs, the initial group width is

\[
w_u = \min\!\left(R,\left\lceil\frac{B_u}{\rho_u}\right\rceil\right).
\]

This width is an initial estimate, because the exact MCS and TBS depend on the
selected PRBs and transport block width. For finite buffers, the scheduler checks
the selected range's exact TBS against the queued bits before reserving PRBs. A
supported range that carries the queued payload is retained. Otherwise, the
scheduler evaluates widths from one PRB up to the first unusable channel sample
or the end of the free interval, keeping the same start. These evaluations share
EESM prefix sums and use each width's own PHY tables. This includes widths shorter
than the initial estimate. If
the nominal estimates give zero bit density, a finite-buffer candidate starts
at one PRB and uses the same search. A zero nominal TBS does not rule out a
supported transport block at another physical width.

The search keeps the first width that fits. If none fits, it uses the
tested range with the largest supported TBS for a partial transmission, favoring
the shorter width on ties; if no width is supported, the payload remains queued.
The search does not assume that TBS increases with width, since adding PRBs can
change the selected MCS.

New-data groups use the free PRBs after the restored HARQ groups, or start at
PRB 0 when there are none. Candidates are considered in queue order and try
free contiguous ranges in frequency order, subject to the UE contiguity rule
below. Only a candidate's selected usable range is reserved. If range selection
shortens or rejects a provisional group, the released PRBs remain available to
later candidates. Each candidate receives at most one initial SU group.
Full-buffer traffic requests the entire free range being considered. PRBs that
no remaining candidate can use stay idle.

With HARQ disabled, `max_total_ues` bounds the number of SU groups.
With HARQ enabled, allocation storage can hold one group per physical PRB,
allowing several groups per process. This capacity does not
change the nominal feedback grid or introduce a separate group-count setting.

### HARQ allocation restoration

Restoration places pending retransmissions in the current slot while preserving
their original allocation widths and transport-block parameters. Their physical
PRB positions may change.

Restored allocations pass through joint evaluation and final writeback.
Retransmissions retain their original rank, MCS, coded TBS, and payload size.
A due process omitted from the completed schedule retains its retry due date,
attempt count, and combining history. It remains eligible in later downlink
slots. Restoration orders UEs by their oldest offered retry and keeps each UE's
offered retries together. Repeated deferral does not erase their waiting age.
At most two due processes per UE are offered in one slot; additional pending
retries remain queued in retry-date order. A transmitted retry uses its actual
transmission slot to set the dates of subsequent attempts.

??? note "HARQ restoration rules"
    The shared HARQ process state retains rank, MCS, transport-block size, and useful
    payload size. Allocation history stores only original resource widths, their
    frequency order, and partner process/allocation identities. Restoration reads
    rank from the process state and verifies that both records identify the same
    transport block. The identity includes its first transmission slot, so a
    recycled process ID cannot be mistaken for the original partner. Both records
    are cleared when HARQ releases the process.

    Restoration considers UEs retained by the time-domain scheduler and due
    retransmissions supplied by the HARQ controller. UEs follow their earliest
    retry due date, then decreasing count of these retries, then time-domain
    queue order. Each UE's retries are considered together to help preserve its
    contiguous PRB range. Within that UE, processes
    follow increasing due date, decreasing original allocation count, then
    increasing process ID. This placement order leaves the time-domain queue
    and its per-UE estimates unchanged.

    If joint evaluation or finalization removes a restored retry, the scheduler
    rebuilds the cell's frequency allocation in the same slot, excluding that
    retry. Retries previously deferred for lack of space are reconsidered, and
    other eligible UEs may use the released PRBs. Each rebuild excludes at least
    one additional retry, so the number of rebuilds cannot exceed the number of
    due candidate processes. The candidate queue and scoring context stay fixed.
    Exclusions expire at the next downlink slot; the retry keeps its original
    due date, attempt count, and combining history.

    A process can reuse an already placed original partner's allocation when its
    width and position match and the combined group stays within the spatial-layer
    and UE limits. Unmatched allocations extend the occupied band's tail. The
    original allocation order is preserved. Among feasible placements, the
    implementation prefers the one reusing the most PRBs, then the lowest
    frequency. Earlier placements are not moved to accommodate a later process.

    All scheduled PRBs of a UE must form one contiguous range across its processes.
    The two processes cannot overlap each other, but either may share PRBs with an
    original partner from another UE. For example, if A0 occupies PRBs 0–19 and B0
    occupies 20–39, A1 may join its original partner B0 on 20–39. UE A then occupies
    0–39 without a gap. Partner reuse that would create a gap is rejected.

    If the complete process cannot fit within the band while satisfying these
    constraints, restoration defers it and tries the next process. It never clips
    a retransmission or changes its retained parameters or combining history.
    After restoration, a UE with one successfully restored process may receive
    one new TB only if the new range extends its existing range. A UE with two due
    processes, or with a deferred process, receives no new TB in that slot.

    #### Deferred HARQ retransmissions

    A retransmission that cannot be scheduled remains pending and is considered
    again in subsequent eligible downlink slots. Its original due date is
    retained. Waiting does not increase the transmission-attempt count or change
    the accumulated SINR used for HARQ combining.

    When the retransmission is scheduled, its physical PRB positions may differ
    from those of the original transmission. The scheduler can therefore adapt
    the frequency resource assignment while preserving the original transport
    block, including its size and payload.

    The current baseline scheduler model also keeps each original allocation's width,
    rank, and MCS unchanged. These constraints on width, rank, and MCS are model
    restrictions rather than general NR requirements.

    After the retransmission is sent, the remaining retry dates are recalculated
    from its actual transmission slot. Each subsequent opportunity respects the
    configured retransmission delay and, in TDD, falls in a downlink-eligible slot.

### Contiguity during MU admission

Before adding a UE/process to an existing allocation, the internal
`can_join_allocation` predicate checks its physical PRB ranges. The candidate
process must remain contiguous, and the union of all scheduled processes of
that UE must also remain contiguous. A different process of the same UE cannot
occupy the target allocation. For example, if A0 occupies PRBs 0–7 and A1 occupies
8–15, A1 can extend to 16–23. Extending A0 to that range would split A0 around
A1 and is rejected.

Adjacency depends on physical boundaries, not positions in the allocation
list. Two neighboring entries separated by unused PRBs are not adjacent, and
the first and last PRBs of the band do not wrap around. An otherwise eligible
UE absent from the layout may start a new range. Adding a spatial layer to an
existing member leaves its frequency support unchanged.

This predicate checks geometry only. Candidate eligibility, layer limits,
layer-count locking, PF improvement, and HARQ protection require separate
checks before an addition can be accepted.

### Joint evaluation and layer admission

The pairing pass evaluates one additional spatial layer at a time.
Candidates follow the retained time-domain UE order. A UE absent from the
allocation proposes its first layer; an existing new-data member proposes its
next layer. A retransmission keeps its original rank. A UE with two due HARQ
processes or a deferred process cannot propose a new transmission.

An `AllocationSearch` owns the fixed scoring context and the pairing, pruning
and cleanup policies for one cell. Its operations use the same channel estimates,
OLLA weights, PF denominators, PHY tables, regularization and BLER target:

```python
search = AllocationSearch(rank_estimates, **scoring_inputs)
evaluated = search.evaluate_layout(layout)
paired = search.pair_layout(evaluated, **candidate_inputs, harq=harq)
result = search.finalize_transmissions(paired, harq=harq)
```

Results contain estimates and private provenance; they do not expose the
search object. The caller retains the search and invokes its methods directly.
A search rejects results produced by another search. To change the scoring
inputs, create a new search and reevaluate the layout. Transmission writeback
remains a separate operation.

By default, the search copies all scoring inputs, so later changes to the
caller's tensors cannot change that pass. An internal caller can instead set
`borrow_readonly=True` to share the rank estimates and PHY tables. The caller
must keep those tensors and their containers unchanged until all operations
using the search have completed. The baseline scheduler uses this mode once per cell and
keeps the borrowed inputs unchanged through final writeback. Frozen dataclasses
do not prevent tensor mutation; read-only use is an ownership requirement.

Both modes copy OLLA weights and PF denominators, which belong to mutable link
state. They also copy link-adaptation settings and the bound state of the
concrete scheduler's `ce_error_adjust` hook. Adjustment functions must keep any
scoring settings captured in closures immutable. HARQ process state remains
shared so that feasibility checks see releases and reused process identifiers.

`uv run python benchmarks/bench_fds_evaluator.py` compares search-construction
cost for both modes using the current nominal-allocation channel representation.
It reports constructor timing rather than end-to-end scheduler performance.

The current pairing search changes one allocation at a time. It cannot
increase the rank of a new transport block that already spans multiple
allocations, or extend a rank-two new block into another allocation. These
are limitations of the search procedure.

For each candidate, the search recomputes joint RZF precoders at the configured
[precoding resolution](#precoding-resolution) and SINRs on every occupied PRB
from the stored SRS channel estimates. Total transmit power is shared
equally across layers. The OLLA adjustment is selected by the number of distinct
co-scheduled UEs, and the offsets remain unchanged during evaluation. The
configured channel-estimation adjustment hook then acts on the OLLA-weighted
SINR for supported-rate and PF estimates. The default hook leaves SINR unchanged.
It receives one nominal allocation index per PRB sample and no SRS quality measurement;
calibrated compensation requires a separate SRS measurement model and adjustment
table. The unadjusted HARQ SINR is retained separately.

Each member's estimated TBS uses the allocation's physical PRB width and
one SINR sample per occupied PRB and layer. The allocation's PF metric
is the sum of these TBS estimates divided by the respective UEs' delivered
throughput averages. Each UE contributes once, even at rank two. The throughput
averages remain fixed throughout candidate evaluation. A process spanning
several allocations is evaluated locally for this admission test; selecting
its final combined transport block is a later step.

An addition must strictly increase sum PF and provide a positive TBS for the
candidate. New data may share an allocation with retransmissions, provided
every affected HARQ process still meets the BLER target at its original MCS.
The check verifies the TB identity against shared HARQ state, reads rank and
MCS from that state, and reads original resource widths from allocation history.
This protection check combines unweighted post-RZF SINR across all allocations
and frequency samples of that transport block. OLLA therefore affects the
supported-rate estimates and PF comparison, but not the original-MCS feasibility
test. For example, a process originally sent at MCS 8 may remain
eligible when the maximum supported MCS falls from 12 to 10. Its transmitted
MCS, rank, coded TBS, payload and original allocation widths remain unchanged.

Rejected additions leave the layout and its estimates unchanged. Accepted
additions return replacement allocation records without modifying link state
or throughput history. Layer admission enforces the spatial limits described
above. The internal pairing pass visits allocations in physical frequency
order. After an accepted addition, it restarts the TDS candidate list for that
allocation and stops when no addition passes.

### Comparing contiguous new-data allocations

After pairing, the baseline scheduler compares each new transport block's combined TBS across
its contiguous PRB range with the TBS of its best individual allocation. It
retains the full range when this supports a larger TBS. Otherwise, it attempts
to keep only the best allocation while preserving UE contiguity and HARQ
feasibility. Retransmissions retain their original transmission parameters.

??? note "Comparison and pruning rules"
    The pruning stage combines adjusted post-RZF SINRs from every layer and allocation,
    using one sample per occupied PRB and layer. The samples
    include OLLA and channel-estimation adjustment and determine one MCS and
    one TBS for the complete transport block. Allocations may have different
    MU partners and precoders, but must describe the same process and rank.

    The combined TBS must strictly exceed the largest individual-allocation
    TBS to retain the full range without attempting pruning. For individual
    estimates of 100 and 100 bits, a combined estimate of 150 bits retains both
    allocations: the comparison uses 100 bits, not their sum. Ties between
    individual allocations select the lowest-frequency allocation.

    The rule also applies to new data beside the same UE's retransmission.
    Pruning must preserve that UE's contiguous PRB range across all processes.
    If keeping the best allocation would create a gap, retain the full new-data
    range; the procedure does not substitute a weaker adjacent allocation.

    An accepted removal changes only the selected UE/process's membership.
    Recompute the joint precoder, SINRs, local rates and PF metric for affected
    groups. Reject the removal if joint evaluation fails or an affected
    retransmission loses support for its original MCS. Empty groups retain
    their PRB positions and contribute no occupied PRBs.

    Visit new transport blocks once in TDS queue order, then process-ID order.
    Each decision uses the updated joint estimates. After the pass, recompute
    all retained new blocks' common MCS and TBS without refilling freed PRBs
    or repeating pairing. The result contains one estimate per new transport
    block; MCS -1 and TBS zero mark an unusable range. Finalization removes unusable
    processes and refreshes the remaining estimates without repeating pairing,
    pruning or refilling freed PRBs. These operations do not commit transmissions
    or modify HARQ state.

### Final transmission writeback and reception

Before joint evaluation, each initial new-data SU range is checked for usable
channels and a supported rate. If the full range is unsupported, the scheduler
evaluates contiguous subranges of channel-usable overlaps, including overlaps
whose standalone TBS is zero. The largest supported pooled TBS wins; ties select
the lowest frequency. A range beside the same UE's retransmission must retain
its starting PRB to preserve contiguity. During SU initialization, excluded PRBs
are offered to later candidates before pairing begins. This does not add a refill
pass after new-data pruning or finalization.

This initial subrange selection retains or removes whole nominal-grid
intersections, including partial intersections at the range edges. An unusable
PRB excludes its intersection. For finite buffers, the subsequent
[exact-width search](#initial-contiguous-allocation) can also shorten or widen
the selected range in single-PRB increments, stopping before an unusable PRB.

After pairing and pruning, finalization selects one MCS and coded TBS
per new transport block from its retained joint SINRs and exact physical width.
A retransmission uses its original shared HARQ process values. Each occupied
allocation records the complete TB values for its members and a joint precoder
for every occupied physical PRB. Precoder tensors are grouped by nominal-grid
intersection for efficient reception; these intervals are not additional
scheduling allocations or HARQ processes. New payload is consumed once per TB,
even when it spans several allocations; retransmissions consume no new payload.

An otherwise valid retransmission can proceed even if its predicted BLER at the
original MCS exceeds the target for new transmissions. This BLER check limits
additional MU layers; it does not block the retransmission itself.
Actual transmissions advance the retry lifecycle through ACK or terminal NACK.
Deferring a retry does not count as a transmission attempt.

If unavailable channel estimates or invalid restored resources defer a retry,
cleanup also removes that UE's new TB from every allocation. The new payload
remains buffered, and the retry's dates, attempts, combining state and original
allocation history remain unchanged.
Affected groups are reevaluated; other feasible transmissions remain eligible.
The scheduler rebuilds the provisional frequency layout before writeback so
other eligible UEs can use the released PRBs. Only the completed layout consumes
payload and updates the schedule.

The [receiver](receiver.md#frequency-mapping) applies precoders at their assigned
frequencies and produces one decoding outcome per UE/process. Successful reception
credits only payload bits to delivered throughput and the PF window. Padding and
failed transmissions contribute no delivered bits. [Scheduler history](results.md#directional-fields)
retains exact PRB ranges and completed transmission parameters.

Dynamic decision history starts with one group position and grows when a
completed schedule uses additional positions. Group indices remain unchanged,
and earlier slots retain their decisions and PRB extents. This history capacity
is separate from the scheduler's worst-case slot-local allocation capacity.

After allocating retransmissions, the scheduler assigns the remaining bandwidth
to new transmissions. Full-buffer traffic initially gives the first usable UE
the remaining band. Finite-file traffic sizes allocations according to queued
data, allowing several UEs to occupy separate frequency ranges. MU pairing can
then add UEs or layers on the same PRBs.

### Transport-block padding

`baseline.underfill_strategy` defaults to `"zero-pad"`, its only supported value.
It fills unused transport-block capacity with padding while preserving the
selected transmission parameters.

??? note "Zero-padding and payload accounting"
    The transport-block size (TBS) specifies the number of bits carried before
    channel coding. For a fixed physical-layer configuration, it depends on the
    selected modulation and coding scheme (MCS), transmission rank, and number of
    allocated physical resource blocks (PRBs).

    When the transport block exceeds the data buffered for the UE, the available
    data becomes the payload and padding fills the remaining space. For example,
    a 1,000-bit transport block carrying 600 data bits contains 400 padding bits.
    Padding leaves the selected MCS, rank, PRB range, precoders, and transmit
    power unchanged.

    The simulator represents this operation using bit counts. `tbs` records the
    total transport-block size, including padding. `payload_bits` records the useful
    data, equal to the smaller of the buffered data size and the selected TBS.
    The difference between these counts is the padding size. When a transmission
    is scheduled, a finite buffer is reduced by the payload size. Full-buffer
    traffic assumes that enough data is always available to fill the transport
    block, so no padding is needed.

    After successful reception, only the payload contributes to delivered
    throughput and the proportional-fair (PF) averaging window. Padding carries
    no useful data, and a failed transmission contributes no delivered bits.

    These padding rules apply to both single-user and multi-user transmissions.
    HARQ retransmissions carry the original payload and leave newly queued data
    unchanged. See the [traffic guide](traffic.md#payload-lifecycle) for the
    payload lifecycle.

### Measurements available to the scheduler

??? note "Why the baseline scheduler combines CSI-RS and SRS"
    CSI-RS supplies one wideband CQI and reported rank. SRS supplies sub-band
    singular vectors and singular values. The baseline scheduler uses the CQI to set overall
    signal scale and the SRS factors to distribute that scale across layers and
    construct candidate beams. It therefore requires TDD reciprocity and both
    feedback processes.

### Precoding resolution

`baseline.precoding_size_rbs` sets the maximum PRBs sharing one joint RZF
precoder: `1` (default), `2`, `4`, `8`, or `16`. The default computes one precoder
per PRB, shared by its 12 subcarriers. Larger blocks reduce RZF calculations but
can reduce beamforming accuracy in frequency-selective channels. SINR remains
evaluated on every occupied PRB, so link adaptation accounts for that mismatch.
Allocation and HARQ boundaries are unchanged; greedy retains nominal-group precoding.

[Receiver channel sampling](receiver.md#frequency-mapping) is independent of
precoding resolution: repeated PRBG channel samples contain no within-group
variation for per-PRB precoding to exploit. Wideband CQI sets the overall quality
scale, while SRS supplies relative channel strengths and directions. These
estimates cannot recover individual codebook or interference losses; coarse
measurements and reports of different ages also limit their accuracy.

??? note "Wideband CQI scaling and RZF derivation"
    Precoding blocks align to physical PRB 0. Time-domain rank estimates use
    these blocks across the scheduled band; joint frequency-domain evaluation
    clips them at physical allocation boundaries to keep UE/layer membership constant.
    The central PRB of each intersection supplies its channel estimate; for an
    even width, the upper central PRB is used. Complex vectors are not averaged.
    For example, PRBs 8–39 cross three nominal 16-PRB groups with overlaps of
    8, 16 and 8 PRBs. Precoding size 1 requires 32 matrices; size 16 uses the
    matrices calculated on PRBs 12, 24 and 36 for those three intersections.

    Let \(\sigma_{l,p}\) be the SRS singular value for mode \(l\) on PRB \(p\).
    The scheduler first averages each mode's power across the scheduled band:

    \[
    \overline P_l = \frac{1}{N}\sum_{p=1}^{N}\sigma_{l,p}^{2}.
    \]

    For reported rank \(r\) and linear wideband CQI \(q\), the inferred
    full-power gain on each PRB is

    \[
    g_{l,p} = \frac{r q\sigma_{l,p}^{2}}
    {\left(\prod_{j=1}^{r}\overline P_j\right)^{1/r}}.
    \]

    One common scale preserves relative channel powers across PRBs and modes.
    Normalizing each PRB independently would erase frequency fades. A zero
    wideband reference produces zero gains. A zero required mode on an occupied
    PRB makes that rank unusable for the range; lower ranks may remain usable.

    The scaled SRS vectors form the columns of \(H_p\). Let \(c_b\) be the
    central PRB of precoding block \(b\). For \(L\) jointly scheduled layers,
    all PRBs in that block use

    \[
    \widetilde W_b = H_{c_b}(H_{c_b}^{\mathsf H}H_{c_b}+\lambda_b I)^{-1},
    \qquad
    w_{l,b} = \frac{\widetilde w_{l,b}}
    {\sqrt{L}\,\lVert\widetilde w_{l,b}\rVert}.
    \]

    `rzf_regularization` sets the positive, finite, dimensionless coefficient
    \(a\), defaulting to `0.01`, with
    \(\lambda_b=a\,\operatorname{Re}\operatorname{tr}(H_{c_b}^{\mathsf H}H_{c_b})\). The
    same calculation serves single-user rank evaluation and joint MU pairing.
    Normalization shares unit total power equally among the scheduled layers
    on each PRB; finer precoding does not multiply the power budget.

    For aligned, frequency-flat modes with common noise/interference, the gain
    model reduces to the singular-value-ratio conversion. Joint evaluation
    estimates MMSE-IRC SINRs; EESM pools the occupied PRBs and layers to select
    MCS and TBS. OLLA and channel-error adjustments affect rate estimates,
    while HARQ protection uses the SINRs before those adjustments.

</details>

## Configure the scheduler

The default selects greedy PF. Shared settings live directly on `Scheduler`;
the `parameters` mapping belongs only to the selected policy. `max_total_ues`
sets the candidate-queue target for either scheduler; due retransmissions can
exceed it. `max_mu_ues` limits the UEs placed together on one frequency
allocation. The limits are independent.

```python
import aerial_sls as sls

greedy = sls.Scheduler()
serial_greedy = sls.Scheduler(num_threads=1)
rate_only_greedy = sls.Scheduler(parameters={"pf_exponent": 0.0})
srs_channel_greedy = sls.Scheduler(
    parameters={
        "use_srs_channel": True,
        "admission_metric": "full_tb_delta",
        "conditioning_basis": "directions",
    }
)

baseline = sls.Scheduler(
    algorithm="baseline",
    max_total_ues=16,
    parameters={
        "pf_window_slots": 100,
        "rzf_regularization": 0.01,
        "precoding_size_rbs": 1,
        "max_layers_per_allocation": 16,
        "underfill_strategy": "zero-pad",
    },
)
```

Choose `Harq(mode="off")`, `Harq(mode="chase")`, or `Harq(mode="ir")`.
Running the baseline scheduler also requires the
[TDD and feedback measurements](#measurements-available-to-the-scheduler)
described above.

In TOML, each policy uses its named table; only the selected table is resolved:

```toml
[scheduler]
algorithm = "baseline"
allocation_size_rbs = 16
max_total_ues = 16
max_mu_ues = 64
num_threads = 0

[scheduler.greedy]
pf_exponent = 1.0
rzf_regularization = 0.01
min_rcond = 0.01
admission_metric = "nominal_tbs"
conditioning_basis = "full_power"
use_srs_channel = false

[scheduler.baseline]
pf_window_slots = 100
rzf_regularization = 0.01
precoding_size_rbs = 1
max_layers_per_allocation = 16
underfill_strategy = "zero-pad"
```

In Python, pass the selected policy's settings through `Scheduler.parameters`,
for example `Scheduler(algorithm="greedy", parameters={"pf_exponent": 0.5})`.
The greedy exponent must be finite and nonnegative. Its regularization must be
positive and finite, and `min_rcond` must lie in `(0, 1]`; booleans are rejected.
The exponent applies to both UE ordering and group selection in downlink and
the internal uplink scheduler. Admission, conditioning, and regularization
settings apply to downlink. `admission_metric` accepts `"nominal_tbs"` or
`"full_tb_delta"`; `conditioning_basis` accepts `"full_power"` or `"directions"`.
`use_srs_channel` accepts a boolean and requires the
[TDD measurements described above](#optional-srs-channel-estimation).

`num_threads=0` uses one worker per cell on free-threaded Python and remains
serial when the GIL is enabled. A positive value requests an explicit worker
count, capped at the number of cells.
