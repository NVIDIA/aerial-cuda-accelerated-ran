# CSI feedback

CSI feedback is the scheduler's view of the channel. It is intentionally separate
from the instantaneous channel used by the receiver: a report is generated on a
configured occasion, persisted, and reused until the next report arrives.

## Interface

`Csi` configures one or more feedback processes. Each process turns a channel
observation into a `CsiFeedbackReport`; the engine adapts that report to the
short-lived `SchedulerReport` consumed by the selected scheduler. The scheduler
therefore depends on reported rank, SINR, and beam information—not on how they
were measured.

![Feedback warmup and measurement occasions update a persistent report that later scheduling slots reuse.](../img/feedback-lifecycle.svg)

```python
csi = sls.Csi(type="csirs", max_rank=2, availability_rate_ms=10.0)
sim = sls.Simulation(csi=csi)
```

| Input | Output |
|---|---|
| Perfect channel, CSI-RS, or SRS observation | Source-tagged report |
| Reporting period and phase | Persistent report with its update slot |
| Requested rank limit | Rank, SINR, and source-specific beam information |

## Sources and directions

| Source | Measured link | Typical use |
|---|---|---|
| `perfect` | Downlink or uplink | Genie baseline using current channel knowledge |
| `csirs` | Downlink | CSI-RS rank, precoder, and reported SINR |
| `srs` | Uplink | SRS rank, receive beamformer, and effective channel |

CSI-RS is available in public downlink runs. In a downlink-only TDD simulation,
configured SRS measurements are generated in eligible uplink slots without
transmitting uplink payload. Downlink-only FDD runs do not generate SRS. See
[directional output](simulation.md#directional-output) for supported payload
directions.

`CsiFeedbackReport` keeps its source, measured direction, update slot, rank, and
source-specific tensors. The engine converts it to the short-lived directional
`SchedulerReport` used by the scheduler.

CSI-RS selects a codebook precoder for each nominal allocation by averaging its
received power over the allocation's frequency samples and summing across receive
ports and layers. Power is computed before frequency averaging, so phase changes
between samples cannot cancel a strong beam in the selection metric. The selected
precoder is then evaluated with MMSE-IRC to obtain the reported SINR.

### Downlink power conventions

CSI-RS measures SINR using codebook beams with one total transmit-power budget,
shared equally between the reported layers. Perfect downlink feedback uses
unscaled SVD vectors and measures SINR without this rank-dependent power
reduction. Its rank-two SINR therefore describes a different power allocation
from a two-layer transmission under one total power budget.

Greedy accounts for these source conventions when constructing its
noise-normalized channel estimates. Its joint precoder then shares one total
transmit-power budget equally across all scheduled layers.

## Timing

`availability_rate_ms` specifies the interval between periodic feedback updates.
The simulator converts it to slots using the configured subcarrier spacing, and
rejects intervals that are not a positive whole number of slots. At 30 kHz, for
example, a 0.5 ms slot makes a 2.5 ms interval five slots long. The period counts
every simulation slot, including slots that do not support the feedback source.

`offset_slots` sets the zero-based phase. With a five-slot period, offset `0`
selects slots `0, 5, 10, ...`, while offset `4` selects `4, 9, 14, ...`. Offsets
are interpreted modulo the period. When the offset is omitted, the simulator
chooses a phase whose every recurring occasion is compatible with the source,
or rejects the configuration if no such phase exists.

CSI-RS occasions must land on downlink (`D`) slots, SRS occasions on uplink (`U`)
slots, and perfect feedback can use either. Special (`S`) slots do not carry
feedback updates because their uplink symbols are not modeled. For a repeating
`DDDSU` pattern, these five-slot schedules are compatible:

| Feedback source | `offset_slots` | Periodic update slots |
|---|---|---|
| CSI-RS | `0` | 0, 5, 10, ... |
| SRS | `4` | 4, 9, 14, ... |

Sources refresh independently, so CSI-RS can update every 160 ms while SRS
updates every 5 ms in the same simulation. Each update regenerates the complete
report, so its CQI and precoder information share one cadence.

Feedback initialization (or warmup) creates the reports needed for
the first scheduling decision before simulation slot 0. These reports carry
update slot `-1`, consume no frame slot, and do not appear in the occasion
history. During the run, scheduling reuses the latest report until a subsequent
occasion replaces it. A report generated during a slot is available to later
scheduling decisions; for example, downlink scheduling can use a new SRS report
from the preceding `U` slot.

Periodic CSI-RS updates cover scheduled UEs and UEs with queued or in-flight
payload. Other UEs keep their previous reports. Standalone SRS in downlink-only
TDD measures every UE, regardless of payload activity.

Successful report-generation occasions are recorded separately for each source:

```python
results.feedback.occasion_slots
```

For example, `results.feedback.occasion_slots["csirs"]` is a tuple of zero-based
simulation slots that produced CSI-RS. The indices count the complete sequence,
including `U` and `S` slots in a TDD pattern.

### SRS measurement assumptions

??? note "Model boundary"
    In downlink-only TDD runs, each UE's uplink transmit power and each cell's
    noise-plus-interference estimate are calculated during initial attachment
    and remain fixed throughout the run. The estimate includes the uplink noise
    floor and nominal interference from UEs served by other cells. It is common
    across frequency and excludes scheduled uplink data and SRS collisions.

    Channel coefficients still evolve at the configured coherence interval, so
    successive SRS measurements can differ. For each UE and frequency allocation,
    SRS selects the allowed rank with the highest estimated transport-block size.
    The model does not subtract SRS overhead or include channel-estimation error.

## CQI granularity

CSI-RS internally measures SINR per scheduler allocation. `cqi_granularity`
selects whether the report keeps that detail or exposes one wideband value:

| Value | Reported SINR |
|---|---|
| `per_allocation` | One value per allocation, as measured |
| `wideband` | One value, broadcast across every allocation and layer |

Wideband pooling takes the arithmetic mean across frequency, then the geometric
mean across layers. For \(K\) allocations and \(L\) reported layers,

\[
\bar\gamma_\ell=\frac{1}{K}\sum_{k=1}^{K}\gamma_{k,\ell},
\qquad
\gamma_{\mathrm{WB}}=
\left(\prod_{\ell=1}^{L}\bar\gamma_\ell\right)^{1/L}.
\]

The pooled value is broadcast along the allocation axis, preserving downstream
tensor shapes.

| Scheduler or source | Default / constraint |
|---|---|
| `greedy` | Defaults to `per_allocation`; accepts either value |
| `baseline` | Requires `wideband` |
| `srs`, `perfect` | Leave `cqi_granularity` unset |

The current feedback model provides an SRS-derived channel for every scheduler
allocation across the band. It does not explicitly model SRS combs, cyclic
shifts, partial-band allocations, or frequency hopping; those effects belong
to the not-yet-integrated SRS SINR and channel-estimation-error model.

## Configure another feedback source

A single CSI-RS process is sufficient for a downlink run with `greedy`:

```python
csi = sls.Csi(
    type="csirs",
    max_rank=2,
    availability_rate_ms=10.0,
    offset_slots=0,
)

sim = sls.Simulation(csi=csi)
```

A TDD downlink-only run can configure CSI-RS and SRS independently:

```python
import aerial_sls as sls

sim = sls.Simulation(
    runtime=sls.RuntimeContext(device="cpu"),
    scene=sls.Scene(
        num_tiers=0,
        num_ues_cell=1,
        bs_ant=(2, 2),
        bs_subarray=(1, 1),
        ue_ant=(1, 1),
    ),
    channel=sls.Channel(backend="native"),
    csi=(
        sls.Csi(type="csirs", availability_rate_ms=2.5, offset_slots=0),
        sls.Csi(type="srs", availability_rate_ms=2.5, offset_slots=4),
    ),
    scheduler=sls.Scheduler(algorithm="greedy", num_threads=1),
    phy=sls.Phy(
        bandwidth_mhz=20,
        subcarrier_spacing_khz=30,
        receiver_num_threads=1,
    ),
    sim=sls.SimConfig(
        duplex="TDD",
        direction="dl",
        tdd_pattern="DDDSU",
        seed=7,
    ),
)

results = sim.run(num_slots=11)
assert results.uplink is None
assert results.feedback.occasion_slots == {
    "csirs": (0, 5, 10),
    "srs": (4, 9),
}
```

At 30 kHz SCS, 2.5 ms spans five slots. The offsets place CSI-RS in `D` and SRS
in `U`; reports from slots 4 and 9 are available to slots 5 and 10. Greedy uses
CSI-RS for scheduling here, while the example also exercises SRS delivery.
To make greedy also use the reciprocal SRS channel estimate, set
`Scheduler(parameters={"use_srs_channel": True})`. CSI-RS continues to supply
the downlink quality and reported rank, with per-allocation CQI by default.
The [scheduler guide](scheduler.md#optional-srs-channel-estimation) describes
the precoding resolution and the model's limitations.

For the baseline scheduler's measurement requirements and implementation status, see the
[scheduler guide](scheduler.md#measurements-available-to-the-scheduler).

### From TOML

A flat `[csi]` table configures one process. For several, use one subtable per
source:

```toml
[csi.csirs]
availability_rate_ms = 160.0

[csi.srs]
availability_rate_ms = 10.0
max_rank = 1
```

The subtable name is the source, so `type` is omitted. The flat form remains
available for one process.

Each process has a stable dotted path, so `--set` reaches any of them:

```bash
aerial-sls --config mixed.toml --set csi.csirs.availability_rate_ms=320
```

An override can add an omitted source with its defaults. Source names are limited
to `perfect`, `csirs`, and `srs`. Flat and per-source forms cannot be mixed, and
the frame must contain compatible reporting occasions.
