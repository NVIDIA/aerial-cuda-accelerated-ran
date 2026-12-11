# Link adaptation

Link adaptation chooses the highest modulation and coding scheme (MCS) expected to
meet the target BLER, then uses outer-loop link adaptation (OLLA) to correct
persistent prediction bias.

## Interface

The runtime `LinkAdaptationModel` composes two independent controllers:

| Controller | Consumes | Produces |
|---|---|---|
| ILLA | Predicted SINR profile and target BLER | Selected MCS |
| OLLA | Fresh-transmission ACK/NACK | Per-UE SINR multiplier |

The scheduler asks the ILLA interface for an MCS. Reception feeds outcomes to the
OLLA interface. Neither side needs to know the controller implementation, which
keeps future link-adaptation algorithms replaceable.

![The inner loop selects an MCS while fresh ACK or NACK outcomes update the outer-loop offset for later slots.](../img/link-adaptation-loop.svg)

## Inner loop: MCS selection

For each candidate MCS \(m\), the scheduler passes the frequency-selective SINR
profile through the [PHY abstraction](phy.md). It selects

\[
m^* = \max\left\{m:\operatorname{BLER}
  (\gamma,m)<p_{\mathrm{target}}\right\},
\]

with a default target \(p_{\mathrm{target}}=0.1\). The same EESM and BLER tables are
used for rate prediction and the realized receive outcome.

## Outer loop: OLLA

OLLA keeps a per-UE, per-MU-order linear SINR multiplier \(o\), where MU order
counts the UEs sharing an allocation. Each trial transmission applies this
multiplier once to its post-beamforming SINR. Keeping the channel estimates
unweighted allows each trial to use the multiplier for its own MU order.

For a down-step
\(\Delta_{\mathrm{down}}=0.25\ \mathrm{dB}\), the up-step is chosen so the mean
update is zero at the target BLER:

\[
\Delta_{\mathrm{up}}
  = \Delta_{\mathrm{down}}
    \,
    \frac{p_{\mathrm{target}}}{1-p_{\mathrm{target}}}.
\]

After a fresh transmission,

\[
o \leftarrow
\begin{cases}
o\,10^{-\Delta_{\mathrm{down}}/10}, & \text{NACK},\\
o\,10^{\Delta_{\mathrm{up}}/10}, & \text{ACK and below maximum MCS},\\
o, & \text{otherwise}.
\end{cases}
\]

The multiplier is clamped to the equivalent of -6 to +6 dB. Reception produces
one outcome that is routed independently to HARQ and OLLA. OLLA applies fresh-
transmission feedback immediately after reception; scheduling for that slot has
already completed, so the update first affects the next scheduling decision.

The implementation lives in `aerial_sls.link_adaptation`, which composes the
inner-loop and outer-loop controllers once during downlink slot initialization.
`DownlinkSlotRuntime` owns that composed model. It supplies ILLA through each
`CellScheduleContext`, while the scheduler model itself remains a stateless policy
with no link-adaptation constructor dependency. The OLLA controller is stateless;
only its learned per-UE, per-MU-order offsets persist in link state.
