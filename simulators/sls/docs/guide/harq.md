# HARQ

Hybrid automatic repeat request (HARQ) preserves failed transport blocks and
combines later transmissions before the PHY abstraction evaluates them again. Each
UE has a set of HARQ processes; an ACK releases a process, while a NACK makes it
eligible for retransmission until `max_retx` is reached.

Before scheduling, HARQ prepares the current process state with retransmission
priority and locked transmission parameters. The scheduler reads that state and
decides where to allocate retransmissions without advancing the protocol. After
reception, HARQ combines the SINR samples and updates its processes. This keeps
scheduling and protocol state separate.

## Interface

`Harq` selects the public mode. At runtime, HARQ exposes prepared retransmission
state to the scheduler, accepts the completed allocation, and then consumes the
receiver outcome. Its output is either a released process after ACK or preserved
state plus combined SINR after NACK.

![A HARQ process is scheduled, released on ACK, combined and retried on NACK, or dropped at the retry limit.](../img/harq-state-machine.svg)

The scheduler decides *where* to transmit; the HARQ implementation owns *which
process state* survives between attempts.

Each process distinguishes its transport-block size (`coded_tbs`) from its
useful `payload_bits`. The transport-block size includes padding and counts
bits before FEC coding, rather than the encoded bits sent over the channel.
Only payload bits contribute to delivered throughput on ACK. Both sizes are
retained for retransmission and cleared when the process is released.

`HarqState` is the authoritative process record. It owns occupancy, the first
transmission slot, rank, MCS, both sizes, retry timing and counts, and combining
state. The downlink simulation commits the completed schedule before reception.
Later attempts must retain the original rank, MCS, and sizes; inconsistent
schedules are rejected before changing process state or allocation history.
The internal uplink path uses the same process fields but retains its existing
behavior of reserving a new process only after the first NACK.

When enabled, allocation history stores only the original allocation widths,
their frequency order, and partner references. Each reference identifies a UE,
process, first transmission slot, and original allocation index. Releasing a
process removes its history; references retained by other processes still
identify the old transport block. The baseline scheduler uses this metadata for
contiguous placement, partner reuse, and deferral, reading rank from the shared
process state.

The history owner derives storage keys from each record's identity. Lookup and
release also check the first transmission slot, preventing an old reference
from accessing or removing a newer transport block that reused the process.
An active record must be released before a new generation can replace it.

HARQ timestamps use the engine's zero-based slot index. The first transmission
slot, the receiver's `HarqStepInput.slot`, and each assigned retry date refer to
that same index; `EMPTY_SLOT` (`-1`) marks an unassigned date. Retransmission
delays are durations, and attempt counts are counters. For example, a transmission
in slot 0 with a four-slot FDD retry delay has its first retry date at slot 4.

## Retry timing

`Harq.min_delay_slots` sets the minimum interval between transmission attempts
for the same transport block, measured in wall-clock slots. It must be a positive
integer and defaults to four. A retry becomes eligible after this interval;
TDD downlink also requires a `D` slot. The model does not simulate detailed
NR ACK/NACK timing, K1 offsets or PUCCH resources.

## Chase combining

Chase combining retransmits the same coded packet. The model keeps the original MCS
and sums corresponding linear-SINR samples over \(K\) attempts:[^chase]

\[
\Gamma_{\mathrm{CC}}^{(K)}
  = \sum_{k=1}^{K} \Gamma^{(k)} .
\]

The accumulated samples then pass through EESM and the original MCS's BLER curve.
This captures the combining gain without simulating soft bits.

## Incremental redundancy

Incremental redundancy (IR) represents retransmissions that carry new parity. The
model concatenates the SINR samples from all attempts,

\[
\Gamma_{\mathrm{IR}}^{(K)}
  = \left[\Gamma^{(1)},\ldots,
           \Gamma^{(K)}\right],
\]

and reduces the effective spectral efficiency in proportion to the number of
attempts:

\[
\eta_{\mathrm{eff}}^{(K)} = \frac{Q_m R_m}{1024K} .
\]

Here \(Q_m\) and \(R_m\) are the modulation order and code-rate-table value of the
original MCS. The implementation selects the MCS-table row nearest
\(\eta_{\mathrm{eff}}^{(K)}\), then applies EESM to the concatenated samples. This is
a system-level IR abstraction, not bit-level rate matching or redundancy-version
generation. The distinction between Chase combining and IR follows the standard
HARQ comparison in Frenger, Parkvall, and Dahlman.[^harq-comparison]

## Constraints

- The rank is locked across attempts so corresponding layers remain compatible.
- Chase combining keeps the original MCS.
- IR approximates accumulated coding gain through effective rate and expanded SINR
  samples; it does not model LDPC buffers or individual redundancy versions.
- `max_retx` counts retransmissions after the initial transmission and is ignored
  when HARQ is off.

## Configure HARQ

```python
# No retransmissions (default).
harq = sls.Harq(mode="off")

# Same coded packet, linear-SINR accumulation.
harq = sls.Harq(mode="chase", max_retx=3)

# New parity, represented by a lower effective rate.
harq = sls.Harq(mode="ir", max_retx=3)

# Require at least eight wall-clock slots between attempts.
harq = sls.Harq(mode="chase", min_delay_slots=8)
```

Pass the chosen block to `Simulation`. See [PHY abstraction](phy.md) for the EESM
and transport-block BLER equations applied after combining.

[^chase]: D. Chase, “Code Combining—A Maximum-Likelihood Decoding Approach for Combining an Arbitrary Number of Noisy Packets,” *IEEE Transactions on Communications*, 33(5), 1985. [doi:10.1109/TCOM.1985.1096314](https://doi.org/10.1109/TCOM.1985.1096314).
[^harq-comparison]: P. Frenger, S. Parkvall, and E. Dahlman, “Performance Comparison of HARQ with Chase Combining and Incremental Redundancy for HSDPA,” *IEEE VTC 2001 Fall*, 2001. [doi:10.1109/VTC.2001.956516](https://doi.org/10.1109/VTC.2001.956516).
