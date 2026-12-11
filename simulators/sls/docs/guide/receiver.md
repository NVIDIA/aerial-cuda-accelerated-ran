# Receiver

The receiver turns the scheduled, beamformed channel into post-combining SINR. The
simulator uses one batched MMSE interference-rejection combining (MMSE-IRC)
kernel for downlink and uplink reception. See the
[simulation guide](simulation.md#directional-output) for supported payload directions.
The receiver is not a runtime registry of simplified models.

## Interface

The receive path consumes the completed schedule, precoded channel, interference,
and thermal noise. It returns one linear-SINR sample per scheduled stream and
frequency sample. The [PHY abstraction](phy.md) consumes those samples; it does
not depend on the receiver algorithm.

![The receiver assembles scheduled channel batches and applies MMSE-IRC to produce per-stream SINR samples.](../img/receiver-pipeline.svg)

This boundary allows another receiver to replace MMSE-IRC if it preserves the
SINR tensor contract.

## Frequency mapping

For a baseline scheduler allocation, the receiver applies the precoder assigned
to each occupied physical PRB, shared by its 12 subcarriers. The scheduler's
[precoding resolution](scheduler.md#precoding-resolution) determines how many
adjacent PRBs reuse the same matrix.
Precoders are stored as PRB-indexed tensors within nominal-grid intersections.
For example, PRBs 8–39 occupy three intervals of 8, 16, and 8 PRBs, containing
32 precoder entries, which may repeat a shared matrix. All samples contribute to one decoding
decision per UE/process; frequency intervals do not create additional TBs.

Reception uses channel samples at the configured resolution. PRB and subcarrier
sampling retain their respective resolutions; PRBG sampling uses the same
channel sample across `rbs_per_prbg` physical PRBs. A nominal scheduler allocation
can therefore contain several channel samples: a 16-PRB allocation contains four
samples when `rbs_per_prbg=4`. When receiving a baseline scheduler allocation, interference from
explicitly modeled neighboring-cell transmissions contributes only on the PRBs
those transmissions occupy. Weak interferers use the existing aggregate approximation.

## MMSE-IRC model

For effective channel \(\mathbf H\) and interference-plus-noise covariance
\(\mathbf R\), the receiver forms

\[
\mathbf G = \mathbf H^{\mathsf H}\mathbf R^{-1}\mathbf H,
\qquad
\mathbf E = (\mathbf I + \mathbf G)^{-1}.
\]

The post-combining linear SINR of stream (i) is

\[
\gamma_i = \frac{1}{\operatorname{Re}(E_{ii})} - 1.
\]

The calculation includes the selected precoders, co-scheduled streams, inter-cell
interference, and thermal noise assembled for each scheduled allocation.

The downlink receiver forms and accumulates interference covariance in
`complex128`, including when channel tensors use `complex64`, to preserve the
noise floor under strong, concentrated interference. MMSE-IRC solves in
`complex128` when either the channel or covariance uses that dtype. When both
inputs use `complex64`, it also promotes covariance matrices with at most eight
receive ports for the solve; larger matrices retain single precision. Returned
SINR uses the channel's real precision.

## Batched reception

Scheduled allocations are packed into batches, evaluated over channel chunks, and
scattered back to UE state. Chunking changes peak memory, not the receiver equation:
each chunk is consumed before the next channel chunk is generated.

The receiver returns per-stream SINR samples. The [PHY abstraction](phy.md) applies
EESM and the selected MCS's BLER curve, then draws ACK/NACK. [HARQ](harq.md) may
combine those samples with earlier attempts before that final mapping.

The core kernel is `aerial_sls.receiver.mmse.mmse_irc`; directional receive paths
assemble its effective channels and covariance matrices.

## Configure receiver workers

```python
phy = sls.Phy()  # automatic receiver worker count
phy = sls.Phy(receiver_num_threads=1)  # force serial assembly
phy = sls.Phy(receiver_num_threads=2)  # lower-CPU parallel setting
```

Automatic mode uses three workers on free-threaded Python and remains serial on
a GIL-enabled build. This applies to per-UE matrix assembly in the CUDA
`prb`/`prbg` path; the batched MMSE solve is unchanged. Explicit counts are
capped at the eligible UE count. CSI feedback occasions remain serial so their
shared reports and random draws retain deterministic UE order.
