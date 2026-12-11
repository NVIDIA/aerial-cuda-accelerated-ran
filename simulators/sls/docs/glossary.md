# Glossary

Short definitions of the radio and simulator terms used throughout the docs.
Each term has a stable heading that can be linked directly.

<nav class="glossary-jump" aria-label="Glossary letters">
  <a href="#a">A</a><a href="#b">B</a><a href="#c">C</a><a href="#d">D</a>
  <a href="#e">E</a><a href="#f">F</a><a href="#g">G</a><a href="#h">H</a>
  <a href="#i">I</a><a href="#k">K</a><a href="#l">L</a><a href="#m">M</a>
  <a href="#n">N</a><a href="#o">O</a><a href="#p">P</a><a href="#r">R</a>
  <a href="#s">S</a><a href="#t">T</a><a href="#u">U</a><a href="#z">Z</a>
</nav>

<span id="a"></span>

## ACK/NACK

Positive or negative acknowledgment of a transport block. An ACK confirms
successful decoding; a NACK requests HARQ retransmission.

## AWGN

*Additive White Gaussian Noise*: the reference noise model used to generate the
BLER curves consumed by PHY abstraction.

<span id="b"></span>

## Beamforming / precoding

Weighting signals across antenna ports to strengthen desired layers and control
interference. A precoder is the transmit-side matrix of those weights.

## BLER

*Block Error Rate*: the probability or observed fraction of transport blocks
that fail decoding.

## BS

*Base station*: the network-side radio. One physical site has three sector cells
in the default geometry.

<span id="c"></span>

## CDF

*Cumulative Distribution Function*: a plot showing the fraction of observations
at or below each value, used here for UE-throughput distributions.

## Cell, site, and sector

A site is one physical base-station location. A sector is one directional radio
coverage area. In this simulator each site contains three sector cells.

## CFR / CIR

*Channel Frequency Response* and *Channel Impulse Response*: frequency-domain
and time-domain representations of the radio channel.

## CQI

*Channel Quality Indicator*: a UE-reported description of downlink quality used
for MCS selection. The simulator represents it as a linear SINR value rather
than a quantized index.

## CSI

*Channel State Information*: the scheduler-facing description of channel
quality, rank, and beamforming information.

## CSI-RS

*Channel State Information Reference Signal*: a downlink reference signal the UE
measures to produce CQI, RI, and precoder feedback.

<span id="d"></span>

## DL / UL

*Downlink* carries data from the base station to a UE; *uplink* carries data from
a UE to the base station.

## Doppler

The channel phase evolution caused by motion. Higher UE speed generally makes
the channel change more quickly between slots.

<span id="e"></span>

## EESM

*Exponential Effective SINR Mapping*: the PHY-abstraction method that reduces
many SINR samples to one effective SINR used to predict BLER.

<span id="f"></span>

## FDD / TDD

*Frequency-Division Duplexing* separates downlink and uplink by frequency.
*Time-Division Duplexing* assigns wall-clock slots to `D`, `U`, or special `S`
operation on one frequency.

## Full-buffer / NFB

Full-buffer traffic keeps every UE ready to transmit. *Non-full-buffer* traffic
uses finite queues and bursty Poisson arrivals, so UEs can become idle.

<span id="g"></span>

## gNB

The 5G base station. The docs use gNB when describing 5G procedures and BS for
the simulator's general network-side radio.

<span id="h"></span>

## HARQ

*Hybrid Automatic Repeat reQuest*: a reliability protocol that retransmits
failed transport blocks and combines information across attempts.

## HARQ Chase / IR

Chase combining retransmits the same coded packet. *Incremental Redundancy* sends
new parity information and represents the combined attempts with a lower
effective code rate.

<span id="i"></span>

## ILLA / OLLA

*Inner-Loop Link Adaptation* maps predicted BLER to MCS. *Outer-Loop Link
Adaptation* adjusts the effective SINR using ACK/NACK history so realized BLER
tracks the target.

## ISD

*Inter-Site Distance*: the spacing between neighboring base-station sites.

<span id="k"></span>

## KPI

*Key Performance Indicator*: a reported metric such as cell throughput, UE
throughput percentile, scheduled layers, or resource utilization.

<span id="l"></span>

## Layer, rank, and stream

A layer is one independently precoded data stream. Rank is the number of layers
assigned to one UE or transmission. The docs use stream when discussing how those
layers are processed by the PHY.

## LOS / NLOS / O2I

*Line of Sight*, *Non-Line of Sight*, and *Outdoor to Indoor*: propagation
conditions selected by the channel model.

<span id="m"></span>

## MCS

*Modulation and Coding Scheme*: the modulation order and code rate used for a
transport block.

## MIMO, SU-MIMO, and MU-MIMO

*Multiple-Input Multiple-Output* uses several antenna ports. SU-MIMO assigns
spatial layers to one UE; MU-MIMO co-schedules layers belonging to several UEs.

## MMSE-IRC

*Minimum Mean Square Error – Interference Rejection Combining*: the receive
combiner that balances desired-signal gain against noise and interference.

<span id="n"></span>

## NFB

See [Full-buffer / NFB](#full-buffer-nfb).

<span id="o"></span>

## OLLA

See [ILLA / OLLA](#illa-olla).

<span id="p"></span>

## PF / SPFM

*Proportional Fair* scheduling divides an achievable-rate estimate by historical
throughput. *Sum Proportional-Fair Metric* is the combined PF score of a candidate
MU-MIMO group.

## PMI / RI

*Precoding Matrix Indicator* identifies a preferred transmit precoder. *Rank
Indicator* reports the number of supported spatial layers.

## PRB / PRBG

A *Physical Resource Block* spans 12 subcarriers over one slot. A *PRB Group* is
a bundle of PRBs treated as one scheduler allocation.

<span id="r"></span>

## RAT 0 / RAT 1

Resource-allocation Type 0 permits non-contiguous PRB-group allocation. Type 1
assigns a contiguous PRB range.

## RZF / ZF

*Regularized Zero Forcing* balances signal gain and inter-layer interference.
As regularization approaches zero, it approaches *Zero Forcing* when the channel
matrix is sufficiently well conditioned.

<span id="s"></span>

## SINR / SNR / SIR

*Signal-to-Interference-plus-Noise Ratio*, *Signal-to-Noise Ratio*, and
*Signal-to-Interference Ratio*. Unless marked `dB`, simulator SINR values are
linear power ratios.

## SLS

*System-Level Simulator*: a network-scale model of cells, UEs, interference,
scheduling, and link outcomes. It uses PHY abstraction instead of decoding every
radio bit.

## SRS

*Sounding Reference Signal*: an uplink reference signal from which the base
station estimates channel directions and singular values.

## SVD

*Singular Value Decomposition*: a matrix factorization used here to obtain
channel modes and their relative strengths.

<span id="t"></span>

## TBS / TB

*Transport Block Size* is the number of information bits in one transport block.
A TB is the unit acknowledged by HARQ.

## TXRU / UPA

A *Transceiver Unit* is an effective antenna port after sub-array mapping. A
*Uniform Planar Array* arranges antenna elements in rows and columns.

<span id="u"></span>

## UE

*User Equipment*: the simulated phone, modem, sensor, or other user-side radio.

## UMa / UMi

3GPP *Urban Macro* and *Urban Micro* propagation scenarios. The native backend
implements UMa; the gpu3gpp backend supports both.

<span id="z"></span>

## ZF

See [RZF / ZF](#rzf-zf).
