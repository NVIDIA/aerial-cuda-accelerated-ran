# PHY abstraction

Aerial-SLS uses PHY abstraction to predict transport-block decoding success
from the selected MCS, resource allocation, transmission rank, and post-equalizer
SINRs. It replaces explicit link-level processing with a calibrated statistical
model based on allocation-specific BLER curves measured using **NVIDIA cuPHY**.

## PHY configuration

`sls.Phy()` controls the link budget, receiver options, and abstraction:

```python
import aerial_sls as sls

phy = sls.Phy(bandwidth_mhz=20, subcarrier_spacing_khz=30)
sim = sls.Simulation(scene=sls.Scene(), phy=phy)
```

<div class="phy-config-table" markdown="1">

| Option | Default | Meaning |
| --- | --- | --- |
| `bandwidth_mhz` | `100` | FR1 bandwidth in MHz, subject to subcarrier spacing. |
| `subcarrier_spacing_khz` | `30` | `15` or `30` kHz; also sets the slot duration. |
| `tx_power_dbm` | `44.0` | Total conducted cell power in dBm, across all ports and usable carrier tones, before antenna gain. |
| `abstraction_method` | `2` | EESM; other method values are unsupported. |
| `ce_error_model` | `False` | Include the receiver's channel-estimation-error model. |
| `sinr_gap_cqi_db` | `0.5` | Offset for CQI calculation, not an AWGN-curve shift. |
| `select_strong_interferers` | `False` | Restrict receiver interference to selected strong cells. |
| `receiver_num_threads` | `0` | Automatic worker count; `1` forces serial assembly. |

</div>

See the [public API](../reference/public.md#phy) for field definitions and
[Parameters](../parameters.md) for the CLI defaults. Antenna geometry belongs to
[Scene](scene.md), rank/feedback to [CSI](feedback.md), allocation width to
[Scheduler](scheduler.md), and retransmission mode to [HARQ](harq.md).
The modulation/MCS table below is fixed, not a `sls.Phy()` option.

## Downlink power and noise convention

`tx_power_dbm` is the total conducted downlink cell power across all transmit
ports, before antenna gain. It is spread uniformly over the usable carrier:

```text
P_subcarrier_mW = 10**(tx_power_dbm / 10) / (12 * max_rbs_allowed)
```

Unused resources are silent; their power is not redistributed. The per-tone
budget is independent of FFT length, channel sampling density and active UE count.

Transmit precoders share unit total power across ports and co-scheduled layers.
The receiver and CSI apply the per-tone budget without another port-count
division; antenna, propagation, beamforming and combining gains are preserved.

Geometry SNR/SINR assume isotropic transmission with covariance
`P_subcarrier_mW / num_tx * I`, so they differ from scheduled receiver SINR.
Thermal noise is measured in mW per physical subcarrier:
`10**((-174 + 10*log10(subcarrier_spacing_hz) + noise_figure_db) / 10)`.

## Interface

The scheduler and receiver use the same model to predict transport-block BLER
from linear SINR samples, MCS, rank, and allocation width. Reception then samples
ACK/NACK from that probability; HARQ owns the retransmission state.

Downlink and uplink reception reject nonfinite BLER or values outside `[0, 1]`
before drawing or recording the affected transmission's ACK/NACK. Batched
downlink reception validates every BLER in the batch before drawing any outcomes.

![The PHY abstraction maps frequency-selective SINR and MCS to BLER, then reception draws ACK or NACK.](../img/phy-abstraction.svg)

## Effective SINR and beta tables

For MCS \(m\), exponential effective-SINR mapping (EESM) compresses \(N\)
linear SINR samples \(\gamma_n\) to one value:[^nr-model]
The samples span receiver resources and spatial layers, following the MIMO
error-model approach of Bojović and Lagén.[^mimo]

\[
\gamma_{\mathrm{eff},m}
  = -\beta_m \ln\!\left(
      \frac{1}{N}\sum_{n=1}^{N}
      \exp\!\left(-\frac{\gamma_n}{\beta_m}\right)
    \right).
\]

The calibration parameter \(\beta_m\) depends on MCS. The packaged tables live
under `src/aerial_sls/phy/tables/`; each beta table contains 28 linear values.

<div class="phy-resource-table" markdown="1">

| File | Indexed by | Contents and use |
| --- | --- | --- |
| `awgn_curves.json` | MCS table, MCS, layers, base graph, code-block size | SNR in dB, decode failures, and trial counts |
| `beta_tdl_a.json` | MCS table, MCS | TDL-A betas; default and non-UMa scenarios |
| `beta_uma.json` | MCS table, MCS | UMa betas; all UMa deployments |

</div>

The UMa betas were calibrated at **500 m ISD and 6° mechanical BS panel
downtilt from the horizon**. They are used regardless of the deployment's ISD
or downtilt, rather than selecting a condition-specific table.

## NVIDIA cuPHY abstraction model

The AWGN tables were computed by running NVIDIA cuPHY's PUSCH link-level chain
at multiple SNRs for the measured MCS, layer-count, base-graph, and code-block-size
configurations, recording decode failures and trial counts. Separate TDL-A and
UMa runs supplied the per-MCS EESM beta calibration. These are precomputed
measurements: Aerial-SLS does not run cuPHY during system-level simulation.

!!! warning "PDSCH uses PUSCH measurements"
    The same curves are used for downlink PDSCH as a PUSCH surrogate; they were
    not measured or independently validated with a PDSCH link-level chain.

### MCS table and indexing

Aerial-SLS uses **3GPP TS 38.214 V17.2.0 (Release 17), Table 5.1.3.1-2,
"MCS index table 2 for PDSCH"**, the 256-QAM table.[^mcs-tbs]
\(Q_m\) is bits per modulation symbol: 2 = QPSK, 4 = 16-QAM, 6 = 64-QAM,
8 = 256-QAM. Divide the rate column by 1024 to obtain \(R\); SE is the
standard's rounded spectral efficiency in bits per resource element.

<div class="phy-mcs-table" markdown="1">

| MCS | \(Q_m\) | \(1024R\) | SE | MCS | \(Q_m\) | \(1024R\) | SE |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | 2 | 120 | 0.2344 | 14 | 6 | 616 | 3.6094 |
| 1 | 2 | 193 | 0.3770 | 15 | 6 | 666 | 3.9023 |
| 2 | 2 | 308 | 0.6016 | 16 | 6 | 719 | 4.2129 |
| 3 | 2 | 449 | 0.8770 | 17 | 6 | 772 | 4.5234 |
| 4 | 2 | 602 | 1.1758 | 18 | 6 | 822 | 4.8164 |
| 5 | 4 | 378 | 1.4766 | 19 | 6 | 873 | 5.1152 |
| 6 | 4 | 434 | 1.6953 | 20 | 8 | 682.5 | 5.3320 |
| 7 | 4 | 490 | 1.9141 | 21 | 8 | 711 | 5.5547 |
| 8 | 4 | 553 | 2.1602 | 22 | 8 | 754 | 5.8906 |
| 9 | 4 | 616 | 2.4063 | 23 | 8 | 797 | 6.2266 |
| 10 | 4 | 658 | 2.5703 | 24 | 8 | 841 | 6.5703 |
| 11 | 6 | 466 | 2.7305 | 25 | 8 | 885 | 6.9141 |
| 12 | 6 | 517 | 3.0293 | 26 | 8 | 916.5 | 7.1602 |
| 13 | 6 | 567 | 3.3223 | 27 | 8 | 948 | 7.4063 |

</div>

Scheduling, curve keys, and beta keys use standard MCS indices **0–27**;
**-1 means no MCS selection**. Reserved indices 28–31 and other MCS tables
are not selectable.

### Transport-block and code-block sizing

For each candidate, the information-bit budget is

\[
N_{\mathrm{info}} = N_{\mathrm{PRB}}\,N_{\mathrm{RE,PRB}}\,v\,Q_m\,R,
\]

where \(v\) is the layer count, \(Q_m\) the modulation order, and \(R\) the
target coding rate. Aerial-SLS currently uses 142 data resource elements per
PRB; this is a simulator assumption, not a value inferred from arbitrary DMRS
or symbol allocations.

The TS 38.214 section 5.1.3.2 quantization maps \(N_{\mathrm{info}}\) to transport
block size \(A\), in bits.[^mcs-tbs] LDPC segmentation then adds a transport-block
CRC: \(B=A+L_{\mathrm{TB}}\), with 16 CRC bits for \(A\le3824\), otherwise 24.
The selected base graph sets \(K_{\mathrm{cb}}=8448\) for BG1 or 3840 for BG2.
The number of code blocks is[^ldpc]

\[
C=\begin{cases}
1, & B\le K_{\mathrm{cb}},\\
\left\lceil B/(K_{\mathrm{cb}}-24)\right\rceil, & B>K_{\mathrm{cb}}.
\end{cases}
\]

Multiple code blocks each receive a 24-bit code-block CRC. The curve key uses
the segmented code-block size before LDPC filler bits, not the larger lifted
block size. The full sizing and lifting calculation is implemented in
`phy/segmentation.py`.

### Code-block curve selection

The measured AWGN curve key is:

```text
(mcs_table, zero_based_mcs, layers, base_graph, segmented_code_block_size)
```

The packaged artifact covers all MCS Table 2 scheduling cases for 1–273 PRBs
and ranks 1–2: 15,288 cases map to 4,807 unique runtime keys. It stores 6,899
measured curves in total, including validation records that are not selected at
runtime.
This includes 558 layer-3 and 553 layer-4 records retained for future SU-MIMO
support, not activated by the current rank-1/2 runtime index. Their presence
does not imply complete higher-rank scheduling coverage.

The artifact stores error and trial counts rather than rounded BLER arrays.
Measured SNR points are spaced 0.1 dB apart; runtime interpolation evaluates
SINR values between these points.
When PHY parameters first initialize the cuPHY curve bank, `awgn_curves.py`
reconstructs each selected curve in two steps: **Jeffreys estimation** converts
counts at each measured SNR into a probability, then **count-weighted PAVA**
removes upward bumps across the SNR sequence. These steps address finite-sample
uncertainty and the expectation that a fixed transmission configuration's BLER
should not increase as SNR increases.

??? note "Jeffreys estimate: convert counts to probabilities"
    At each measured SNR, \(e\) decode failures in \(n\) trials give

    \[
    \widehat p_{\mathrm{CB}}=\frac{e+1/2}{n+1}.
    \]

    This Jeffreys-prior posterior mean adds half a failure and half a success,
    avoiding probabilities of exactly zero or one and keeping logit interpolation
    finite. For example, zero failures in 1,000 trials gives approximately
    **0.0005**, not zero. It is a point estimate, not a confidence bound.

??? tip "Count-weighted PAVA: enforce decreasing BLER across SNR"
    The **pool-adjacent-violators algorithm (PAVA)** pools adjacent estimates
    wherever BLER increases with SNR, using trial counts as weights, until the
    curve is non-increasing. Already monotone curves are unchanged.

    For example, estimates **0.20** and **0.30** with **1,000** and **3,000** trials
    are both replaced by \((1000\times0.20+3000\times0.30)/4000=0.275\).
    This removes sampling-induced bumps; it does not establish accuracy against
    independent measurements.

With \(k\) denoting the selected five-field key, the runtime code-block error
probability is

\[
p_{\mathrm{CB}}=f_k\!\left(10\log_{10}\gamma_{\mathrm{eff},m}\right).
\]

`eesm.py` evaluates \(f_k\) using logit-BLER interpolation. SINR below measured
support returns BLER 1; SINR above support holds the final reconstructed
high-SNR endpoint rather than extrapolating.
The curve bank and `(MCS, rank, PRB count)` index are prepared once per
device/dtype cache; slots use tensor lookup rather than JSON searches.

Normal scheduling within the supported envelope resolves exactly. If a future
or modified configuration derives an absent key, the runtime emits a
`RuntimeWarning` and searches only within the same table, MCS, layer count, and
base graph. It chooses the largest lower CBS when available, otherwise the
nearest CBS with ties toward the lower value. `resolve_curve_key` exposes the
selected key and CBS gap. This fallback is an operational safeguard, not a
provider claim of equivalent accuracy.

## Transport-block BLER

For \(C\) code blocks, any code-block failure fails the transport block. Under
the abstraction's independent-error assumption,

\[
p_{\mathrm{TB}}=1-\prod_{c=1}^{C}(1-p_{\mathrm{CB},c}).
\]

Aerial-SLS uses the same selected code-block probability for every block in the
transport block, so the implemented composition follows the NR abstraction
model's equal-code-block approximation:[^nr-model]

\[
p_{\mathrm{TB}} = 1 - (1-p_{\mathrm{CB}})^C.
\]

This is a statistical approximation, not a measurement of correlations among
decoder failures. For example, \(p_{\mathrm{CB}}=0.01\) and \(C=10\) give
\(p_{\mathrm{TB}}\approx0.0956\), not 0.01.

A uniform draw \(u\sim\mathcal U(0,1)\) produces
NACK when \(u<p_{\mathrm{TB}}\) and ACK otherwise. Fixed simulation seeds make
these draws reproducible.

## HARQ

??? note "HARQ combining and effective-rate curve selection"
    Both modes use the same curve bank after SINR combining:[^nr-model]

    - **Chase:** sum corresponding linear SINRs and retain the original MCS.
    - **IR:** concatenate attempt SINRs and select an effective MCS at a lower
      rate, using the equal-coded-length approximation \(R_{\mathrm{eff}}=R/K\)
      for \(K\) total attempts.

    The effective MCS selects the beta and curve; the original transport-block
    identity and scheduled MCS remain unchanged. Layer count, base graph, and
    segmented code-block size also enter curve lookup. This is a statistical
    approximation, not bit-level rate matching. See [HARQ](harq.md) for the
    combining equations, effective-MCS selection, and process constraints.

## Comparisons

??? example "Optional comparison with ns-3/5G-LENA"
    The official 5G-LENA MCS Table 2 data provide an independent implementation
    cross-check, but they are not currently a selectable Aerial-SLS model. The
    comparison below uses 5G-LENA's `nr-eesm-t2.cc` implementation.

    **Beta comparison**

    | Compared with the official 5G-LENA beta vector | Median per-MCS relative difference | MCS values differing by more than 20% |
    | --- | ---: | ---: |
    | NVIDIA cuPHY TDL-A | 9.3% | 6/28 |

    **AWGN curve comparison**

    5G-LENA keys curves by LDPC base graph, MCS, and lifted block size \(K\), while
    cuPHY keys the segmented size \(K'\) and layer count. The comparison aligned
    TBS and segmentation across all 15,288 supported scheduling cases, then
    applied 5G-LENA's lower-CBS selection.

    - Every case reached a populated 5G-LENA BG/MCS family.
    - Only 12/15,288 cases had an exact 5G-LENA lifted-size curve; 15,276 used
      5G-LENA's normal lower-CBS substitution.
    - At the interpolated 10% code-BLER crossing, cuPHY was lower by a median
      1.78 dB; the 90th-percentile absolute difference was 2.78 dB.

    These results are cross-checks, not an accuracy ranking: the receivers, SINR
    conventions, channel direction, and calibration campaigns differ. No common
    held-out decoded-BLER traces were supplied; establishing which model is more
    accurate requires independent link-level ground truth. Identical simulator
    traces can compare predictions, but cannot by themselves establish accuracy.

[^nr-model]: S. Lagén et al., “New Radio Physical Layer Abstraction for System-Level Simulations of 5G Networks,” 2021 revision, sections II–III, equations 1–6. [arXiv:2001.10309v2](https://arxiv.org/abs/2001.10309v2).

[^mimo]: B. Bojović and S. Lagén, “MIMO in network simulators: Design, implementation and evaluation of single-user MIMO in ns-3 5G-LENA,” 2024 preprint, sections 2.1 and 3.5. [arXiv:2404.17472](https://arxiv.org/abs/2404.17472).

[^mcs-tbs]: 3GPP TS 38.214, section 5.1.3.1, Table 5.1.3.1-2, "MCS index table 2 for PDSCH" (printed page 34), and section 5.1.3.2, “Transport block size determination.” [ETSI TS 138 214 V17.2.0](https://www.etsi.org/deliver/etsi_ts/138200_138299/138214/17.02.00_60/ts_138214v170200p.pdf#page=35).

[^ldpc]: 3GPP TS 38.212, sections 5.2.2, 6.2.1–6.2.3 (UL-SCH) and 7.2.1–7.2.3 (DL-SCH), transport-block CRC, base-graph selection, and code-block segmentation. [ETSI TS 138 212 V17.2.0](https://www.etsi.org/deliver/etsi_ts/138200_138299/138212/17.02.00_60/ts_138212v170200p.pdf).
