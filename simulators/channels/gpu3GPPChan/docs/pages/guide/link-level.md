# Link-Level

Tapped Delay Line (TDL) and Clustered Delay Line (CDL) generate time-varying link-level channels from standardized profiles. Both models support multiple cells and UEs, generating a channel for each configured cell and UE pair. The native link-level implementations execute on the GPU.

| Model | Representation | Configuration examples | Example target |
| --- | --- | --- | --- |
| TDL | Delay taps with a power-delay profile | Profile, delay spread, Doppler, antenna counts | `tdl_chan_ex` |
| CDL | Clusters and rays with antenna-array geometry | Profile, delay spread, Doppler, BS/UE arrays | `cdl_chan_ex` |

The component's TDL and CDL examples accept command-line settings. Run the binaries with `-h` for the supported choices in the build in use. The full TDL and CDL models support profiles A through E. Profiles D and E include a line-of-sight (LOS) component.

TDL supports the full TR 38.901 power-delay profiles and simplified TS 38.141 profiles. The high-level Python API and `LinkLevelConfig` default to the full profiles. The direct native TDL configuration defaults to the simplified profiles.

The simplified TDL selection provides A10, A30, B100, C300, D10, and D30. A uses A10 for a 10 ns delay spread and A30 otherwise. B and C use fixed 100 ns and 300 ns spreads. D accepts 10 ns or 30 ns and requires 1, 2, 4, or 8 antennas at each end. The TS 38.141 conformance profiles used here do not define a simplified TDL-E profile. Full TDL-E is defined in TR 38.901, Table 7.7.2-5, and is supported. See the [specification references](/capabilities). The direct native TDL configuration defaults to simplified profiles, so set `useSimplifiedPdp` to `false` for full TDL-E (Python: `use_simplified_pdp=False`).

### LOS K-factor

For full TDL-D/E and CDL-D/E, an optional K-factor sets the ratio of LOS power to the total diffuse power in dB. Use `kFactorDb` in native TDL/CDL configurations or `k_factor_db` in Python and link-level configuration. Omit it to use the tabulated powers. Overrides must be finite and within [-100, 100] dB. Profiles A–C and simplified TDL reject this option.

This whole-channel ratio differs from the first-tap K-factor. The unmodified full profiles have whole-channel ratios of approximately 8.98 dB for D and 9.27 dB for E. The model rescales powers and adjusts delays to preserve the requested RMS delay spread. Large positive K-factors can increase the required delay-buffer size.

Simplified TDL-D uses the prescribed LOS antenna matrix for the downlink. For uplink, TX/RX swapping applies its transpose without conjugation. Check this convention for uplink conformance tests.

Optional fractional delays preserve continuous path delays. CFR generation uses those delays directly. Time-domain processing uses a 33-point Lanczos interpolator with zero padding, which approximates the ideal delay near signal boundaries and Nyquist. Frequency-domain processing does not model ICI or ISI.

The Python high-level interface uses `TdlChannelConfig` or `CdlChannelConfig` with `FadingChannel`. Lower-level interfaces expose `TdlChan` and `CdlChan`. The combined fading path and OFDM/noise helpers are described in [signal processing](/user-guide/signal-processing). TDL/CDL verification in the current regression harness compares selected configurations with independent NumPy references. See [TDL/CDL verification](/calibration/tdl-cdl).
