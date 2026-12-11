# Channel

## Interface

```python
channel = sls.Channel(backend="native", model="UMa")
```

| Setting | Choices |
|---|---|
| `backend` | `"auto"` (default), `"gpu3gpp"` (CUDA), or `"native"` |
| `model` | `"UMa"` (default) or `"UMi"` (gpu3gpp only) |

`Channel` selects the implementation. Every backend implements `ChannelModel`,
so the simulator only depends on two operations:

```python
drop: ChannelDrop = model.gen_drop(ue_placement, bs_position, generator=g)
H: Tensor = model.gen_slot(drop.states, islot)

for ue_ids, H_chunk in model.gen_slot_chunks(drop.states, islot):
    ...
```

`gen_drop()` creates the state that is constant over a trial. `gen_slot()` or
`gen_slot_chunks()` evaluates the slot-dependent frequency-domain channel

\[
\mathbf H_u[c,k]\in\mathbb C^{N_{\mathrm{rx}}\times N_{\mathrm{tx}}},
\]

for UE (u), cell (c), and subcarrier (k). Downstream blocks consume
\(\mathbf H\), not a concrete backend.

The channel translates network geometry into per-slot signal quality through
the 3GPP TR 38.901 12-step procedure.

| Phase | Steps | API boundary | Frequency |
|---|---:|---|---|
| Scene | 1 | `Scene` | Once per geometry |
| Drop | 2–9 | `gen_drop()` | Once per trial |
| Slot | 10–12 | `gen_slot()` or `gen_slot_chunks()` | Every slot |

## The 12-step procedure

![TR 38.901 Figure 7.5-1 — Channel coefficient generation procedure](../img/tr38901-fig751.svg)
*Figure 7.5-1 (3GPP TR 38.901): channel coefficient generation. The scene supplies step 1; steps 2–9 run once per drop and steps 10–12 run every slot.*

!!! note "Above the channel block"
    Serving-cell selection, geometry SINR, and strong-interferer ranking are SLS
    concerns. `aerial_sls.channel.model` computes them from the generated channel
    chunks and propagation loss after the backend-specific channel work.

`gen_slot_chunks` yields the slot's channel a UE chunk at a time, so peak channel
residency is one chunk rather than every UE at once. The native backend selects
chunks from available host RAM on CPU or free VRAM on GPU; gpu3gpp selects from
free VRAM. Smaller chunks trade processing overhead for lower memory use. Native
link state remains resident, and preflight still rejects a run if that state and
one UE's working buffers cannot fit.

Concatenated native chunks match dense `gen_slot` output within floating-point
precision; CUDA FFT rounding can vary with batch size. Both backends support
streamed attachment and CSI warm-up. On CPU with `coherence_slots=1`, native reuses
initial channels for warm-up when RAM comfortably covers the complete run plus
the cached channels;
the temporary cache is released before slot processing. Larger runs keep streaming.
Request `sim.gen_drop(keep_channel=True)` to retain every initial channel for inspection;
that explicitly requires enough memory for the dense result.

`ChannelDrop` carries:

| Field | Shape | Content |
|---|---|---|
| `H[ue]` | `(cells, frequencies, rx, tx)` complex | Retained frequency-domain channel; stored only with `keep_channel=True` |
| `prop_loss` | `(cells, UEs)` dB | Effective path loss and shadow fading |
| `states[ue][cell]` | Backend-specific | State used to regenerate a slot |

## Channel-quality distributions

After `gen_drop()`, use `sim.plot_snr_cdf()` or `sim.plot_sinr_cdf()` for an
initial geometry CDF, or `sim.plot_snr_hist()` / `sim.plot_sinr_hist()` for
UE counts per bin. Each method plots one stored metric in dB with one sample
per UE. Receiver SINR is computed after beamforming and combining.
See [Results & Plots](results.md#channel-distributions) for an example.

## Available models

| Scenario | Description | Backends |
|---|---|---|
| `UMa` | Urban Macro; 25 m BS and configurable ISD | native, gpu3gpp |
| `UMi` | Urban Micro / Street Canyon; 10 m BS | gpu3gpp |

Select a model in config:

```toml
[channel]
backend = "auto"      # "auto" (default) | "gpu3gpp" | "native"
model   = "UMa"      # any scenario key above
```

`auto` is the default. `gpu3gpp` needs CUDA and the `gpu3gppchan` package. `native` is
CPU-capable and supports UMa. `auto` prefers gpu3gpp and otherwise falls back to
native for UMa; UMi still requires gpu3gpp. Pin a backend for reproducible work.

Project installation includes `gpu3gppchan==0.1.7` and its CUDA support packages
on Linux and Windows. Its Linux wheels require glibc 2.34 or newer, so installing
aerial-sls on Linux does too. Windows wheels support x86_64. macOS skips these
dependencies, and `auto` selects native UMa there. GPU3GPP execution requires
a compatible CUDA 13 GPU and driver.

Native uses the TR 38.901 V19.2.0 UMa table by default (`release = 19` in
`[channel]`). Set `release = 18` to use the pre-Rel-19 table; this setting
applies only to native.

## Occupied frequencies

Subcarrier channels use a centred, zero-based FFT grid:
`f[k] = (k - size_fft / 2) * subcarrier_spacing_hz`. The scheduled physical
band contains `12 * max_rbs_scheduled` tones and starts at
`(size_fft - 12 * max_rbs_scheduled) // 2`; nominal RF bandwidth is not the
FFT sampling bandwidth. For 100 MHz at 30 kHz spacing, the 4096-bin FFT and
272 scheduled PRBs select bins **416–3679** (−48.96 to +48.93 MHz).

Attachment, CSI and reception use this occupied band, excluding guard bins.
PRB/PRBG samples represent the upper midpoint tone of each physical PRB/group;
GPU3GPP's coarse mode uses a different delay raster, so it approximates rather
than exactly subsamples the dense channel. The corrected frequency grid can
change seeded geometry metrics and throughput compared with older runs.

## Antenna mapping

`Scene` owns the panel configuration; the channel consumes it using the antenna
element patterns, arrays, and polarization from 3GPP TR 38.901 §5.

| Parameter | Symbol | Default |
|---|---|---|
| BS physical rows × cols × polarizations | — | 12 × 8 × 2 |
| TXRU rows × cols after sub-array partition (`scene.bs_subarray = (3, 1)`) | — | 4 × 8 |
| **Effective BS ports** | `numTx` | **64** |
| UE rows × cols × polarizations | — | 1 × 2 × 2 |
| **Effective UE ports** | `numRx` | **4** |
| BS antenna pattern | — | 38.901 |
| UE antenna pattern | — | omni |

At the default `scene.bs_subarray=(3, 1)`, three physical rows feed one
TXRU row. The 12 × 8 panel therefore becomes a 4 × 8 TXRU grid with 64
dual-polarized ports. `(1, 1)` disables partitioning. See [Scene](scene.md)
for configuration and validation.

Both backends number ports the same way: polarization fastest, then TXRU
column, then TXRU row. BS ports alternate +45° and −45° slants; UE ports
alternate 0° and 90°.

## See also

- [Simulation](simulation.md) — where `gen_drop` / `gen_slot` fit
- [Why this design vs the alternatives](../performance/alternatives.md) — scope and design rationale (incl. Sionna SYS)
- [API Reference → channel](../reference/channel.md) — `ChannelModel`, `ChannelDrop`, `Gpu3gppChannel`, backends
