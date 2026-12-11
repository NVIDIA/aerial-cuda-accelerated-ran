# Native PyTorch UMa channels

`aerial_lls.channel.uma` implements a terrestrial UMa serving link beside the native
TDL/CDL primitives. Normal sampling and synthesis use PyTorch; they do not
import `gpu3gppchan`, CuPy, or a native channel library. The validation reference
is the **GPU** statistical model in `gpu3gppchan`.

## Sample and evaluate

```python
import torch
from aerial_lls.channel import UmaArray, UmaConfig, sample_uma, uma_frequency_response

config = UmaConfig(
    ue_xyz_m=(100.0, 0.0, 1.5),
    ue_array=UmaArray(polarization_deg=(0.0, 90.0)),
    outdoor=True,
    los=None,  # sample LOS/NLOS; True/False forces a condition
    velocity_mps=(3.0 / 3.6, 0.0, 0.0),
)
state = sample_uma(config, seed=101, device="cpu", dtype=torch.float64)
frequencies = torch.arange(-1638, 1638, dtype=torch.float64) * 30e3
h = uma_frequency_response(
    state,
    frequencies_hz=frequencies,
    times_seconds=[0.0, 0.00025, 0.0005],
    remove_large_scale_gain=True,
)
assert h.shape == (4, 2, 3276, 3)  # BS RX, UE TX, frequency, requested time
```

Use `device="cuda:0"` for CUDA. Seeds replay within a backend/precision without
altering global RNG state. CPU/CUDA and wheel/Torch samplers need not draw
identical channels from the same seed. Preserve `UmaRealization` for comparisons
using exactly the same channel. Synthesis draws no random numbers and leaves
the realization unchanged.

`uma_cir(state, times_seconds=...)` returns sorted integer `delay_samples` and
complex `coefficients[rx, tx, tap, time]`. Delays use `sample_rate_hz`; colliding
taps add coherently. CFR coordinates are signed frequency offsets from the
carrier in Hz, with no FFT energy normalization. Times are absolute seconds,
not slot indices. `uplink=False` returns UE-RX/BS-TX axes by transposing the
physical port matrix without conjugation.

Gain includes pathloss, shadow fading, element patterns, array response and
small-scale fading. `remove_large_scale_gain=True` removes only the common
amplitude multiplier `10**((-pathloss + SF)/20)`. It preserves antenna fields
and fading, without normalizing each realization to its measured power.
Experiments adding noise must state their own SNR and layer-power convention.

## Configuration and scope

Defaults are 3.5 GHz, 122.88 MHz sample rate and 4096 FFT. The BS has four ports
with two horizontal positions and +/-45-degree polarization; UE arrays have
one or two ports. The estimation campaign also supports canonical BS panels
with 4, 8, 16, 32, 64, 128 or 256 physical ports and canonical UE panels with
1, 2, 4, 8, 16 or 32 ports. Arbitrary layouts outside the canonical panels
retain the legacy four-BS-port/one-or-two-UE-port restriction. Shared-state
NLOS CIR/CFR tests exercise the canonical panels against the optional reference
wheel in both link directions; independent sampling-statistics qualification
remains separate. `UmaArray(m, n, polarization_deg, ...)` specifies physical
row/column/polarization order and spacing in wavelengths. Isotropic and sampled
directional patterns are supported; virtualization and arbitrary pattern tables
are outside this API.

Orientations are **(alpha, beta, gamma)** GCS rotations in degrees, beta zero
upright. They differ from the wheel's BS/UE configuration field order. Positions
are metres and horizontal velocity is Cartesian GCS metres/second (vz=0). Outdoor LOS/NLOS and
indoor O2I are supported at fixed geometry for terrestrial UE heights 1.5–22.5 m
and horizontal distances 10–5000 m. Indoor links use the O2I/NLOS branch.
Penetration loss defaults to selector zero; select a building-loss model
explicitly when needed. `parameter_version="rel19"` selects the current UMa
table; `"rel18"` selects older table values, rather than a release-wide
certification of all channel behaviors.

The sampler provides population LSP statistics for an individual fixed link.
It does not provide a spatially correlated map between different UE positions,
topology generation, trajectory-dependent LSP evolution, mobility wraparound,
ISAC, UMi or RMa. Repeated calls at new positions are independent drops, not
a spatially consistent trajectory. CFR evaluation does not propagate a
time-domain waveform or model ICI/CP overflow.

## Reference compatibility

`UmaLinkParameters` retains reference field names. **DS is nanoseconds**, matching
the reference's stored value; `delay_spread_seconds` converts it. The reference
source comment calling DS seconds is inconsistent with its implementation.
`UmaClusters.delays` and `delta_tau` are seconds. Angles are degrees, phases
radians, and powers/XPR linear.

Two source details are retained intentionally:

- LOS carrier-distance phase uses the reference's float32 wavelength,
  distance and phase rounding, including for complex128 output. Other native
  operations use the requested precision.
- GPU sampling prunes diffuse clusters and selects the strongest two before
  adding the LOS K-factor component. The current CPU sampler uses a different
  order. Native sampling targets the GPU wheel.

`realization_from_reference` in `aerial_lls.channel.uma.reference` converts exported
link/cluster/ray state into owned Torch tensors, selecting the correct sector's
phases. This conversion does not require an installed wheel. Shared-input
tests compare actual realization state, rather than assuming seed equivalence.

The optional `sample_uma_reference` in `aerial_lls.channel.uma.wheel` runs the GPU
wheel and returns owned state, CIR and full-FFT CFR. It queries explicit times;
the wheel's uniformly spaced 14 snapshots are not relabeled as symbol centers.
The validation wrapper requires UE azimuth aligned with velocity: velocity-only
queries hold geometry fixed but update that orientation in the wheel. Native
synthesis supports general rotations. CPU reference mode lacks full-FFT output
and is not this numerical oracle.

## Validation

Install the matching optional wheel and its declared dependencies in a
validation environment. Native UMa needs only aerial_lls's normal dependencies.
Inside the Aerial container, run:

```bash
python -m pytest tests/integration/channel/test_uma_contracts.py tests/unit/channel/uma/test_reference.py \
  tests/unit/channel/uma/test_sampling.py tests/unit/channel/uma/test_synthesis.py tests/integration/channel/test_uma_api.py -q
python -m pytest tests/integration/channel/test_uma_wheel.py -q
```

Wheel comparisons cover LOS/NLOS/O2I, both port counts/directions, nontrivial
orientation, propagation delay and CPU/CUDA float32/float64. Nondegenerate
synthesis limits are relative L2 <= 2e-4 and power difference <= 0.01 dB.
Missing optional dependencies/hardware cause skips, which do not qualify parity.

Independent-drop statistical checks are separate from shared-input synthesis.
Co-located reference UEs share spatial LSPs and must not be counted as independent
LSP samples. Qualification records seed ranges, sample counts, reference identity,
measured errors, distribution distances and acceptance limits.

Estimator-error sweeps and plots belong to the subsequent stacked
`chest_model` change; the channel API works independently.

## Independent-sampling qualification status

**Shared-input numerical tests pass; full independent-sampling parity is
not established.** The model must not yet be presented as a qualified replacement for
the reference sampler. The native implementation draws population Gaussian
LSPs; the reference samples finite, RMS-normalized spatial CRN grids.

The pinned reference is `gpu3gppchan` 0.1.6, source revision
`1e4fce14c5d9abdf0243a2f8a9987eba5a8d102f`, wheel SHA256
`c09ae7c305f1c8cbb0b1221f1f2ae64507041eb1da5553ca17de098a549aa2bb`.
Sampling qualification uses independent constructors at a fixed serving
geometry, with forced LOS/NLOS/O2I and an outdoor sampled-LOS mixture. It does
not qualify the indoor/outdoor geometry distribution or spatial consistency.

The qualification tool assigns disjoint reference initializer streams to
independent drops. Consecutive reference seeds are unsuitable: the pinned
reference initializes thread `t` from `baseSeed + 1000*t`, so seeds separated
by 1000 reuse shifted initializer seeds. The tool checks its seed schedule
against the reference's state budget and uint32 limits.

The final qualification used 16384 fresh LOS draws per backend and 4096 each
for NLOS, O2I and mixed outdoor conditions. It passed 91/92 feature checks,
all four joint checks and all distribution tests. The remaining failure is
LOS retained-cluster-power standard deviation: 6.69527e-5 versus 6.00242e-5,
a +11.543% difference against the frozen 10% limit. The SD-ratio confidence
interval is [0.92821, 1.34041]. No source-grounded formula defect was found;
these results do not establish the required variance parity. Neither sampler
parameters nor acceptance limits were fitted to these results.

To reproduce the corrected fixed-geometry qualification with the pinned wheel
installed, use a fresh output path (select available local GPU indices):

```bash
python tools/qualify_uma.py --drops 4096 --workers 4 \
  --device-ids 0 1 2 3 --seed-set heldout \
  --conditions los nlos o2i mixed --output /tmp/uma-qualification.json \
  --source-revision 1e4fce14c5d9abdf0243a2f8a9987eba5a8d102f \
  --wheel-sha256 c09ae7c305f1c8cbb0b1221f1f2ae64507041eb1da5553ca17de098a549aa2bb
```
