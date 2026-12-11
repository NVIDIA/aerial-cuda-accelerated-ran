---
title: Quickstart
description: Run a small TDL channel with C++, Python or MATLAB / Octave.
---

Use gpu3GPPChan to generate a channel for a link or a network topology. The
application supplies transmitted samples or consumes CIR/CFR outputs. Receiver
processing, scheduling and sensing detection belong to the application.

## 1. Choose an interface

| Interface | Install | First tutorial |
| --- | --- | --- |
| C++ / CUDA | Build the library and examples in the Aerial container. | [C++: UMa, TDL and CDL](/tutorials/cpp) |
| Python | Install a compatible wheel or build from source. | [Python: UMa, TDL and CDL](/tutorials/python) |
| MATLAB / Octave | Build MEX wrappers with the runtime and development tools. | [MATLAB / Octave: UMa, TDL and CDL](/tutorials/matlab) |

[Installation](/installation) provides selectable instructions for each method.
Check [Capabilities](/capabilities) before choosing a model or output mode.

## 2. Run a small channel

Choose a language below after completing its [installation](/installation).
All three examples use full TDL-A with a 30 ns delay spread, one cell, one UE,
and one BS/UE antenna. The native example processes time-domain samples. The
Python wrapper processes frequency-domain samples. The MEX gateway generates
the CIR for an application to consume.

<Tabs>
<Tab title="C++">

Inside the Aerial container, build and run the native TDL example:

```bash
cd /opt/nvidia/cuBB/simulators/channels/gpu3GPPChan
bash tooling/build.sh --cuda-archs native
BUILD_DIR="${GPU3GPPCHAN_STANDALONE_BUILD_DIR:-build.$(uname -m)}"
"$BUILD_DIR/examples/tdl_chan/tdl_chan_ex" -a -P A -S 30 -c 1 -u 1 -t 1 1 -n 1 -m 0 -l 4096
```

The example generates Gaussian transmit samples with unit expected complex
power, applies the TDL channel, and prints configuration and timing summaries.
Near the end, `TDL channel test done:` is followed by timings for one iteration.
A successful run exits with code 0. The timing values depend on the hardware.

For more models and diagnostic outputs, continue to the
[C++ tutorials](/tutorials/cpp).

</Tab>
<Tab title="Python">

Activate the environment selected during [Python installation](/installation#python),
then run the following Python block:

```python
import cupy as cp
from gpu3gppchan import FadingChannel, TdlChannelConfig

config = TdlChannelConfig(
    delay_profile="A", delay_spread=30.0,
    n_bs_ant=1, n_ue_ant=1, use_simplified_pdp=False,
)
channel = FadingChannel(channel_config=config)
rng = cp.random.RandomState(0)
shape = (1, 1, 1, 14, 3276)
x = rng.standard_normal(shape, dtype=cp.float32)
y = rng.standard_normal(shape, dtype=cp.float32)
tx = ((x + 1j * y) / cp.sqrt(cp.float32(2.0))).astype(cp.complex64)
rx = channel.run(freq_in=tx, tti_idx=0, snr_db=20.0)
assert rx.shape == shape
assert bool(cp.all(cp.isfinite(rx)))
print(rx.shape)
print(bool(cp.all(cp.isfinite(rx))))
```

The input is `(x + 1j*y) / sqrt(2)`, where `x` and `y` are independent
standard-normal arrays. Thus `E[abs(tx)**2] = 1`, matching the AWGN helper's
unit-power convention. A finite array's measured power fluctuates around one.
The fixed seed controls the generated input samples.

Expected output:

```text
(1, 1, 1, 14, 3276)
True
```

Continue to the [Python tutorials](/tutorials/python) for UMa, TDL and CDL.

</Tab>
<Tab title="MATLAB / Octave">

Build the MEX gateways and configure the library paths as described in
[Installation](/installation#matlab-and-octave). From the component root in a
MATLAB or Octave session, run:

```matlab
buildDir = getenv('GPU3GPPCHAN_STANDALONE_BUILD_DIR');
assert(~isempty(buildDir), 'Set GPU3GPPCHAN_STANDALONE_BUILD_DIR before launching the runtime.');
addpath(fullfile(buildDir, 'matlab'));
h = mex_tdl_chan('create', 1, 1, 1, 1, 'A', 30, 5, 30e3, 0);
try
    [cir, info] = mex_tdl_chan('run', h, 0.0);
    assert(numel(cir) == info.cirSize && all(isfinite(cir(:))));
    fprintf('CIR samples: %d\n', numel(cir));
    fprintf('Finite CIR: %d\n', all(isfinite(cir(:))));
catch err
    mex_tdl_chan('destroy', h);
    rethrow(err);
end
mex_tdl_chan('destroy', h);
```

Expected output, excluding gateway status messages:

```text
CIR samples: 15
Finite CIR: 1
```

The CIR uses logical dimensions `[tap, bs_ant, ue_ant, batch, link]`.
This gateway returns channel coefficients. It does not accept transmit samples.
See the [MATLAB / Octave tutorials](/tutorials/matlab) for all three models.

</Tab>
</Tabs>

The C++, Python and Octave examples were verified locally. MATLAB runtime
execution was unavailable. These execution checks do not establish reference agreement. Use
[Calibration](/calibration/methodology) for numerical and distribution comparisons.

## 3. Continue with a tutorial

Each language tutorial covers UMa, TDL and CDL with complete commands and
expected output.

### Expected outputs

| Tutorial | What it runs | Expected output |
| --- | --- | --- |
| [C++](/tutorials/cpp) | UMa, full TDL-A and full CDL-A | UMa TTIs 0–9 completed. TDL/CDL completion and one-iteration timing summaries. Exit 0 |
| [Python](/tutorials/python) | UMa snapshots. Signals through TDL-A and CDL-A | One finite-path-loss UMa link. TDL/CDL shape `(1, 1, 1, 14, 3276)` and finite samples |
| [MATLAB / Octave](/tutorials/matlab) | UMa, full TDL-A and full CDL-A MEX gateways | UMa: 3 cells, 20 UEs, 60 links. TDL/CDL: one link with four BS/UE antennas. Finite CIRs |

The MATLAB/Octave tutorial was verified with Octave. MATLAB runtime verification
is separate. For the complete native executable catalogue, see
[Example Programs](/tutorials/cpp#example-programs).

### Further checks

- Use [Calibration](/calibration/methodology) to compare UMa and ISAC distributions with reference curves.
- Use [Performance](/performance/results) to inspect runtime and memory scaling and reproduce the measurements.
- Use [API Reference](/api-reference/cpp) to integrate the model into an application.

The [Test Suite](/user-guide/testing/test-suite) and
[reference validation results](/performance/results#reference-results) describe
broader regression coverage.
