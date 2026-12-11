# Python tutorials

Run TDL, CDL and UMa through the Python interfaces. Install `gpu3gppchan` and
compatible CuPy as described in [Installation](/installation#python). Run the
blocks with that Python environment on a supported NVIDIA GPU. Each model
block can be executed independently.

## Setup

Inside the Aerial container, select the environment where the package and
CuPy are installed. For an existing source-checkout environment, activate the
component environment first, or the SDK environment if the component has none:

```bash
cd /opt/nvidia/cuBB/simulators/channels/gpu3GPPChan
if [ -f python/.venv/bin/activate ]; then
    source python/.venv/bin/activate
elif [ -f /opt/nvidia/cuBB/.venv/bin/activate ]; then
    source /opt/nvidia/cuBB/.venv/bin/activate
fi
python3 -c 'import gpu3gppchan; import cupy; print("Python dependencies loaded")'
```

Expected output: `Python dependencies loaded`. If either import fails, complete
[Python installation](/installation#python) in the selected environment first.
The blocks below can be pasted into a `python3` session or saved as Python
scripts and run with `python3 script.py`.

<Tabs>
<Tab title="TDL">

## TDL

Send frequency-domain samples through full TDL-A with 30 ns delay spread,
one cell, one UE and one transmit/receive antenna:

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
assert rx.shape == (1, 1, 1, 14, 3276)
assert bool(cp.all(cp.isfinite(rx)))
print("TDL shape:", rx.shape)
print("Finite samples:", bool(cp.all(cp.isfinite(rx))))
```

Expected output:

```text
TDL shape: (1, 1, 1, 14, 3276)
Finite samples: True
```

</Tab>
<Tab title="CDL">

## CDL

Send frequency-domain samples through full CDL-A. The explicit array dimensions
select one BS and one UE element so the output shape matches the TDL example:

```python
import cupy as cp
from gpu3gppchan import FadingChannel, CdlChannelConfig

config = CdlChannelConfig(
    delay_profile="A", delay_spread=30.0,
    bs_ant_size=(1, 1, 1, 1, 1), ue_ant_size=(1, 1, 1, 1, 1),
)
channel = FadingChannel(channel_config=config)
rng = cp.random.RandomState(0)
shape = (1, 1, 1, 14, 3276)
x = rng.standard_normal(shape, dtype=cp.float32)
y = rng.standard_normal(shape, dtype=cp.float32)
tx = ((x + 1j * y) / cp.sqrt(cp.float32(2.0))).astype(cp.complex64)
rx = channel.run(freq_in=tx, tti_idx=0, snr_db=20.0)
assert rx.shape == (1, 1, 1, 14, 3276)
assert bool(cp.all(cp.isfinite(rx)))
print("CDL shape:", rx.shape)
print("Finite samples:", bool(cp.all(cp.isfinite(rx))))
```

Expected output:

```text
CDL shape: (1, 1, 1, 14, 3276)
Finite samples: True
```

The input samples use independent standard-normal real and imaginary parts,
scaled by `1/sqrt(2)`. Their expected complex power is one. Finite sample
averages fluctuate around one. The fixed input seed makes the example
reproducible within the selected environment.

</Tab>
<Tab title="UMa">

## UMa

Create a system-level urban macro channel with one site, one sector and one UE.
The wrapper manages the native model and stream. Retrieve copied propagation
snapshots to inspect the generated link:

```python
import numpy as np
from gpu3gppchan import (
    SimConfig, SystemLevelConfig, LinkLevelConfig, ExternalConfig,
    Scenario, StatisticalChannel,
)

sim = SimConfig(center_freq_hz=3.5e9, bandwidth_hz=100e6, run_mode=0)
sim.internal_memory_mode = 1
system = SystemLevelConfig(scenario=Scenario.UMa, n_site=1, n_sector_per_site=1, n_ut=1)
channel = StatisticalChannel(
    sim_config=sim,
    system_level_config=system,
    link_level_config=LinkLevelConfig(),
    external_config=ExternalConfig(),
    rand_seed=0,
)
channel.run(ref_time=0.0, active_cell=[0], active_ut=[[0]])
links = channel.get_link_params_host()
assert len(links) == 1
assert all(np.isfinite(link.pathloss) for link in links)
print("UMa links:", len(links))
print("Finite path loss:", all(np.isfinite(link.pathloss) for link in links))
```

Expected output, excluding native initialization messages:

```text
UMa links: 1
Finite path loss: True
```

`link_level_config` is accepted by the wrapper but does not configure this
system-level channel. This example inspects propagation snapshots. Use the
[system-level API](/api-reference/python/wrappers#statisticalchannel) for CIR/CFR
output buffers and their layouts.

</Tab>
</Tabs>

## Verification

The environment-selection and import steps, followed by all three model blocks
in one interpreter, were verified.


All three blocks were verified successfully with CPython 3.12.3 and CuPy 14.0.1.
See the [reference results](/performance/results#reference-results) for recorded outcomes
and process wall times on the reference GH200 environment.

TDL/CDL input order is `(cells, UEs, transmit antennas, OFDM symbols, subcarriers)`.
Output replaces transmit antennas with receive antennas. These examples use
CuPy arrays, so their outputs remain on the GPU. The fading wrapper also accepts
NumPy arrays and returns NumPy output for those inputs.

The channel realization is random. Shape and finiteness checks establish
execution, not calibration or a fixed numerical response. See
[TDL/CDL verification](/calibration/tdl-cdl), [Calibration](/calibration/methodology), and the
[Python API](/api-reference/python) for numerical comparisons and other settings.
