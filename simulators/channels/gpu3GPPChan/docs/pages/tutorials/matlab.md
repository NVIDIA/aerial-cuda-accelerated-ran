# MATLAB / Octave tutorials

Run TDL, CDL and UMa through the persistent-handle MEX gateways. Execute them
on the MATLAB or Octave main thread. Each example creates a handle, checks its
output, and destroys the handle.

## Setup

Build the wrappers inside the Aerial container from the SDK root:

```bash
cd /opt/nvidia/cuBB/simulators/channels/gpu3GPPChan
export GPU3GPPCHAN_STANDALONE_BUILD_DIR="${GPU3GPPCHAN_STANDALONE_BUILD_DIR:-$PWD/build.$(uname -m)}"
bash tooling/build.sh --matlab --cuda-archs native
```

Keep this shell in the component root. Before launching the runtime, set its
library paths and verify that all three gateways were built:

```bash
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export LD_LIBRARY_PATH="$GPU3GPPCHAN_STANDALONE_BUILD_DIR/src:$CUDA_HOME/lib64:/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
ls "$GPU3GPPCHAN_STANDALONE_BUILD_DIR"/matlab/mex_{sls,tdl,cdl}_chan.mex*
```

The listing must contain the SLS, TDL and CDL MEX files. Launch Octave from the
same shell:

```bash
octave --path "$GPU3GPPCHAN_STANDALONE_BUILD_DIR/matlab"
```

Alternatively, with MATLAB installed, launch it using the supplied wrapper:

```bash
matlab/run_matlab.sh --interactive
```

In either runtime, add the built gateways and confirm that all three resolve:

```matlab
buildDir = getenv('GPU3GPPCHAN_STANDALONE_BUILD_DIR');
assert(~isempty(buildDir), 'Set GPU3GPPCHAN_STANDALONE_BUILD_DIR before launching the runtime.');
addpath(fullfile(buildDir, 'matlab'));
assert(exist('mex_sls_chan', 'file') == 3);
assert(exist('mex_tdl_chan', 'file') == 3);
assert(exist('mex_cdl_chan', 'file') == 3);
```

<Tabs>
<Tab title="TDL">

## TDL

Generate full TDL-A with 30 ns delay spread, 5 Hz Doppler, 30 kHz subcarrier
spacing, one cell, one UE and four BS/UE antennas:

```matlab
h = mex_tdl_chan('create', 1, 1, 4, 4, 'A', 30, 5, 30e3, 0);
try
    [cir, info] = mex_tdl_chan('run', h, 0.0);
    assert(info.nLink == 1 && info.nBsAnt == 4 && info.nUeAnt == 4);
    assert(numel(cir) == info.cirSize && all(isfinite(cir(:))));
    fprintf('TDL links: %d, BS antennas: %d, UE antennas: %d\n', info.nLink, info.nBsAnt, info.nUeAnt);
    fprintf('Finite CIR: %d\n', all(isfinite(cir(:))));
catch err
    mex_tdl_chan('destroy', h);
    rethrow(err);
end
mex_tdl_chan('destroy', h);
```

Expected output:

```text
TDL links: 1, BS antennas: 4, UE antennas: 4
Finite CIR: 1
```

</Tab>
<Tab title="CDL">

## CDL

Generate full CDL-A with the same link count, delay spread, Doppler and
subcarrier spacing. Both explicit array geometries contain four elements:

```matlab
h = mex_cdl_chan('create', 1, 1, [1, 1, 2, 1, 2], [1, 1, 2, 2, 1], 'A', 30, 5, 30e3, 0);
try
    [cir, info] = mex_cdl_chan('run', h, 0.0);
    assert(info.nLink == 1 && info.nBsAnt == 4 && info.nUeAnt == 4);
    assert(numel(cir) == info.cirSize && all(isfinite(cir(:))));
    fprintf('CDL links: %d, BS antennas: %d, UE antennas: %d\n', info.nLink, info.nBsAnt, info.nUeAnt);
    fprintf('Finite CIR: %d\n', all(isfinite(cir(:))));
catch err
    mex_cdl_chan('destroy', h);
    rethrow(err);
end
mex_cdl_chan('destroy', h);
```

Expected output:

```text
CDL links: 1, BS antennas: 4, UE antennas: 4
Finite CIR: 1
```

</Tab>
<Tab title="UMa">

## UMa

Use the supplied urban macro configuration: one site, three sectors and 20 UEs.
Generate CIR coefficients and inspect the path-loss/shadow-fading matrix:

```matlab
h = mex_sls_chan('create', fullfile('config', 'statistic_channel_config.yaml'), 0);
try
    [cir, delays, ntaps, info] = mex_sls_chan('run', h, 0.0);
    pl_sf = mex_sls_chan('dump_pl_sf', h);
    assert(strcmp(info.scenario, 'UMa'));
    assert(info.nCell == 3 && info.nUt == 20 && info.nActiveLinks == 60);
    assert(all(isfinite(cir(:))) && all(isfinite(pl_sf(:))));
    assert(isequal(size(pl_sf), [3, 20]));
    fprintf('UMa cells: %d, UEs: %d, active links: %d\n', info.nCell, info.nUt, info.nActiveLinks);
    fprintf('Finite CIR and path loss: %d\n', all(isfinite(cir(:))) && all(isfinite(pl_sf(:))));
catch err
    mex_sls_chan('destroy', h);
    rethrow(err);
end
mex_sls_chan('destroy', h);
```

Expected output, excluding gateway status messages:

```text
UMa cells: 3, UEs: 20, active links: 60
Finite CIR and path loss: 1
```

CIR order is `[tap, bs_ant, ue_ant, snapshot, active_link]`. `delays` contains
normalized delay indices and `ntaps` contains active tap counts.

</Tab>
</Tabs>

## Verification

The MEX build, shared-library paths, runtime launch, gateway lookup and all
three model blocks were verified in one Octave process.


All three blocks were verified successfully with GNU Octave 8.4.0. MATLAB runtime execution was unavailable.
See the [reference results](/performance/results#reference-results) for recorded outcomes
and process wall times on the reference GH200 environment.

TDL/CDL CIR order is `[tap, bs_ant, ue_ant, batch, link]`. MATLAB and Octave
omit trailing singleton dimensions in displayed sizes. Use `info` and `numel`
to check logical dimensions. Both examples release the handle even if an
assertion fails.

The [MATLAB / Octave API](/api-reference/matlab) lists the gateway arguments and
outputs. Shape and finite-value checks do not establish a fixed channel
realization or calibration agreement. See [Calibration](/calibration/methodology) for
those checks. Octave execution and MATLAB runtime execution are tracked
separately in the reference results.
