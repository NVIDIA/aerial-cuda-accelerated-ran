# Quickstart

A first run of this tool on the cuBB (DU) testbench. Everything here happens
**inside the Aerial container** -- that is the supported environment, and it
already has Python, Nsight Systems, Nsight Compute and every Python package
the tool needs except `bokeh`.

All four shipped experiments run as they are; the only choice you have to get
right yourself is picking the one that matches your board, which is step 2.

### Which Python

The container's `python3` is the supported interpreter and needs no setup --
every `python3` below means that one, and preflight installs `bokeh` into
whichever interpreter you invoke it with.

If you would rather not have the tool install into the container's Python, or
you are somewhere its `python3` has no usable `pip`, run everything through a
virtualenv instead and spell it `.venv/bin/python` wherever this document says
`python3`:

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install -r requirements.txt
```

`--system-site-packages` is the part that matters. The container already
carries numpy, pandas and PyYAML, and a plain venv hides them -- you would be
reinstalling all of it inside an environment PEP 668 is trying to stop you
writing to. With the flag, the venv inherits what is already there and only
`bokeh` is actually fetched.

Every command here runs a module of the `gpu_perf_profile` package, so the
directory above it has to be on `PYTHONPATH` -- the `export` below -- or the
tree installed once with `pip install -e .`, which also puts the `gpp-*`
commands on `PATH`.

**The short version**, once the container is up and the builds exist:

```bash
cd /opt/nvidia/cuBB/tools/gpu_perf_profile
export PYTHONPATH=$(dirname "$PWD")
cp experiments/experiment.du.gb20b-dgxspark.72a.json mine.json     # pick the file for YOUR board (step 2)
python3 -m gpu_perf_profile.capture.run_all --experiment mine.json --dry-run
python3 -m gpu_perf_profile.capture.run_all --experiment mine.json \
        --cells 1 --passes 1 --skip-ncu --skip-build
```

That last command takes about **50 s on a DGX Spark** and **60-75 s on an RTX
PRO 4500**, and writes a real measurement document plus a dashboard.

> **If the run dies with `CUDA_ERROR_UNSUPPORTED_EXEC_AFFINITY` and
> `Aborted (core dumped)`, just run it again.** This is the most common
> first-run failure and a plain retry fixes it. See
> [If it fails](#8-if-it-fails) before you change anything in the experiment.

## 1. Launch the container

```bash
cuPHY-CP/container/run_aerial.sh     # from the SDK root, on the GPU host
```

That drops you at a prompt inside the container with the SDK at
`/opt/nvidia/cuBB`. The mount point is derived from the script's own
location -- `run_aerial.sh` mounts `$SCRIPT_DIR/../..`, so run the copy that
lives in the checkout you mean to profile.

The container is named `c_aerial_$USER`, so if one is already running this
fails on the name; use `attach_aerial.sh` instead. `run_aerial.sh` pulls the
image first, and on a host that is not logged in to the registry that pull
fails loudly with `unauthorized` -- answer `y` at the prompt to use the local
image, or `docker login gitlab-master.nvidia.com:5005` beforehand.

**Scripted or CI use.** `run_aerial.sh` only allocates a TTY when it has one,
and an interactive shell is no use to a script. Start it detached once and
exec into it:

```bash
cuPHY-CP/container/run_aerial.sh -d          # detached, stays alive
docker exec c_aerial_$USER bash -c 'cd /opt/nvidia/cuBB/... && python3 ...'
docker stop c_aerial_$USER                   # when done
```

## 2. Pick the experiment for your board

This is the one choice you have to get right yourself. They are in
`experiments/`; pick by GPU first,
then by test case:

<!-- BEGIN GENERATED: experiments -- do not edit; regenerate with `python3 -m gpu_perf_profile.common.doc_sections` -->
| Chip, board | nvidia-smi name | 7-2a | ULPIA |
|---|---|---|---|
| **GB203** `rtxpro4500` | NVIDIA RTX PRO 4500 Blackwell or NVIDIA RTX PRO 4500 Blackwell Server Edition | `experiment.du.gb203-rtxpro4500.72a.json` | `experiment.du.gb203-rtxpro4500.ULPIA.json` |
| **GB20B** `dgxspark` | NVIDIA GB10 | `experiment.du.gb20b-dgxspark.72a.json` | `experiment.du.gb20b-dgxspark.ULPIA.json` |
<!-- END GENERATED: experiments -->

> **Preflight checks that the experiment matches the board.** Its
> `GPU: experiment match` row compares the experiment's `chip` with the chip
> nsys enumerates, and its `board` with the GPU's name (the second column
> above). It FAILs -- which stops the run -- when either differs, and WARNs
> when it cannot confirm them:
>
> ```
> GPU: experiment match        FAIL  experiment is for gb20b/dgxspark, but nsys enumerates this GPU as ... -- use the experiment for this board
> ```
>
> Fix a FAIL there rather than passing `--skip-preflight`. A mismatch that got
> past it would not fail loudly: the run would collect nothing for the counters
> the part lacks, and you would get a plausible-looking document with silent
> holes in it.

The two test-case columns differ in the measure YAML they point at, which is
what sets the O-RAN functional split, the uplink anchor channel and the
per-channel deadlines. ULPIA leaves the PUSCH receiver front-end in the O-RU,
so it needs much less uplink and its SM split reflects that. If you are only
here to see the tool work, 7-2a is the more conventional starting point.

## 3. Copy it

Copy the shipped experiment and edit the copy -- do not edit them in place.
Give the copy a name of your own; `my.json` is the obvious choice and
therefore the one that collides with everybody else on a shared checkout.

```bash
cp experiments/experiment.du.gb20b-dgxspark.72a.json mine.json
```

That is enough to run. All four are annotated: every field has a `_comment`
next to it saying what reads it. Two things you do **not** have to set:
`sdk_root`, which is inferred from where this tool sits inside the SDK, and
`passes`, which each experiment already pins to the configs matching its
part.

### Two things that look wrong and are not

**The SM caps sum to more than the GPU has.** 104 and 80 SMs of caps on a
48-SM GB10, 182 and 156 on an 82-SM GB203. That is deliberate. The caps are
*ratios* between channels, not slices of one shared budget: each one becomes
its own subcontext with its own exec-affinity partition, so under MPS the
total across subcontexts can exceed the GPU's SM count and the run is still
correct. Preflight reports it as

```
sm_allocation: budget  PASS  widest cap PDSCH 48/48 SMs; caps sum to 104 across 5 subcontexts, oversubscribed on purpose under MPS (PRACH 8 + ...)
```

What *is* worth attention is a **single** cap wider than the device, which
preflight warns about. The testbench clamps it --
`Warning: SM target (100) capped by maxSmCount (82)` -- and the run still
completes, but a 74:100 split measured on an 82-SM part is really 74:82, so
the ratio you are measuring is no longer the one you configured.

Leave `total_sms` set to the device's real SM count. It is not just an input
to that check: the analyzer normalizes per-channel SM SOL by it, and
`cotenant_harness` uses it as the denominator for
`CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`, so a missing value weakens both.

**There are two build directories, not one.** `measure.cuphy` points at a
`build.scope.*` tree and `latency_sweep.cuphy` at a plain one, with
`scope_on_build_dir` / `scope_off_build_dir` to match. Captures need
`ENABLE_CUPHY_PHY_SCOPE=ON` for the `CUPHY_PHY_CHANNELS` NVTX range and the
latency sweep needs it OFF, so one binary cannot serve both. Collapsing them
onto one directory makes `--skip-build` fail with two rows:

```
build: capture scope  FAIL  scope OFF -- captures need -DENABLE_CUPHY_PHY_SCOPE=ON for CUPHY_PHY_CHANNELS
build: two builds     FAIL  latency and capture use the SAME testbench folder
```

> Whatever you change, if preflight does fail, fix the FAIL rather than
> reaching for `--skip-preflight`. Preflight is what installs `bokeh`, so
> skipping it means the dashboard step fails with
> `bokeh is required for the dashboard` -- **while `capture/run_all.py` still exits
> 0** and the run dir simply has no `dashboard_*.html` in it. It also skips
> staging the test vectors, so a run that needed them dies later on a
> missing `.h5` inside `measure.py`.

### Three other fields worth a look

- `cells` -- the load axis. Start with one or two points; a full run is hours.
  `--cells` narrows the latency sweep as well as the captures, so it is the
  one knob that shortens everything.
- `sm_allocation.channels` -- per-channel SM caps, as ratios (above). A cap
  larger than the device is clamped with a warning rather than refused.
- `measure.yaml` -- the channel mix. Whatever you point at here you should
  also point `latency_sweep.yaml` at, or you will be judging one mix against
  another mix's deadlines.

## 4. Dry run, and read preflight

```bash
python3 -m gpu_perf_profile.capture.run_all --experiment mine.json --dry-run
```

The dry run resolves every path, runs all the checks, and prints every
command it would issue without driving the GPU -- 270 to 360 lines of it, so
redirecting to a file beats scrolling. Read the
**`preflight: what needs fixing`** summary at the *bottom* first, and go up to
the full **Step 0: preflight** table only for the rows it names. It exits
**2** when preflight failed and **0** when it did not, so it also works as a
CI gate. **Do not go on to step 5 until this exits 0.**

Two things `--dry-run` does differently: it switches dependency installation
off, so `bokeh` shows up as a WARN here and is installed on your first real
run instead; and it is not quite side-effect-free, because staging test
vectors is part of preflight, and it creates an (empty) run directory. It
touches no GPU state.

### Warnings you can ignore

A green preflight still prints several WARN rows on these boards. These four
are expected and need no action:

| Row                          | Why it is fine                                                                                                               |
| ---------------------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| `nsys cpu profiling`         | `perf_event_paranoid=4` disables nsys **CPU** sampling only. GPU metrics -- everything this tool reads -- are unaffected       |
| `capture: binary dir vs YAML`| Says `OVERRIDES ... testbench_folder`, which sounds alarming. It is the intended behaviour: the experiment's build dirs win over the YAML's |
| `power: budget_w` (GB203)    | No power budget set, so budget headroom is absent. The model and curves are still produced                                    |
| `power: limit range` (GB10)  | `nvidia-smi` reports no power limit on GB10. Harmless because the `gb20b` experiments already set `power.enabled: false`       |

`python: bokeh` is also a WARN on a first run and resolves itself -- preflight
installs it, falling back through `pip`, `uv` and a per-user install to get
around the container's PEP 668 externally-managed environment. `bokeh` is the
only entry in `requirements.txt` the container lacks.

`nvidia-ml-py` is a separate case: preflight installs it only when
`power.enabled` is true, because that is the only thing that reads it. The
`gb20b` experiments disable power, so on a DGX Spark it is never installed --
which costs you nothing there, since there is no power to sample. Where power
is enabled and NVML is still missing, the sampler falls back to `nvidia-smi`
and says so in the `power: source` row.

## 5. Smoke run: one load point

On a board nobody has profiled before, check the board before the workload.
This resolves every ncu metric name against the chip and reports the
selectable clocks. It takes about a second and changes nothing:

```bash
python3 -m gpu_perf_profile.capture.validate_on_hardware --phase 1
```

Add `--report <measurement.json>` once you have a run, to cross-check the
device constants the analyzer derived against the ones the driver reports.
Without `--report`, phase 1 stops at metric names, the SOL hierarchy, clocks
and `max_sm_clock`.

Then the smallest real run -- one load point, one pass, which still exercises
every step of the pipeline:

```bash
python3 -m gpu_perf_profile.capture.run_all --experiment mine.json \
        --cells 1 --passes 1 --skip-ncu --skip-build
```

About 50 s on a DGX Spark and 60-75 s on an RTX PRO 4500 once both build
trees exist; the latency sweep is roughly two thirds of that. Drop
`--skip-build` the first time, when there is nothing built yet, and the
builds dominate. Keep the dashboard on for this run -- it is the cheapest
check that the whole chain works.

## 6. The full run

```bash
python3 -m gpu_perf_profile.capture.run_all --experiment mine.json
```

It builds the testbench twice (NVTX scope off for clean latency, on for the
captures), runs a latency sweep to get deadlines, captures each load point
under each nsys pass plus one Nsight Compute report, assembles a manifest,
analyzes it and renders a dashboard. Expect hours for a full sweep.

Useful flags:

| Flag | What it is for |
| --- | --- |
| `--dry-run` | See the plan, run nothing |
| `--cells 4 8` | Narrow the load axis |
| `--passes 1 2` | Narrow the nsys passes |
| `--skip-build` | You manage the builds; needs both build trees to exist already |
| `--skip-ncu` | Drop the Nsight Compute report; loses per-kernel occupancy and roofline |
| `--resume` | Reuse the newest run dir for this label and skip steps whose outputs exist |
| `--rerun-cells N` | Re-collect only these cell counts, in place |
| `--reuse-latency` | Reuse a previous sweep instead of regenerating it |
| `--keep-going` | Continue past a failed capture step |
| `--out-dir DIR` | Put run dirs somewhere other than `runs/` |

## 7. Reading the output

Everything lands in `runs/<label>_<timestamp>/`:

- `measurement_<label>.json` -- the document. Every field is a measured
  quantity, computed from ones that were, or `null` where the part or the
  run could not supply it.
- `dashboard_<label>.html` -- open it in a browser. Self-contained, no server.
- `manifest_<label>.json`, `measurement_<label>.csv`, `latency_sweep.json`
  and `latency_cdf_<label>.png` alongside them.

The dashboard's time-series tab is the one to start on: the kernel timeline
is pinned at the top and every panel shares its time axis, so a bandwidth
spike and the kernels that caused it line up.

**Pick the run dir by content, not by timestamp.** Every dry run and every
failed run leaves a directory behind, most of them empty, and nothing
prunes them -- a working tree here had 79 orphans out of 100 directories. The
real ones have a `measurement_*.json` in them:

```bash
ls -dt runs/*/ | while read d; do
    if compgen -G "$d/measurement_*.json" > /dev/null; then echo "$d"; break; fi
done
```

## 8. If it fails

**Retry once before you change anything.** One run in four failed on its
first attempt during an audit of this guide across both boards and both test
cases, always with the signature below, and always succeeded on an unchanged
re-run:

```
An instance of this daemon is already running
terminate called after throwing an instance of 'cuphy::cuda_driver_exception'
  what():  CUDA driver error: CUDA_ERROR_UNSUPPORTED_EXEC_AFFINITY - ..., cuCtxCreate()
Aborted (core dumped)
...
latency sweep reported success but ..._sweep_graphs_avg_F08.json has no latency samples
```

This is MPS daemon startup racing a previous run's teardown, not your
`sm_allocation`: oversized caps are clamped and oversized sums are fine. It
is worth knowing that **`pgrep -a nvidia-cuda-mps` will usually find
nothing** when you go looking -- the daemon is short-lived and lives in the
container's PID namespace, not the host's, because `run_aerial.sh` does not
share the host PID namespace. So there is generally nothing to kill; the fix
really is to run it again. Only if it fails repeatedly is a stuck daemon
plausible, and then look for it *inside* the container.

**If retrying does not help, look at the other host.** This error means one
thing, and `mps.cpp` says so at the line that sets the affinity: *a 224 error
can only mean that MPS service is not running*. The container ships
`CUDA_MPS_PIPE_DIRECTORY=.` and the testbench runs from `testBenches/perf`,
which on an NFS checkout is **shared between machines**. Whichever host starts
its daemon first owns `control`, `control_lock` and
`nvidia-cuda-mps-control.pid` in that directory; the second is told `An
instance of this daemon is already running`, never gets a server of its own,
and then fails at *every* cell for as long as the first host keeps running --
a retry changes nothing. The tell is that message together with **zero** MPS
processes of your own. Serialise the two studies, or give each host a
`CUDA_MPS_PIPE_DIRECTORY` outside the shared tree.

**Start MPS as root if `ncu.sudo` is true, which it is in all four shipped
experiments.** Nothing in this tool starts MPS or checks who owns it, and the
ownership only matters at the *end* of a run: the nsys passes are yours and
work fine under a daemon you started, then the ncu capture shells out through
`sudo` and dies with `Failed to get device count:
cudaErrorMpsConnectionFailed: 805`, because a user-owned control daemon cannot
create a server for uid 0. On a sweep that is hours of captures thrown away at
the first ncu point. Start it the way `run_l1.sh` does, before the run:

```bash
cd /opt/nvidia/cuBB/testBenches/perf     # the pipe dir is '.', so cwd matters
sudo -E nvidia-cuda-mps-control -d
```

A root-owned daemon serves both uids. To check ownership rather than guess:
`ps -o user= -p $(pgrep -f nvidia-cuda-mps-control | head -1)`.

| Symptom | Cause |
| --- | --- |
| `CUDA_ERROR_UNSUPPORTED_EXEC_AFFINITY` + `Aborted (core dumped)` | No MPS server. Retry first; see above. If it fails at every cell, another host is holding the MPS pipe in the shared `testBenches/perf` -- serialise, or move `CUDA_MPS_PIPE_DIRECTORY` off NFS |
| `cudaErrorMpsConnectionFailed: 805` / `Failed to get device count`, hours in, at the first ncu capture | The MPS daemon is owned by you but the ncu step runs under `sudo`. A user-owned daemon cannot serve uid 0. Start it as root: `sudo -E nvidia-cuda-mps-control -d`, as `run_l1.sh` does |
| `CUDA_ERROR_MPS_MAX_CONNECTIONS_REACHED` | Too many isolated channels for this board's MPS connection limit; disable a channel in the YAML or raise `--device_max_connections`. Also what two concurrent studies on one GPU look like. A CUDA client that hung earlier still holds its slot |
| `exit 4` and no `dashboard_*.html` | `bokeh` was never installed because preflight was skipped; `pip install bokeh`, and prefer fixing a FAIL over `--skip-preflight` |
| `FileNotFoundError` on a `.h5` deep in `measure.py` | Test vectors; see below. If you passed `--skip-preflight`, that is why |
| `ERR_NVGPUCTRPERM`, or a capture that finishes with no GPU metric rows | Counter permissions; see below |
| `unrecognized arguments: --capture_via_nvtx` | The testbench predates the NVTX scope support; rebuild from this SDK |
| Capture succeeds, DRAM read/write rows empty | nsys too old for `ctc__`; see [What is missing](#9-what-is-missing-on-some-parts) |
| `exit 2` before anything runs | Preflight; read the summary at the bottom of the output |

Preflight catches the test-vector and counter-permission cases before the run
starts. It has **no** check for the MPS connection limit, which surfaces
mid-sweep as a per-cell abort, and none for the exec-affinity race above.
`capture/run_all.py` **exits 4** when everything but the dashboard succeeded: the
measurement document was written, the dashboard was not.

## 9. What is missing on some parts

Panels are drawn from what was measured, so an absent panel means an absent
signal, and the tool says so where the panel would have been. The measurement
document records the same thing in `load_points[].nsys_warnings`.

**No DRAM read/write split on GB10.** That part has no DRAM attached to the
GPU die and no `dram__` counter, so its pass configs meter the chip-to-chip
link instead. Those `ctc__` counters need **Nsight Systems 2026.7 or newer**;
on an older nsys they are accepted and return nothing, so the tool drops them
from the pass configs rather than collect silence, and says so in preflight
and on the DRAM tab. Memory traffic then comes from L2 lookup-miss sectors --
measured, but aggregate only. **The container ships nsys 2026.3.1**, so this
is the default state on a Spark, not an edge case: install a newer nsys and
point `nsys_bin` at it for the split. Discrete boards have a memory
controller to meter and never ask for these counters.

**No power axis on GB10.** `nvidia-smi` reports no power limit on that part,
so the `gb20b` experiments set `power.enabled` to `false` and the document
carries `power: {"available": false}` with `power_mean_w: null`.

**Clocks are softer than `measure.freq` suggests, and softest on GB10.** The
requested frequency is snapped to the nearest selectable point, so the
shipped `1610` lands near 1605 on GB203 and the captures record ~1580. On
GB10, `python3 -m gpu_perf_profile.capture.validate_on_hardware --phase 1` enumerates **0 selectable points**
and no per-load-point clock is recorded at all: the document carries
`sm_clock_requested_mhz: 1610` with `sm_clock_mhz: null` and an empty
`clock_verify`, which means any clock-derived ceiling is unavailable there.

**Occupancy needs Nsight Compute.** `--skip-ncu` leaves `load_points[].O`
`null`; `live_occupancy` from the nsys passes is still populated.

## 10. What you must supply

The container covers the tools and all but one package. Two things it cannot
cover, in the order they will stop you.

### Test vectors (`.h5`)

This is the one that blocks a fresh clone, which has none -- they are
distributed separately. The YAML your experiment names lists the files the
traffic generator opens, and preflight checks for exactly those, only for the
channels that same YAML leaves enabled. The four shipped experiments name the
`_shm` configs, which read their vectors from `/dev/shm/testVectors`, so
either stage them there:

```bash
testBenches/perf/copy_tvs_from_yaml.sh \
    cubb_gpu_test_config_perf103_72a_shm.yaml <src_dir> /dev/shm/testVectors
```

or override the YAML by pointing the experiment at wherever they are, which
wins over the YAML's own setting:

```json
"measure":        { "vectors": "/mnt/cicd_tvs/develop/GPU_test_input" },
"latency_sweep":  { "vectors": "/mnt/cicd_tvs/develop/GPU_test_input" }
```

`run_aerial.sh` bind-mounts `/mnt/cicd_tvs` into the container at the same
path, so if your host has that share this needs no copying -- but not every
host does, and **a DGX Spark typically has the mount point and nothing in
it.** Otherwise put the files in `testVectors/` under the SDK root and set
`vectors_source` to `{sdk_root}/testVectors`: preflight then re-stages into
`/dev/shm` on every run, which is what makes the shipped experiments survive
the reboot that empties tmpfs. Preflight names every file it cannot find.

Whatever you choose, the directory the generator *reads* has to be local. It
re-opens every vector on the order of a thousand times per cell count, so
over NFS the file access becomes part of what you are measuring. This matters
more than it looks: **the SDK checkout itself is often on NFS**, which is
fine for the tool and the build tree but not for the vectors -- that is why
the `_shm` configs exist.

Because staging is preflight's job, `--skip-preflight` skips it too, and the
run dies on a missing `.h5` inside `measure.py`. Run once without that flag.

### GPU counter access

Nsight reads performance counters, which the driver restricts to root. Two
ways out, and preflight says which one applies:

- **Machine-wide, no sudo afterwards:** set
  `NVreg_RestrictProfilingToAdminUsers=0` on the *host* nvidia driver and
  reload it. Then leave `measure.sudo` and `ncu.sudo` at `false`.
- **No reboot:** set `"sudo": true` in the experiment's `measure` and `ncu`
  blocks. Needs passwordless sudo inside the container, which the Aerial
  container has.

`ERR_NVGPUCTRPERM` in preflight, or a capture that finishes with no GPU
metric rows, is always this.

## 11. Sharing a checkout or a board

Worth knowing before you debug something strange:

- **One checkout, two hosts.** If the SDK lives on NFS, two machines can
  mount the same tree at `/opt/nvidia/cuBB` and write to the same
  `runs/`, `testVectors/` and build directories. The `gb20b` and
  `rtx4500` experiments stay out of each other's way because their labels
  differ and they build into `.native.` and plain directories respectively --
  but two runs of the *same* experiment from two hosts will collide. Use
  `--out-dir` and separate build directories, or serialise. Separate
  directories are not enough on their own: both hosts also share one MPS
  control pipe, because `CUDA_MPS_PIPE_DIRECTORY=.` resolves to the shared
  `testBenches/perf`. That one is not a collision you can partition around
  with flags -- either serialise the two studies or point each host's
  `CUDA_MPS_PIPE_DIRECTORY` at local disk. Symptom in step 8.
- **One board, two users.** Concurrent studies on one GPU show up as
  `CUDA_ERROR_MPS_MAX_CONNECTIONS_REACHED`, and can also trigger the
  exec-affinity race in step 8. Check `nvidia-smi` for other compute apps
  before blaming your configuration.
