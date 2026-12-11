# cuPHY/cuMAC dual-process benchmark

Run cuPHY and cuMAC as independent GPU clients, either in one Aerial container or
in two containers. The outer MPS policy is independent of the context mode:

| Setting | Meaning |
| --- | --- |
| `--mps-policy static` | Separate outer SM partitions for cuPHY and cuMAC. |
| `--mps-policy dynamic` | A shared pool with independent client caps and priorities. |
| `--mode static` | Regular channel contexts inside each process. |
| `--mode green` | Channel-local Green Contexts inside each process. |

The supplied workload YAMLs are **82-SM device examples**, with 74 SMs requested
for cuPHY and 8 for cuMAC. Adjust the workload YAMLs and outer-MPS configuration
for the device being tested. The runner records the requested policy, partition
metadata, commands, and role-local logs. Hardware-applied allocations must be
checked in those logs.

## Build and inputs

Build inside the Aerial development container using the appropriate repository
preset. For example, on ARM:

```bash
cmake --preset minimal-arm -DENABLE_TESTS=ON -DENABLE_CUMAC=ON -DENABLE_CUMAC_AIRAN=ON
cmake --build build-minimal-arm --target cubb_gpu_test_bench -- -j8
```

Use `minimal-x86` and `build-minimal-x86` on x86. AI-RAN inference requires
TensorRT and the ONNX parser libraries supplied by the development image.
`--benchmark` selects the resulting executable; it may be absolute or relative
to `--sdk-dir` (default `/opt/nvidia/cuBB`).

Provision the `.h5` files listed under `config.vector_files` in the selected
workload YAMLs into `testVectors/`. The repository helper copies this manifest:

```bash
testBenches/perf/copy_tvs_from_yaml.sh \
  testBenches/perf/cuPHYcuMAC_dualProc/configs/cuphy_green.yaml \
  /path/to/test-vector-archive testVectors
```

The cuMAC example also needs `testVectors/mlp_4x256_relu.onnx`. Its shape is
`512 -> [256, 256, 256, 256] -> 32`, with ReLU hidden layers. `obs_dim: 512`
is the input width, separate from the 256-unit hidden width. Each cuMAC run gets
its own model copy and adjacent TensorRT cache. Changed model bytes invalidate
that run's existing cache.

## CPU-only preparation

From the SDK root in a container with the Python dependencies installed:

```bash
python3 testBenches/perf/cuPHYcuMAC_dualProc/run_dual.py \
  --mode static --prepare-only --prepare-slots 300 \
  --benchmark build-minimal-arm/testBenches/cubb_gpu_test_bench/cubb_gpu_test_bench \
  --output-dir testBenches/perf/cuPHYcuMAC_dualProc/runs-example
```

This validates input files and generates role-local vectors, native commands,
and preparation metadata. It does not load CUDA, query/change GPU settings,
start MPS, or launch the native benchmark. The executable need not exist yet.
Preparation is sequential because the shared generator uses the current working
directory. Keep output directories inside the SDK checkout so both container
mounts resolve the generated paths identically.

## Running when the GPU is available

For one container, omit `--prepare-only` and add `--timeline-sync`. Use a fresh
output directory for each comparison. Use `--skip-prepare` to reuse prepared
vectors and commands. `--run-slots` selects a leading subset and must be a
multiple of the configured pattern length.
The recorded LDPC setting comes from the selected cuPHY vector. With
`--skip-prepare`, a conflicting `--ldpc-algo` is rejected; prepare fresh inputs
to change the decoder setting.
Likewise, a reused Green Context vector must already contain the channel ranges
specified by `--cuphy-target`; conflicting overrides are rejected before launch.
Each run summary captures `execution_git_commit` from the execution checkout.
Combined JSON preserves that revision, falling back to preparation metadata for
older summaries and `unknown` when neither is available. This identifies the
checkout used for execution; it does not verify the provenance of a custom binary.
Timeline protocol version 2 also transfers the publisher's slot-zero GPU
timestamp after measured frames. This corrects cuMAC's reported offsets when
the subscriber records its local timing origin after the physical boundary.
Both processes must use the same benchmark revision.

For two containers, start both in detached mode from the SDK root in one host
terminal:

```bash
./cuPHY-CP/container/run_aerial.sh -d --container-name-padding cuphy
./cuPHY-CP/container/run_aerial.sh -d --container-name-padding cumac
```

Both containers stay alive in the background; no container shells need to
remain open. Use `docker exec -it "c_aerial_${USER}_cuphy" /bin/bash` when a
container shell is needed. The standard launcher mounts the checkout at
`/opt/nvidia/cuBB`, exposes the GPU, and shares host IPC and `/var/lock` for the
nvIPC timeline and MPS control pipe. Container names are
`c_aerial_${USER}_cuphy` and `c_aerial_${USER}_cumac`.

Prepare inputs inside one container, using the CPU-only command above with the
built executable's path. Then run from the host, using the same relative output
root:

```bash
python3 testBenches/perf/cuPHYcuMAC_dualProc/run_dual.py \
  --execution split-containers --skip-prepare --timeline-sync \
  --mode static --mps-policy static \
  --cuphy-container "c_aerial_${USER}_cuphy" \
  --cumac-container "c_aerial_${USER}_cumac" \
  --mps-container "c_aerial_${USER}_cuphy" \
  --output-dir testBenches/perf/cuPHYcuMAC_dualProc/runs-example
```

Both workloads and the MPS daemon must use the host runner's effective UID so
they can access private workload records and MPS directories. The runner checks
this before starting work; `--container-user` can select a matching Docker
UID:GID or user name when necessary. The private MPS pipe directory is shared
between the containers. The runner owns only its
own daemon and workload process groups. It stops those workloads on failure,
timeout, or interruption. It does not stop the development containers.

Select `--gpu` explicitly when needed. GPU clocks and power limits are unchanged
unless `--frequency` or `--power-limit` is supplied. Execution with `--frequency`
requires `--restore-gpu-clocks` to declare the known pre-run graphics-clock
setting: a frequency such as `1200`, a range such as `1200,1500`, or `reset` if
there was no lock. The runner reapplies that setting on exit and restores a
changed power limit. The current measured frequency does not identify a lock,
and `nvidia-smi` does not expose the original lock range. If the prior setting
is unknown, leave clocks under external management and omit `--frequency`.

Dynamic examples use the same CLI with `--mps-policy dynamic`:

```bash
--cuphy-mps-active-thread-percentage 90 \
--cumac-mps-active-thread-percentage 10
```

Use `20` for the cuMAC cap when studying 90%/20%. These are independent,
non-exclusive caps; they need not sum to 100. They do not establish exclusive
SM ownership. Outer settings can also come from `--mps-config`; explicit CLI
options override that file. Bare `--mps-policy dynamic` uses equal client priority bands.
`configs/outer_dynamic_mps.yaml` favors cuMAC, while
`configs/outer_dynamic_unprioritized_mps.yaml` explicitly selects equal bands.
Workload CUDA stream priorities remain in the workload YAMLs.

Exit each container shell when finished, or stop them from the host:

```bash
docker stop "c_aerial_${USER}_cuphy" "c_aerial_${USER}_cumac"
```

## Timeline and measurement scope

With `--timeline-sync`, cuPHY publishes slot-boundary CUDA IPC event handles over
CPU shared-memory nvIPC. cuMAC waits on the corresponding physical slot event.
`--cumac-start-delay-us` adds an offset of 0–499 microseconds after that boundary.
Without synchronization, cuMAC uses its own timer. Both roles use matching
warmup/frame sequences and coordinate teardown before exported events disappear.

CUDA IPC events are an intentional **benchmark-only** exception to CUDA
Determinism Guideline 3.2. This opt-in experiment is not a production deterministic
synchronization design. Reference checking and `USE_CUPHY_PHY_SCOPE` builds are
rejected with this launch-gate protocol because their host-side waits can
deadlock the gate; validate each workload independently. Profiling also changes
execution behavior and should be kept separate from latency baselines.

Native latency is GPU start-to-completion time. The requested cuMAC offset is
not added to that duration. Setup, CPU coordination and nvIPC polling are not
part of the per-channel latency; host handshakes can affect duty cycle and power
measurements. `--power-iterations` enables the native continuous-power loop,
which enforces a minimum of 100 iterations.

## Latency output

Use the established parser and CDF renderer after collecting logs:

```bash
python3 testBenches/perf/cuPHYcuMAC_dualProc/combine_latency_json.py \
  --runs-dir testBenches/perf/cuPHYcuMAC_dualProc/runs-example \
  --mode static --slots 300 --cells 17
```

The combiner requires recorded zero return codes for both workloads; failed
runs and summaries without both exit statuses are rejected before parsing logs.
It uses the prepared configuration and run metadata, including the
actual outer policy and cuMAC request. It removes MAC/MAC2 deadline constraints:
no cuMAC deadline is established by these examples. Render the resulting JSON
with `testBenches/perf/compare.py`, using `--mac_combine`,
`--no_mac_constraint`, and `--legend` for comparison-specific labels.

Historical campaigns, plots, PDFs and trace exports are not part of this
feature's source package.

## CPU regression checks

```bash
python3 -m unittest discover \
  -s testBenches/perf/cuPHYcuMAC_dualProc/tests -v
```

The launcher naming test uses a fake Docker CLI; runner tests use CPU
subprocesses and mocks. Select CPU tests explicitly when using a build that also registers GPU
tests.

The native `cubb_sm_id_diagnostics_cpu` regression test checks sparse/high
physical SM IDs, duplicate samples, and worker membership counts used in
benchmark reporting. It needs a C++20 compiler and no CUDA or GPU.

Run it inside the Aerial container with this standalone CPU build:

```bash
cmake -S testBenches/cubb_gpu_test_bench/tests -B /tmp/cubb-benchmark-cpu -G Ninja
CCACHE_DISABLE=1 cmake --build /tmp/cubb-benchmark-cpu \
  --target cubb_sm_id_diagnostics_test
ctest --test-dir /tmp/cubb-benchmark-cpu -L cubb-benchmark --output-on-failure
```

The standalone configure also needs HDF5 for the existing setup-replay tests.
Real nvIPC connections, CUDA IPC event waits, GPU slot alignment, and MPS
behavior require separate integration runs.
