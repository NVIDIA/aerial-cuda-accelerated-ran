# Setup replay

`cubb_gpu_test_bench` separates test-vector identity, retained storage, pipeline
setup, and measured GPU execution. Select the preparation policy with
`--setup-level 0`, `--setup-level 1`, or `--setup-level 2`:

| Level | Matching active configuration | Changed configuration |
| --- | --- | --- |
| 0 | Reuse metadata and pipeline without a buffer reset | Load or restore metadata and set up the pipeline |
| 1 (default) | Restore input/output/status buffers, using channel setup fallback where required | Load or restore metadata, reset buffers, and set up the pipeline |
| 2 | Reset buffers and perform full pipeline setup | Load or restore metadata and perform full pipeline setup |

The C++ benchmark retains `--O` as an alias for level 0. An explicit
`--setup-level` takes precedence over that alias, regardless of argument order.
A vectors YAML may also provide
`setup_level` or the legacy `setup_once` boolean, at the root or under `config`.
CLI policy takes precedence over YAML; within either source the numeric level
wins over the legacy alias. Numeric options are normalized once into typed
preparation intent, independently of channel processing and execution counts.

The distributed `cubb_gpu_test_config*.yaml` files select buffer-reset mode:

```yaml
config:
  setup_level: 1
```

The Python runner forwards this setting to the benchmark in latency, power,
and profiling runs. Override it with `measure.py --setup_level 0` for reuse or
`--setup_level 2` for full setup. The Python runner also accepts the deprecated
`--setup_once` flag with its historical syntax: it takes no value. YAML retains
the `setup_once: true` fallback. New commands should use `--setup_level` or
`--setup-level`; the runner normalizes the controls before forwarding the
effective numeric policy. For example, YAML `setup_level: 1` with CLI
`--setup_once` selects level 0, while YAML `setup_once: true` with CLI
`--setup-level 2` selects level 2. When both CLI controls are present, the explicit
numeric level wins in either order.
The standalone benchmark and Python runner default to level 1 when no level
or alias is supplied.

Level 2 performs all cuPHY pipeline setup API calls before each pattern.
An explicit restore-current-trial operation restores retained inputs and mutable
buffers after the unmeasured warmup and between independently evaluated timing
trials. It uses the selected channel state without filename lookup or cache
activation, with a setup fallback where the channel requires it. A continuous
power batch (`-P`) is restored once before the batch, after warmup. Its inner
launches retain mutable state and overlap CPU submission with GPU execution;
they are not independently evaluated trials when reference checks are disabled.
Restoring between those launches would drain that overlap and change the measured
power workload.
Level 0 also restores before warmup: a changed coupled channel can require
warmup while another channel retains mutable state from an earlier trial.
PDSCH and BFW use retained-dataset setup fallbacks: PDSCH setup restores its
internal TB input scratch, and BFW does not expose an independent reset contract.
The fallbacks retain materialized datasets and their large buffers.

Levels 0 and 1 may skip another warmup only when preparation reports compatible
resources and bindings for the actual executable configuration. This includes
ordered cells, stream/instance shape, layout, processing overrides and reference
mode, rather than only concatenated TV content. Full setup and unsupported reuse
always require warmup. cuMAC uses full setup and warmup for each pattern.

`[SETUP-REPLAY]` reports preparation and restoration wall time, logical dataset
loads, pipeline setups, buffer restorations, actual warmup count and evaluated
trial count. These counters describe preparation operations; they are not CUDA
allocator-call counts. GPU latency still measures the timed channel execution.
Compare whole-process wall time separately when evaluating setup savings.

Profiler capture remains enabled when reference checks are requested. Its launch
gate is bypassed because reference checks may wait for GPU results before the
workers acknowledge submission; holding the GPU gate until those acknowledgements
would deadlock the run. Profiling without reference checks retains the launch gate.
Power runs with reference checking restore the selected trial between launches
and before final evaluation, so each check sees the original TV buffers. This
diagnostic path also bypasses power batching gates. These restorations and checks
affect the captured timeline and power; disable reference checks for representative
power measurements.

When PUSCH FEC is offloaded (`kernelSelOption != PUSCH_ALL`), decoded CB/CRC
outputs are unavailable. Reference evaluation reports a warning and skips that
comparison, while continuing the run and the other channel checks. The Python
reference checker records this as `cb_crc_skipped` with a warning; it does not
establish PUSCH CB/CRC correctness. Full-GPU PUSCH mismatches remain fatal.

Two identities are computed from decoded HDF5 values: one for input samples
and one for configuration. Names, types, dimensions, and attributes participate
in identity; sample dimensions also constrain configuration reuse. Hash matches
are checked against serialized bytes before reuse. Test-vector filenames are
only lookup keys, and input files must remain immutable during a benchmark
process. Unknown datasets, including reference outputs, conservatively belong
to configuration identity. Variable-length strings/data and references disable
reuse rather than permitting an incomplete identity.

For PRACH, an unchanged immutable input record remains valid for its already
initialized dataset even if some HDF5 metadata cannot be serialized. That case
uses full setup, including after warmup, and never enables cache or warmup reuse.
Different unsupported PRACH inputs remain rejected because their equivalence
cannot be established safely.

PUSCH keeps immutable pinned sample sources separately from GPU input tensors.
Each execution position retains its own GPU storage, so configuration changes
with compatible input layouts do not reallocate IQ. A sample-only change uploads
the new samples while preserving metadata and pipeline bindings. PDSCH retains
its large output storage independently of dynamic metadata. Other PHY channels
retain their input/output storage with their metadata. Metadata and evaluation
objects are swapped as whole containers to preserve internal pointer addresses;
each channel caches up to eight patterns. Decoded content retains at most 64 recent files per cache; weak lookups preserve
records still owned by active identities without retaining expired records.
PUSCH sample caches retain at most eight sample sets per worker. Eviction releases
cache ownership; live datasets and GPU input owners keep their required immutable
sources alive. Evicted, unreferenced inputs are read again when needed.
These are entry-count limits, not memory-byte budgets. Live identities, selected
datasets and independently retained owners can keep storage alive after eviction;
eviction must not invalidate resources still owned by a workload.

Pipeline creation uses the first pattern for each worker/channel resource set.
Creation compatibility must remain provable across patterns; changed or unknown
initialization data is rejected and requires a separate benchmark process. Both
DLBFW and ULBFW validate `bfwStatParms` and their creation bounds before pipeline
initialization. BFW antenna/PRB maxima and PUCCH F0/F1 group counts and F2/F3
UCI totals are compared per pipeline cell group. Redistributing those capacities
between cells is supported when the group's aggregate is unchanged. Separate
slots and PUCCH lanes keep independent creation bounds; ordered per-cell static
parameters and options read from each group's first cell must still match.
Levels 0 and 1 require
homogeneous channel counts, slot layout, and pattern mode. The legacy combined
PSCH path uses full per-pattern setup for level 1 because it has no separate
buffer-reset path; level 0 remains unsupported there. PRACH retains the datasets
created during initialization and requires identical content across patterns;
changes are rejected during preflight before pipeline setup.
Back-to-back HARQ retransmission vectors retain the existing benchmark limitation
of `EasyAllocHarqBuffers`; use the dedicated channel benchmark for HARQ testing.

`testbench_preparation.hpp` defines the shared `SetupPolicy`,
`PreparationRequest`, and `PreparationResult` types for cuPHY and cuMAC without
CUDA, HDF5, or worker-queue dependencies. Content identity, binding state, and
cuPHY caches remain in `setup_replay.hpp`.

Owner-local preparation and trial restoration are callable independently of
queue transport. cuPHY exposes `prepareChannel(channel, request)` and
`restoreChannelCurrentTrial(channel)`; cuMAC exposes `prepareChannel(request)`
and `restoreChannelCurrentTrial()`. Callers serialize these operations on the
owning worker context after prior work drains. The driver and legacy public setup
wrappers use the queued `prepare()` and `restoreCurrentTrial()` adapters.
A cuPHY cache hit selects retained storage; successful setup separately publishes
active pipeline bindings. Returning to cached A after B rebinds A. A failed preparation
preserves its originating failure and blocks execution of that channel.
A shared DL worker reports completion only after both its primary DL work and
SSB have completed, including when reference checks are disabled.
CSI-RS can run alone on the downlink worker selected by `--Q`; its slot clock
and completion events do not require a PDCCH workload. Native PDSCH reference
tensors stored as complex f64 are converted directly to complex half, including
rounding each component, without changing the test-vector file.

cuMAC accepts the shared preparation request with a default policy of full setup.
Every enabled workload currently uses full scheduler/inference setup as its
preparation and restoration fallback and reports that resources are not reusable.
Restoring the current trial uses its already selected inputs. An empty preparation
request or a slot mask with no active entries disables the selected cuMAC workload.
Running that successfully prepared disabled workload completes without scheduler
work, with fresh completion and internal slot-clock events for dependent workers.
Enabled cuMAC workloads retain full setup and warmup for each pattern; cuMAC does
not implement the cuPHY metadata/storage cache or warmup reuse.

Build the benchmark in the Aerial container:

```bash
cmake --build build-minimal-arm --target cubb_gpu_test_bench -- -j8
```

Use the corresponding x86 build directory on an x86 host. Local GPU validation
should cover levels 0/1/2, graph and stream execution, identical content under
separate filenames, sample-only changes, configuration-only changes, and A-B-A
pattern restoration. Enable reference checks for the channels under test.

CPU policy compatibility coverage runs without a GPU:

```bash
cd testBenches/perf
python3 -m unittest -v test_setup_policy
```

CPU replay-contract tests are registered with CTest when `ENABLE_TESTS=ON`:

```bash
cmake --build build-minimal-arm --target cubb_setup_replay_test -- -j8
ctest --test-dir build-minimal-arm -R cubb_setup_replay_cpu --output-on-failure
(cd testBenches/perf && python3 -m unittest -v test_setup_policy)
```

The C++ tests can also be configured directly from
`testBenches/cubb_gpu_test_bench/tests` without CUDA or a GPU. They create
synthetic HDF5 fixtures for creation admission, binding transitions, restoration,
unsupported-content fallback, cache eviction and preparation failure.

With cuMAC enabled, `cubb_cumac_preparation_gpu` checks enabled/disabled/re-enabled
execution, all-zero masks, original failure propagation, and fresh completion and
slot-clock events. Build `cubb_cumac_preparation_test` and run its CTest entry;
it skips when a CUDA GPU or the required cuMAC TV payload is unavailable. Set
`ACAR_CUMAC_TEST_VECTOR` to select an equivalent local scheduler TV.
