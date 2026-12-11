# aerial_lls Software Architecture

Status: current implementation reference

Last reviewed: 2026-11-17

## 1. Purpose and architectural center

aerial_lls is the CPU/GPU Python migration of 5GModel. It retains MATLAB
reference behavior and artifact compatibility where those are part of the
validation contract. Its architecture separates three concerns:

1. **Resolve** authored intent into an immutable, device-free workload.
2. **Execute** that workload with explicit device, plan, state, and transaction
   ownership.
3. **Observe** accepted results to create test vectors, compliance verdicts,
   performance records, logs, and reports.

These are logical boundaries, not mandatory process boundaries. For example,
a compliance observer may run in the numerical worker because the MATLAB
engine is process-local, but it still runs only after numerical acceptance and
cannot change committed simulation state.

The three observation products serve separate workflows. TV emission writes
cuPHY/FAPI inputs, MATLAB compliance checks transmitter behavior, and
performance observers collect receiver metrics over frames and SNR points.
`Scenario.run()` stops at an in-memory accepted result; channel catalog cases
and campaign applications opt into the relevant observers. See the
[user API](lls_user_api.md) and [command reference](lls_command_reference.md)
for those entry points.

```mermaid
flowchart TD
    A["Typed API, strict YAML, catalogs,<br/>launch-pattern generators"]
    R["Block 1: Resolve"]
    C["Campaign or direct execution"]
    S["Block 2: SimulationSession<br/>and SlotExecutor"]
    N["Accepted result + completion<br/>+ storage contract"]
    O["Block 3: Observers"]
    X["TVs, compliance, performance,<br/>logs, reports"]

    A --> R
    R -->|"ResolvedWorkload + ExecutionPolicy"| C
    C --> S
    S --> N
    R -->|"ObservationSpec"| O
    N --> O
    O --> X
```

The architectural center is one accepted-slot path:

- `SimulationSession` owns durable topology, runtime resources, state, and
  lifecycle.
- `SlotExecutor` owns the only schedule/validate/commit algorithm.
- channel drivers own channel-specific request construction, numerical plans,
  state projection, and result assembly.
- observers own all post-acceptance materialization.

Common architecture means a common lifecycle and transaction. It does not mean
that every physical channel shares one configuration type or one numerical
pipeline.

## 2. Source layout and ownership

| Area | Primary ownership |
|---|---|
| [`sim`](../src/aerial_lls/sim) | Typed scenarios, topology, control, scheduling, sessions, mixed slots, and RUNSIM |
| [`runtime`](../src/aerial_lls/runtime) | Execution policy, device context, prepared plans, caches, resources, CUDA graphs, RNG, completion, and observation pipeline |
| channel packages (`pusch`, `pdsch`, `pucch`, etc.) | Channel configuration, workflow, transmitter/receiver algorithms, prepared plans, and catalogs |
| [`regression`](../src/aerial_lls/regression) | Campaign contracts, scheduler, CLI applications, case selection, performance plans, and launch-pattern generation |
| [`artifacts`](../src/aerial_lls/artifacts) | Post-commit HDF5/YAML/FAPI projection and naming |
| [`compliance`](../src/aerial_lls/compliance) | MATLAB-oracle integration and compliance projections |
| [`validation`](../src/aerial_lls/validation) | Cross-implementation TV and result comparison |
| [`interop`](../src/aerial_lls/interop) | Deliberately bounded MATLAB compatibility seams |
| [`data`](../src/aerial_lls/data) and [`catalogs`](../src/aerial_lls/catalogs) | Standards/receiver data, validation oracles, compact authored cases, mixed-channel definitions, and live pattern metadata adapters |

The intended dependency direction is:

```text
authoring/catalogs -> typed resolution -> sim/runtime/channel numerical code
                                      -> accepted-result contracts
                                      -> artifacts/compliance/validation
```

Numerical packages do not write HDF5 files. They may declare deferred artifact
requests, but encoding and filesystem writes are terminal observer operations.
Production numerical code may not import an external model implementation.
MATLAB interoperability is limited to the reviewed conversion, oracle,
authoring, and context boundaries recorded by the architecture exception
inventory.

## 3. Block 1: immutable resolution

### 3.1 Common contract

The common types live in
[`runtime/test_configuration.py`](../src/aerial_lls/runtime/test_configuration.py):

- `TestConfiguration` contains the authored scenario and application.
- `WorkflowPolicy` carries `ExecutionPolicy` and `ObservationSpec` together.
- `ResolvedRunSpec` identifies each run point.
- `ResolvedWorkload` is the pure, device-free execution product.
- `ResolveResult` exposes the two downstream branches: workload/execution to
  Block 2 and observation policy to Block 3.

`ResolvedWorkload` contains a canonical fingerprint and source provenance.
Resolution retains source kind and ordered overrides so two semantically equal
inputs can be compared without preserving mutable authoring objects in the
runtime.

### 3.2 Input paths

`Block1Resolver` converges three source shapes:

| Input | Resolution path |
|---|---|
| Complete typed object | `TypedResolveRequest` |
| Strict request document | `YamlResolveRequest` |
| Named family/case plus ordered overrides | `PredefinedResolveRequest` |

[`ScenarioBlock1Resolver`](../src/aerial_lls/sim/session/scenario_execution.py)
implements these paths for the public `Scenario` model. Unknown YAML fields,
invalid topology, ambiguous radio links, incompatible allocations, and
unsupported predefined families fail before numerical execution.

Legacy SysPar-shaped data is a compatibility product at predefined-case and
RUNSIM ingestion. It is immediately converted to the typed/resolved boundary;
it is not the cross-block architecture.

### 3.3 Scenario and topology

A scenario describes carrier/grid information, gNB/DU/cell/RU/UE entities,
radio links, and physical allocations. Resolution binds every allocation to a
unique route and produces slot-grouped runs. The runtime topology owns stable
entity identities including gNB, DU, cell, radio unit, UE, radio link, and
fronthaul association.

The current execution boundary supports these channel families:

| Direction/type | Workloads |
|---|---|
| Downlink | SSB, PDCCH, PDSCH, CSI-RS |
| Uplink | PRACH, PUCCH, PUSCH, SRS |
| Derived | BFW |
| Composite | DLMIX, ULMIX, RUNSIM logical slots |

### 3.4 Catalogs and launch patterns

Compact source catalogs are Python translations of MATLAB authoring inputs,
not executable frozen simulators. Channel resolvers expand them into typed
semantic cases with an ordered provenance trace.

General RUNSIM and all POC2 launch patterns execute the line-to-line Python
translations in
[`regression/launch_patterns`](../src/aerial_lls/regression/launch_patterns).
PERF-pattern membership, TV ranges, and cell limits are read from the current
MATLAB YAML includes at runtime. DLMIX/ULMIX HARQ YAMLs likewise execute their
translated configuration branches. Generated TV/config/launch-pattern blobs
are not packaged as runtime inputs; packaged case manifests are retained only
as tests or validation oracles.

### 3.5 Block-1 invariants

Block 1 may compute and validate configuration, but it does not own:

- a CUDA context or stream;
- live RNG, HARQ, fading, or receiver state;
- prepared plans, workspaces, graph executables, or completion events; or
- artifact writers and output-directory side effects.

## 4. Block 2: session and slot execution

### 4.1 SimulationSession ownership

[`SimulationSession`](../src/aerial_lls/sim/session/session.py) owns:

- resolved topology and runtime entities;
- one `DeviceRuntime` for its execution policy;
- registered channel drivers;
- prepared plan identities and sealed-session state;
- the immutable committed `SessionStateRoot`; and
- the `SlotExecutor` that advances that root.

The session lifecycle is:

```text
RESOLVED -> PREPARING -> PREPARED -> RUNNING
    ^                         |
    +----------- RESET <------+       -> CLOSED
```

Registration is allowed only before preparation. A sealed session rejects any
plan signature that was not discovered and prepared before the seal.

### 4.2 ExecutionPolicy

[`ExecutionPolicy`](../src/aerial_lls/runtime/policy.py) is immutable and is part of
every plan fingerprint. It defines:

- device;
- exact or fast fidelity;
- fp64 or fp32 precision;
- noise backend;
- native thread count;
- host-numerical compatibility policy;
- original, prepared, graph, or auto optimization backend;
- graph scope and warm-up;
- plan-cache budget; and
- whether graph evidence is mandatory or backend decisions are reported.

Fast fp32 execution forbids host numerical compatibility. Exact execution may
enter only registered compatibility boundaries. This makes a hidden NumPy or
MATLAB numerical fallback a policy violation rather than an implicit slow
path.

The direct `Scenario.run` / `run_scenario` API is intentionally narrower than
the regression CLIs: it requires exact fidelity, fp64, and Threefry, but may
execute on CPU or CUDA. Performance profiles and CUDA-graph qualification are
selected through campaign and runtime APIs.

### 4.3 Channel driver contract

A session channel driver separates five responsibilities:

1. expose workflow metadata and dependency order;
2. build slot control/FAPI and a typed numerical request;
3. resolve or prepare a channel-owned plan;
4. apply the plan and assemble an accepted execution; and
5. project candidate channel/entity/shared state.

The driver does not publish state directly. That is exclusively the slot
executor's job.

Standalone and composite routes are registered as follows:

| Workload | Runtime driver | Transaction unit |
|---|---|---|
| SSB/PDCCH/PDSCH/CSI-RS | downlink channel drivers | one logical slot |
| PRACH/PUCCH/PUSCH/SRS | uplink channel drivers | one logical slot |
| BFW | derived BFW driver | one logical slot after required SRS state |
| DLMIX | common downlink composite driver | all slot contributions atomically |
| ULMIX | ULMIX composite driver | all slot contributions atomically |
| RUNSIM | `RunSimWorkflowDriver` | one resolved RUNSIM logical slot at a time |

### 4.4 The sole slot transaction

[`SlotExecutor`](../src/aerial_lls/sim/session/executor.py) implements the complete
accepted-slot flow:

```mermaid
flowchart TD
    A["Resolve metadata, entities,<br/>dependencies and slot control"]
    B["Begin SlotTransaction from<br/>committed versions and RNG"]
    C["Resolve/prepare plan and pin resources"]
    D["Apply numerical plan"]
    E["Validate RNG, completion,<br/>signature and candidate state"]
    F["Build FAPI result/indications<br/>and result record"]
    G["Swap one SessionStateRoot"]
    H["Publish entity state and<br/>return accepted execution"]
    X["Abort, restore plan/RNG state,<br/>discard completion"]

    A --> B --> C --> D --> E --> F --> G --> H
    C -->|failure| X
    D -->|failure| X
    E -->|failure| X
    F -->|failure| X
```

The candidate state includes clock, results, RNG, channel state, entity/shared
state, FAPI control and indications, PHY-DU command/result, and dependency
graph. Publication is one generation-checked root swap. A failure before that
swap leaves the previously committed root authoritative.

When rollback is disabled for a deliberately one-shot workflow, failure closes
and discards the session instead of pretending it remains reusable.

### 4.5 State and dependency semantics

The committed state is immutable at the session boundary and versioned along
these timelines:

- simulation clock;
- accepted result history;
- RNG position and trace;
- channel-owned persistent state, including HARQ/fading/receiver state; and
- shared entity state such as channel estimates and beam weights.

Mixed slots are dependency graphs of contributions. The graph must be acyclic
and topologically valid before execution. All contributions in a DLMIX or
ULMIX slot commit together; a partial channel success cannot advance the slot.

BFW consumes committed SRS-derived state rather than reaching into a mutable
SRS implementation object. RUNSIM preserves ordered cross-slot evolution by
executing each resolved logical slot through the same transaction owner.

### 4.6 RUNSIM is schedule composition

RUNSIM is not a second simulator hidden behind a monolithic call.

[`sim/runsim/configuration.py`](../src/aerial_lls/sim/runsim/configuration.py)
resolves the authored configuration and finite slot schedule.
[`sim/runsim/executor.py`](../src/aerial_lls/sim/runsim/executor.py) adapts it to one
workflow per logical slot. The native executor dispatches UL and DL
contributions through registered channel owners and never owns the outer
campaign loop.

A one-shot RUNSIM campaign reserves its plan and performs request-dependent
discovery during its only committed execution. An explicitly reusable graph
campaign preflights the entire ordered schedule, restores its state, seals all
resources, and then rejects new resources or graph captures during replay.

## 5. Prepared plans and device-resource ownership

### 5.1 PreparedPlan lifecycle

[`PreparedPlan`](../src/aerial_lls/runtime/plan.py) provides the common numerical
lifecycle:

```text
construct -> prepare -> optional reversible preflight
          -> optional warm-up/capture -> seal -> run/replay -> reset/close
```

Preparation hoists structural work such as tables, mappings, tensor arenas,
child plans, and fixed configuration. It synchronizes at its explicit
preparation boundary and publishes `_prepared` only after measured resources
have been admitted. If preparation fails, the workspace and owned resources
are reset and the plan remains unprepared.

Preflight is for finite reusable workloads. It executes a reversible candidate
to discover request-dependent constants and nested graph signatures, then
restores RNG and persistent numerical state. Deferred artifacts emitted during
preflight are discarded. One-shot workflows may skip preflight to avoid
executing the numerical case twice.

### 5.2 DeviceRuntime

[`DeviceRuntime`](../src/aerial_lls/runtime/device_runtime.py) owns one explicit
device context plus:

- prepared-plan and execution-plan caches;
- a bounded runtime resource registry;
- stream pools and completion-event pool;
- signature capability registry; and
- runtime telemetry.

The plan cache retention limit and total worker resource capacity are distinct
budgets. Plans are keyed by canonical structural signatures including the
execution-policy fingerprint. Active resources are pinned during execution so
budget eviction cannot invalidate an in-flight result.

Workspaces, plans, constants, streams, events, and CUDA graph private pools are
accounted under the worker resource owner. Sealing prevents lazy registration
after a reusable workload has been accepted as ready.

### 5.3 Result lifetime and completion

Numerical submission and host consumption are connected by explicit contracts:

- `CompletionToken` records the readiness dependency.
- `ResultStorageDescriptor` states whether storage is owned, a host snapshot,
  or a workspace-backed view.
- result leases prevent a workspace view from silently outliving the plan
  generation that owns it.

The fast path uses CUDA events/stream dependencies where possible instead of a
blanket device synchronization after every slot. Exact RNG shadow validation
and host-decision boundaries synchronize explicitly when correctness requires
it. Borrowed workspace views may not cross asynchronously into Block 3.

## 6. CUDA graph architecture

### 6.1 Backend meanings

| Backend | Meaning |
|---|---|
| `original` | authoritative untranslated/eager channel path |
| `prepared` | prepared eager execution with reusable structural state |
| `graph` | graph execution is requested and failures are surfaced |
| `auto` | use a registered graph-capable signature; otherwise use the accepted eager path |

`--require-graph` adds an end-to-end qualification rule: a case passes only if
runtime diagnostics contain capture and replay evidence. Graph failure does
not silently satisfy this requirement.

### 6.2 Graph ownership and cache keys

There are two related graph mechanisms:

1. `SlotExecutionPlan` owns an authoritative eager callable and an optional
   `CudaGraphRunner` for a typed execution signature.
2. `execute_channel_graph` provides plan-scoped caches for graphable numerical
   leaves inside larger workflows.

`CudaGraphRunner` captures a fixed tensor-tree structure on a private CUDA
stream, owns stable inputs/outputs and graph memory, copies or validates replay
inputs, and publishes the necessary stream dependency before returning.
Capture failure is fail-closed for the graph backend.

Graph cache lifetime is plan/runtime scoped, not global and not serialized to
disk. A cache key must include every structural value that changes captured
control flow, shape, dtype, device, mapping, or stable pointer requirement.
Consequently, capture count is a property of a workload's signatures—not a
promise of one capture per test case.

### 6.3 Current PDSCH and PUSCH behavior

Prepared PDSCH TX owns separate grid and waveform execution plans. When both
paths are exercised, they produce two stable graph signatures and then replay
those graphs while the payload shape/dtype/device remains fixed. PDSCH RX uses
a structural UEG/shape/derate key in its plan-scoped leaf cache.

PUSCH performance owns separate graph caches for TX, radio/channel, RX
front-end, and decode stages. Its TX key keeps the bounded slot-within-subframe
distinction, redundancy version, payload/CSI shapes, and prepared-DMRS shape;
absolute-slot DMRS is passed as a dynamic graph input. This avoids treating all
frame slots as different executables while retaining real structural
differences.

The general prepared PUSCH TX plan has a stricter key because its UCI payloads
can be stable-pointer inputs: frame-slot index, redundancy version, payload
shape, and optional HARQ/CSI shapes and pointers participate in the signature.
When those values change, that plan resets and recaptures by design. Graph
telemetry reported by performance runs is aggregated across these nested
owners, so a high capture count must be interpreted with per-stage signature
counters rather than compared directly with PDSCH's two-plan TX pattern.

### 6.4 Graph correctness rules

- graph inputs must be CUDA tensors on one device;
- tensor-tree structure, shape, dtype, and device are fixed after capture;
- stable-input plans also require unchanged data pointers;
- graph runners are thread-owned and never shared across worker processes;
- RNG-aware graphs must restore graph-safe generator state during preparation;
- a rejected candidate resets graph state when replay could have mutated
  private persistent buffers; and
- sealed reusable RUNSIM execution may not create new graph/resource entries.

## 7. Campaign orchestration

### 7.1 CampaignPlan

[`regression/campaign.py`](../src/aerial_lls/regression/campaign.py) defines the
common command-layer contract. Each immutable `CampaignWorkItem` contains:

- identity, stage, channel, kind, and presentation index;
- resolved input and `ExecutionPolicy`;
- `SweepSpec`, `CaptureSpec`, and `AcceptanceSpec`;
- dependency, affinity, and resource-class declarations;
- a pickle-stable numerical adapter reference; and
- selected Block-3 observer references.

`CampaignPlan` validates unique identities/presentation order and rejects
unknown or cyclic dependencies before scheduling.

### 7.2 Scheduler and GPU workers

`CampaignScheduler` is the common dependency, process/GPU, observation, and
cancellation owner. Numerical cases execute in persistent spawn-based workers.
CPU generator nodes use a separately owned serialized process because legacy
authoring code may touch shared catalogs; they may overlap the GPU queue.

The GPU scheduler uses requested worker count, selected GPU IDs, affinity, and
memory estimates. Direct campaigns and `run_perfsim` normally use one CUDA
context per GPU. Unified `runRegression` defaults to eight workers on four
least-loaded GPUs with two contexts per GPU and permits an explicit
`--contexts-per-gpu` override. Extra contexts increase allocator, plan, and
graph-pool pressure.

Every independent campaign item resets the compatibility RNG at its transaction
boundary. Stateful frames, HARQ attempts, slots, and SNR points grouped inside
one item retain their declared continuous or legacy-slot-reset evolution.

### 7.3 Ordering and parallelism

The current CLIs preserve authored high-level order while parallelizing cases:

- `runRegression` executes one `(mode, channel)` unit at a time; cases within
  that unit run concurrently.
- `run_perfsim` executes one performance family at a time; cases within the
  family run concurrently.
- workers are recycled at explicit mode boundaries when allocator/graph state
  must not leak into the next independent campaign.
- outputs are projected in presentation order, independent of worker completion
  order.

GenTV and compliance are separate numerical outcomes even under
`runRegression --mode all`. They can share the adapter protocol and persistent
worker infrastructure without making compliance a side effect of GenTV.

### 7.4 Performance campaigns

[`regression/performance_campaign.py`](../src/aerial_lls/regression/performance_campaign.py)
adapts PUSCH, PUCCH, PRACH, PDSCH, SRS, and mixed performance tasks to the same
campaign contract. A performance work item owns its complete stateful sweep and
returns host-only points, measured values, diagnostics, and acceptance data.

Fixed-offset, margin-regression, and adaptive-margin searches are authoring
strategies over the same execution adapters. Acceptance is distinct from graph
qualification: threshold success cannot mask missing required graph evidence.

## 8. Block 3: observation and materialization

### 8.1 AcceptedResultPipeline

[`AcceptedResultPipeline`](../src/aerial_lls/runtime/observation_pipeline.py) is a
bounded, backpressured queue with role-specific persistent thread pools for:

- test-vector projection;
- compliance;
- performance aggregation; and
- logging/reporting.

Before enqueueing asynchronous work, the pipeline either materializes an
immutable host snapshot after the completion token or verifies that the
device-backed result has safe owned storage. Each submission returns a receipt
containing observer values, failures, queue time, and observer time.

Observer failure is not numerical rollback. The slot was already accepted;
the observer receipt reports its own failure without mutating the simulation
root or re-entering numerical execution.

### 8.2 Test-vector artifacts

Channel code captures typed deferred artifact requests at accepted numerical
boundaries. The artifact layer then owns:

- legacy-compatible HDF5/FAPI encoding;
- mixed-channel composition;
- file naming and optional-output policy;
- YAML/config snapshots; and
- terminal filesystem writes.

PUSCH's writer-independent ULPIA receiver layouts are projected by the typed
[`PuschReceiverArtifactProjection`](../src/aerial_lls/pusch/artifact_projection.py).
Both RUNSIM FAPI capture and terminal PUSCH writers consume that value. This
keeps shared projection math below the `sim` and `artifacts` layers without
giving the numerical path an HDF5 dependency.

DLMIX/ULMIX support data and combined configuration artifacts have distinct
ownership. This prevents a channel numerical plan from also becoming the
schema and file-lifecycle owner.

ULMIX uses a CPU-owned deferred artifact projection at the Block-2 boundary.
After the accepted result is snapshotted, the GPU worker can admit its next
case while the bounded test-vector observer pool renders the prior case. Mixed
UL FAPI composition and multi-UE PUSCH aggregation operate on typed root-
dataset documents: PRACH, PUCCH, PUSCH, and SRS contribute NumPy-backed
datasets directly, and only the final combined document is serialized to
HDF5. Per-channel and per-PDU temporary HDF5 images are not part of this path.

### 8.3 Compliance and validation

Compliance consumers compare an accepted result against the selected oracle
and tolerances. The MATLAB engine remains a Block-3 dependency even when the
consumer is executed in the same process as the case to avoid transporting a
second full waveform.

Cross-implementation validation under [`validation`](../src/aerial_lls/validation)
compares MATLAB and aerial_lls artifacts semantically rather than treating
directory file count alone as correctness. Current full-regression results and
per-channel runtime comparisons are recorded in
[`runRegression_validation.md`](runRegression_validation.md). Current graph
performance-simulation results are recorded in
[`run_perfsim_validation.md`](run_perfsim_validation.md).

## 9. Public entry points

### 9.1 Scenario API

Use the typed `Scenario` API for programmatic, exact CPU or CUDA simulation. It
is the narrowest public surface and returns `RunResult` / slot execution
results with analysis helpers. Custom workflows may be supplied at the typed
allocation boundary.

### 9.2 Regression CLI

`python -m aerial_lls.test.runRegression` is the full GenTV/compliance/performance
regression interface. It owns level/channel/mode selection, worker/GPU policy,
output directories, execution fidelity, and optimization backend.

### 9.3 Performance CLI

`python -m aerial_lls.test.run_perfsim` is the standards-oriented performance
campaign interface. Its operational defaults are fast/fp32/Torch noise with
the graph backend; it supports groups 1-4, channel/family/case selection,
frame-plan overrides, and margin searches.

### 9.4 Compatibility facades

Legacy function names remain narrow adapters where external scripts depend on
them. They must resolve into the common typed/campaign/session paths; they are
not authorization for parallel transaction owners or external-model numerical calls.

See [`lls_user_api.md`](lls_user_api.md) for public Python examples and
[`lls_command_reference.md`](lls_command_reference.md) for current command
syntax and defaults.

## 10. Architectural invariants

These governing rules are executable contracts in the architecture and source
governance test suites.

1. **One resolution boundary.** Typed, YAML, and predefined inputs converge on
   `ResolveResult` with provenance and policy.
2. **One slot transaction owner.** All standalone, mixed, derived, and RUNSIM
   logical slots publish through `SlotExecutor`.
3. **Atomic publication.** Clock, RNG, result, channel, and entity/shared state
   advance in one generation-checked root swap.
4. **Channel-specific numerical ownership.** Drivers and plans own algorithms;
   the session owns lifecycle, not channel math.
5. **Explicit device ownership.** Contexts, streams, workspaces, events, plans,
   graphs, and caches belong to a session/worker.
6. **Bounded resources.** Cache retention and worker capacity are measured,
   accounted, evictable, and sealable.
7. **Fail-closed optimization.** Forced graph mode and fast host-boundary policy
   do not silently fall back.
8. **Explicit result lifetime.** Completion and storage contracts govern when
   accepted outputs may cross threads or be reused.
9. **Post-acceptance observation.** Artifact, compliance, performance, and log
   consumers cannot mutate committed numerical state.
10. **Compatibility is isolated.** Mutable SysPar, MATLAB engines, artifact ABI
    conversion, and legacy writers remain at named boundaries.
11. **Authored order is stable.** Scheduler concurrency may change completion
    order but not report presentation order or declared dependency order.
12. **RUNSIM composes native owners.** Its outer loop is a resolved sequence of
    common slot transactions.

## 11. Known constraints and non-goals

- aerial_lls numerical execution supports CPU eager and CUDA eager/graph execution.
  CPU execution is a correctness and portability path, not a claim of CUDA-like
  throughput.
- The direct Scenario API deliberately exposes only the exact fp64/Threefry
  contract. Fast and graph profiles are campaign/runtime concerns.
- Not every channel has identical graph granularity. Signature counts must be
  interpreted per plan and stage.
- PUSCH graph recapture is valid when a key contains changed slot, RV, tensor
  structure, or stable UCI pointers. Reducing captures requires changing the
  dataflow so those values become safe dynamic inputs, not weakening the key.
- Some exact compatibility workflows still require explicit host numerical
  boundaries. Fast fp32 execution rejects them.
- MATLAB-compatible artifact schemas remain supported outputs; native
  internal result types do not need to mirror those mutable containers.
- Campaign parallelism is intentionally case-level. Slots within a stateful
  case remain ordered.
- Direct campaigns and `run_perfsim` default to one context per GPU. Unified
  `runRegression` defaults to two contexts per GPU; any other density is an
  explicit throughput/memory tradeoff.
