# aerial_lls User API

Status: current implemented Python API
Last reviewed: 2026-11-17

## 1. Purpose

aerial_lls provides a typed Python interface for authoring 5G NR scenarios, running
device-backed CPU or GPU reference workflows, inspecting results, and
generating cuPHY/FAPI test vectors. It is the Python migration of 5GModel and
uses typed, explicit authoring while preserving the MATLAB reference's
configuration, numerical, RNG, artifact, and compliance behavior.

The public API is organized into four surfaces:

- `aerial_lls` contains the curated carrier, grid, topology, channel, and scenario
  objects used for normal authoring.
- `aerial_lls.sim` contains advanced session, workflow-driver, error, analysis, and
  leaf-primitive contracts, while preserving the broad compatibility facade.
- `aerial_lls.<channel>.catalogs.gentv` and
  `aerial_lls.<channel>.catalogs.performance` contain MATLAB-compatible case
  catalogs, provenance, execution status, and artifact emission.
- `aerial_lls.runtime` contains immutable execution policy, prepared-plan, CUDA
  graph, batching, telemetry, and analysis-support contracts.

Use `aerial_lls` when authoring a new scenario. Use `Scenario.from_case()` when the
input is an existing case number, or a channel catalog when exact TV filenames
and schemas are required.

The advanced `aerial_lls.sim` surface also exposes the state-owning runtime:
`SimulationSession`, typed channel drivers, normalized MAC/FAPI-to-PHY command
and result objects, concrete UE/link/RU/fronthaul/DU runtime ownership, and an
immutable eager slot dependency graph. These objects are useful for composing
stateful or mixed slots; a channel catalog remains the simpler entry point
for one existing case ID.

The numerical TX, channel, and RX paths run on either CPU or CUDA. CPU execution
uses prepared eager tensor operations; CUDA additionally supports qualified
graph execution. Unsupported combinations fail closed instead of selecting a
nearby test case.

## 2. Environment

Run from the aerial_lls project directory:

```bash
cd <aerial-sdk-root>/simulators/lls
```

For a fresh clone, install the locked Python 3.12 environment with uv:

```bash
uv sync --locked --extra dev
source .venv/bin/activate
```

Activate the environment in each new shell and use `python` for commands:

```bash
source .venv/bin/activate
python -c 'import aerial_lls; print(aerial_lls.__version__)'
```

The editable installation makes `aerial_lls` importable without setting
`PYTHONPATH`.

MATLAB-backed compliance requires MATLAB R2026a with 5G Toolbox and a separate
Engine environment. Create that environment with
`tools/setup_matlab_engine_venv.sh` and keep the main `.venv` active. The
compliance adapter starts its Engine bridge as needed. See the
[command reference](lls_command_reference.md#1-environment) for details.

For temporary outputs, use a disk-backed root such as `/tmp/aerial_lls` or another
filesystem whose free space has been checked. Avoid `/dev/shm` for full TV
campaigns because it is RAM-backed and capacity-limited.

## 3. API support summary

Standalone physical channels have one consistent object API. `N/A` means that
the workload does not define that operation; it is not an unfinished API gate.

| Surface | PUSCH | PRACH | PUCCH | SRS | BFW | SSB | PDCCH | PDSCH | CSI-RS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Typed authoring object | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes |
| Strict `Scenario` YAML | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes |
| `Scenario.run()` | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes |
| Typed GenTV catalog | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes |
| Typed performance catalog | Yes | Yes | Yes | Yes | N/A | N/A | N/A | Yes | N/A |
| Device-backed analysis | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes |
| `SimulationSession` driver | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes |
| Unified CLI | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes |

Composition is represented separately because a mixed slot is an atomic
workflow, not a collection of independently executed channel objects:

| Surface | ULMIX | DLMIX | RUNSIM |
| --- | --- | --- | --- |
| Typed catalog/configuration | Yes | Yes | Yes |
| Strict `Scenario` YAML | Yes | Yes | N/A: schedule API |
| `Scenario.run()` | Yes | Yes | N/A: session schedule |
| Native dependency/state ownership | Yes | Yes | Yes |
| Device-backed analysis | Yes | Yes | Yes |
| GenTV/regression CLI | Yes | Yes | Yes |

The unified CLI surface is broader than the direct object API. See
[`lls_command_reference.md`](lls_command_reference.md) for all DL,
ULMIX, DLMIX, RUNSIM, compliance, and regression commands.

TV emission, MATLAB compliance, and link-level performance are separate
operations. `Scenario.run()` returns an in-memory simulation result; it does
not emit TVs or run MATLAB compliance. A catalog case can emit TVs from its
accepted execution, and a supported case can invoke its own compliance check.
Performance catalogs run frame/SNR sweeps and report receiver metrics. These
operations need separate evidence even when they use the same case ID.

## 4. Execution policies

Direct numerical plans use an immutable `ExecutionPolicy`:

```python
from aerial_lls.runtime import ExecutionPolicy

exact = ExecutionPolicy(
    device="cuda:0",
    fidelity="exact",
    precision="fp64",
    noise_backend="threefry",
)

regression_fast = ExecutionPolicy(
    device="cuda:0",
    fidelity="fast",
    precision="fp64",
    noise_backend="threefry",
    mode="auto",
)

throughput_fast = ExecutionPolicy(
    device="cuda:0",
    fidelity="fast",
    precision="fp32",
    noise_backend="torch",
    mode="graph",
)

cpu_compatible = ExecutionPolicy(
    device="cpu",
    fidelity="fast",
    precision="fp64",
    noise_backend="threefry",
    mode="eager",
)
```

`ExecutionPolicy` and the advanced `BatchAxes` contract intentionally live in
`aerial_lls.runtime`; they are not part of the normal package-root authoring API.
This API organization does not add a backend selector or PyAerial integration.

Current policies are:

| Use | Fidelity | Precision | Noise | Backend/mode |
| --- | --- | --- | --- | --- |
| Direct `Scenario.run()` default | `exact` | `fp64` | `threefry` | automatic |
| Unified GenTV, compliance, and performance regression default | `fast` | `fp64` | `threefry` | `original` |
| Strict MATLAB parity | `exact` | `fp64` | `threefry` | as selected |
| Explicit maximum-throughput experiment | `fast` | `fp32` | `torch` | as selected |

For direct plans, `mode="eager"` selects prepared eager on CPU or CUDA,
`mode="graph"` forces an accepted CUDA graph, and `mode="auto"` uses a
qualified graph on CUDA and eager execution on CPU. `cuda_graph` is a
compatibility spelling for `graph`. The
`compiled` value is reserved but is not accepted by current channel
workflows. A forced graph fails closed if its exact execution signature has no
qualified graph implementation.

The unified CLI has the broader `--backend original|prepared|graph|auto`
choice. `original` is the compatibility implementation and is intentionally
not represented as an `ExecutionPolicy.mode`. It is the default for both the
CLI and programmatic `runRegression()` API. CUDA graph executables are
captured in process for stable device buffers and are not serialized to disk.

`device="auto"` selects CUDA when an available device is visible and otherwise
selects CPU. `device="cpu"` always selects CPU and does not initialize or probe
CUDA. `device="cuda:N"` uses the CUDA index visible to the process. If
`CUDA_VISIBLE_DEVICES=4` is set, physical GPU 4 becomes logical `cuda:0`.
Without that environment variable, use the physical index, such as `cuda:4`.

## 5. Quick start: authored PUSCH scenario

The simplest authored execution uses `Carrier`, `Grid`, `Pusch`, and
`Scenario`:

```python
from aerial_lls import Carrier, Grid, Pusch, Scenario

scenario = Scenario(
    carrier=Carrier(mu=1, n_id_cell=0, n_slot_frame=20),
    grid=Grid(n_re=3276, n_sym=14, n_ant=4, fft_size=4096),
    channels=(
        Pusch(
            allocation_id="pusch-0",
            ue_id="ue-0",
            cell_id="cell-0",
            rnti=0,
            mcs_table=1,
            mcs=1,
            prb=range(0, 273),
            layers=1,
            start_symbol_index=0,
            n_symbols=14,
        ),
    ),
)

result = scenario.run(
    device="cuda:0",
    fidelity="exact",
    precision="fp64",
)

pusch = result.pusch
assert pusch is not None
print(pusch.tb_bits.device)
print(pusch.block_error.device)
```

`tb_bits`, `block_error`, and `bit_errors` remain device tensors. Calling
`.item()`, `.cpu()`, or converting to NumPy is an explicit host synchronization
or transfer:

```python
passed = not bool(pusch.block_error.item())
decoded = pusch.tb_bits.detach().cpu().numpy()
```

Direct `Scenario.run()` supports every typed UL and DL channel, BFW, multiple
allocations, true ULMIX and DLMIX composition, and contiguous multi-slot
schedules through one transactional `SimulationSession`. The PUSCH resolver
applies catalog defaults and authored overrides, so it is not limited to one
hard-coded testcase. Standalone catalog scenarios resolve automatically.

Use `Scenario.from_case(channel, case_id)` as the standard entry point for any
accepted predefined family:

```python
pusch = Scenario.from_case("pusch", 7201)
pdsch = Scenario.from_case("pdsch", 3201)
ulmix = Scenario.from_case("ulmix", 505)
dlmix = Scenario.from_case("dlmix", 100)
```

The older `Scenario.from_ulmix_case()`, `Scenario.from_downlink_case()`, and
`Scenario.from_dlmix_case()` constructors remain compatibility aliases; new
code should use `Scenario.from_case()`.

For an accepted mixed slot, a custom
mixed scenario passes one shared accepted workflow for every allocation via
`Scenario.run(workflows=...)`; partial mappings and independent per-channel
workflows fail closed. `RunResult.execution_slots` and `.allocations` expose
the general result, while the historical one-PUSCH `.pusch` view is preserved.
Direct Scenario execution is the exact FP64/Threefry correctness surface.

A standalone `Bfw` allocation accepts `dependency_tv_dir` when its case
requires previously captured SRS estimates.

### 5.1 Expanded PUSCH authoring

`Pusch` exposes the allocation fields needed to author new configurations
without adding a case-number branch. In addition to MCS, PRBs, layers, and
symbol placement, the object covers:

- BWP and HARQ state: `bwp_start`, `bwp_size`, `redundancy_version`,
  `harq_process_id`, and `new_data_indicator`;
- scrambling and identity: `scid`, `data_scrambling_id`, `pusch_identity`,
  and `rnti`;
- DMRS: type-A position, max length, additional position, scrambling ID,
  configuration type, CDM groups, port, mapping type, and an optional explicit
  zero-based `dmrs_symbol_indices` tuple;
- coding exceptions: the all-or-none `modulation_order`, `target_code_rate`,
  and bit-valued `transport_block_size` triple, plus `pi2_bpsk`; and
- UCI/FAPI fields: `pdu_bitmap`, `harq_ack_bits`, `csi_part1_bits`, and
  `csi_part2_bits`.

The runtime validates field types and structural constraints before preparing
GPU work. Accepted numerical coverage remains configuration-dependent and
fails closed when a combination has not passed its migration gate.

## 6. Topology and radio-link objects

The authoring API can represent explicit gNB, DU, cell, RU, UE, and
directional radio-link identities:

```python
from aerial_lls import (
    AwgnRadioLink,
    Carrier,
    Cell,
    Du,
    Gnb,
    Grid,
    Pusch,
    RadioUnit,
    Scenario,
    Ue,
)

cell = Cell(
    id="cell-0",
    numerology=1,
    physical_cell_id=0,
    grid_size_rb=273,
)
gnb = Gnb(id="gnb-0", antennas=4, cells=(cell,))
ru = RadioUnit(id="ru-0", antennas=4, cell_ids=(cell.id,))
du = Du(
    id="du-0",
    gnb_id=gnb.id,
    cell_ids=(cell.id,),
    radio_unit_ids=(ru.id,),
)
ue = Ue(id="ue-0", antennas=1)
link = AwgnRadioLink(
    ue_id=ue.id,
    cell_id=cell.id,
    radio_unit_id=ru.id,
    snr_db=30.0,
    seed=0,
)

scenario = Scenario(
    carrier=Carrier(),
    grid=Grid(),
    channels=(
        Pusch(
            allocation_id="pusch-0",
            ue_id=ue.id,
            cell_id=cell.id,
            radio_unit_id=ru.id,
        ),
    ),
    gnb=gnb,
    du=du,
    ues=(ue,),
    radio_units=(ru,),
    radio_links=(link,),
)
```

Available directional link specifications are:

- `AwgnRadioLink`
- `TdlRadioLink`
- `CdlRadioLink`

These are immutable authoring values. Mutable channel realization state is
owned by a `SimulationSession`, not by the scenario object.

`Pusch`, `Prach`, `Pucch`, and `Srs` all accept `radio_unit_id`. When topology
objects are present, the allocation's UE, cell, and optional RU must resolve to
one unambiguous directional radio link.

For directly authored non-catalog PUSCH execution, an `AwgnRadioLink` contributes its
`snr_db`, `seed`, `gain`, `cfo_hz`, and `delay_seconds` to the runtime. Direct
TDL/CDL catalog scenarios retain their resolved channel configurations. Custom
TDL/CDL authoring remains capability-gated; use a resolved testcase or
`ScenarioSpec` workflow for combinations without an accepted direct resolver.

## 7. Strict scenario YAML

`Scenario.to_yaml()` writes schema `lls.scenario.v2`, and
`Scenario.from_yaml()` rejects unknown schemas, fields, channels, identities,
and link models:

```python
from aerial_lls import Scenario

scenario.to_yaml("/tmp/aerial_lls/pusch_scenario.yaml")
loaded = Scenario.from_yaml("/tmp/aerial_lls/pusch_scenario.yaml")
```

A minimal file looks like:

```yaml
schema: lls.scenario.v2
carrier:
  mu: 1
  n_id_cell: 0
  n_slot_frame: 20
  sfn: 0
grid:
  n_re: 3276
  n_sym: 14
  n_ant: 4
  fft_size: 4096
  cyclic_prefix: normal
channels:
  - _channel: pusch
    rnti: 0
    mcs: 1
    prb:
      start: 0
      stop: 273
      step: 1
    layers: 1
    mcs_table: 1
    transform_precoding: 0
    start_symbol_index: 0
    n_symbols: 14
    bwp_start: 0
    bwp_size: 273
    redundancy_version: 0
    scid: 0
    data_scrambling_id: 0
    dmrs_type_a_position: 2
    dmrs_max_length: 1
    dmrs_additional_position: 0
    dmrs_scrambling_id: 0
    dmrs_configuration_type: 0
    dmrs_cdm_groups_without_data: 2
    dmrs_port: 0
    dmrs_mapping_type: typeA
    dmrs_symbol_indices: null
    modulation_order: null
    target_code_rate: null
    transport_block_size: null
    pi2_bpsk: false
    harq_process_id: 0
    new_data_indicator: 1
    pdu_bitmap: 1
    harq_ack_bits: 0
    csi_part1_bits: 0
    csi_part2_bits: 255
    pusch_identity: 0
    ue_id: ue-0
    cell_id: cell-0
    radio_unit_id: null
    allocation_id: pusch-0
    slot_offset: 0
```

The version-2 YAML authoring schema supports PUSCH, PRACH, PUCCH, SRS, BFW,
SSB, PDCCH, PDSCH, and CSI-RS allocations, plus the accepted ULMIX and DLMIX
case identities. Schema `lls.scenario.v1` remains readable for legacy PUSCH
files.

## 8. Channel catalog API

The testcase API is the recommended entry point for existing 5GModel case IDs.
Catalog objects resolve configuration in real time and expose provenance and
execution status:

```python
from aerial_lls.pusch.catalogs.gentv import pusch_gentv_case

case = pusch_gentv_case(7202)
print(case.case_id)
print(case.status.state)
print(case.provenance.source_model)
print(case.configs)
print(case.scenario)
```

The catalog separates accepted, blocked, and donor-disabled cases. Calling
`run()` on an unsupported workflow fails with an explicit configuration error.

### 8.1 Generate one PUSCH TV

```python
from pathlib import Path

from aerial_lls.runtime import ExecutionPolicy
from aerial_lls.pusch.catalogs.gentv import pusch_gentv_case

case = pusch_gentv_case(7202)
policy = ExecutionPolicy(
    device="cuda:0",
    fidelity="exact",
    precision="fp64",
    noise_backend="threefry",
)

execution = case.run(policy=policy)
artifacts = case.emit_tv(
    execution,
    Path("/tmp/aerial_lls/pusch_7202"),
)

print(f"detected={execution.detected}")
for path in artifacts.paths:
    print(path)
```

Generated files are placed below the output root's `GPU_test_input/`
directory and preserve MATLAB-compatible YAML, UE cuPHY, gNB cuPHY, and FAPI
schemas.

### 8.2 Run-scoped PUSCH SNR and seed

An existing case can be reused for a reproducible simulation experiment while
changing only link SNR and RNG seed:

```python
case = pusch_gentv_case(7202)

configs = case.runtime_configs(snr_db=18.0, seed=1234)
scenario = case.scenario_with(snr_db=18.0, seed=1234)
execution = case.run(
    policy=policy,
    snr_db=18.0,
    seed=1234,
)
```

These values are run-scoped simulation inputs. They do not mutate the cached
catalog case. An execution with either override cannot be passed to
`emit_tv()`, because a MATLAB-compatible TV must preserve its reference CFG row.
To create a new TV configuration, add and persist a `PuschCfgRow` through the
`PuschConfigBuilder` catalog flow, then execute and emit that catalog case.

### 8.3 Other GenTV catalogs

The same pattern applies to the other accepted channel catalogs:

```python
from aerial_lls.bfw.catalogs.gentv import bfw_gentv_case
from aerial_lls.csirs.catalogs.gentv import csirs_gentv_case
from aerial_lls.pdcch.catalogs.gentv import pdcch_gentv_case
from aerial_lls.pdsch.catalogs.gentv import pdsch_gentv_case
from aerial_lls.prach.catalogs.gentv import prach_gentv_case
from aerial_lls.pucch.catalogs.gentv import pucch_gentv_case
from aerial_lls.srs.catalogs.gentv import srs_gentv_case
from aerial_lls.ssb.catalogs.gentv import ssb_gentv_case

prach = prach_gentv_case(5001)
pucch = pucch_gentv_case(6001)
srs = srs_gentv_case(8001)
bfw = bfw_gentv_case(9000)
ssb = ssb_gentv_case(1001)
pdcch = pdcch_gentv_case(2001)
pdsch = pdsch_gentv_case(3201)
csirs = csirs_gentv_case(4001)
```

Use each object's `status` before execution. Some BFW cases require accepted
SRS/ULMIX dependency state or a dependency TV directory.

### 8.4 Custom ML TV generation

Custom PUSCH channel estimators and BFW coefficient functions use explicit
callable interfaces. They reuse catalog inputs and the standard TV writers,
while the caller supplies and owns the model:

```python
from aerial_lls.regression.ml_tv_generators import gen_ml_tv_bfw, gen_ml_tv_pusch
from ml.bf.example.generate import estimate as beamform
from ml.chest.example.generate import estimate

# Replace these example callbacks with your own estimator or beamformer.
pusch_artifacts = gen_ml_tv_pusch(
    7201, channel_estimator=estimate, device="cpu", output_dir="vectors/chest"
)
bfw_artifacts = gen_ml_tv_bfw(
    9054, beamformer=beamform, device="cpu", output_dir="vectors/bfw"
)
```

These are separate variants of the selected cases, not additions to the
predefined `runRegression` campaign. Keep each variant in its own output
directory and retain the model identity and configuration with the resulting
TVs. See the [channel-estimation interface](channel_estimation_interface.md)
and [BFW interface](bfw_interface.md) for callback shape, supported cases,
dependency rules, and runnable examples.

## 9. PUSCH compliance API

After exact execution, a PUSCH testcase can invoke the accepted MATLAB
compliance adapter:

```python
case = pusch_gentv_case(7202)
execution = case.run(policy=policy)
comparison = case.check_compliance(execution)

if comparison is None:
    print("case uses the donor compliance bypass")
else:
    print(comparison)
```

MATLAB compliance requires the configured R2026a Engine environment. For
multi-worker persistent MATLAB sessions and all channel compliance commands,
use the CLI procedures in the command reference.
Compliance checks the transmitter against MATLAB 5G Toolbox; it does not
qualify receiver channel estimation, equalization, or decoding.

## 10. Performance API

### 10.1 PUSCH performance and BLER sweep

```python
from aerial_lls.runtime import ExecutionPolicy
from aerial_lls.pusch.catalogs.performance import pusch_performance_case

case = pusch_performance_case(7001)
result = case.run(
    frames=2,
    snr_offsets_db=(-1.0, 0.0, 1.0),
    seed=1234,
    policy=ExecutionPolicy(
        device="cuda:0",
        fidelity="fast",
        precision="fp64",
        noise_backend="threefry",
        mode="auto",
    ),
)

for point in result.points:
    print(
        point.case_id,
        point.snr_db,
        float(point.tber.item()),
        float(point.cber.item()),
    )
```

The `.item()` calls above are intentional reporting synchronizations. Keep
metrics as tensors while composing GPU-side analysis.

`result.analysis` provides the same ordered sweep through the common analysis
contract. Its `layout` records the `snr_offset_db` lane order, and
`result.analysis.metric("tber")` returns one device-preserving metric view per
point.

Typed performance lookup is also available through:

- `prach_performance_case(case_id)`
- `pucch_performance_case(case_id, format_type=..., test_mode=...)`
- `srs_performance_case(case_id)`
- `pdsch_performance_case(case_id)`

Channels marked `N/A` in the support table have no corresponding reference
performance workload. Their absence is not an object-API limitation.

PUSCH performance also accepts `legacy_slot_channel=True` when an explicit
MATLAB per-slot channel-reset comparison is required. Continuous channel
state is the direct API default. Unified `runRegression` defaults to legacy
slot compatibility for reference comparison, while `run_perfsim` keeps
continuous channel state and defaults its optimization backend to forced CUDA
graph execution. Group 1 contains the former Group 2 campaign: 37 Release-16
gNB conformance tasks across PUSCH, PUCCH, and PRACH at 100 MHz, numerology
mu = 1, and 4T4R. Group 2 selects 28 PUSCH/PDSCH Mode-7 CDLA cases spanning
known and estimated beamforming with
1-slot and 20-slot SRS updates. Its `required-snr` campaign narrows that catalog to
the seven estimated-channel cases with `srsSlotUpdate = 20`; its search and
post-SNR campaigns retain all 28 cases. Group 3 uses `--campaign required-snr` for 75
characterized two-point TBER boundaries at MCS 0, 3, 6, 9, 12, 15, 18, 21,
24, and 27, and `--campaign estimation-error` for PUSCH Mode-10 measurement
accuracy. The required set excludes the unqualified MCS-27 points for TC7913,
TC7917, and TC7918.
Group 4 covers the PUSCH Mode-11 AWGN BLER boundary.

The Group-2 `mcs-search` application keeps an independent binary MCS bound
for each physical UE, beginning at MCS 13. Its structured result reports each
UE's confirmed MCS and TBER. PDSCH trials additionally report the receiver's
equation-based post-equalizer SNR and an EVM-derived post-equalizer SNR formed
only from occupied DMRS subcarriers on DMRS symbols.
Use `--mcs-scope ue-group` to search one common MCS for the entire UE group;
that MCS qualifies only when every UE has strict TBER `< 0.3`.

## 11. Advanced `SimulationSession` API

`SimulationSession` owns the device runtime, plan cache, topology, clock, RNG
transaction, concrete runtime entities, shared channel state, normalized
control products, dependency graph, and result history across repeated calls.
It is useful when multiple slots must reuse prepared GPU state:

```python
from aerial_lls.runtime import ExecutionPolicy
from aerial_lls.sim import SimulationSession
from aerial_lls.pusch.catalogs.gentv import pusch_gentv_case

case = pusch_gentv_case(7202)
policy = ExecutionPolicy(
    device="cuda:0",
    fidelity="exact",
    precision="fp64",
    noise_backend="threefry",
)

with SimulationSession(policy, ue_count=1) as session:
    first = session.run_pusch(case.workflow)
    second = session.run_pusch(case.workflow)

    print(session.clock.absolute_slot)
    print(session.state_versions)
    print(len(session.results.records))
```

For PRACH, PUCCH, or SRS, register the corresponding workflow driver when
constructing the session. The testcase objects do this automatically and are
preferred unless explicit multi-slot state ownership is needed:

```python
from aerial_lls.sim import PucchWorkflowDriver, SimulationSession
from aerial_lls.pucch.catalogs.gentv import pucch_gentv_case

case = pucch_gentv_case(6001)

with SimulationSession(
    policy,
    ue_count=case.config.ue_count,
    channel_drivers=(PucchWorkflowDriver(),),
) as session:
    execution = session.run_channel("pucch", case.config)
    print(execution.accepted.passed)
    print(session.registered_channels)
```

`PuschWorkflowDriver` is registered by default. A channel name can be
registered only once in a session. BFW is derived PHY state rather than an
over-the-air channel: use `bfw_gentv_case(...).run(...)` for standalone or
dependency-TV execution. Advanced `BfwWorkflowDriver` execution requires the
corresponding committed SRS estimate identities before beam weights can be
published transactionally.

### 11.1 Normalized control products

Every production UL driver enters the session through the typed
`SessionChannelDriver` contract. One accepted scheduler decision produces
correlated UE grants, FAPI configuration/UL-TTI/data requests, a normalized
`PhyDuSlotCommand`, a `PhyDuResult`, and an indication bundle. After a
successful commit, the latest products are available for inspection:

```python
with SimulationSession(
    policy,
    ue_count=case.config.ue_count,
    channel_drivers=(PucchWorkflowDriver(),),
) as session:
    session.run_channel("pucch", case.config)

    control = session.last_slot_control
    command = session.last_phy_du_command
    result = session.last_phy_du_result
    indications = session.last_fapi_indications

    assert control is not None
    assert command is not None
    assert result is not None
    assert tuple(pdu.request_id for pdu in command.commands) == tuple(
        grant.allocation_id for grant in control.grants
    )
```

These values describe the most recently committed slot. A failed transaction
does not publish them or advance the session clock, RNG state, shared state, or
result history.

### 11.2 Eager slot dependency graph

The reference execution order is represented by an immutable
`SlotDependencyGraph`. For UL it records:

```text
UE high-PHY -> UE low-PHY -> directional radio link -> shared PHY-RU
-> RU fronthaul endpoint -> logical fronthaul transport
-> DU fronthaul endpoint -> PHY-DU
```

BFW has an explicit committed-SRS-estimate → BFW-solve dependency. The graph
for the most recently committed slot can be inspected without synchronizing
GPU tensors:

```python
graph = session.last_slot_dependency_graph
assert graph is not None

for node in graph.topological_order():
    owner = (
        None
        if node.owner is None
        else (
            node.owner.kind,
            node.owner.entity_id,
        )
    )
    print(node.node_id, node.channel, node.operation, owner)
```

`EagerSlotExecutor` is the single-stream reference executor for explicit
operation maps. It is an advanced composition utility, not a replacement for
`SimulationSession.run_channel()`.

### 11.3 Mixed uplink transaction behavior

Accepted ULMIX execution now uses one slot schedule and one transaction for all
PRACH, PUCCH, PUSCH, and SRS allocations. Child TX/RX components bind to their
concrete runtime owners, while link propagation, RU aggregation, receive noise,
fronthaul transfer, and RNG traversal occur once in reference order. The
clock, normalized control products, shared estimates, RNG state, and result
history commit only after every allocation succeeds.

The stable end-user entry points for the bounded ULMIX TV catalog remain
`testCompGenTV_ulmix` and `runRegression`; see the command reference. Direct
construction of donor-resolved `UlMixCaseConfig` workflows is currently an
advanced migration interface rather than the general authored `Scenario` API.

`SimulationSession`, `SessionChannelDriver`, normalized control contracts, and
the dependency graph are advanced functional boundaries. Low-level component
binding registries and donor leaf helpers are not general authoring surfaces.
DL, DLMIX, and RUNSIM now execute natively through the same owners.

### 11.4 Prepared eager and CUDA graph execution

`aerial_lls.runtime` exposes the advanced prepared-execution surface:

```python
from aerial_lls.runtime import (
    BatchLayout,
    BatchSpec,
    ExecutionSignature,
    SlotExecutionPlan,
    SweepPlan,
)
```

`ExecutionPolicy.mode` uses the behavior described in section 4. `auto` uses
an accepted graph for an exact `ExecutionSignature`; otherwise it records an
explicit eager selection. Forced `graph` execution raises
`GraphCapabilityError` when the signature has no accepted graph—it never
silently changes configuration or falls back.

`ExecutionSignature` includes the prepared plan, device/compute capability,
arena version, batch layout, deterministic stream assignment, RNG schedule,
trace-storage contract, and implementation version. `TensorArena` provides
sealed named storage and optional double-buffered result views. Execution and
graph caches are bounded and released by `DeviceRuntime.close()`.

Prepared and graph execution are integrated across SSB, PDCCH, PDSCH, CSI-RS,
DLMIX, PUSCH, PUCCH, PRACH, SRS, BFW, ULMIX, and multi-slot RUNSIM. The same
selection mechanism is used by GenTV, supported compliance paths, ordinary
performance, PUSCH BLER, and PUSCH/PDSCH mMIMO. Coverage is qualified per
structural signature, not merely per channel name, so forced graph execution
can still reject a new shape or unsupported option. Persistent FIR, delay,
CFO, fading position, HARQ, RNG, and device-counter state remain owned by the
session or plan across replay. Long simulations stream bounded frame/chunk
state rather than materializing all frames.

Graph telemetry is aggregated across nested channel and component plans; its
capture count is not a count of top-level test cases. Cache strategy is also
plan-specific. For example, Group-2 PDSCH uses two stable graph signatures and
replays them across slots, while PUSCH mMIMO TX currently includes slot and
payload identity in its signature and retains only one runner. The latter can
therefore recapture for each UE-slot even when the overall case remains fully
graph-backed.

Generic sweep expansion preserves serial lane order and provenance:

```python
from aerial_lls.runtime import BatchSpec, SweepPlan

spec = BatchSpec.from_mapping(
    {
        "snr_db": (-3.0, -2.0, -1.0, 0.0),
        "seed": tuple(range(16)),
    }
)
sweep = SweepPlan(
    spec,
    execute_lane=lambda lane: run_one(
        snr_db=lane.value("snr_db"), seed=lane.value("seed")
    ),
)
result = sweep.run()
```

The current public sweep executor is serial-authoritative. A channel may bind
an accepted vectorized layout behind the same `BatchLayout`; lane order, RNG,
state, and result provenance must remain identical. Deterministic multi-stream
resources are likewise opt-in and derived from the accepted dependency graph.

## 12. Common result analysis

Accepted runtime and testcase results expose a read-only, versioned `.analysis`
view. The same contract covers PUSCH, PRACH, PUCCH, SRS, BFW, SSB, PDCCH,
CSI-RS, PDSCH, DLMIX, ULMIX, and RUNSIM results. It discovers device-resident
metrics, received IQ, channel estimates, channel truth, and other tensors
without copying them to the host:

```python
analysis = execution.analysis

for value in analysis.received_iq:
    print(value.name, value.device, value.shape, value.dtype)

for value in analysis.channel_estimates:
    print(value.name, value.device, value.shape)

direct_pusch = scenario.run(device="cuda:0").pusch
assert direct_pusch is not None
block_error = direct_pusch.analysis.metric("block_error")
print(block_error.device, block_error.device_resident)
reported_block_error = block_error.materialize()  # explicit synchronization
```

Metric names are full result paths. `analysis.metric("short_name")` is allowed
when the leaf name is unique; use a key from `analysis.metric_map` if it is
ambiguous. `TensorView.materialize()` explicitly transfers to CPU by default,
while its `.tensor`, `.device`, `.shape`, and `.dtype` properties remain
zero-copy views of the runtime value.

The schemas are `lls.result-analysis.v1`, `lls.metric-view.v1`,
`lls.tensor-view.v1`, and `lls.sweep-analysis.v1`. Performance sweeps retain
their named `BatchLayout` lane order. BER/BLER-style rates are computed on the
producing device when their error and total counters are tensors.

EVM uses the same explicit boundary:

```python
from aerial_lls.sim import evm

evm_view = evm(reference_symbols, observed_symbols)
print(evm_view.rms.value.device)
reported_evm = evm_view.rms.materialize()
```

`reference_symbols` and `observed_symbols` must have identical shapes and be
on the same device. The EVM numerator, denominator, and RMS value remain on
that device until materialized.

## 13. Result and artifact boundaries

The following operations are explicit host or filesystem boundaries:

- `.item()`, `.cpu()`, `.numpy()`, or Python scalar conversion;
- `Scenario.to_yaml()`;
- testcase `emit_tv()`;
- MATLAB compliance;
- CLI reports and CSV/Markdown validators.

Numerical code should not use temporary files to communicate between TX,
channel, and RX. Artifact emission observes a completed result and does not own
the numerical path.

## 14. Errors and fail-closed behavior

The main public exceptions are:

```python
from aerial_lls.sim import (
    CapabilityError,
    ScenarioSchemaError,
    UnsupportedChannelError,
    UnsupportedConfigurationError,
    UnsupportedExecutionModeError,
)
```

Typical causes include:

- a channel or configuration outside the accepted API envelope;
- a scenario with unknown or inconsistent UE/cell/RU/link identities;
- CPU numerical execution;
- an unsupported fidelity/precision/noise combination;
- an unknown YAML schema or field;
- a blocked or disabled testcase; or
- a mixed allocation that has not completed its object-API execution gate.

Advanced session errors also include duplicate driver registration, a slot
spanning unsupported DU/RU scheduling domains, missing committed SRS estimates
for BFW, or a cyclic/incomplete custom dependency graph.

Do not catch these errors to select a nearby case automatically. The caller
must explicitly change the authored scenario or execution policy.

## 15. Included examples

Runnable examples are available under `examples/`:

```text
analyze_result.py
generate_pusch_case.py
generate_prach_case.py
generate_pucch_case.py
generate_srs_case.py
generate_bfw_case.py
generate_pdsch_case.py
run_custom_scenario.py
run_downlink_scenario.py
run_multislot_scenario.py
run_pusch_performance_case.py
run_prach_performance_case.py
run_pucch_performance_case.py
run_srs_performance_case.py
run_pdsch_performance_case.py
run_ulmix_case.py
```

For example:

```bash
CUDA_VISIBLE_DEVICES=4 python examples/generate_pusch_case.py \
  7202 --device cuda:0 \
  --output-root /tmp/aerial_lls/pusch_7202

CUDA_VISIBLE_DEVICES=4 python examples/run_pusch_performance_case.py \
  7001 --frames 2 --snr-offset=-1 0 1 --device cuda:0
```

The performance example's `--snr-offset` accepts one or more space-separated
values. Attach the first negative value with `=`, as in
`--snr-offset=-1 0 1`, so `argparse` cannot interpret it as another option.

## 16. CLI relationship

The Python API and MATLAB-compatible CLIs share the same real-time resolvers and
accepted numerical plans. Use the CLI when you need:

- Level 1/2/3 profiles;
- multi-worker or multi-GPU dispatch;
- full-channel GenTV or compliance;
- multi-case DLMIX/ULMIX campaigns, RUNSIM, or performance pattern 103;
- direct multi-GPU Level-1 dispatch with one worker process per selected GPU;
- persistent MATLAB worker sessions;
- MATLAB-compatible console tables and logs; or
- full artifact comparison reports.

The authoritative commands are documented in
[`lls_command_reference.md`](lls_command_reference.md).
Current MATLAB/aerial_lls validation is recorded in
[`runRegression_validation.md`](runRegression_validation.md),
and current Group-1/2/3/4 graph performance is recorded in
[`run_perfsim_validation.md`](run_perfsim_validation.md).
