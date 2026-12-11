# Aerial LLS

`aerial_lls` is the CPU- and GPU-capable Python migration of 5GModel. The
distribution is named `aerial-lls`; Python imports use `aerial_lls`. It provides
5G NR reference models, test-vector (TV) generation, MATLAB-backed transmitter
compliance checks, and link-level performance simulation. The
[Fern documentation](fern/README.md) covers physical channels and model details.

TV generation, compliance, and performance answer different questions. TV
output is an input artifact for another implementation; compliance compares
the model transmitter with MATLAB 5G Toolbox; performance measures receiver
behavior over frames and SNR points. Passing one workflow does not imply the
others pass.

## Install

Use Python 3.12 and [uv](https://docs.astral.sh/uv/getting-started/installation/).
From the SDK repository root:

```bash
cd simulators/lls
uv sync --locked --extra dev
source .venv/bin/activate
python -m aerial_lls.test.runRegression --help
python -m aerial_lls.test.run_perfsim --help
```

Run the commands below from `simulators/lls` with this environment active. TV
generation and CPU performance runs do not require MATLAB or a GPU. CUDA is
needed for graph execution and the complete performance-level suites. Use a
disk-backed output directory with enough free space for large TV campaigns.

MATLAB-backed compliance additionally requires MATLAB R2026a with 5G Toolbox.
Set up its separate Python Engine environment once:

```bash
tools/setup_matlab_engine_venv.sh
```

Keep the main `.venv` active; the compliance runner starts the Engine bridge
itself. See the [command reference](docs/lls_command_reference.md) for setup
details, including optional binary fixtures and device selection.

## Naming and stored artifacts

Serialized scenarios and reports use `lls.*` schema identifiers. Runtime
environment switches use `LLS_*`, and public authoring errors derive from
`aerial_lls.sim.LLSError`. The SDK TV-generation helper is `make_tvs.sh`.

This naming update changes serialized identifiers and channel-estimation RNG
namespaces. Regenerate or convert saved artifacts before loading, and regenerate
campaign outputs when comparing seeded runs across this change.

## Choose a workflow

| Goal | Entry point | Output |
|---|---|---|
| Generate a predefined TV campaign | `python -m aerial_lls.test.runRegression --mode gentv` | H5 TVs under `GPU_test_input/` |
| Generate or check one channel case | `python -m aerial_lls.test.testCompGenTV_<channel>` | Case TVs or compliance log |
| Run a predefined compliance campaign | `python -m aerial_lls.test.runRegression --mode compliance` | MATLAB comparison results |
| Run a performance campaign | `python -m aerial_lls.test.run_perfsim` | Per-case metrics, logs, and optional JSON |
| Run a customized configuration | `Scenario` or a channel catalog case | In-memory result; catalog cases can also emit TVs |

`runRegression --mode all` runs GenTV, compliance, and performance in sequence.
GenTV and compliance are separate executions. Its levels select cases as
follows:

| Level | Selection |
|---:|---|
| 3 | Small representative sample (about 1%) |
| 2 | Larger representative sample (about 10%) |
| 1 | Compact catalog campaign |
| 0 | Full catalog campaign |

Level 0 expands Level 1 to the full GenTV, compliance, and performance
selectors. The `run_perfsim` levels described below select different
performance campaign suites. See the [command reference](docs/lls_command_reference.md)
for supported channel names, case selectors, and complete options.

## Generate test vectors

Run a Level 3 campaign on CPU:

```bash
python -m aerial_lls.test.runRegression \
  --level 3 --channel all --mode gentv \
  --device cpu --workers 1 --backend original \
  --workdir /tmp/aerial-lls/level3-gentv \
  --output /tmp/aerial-lls/level3-gentv/run.log
```

For one PUSCH case, use its channel runner:

```bash
python -m aerial_lls.test.testCompGenTV_pusch 7202 \
  --mode genTV --device cpu \
  --output-root /tmp/aerial-lls/pusch-7202
```

A case can produce multiple H5 files, including UE, gNB cuPHY, and gNB FAPI
artifacts. Record the case ID, configuration, execution policy, and output
directory when sharing TVs. For GPU runs, use `--device cuda:N`, or let
`--device auto` choose CUDA when available. Campaign commands also support
`--gpu-ids least-loaded`; this selects from currently eligible GPUs but does
not reserve them.

### Compare with MATLAB-generated TVs

Run the same level and channel selection in `5GModel/nr_matlab` to create a
reference directory. For example, from `simulators/lls`:

```bash
cd ../../5GModel/nr_matlab
/usr/local/MATLAB/R2026a/bin/matlab -batch \
  'startup; runRegression2( ...
      Level=3, Channel="all", Mode="gentv", ...
      Workers=32, ThreadsPerWorker=0, ...
      WorkDir="/tmp/aerial-lls/matlab-level3", ...
      Output="/tmp/aerial-lls/matlab-level3/run.log");'
cd ../../simulators/lls
```

Compare the generated artifacts:

```bash
python -m aerial_lls.test.validate_runregression \
  --mode gentv --fidelity exact \
  --reference /tmp/aerial-lls/matlab-level3/GPU_test_input \
  --candidate /tmp/aerial-lls/level3-gentv/GPU_test_input \
  --output /tmp/aerial-lls/level3-gentv/validation.csv
```

This compares the nonempty inventories provided. For complete Level 1
qualification, generate matching Level 1 outputs and add
`--acceptance-level 1` to check the packaged campaign inventory as well.
See the [runRegression validation report](docs/runRegression_validation.md)
for prior comparison results.

## Check MATLAB compliance

After setting up MATLAB Engine, run one PUSCH transmitter compliance case:

```bash
python -m aerial_lls.test.testCompGenTV_pusch 7202 \
  --mode testCompliance --compliance-backend matlab \
  --device cpu --execution exact --precision fp64 \
  --noise-backend threefry \
  --output /tmp/aerial-lls/pusch-7202-compliance.log
```

For a predefined Level 3 campaign:

```bash
python -m aerial_lls.test.runRegression \
  --level 3 --channel all --mode compliance \
  --device cpu --workers 1 --backend original \
  --workdir /tmp/aerial-lls/level3-compliance \
  --output /tmp/aerial-lls/level3-compliance/run.log
```

Each compliance worker uses a MATLAB Engine process. For small CPU campaigns,
start with one worker and increase the count only after measuring on the
available host. Compliance is a transmitter reference check; it does not
qualify receiver channel estimation, equalization, or decoding.

## Simulate link performance

`run_perfsim` organizes predefined studies into four groups:

| Group | Study |
|---:|---|
| 1 | 3GPP gNB conformance cases across PUSCH, PUCCH, and PRACH |
| 2 | 64TR mMIMO PDSCH and PUSCH |
| 3 | 4TR PUSCH measurement cases |
| 4 | 1TR AWGN PUSCH BLER cases |

Preview a level suite before running it:

```bash
python -m aerial_lls.test.run_perfsim --level 2 --dry-run
```

The performance Level 2 suite covers Groups 1 and 4; Level 1 adds selected
Groups 2 and 3 campaigns, and Level 0 runs all documented campaigns. These
complete suites use CUDA graph execution with fast/FP32/Torch numerical policy.
Run one with a persistent output directory:

```bash
python -m aerial_lls.test.run_perfsim \
  --level 2 --workers 4 --gpu-ids least-loaded \
  --level-output-dir /tmp/aerial-lls/perfsim-level2
```

For a small CPU workflow check, run a single Group 1 case with one frame:

```bash
python -m aerial_lls.test.run_perfsim \
  --test-group 1 --campaign required --channel pusch --case 7004 \
  --frames 1 --device cpu --workers 1 \
  --backend original --execution exact --precision fp64 \
  --noise-backend threefry \
  --output /tmp/aerial-lls/pusch-7004-perf.log \
  --result-json /tmp/aerial-lls/pusch-7004-perf.json
```

One frame checks the workflow, but its error rate is not a statistical
qualification. For results, record the campaign, case IDs, SNR points, frames,
error counts, numerical policy, and device. The
[performance validation report](docs/run_perfsim_validation.md) documents
qualified campaigns and their acceptance rules.

## Use the Python API

`Scenario` runs an authored configuration or a predefined case in memory:

```python
from aerial_lls.sim import Scenario

scenario = Scenario.from_case("pusch", 7202)
result = scenario.run(device="cpu", fidelity="exact", precision="fp64")
```

`Scenario.run()` returns a simulation result; it does not automatically write
TVs or perform MATLAB compliance. For a catalog TV case, use its emission API:

```python
from pathlib import Path

from aerial_lls.pusch.catalogs.gentv import pusch_gentv_case
from aerial_lls.runtime import ExecutionPolicy

case = pusch_gentv_case(7202)
policy = ExecutionPolicy(
    device="cpu", fidelity="exact", precision="fp64", noise_backend="threefry"
)
execution = case.run(policy=policy)
artifacts = case.emit_tv(execution, Path("vectors/7202"))
```

An accepted catalog case also exposes `case.check_compliance(execution)` when
MATLAB compliance is configured. To change an authored scenario, build its
carrier, grid, and channel allocations through the
[user API](docs/lls_user_api.md). For custom ML channel estimation and ML
beamforming TV generation, see the
[channel estimation interface](docs/channel_estimation_interface.md) and
[beamforming interface](docs/bfw_interface.md), with runnable examples in
[ML ChEst](ml/chest/example/README.md) and [ML BF](ml/bf/example/README.md).

## More information

- [Documentation index](docs/README.md) — guides and validation records by purpose.
- [Command reference](docs/lls_command_reference.md) — all CLI options and output paths.
- [User API](docs/lls_user_api.md) — authored scenarios and catalog cases.
- [Software architecture](docs/lls_software_architecture.md) — execution and package structure.
- [Test guide](tests/README.md) — developer checks and test suites.
- [Wheel verification tool](tools/verify_standalone_install.py) — standalone installation smoke check.
