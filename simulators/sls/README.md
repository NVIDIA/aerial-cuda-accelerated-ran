# aerial-sls

A **5G downlink system-level simulator for FDD and TDD** in PyTorch — drop UEs across a
multi-cell hexagonal grid, generate TR 38.901 channels, and run a per-slot MU-MIMO
scheduling loop with HARQ, OLLA, and CSI feedback.

Managed with [`uv`](https://docs.astral.sh/uv/), Python ≥ 3.12.
We strongly recommend Python 3.14 free-threaded for parallel scheduling performance.

## Installation

```bash
uv sync                      # create venv + install runtime and development tools
uv run aerial-sls --help     # CLI entry point
uv run pytest -q             # fast offline suite, no GPU needed
```

See the [Quickstart](docs/quickstart.md) for installation and your first simulation.
The repository's `.python-version` selects Python 3.14 free-threaded; a wheel
installation requires you to select the interpreter explicitly.

`uv sync` is the normal contributor setup command. uv installs this project's
default `dev` group automatically, including its lint, test, documentation, and
notebook tools; no `--group dev` flag is needed. Use `uv sync --no-dev` only for
a runtime-only environment.

## Two ways to run

### Python API

```python
import aerial_sls as sls

# "auto" is the default and selects an available backend for UMa.
channel = sls.Channel(backend="auto", model="UMa")
harq = sls.Harq(mode="chase", max_retx=3)
csi = sls.Csi(type="csirs", max_rank=2)
scheduler = sls.Scheduler()
traffic = sls.Traffic(model="nfb")

scene = sls.Scene(num_tiers=1, num_ues_cell=20)  # 7 sites, 21 cells

sim = sls.Simulation(
    scene, channel=channel, harq=harq, csi=csi, scheduler=scheduler, traffic=traffic
)
scene.drop_ues(seed=42, runtime=sim.runtime)
sim.gen_drop(seed=0)
sim.plot_ues(color_by="sinr")

results = sim.run(num_slots=100)
results.summary()  # p5/p50/p95/mean UE + cell throughput
results.plot_throughput_cdf()

# All defaults (automatic channel backend selection):
sls.Simulation().run(num_slots=100).summary()
```

See the executed [Introduction tutorial](docs/tutorials/walkthrough.ipynb)
for a full cell-by-cell tour. Its paired
[`walkthrough.py`](docs/tutorials/walkthrough.py) file is the canonical Jupytext source.

### CLI

```bash
uv run aerial-sls --config params.toml --set channel.backend=native
uv run aerial-sls --set channel.backend=auto --set scene.num_tiers=2 --set simulation.num_slots=200 --seed 7
uv run aerial-sls --config params.toml --device cuda --set runtime.dtype=float32 \
  --set channel.backend=gpu3gpp
```

[`params.toml`](params.toml) is the annotated config schema. `--set section.key=value` overrides
any field and is repeatable.

The [Advanced tutorial](docs/tutorials/baseline_scheduler.ipynb) provides
a complete Python configuration for a small run with full-buffer downlink TDD,
CSI-RS, SRS, MU-MIMO and Chase HARQ.
The default scheduler remains `greedy` (RAT 0).

## Channel backends

Two interchangeable backends, both implementing the same `gen_drop` / `gen_slot` interface:

| Backend | Models | Runtime |
|---|---|---|
| `native` | UMa | CPU or CUDA; CPU RNG |
| `gpu3gpp` | UMa / UMi | NVIDIA GPU |

The default `auto` selector prefers GPU3GPP when CUDA and the package
are available, and otherwise selects native UMa. Pin a concrete backend when
comparing results across machines. UMi always requires GPU3GPP.

On Linux and Windows, project installation includes `gpu3gppchan==0.1.7`
and its CUDA support packages. Its Linux wheels target x86_64 and aarch64 with
glibc 2.34 or newer, so installing aerial-sls on Linux needs glibc 2.34 or
newer. Windows wheels target x86_64. GPU3GPP execution requires a compatible
CUDA 13 GPU and driver. macOS skips these dependencies and uses native UMa
through `auto`.

GPU3GPP generates channels in UE chunks sized from free VRAM. `gen_slot` and
`gen_drop(keep_channel=True)` still support dense all-UE channels and raise
`MemoryError` when those allocations do not fit.

## Precision & device

```bash
# Native CPU/float64 high-precision profile
uv run aerial-sls --config params.toml --set channel.backend=native

# gpu3gpp GPU/float32 profile
uv run aerial-sls --config params.toml --device cuda --set runtime.dtype=float32 \
  --set channel.backend=gpu3gpp
```

From Python, give each simulation its own immutable runtime context:

```python
import torch

import aerial_sls as sls

runtime = sls.RuntimeContext(device="cpu", dtype=torch.float64)
sim = sls.Simulation(runtime=runtime)
```

`Simulation(runtime=None)` selects CUDA when visible, otherwise CPU, with
`float32`/`complex64`. The context is resolved at construction and stays with
that simulation. Separate simulations can use different devices and precisions
in the same process. `RuntimeContext` pairs `float32` with `complex64` and
`float64` with `complex128`; there is no process-wide `configure()` setting.

## Block defaults

| Block | Default | Meaning |
|---|---|---|
| `Channel` | `auto / UMa` | GPU3GPP when available; native otherwise |
| `Harq` | `off` | no retransmissions |
| `Csi` | `perfect` | genie CSI |
| `Scheduler` | `greedy` | RAT 0 non-contiguous greedy PF MU-MIMO |
| `Traffic` | `full_buffer` | always-on data queue |
| `Phy` | `100 MHz / 30 kHz SCS` | link budget and NVIDIA cuPHY EESM abstraction |
| `Scene` | `num_tiers=1` | 7 sites, 21 cells |
| `SimConfig` | `FDD / downlink` | downlink payload in every slot |

## Tests & docs

The initial `uv sync` installs all tools used by these commands:

```bash
uv run ty check                            # check source and test type correctness
uv run pytest -q                           # fast suite; GPU checks skip when CUDA is unavailable
uv run pytest -m slow -n 0                 # integration tests
uv run --group complexity complexipy       # optional advisory complexity check
uv run mkdocs build --strict               # build the docs site
cp LICENSE.txt README.md THIRD_PARTY_NOTICES.md site/
uv run python fern/scripts/prepare_fern.py   # export the hosted Fern documentation
MKDOCS_OFFLINE=true MKDOCS_NAV=navigation.top \
  uv run mkdocs build --strict -d site-offline  # portable site
cp LICENSE.txt README.md THIRD_PARTY_NOTICES.md site-offline/
```

Ty checks source and tests. Source signatures require annotations; tests use
annotations where they clarify fixtures, shared helpers, or interfaces.

The optional `complexity` group pins ComplexiPy 8.0.1 outside the default `dev`
group, so ordinary `uv sync` does not install it. Its advisory CI job reports
production function scores above 20 as GitLab Code Quality findings and allows
merging even when the check fails. Settings live in `[tool.complexipy]`.

On Windows/macOS with free-threaded Python, run the optional check in an isolated
standard-Python environment to use the published wheels without a Rust build:

```bash
uv tool run --python 3.13 --from complexipy==8.0.1 complexipy
```

Docs live under [`docs/`](docs/) — user guide, per-block guides, performance notes.
The same sources generate Fern pages, Python references, and executed tutorials;
see [documentation development and hosting](fern/README.md) for local
preview commands and the standalone CI configuration. The component
`.gitlab-ci.yml` is retained as a standalone reference; the SDK root pipeline
does not include it or deploy Fern previews. Production publication remains disabled.
The portable build bundles assets and search; open `site-offline/index.html`
directly. Its first build needs network access to download assets. Both builds
use `mkdocs.yml` without hooks; leave both variables unset for hosted docs.
Set `MKDOCS_SITE_URL` to the public documentation URL when building for deployment
to generate canonical URLs and a sitemap; local and portable builds can leave it unset.

When distributing the generated site separately from the repository, include the
component `LICENSE.txt`, `README.md`, and `THIRD_PARTY_NOTICES.md` files in the output
directory using the post-build copy commands above. GitLab Pages production and
preview jobs stage these files automatically. Keep the complete output directory,
including asset notices, when creating a portable archive.

## License

NVIDIA-owned project code is licensed under the [Apache License 2.0](LICENSE.txt).
Third-party components retain their applicable copyright notices and licenses;
see [third-party notices](THIRD_PARTY_NOTICES.md).

## Contributions

See the repository [contribution policy](../../CONTRIBUTING.md).

## External materials

NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials.  Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses.  You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.
