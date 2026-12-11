# Parameters

Every run is one set of inputs. The **config blocks** (`Scene`, `Channel`, `Csi`,
`Harq`, `Scheduler`, `Traffic`, `Phy`) are the source of truth. They are lowered to
`SimParams` by `Simulation.build_params()`. The annotated `params.toml`
below is the complete CLI schema and a reproducible reference profile: the loader
resolves these settings into config blocks, but the profile can deliberately choose
a value different from the bare Python constructor default. Invalid active
settings fail explicitly.
Derived quantities (cell counts, RB grids, …) are computed, never set by hand.

!!! abstract "What the default profile models"
    **FDD downlink**, **auto-selected UMa** at **3.5 GHz / 100 MHz**,
    **500 m ISD**, **21 cells × 10 UEs** at 3 km/h, full buffer; **64T**
    base-station / **4R** UE arrays; greedy
    proportional-fair **MU-MIMO** (rank ≤ 2), **HARQ off**, **CSI-RS feedback**,
    **MMSE-IRC** receiver, **EESM** PHY abstraction, and per-subcarrier channel
    granularity. Full-buffer downlink TDD supports SRS signaling even without
    uplink data. Public uplink and bidirectional payload runs remain gated
    pending manual validation. The `baseline` scheduler requires TDD, CSI-RS
    and SRS; see the [runnable example](tutorials/baseline_scheduler.ipynb).

!!! note "Constructor defaults and the reference file"
    Bare Python constructors and `params.toml` both select FDD downlink. `Csi()`
    uses perfect feedback, while the reference file selects CSI-RS, CPU, and
    `float64`; the constructor runtime automatically selects a device and
    `float32`. The reference file retains `tdd_pattern = "DDDSU"`, which the
    loader ignores under FDD; changing only `duplex` to `"TDD"` activates it.
    `SimConfig(duplex="TDD")` selects `DDDSU` when the pattern is omitted.

## The config schema

Omit a key to fall back to that block's Python default. Keys are grouped into named
sections that correspond to config blocks (snake_case). The `[runtime]` section
creates the simulation's immutable `RuntimeContext` (torch device and real dtype).
Omitting it resolves CUDA when visible, otherwise CPU, with `float32`/`complex64`.
The CLI passes this context to `Simulation(runtime=...)`; Python callers can
construct the same context directly. Selecting `float64` pairs it with
`complex128`. These settings belong to one simulation and never change another
simulation's tensors or cached configuration.

`[scheduler].algorithm` selects which scheduler subsection is resolved into
`Scheduler.parameters`. The supported policies are `"greedy"` and `"baseline"`.
The baseline scheduler reads `[scheduler.baseline]`; omitted settings use its defaults.
The greedy policy reads `[scheduler.greedy]`; see the
[greedy parameter reference](reference/scheduler.md#aerial_sls.scheduler.greedy.config.GreedyParameters)
for its settings and defaults.
Both policies resolve their own immutable parameter record.
A file may retain both `[scheduler.greedy]` and `[scheduler.baseline]`, but
settings in an inactive table are neither validated nor retained in the resolved
configuration. Unknown section names and malformed tables are rejected regardless
of the selected policy.

The former flat key `pf_window_slots` belongs under `[scheduler.baseline]`.
`rzf_regularization` belongs under the selected policy's table; both policies
provide their own setting. Flat policy settings are rejected. `max_total_ues`
is a shared scheduler setting and stays directly under `[scheduler]`.
TOML uses named policy tables rather than a generic `[scheduler.parameters]` table.
See the [scheduler configuration examples](guide/scheduler.md#configure-the-scheduler)
for the matching Python migration.

For both policies, `rzf_regularization` is a positive, finite, dimensionless
multiplier of the real trace of the channel Gram matrix. Its default is `0.01`.
Previously, the value was an absolute diagonal loading with default `1e-6`.
Remove an old `1e-6` override or replace it with `0.01` to adopt the new default;
explicit positive values remain accepted but now use the trace scaling.

```toml
--8<-- "params.toml"
```

### TDD pattern

TDD uses a five- or ten-slot `D`/`U`/`S` string. Five-slot patterns repeat once.
`S` currently represents a whole skipped guard slot; symbol-level special-slot
allocation is not implemented. When TDD is selected, the default `DDDSU` pattern
contains three downlink slots, one guard slot, and one uplink slot. Replace the former
`tdd_config = 1` preset by setting `tdd_pattern` directly.

Per-direction results retain the complete wall-clock slot axis and mark inactive
slots with `NaN`. Public TDD runs are currently downlink-only;
uplink and bidirectional runs raise `NotImplementedError` pending manual
validation. See the [Introduction](tutorials/walkthrough.ipynb)
for a runnable example and the correct throughput time basis.

## Setting parameters

=== "Command line"

    The `aerial-sls` console script assembles a config and runs it:

    ```bash
    uv run aerial-sls --config params.toml \
      --set simulation.num_slots=100 --seed 42
    ```

    | Flag | Effect |
    | --- | --- |
    | `--config PATH` | Load this TOML; omitted → block defaults. |
    | `--set section.key=value` | Override one value (the **literal** dotted path; repeatable; value coerced `bool`→`int`→`float`→`str`). |
    | `--seed N` | Shorthand for `--set simulation.seed=N`. |
    | `--device D` | Shorthand for `--set runtime.device=D`. |
    | `--skip-memory-check` | Bypass memory preflight; runtime history-growth checks remain enabled. No TOML key. |

    Precedence (lowest → highest): `defaults < --config < --set < aliases`.

    Nested settings use their full TOML path. For example, change the greedy
    scheduler's throughput-history exponent:

    ```bash
    uv run aerial-sls --config params.toml \
      --set scheduler.greedy.pf_exponent=0.5
    ```

    See the [Advanced tutorial](tutorials/baseline_scheduler.ipynb)
    for the complete configuration and its prerequisites.

=== "Python"

    Construct config blocks and pass them to `sls.Simulation`:

    ```python
    import aerial_sls as sls

    sim = sls.Simulation(
        scene=sls.Scene(num_ues_cell=20),
        sim=sls.SimConfig(
            duplex="TDD",
            direction="dl",
            tdd_pattern="DDDDDDDSUU",
            seed=42,
        ),
    )
    res = sim.run(num_slots=100)
    ```

    See the [Quickstart](quickstart.md) for a minimal Python example.

!!! note "More detail on a parameter?"
    The comments above are the quick reference. For *how* a parameter is used in
    the algorithm, follow it into the code via the [Simulation](guide/simulation.md)
    module map and the API reference.
