# Public API

Import the user-facing API from the package root:

```python
import aerial_sls as sls
```

!!! tip "The modular boundary"
    `Simulation` depends on configuration-block interfaces. A block selects an
    implementation and validates its own options; the simulation orchestrator
    connects the selected algorithms. This separation is what lets a channel,
    scheduler, traffic model, or another block evolve without changing the
    experiment-facing API.

## Quick index

| Task | Objects |
|---|---|
| Compose and run an experiment | [`Simulation`](#simulation), [`SimConfig`](#simconfig) |
| Define geometry | [`Scene`](#scene) |
| Select model blocks | [`Channel`](#channel), [`Csi`](#csi), [`Scheduler`](#scheduler), [`Harq`](#harq), [`Traffic`](#traffic), [`Phy`](#phy) |
| Read outputs | [Results types](results.md) |
| Select device and precision | [Device and dtype](core.md) |

## Orchestration

!!! example "Small portable run"
    ```python
    results = sls.Simulation(
        scene=sls.Scene(num_tiers=0, num_ues_cell=2),
        channel=sls.Channel(backend="native"),
    ).run(num_slots=5)
    ```

### Simulation

::: aerial_sls.api.simulation.Simulation
    options:
      show_root_heading: false
      heading_level: 4

### SimConfig

::: aerial_sls.api.sim_config.SimConfig
    options:
      show_root_heading: false
      heading_level: 4

## Geometry

### Scene

::: aerial_sls.api.scene.Scene
    options:
      show_root_heading: false
      heading_level: 4

## Model blocks

Each object below is a stable user-facing configuration block. Its corresponding
[user-guide page](../guide/simulation.md#component-interfaces) explains the
interface, mathematical model, and current algorithm separately.

### Channel

::: aerial_sls.channel.Channel
    options:
      show_root_heading: false
      heading_level: 4

### Csi

::: aerial_sls.api.csi.Csi
    options:
      show_root_heading: false
      heading_level: 4

### Scheduler

::: aerial_sls.scheduler.Scheduler
    options:
      show_root_heading: false
      heading_level: 4

### Harq

::: aerial_sls.harq.Harq
    options:
      show_root_heading: false
      heading_level: 4

### Traffic

::: aerial_sls.traffic.Traffic
    options:
      show_root_heading: false
      heading_level: 4

### Phy

::: aerial_sls.api.phy.Phy
    options:
      show_root_heading: false
      heading_level: 4

!!! note "Results and lower-level interfaces"
    Result containers have their own [reference page](results.md). Runtime model
    ABCs, mutable state, kernels, and backend factories remain available under
    **Developer reference** while that material is being evaluated.
