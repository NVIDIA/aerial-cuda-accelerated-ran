# API Reference

This section separates the stable, experiment-facing API from the lower-level
interfaces used to implement blocks. Start with **Public API** unless you are
extending the simulator itself.

!!! note "Generated from the source"
    Signatures and field descriptions are pulled from source docstrings and type
    hints with [mkdocstrings](https://mkdocstrings.github.io/). The short indices
    and callouts explain where to start; they do not duplicate those definitions.

## Public API

| Page | Use it for |
|---|---|
| **[Simulation and blocks](public.md)** | Constructing `Scene`, `Simulation`, and replaceable model blocks |
| **[Results](results.md)** | Reading tensors, KPIs, scheduler decisions, and plot methods |
| **[Device and dtype](core.md)** | Selecting the shared torch device and precision |

!!! tip "Looking for a parameter?"
    Use the [Parameters](../parameters.md) page for the annotated TOML schema.
    Use the public reference for Python signatures and return types.

## Developer reference

These pages expose runtime interfaces and implementation modules. They are useful
when adding an algorithm, backend, or kernel, but are not required to run an
experiment.

| Area | Module pages |
|---|---|
| Execution and state | [engine](engine.md), [sim](sim.md), [sim_params](sim_params.md), [state](state.md), [frame](frame.md) |
| Geometry and channel | [geometry](geometry.md), [channel](channel.md) |
| Feedback and scheduling | [feedback](feedback.md), [scheduler](scheduler.md), [HARQ](harq.md), [link adaptation](link_adaptation.md) |
| Traffic, receiver, and PHY | [traffic](traffic.md), [receiver](receiver.md), [PHY](phy.md) |
| Configuration and reporting | [loader](loader.md), [memory](memory.md), [report](report.md) |
| Shared numeric helpers | [shared](shared.md) |

!!! warning "Stability"
    Developer interfaces may change as algorithms are split or generalized.
    Import experiment-facing objects from `aerial_sls`, not from these modules.
