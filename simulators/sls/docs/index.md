# Overview

**Aerial SLS** is a PyTorch simulator for studying how 5G networks behave at scale. A system-level simulator (SLS) models many **base stations** (antennas on towers and rooftops) and
**user devices** (phones, laptops, and sensors) to measure throughput, fairness, and interference
across a network.

<div class="sls-diagram-light" markdown="1">

![Link-level simulation follows one detailed connection through the radio stack, while system-level simulation models serving links and interference across many cells and users.](img/link-vs-system-level-light.svg)

</div>

<div class="sls-diagram-dark" markdown="1">

![Link-level simulation follows one detailed connection through the radio stack, while system-level simulation models serving links and interference across many cells and users.](img/link-vs-system-level-dark.svg)

</div>

Link-level and system-level simulations answer different questions:

- **Link-level simulation** zooms in on one transmitter and receiver. It models modulation, coding, the
  channel, and bit errors in detail.
- **System-level simulation** zooms out to many cells and users, including interference and the
  **scheduler** that decides who transmits when. It summarizes each radio link with **PHY abstraction**
  instead of simulating every bit.

!!! tip "A quick analogy"
    Link level is a **microscope** on one connection; system level is a **city map** of many connections.
    Use the microscope to design a radio and the map to understand a network.

!!! info "What is PHY abstraction?"
    Bit-by-bit simulation is too slow at network scale. **PHY abstraction** uses a link's signal quality
    (SINR) to predict whether a transmission succeeds. The [Simulation](guide/simulation.md) page explains
    where this fits in.

## Why it matters

An SLS answers questions that one link cannot: How fairly are users served? How much do neighboring cells
interfere? How well does a new **scheduler** perform across a busy network? Aerial SLS is built for these
network-scale experiments.

??? example "Example questions an SLS can answer"
    - If we add more antennas per base station, how much does the **cell-edge** user gain?
    - How does a smarter **scheduler** shift throughput between the busiest and the quietest users?
    - When neighboring cells get crowded, how much does **interference** drag everyone down?

## Where to go next

- **[Quickstart](quickstart.md)** — install the package and run your first simulation.
- **[Simulation](guide/simulation.md)** — configure a run and follow its setup and slot loop.
- **[Introduction](tutorials/walkthrough.ipynb)** — work through the executed CUDA/gpu3gpp experiment and plots.
- **[Glossary](glossary.md)** — short, plain-language definitions of the terms you'll meet.
- **[License](project-license.md)** — Apache 2.0 for NVIDIA-owned code; [third-party notices and license terms](third-party-notices.md).

!!! info "Theme"
    Use the ☀️ / 🌙 toggle in the top bar to switch between light and dark themes.
