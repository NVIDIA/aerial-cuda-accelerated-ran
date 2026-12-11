# channel

Channel model interface, concrete model implementations, and the pluggable
backend seam. See the [Channel](../guide/channel.md) page for conceptual background.

## Interface

The `ChannelModel` ABC and the `ChannelDrop` result type live in
`aerial_sls.channel.model`. Every concrete model implements
`gen_drop()` (TR 38.901 Steps 2–9, once per drop) and
`gen_slot()` (Steps 10–12, per slot).

::: aerial_sls.channel.model

## Native implementation (`channel.native`)

The PyTorch UMa model, supporting CPU and CUDA execution with CPU-owned randomness.

::: aerial_sls.channel.native.uma

## gpu3gpp-backed implementation (`channel.gpu3gpp`)

CUDA model backed by NVIDIA's `gpu3gppchan` package, installed by default on
Linux and Windows. Execution requires a compatible CUDA GPU and driver.

::: aerial_sls.channel.gpu3gpp.channel

## Backend seam & factory

::: aerial_sls.channel.backend
