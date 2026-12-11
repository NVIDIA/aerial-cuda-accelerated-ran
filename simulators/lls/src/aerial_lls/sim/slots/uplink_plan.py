# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Channel-neutral GPU composition kernel for one mixed uplink slot."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from aerial_lls.channel import (
    add_awgn,
    add_awgn_torch,
    apply_cdl_channel,
    apply_cdl_channel_per_symbol,
    apply_flat_channel,
    apply_time_impairments,
)
from aerial_lls.runtime import (
    DeviceContext,
    ExecutionPolicy,
    PreparedPlan,
    RuntimeTelemetry,
    ThreefryStream,
    UplinkOwnerComponents,
    numerical_stage,
)
from aerial_lls.sim.slots.stages import (
    ChannelRxInput,
    ChannelTxOutput,
    RadioLinkOutput,
    RuAggregate,
    UeComposedSignal,
    uplink_fronthaul_transfers,
)

RECEIVER_ORDER = ("srs", "pucch", "prach", "pusch")

# Bound the largest temporary created while projecting a compatible flat-link
# batch.  This is intentionally independent of the currently free device
# memory so the launch partition remains deterministic across runs.
_FLAT_CHANNEL_BATCH_MAX_PROJECTED_BYTES = 2 * 1024**3


@dataclass(frozen=True, slots=True)
class MixedUlLink:
    link_id: str
    ue_id: str
    radio_unit_id: str
    matrix: torch.Tensor
    gain: float = 1.0
    delay_seconds: float = 0.0
    cfo_hz: float = 0.0
    sample_period_seconds: float = 0.0
    channel_config: object | None = None
    channel_realization: object | None = None


@dataclass(frozen=True, slots=True)
class MixedUlPlanConfig:
    case_id: int
    allocation_channels: tuple[tuple[str, str], ...]
    links: tuple[MixedUlLink, ...]
    snr_db: float
    receive_rng_seed: int
    receive_rng_offset: int
    fast_noise_rng_seed: int | None = None
    radio_unit_id: str = "ru-0"
    regular_grid_overwrite_order: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        ids = [value[0] for value in self.allocation_channels]
        if not ids or len(ids) != len(set(ids)):
            raise ValueError("mixed UL allocations require unique nonempty IDs")
        if any(
            channel not in RECEIVER_ORDER for _, channel in self.allocation_channels
        ):
            raise ValueError("mixed UL contains an unsupported receiver channel")
        if not self.links or len({link.ue_id for link in self.links}) != len(
            self.links
        ):
            raise ValueError("mixed UL requires exactly one radio link per UE")
        if any(link.radio_unit_id != self.radio_unit_id for link in self.links):
            raise ValueError("one mixed UL plan currently targets one radio unit")
        if self.receive_rng_offset < 0:
            raise ValueError("mixed UL receive RNG offset must be nonnegative")
        if len(self.regular_grid_overwrite_order) != len(
            set(self.regular_grid_overwrite_order)
        ) or any(
            channel not in RECEIVER_ORDER
            for channel in self.regular_grid_overwrite_order
        ):
            raise ValueError(
                "mixed UL overwrite order requires unique supported channels"
            )


@dataclass(frozen=True, slots=True)
class MixedUlPlanInput:
    tx_outputs: tuple[ChannelTxOutput, ...]


@dataclass(frozen=True, slots=True)
class MixedUlPlanResult:
    tx_outputs: tuple[ChannelTxOutput, ...]
    ue_signals: tuple[UeComposedSignal, ...]
    link_outputs: tuple[RadioLinkOutput, ...]
    ru_aggregate: RuAggregate
    rx_inputs: tuple[ChannelRxInput, ...]
    rng_final_offset: torch.Tensor

    @property
    def analysis(self):
        from ..analysis import analyze_result

        return analyze_result(self, channel="ulmix")


def _sum_optional(values: list[torch.Tensor]) -> torch.Tensor | None:
    if not values:
        return None
    result = values[0].clone()
    for value in values[1:]:
        if value.shape != result.shape or value.dtype != result.dtype:
            raise ValueError(
                "mixed UL tensors in one domain must share shape and dtype"
            )
        result.add_(value)
    return result


def _compose_regular(
    outputs: list[ChannelTxOutput], overwrite_order: tuple[str, ...]
) -> torch.Tensor | None:
    values = [value.regular_grid for value in outputs if value.regular_grid is not None]
    if not values or not overwrite_order:
        return _sum_optional(values)
    first = values[0]
    result = torch.zeros_like(first)
    overwrite = set(overwrite_order)
    additive = [
        value.regular_grid
        for value in outputs
        if value.regular_grid is not None and value.channel not in overwrite
    ]
    if additive:
        result.copy_(_sum_optional(additive))
    for channel in overwrite_order:
        for output in outputs:
            value = output.regular_grid
            if value is None or output.channel != channel:
                continue
            if value.shape != result.shape or value.dtype != result.dtype:
                raise ValueError(
                    "mixed UL overwrite tensors must share shape and dtype"
                )
            result = torch.where(value != 0, value, result)
    return result


def _apply_flat_channel_batch(
    transmit_grids: list[torch.Tensor],
    channel_matrices: list[torch.Tensor],
    gains: list[float],
) -> tuple[torch.Tensor, ...]:
    """Apply compatible flat links in bounded launch batches.

    The spatial reduction deliberately matches :func:`apply_flat_channel`'s
    left-to-right accumulation.  Callers retain the original UE order when
    they unpack the chunks, so batching does not change RU accumulation order.
    """

    if not transmit_grids or not (
        len(transmit_grids) == len(channel_matrices) == len(gains)
    ):
        raise ValueError("flat-channel batches require equally sized inputs")
    first_grid = transmit_grids[0]
    first_matrix = channel_matrices[0]
    if any(
        grid.shape != first_grid.shape
        or grid.dtype != first_grid.dtype
        or grid.device != first_grid.device
        for grid in transmit_grids[1:]
    ) or any(
        matrix.shape != first_matrix.shape
        or matrix.dtype != first_matrix.dtype
        or matrix.device != first_matrix.device
        for matrix in channel_matrices[1:]
    ):
        raise ValueError("flat-channel batch members must be compatible")
    if first_grid.shape[-1] != first_matrix.shape[0]:
        raise ValueError("transmit antenna count does not match the channel")

    projected_bytes_per_link = (
        first_grid[..., :1].numel() * first_matrix.shape[1] * first_grid.element_size()
    )
    chunk_size = max(
        1,
        min(
            len(transmit_grids),
            _FLAT_CHANNEL_BATCH_MAX_PROJECTED_BYTES // max(1, projected_bytes_per_link),
        ),
    )
    results: list[torch.Tensor] = []
    for start in range(0, len(transmit_grids), chunk_size):
        stop = min(start + chunk_size, len(transmit_grids))
        grids = torch.stack(transmit_grids[start:stop])
        matrices = torch.stack(channel_matrices[start:stop])
        row_shape = (
            (stop - start,) + (1,) * (first_grid.ndim - 1) + (first_matrix.shape[1],)
        )
        projected = grids[..., :1] * matrices[:, 0, :].reshape(row_shape)
        for layer in range(1, first_matrix.shape[0]):
            contribution = grids[..., layer : layer + 1] * matrices[
                :, layer, :
            ].reshape(row_shape)
            projected.add_(contribution)
            del contribution
        gain_shape = (stop - start,) + (1,) * first_grid.ndim
        projected.mul_(
            torch.as_tensor(
                gains[start:stop],
                dtype=first_grid.real.dtype,
                device=first_grid.device,
            ).reshape(gain_shape)
        )
        results.extend(projected.unbind(0))
    return tuple(results)


def _group_mixed_ul_transmit_outputs(plan: MixedUlSlotPlan, inputs):
    """Validate the resolved transmit inventory and group allocations by their existing UE order."""
    expected = dict(plan.config.allocation_channels)
    if {value.allocation_id for value in inputs.tx_outputs} != set(expected):
        raise ValueError("mixed UL TX inventory does not match the resolved slot")
    if any(
        (expected[value.allocation_id] != value.channel for value in inputs.tx_outputs)
    ):
        raise ValueError("mixed UL TX channel does not match its allocation")
    if any(
        (
            tensor is not None and tensor.device != plan.context.device
            for value in inputs.tx_outputs
            for tensor in (value.regular_grid, value.prach_grid, value.time_waveform)
        )
    ):
        raise ValueError("mixed UL TX tensors must remain on the plan device")
    by_ue: dict[str, list[ChannelTxOutput]] = {}
    for output in inputs.tx_outputs:
        by_ue.setdefault(output.ue_id, []).append(output)
    links = {link.ue_id: link for link in plan.config.links}
    if set(by_ue) - set(links):
        raise ValueError("mixed UL TX refers to a UE without a radio link")
    return (by_ue, links)


def _compose_mixed_ul_ue_signals(plan: MixedUlSlotPlan, by_ue, links):
    """Compose each UE signal in its authored domain and enter the owning UE transmit component."""
    ue_signals = []
    link_indices = {link.ue_id: index for (index, link) in enumerate(plan.config.links)}
    prepared_links = []
    for ue_id, outputs in by_ue.items():
        link_index = link_indices[ue_id]
        regular = _compose_regular(outputs, plan.config.regular_grid_overwrite_order)
        prach = _sum_optional(
            [value.prach_grid for value in outputs if value.prach_grid is not None]
        )
        waveform = _sum_optional(
            [
                value.time_waveform
                for value in outputs
                if value.time_waveform is not None
            ]
        )
        if waveform is not None and (regular is not None or prach is not None):
            raise ValueError("a mixed UL UE cannot combine time and frequency domains")
        ue_signal = UeComposedSignal(
            ue_id=ue_id,
            allocation_ids=tuple((value.allocation_id for value in outputs)),
            regular_grid=regular,
            prach_grid=prach,
            time_waveform=waveform,
        )
        ue_signal = plan.owner_components.ue_low_phy[link_index].run(
            "transmit", lambda value=ue_signal: value
        )
        ue_signals.append(ue_signal)
        prepared_links.append((ue_id, link_index, links[ue_id], ue_signal))
    return (ue_signals, prepared_links)


def _batch_mixed_ul_regular_links(plan: MixedUlSlotPlan, prepared_links):
    """Batch compatible flat regular-grid links while retaining the original UE projection order."""
    batched_regular: dict[str, torch.Tensor] = {}
    if plan.policy.fidelity == "fast":
        compatible = _group_mixed_ul_flat_link_batches(prepared_links)
        for members in compatible.values():
            if len(members) < 2:
                continue
            received = _apply_flat_channel_batch(
                [member[1] for member in members],
                [member[2].matrix for member in members],
                [member[2].gain for member in members],
            )
            batched_regular.update(
                ((member[0], value) for (member, value) in zip(members, received))
            )
    return batched_regular


def _propagate_mixed_ul_link(
    plan: MixedUlSlotPlan, ue_signal, batched_regular, ue_id, link
):
    """Propagate one composed UE signal through its flat or fading link and time impairments."""
    regular = ue_signal.regular_grid
    prach = ue_signal.prach_grid
    waveform = ue_signal.time_waveform
    received_regular = batched_regular.get(ue_id)
    if received_regular is None and regular is not None:
        received_regular = apply_flat_channel(regular, link.matrix, gain=link.gain)
    received_prach = (
        apply_flat_channel(prach, link.matrix, gain=link.gain)
        if prach is not None
        else None
    )
    received_waveform = None
    if waveform is not None:
        if link.channel_realization is None:
            received_waveform = apply_flat_channel(
                waveform, link.matrix, gain=link.gain
            )
        else:
            if link.channel_config is None:
                raise RuntimeError("CDL mixed link has no channel config")
            current_time = (
                plan._slot_counter * 0.001 / 2 ** int(link.channel_config.numerology)
            )
            if link.channel_config.update_rate_type == "perSymbol":
                received_waveform = apply_cdl_channel_per_symbol(
                    waveform,
                    link.channel_realization,
                    link.channel_config,
                    current_time_seconds=current_time,
                    fast=plan.policy.fidelity == "fast",
                )
            else:
                (received_waveform, state) = apply_cdl_channel(
                    waveform,
                    link.channel_realization,
                    link.channel_config,
                    current_time_seconds=current_time,
                    filter_state=plan._cdl_filter_states[link.link_id],
                )
                plan._cdl_filter_states[link.link_id] = state
    if (
        received_waveform is not None
        and link.channel_realization is None
        and (link.delay_seconds or link.cfo_hz)
    ):
        if link.sample_period_seconds <= 0:
            raise ValueError("time impairments require a sample period")
        received_waveform = apply_time_impairments(
            received_waveform,
            delay_seconds=link.delay_seconds,
            cfo_hz=link.cfo_hz,
            sample_period_seconds=link.sample_period_seconds,
        )
    link_output = RadioLinkOutput(
        link_id=link.link_id,
        ue_id=ue_id,
        regular_grid=received_regular,
        prach_grid=received_prach,
        time_waveform=received_waveform,
        channel_truth=link.matrix,
    )
    return link_output


def _aggregate_mixed_ul_radio_receive(plan: MixedUlSlotPlan, link_outputs):
    """Sum links and apply shared receiver noise in the existing domain and RNG draw order."""
    clean_regular = _sum_optional(
        [value.regular_grid for value in link_outputs if value.regular_grid is not None]
    )
    clean_prach = _sum_optional(
        [value.prach_grid for value in link_outputs if value.prach_grid is not None]
    )
    clean_time = _sum_optional(
        [
            value.time_waveform
            for value in link_outputs
            if value.time_waveform is not None
        ]
    )
    if clean_time is not None and (
        clean_regular is not None or clean_prach is not None
    ):
        raise ValueError("mixed UL RU cannot combine time and frequency domains")
    (receive_seed, receive_offset) = plan._receive_rng_state or (
        plan.config.receive_rng_seed,
        plan.config.receive_rng_offset,
    )
    plan._receive_rng_state = None
    plan._stream.reset(receive_seed)
    plan._stream.seek(receive_offset)
    raw_regular = raw_prach = raw_time = noise = None
    if clean_time is not None:
        if plan.policy.resolved_noise_backend == "threefry":
            (noise, raw_time) = add_awgn(
                clean_time,
                plan.config.snr_db,
                plan._stream,
                draw_site="ulmix.channel.awgn.noise",
            )
        else:
            (noise, raw_time) = add_awgn_torch(
                clean_time, plan.config.snr_db, plan._torch_generator
            )
    elif clean_regular is not None:
        (noise, raw_regular, raw_prach, clean_prach) = (
            _receive_mixed_ul_regular_and_prach_grids(plan, clean_regular, clean_prach)
        )
    elif clean_prach is not None:
        if plan.policy.resolved_noise_backend == "threefry":
            (noise, raw_prach) = add_awgn(
                clean_prach,
                plan.config.snr_db,
                plan._stream,
                draw_site="ulmix.channel.awgn.prach_noise",
            )
        else:
            (noise, raw_prach) = add_awgn_torch(
                clean_prach, plan.config.snr_db, plan._torch_generator
            )
    ru = RuAggregate(
        radio_unit_id=plan.config.radio_unit_id,
        link_ids=tuple((value.link_id for value in link_outputs)),
        regular_grid=raw_regular,
        prach_grid=raw_prach,
        time_waveform=raw_time,
        clean_regular_grid=clean_regular,
        clean_prach_grid=clean_prach,
        clean_time_waveform=clean_time,
        noise=noise,
        fronthaul_transfers=uplink_fronthaul_transfers(
            regular_grid=raw_regular, prach_grid=raw_prach, time_waveform=raw_time
        ),
    )
    return (ru, raw_regular, raw_prach, raw_time)


def _group_mixed_ul_flat_link_batches(prepared_links):
    """Group regular grids by exact grid and link-matrix shape, dtype, and device compatibility."""
    compatible: dict[
        tuple[object, ...], list[tuple[str, torch.Tensor, MixedUlLink]]
    ] = {}
    for ue_id, _link_index, link, ue_signal in prepared_links:
        regular = ue_signal.regular_grid
        if regular is None:
            continue
        signature = (
            tuple(regular.shape),
            regular.dtype,
            regular.device,
            tuple(link.matrix.shape),
            link.matrix.dtype,
            link.matrix.device,
        )
        compatible.setdefault(signature, []).append((ue_id, regular, link))
    return compatible


def _receive_mixed_ul_regular_and_prach_grids(
    plan: MixedUlSlotPlan, clean_regular, clean_prach
):
    """Add regular-grid noise before the required PRACH noise draw, including an empty PRACH grid."""
    if plan.policy.resolved_noise_backend == "threefry":
        (noise, raw_regular) = add_awgn(
            clean_regular,
            plan.config.snr_db,
            plan._stream,
            draw_site="ulmix.channel.awgn.noise",
        )
    else:
        (noise, raw_regular) = add_awgn_torch(
            clean_regular, plan.config.snr_db, plan._torch_generator
        )
    if clean_prach is None:
        clean_prach = torch.zeros(
            (1668, clean_regular.shape[-1]),
            dtype=clean_regular.dtype,
            device=clean_regular.device,
        )
    if plan.policy.resolved_noise_backend == "threefry":
        (_prach_noise, raw_prach) = add_awgn(
            clean_prach,
            plan.config.snr_db,
            plan._stream,
            draw_site="ulmix.channel.awgn.prach_noise",
        )
    else:
        (_prach_noise, raw_prach) = add_awgn_torch(
            clean_prach, plan.config.snr_db, plan._torch_generator
        )
    return (noise, raw_regular, raw_prach, clean_prach)


class MixedUlSlotPlan(PreparedPlan[MixedUlPlanInput, MixedUlPlanResult]):
    """Compose UE TX, physical links, RU sum, and shared noise on one device."""

    def __init__(
        self,
        config: MixedUlPlanConfig,
        policy: ExecutionPolicy,
        *,
        context: DeviceContext | None = None,
        telemetry: RuntimeTelemetry | None = None,
    ) -> None:
        if policy.fidelity == "exact" and (
            policy.precision != "fp64" or policy.resolved_noise_backend != "threefry"
        ):
            raise ValueError("exact mixed UL composition requires fp64/Threefry")
        if policy.fidelity == "fast" and (
            policy.precision,
            policy.resolved_noise_backend,
        ) not in {
            ("fp32", "torch"),
            ("fp32", "threefry"),
            ("fp64", "threefry"),
        }:
            raise ValueError(
                "fast mixed UL composition requires fp32 with Torch or "
                "Threefry, or GenTV fp64/Threefry"
            )
        super().__init__(policy, context=context, telemetry=telemetry)
        self.config = config
        self._stream = ThreefryStream(
            config.receive_rng_seed, device=self.context.device
        )
        self._torch_generator = torch.Generator(device=self.context.device)
        self._cdl_filter_states: dict[str, torch.Tensor | None] = {}
        self._slot_counter = 0
        self._receive_rng_state: tuple[int, int] | None = None
        self.owner_components = UplinkOwnerComponents.create(len(config.links))

    @property
    def graph_supported(self) -> bool:
        return self.context.device.type == "cuda"

    @property
    def graph_blockers(self) -> tuple[str, ...]:
        return ()

    def configure_receive_rng(self, seed: int, offset: int) -> None:
        """Use one caller-owned Threefry state for the next receive pass."""

        if offset < 0:
            raise ValueError("mixed UL receive RNG offset must be nonnegative")
        self._receive_rng_state = (int(seed), int(offset))

    def _prepare(self) -> None:
        for link in self.config.links:
            if link.matrix.device != self.context.device:
                raise ValueError(
                    "mixed UL link matrices must reside on the plan device"
                )
        noise_seed = (
            self.config.receive_rng_seed
            if self.config.fast_noise_rng_seed is None
            else self.config.fast_noise_rng_seed
        )
        self._torch_generator.manual_seed(
            (int(noise_seed) ^ 0x4E525059334E4F49) % (2**63 - 1)
        )
        self._cdl_filter_states = {
            link.link_id: None
            for link in self.config.links
            if link.channel_realization is not None
        }

    def _run(self, inputs: MixedUlPlanInput) -> MixedUlPlanResult:
        by_ue, links = _group_mixed_ul_transmit_outputs(self, inputs)
        ue_signals, prepared_links = _compose_mixed_ul_ue_signals(self, by_ue, links)

        batched_regular = _batch_mixed_ul_regular_links(self, prepared_links)

        link_outputs = []
        for ue_id, link_index, link, ue_signal in prepared_links:
            link_output = _propagate_mixed_ul_link(
                plan=self,
                ue_signal=ue_signal,
                batched_regular=batched_regular,
                ue_id=ue_id,
                link=link,
            )
            link_outputs.append(
                self.owner_components.radio_links[link_index].run(
                    "propagate", lambda value=link_output: value
                )
            )
        numerical_stage("stage.ue_phy")
        numerical_stage("stage.radio_link")

        ru, raw_regular, raw_prach, raw_time = _aggregate_mixed_ul_radio_receive(
            self, link_outputs
        )
        ru = self.owner_components.phy_ru.run("receive", lambda value=ru: value)
        numerical_stage("stage.phy_ru")
        numerical_stage("stage.fronthaul")
        ru = self.owner_components.ru_fronthaul.run("project", lambda value=ru: value)
        ru = self.owner_components.transport.run("transfer", lambda value=ru: value)
        ru = self.owner_components.du_fronthaul.run("project", lambda value=ru: value)
        order = {name: index for index, name in enumerate(RECEIVER_ORDER)}
        rx_inputs = tuple(
            ChannelRxInput(
                allocation_id=allocation_id,
                channel=channel,
                regular_grid=raw_regular,
                prach_grid=raw_prach,
                time_waveform=raw_time,
            )
            for allocation_id, channel in sorted(
                self.config.allocation_channels,
                key=lambda item: (order[item[1]], item[0]),
            )
        )
        self._slot_counter += 1
        return MixedUlPlanResult(
            tx_outputs=inputs.tx_outputs,
            ue_signals=tuple(ue_signals),
            link_outputs=tuple(link_outputs),
            ru_aggregate=ru,
            rx_inputs=rx_inputs,
            rng_final_offset=self._stream.offset.clone(),
        )

    def _reset(self) -> None:
        self._cdl_filter_states = {}
        self._slot_counter = 0
        self._receive_rng_state = None


__all__ = [
    "MixedUlLink",
    "MixedUlPlanConfig",
    "MixedUlPlanInput",
    "MixedUlPlanResult",
    "MixedUlSlotPlan",
    "RECEIVER_ORDER",
]
