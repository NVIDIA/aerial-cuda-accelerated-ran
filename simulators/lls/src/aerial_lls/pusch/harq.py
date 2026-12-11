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

"""Prepared GPU-native PUSCH HARQ GenTV workflow derived from LLS."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable

import torch

from aerial_lls.channel import add_awgn, apply_flat_channel, derive_channel_matrix
from aerial_lls.common import ofdm_demodulate
from aerial_lls.runtime import (
    DeviceContext,
    ExecutionPolicy,
    PreparedPlan,
    RuntimeTelemetry,
    ThreefryStream,
    numerical_stage,
    rng_draw_site,
)

from .channel_estimator import PuschChannelEstimator
from .components import PuschCallableComponent, PuschComponentGraph
from .config import AwgnChannelConfig, PuschCaseConfig
from .plan import PuschTxPlan
from .receiver import project_receive_grid, receive_pusch
from .workflow import (
    PuschCaseResult,
    PuschMultiUePlan,
    PuschMultiUeResult,
)


@dataclass(frozen=True, slots=True)
class PuschHarqResult:
    """All slot-local TV results for one LLS auto-HARQ sequence."""

    slots: tuple[PuschCaseResult, ...]
    redundancy_versions: tuple[int, ...]
    new_data_indicators: tuple[int, ...]
    rng_final_offset: torch.Tensor
    configs: tuple[PuschCaseConfig, ...]

    @property
    def detected(self) -> bool:
        return not bool(self.slots[-1].receiver.transport_block_error.item())


@dataclass(frozen=True, slots=True)
class PuschHarqProcessState:
    """Feedback-owned state for one MATLAB-compatible HARQ process."""

    attempt_count: int = 0
    soft_buffer: torch.Tensor | None = None


def schedule_pusch_harq_attempt(
    config: PuschCaseConfig,
    transmission_configs: tuple[PuschCaseConfig, ...],
    state: PuschHarqProcessState,
) -> tuple[int, PuschCaseConfig, int, int]:
    """Derive the next template, PDU configuration, NDI, and RV from feedback."""

    if state.attempt_count < 0:
        raise ValueError("PUSCH HARQ attempt count must not be negative")
    if not transmission_configs:
        raise ValueError("PUSCH HARQ requires at least one transmission template")
    rv_table = config.harq.redundancy_versions
    if not rv_table:
        raise ValueError("PUSCH HARQ redundancy-version table must not be empty")
    template_index = min(state.attempt_count, len(transmission_configs) - 1)
    rv = rv_table[state.attempt_count % len(rv_table)]
    template = transmission_configs[template_index]
    scheduled = replace(
        template,
        coding=replace(template.coding, redundancy_version=rv),
    )
    return template_index, scheduled, int(state.attempt_count == 0), rv


def advance_pusch_harq_state(
    config: PuschCaseConfig,
    state: PuschHarqProcessState,
    *,
    transport_block_failed: bool,
    soft_buffer: torch.Tensor,
) -> PuschHarqProcessState:
    """Commit receiver feedback and apply MATLAB's HARQ cleanup conditions."""

    attempt_count = state.attempt_count + 1
    completed = (
        (
            not transport_block_failed
            and attempt_count >= config.harq.minimum_transmissions
        )
        or attempt_count >= config.harq.maximum_transmissions
        or not config.harq.enabled
    )
    if completed:
        return PuschHarqProcessState()
    return PuschHarqProcessState(attempt_count, soft_buffer)


@dataclass(frozen=True, slots=True)
class PuschMultiUeHarqResult:
    """Slot-local results and scheduler state for multi-UE auto-HARQ."""

    slots: tuple[PuschMultiUeResult, ...]
    configs: tuple[tuple[PuschCaseConfig, ...], ...]
    redundancy_versions: tuple[tuple[int, ...], ...]
    new_data_indicators: tuple[tuple[int, ...], ...]
    rng_final_offset: torch.Tensor

    @property
    def detected(self) -> bool:
        return all(
            not bool(user.receiver.transport_block_error.item())
            for user in self.slots[-1].users
        )


@dataclass(frozen=True, slots=True)
class PuschMultiUePersistentResult:
    """Multi-slot results with LLS receiver state carried between slots."""

    slots: tuple[PuschMultiUeResult, ...]
    configs: tuple[tuple[PuschCaseConfig, ...], ...]
    new_data_indicators: tuple[tuple[int, ...], ...]
    rng_final_offset: torch.Tensor


class PuschMultiUePersistentPlan(PreparedPlan[None, PuschMultiUePersistentResult]):
    """Run a fixed multi-UE schedule with weighted-CFO state persistence."""

    def __init__(
        self,
        configs: tuple[PuschCaseConfig, ...],
        policy: ExecutionPolicy,
        *,
        slots: int,
        snr_decrement_db: float,
        context: DeviceContext | None = None,
        telemetry: RuntimeTelemetry | None = None,
        ext_estimate_func: Callable[..., torch.Tensor | None] | None = None,
    ) -> None:
        """Configure a persistent multi-UE schedule.

        Args:
            ext_estimate_func: Optional ``estimate(ls_pilots, *, config)`` callback
                for each transmission/slot's DMRS positions. A returned tensor
                replaces the estimate; None selects the configured built-in.
        """
        if len(configs) < 2:
            raise ValueError("persistent multi-UE execution requires two PDUs")
        if slots < 1:
            raise ValueError("persistent multi-UE execution requires one slot")
        if any(not config.receiver.weighted_average_cfo_enabled for config in configs):
            raise ValueError("persistent multi-UE execution requires weighted CFO")
        resolved_context = context or DeviceContext.create(policy, create_stream=True)
        super().__init__(policy, context=resolved_context, telemetry=telemetry)
        self.configs = configs
        self._ext_estimate_func = ext_estimate_func
        self.slots = slots
        self.snr_decrement_db = snr_decrement_db
        self._plans: list[PuschMultiUePlan] = []
        self._component_binding_hook: Callable[[PuschMultiUePlan, int], None] | None = (
            None
        )

    def set_component_binding_hook(
        self, hook: Callable[[PuschMultiUePlan, int], None]
    ) -> None:
        self._component_binding_hook = hook

    @property
    def graph_supported(self) -> bool:
        return self.context.device.type == "cuda" and not self.graph_blockers

    @property
    def graph_blockers(self) -> tuple[str, ...]:
        blockers = (
            ("LDPC early termination requires eager execution",)
            if any(
                config.receiver.ldpc_early_termination_enabled
                for config in self.configs
            )
            else ()
        )
        if self._ext_estimate_func is not None:
            blockers += ("custom channel estimator requires Python execution",)
        return blockers

    def _prepare(self) -> None:
        if self.graph_blockers and self.policy.mode in ("graph", "cuda_graph"):
            raise RuntimeError(self.graph_blockers[0])
        return None

    def _run(self, inputs: None) -> PuschMultiUePersistentResult:
        if inputs is not None:
            raise ValueError("persistent multi-UE explicit inputs are not implemented")
        current = self.configs
        slot_results: list[PuschMultiUeResult] = []
        slot_configs: list[tuple[PuschCaseConfig, ...]] = []
        ndis = (1,) * len(current)
        slot_ndis: list[tuple[int, ...]] = []
        slots_per_subframe = 1 << self.configs[0].carrier.numerology
        for slot in range(self.slots):
            plan = PuschMultiUePlan(
                current,
                self.policy,
                context=self.context,
                telemetry=self.telemetry,
                ext_estimate_func=self._ext_estimate_func,
            )
            self._plans.append(plan)
            plan.prepare()
            if self._component_binding_hook is not None:
                self._component_binding_hook(plan, len(self._plans) - 1)
            result = plan.run(None)
            slot_results.append(result)
            slot_configs.append(current)
            slot_ndis.append(ndis)
            current = tuple(
                replace(
                    config,
                    channel=replace(
                        config.channel,
                        snr_db=(
                            config.channel.snr_db
                            - ((slot + 1) % slots_per_subframe) * self.snr_decrement_db
                        ),
                    ),
                    fo_compensation_buffer=complex(
                        user.receiver.equalizer.fo_compensation_buffer_output.item()
                    ),
                )
                for config, user in zip(current, result.users, strict=True)
            )
        return PuschMultiUePersistentResult(
            slots=tuple(slot_results),
            configs=tuple(slot_configs),
            new_data_indicators=tuple(slot_ndis),
            rng_final_offset=slot_results[-1].rng_final_offset,
        )

    def _reset(self) -> None:
        for plan in self._plans:
            plan.reset()
        self._plans = []

    def _snapshot_runtime_state(self) -> object:
        return len(self._plans)

    def _restore_runtime_state(self, snapshot: object) -> None:
        if not isinstance(snapshot, int) or snapshot < 0:
            raise TypeError("persistent PUSCH runtime snapshot is invalid")
        for plan in self._plans[snapshot:]:
            plan.reset()
        del self._plans[snapshot:]


class PuschMultiUeHarqPlan(PreparedPlan[None, PuschMultiUeHarqResult]):
    """Run LLS's per-UE auto-HARQ scheduler over shared UL slots."""

    def __init__(
        self,
        configs: tuple[PuschCaseConfig, ...],
        policy: ExecutionPolicy,
        *,
        transmissions: int,
        increment_harq_process_on_success: bool = False,
        context: DeviceContext | None = None,
        telemetry: RuntimeTelemetry | None = None,
        ext_estimate_func: Callable[..., torch.Tensor | None] | None = None,
    ) -> None:
        """Configure a multi-UE HARQ schedule.

        Args:
            ext_estimate_func: Optional ``estimate(ls_pilots, *, config)`` callback
                for each transmission/slot's DMRS positions. A returned tensor
                replaces the estimate; None selects the configured built-in.
        """
        if len(configs) < 2:
            raise ValueError("multi-UE HARQ requires at least two PDUs")
        if transmissions < 1:
            raise ValueError("multi-UE HARQ requires at least one transmission")
        if any(not config.harq.enabled for config in configs):
            raise ValueError("every multi-UE HARQ PDU must enable auto-HARQ")
        if any(not isinstance(config.channel, AwgnChannelConfig) for config in configs):
            raise NotImplementedError("multi-UE HARQ currently requires flat AWGN")
        resolved_context = context or DeviceContext.create(policy, create_stream=True)
        super().__init__(policy, context=resolved_context, telemetry=telemetry)
        self.configs = configs
        self._ext_estimate_func = ext_estimate_func
        self.transmissions = transmissions
        self.increment_harq_process_on_success = increment_harq_process_on_success
        self._plans: list[PuschMultiUePlan] = []
        self._component_binding_hook: Callable[[PuschMultiUePlan, int], None] | None = (
            None
        )

    def set_component_binding_hook(
        self, hook: Callable[[PuschMultiUePlan, int], None]
    ) -> None:
        self._component_binding_hook = hook

    @property
    def graph_supported(self) -> bool:
        return self.context.device.type == "cuda" and not self.graph_blockers

    @property
    def graph_blockers(self) -> tuple[str, ...]:
        blockers = (
            ("LDPC early termination requires eager execution",)
            if any(
                config.receiver.ldpc_early_termination_enabled
                for config in self.configs
            )
            else ()
        )
        if self._ext_estimate_func is not None:
            blockers += ("custom channel estimator requires Python execution",)
        return blockers

    def _prepare(self) -> None:
        if self.graph_blockers and self.policy.mode in ("graph", "cuda_graph"):
            raise RuntimeError(self.graph_blockers[0])
        return None

    def _run(self, inputs: None) -> PuschMultiUeHarqResult:
        if inputs is not None:
            raise ValueError("multi-UE HARQ explicit inputs are not implemented")
        states = [PuschHarqProcessState() for _ in self.configs]
        process_ids = [config.harq_process_id for config in self.configs]
        initial = tuple(
            schedule_pusch_harq_attempt(config, (config,), state)
            for config, state in zip(self.configs, states, strict=True)
        )
        current = tuple(item[1] for item in initial)
        current_ndis = tuple(item[2] for item in initial)
        slot_results: list[PuschMultiUeResult] = []
        slot_configs: list[tuple[PuschCaseConfig, ...]] = []
        slot_rvs: list[tuple[int, ...]] = []
        slot_ndis: list[tuple[int, ...]] = []
        for slot in range(self.transmissions):
            plan = PuschMultiUePlan(
                current,
                self.policy,
                noise_rng_seed=self.configs[-1].channel.rng_seed + slot,
                harq_llr_buffers=tuple(state.soft_buffer for state in states),
                context=self.context,
                telemetry=self.telemetry,
                ext_estimate_func=self._ext_estimate_func,
            )
            self._plans.append(plan)
            plan.prepare()
            if self._component_binding_hook is not None:
                self._component_binding_hook(plan, len(self._plans) - 1)
            result = plan.run(None)
            slot_results.append(result)
            slot_configs.append(current)
            slot_rvs.append(
                tuple(config.coding.redundancy_version for config in current)
            )
            slot_ndis.append(current_ndis)

            next_configs: list[PuschCaseConfig] = []
            next_ndis: list[int] = []
            for index, (base, scheduled, user) in enumerate(
                zip(self.configs, current, result.users, strict=True)
            ):
                failed = bool(user.receiver.transport_block_error.item())
                states[index] = advance_pusch_harq_state(
                    base,
                    states[index],
                    transport_block_failed=failed,
                    soft_buffer=user.receiver.trace["derate_matched_llrs"],
                )
                if not failed and self.increment_harq_process_on_success:
                    process_ids[index] = scheduled.harq_process_id + 1
                template = replace(base, harq_process_id=process_ids[index])
                _, next_config, ndi, _ = schedule_pusch_harq_attempt(
                    base, (template,), states[index]
                )
                next_configs.append(next_config)
                next_ndis.append(ndi)
            current = tuple(next_configs)
            current_ndis = tuple(next_ndis)
        return PuschMultiUeHarqResult(
            slots=tuple(slot_results),
            configs=tuple(slot_configs),
            redundancy_versions=tuple(slot_rvs),
            new_data_indicators=tuple(slot_ndis),
            rng_final_offset=slot_results[-1].rng_final_offset,
        )

    def _reset(self) -> None:
        for plan in self._plans:
            plan.reset()
        self._plans = []

    def _snapshot_runtime_state(self) -> object:
        return len(self._plans)

    def _restore_runtime_state(self, snapshot: object) -> None:
        if not isinstance(snapshot, int) or snapshot < 0:
            raise TypeError("multi-UE HARQ runtime snapshot is invalid")
        for plan in self._plans[snapshot:]:
            plan.reset()
        del self._plans[snapshot:]


class PuschHarqPlan(PreparedPlan[torch.Tensor | None, PuschHarqResult]):
    """Compose repeated TX/time-domain AWGN/RX attempts on one CUDA device."""

    PRACH_SHAPE = (1668, 4)

    def __init__(
        self,
        config: PuschCaseConfig,
        policy: ExecutionPolicy,
        *,
        redundancy_versions: tuple[int, ...] = (0, 2, 3, 1),
        new_data_indicators: tuple[int, ...] = (1, 0, 0, 0),
        transmission_configs: tuple[PuschCaseConfig, ...] | None = None,
        forced_schedule: bool = False,
        context: DeviceContext | None = None,
        telemetry: RuntimeTelemetry | None = None,
        ext_estimate_func: Callable[..., torch.Tensor | None] | None = None,
    ) -> None:
        """Configure a single-UE HARQ schedule.

        Args:
            ext_estimate_func: Optional ``estimate(ls_pilots, *, config)`` callback
                for each transmission/slot's DMRS positions. A returned tensor
                replaces the estimate; None selects the configured built-in.
        """
        if policy.precision != "fp64":
            raise ValueError("PUSCH HARQ GenTV requires fp64")
        if len(redundancy_versions) != len(new_data_indicators):
            raise ValueError("HARQ RV and NDI schedules must have equal lengths")
        if not isinstance(config.channel, AwgnChannelConfig):
            raise NotImplementedError("the migrated HARQ TV uses flat AWGN")
        resolved_context = context or DeviceContext.create(policy, create_stream=True)
        super().__init__(policy, context=resolved_context, telemetry=telemetry)
        self.config = config
        self._ext_estimate_func = ext_estimate_func
        # These authored sequences define the number of TV slots and provide
        # backward-compatible construction validation.  The live NDI/RV values
        # are derived from committed receiver feedback below, as in MATLAB.
        self.redundancy_versions = redundancy_versions
        self.new_data_indicators = new_data_indicators
        self.forced_schedule = forced_schedule
        self._configs = (
            tuple(transmission_configs)
            if transmission_configs is not None
            else tuple(
                replace(
                    config,
                    coding=replace(config.coding, redundancy_version=rv),
                )
                for rv in redundancy_versions
            )
        )
        if len(self._configs) != len(redundancy_versions):
            raise ValueError("HARQ transmission config count does not match schedule")
        if any(
            value.coding.transport_block_size != config.coding.transport_block_size
            for value in self._configs
        ):
            raise ValueError("adaptive HARQ transmissions must preserve TB size")
        self._rx_configs = tuple(
            replace(
                value,
                channel=replace(
                    value.channel,
                    output_antennas=(
                        value.digital_beamforming_interfaces
                        if value.digital_beamforming_interfaces
                        else value.allocation.layers
                    ),
                ),
            )
            if value.static_dynamic_beamforming_enabled
            else value
            for value in self._configs
        )
        self._transmitters = tuple(
            PuschTxPlan(
                value,
                policy,
                context=self.context,
                telemetry=self.telemetry,
            )
            for value in self._configs
        )
        self._estimators: tuple[tuple[PuschChannelEstimator, ...], ...] = ()
        self._stream: ThreefryStream | None = None
        self._channel_matrix: torch.Tensor | None = None
        self._components: PuschComponentGraph | None = None

    @property
    def graph_supported(self) -> bool:
        return self.context.device.type == "cuda" and not self.graph_blockers

    @property
    def graph_blockers(self) -> tuple[str, ...]:
        blockers = (
            ("LDPC early termination requires eager execution",)
            if any(
                config.receiver.ldpc_early_termination_enabled
                for config in self._rx_configs
            )
            else ()
        )
        if self._ext_estimate_func is not None:
            blockers += ("custom channel estimator requires Python execution",)
        return blockers

    def _prepare(self) -> None:
        if self.graph_blockers and self.policy.mode in ("graph", "cuda_graph"):
            raise RuntimeError(self.graph_blockers[0])
        for transmitter in self._transmitters:
            transmitter.prepare()
        self._stream = ThreefryStream(
            self.config.channel.rng_seed, device=self.context.device
        )
        self._channel_matrix = derive_channel_matrix(
            self.config.channel, device=self.context.device
        )
        self._estimators = tuple(
            tuple(
                PuschChannelEstimator(
                    replace(value, dmrs=replace(value.dmrs, symbols=(symbol,))),
                    device=self.context.device,
                    ext_estimate_func=self._ext_estimate_func,
                )
                for symbol in value.dmrs.symbols
            )
            for value in self._rx_configs
        )
        self._components = PuschComponentGraph(
            ue_high_phy=PuschCallableComponent("ue-high-phy"),  # type: ignore[arg-type]
            ue_low_phy=PuschCallableComponent("ue-low-phy"),  # type: ignore[arg-type]
            radio_link=PuschCallableComponent("radio-link"),  # type: ignore[arg-type]
            phy_ru=PuschCallableComponent("phy-ru"),  # type: ignore[arg-type]
            ru_fronthaul=PuschCallableComponent("ru-fronthaul"),  # type: ignore[arg-type]
            transport=PuschCallableComponent("logical-fronthaul"),  # type: ignore[arg-type]
            du_fronthaul=PuschCallableComponent("du-fronthaul"),  # type: ignore[arg-type]
            phy_du=PuschCallableComponent("phy-du"),  # type: ignore[arg-type]
        )

    @property
    def components(self) -> PuschComponentGraph:
        if self._components is None:
            raise RuntimeError("PUSCH HARQ workflow was not prepared")
        return self._components

    def _ru_receive(
        self,
        config: PuschCaseConfig,
        clean_time: torch.Tensor,
        stream: ThreefryStream,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        carrier = config.carrier
        noise_time, _raw_time = add_awgn(clean_time, config.channel.snr_db, stream)
        demodulation = {
            "subcarriers": carrier.subcarriers,
            "symbols_per_slot": carrier.symbols_per_slot,
            "fft_size": carrier.fft_size,
            "cp_long": carrier.cp_long,
            "cp_short": carrier.cp_short,
            "numerology": carrier.numerology,
            "slot_index": carrier.slot_index,
        }
        clean_grid = ofdm_demodulate(clean_time, **demodulation)
        noise_grid = ofdm_demodulate(noise_time, **demodulation)
        return clean_grid, noise_grid, clean_grid + noise_grid

    def _run(self, inputs: torch.Tensor | None) -> PuschHarqResult:
        if self._stream is None or self._channel_matrix is None:
            raise RuntimeError("HARQ plan was not prepared")
        stream = self._stream
        stream.reset(self.config.channel.rng_seed)
        with rng_draw_site("pusch.payload"):
            generated = stream.payload_bits(self.config.coding.transport_block_size)
        payload = (
            generated
            if inputs is None
            else torch.as_tensor(
                inputs, dtype=torch.uint8, device=self.context.device
            ).reshape(-1)
        )
        if payload.numel() != self.config.coding.transport_block_size:
            raise ValueError("PUSCH HARQ payload length is invalid")
        harq_state = PuschHarqProcessState()
        slots: list[PuschCaseResult] = []
        scheduled_configs: list[PuschCaseConfig] = []
        scheduled_rvs: list[int] = []
        scheduled_ndis: list[int] = []
        for transmission_index in range(len(self.redundancy_versions)):
            if self.forced_schedule:
                template_index = transmission_index
                config = self._configs[template_index]
                ndi = self.new_data_indicators[transmission_index]
                rv = self.redundancy_versions[transmission_index]
                if ndi:
                    harq_state = PuschHarqProcessState()
            else:
                template_index, config, ndi, rv = schedule_pusch_harq_attempt(
                    self.config, self._configs, harq_state
                )
            rx_config = replace(
                self._rx_configs[template_index],
                coding=replace(
                    self._rx_configs[template_index].coding,
                    redundancy_version=rv,
                ),
            )
            transmitter = self._transmitters[template_index]
            estimators = self._estimators[template_index]
            scheduled_configs.append(config)
            scheduled_rvs.append(rv)
            scheduled_ndis.append(ndi)
            transmit = self.components.ue_high_phy.execute(transmitter.run, payload)
            self.components.ue_low_phy.execute(
                lambda value: value.time_waveform, transmit
            )
            numerical_stage("stage.ue_phy")
            clean_time = self.components.radio_link.execute(
                apply_flat_channel,
                transmit.time_waveform,
                self._channel_matrix,
                gain=config.channel.gain,
            )
            # LLS's seeded PUSCH payload generation resets the shared
            # MATLAB Threefry stream at every auto-HARQ transmission.  The
            # externally supplied payload above avoids regenerating it, so
            # reproduce the resulting noise boundary explicitly.
            stream.reset(config.channel.rng_seed + transmission_index)
            (
                physical_clean_grid,
                physical_noise_grid,
                physical_raw_grid,
            ) = self.components.phy_ru.execute(
                self._ru_receive, config, clean_time, stream
            )
            physical_receive_grid: torch.Tensor | None = None
            _unused_clean_grid = physical_clean_grid
            _unused_noise_grid = physical_noise_grid
            raw_grid = physical_raw_grid
            if config.static_dynamic_beamforming_enabled:
                physical_receive_grid = project_receive_grid(config, physical_raw_grid)
                n_streams = rx_config.channel.output_antennas
                _unused_clean_grid = physical_clean_grid[..., :n_streams]
                _unused_noise_grid = physical_noise_grid[..., :n_streams]
                raw_grid = physical_raw_grid[..., :n_streams]
            numerical_stage("stage.radio_link")
            numerical_stage("stage.phy_ru")
            ru_product = self.components.ru_fronthaul.execute(
                lambda value: value, raw_grid
            )
            transported = self.components.transport.execute(
                lambda value: value, ru_product
            )
            raw_grid = self.components.du_fronthaul.execute(
                lambda value: value, transported
            )
            numerical_stage("stage.fronthaul")
            receiver = self.components.phy_du.execute(
                receive_pusch,
                rx_config,
                raw_grid,
                transmit.trace["dmrs_sequence"],
                estimators,
                harq_llr_buffer=harq_state.soft_buffer,
            )
            numerical_stage("stage.phy_du")
            if self.forced_schedule:
                harq_state = PuschHarqProcessState(
                    harq_state.attempt_count + 1,
                    receiver.trace["derate_matched_llrs"],
                )
            else:
                harq_state = advance_pusch_harq_state(
                    self.config,
                    harq_state,
                    transport_block_failed=bool(receiver.transport_block_error.item()),
                    soft_buffer=receiver.trace["derate_matched_llrs"],
                )
            slots.append(
                PuschCaseResult(
                    payload=payload,
                    transmit=transmit,
                    channel_matrix=self._channel_matrix,
                    clean_receive_grid=physical_clean_grid,
                    channel_noise=physical_noise_grid,
                    raw_receive_grid=physical_raw_grid,
                    raw_prach_grid=torch.zeros(
                        self.PRACH_SHAPE,
                        dtype=torch.complex128,
                        device=self.context.device,
                    ),
                    receiver=receiver,
                    rng_final_offset=stream.offset.clone(),
                    physical_receive_grid=physical_receive_grid,
                )
            )
        return PuschHarqResult(
            slots=tuple(slots),
            redundancy_versions=tuple(scheduled_rvs),
            new_data_indicators=tuple(scheduled_ndis),
            rng_final_offset=stream.offset.clone(),
            configs=tuple(scheduled_configs),
        )

    def _reset(self) -> None:
        for transmitter in self._transmitters:
            transmitter.reset()
        self._estimators = ()
        self._stream = None
        self._channel_matrix = None
        self._components = None


__all__ = [
    "PuschHarqProcessState",
    "PuschHarqPlan",
    "PuschHarqResult",
    "PuschMultiUeHarqPlan",
    "PuschMultiUeHarqResult",
    "PuschMultiUePersistentPlan",
    "PuschMultiUePersistentResult",
    "advance_pusch_harq_state",
    "schedule_pusch_harq_attempt",
]
