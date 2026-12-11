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

"""GPU-native mMIMO SRS-state/UL-beamforming/PUSCH performance flow."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from aerial_lls.case_policy import resolve_ulmix_artifact_profile
from aerial_lls.channel.cdl_parameters import CDL_PARAM
from aerial_lls.channel.config import AwgnChannelConfig, CdlChannelConfig
from aerial_lls.fec.crc import add_crc_batch
from aerial_lls.pusch.performance import PuschPerformanceResult, _rms_error
from aerial_lls.pusch.performance_config import PuschMmimoPerformanceConfig
from aerial_lls.pusch.receiver import PuschRxResult
from aerial_lls.pusch.receiver_performance import (
    _data_post_eq_evm_energies,
    _dmrs_post_eq_evm_energies,
)
from aerial_lls.runtime import ExecutionPolicy
from aerial_lls.sim.measurements import last_dmrs_measurement_db, mean_reported_db
from aerial_lls.sim.slots.ulmix_config import UlMixCaseConfig, UlMixRngEvent
from aerial_lls.sim.slots.uplink import UlMixCasePlan, UlMixCaseResult

if TYPE_CHECKING:
    from aerial_lls.pusch.config import PuschCaseConfig
    from aerial_lls.pusch.workflow import PuschCaseResult


def _receiver_measurements(
    receiver: PuschRxResult,
    pusch,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return one slot's reported measurements for the first mMIMO UE."""

    first = 12 * (pusch.allocation.start_prb_one_based - 1)
    frequency = torch.arange(
        first,
        first + 12 * pusch.allocation.rb_size,
        dtype=torch.int64,
        device=receiver.receive_grid.device,
    )
    estimates = receiver.trace["channel_estimate"]
    receive_antennas = estimates.shape[0]
    rsrp_positions = torch.stack(
        [
            torch.sum(
                torch.abs(estimates[..., position].index_select(2, frequency)) ** 2
            )
            / (pusch.allocation.rb_size * 12 * receive_antennas)
            for position in range(estimates.shape[-1])
        ]
    )
    rsrp = rsrp_positions.mean().repeat(estimates.shape[-1])
    noise = receiver.equalizer.noise_variance
    noise_db = 10 * torch.log10(torch.mean(noise, dim=1)) + 0.5
    sinr_db = 10 * torch.log10(rsrp) - noise_db

    residual = receiver.equalizer.residual_error
    if residual.ndim == 2:
        allocated_residual = residual.index_select(1, frequency).unsqueeze(-1)
    elif residual.ndim == 3:
        allocated_residual = residual.index_select(1, frequency)
    else:
        allocated_residual = residual.reshape(residual.shape[0], -1, 1)
    inverse_residual = torch.real(torch.mean(1 / allocated_residual, dim=(0, 1))).clamp(
        min=1e-20
    )
    post_eq_sinr_db = 10 * torch.log10(inverse_residual)
    return (
        receiver.equalizer.cfo_hz.reshape(-1)[-1],
        receiver.equalizer.timing_microseconds.reshape(-1)[-1],
        sinr_db.reshape(-1)[-1],
        last_dmrs_measurement_db(post_eq_sinr_db),
    )


def _initial_rng_offset(config: PuschMmimoPerformanceConfig) -> int:
    channel = config.pusch[-1].channel
    if isinstance(channel, AwgnChannelConfig):
        return channel.matrix_rng_offset + (
            0
            if channel.channel_type == "P2P"
            else 2 * channel.input_antennas * channel.output_antennas
        )
    if isinstance(channel, CdlChannelConfig):
        profile_suffix = {
            "CDL-A-customized": "A",
            "CDL-B": "B",
            "CDL-C": "C",
        }[channel.profile]
        cluster_count = len(CDL_PARAM[f"DPA_{profile_suffix}"])
        cdl_draws = cluster_count * 20 * 8
        return channel.fixture_rng_offset + 2 * cdl_draws
    raise TypeError("mMIMO performance requires AWGN or CDL channels")


def _code_block_error_count(
    receiver: PuschRxResult,
    pusch,
) -> torch.Tensor:
    """Count failed code-block CRCs using the MATLAB/LLS contract."""

    coding = pusch.coding
    if coding.code_blocks == 1:
        return receiver.transport_block_error.to(torch.int64)
    decoded = receiver.trace["decoded_code_blocks"]
    block_with_crc = decoded[: coding.code_block_payload_size]
    expected = add_crc_batch(block_with_crc[:-24], "24B")
    return (
        torch.any(expected != block_with_crc[: expected.shape[0]], dim=0)
        .sum()
        .to(torch.int64)
    )


def _slot_config(config: PuschMmimoPerformanceConfig) -> UlMixCaseConfig:
    last = config.pusch[-1]
    draws = (
        last.coding.transport_block_size
        + last.harq_ack_bit_length
        + last.csi_part1_bit_length
        + last.csi_part2_bit_length
    )
    events = tuple(
        UlMixRngEvent(
            ue_index=value.ue_index,
            channel="pusch",
            draw_count=(
                value.coding.transport_block_size
                + value.harq_ack_bit_length
                + value.csi_part1_bit_length
                + value.csi_part2_bit_length
            ),
            reset_seed=value.channel.rng_seed,
        )
        for value in config.pusch
    )
    return UlMixCaseConfig(
        case_id=config.case_id,
        slot_index=0,
        cell_config_index=0,
        prach=None,
        pucch=None,
        pusch=config.pusch,
        srs=config.srs,
        emit_cuphy=False,
        emit_fapi=False,
        negative_mode=0,
        rng_seed=7701,
        physical_ue_count=config.user_count,
        physical_gnb_antennas=64,
        receive_rng_seed=last.channel.rng_seed,
        receive_rng_offset=draws,
        rng_events=events,
        # Every auto-HARQ PUSCH transmitter resets the donor stream to
        # pdu.seed + slot (pdu.seed is zero here) before shared AWGN.  The
        # fast Torch noise generator is created after that reset.
        fast_noise_rng_seed=0,
        persistent_pusch_performance=True,
        artifact_profile=resolve_ulmix_artifact_profile(config.case_id),
        performance_initial_rng_offset=_initial_rng_offset(config),
        srs_state_enabled=True,
        srs_known_channel=config.known_channel,
        srs_update_slots=config.srs_update_slots,
    )


@dataclass(frozen=True, slots=True)
class PuschMmimoPerformanceExecution:
    """Aggregated mode-7 metrics plus the final shared-slot result."""

    metrics: PuschPerformanceResult
    final_slot: UlMixCaseResult
    slots_executed: int
    users: int
    per_user_transport_blocks: torch.Tensor
    per_user_transport_block_errors: torch.Tensor
    per_user_equation_post_eq_snr_db: torch.Tensor
    per_user_dmrs_evm_post_eq_snr_db: torch.Tensor
    per_user_data_evm_post_eq_snr_db: torch.Tensor


def _accumulate_mmimo_user_evm_energies(
    pusch: PuschCaseConfig,
    value: PuschCaseResult,
    index: int,
    dmrs_signal_energy: list[torch.Tensor | None],
    dmrs_error_energy: list[torch.Tensor | None],
    data_signal_energy: list[torch.Tensor | None],
    data_error_energy: list[torch.Tensor | None],
) -> None:
    """Accumulate one UE's DMRS and data EVM energies in slot order."""
    (dmrs_signal, dmrs_error) = _dmrs_post_eq_evm_energies(
        config=pusch,
        receive_grid=value.receiver.receive_grid,
        dmrs_sequence=value.transmit.trace["dmrs_sequence"],
        weights=value.receiver.equalizer.weights,
        cfo_angle=value.receiver.equalizer.cfo_angle,
        timing_offset=value.receiver.equalizer.timing_offset,
    )
    (data_signal, data_error) = _data_post_eq_evm_energies(
        pusch,
        value.receiver.trace["equalized_dft_symbols"],
        value.transmit.trace["modulated_symbols"],
    )
    dmrs_signal_energy[index] = (
        dmrs_signal
        if dmrs_signal_energy[index] is None
        else dmrs_signal_energy[index] + dmrs_signal
    )
    dmrs_error_energy[index] = (
        dmrs_error
        if dmrs_error_energy[index] is None
        else dmrs_error_energy[index] + dmrs_error
    )
    data_signal_energy[index] = (
        data_signal
        if data_signal_energy[index] is None
        else data_signal_energy[index] + data_signal
    )
    data_error_energy[index] = (
        data_error
        if data_error_energy[index] is None
        else data_error_energy[index] + data_error
    )


def _aggregate_mmimo_user_post_equalization_snr(
    per_user_equation_estimates: list[list[torch.Tensor]],
    dmrs_signal_energy: list[torch.Tensor | None],
    dmrs_error_energy: list[torch.Tensor | None],
    data_signal_energy: list[torch.Tensor | None],
    data_error_energy: list[torch.Tensor | None],
    real_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reduce retained equation and EVM measurements independently for each UE."""
    per_user_equation_post_eq_snr_db = torch.stack(
        [
            mean_reported_db(torch.stack(values))
            for values in per_user_equation_estimates
        ]
    )
    per_user_dmrs_evm_post_eq_snr_db = torch.stack(
        [
            10 * torch.log10(signal / error.clamp(min=torch.finfo(real_dtype).tiny))
            for (signal, error) in zip(
                dmrs_signal_energy, dmrs_error_energy, strict=True
            )
        ]
    )
    per_user_data_evm_post_eq_snr_db = torch.stack(
        [
            10 * torch.log10(signal / error.clamp(min=torch.finfo(real_dtype).tiny))
            for (signal, error) in zip(
                data_signal_energy, data_error_energy, strict=True
            )
        ]
    )
    return (
        per_user_equation_post_eq_snr_db,
        per_user_dmrs_evm_post_eq_snr_db,
        per_user_data_evm_post_eq_snr_db,
    )


class PuschMmimoPerformancePlan:
    """Execute the donor's repeated SRS -> UL-BFW -> PUSCH slot sequence."""

    def __init__(
        self,
        config: PuschMmimoPerformanceConfig,
        policy: ExecutionPolicy,
    ) -> None:
        self.config = config
        self.policy = policy
        self._slot = UlMixCasePlan(_slot_config(config), policy)

    @property
    def telemetry(self):
        """Expose the owned slot-plan telemetry before lifecycle teardown."""

        return self._slot.telemetry

    def run(self) -> PuschMmimoPerformanceExecution:
        self._slot.prepare()
        slot_count = (
            self.config.pusch[0].channel.frame_count
            * 10
            * 2 ** self.config.pusch[0].carrier.numerology
        )
        transport_errors = []
        code_block_error_counts = []
        cfo_estimates = []
        timing_estimates = []
        sinr_estimates = []
        post_eq_sinr_estimates = []
        per_user_equation_estimates = [[] for _ in range(self.config.user_count)]
        dmrs_signal_energy = [None] * self.config.user_count
        dmrs_error_energy = [None] * self.config.user_count
        data_signal_energy = [None] * self.config.user_count
        data_error_energy = [None] * self.config.user_count
        final: UlMixCaseResult | None = None
        attempts = [0] * self.config.user_count
        payloads: list[torch.Tensor | None] = [None] * self.config.user_count
        llr_buffers: list[torch.Tensor | None] = [None] * self.config.user_count
        rv_table = self.config.pusch[0].harq.redundancy_versions
        for _slot_index in range(slot_count):
            self._slot.configure_pusch_slot(_slot_index)
            self._slot.configure_pusch_harq(
                tuple(rv_table[attempt] for attempt in attempts),
                tuple(payloads),
                tuple(llr_buffers),
            )
            final = self._slot.run(None)
            if final.pusch is None:
                raise RuntimeError("mMIMO slot did not produce PUSCH results")
            for index, value in enumerate(final.pusch.users):
                pusch = self.config.pusch[index]
                cfo, timing, sinr, post_eq_sinr = _receiver_measurements(
                    value.receiver, pusch
                )
                per_user_equation_estimates[index].append(post_eq_sinr)
                if index == 0:
                    cfo_estimates.append(cfo)
                    timing_estimates.append(timing)
                    sinr_estimates.append(sinr)
                    post_eq_sinr_estimates.append(post_eq_sinr)
                _accumulate_mmimo_user_evm_energies(
                    pusch=pusch,
                    value=value,
                    index=index,
                    dmrs_signal_energy=dmrs_signal_energy,
                    dmrs_error_energy=dmrs_error_energy,
                    data_signal_energy=data_signal_energy,
                    data_error_energy=data_error_energy,
                )
            transport_errors.extend(
                value.receiver.transport_block_error.clone()
                for value in final.pusch.users
            )
            for index, value in enumerate(final.pusch.users):
                code_block_error_counts.append(
                    _code_block_error_count(
                        value.receiver,
                        self.config.pusch[index],
                    )
                )
            self._advance_harq_attempts(
                final=final,
                attempts=attempts,
                payloads=payloads,
                llr_buffers=llr_buffers,
            )
        if final is None:
            raise RuntimeError("mMIMO execution produced no slots")
        device = torch.device(self.policy.device)
        real_dtype = self.policy.real_dtype
        errors = torch.stack(transport_errors).to(torch.int64)
        per_user_transport_block_errors = errors.reshape(
            slot_count, self.config.user_count
        ).sum(dim=0)
        per_user_transport_blocks = torch.full(
            (self.config.user_count,),
            slot_count,
            dtype=torch.int64,
            device=device,
        )
        transport_blocks = torch.as_tensor(
            slot_count * self.config.user_count,
            dtype=torch.int64,
            device=device,
        )
        transport_block_errors = errors.sum()
        blocks_per_slot = sum(value.coding.code_blocks for value in self.config.pusch)
        code_blocks = torch.as_tensor(
            slot_count * blocks_per_slot, dtype=torch.int64, device=device
        )
        code_block_errors = torch.stack(code_block_error_counts).sum()
        zero = torch.zeros((), dtype=real_dtype, device=device)
        nan = torch.full((), torch.nan, dtype=real_dtype, device=device)
        cfo = torch.stack(cfo_estimates)
        timing = torch.stack(timing_estimates)
        sinr = torch.stack(sinr_estimates)
        post_eq_sinr = torch.stack(post_eq_sinr_estimates)
        (
            per_user_equation_post_eq_snr_db,
            per_user_dmrs_evm_post_eq_snr_db,
            per_user_data_evm_post_eq_snr_db,
        ) = _aggregate_mmimo_user_post_equalization_snr(
            per_user_equation_estimates=per_user_equation_estimates,
            dmrs_signal_energy=dmrs_signal_energy,
            dmrs_error_energy=dmrs_error_energy,
            data_signal_energy=data_signal_energy,
            data_error_energy=data_error_energy,
            real_dtype=real_dtype,
        )
        target_sinr = self.config.spec.required_snr_db + 10 * torch.log10(
            torch.as_tensor(
                self.config.pusch[0].allocation.layers,
                dtype=real_dtype,
                device=device,
            )
        )
        target_post_eq_sinr = self.config.spec.required_snr_db + 10 * torch.log10(
            torch.as_tensor(
                self.config.pusch[0].channel.output_antennas,
                dtype=real_dtype,
                device=device,
            )
        )
        metrics = PuschPerformanceResult(
            slots=(),
            code_blocks=code_blocks,
            code_block_errors=code_block_errors,
            transport_blocks=transport_blocks,
            transport_block_errors=transport_block_errors,
            cber=code_block_errors.to(real_dtype) / code_blocks,
            tber=transport_block_errors.to(real_dtype) / transport_blocks,
            cfo_error_hz=_rms_error(cfo, self.config.spec.cfo_hz),
            timing_error_microseconds=_rms_error(
                timing, self.config.spec.delay_seconds * 1e6
            ),
            sinr_measurement_db=sinr.mean(),
            post_eq_sinr_measurement_db=post_eq_sinr.mean(),
            dmrs_evm_post_eq_sinr_db=nan,
            data_evm_post_eq_sinr_db=nan,
            sinr_error_db=_rms_error(sinr, target_sinr),
            post_eq_sinr_error_db=_rms_error(post_eq_sinr, target_post_eq_sinr),
            channel_estimation_nmse_db=nan,
            csi1_bits=torch.zeros((), dtype=torch.int64, device=device),
            csi1_bit_errors=torch.zeros((), dtype=torch.int64, device=device),
            csi1_ber=zero,
            csi2_bits=torch.zeros((), dtype=torch.int64, device=device),
            csi2_bit_errors=torch.zeros((), dtype=torch.int64, device=device),
            csi2_ber=zero,
        )
        return PuschMmimoPerformanceExecution(
            metrics=metrics,
            final_slot=final,
            slots_executed=slot_count,
            users=self.config.user_count,
            per_user_transport_blocks=per_user_transport_blocks,
            per_user_transport_block_errors=per_user_transport_block_errors,
            per_user_equation_post_eq_snr_db=(per_user_equation_post_eq_snr_db),
            per_user_dmrs_evm_post_eq_snr_db=(per_user_dmrs_evm_post_eq_snr_db),
            per_user_data_evm_post_eq_snr_db=(per_user_data_evm_post_eq_snr_db),
        )

    def close(self) -> None:
        self._slot.reset()

    def _advance_harq_attempts(
        self,
        final: UlMixCaseResult,
        attempts: list[int],
        payloads: list[torch.Tensor | None],
        llr_buffers: list[torch.Tensor | None],
    ) -> None:
        """Advance per-UE HARQ attempts and retain failed payload and LLR snapshots."""
        for index, value in enumerate(final.pusch.users):
            attempt_count = attempts[index] + 1
            failed = bool(value.receiver.transport_block_error.item())
            maximum = self.config.pusch[index].harq.maximum_transmissions
            if not failed or attempt_count >= maximum:
                attempts[index] = 0
                payloads[index] = None
                llr_buffers[index] = None
            else:
                attempts[index] = attempt_count
                # Replay buffers are reused by the next slot; HARQ owns snapshots
                # of the failed attempt until its next transmission.
                payloads[index] = value.payload.clone()
                llr_buffers[index] = value.receiver.trace["derate_matched_llrs"].clone()


__all__ = [
    "PuschMmimoPerformanceExecution",
    "PuschMmimoPerformancePlan",
]
