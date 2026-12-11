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

"""Prepared device-backed ULMIX TX/link/RU/RX execution."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Callable, Iterable

import numpy as np
import torch

from aerial_lls.channel import (
    bfp_roundtrip,
    complex_fp16nv,
    derive_cdl_realization,
)
from aerial_lls.common import ofdm_demodulate, ofdm_modulate
from aerial_lls.prach.workflow import (
    PrachCasePlan,
    PrachCaseResult,
    PrachSharedTransmit,
)
from aerial_lls.pucch.workflow import PucchCasePlan, PucchCaseResult
from aerial_lls.pusch import (
    CdlChannelConfig,
    PuschCasePlan,
    PuschMultiUePlan,
    PuschMultiUeResult,
    PuschReceiveGrids,
    PuschSharedTransmit,
)
from aerial_lls.pusch import (
    PuschCaseResult as PuschCaseResult,
)
from aerial_lls.runtime import (
    DeviceContext,
    EntityIds,
    ExecutionPolicy,
    PreparedPlan,
    RuntimeTelemetry,
    ThreefryStream,
    UplinkOwnerComponents,
)
from aerial_lls.sim import (
    ChannelTxOutput,
    MixedUlLink,
    MixedUlPlanConfig,
    MixedUlPlanInput,
    MixedUlPlanResult,
    MixedUlSlotPlan,
)
from aerial_lls.sim.slots.ulmix_config import UlMixCaseConfig
from aerial_lls.srs.receiver import detect_srs
from aerial_lls.srs.workflow import SrsCasePlan, SrsCaseResult

if TYPE_CHECKING:
    from aerial_lls.sim.session.components import RuntimeComponentBinding


@dataclass(frozen=True, slots=True)
class UlMixCaseResult:
    """One accepted mixed slot and its channel-specific receiver products."""

    config: UlMixCaseConfig
    composition: MixedUlPlanResult
    prach: PrachCaseResult | None
    pucch: PucchCaseResult | None
    pusch: PuschMultiUeResult | None
    srs: SrsCaseResult | None
    static_beam_table: torch.Tensor | None = None
    post_update_carrier_ports: bool = False
    reuse_srs_receiver_outputs_for_artifacts: bool = False

    @property
    def case_id(self) -> int:
        return self.config.case_id

    @property
    def scenario(self) -> UlMixCaseConfig:
        """Compatibility name used by the mixed artifact compositor."""

        return self.config

    @property
    def passed(self) -> bool:
        if self.config.negative_mode:
            # Negative ULMIX rows deliberately overlap or invalidate channel
            # inputs; successful execution and artifact capture is the pass
            # criterion, not transport-block recovery.
            return True
        values = []
        if self.pucch is not None:
            values.append(self.pucch.passed)
        if self.pusch is not None:
            values.extend(
                not bool(user.receiver.transport_block_error.item())
                for user in self.pusch.users
            )
        if self.srs is not None:
            values.append(self.srs.passed)
        return all(values)

    @property
    def rng_final_offset(self) -> torch.Tensor:
        if self.config.enable_static_dynamic_beamforming and self.pusch is not None:
            return self.pusch.rng_final_offset
        return self.composition.rng_final_offset


def _pad_antennas(value: torch.Tensor, antennas: int) -> torch.Tensor:
    if value.shape[-1] == antennas:
        return value
    if value.shape[-1] > antennas:
        raise ValueError("ULMIX TX has more antenna ports than its physical UE")
    result = torch.zeros(
        (*value.shape[:-1], antennas), dtype=value.dtype, device=value.device
    )
    result[..., : value.shape[-1]] = value
    return result


def _ofdm_parameters(config: UlMixCaseConfig) -> dict[str, int]:
    if config.pusch:
        carrier = config.pusch[0].carrier
        return dict(
            subcarriers=carrier.subcarriers,
            symbols_per_slot=carrier.symbols_per_slot,
            fft_size=carrier.fft_size,
            cp_long=carrier.cp_long,
            cp_short=carrier.cp_short,
            numerology=carrier.numerology,
            slot_index=carrier.slot_index,
            samples_per_slot=carrier.samples_per_slot,
        )
    if config.pucch is not None:
        carrier = config.pucch.carrier
        return dict(
            subcarriers=carrier.subcarriers,
            symbols_per_slot=14,
            fft_size=carrier.fft_size,
            cp_long=carrier.cp_long,
            cp_short=carrier.cp_short,
            numerology=carrier.numerology,
            slot_index=config.slot_index,
            samples_per_slot=carrier.samples_per_slot(config.slot_index),
        )
    assert config.srs is not None
    carrier = config.srs.carrier
    return dict(
        subcarriers=carrier.subcarriers,
        symbols_per_slot=14,
        fft_size=carrier.fft_size,
        cp_long=carrier.cp_long,
        cp_short=carrier.cp_short,
        numerology=carrier.numerology,
        slot_index=config.slot_index,
        samples_per_slot=carrier.samples_per_slot(config.slot_index),
    )


def _time_domain(config: UlMixCaseConfig) -> bool:
    if config.pusch:
        return bool(config.pusch[0].channel.time_domain)
    if config.pucch is not None:
        return bool(config.pucch.time_domain_simulation)
    if config.srs is not None:
        return bool(config.srs.time_domain_simulation)
    return config.prach is not None


def _prepare_ulmix_transmit_context(ulmix_plan: UlMixCasePlan):
    """Resolve OFDM settings and initialize the slot transmitter RNG using the existing persistence policy."""
    time_domain = _time_domain(ulmix_plan.config)
    params = _ofdm_parameters(ulmix_plan.config)
    mod = {
        key: params[key]
        for key in (
            "fft_size",
            "cp_long",
            "cp_short",
            "numerology",
            "slot_index",
            "samples_per_slot",
        )
    }
    if ulmix_plan.config.persistent_pusch_performance:
        if ulmix_plan._performance_slot_index == 0:
            ulmix_plan._stream.reset(ulmix_plan.config.rng_seed)
            ulmix_plan._stream.seek(ulmix_plan.config.performance_initial_rng_offset)
    else:
        ulmix_plan._stream.reset(ulmix_plan.config.rng_seed)
        # initChan prepares both UL and DL links. Identity P2P matrices
        # consume no draws in either direction before the first UE payload.
        p2p_count = sum(
            getattr(link.channel_config, "channel_type", "AWGN") == "P2P"
            for link in ulmix_plan._composition.config.links
        )
        ulmix_plan._stream.seek(
            69
            + 2
            * (ulmix_plan.config.physical_ue_count - p2p_count)
            * ulmix_plan._ue_antennas
            * ulmix_plan._composition.config.links[0].matrix.shape[1]
        )
    return (time_domain, params, mod)


def _transmit_ulmix_ue_allocations(ulmix_plan: UlMixCasePlan, time_domain, mod):
    """Transmit PUCCH and PUSCH allocations in the existing UE and channel draw order."""
    outputs: list[ChannelTxOutput] = []
    pucch_tx: list[object | None] = (
        [None] * len(ulmix_plan.config.pucch.pdus)
        if ulmix_plan.config.pucch is not None
        else []
    )
    pusch_plans = (
        ulmix_plan._pusch_multi.user_plans
        if ulmix_plan._pusch_multi is not None
        else (ulmix_plan._pusch_single,)
        if ulmix_plan._pusch_single is not None
        else ()
    )
    pusch_tx: list[PuschSharedTransmit | None] = [None] * len(pusch_plans)
    for ue_index in range(ulmix_plan.config.ue_count):
        _append_ulmix_pucch_transmissions(
            ulmix_plan=ulmix_plan,
            time_domain=time_domain,
            mod=mod,
            ue_index=ue_index,
            pucch_tx=pucch_tx,
            outputs=outputs,
        )
        for index, plan in enumerate(pusch_plans):
            _append_ulmix_pusch_transmission(
                ulmix_plan=ulmix_plan,
                time_domain=time_domain,
                plan=plan,
                ue_index=ue_index,
                index=index,
                pusch_tx=pusch_tx,
                outputs=outputs,
            )
    return (outputs, pucch_tx, pusch_tx)


def _append_ulmix_reference_transmissions(
    ulmix_plan: UlMixCasePlan, outputs, time_domain, mod
):
    """Append SRS and PRACH transmit products in the original allocation order."""
    srs_tx = ulmix_plan._srs.transmit_shared() if ulmix_plan._srs is not None else ()
    for index, tx in enumerate(srs_tx):
        grid = _pad_antennas(tx.grid, ulmix_plan._ue_antennas)
        outputs.append(
            ChannelTxOutput(
                f"srs-{index}",
                "srs",
                f"ue-{tx.pdu.ue_index}",
                time_waveform=ofdm_modulate(grid, **mod) if time_domain else None,
                regular_grid=None if time_domain else grid,
            )
        )
    prach_tx: PrachSharedTransmit | None = (
        ulmix_plan._prach.transmit_shared() if ulmix_plan._prach is not None else None
    )
    if prach_tx is not None:
        for tx, waveform in zip(
            prach_tx.transmitters, prach_tx.transmitter_waveforms, strict=True
        ):
            outputs.append(
                ChannelTxOutput(
                    f"prach-{tx.occasion_index}-{tx.ue_index}",
                    "prach",
                    f"ue-{tx.ue_index}",
                    time_waveform=waveform,
                )
            )
    return (srs_tx, prach_tx)


def _compose_ulmix_slot_receive(ulmix_plan: UlMixCasePlan, outputs):
    """Compose the shared slot and hand the persistent Threefry receive state back to the transmitter."""
    performance_noise_seed = None
    if (
        ulmix_plan.config.persistent_pusch_performance
        and ulmix_plan.policy.resolved_noise_backend == "threefry"
    ):
        snapshot = ulmix_plan._stream.snapshot()
        performance_noise_seed = snapshot.logical_seed
        ulmix_plan._composition.configure_receive_rng(
            snapshot.logical_seed, snapshot.logical_offset
        )
    composed = ulmix_plan._composition.run(MixedUlPlanInput(tuple(outputs)))
    if performance_noise_seed is not None:
        ulmix_plan._stream.reset(performance_noise_seed)
        ulmix_plan._stream.seek(int(composed.rng_final_offset.item()))
    return composed


def _project_ulmix_physical_receive_grids(composed, time_domain, params):
    """Project the shared RU waveform or frequency grids for physical channel reception."""
    ru = composed.ru_aggregate
    if time_domain:
        assert ru.time_waveform is not None
        assert ru.clean_time_waveform is not None
        demod = {
            key: params[key]
            for key in (
                "subcarriers",
                "symbols_per_slot",
                "fft_size",
                "cp_long",
                "cp_short",
                "numerology",
                "slot_index",
            )
        }
        physical_raw = ofdm_demodulate(ru.time_waveform, **demod)
        physical_clean = ofdm_demodulate(ru.clean_time_waveform, **demod)
        raw_prach = torch.empty(
            (0, physical_raw.shape[-1]),
            dtype=physical_raw.dtype,
            device=physical_raw.device,
        )
    else:
        assert ru.regular_grid is not None and ru.clean_regular_grid is not None
        physical_raw = ru.regular_grid
        physical_clean = ru.clean_regular_grid
        assert ru.prach_grid is not None
        raw_prach = ru.prach_grid
    return (ru, physical_raw, physical_clean, raw_prach)


def _resolve_ulmix_srs_channel_estimates(
    ulmix_plan: UlMixCasePlan, srs_tx, physical_clean, physical_raw, raw_prach, composed
):
    """Receive SRS and retain or refresh the cross-slot channel estimates with independent storage."""
    refresh_srs_state = (
        ulmix_plan._srs_estimate_state is None
        or ulmix_plan._srs_state_age >= ulmix_plan.config.srs_update_slots
    )
    skip_redundant_srs_receive = (
        ulmix_plan.config.persistent_pusch_performance
        and ulmix_plan.config.srs_state_enabled
        and (not refresh_srs_state)
        and (ulmix_plan._srs_estimate_state is not None)
    )
    srs_result = (
        None
        if skip_redundant_srs_receive
        else ulmix_plan._srs.receive_shared(
            srs_tx,
            clean=physical_clean,
            raw=physical_raw,
            raw_prach=raw_prach,
            rng_final_offset=composed.rng_final_offset,
        )
        if ulmix_plan._srs is not None
        else None
    )
    current_srs_estimates = _select_ulmix_current_srs_estimates(
        ulmix_plan, srs_result, physical_clean
    )
    srs_estimates = _retain_ulmix_srs_channel_estimates(
        ulmix_plan, current_srs_estimates
    )
    return (srs_result, srs_estimates)


def _prepare_ulmix_logical_receive_grids(
    ulmix_plan: UlMixCasePlan, physical_raw, physical_clean, srs_estimates
):
    """Apply dynamic projection and shared PUSCH receive beamforming after physical SRS reception."""
    # LLS first applies dynamic projection, then applies UL receive
    # beamforming once at the shared gNB boundary. PUCCH and PUSCH consume
    # the same post-beamforming grid; SRS intentionally consumed the
    # physical grid above before either operation.
    (logical_raw, logical_clean) = (physical_raw, physical_clean)
    if ulmix_plan.config.enable_dynamic_beamforming:
        interfaces = ulmix_plan.config.num_rx_ports
        if interfaces is None:
            raise RuntimeError("dynamic ULMIX requires a resolved receive-port count")
        logical_raw = physical_raw[..., :interfaces]
        logical_clean = physical_clean[..., :interfaces]
    pusch_receive_grids: PuschReceiveGrids | None = None
    if ulmix_plan._pusch_multi is not None:
        pusch_receive_grids = ulmix_plan._pusch_multi.prepare_receive_grids(
            logical_raw, logical_clean, srs_channel_estimates=srs_estimates
        )
        logical_raw = pusch_receive_grids.logical_raw
        logical_clean = pusch_receive_grids.logical_clean
    return (logical_raw, logical_clean, pusch_receive_grids)


def _receive_ulmix_pusch_allocations(
    ulmix_plan: UlMixCasePlan,
    pusch_tx,
    logical_clean,
    logical_raw,
    raw_prach,
    composed,
    srs_estimates,
    pusch_receive_grids,
    physical_raw,
):
    """Receive shared multi-UE or single-UE PUSCH allocations using the existing HARQ and physical-grid inputs."""
    if ulmix_plan._pusch_multi is not None:
        pusch_result = ulmix_plan._pusch_multi.receive_shared(
            tuple(pusch_tx),
            clean=logical_clean,
            raw=logical_raw,
            raw_prach=raw_prach,
            rng_final_offset=composed.rng_final_offset,
            srs_channel_estimates=srs_estimates,
            receive_grids=pusch_receive_grids,
        )
    elif ulmix_plan._pusch_single is not None:
        user = ulmix_plan._pusch_single.receive_shared(
            pusch_tx[0],
            clean=logical_clean,
            raw=logical_raw,
            raw_prach=raw_prach,
            rng_final_offset=composed.rng_final_offset,
            harq_llr_buffer=ulmix_plan._performance_llr_buffers[0]
            if ulmix_plan._performance_llr_buffers
            else None,
            physical_receive_grid=physical_raw
            if ulmix_plan.config.pusch[0].static_dynamic_beamforming_enabled
            else None,
            srs_channel_estimate=srs_estimates[0]
            if srs_estimates is not None
            else None,
        )
        pusch_result = PuschMultiUeResult(
            users=(user,),
            clean_receive_grid=logical_clean,
            channel_noise=logical_raw - logical_clean,
            raw_receive_grid=logical_raw,
            raw_prach_grid=raw_prach,
            rng_final_offset=composed.rng_final_offset,
        )
    else:
        pusch_result = None
    return pusch_result


def _project_ulmix_static_beam_artifacts(
    ulmix_plan: UlMixCasePlan, pucch_result, pusch_receive_grids, pusch_result
):
    """Project the existing shared quantized grid for static-beam PUSCH artifacts."""
    if (
        pusch_result is not None
        and ulmix_plan.config.enable_static_dynamic_beamforming
        and (pucch_result is not None)
    ):
        # LLS serializes the shared, quantized physical PUCCH grid as
        # static-beam PUSCH DataRx while the PUSCH detector owns its
        # logical-port projection independently.
        pusch_result = replace(
            pusch_result,
            users=tuple(
                (
                    replace(user, physical_receive_grid=pucch_result.detector_input)
                    for user in pusch_result.users
                )
            ),
        )
    elif (
        pusch_result is not None
        and ulmix_plan.config.enable_static_dynamic_beamforming
        and (ulmix_plan.config.bfp_for_cuphy not in (0, 16))
    ):
        # With a PUCCH allocation, its shared fronthaul projection above
        # already supplies MATLAB's post-BFP grid for PUSCH DataRx.  A
        # PUSCH-only static-beam slot must cross the same artifact-facing
        # round trip explicitly.  Keep ``raw_receive_grid`` unchanged:
        # saveTV_FAPI compresses that pre-decompression source to emit the
        # BFP byte streams, while DataRx/X_tf_fp16 serialize this view.
        artifact_source = pusch_result.raw_receive_grid
        if not (
            pusch_receive_grids is not None
            and pusch_receive_grids.ru_entry_fp16_applied
        ):
            artifact_source = complex_fp16nv(
                artifact_source, ulmix_plan.config.pusch[0].channel.fp16_algorithm
            ).to(artifact_source.dtype)
        artifact_grid = bfp_roundtrip(
            artifact_source,
            iq_width=ulmix_plan.config.bfp_for_cuphy,
            maximum_resource_elements=12
            * ulmix_plan.config.pusch[0].carrier.grid_resource_blocks,
        )
        pusch_result = replace(
            pusch_result,
            users=tuple(
                (
                    replace(user, physical_receive_grid=artifact_grid)
                    for user in pusch_result.users
                )
            ),
        )
    return pusch_result


def _generate_ulmix_static_beam_table(
    ulmix_plan: UlMixCasePlan, composed, pusch_result
):
    """Draw the static beam table and retain the existing artifact RNG offset."""
    static_beam_table = None
    if ulmix_plan.config.enable_static_dynamic_beamforming:
        table_stream = ThreefryStream(
            ulmix_plan.config.receive_rng_seed, device=ulmix_plan.context.device
        )
        table_stream.seek(int(composed.rng_final_offset.item()))
        count = (
            ulmix_plan.config.num_static_beam_idx
            * ulmix_plan.config.num_trx_beamforming
        )
        normals = table_stream.randn(2 * count)
        static_beam_table = (
            torch.complex(normals[:count], normals[count:])
            .mul_(2 ** (-0.5))
            .reshape(
                ulmix_plan.config.num_trx_beamforming,
                ulmix_plan.config.num_static_beam_idx,
            )
        )
        if pusch_result is not None:
            pusch_result = replace(
                pusch_result,
                static_beam_table=static_beam_table,
                rng_final_offset=table_stream.offset.clone(),
            )
    return (static_beam_table, pusch_result)


def _append_ulmix_pucch_transmissions(
    ulmix_plan: UlMixCasePlan, time_domain, mod, ue_index, pucch_tx, outputs
) -> None:
    """Append the selected UE PUCCH transmissions without changing PDU or payload draw order."""
    if ulmix_plan._pucch is not None:
        for index, pdu in enumerate(ulmix_plan.config.pucch.pdus):
            if pdu.ue_index != ue_index:
                continue
            tx = ulmix_plan._pucch.transmit_pdu_with_stream(index, ulmix_plan._stream)
            pucch_tx[index] = tx
            grid = _pad_antennas(tx.grid, ulmix_plan._ue_antennas)
            outputs.append(
                ChannelTxOutput(
                    f"pucch-{index}",
                    "pucch",
                    f"ue-{ue_index}",
                    time_waveform=ofdm_modulate(grid, **mod) if time_domain else None,
                    regular_grid=None if time_domain else grid,
                )
            )


def _append_ulmix_pusch_transmission(
    ulmix_plan: UlMixCasePlan, time_domain, plan, ue_index, index, pusch_tx, outputs
) -> None:
    """Append one matching PUSCH transmission and preserve persistent payload and slot RNG resets."""
    assert plan is not None
    if plan.config.ue_index != ue_index:
        return
    payload = (
        ulmix_plan._performance_payloads[index]
        if ulmix_plan._performance_payloads
        else None
    )
    new_payload = payload is None
    tx = plan.transmit_with_stream(
        ulmix_plan._stream,
        payload,
        reset_data_seed=not ulmix_plan.config.persistent_pusch_performance,
    )
    if ulmix_plan.config.persistent_pusch_performance and (
        ulmix_plan.policy.fidelity == "fast" or new_payload
    ):
        ulmix_plan._stream.reset(
            ulmix_plan._performance_slot_index
            % (10 * 2**plan.config.carrier.numerology)
        )
    pusch_tx[index] = tx
    grid = _pad_antennas(tx.transmit.resource_grid, ulmix_plan._ue_antennas)
    waveform = _pad_antennas(tx.transmit.time_waveform, ulmix_plan._ue_antennas)
    outputs.append(
        ChannelTxOutput(
            f"pusch-{index}",
            "pusch",
            f"ue-{ue_index}",
            time_waveform=waveform if time_domain else None,
            regular_grid=None if time_domain else grid,
        )
    )


def _select_ulmix_current_srs_estimates(
    ulmix_plan: UlMixCasePlan, srs_result, physical_clean
):
    """Select known-channel, cuPHY, or detector SRS estimates from the accepted physical reception."""
    current_srs_estimates = None
    if srs_result is not None:
        if ulmix_plan.config.srs_known_channel:
            current_srs_estimates = tuple(
                (
                    detect_srs(
                        physical_clean, tx, ulmix_plan.config.srs.carrier
                    ).channel_estimate
                    for tx in srs_result.transmitters
                )
            )
        elif srs_result.cuphy_outputs:
            current_srs_estimates = tuple(
                (value.Hest[:, None, :, :] for value in srs_result.cuphy_outputs)
            )
        else:
            current_srs_estimates = tuple(
                (value.channel_estimate for value in srs_result.detections)
            )
    return current_srs_estimates


def _retain_ulmix_srs_channel_estimates(
    ulmix_plan: UlMixCasePlan, current_srs_estimates
):
    """Refresh retained SRS storage, enforce availability, and advance its existing slot age."""
    if ulmix_plan.config.srs_state_enabled:
        if current_srs_estimates is not None and (
            ulmix_plan._srs_estimate_state is None
            or ulmix_plan._srs_state_age >= ulmix_plan.config.srs_update_slots
        ):
            # SRS graph outputs use stable replay buffers.  The estimate
            # state is retained across slots, so give it independent
            # storage before a later replay overwrites those buffers.
            ulmix_plan._srs_estimate_state = tuple(
                (estimate.clone() for estimate in current_srs_estimates)
            )
            ulmix_plan._srs_state_age = 0
        if ulmix_plan._srs_estimate_state is None:
            raise RuntimeError("SRS state is enabled without an estimate")
        srs_estimates = ulmix_plan._srs_estimate_state
        ulmix_plan._srs_state_age += 1
    else:
        # Match LLS ulRxBf: when enableSrsState is false, PUSCH
        # receive beamforming uses the per-UE channel matrices rather
        # than estimates produced by an SRS allocation in this slot.
        srs_estimates = None
    return srs_estimates


def _prepare_ulmix_channel_matrices(ulmix_plan: UlMixCasePlan, by_ue, output_antennas):
    """Prepare identity and deterministic random-phase matrices for physical UEs."""
    p2p_indices = {
        ue_index
        for ue_index, channel in by_ue.items()
        if getattr(channel, "channel_type", "AWGN") == "P2P"
    }
    random_indices = [
        index for index in range(ulmix_plan.config.ue_count) if index not in p2p_indices
    ]
    matrices = {}
    if random_indices:
        matrix_stream = ThreefryStream(
            ulmix_plan.config.rng_seed, device=ulmix_plan.context.device
        )
        matrix_stream.seek(69)
        matrix_size = ulmix_plan._ue_antennas * output_antennas
        # Identity P2P channels consume no RNG. Preserve the original batched
        # two-lane stride for every random-phase channel that remains.
        phase_span = matrix_stream.rand((2 * len(random_indices) - 1) * matrix_size)
        phases = (
            phase_span.unfold(0, matrix_size, 2 * matrix_size)
            .reshape(len(random_indices), output_antennas, ulmix_plan._ue_antennas)
            .transpose(1, 2)
        )
        if ulmix_plan.policy.fidelity == "fast":
            random_matrices = torch.polar(
                torch.ones_like(phases), phases * (2 * torch.pi)
            ).to(ulmix_plan.policy.complex_dtype)
        else:
            # Exact GenTV retains NumPy's configuration-time phase projection.
            projected = np.exp(2j * np.pi * phases.detach().cpu().numpy())
            random_matrices = torch.as_tensor(
                projected,
                dtype=ulmix_plan.policy.complex_dtype,
                device=ulmix_plan.context.device,
            )
        matrices.update(zip(random_indices, random_matrices, strict=True))
    if p2p_indices:
        identity = torch.eye(
            ulmix_plan._ue_antennas,
            output_antennas,
            dtype=ulmix_plan.policy.complex_dtype,
            device=ulmix_plan.context.device,
        )
        matrices.update((index, identity) for index in p2p_indices)
    return matrices


def _prepare_ulmix_physical_links(
    ulmix_plan: UlMixCasePlan, output_antennas, sample_period
):
    """Resolve channel ownership and prepare deterministic phase matrices and per-UE physical links."""
    by_ue = {}
    if ulmix_plan.config.prach is not None:
        by_ue.update(enumerate(ulmix_plan.config.prach.channels))
    if ulmix_plan.config.pucch is not None:
        by_ue.update(
            (
                (pdu.ue_index, channel)
                for (pdu, channel) in zip(
                    ulmix_plan.config.pucch.pdus,
                    ulmix_plan.config.pucch.channels,
                    strict=True,
                )
            )
        )
    if ulmix_plan.config.srs is not None:
        by_ue.update(
            (
                (pdu.ue_index, channel)
                for (pdu, channel) in zip(
                    ulmix_plan.config.srs.pdus,
                    ulmix_plan.config.srs.channels,
                    strict=True,
                )
            )
        )
    # PUSCH owns the shared physical radio-link model when SRS and PUSCH
    # coexist. SRS consumes the resulting grid; its local channel record
    # must not downgrade a CDL link to the reference AWGN matrix.
    by_ue.update(
        ((config.ue_index, config.channel) for config in ulmix_plan.config.pusch)
    )
    matrices = _prepare_ulmix_channel_matrices(ulmix_plan, by_ue, output_antennas)
    links = []
    for ue_index in range(ulmix_plan.config.ue_count):
        channel_config = by_ue.get(ue_index)
        if channel_config is None:
            raise ValueError(f"ULMIX UE {ue_index} has no resolved radio link")
        realization = (
            derive_cdl_realization(
                channel_config,
                device=ulmix_plan.context.device,
                dtype=ulmix_plan.policy.complex_dtype,
            )
            if isinstance(channel_config, CdlChannelConfig)
            else None
        )
        links.append(
            MixedUlLink(
                link_id=f"link-ue-{ue_index}-cell-0-ru-0",
                ue_id=f"ue-{ue_index}",
                radio_unit_id="ru-0",
                matrix=matrices[ue_index],
                gain=float(channel_config.gain),
                delay_seconds=float(channel_config.delay_seconds),
                cfo_hz=float(channel_config.cfo_hz),
                sample_period_seconds=float(sample_period),
                channel_config=channel_config,
                channel_realization=realization,
            )
        )
    return links


class UlMixCasePlan(PreparedPlan[None, UlMixCaseResult]):
    """Own one atomic mixed-slot execution and all accepted channel plans."""

    def __init__(
        self,
        config: UlMixCaseConfig,
        policy: ExecutionPolicy,
        *,
        context: DeviceContext | None = None,
        telemetry: RuntimeTelemetry | None = None,
    ) -> None:
        if policy.fidelity == "exact" and (
            policy.precision != "fp64" or policy.resolved_noise_backend != "threefry"
        ):
            raise ValueError("exact ULMIX requires fp64/Threefry")
        if policy.fidelity == "fast" and (
            policy.precision,
            policy.resolved_noise_backend,
        ) not in {
            ("fp32", "torch"),
            ("fp32", "threefry"),
            ("fp64", "threefry"),
        }:
            raise ValueError(
                "fast ULMIX requires fp32 with Torch or Threefry, "
                "or GenTV fp64/Threefry"
            )
        super().__init__(policy, context=context, telemetry=telemetry)
        self.config = config
        self._prach: PrachCasePlan | None = None
        self._pucch: PucchCasePlan | None = None
        self._pusch_single: PuschCasePlan | None = None
        self._pusch_multi: PuschMultiUePlan | None = None
        self._srs: SrsCasePlan | None = None
        self._composition: MixedUlSlotPlan | None = None
        self._stream = ThreefryStream(config.rng_seed, device=self.context.device)
        self._ue_antennas = 0
        self._srs_estimate_state: tuple[torch.Tensor, ...] | None = None
        self._srs_state_age = 0
        self._performance_payloads: tuple[torch.Tensor | None, ...] = ()
        self._performance_llr_buffers: tuple[torch.Tensor | None, ...] = ()
        self._performance_slot_index = 0

    @property
    def graph_supported(self) -> bool:
        return self.context.device.type == "cuda" and not self.graph_blockers

    @property
    def graph_blockers(self) -> tuple[str, ...]:
        if any(
            config.receiver.ldpc_early_termination_enabled
            for config in self.config.pusch
        ):
            return ("LDPC early termination requires eager execution",)
        return ()

    def runtime_component_bindings(
        self,
        cache_key: str,
        entities: tuple[EntityIds, ...],
    ) -> tuple[RuntimeComponentBinding, ...]:
        """Bind every child TX/RX and the one shared link/RU/FH path."""

        from aerial_lls.sim.drivers.uplink.pusch import PuschWorkflowDriver
        from aerial_lls.sim.session.components import (
            RuntimeComponentBinding,
            RuntimeOwnerRef,
        )

        if not cache_key or not entities:
            raise ValueError("ULMIX runtime bindings require signature/entities")

        def generic(
            components: UplinkOwnerComponents,
            tag: str,
            selected: tuple[EntityIds, ...],
        ) -> tuple[RuntimeComponentBinding, ...]:
            if len(components.ue_high_phy) != len(selected):
                raise ValueError(
                    f"ULMIX {tag} owner count does not match scheduled UEs"
                )
            values: list[RuntimeComponentBinding] = []
            for index, (ids, high, low, link) in enumerate(
                zip(
                    selected,
                    components.ue_high_phy,
                    components.ue_low_phy,
                    components.radio_links,
                    strict=True,
                )
            ):
                key = f"{cache_key}:{tag}:ue:{index}"
                values.extend(
                    (
                        RuntimeComponentBinding(
                            RuntimeOwnerRef("ue-high-phy", ids.ue_id), key, high
                        ),
                        RuntimeComponentBinding(
                            RuntimeOwnerRef("ue-low-phy", ids.ue_id), key, low
                        ),
                        RuntimeComponentBinding(
                            RuntimeOwnerRef("radio-link", ids.radio_link_id), key, link
                        ),
                    )
                )
            first = selected[0]
            shared = (
                ("phy-ru", first.radio_unit_id, components.phy_ru),
                (
                    "ru-fronthaul-endpoint",
                    first.radio_unit_id,
                    components.ru_fronthaul,
                ),
                (
                    "logical-fronthaul-transport",
                    first.fronthaul_association_id,
                    components.transport,
                ),
                (
                    "du-fronthaul-endpoint",
                    first.du_id,
                    components.du_fronthaul,
                ),
                ("phy-du", first.du_id, components.phy_du),
            )
            values.extend(
                RuntimeComponentBinding(
                    RuntimeOwnerRef(kind, owner_id),  # type: ignore[arg-type]
                    f"{cache_key}:{tag}",
                    component,
                )
                for kind, owner_id, component in shared
            )
            return tuple(values)

        bindings: list[RuntimeComponentBinding] = []
        if self._composition is not None:
            bindings.extend(
                generic(
                    self._composition.owner_components,
                    "shared",
                    entities[: len(self._composition.owner_components.ue_high_phy)],
                )
            )
        for tag, child in (
            ("prach", self._prach),
            ("pucch", self._pucch),
            ("srs", self._srs),
        ):
            if child is not None:
                bindings.extend(
                    generic(
                        child.owner_components,
                        tag,
                        entities[: len(child.owner_components.ue_high_phy)],
                    )
                )
        if self._pusch_single is not None:
            selected = (entities[self._pusch_single.config.ue_index],)
            bindings.extend(
                PuschWorkflowDriver._component_graph_bindings(
                    cache_key=f"{cache_key}:pusch",
                    graphs=(
                        (
                            self._pusch_single.config.ue_index,
                            self._pusch_single.components,
                            "0",
                        ),
                    ),
                    phy_du_owners=(),
                    entity_ids=selected,
                )
            )
        if self._pusch_multi is not None:
            ue_indices = tuple(
                dict.fromkeys(
                    value.config.ue_index for value in self._pusch_multi.user_plans
                )
            )
            selected = tuple(entities[index] for index in ue_indices)
            bindings.extend(
                PuschWorkflowDriver._component_graph_bindings(
                    cache_key=f"{cache_key}:pusch",
                    graphs=tuple(
                        (value.config.ue_index, value.components, str(index))
                        for index, value in enumerate(self._pusch_multi.user_plans)
                    ),
                    phy_du_owners=(("slot", self._pusch_multi.phy_du_component),),
                    entity_ids=selected,
                )
            )
        return tuple(bindings)

    def _prepare(self) -> None:
        if self.config.prach is not None:
            self._prach = PrachCasePlan(
                self.config.prach,
                self.policy,
                context=self.context,
                telemetry=self.telemetry,
            )
            self._prach.prepare()
        if self.config.pucch is not None:
            self._pucch = PucchCasePlan(
                self.config.pucch,
                self.policy,
                context=self.context,
                telemetry=self.telemetry,
            )
            self._pucch.prepare()
        if len(self.config.pusch) == 1:
            self._pusch_single = PuschCasePlan(
                self.config.pusch[0],
                self.policy,
                context=self.context,
                telemetry=self.telemetry,
            )
            self._pusch_single.prepare()
        elif self.config.pusch:
            self._pusch_multi = PuschMultiUePlan(
                self.config.pusch,
                self.policy,
                absolute_channel_offsets=True,
                context=self.context,
                telemetry=self.telemetry,
            )
            self._pusch_multi.prepare()
        if self.config.srs is not None:
            self._srs = SrsCasePlan(
                self.config.srs,
                self.policy,
                context=self.context,
                telemetry=self.telemetry,
            )
            self._srs.prepare()

        _unused_params = _ofdm_parameters(self.config)
        output_antennas = self.config.physical_gnb_antennas
        if self.config.pusch:
            first_channel = self.config.pusch[0].channel
            self._ue_antennas = first_channel.input_antennas
            snr_db = first_channel.snr_db
            sample_period = first_channel.sample_period_seconds
            _unused_channels = [item.channel for item in self.config.pusch]
        elif self.config.pucch is not None:
            carrier = self.config.pucch.carrier
            self._ue_antennas = carrier.ue_antennas
            snr_db = self.config.pucch.channels[0].snr_db
            sample_period = carrier.sample_period_seconds
            _unused_channels = list(self.config.pucch.channels)
        elif self.config.srs is not None:
            carrier = self.config.srs.carrier
            self._ue_antennas = carrier.ue_antennas
            snr_db = self.config.srs.channels[0].snr_db
            sample_period = carrier.sample_period_seconds
            _unused_channels = list(self.config.srs.channels)
        else:
            assert self.config.prach is not None
            carrier = self.config.prach.carrier
            self._ue_antennas = carrier.ue_antennas
            snr_db = self.config.prach.channels[0].snr_db
            sample_period = carrier.sample_period_seconds
            _unused_channels = list(self.config.prach.channels)

        links = _prepare_ulmix_physical_links(self, output_antennas, sample_period)
        allocations = tuple(
            (allocation_id, channel)
            for allocation_id, channel, _ue_index in self.config.allocation_bindings
        )
        self._composition = MixedUlSlotPlan(
            MixedUlPlanConfig(
                case_id=self.config.case_id,
                allocation_channels=allocations,
                links=tuple(links),
                snr_db=float(snr_db),
                receive_rng_seed=self.config.receive_rng_seed,
                receive_rng_offset=self.config.receive_rng_offset,
                fast_noise_rng_seed=self.config.fast_noise_rng_seed,
                # updateAlloc schedules PUCCH, then SRS, then PUSCH for each
                # UE. Later generators replace occupied REs in the shared UE
                # grid; disjoint allocations are unchanged by this policy.
                regular_grid_overwrite_order=("pucch", "srs", "pusch"),
            ),
            self.policy,
            context=self.context,
            telemetry=self.telemetry,
        )
        self._composition.prepare()

    def _run(self, inputs: None) -> UlMixCaseResult:
        if inputs is not None:
            raise ValueError("ULMIX GenTV does not accept external payloads")
        if self._composition is None:
            raise RuntimeError("ULMIX plan was not prepared")
        time_domain, params, mod = _prepare_ulmix_transmit_context(self)
        outputs, pucch_tx, pusch_tx = _transmit_ulmix_ue_allocations(
            self, time_domain, mod
        )
        snapshot = self._stream.snapshot()
        if not self.config.persistent_pusch_performance and (
            snapshot.logical_seed != self.config.receive_rng_seed
            or snapshot.logical_offset != self.config.receive_rng_offset
        ):
            raise RuntimeError(
                "ULMIX TX RNG traversal diverged from the live donor schedule: "
                f"got seed/offset {snapshot.logical_seed}/{snapshot.logical_offset}, "
                f"expected {self.config.receive_rng_seed}/{self.config.receive_rng_offset}"
            )
        srs_tx, prach_tx = _append_ulmix_reference_transmissions(
            ulmix_plan=self, outputs=outputs, time_domain=time_domain, mod=mod
        )
        composed = _compose_ulmix_slot_receive(self, outputs)
        ru, physical_raw, physical_clean, raw_prach = (
            _project_ulmix_physical_receive_grids(composed, time_domain, params)
        )
        srs_result, srs_estimates = _resolve_ulmix_srs_channel_estimates(
            ulmix_plan=self,
            srs_tx=srs_tx,
            physical_clean=physical_clean,
            physical_raw=physical_raw,
            raw_prach=raw_prach,
            composed=composed,
        )
        # LLS first applies dynamic projection, then applies UL receive
        # beamforming once at the shared gNB boundary. PUCCH and PUSCH consume
        # the same post-beamforming grid; SRS intentionally consumed the
        # physical grid above before either operation.
        logical_raw, logical_clean, pusch_receive_grids = (
            _prepare_ulmix_logical_receive_grids(
                ulmix_plan=self,
                physical_raw=physical_raw,
                physical_clean=physical_clean,
                srs_estimates=srs_estimates,
            )
        )
        pucch_result = (
            self._pucch.receive_shared(
                tuple(pucch_tx),
                clean=logical_clean,
                raw=logical_raw,
                raw_prach=raw_prach,
                rng_final_offset=composed.rng_final_offset,
                ru_entry_fp16_applied=(
                    pusch_receive_grids.ru_entry_fp16_applied
                    if pusch_receive_grids is not None
                    else False
                ),
            )
            if self._pucch is not None
            else None
        )
        prach_result = (
            self._prach.receive_shared(
                prach_tx,
                clean_samples=ru.clean_time_waveform,
                raw_samples=ru.time_waveform,
                rng_final_offset=composed.rng_final_offset,
            )
            if self._prach is not None and prach_tx is not None
            else None
        )
        pusch_result = _receive_ulmix_pusch_allocations(
            ulmix_plan=self,
            pusch_tx=pusch_tx,
            logical_clean=logical_clean,
            logical_raw=logical_raw,
            raw_prach=raw_prach,
            composed=composed,
            srs_estimates=srs_estimates,
            pusch_receive_grids=pusch_receive_grids,
            physical_raw=physical_raw,
        )
        pusch_result = _project_ulmix_static_beam_artifacts(
            ulmix_plan=self,
            pucch_result=pucch_result,
            pusch_receive_grids=pusch_receive_grids,
            pusch_result=pusch_result,
        )
        static_beam_table, pusch_result = _generate_ulmix_static_beam_table(
            self, composed, pusch_result
        )
        if self.config.persistent_pusch_performance:
            self._performance_slot_index += 1
        return UlMixCaseResult(
            config=self.config,
            composition=composed,
            prach=prach_result,
            pucch=pucch_result,
            pusch=pusch_result,
            srs=srs_result,
            static_beam_table=static_beam_table,
            reuse_srs_receiver_outputs_for_artifacts=(self.policy.fidelity == "fast"),
        )

    def _reset(self) -> None:
        for plan in (
            self._prach,
            self._pucch,
            self._pusch_single,
            self._pusch_multi,
            self._srs,
            self._composition,
        ):
            if plan is not None:
                plan.reset()
        self._prach = self._pucch = self._pusch_single = None
        self._pusch_multi = self._srs = self._composition = None
        self._srs_estimate_state = None
        self._srs_state_age = 0
        self._performance_payloads = ()
        self._performance_llr_buffers = ()
        self._performance_slot_index = 0

    def configure_pusch_harq(
        self,
        redundancy_versions: tuple[int, ...],
        payloads: tuple[torch.Tensor | None, ...],
        llr_buffers: tuple[torch.Tensor | None, ...],
    ) -> None:
        """Apply repeated-slot PUSCH auto-HARQ state to a prepared ULMIX plan."""

        if self._pusch_multi is not None:
            self._pusch_multi.configure_harq(redundancy_versions, llr_buffers)
        elif self._pusch_single is not None:
            if len(redundancy_versions) != 1 or len(llr_buffers) != 1:
                raise ValueError("single-UE HARQ state must contain one entry")
            self._pusch_single.configure_redundancy_version(redundancy_versions[0])
        else:
            raise RuntimeError("ULMIX plan has no PUSCH allocation")
        if len(payloads) != len(redundancy_versions):
            raise ValueError("HARQ payload inventory does not match")
        self._performance_payloads = payloads
        self._performance_llr_buffers = llr_buffers

    def configure_pusch_slot(self, frame_slot_index: int) -> None:
        """Advance slot-dependent PUSCH references for repeated simulation."""

        if self._pusch_multi is not None:
            self._pusch_multi.configure_slot(frame_slot_index)
        elif self._pusch_single is not None:
            self._pusch_single.configure_slot(frame_slot_index)
        else:
            raise RuntimeError("ULMIX plan has no PUSCH allocation")


def _print_ulmix_gentv_result_row(result) -> None:
    """Print the existing channel allocation counts and optional negative-test parameter details."""
    counts = {
        "prach": len(result.config.prach.occasions)
        if result.config.prach is not None
        else 0,
        "pucch": len(result.config.pucch.pdus)
        if result.config.pucch is not None
        else 0,
        "pusch": len(result.config.pusch),
        "srs": result.config.srs.scheduled_ue_count
        if result.config.srs is not None
        else 0,
    }
    suffix = ""
    if result.config.negative_mode:
        suffix = "  Negative TV enabled"
        if result.config.negative_mode == 1 and result.config.negative_pdu_fields:
            suffix += "  Invalid params:" + "".join(
                (
                    f" {name}:{value:4d}\t"
                    for (name, value) in result.config.negative_pdu_fields
                )
            )
    print(
        f"{result.case_id:2d}    {result.config.slot_index:2d}"
        f"     {result.config.cell_config_index:2d}"
        f"    {counts['prach']:2d}     {counts['pucch']:2d}"
        f"     {counts['pusch']:2d}     {counts['srs']:2d}{suffix}"
    )


def run_ulmix_tvs(
    case_ids: Iterable[int],
    output_root: Path | str,
    *,
    accepted_consumer: Callable[
        [object, UlMixCaseResult, UlMixCaseConfig, Path], object
    ],
    case_producer: Callable[[int], UlMixCaseConfig],
    **runtime: object,
) -> tuple[int, int, int, int, int]:
    """Execute selected ULMIX rows and pass accepted results to the caller.

    Numerical execution deliberately knows nothing about artifact inventories,
    renderers, or filesystems.  The regression layer supplies the terminal
    post-acceptance consumer and owns those concerns.
    """

    selected = tuple(int(value) for value in case_ids)
    root = Path(output_root) / "GPU_test_input"
    policy = ExecutionPolicy(
        device=str(runtime.get("device", "cuda:0")),
        fidelity=str(runtime.get("fidelity", "exact")),
        precision=str(runtime.get("precision", "fp64")),
        noise_backend=str(runtime.get("noise_backend", "threefry")),
    )
    from aerial_lls.runtime.gentv import (
        GentvCaseMetrics,
        GentvWorkflowExecution,
        WorkflowGentvExecutionSource,
        execute_gentv_source,
    )

    totals = GentvCaseMetrics()
    emit_rows = bool(runtime.get("emit_rows", False))
    phase_timing = bool(runtime.get("phase_timing", False))
    post_update_carrier_ports = bool(runtime.get("post_update_carrier_ports", False))
    from aerial_lls.sim import (
        PrachWorkflowDriver,
        PucchWorkflowDriver,
        SimulationSession,
        SrsWorkflowDriver,
    )

    sessions: dict[tuple[int, int], SimulationSession] = {}
    try:
        for case_id in selected:
            case_started = perf_counter()
            phase_started = case_started
            config = case_producer(case_id)
            config_elapsed = perf_counter() - phase_started
            phase_started = perf_counter()
            session_key = (config.ue_count, config.numerology)
            session = sessions.get(session_key)
            if session is None:
                session = SimulationSession(
                    policy,
                    ue_count=config.ue_count,
                    channel_drivers=(
                        PrachWorkflowDriver(),
                        PucchWorkflowDriver(),
                        SrsWorkflowDriver(),
                    ),
                )
                sessions[session_key] = session
            slot = resolve_ulmix_slot(config, topology=session.topology)
            prepare_elapsed = perf_counter() - phase_started
            phase_started = perf_counter()

            def execute_workflow() -> GentvWorkflowExecution:
                slot_result = session.run_ul_slot(slot)
                result = replace(
                    slot_result.allocations[0].accepted,
                    post_update_carrier_ports=(
                        post_update_carrier_ports
                        or config.artifact_profile.ulmix_high_case_carrier_ports
                        or any(
                            item.ul_receive_beamforming_enabled for item in config.pusch
                        )
                    ),
                )
                return GentvWorkflowExecution(result, slot_result)

            accepted_case = execute_gentv_source(
                WorkflowGentvExecutionSource(
                    case_id,
                    execute_workflow,
                )
            )
            result = accepted_case.accepted
            execute_elapsed = perf_counter() - phase_started
            phase_started = perf_counter()
            if config.configuration_provenance is None:
                raise ValueError(
                    "catalog ULMIX configuration has no authored provenance"
                )
            outcome = accepted_consumer(accepted_case, result, config, root)
            artifact_elapsed = perf_counter() - phase_started
            phase_started = perf_counter()
            metrics = getattr(outcome, "metrics", outcome)
            if not isinstance(metrics, GentvCaseMetrics):
                raise TypeError("ULMIX accepted consumer must return GenTV metrics")
            totals = totals.combine(metrics)
            if emit_rows:
                _print_ulmix_gentv_result_row(result)
            bookkeeping_elapsed = perf_counter() - phase_started
            if phase_timing:
                print(
                    f"ULMIX_PHASE case={case_id} "
                    f"config={config_elapsed:.6f} "
                    f"prepare={prepare_elapsed:.6f} "
                    f"execute={execute_elapsed:.6f} "
                    f"artifact={artifact_elapsed:.6f} "
                    f"bookkeeping={bookkeeping_elapsed:.6f} "
                    f"total={perf_counter() - case_started:.6f}"
                )
    finally:
        for session in sessions.values():
            session.close()
    # LLS returns (nTC, err, nCuphyTV, nFapiTV, detErr).  ULMIX has no
    # independent compliance checks, so the first two fields remain zero.
    return totals.mixed_counts()


def resolve_ulmix_slot(
    config: UlMixCaseConfig,
    *,
    topology: object | None = None,
) -> object:
    """Bind one typed ULMIX case to a channel-neutral session topology."""

    from aerial_lls.sim.control.scheduling import (
        AllocationId,
        ResolvedSlot,
        ResourceFootprint,
        ScheduledAllocation,
    )
    from aerial_lls.sim.session import SimulationTopology

    resolved_topology = (
        SimulationTopology.with_ues(config.ue_count) if topology is None else topology
    )
    if not isinstance(resolved_topology, SimulationTopology):
        raise TypeError("ULMIX topology must be a SimulationTopology")
    allocations = []
    for allocation_id, channel, ue_index in config.allocation_bindings:
        entities = resolved_topology.entities_for_ue_index(ue_index)
        allocations.append(
            ScheduledAllocation(
                allocation_id=AllocationId(allocation_id),
                channel=channel,
                ue_id=entities.ue_id,
                cell_id=entities.cell_id,
                radio_unit_id=entities.radio_unit_id,
                radio_link_id=entities.radio_link_id,
                footprint=ResourceFootprint(
                    "prach_occasion" if channel == "prach" else "regular_grid",
                    0,
                ),
                workflow=config,
            )
        )
    return ResolvedSlot(
        slot_index=config.slot_index,
        numerology=config.numerology,
        allocations=tuple(allocations),
    )


__all__ = [
    "UlMixCasePlan",
    "UlMixCaseResult",
    "run_ulmix_tvs",
    "resolve_ulmix_slot",
]
