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

"""Ordered, typed mixed-downlink slot composition."""

from __future__ import annotations

import importlib
from dataclasses import dataclass, replace
from typing import Any, Protocol

import numpy as np
import torch

from aerial_lls.bfw.contribution import bfw_tx_contribution
from aerial_lls.bfw.transmitter import generate_bfw
from aerial_lls.csirs.contribution import csirs_tx_contribution
from aerial_lls.csirs.transmitter import transmit_csirs
from aerial_lls.fronthaul import FronthaulTransfer
from aerial_lls.interop.matlab.structure import struct
from aerial_lls.pdcch.contribution import pdcch_tx_contribution
from aerial_lls.pdcch.transmitter import transmit_pdcch
from aerial_lls.pdsch.contribution import pdsch_tx_contribution
from aerial_lls.pdsch.transmitter import transmit_pdsch
from aerial_lls.runtime.artifact_request import request_artifact
from aerial_lls.runtime.layout import reshape_fortran
from aerial_lls.runtime.numerical_policy import active_dtype_policy, resolve_device
from aerial_lls.runtime.profiling import profile_start, record_profile_event
from aerial_lls.sim.control.fapi_artifact import FapiArtifactSnapshot
from aerial_lls.sim.slots.stages import (
    DlDuTransmit,
    DlPduIntent,
    DlRadioLinkOutput,
    DlRuTransmit,
    DlUeRxInput,
    DownlinkSlotStages,
)
from aerial_lls.ssb.contribution import ssb_tx_contribution
from aerial_lls.ssb.transmitter import transmit_ssb


class DlTxContribution(Protocol):
    allocation_id: str
    channel: str
    pdu_index: int
    ue_indices: tuple[int, ...]
    pdu: Any
    closes_group: bool


@dataclass(frozen=True, slots=True)
class CompatibilityDlTxContribution:
    allocation_id: str
    channel: str
    pdu_index: int
    ue_indices: tuple[int, ...]
    pdu: Any
    closes_group: bool


@dataclass(frozen=True, slots=True)
class MixedDlPlanInput:
    contributions: tuple[DlTxContribution, ...]


@dataclass(frozen=True, slots=True)
class MixedDlPlanResult:
    contributions: tuple[DlTxContribution, ...]
    frequency_grid: torch.Tensor
    remapped_grid: Any
    remapped_transpose: Any
    pdsch_pdu_count: int
    bfw_state: Any | None


@dataclass(frozen=True, slots=True)
class DlRuPlanInput:
    composition: MixedDlPlanResult
    fapi_pdus: tuple[Any, ...]


@dataclass(frozen=True, slots=True)
class DlRuPlanResult:
    frequency_grid: torch.Tensor
    time_waveform: torch.Tensor | None
    fronthaul_messages: tuple[Any, ...]
    modulation_compression_messages: tuple[Any, ...]


@dataclass(frozen=True, slots=True)
class AcceptedMixedDlInput:
    contributions: tuple[DlTxContribution, ...]
    frequency_grid: torch.Tensor
    time_waveform: torch.Tensor | None
    clean_signals: tuple[torch.Tensor | None, ...]
    received_signals: tuple[torch.Tensor | None, ...]
    ue_pdus: tuple[tuple[Any, ...], ...]
    time_domain: bool


def ordered_downlink_contributions(
    pdus: tuple[Any, ...] | list[Any],
    *,
    ue_count: int | None = None,
) -> tuple[DlTxContribution, ...]:
    counters: dict[str, int] = {}
    contributions: list[DlTxContribution] = []
    for pdu in pdus:
        channel = str(pdu.type)
        counters[channel] = counters.get(channel, 0) + 1
        index = int(getattr(pdu, f"{channel}PduIdx", counters[channel]))
        if channel == "pdsch":
            contribution = pdsch_tx_contribution(pdu, index)
        elif channel == "csirs":
            contribution = csirs_tx_contribution(pdu, index)
        elif channel == "ssb":
            if ue_count is None:
                raise ValueError("SSB contribution requires the slot UE count")
            contribution = ssb_tx_contribution(pdu, index, ue_count=ue_count)
        elif channel == "pdcch":
            contribution = pdcch_tx_contribution(pdu, index)
        elif channel == "bfw":
            contribution = bfw_tx_contribution(pdu, index)
        else:
            raise ValueError(f"unsupported mixed DL contribution {channel!r}")
        contributions.append(contribution)
    allocation_ids = tuple(value.allocation_id for value in contributions)
    if len(allocation_ids) != len(set(allocation_ids)):
        raise ValueError("mixed DL contribution allocation IDs must be unique")
    return tuple(contributions)


class MixedDlSlotPlan:
    """Compose one mixed DL slot without reordering channel contributions."""

    def __init__(self, phy: Any) -> None:
        self.phy = phy
        self.last_composition: MixedDlPlanResult | None = None
        self.last_ru_result: DlRuPlanResult | None = None
        self._link_outputs: dict[int, DlRadioLinkOutput] = {}
        self._ue_inputs: dict[int, DlUeRxInput] = {}

    def run(self, inputs: MixedDlPlanInput) -> MixedDlPlanResult:
        carrier = self.phy.Config.carrier
        control = self.phy.Config.SimCtrl
        table = self.phy.Config.table
        table.SimCtrl = control
        if "tx" not in self.phy:
            self.phy.tx = struct(Xtf_frame=[])
        grid = torch.zeros(
            (
                carrier.N_grid_size_mu * carrier.N_sc_RB,
                carrier.N_symb_slot,
                carrier.numTxPort,
            ),
            dtype=active_dtype_policy().complex,
            device=resolve_device(),
        )
        if carrier.idxSubframe == 0 and carrier.idxSlot == 0:
            self.phy.tx.Xtf_frame = []
        pdu_lists = {
            "ssb": [],
            "pdcch": [],
            "pdsch": [],
            "csirs": [],
            "bfw": [],
        }
        remapped: Any = []
        remapped_transpose: Any = []
        bfw_state = None
        tv_name = getattr(control.genTV, "TVname", "<unknown>")

        for contribution in inputs.contributions:
            channel = contribution.channel
            if channel not in pdu_lists:
                raise ValueError("pdu type is not supported ...")
            pdu_lists[channel].append(contribution.pdu)
            if channel == "ssb":
                grid = self._compose_ssb_group(
                    contribution=contribution,
                    pdu_lists=pdu_lists,
                    channel=channel,
                    carrier=carrier,
                    grid=grid,
                )
            elif channel == "pdcch":
                grid = self._compose_pdcch_group(
                    contribution=contribution,
                    pdu_lists=pdu_lists,
                    channel=channel,
                    table=table,
                    carrier=carrier,
                    grid=grid,
                )
            elif channel == "pdsch":
                if contribution.closes_group:
                    started = profile_start(synchronize_device=True)
                    pdsch_result = transmit_pdsch(
                        pdu_lists[channel],
                        table,
                        carrier,
                        grid,
                        csirs_pdu_list=pdu_lists["csirs"],
                        downlink_channels=getattr(self.phy, "Chan_DL", []),
                    )
                    self.phy.pdsch = pdsch_result.compatibility_state
                    record_profile_event(
                        "pdsch_tx.gen_pdsch",
                        started,
                        synchronize_device=True,
                        tv_name=tv_name,
                        pdu_count=len(pdu_lists[channel]),
                    )
                    grid = pdsch_result.resource_grid
                    remapped = pdsch_result.remapped_grid
                    remapped_transpose = pdsch_result.remapped_transpose
                state = self._select_channel_composition_state("pdsch")
                state.Xtf_remap = remapped
                state.Xtf_remap_trsnzp = remapped_transpose
                state.pduList = pdu_lists[channel]
                self.phy.Config.pdsch = state
            elif channel == "csirs":
                if contribution.closes_group:
                    csirs_result = transmit_csirs(
                        pdu_lists[channel], table, carrier, grid
                    )
                    grid = csirs_result.resource_grid
                    remapped = csirs_result.remapped_grid
                    remapped_transpose = csirs_result.remapped_transpose
                state = self._select_channel_composition_state("csirs")
                state.Xtf_remap = remapped
                state.Xtf_remap_trsnzp = remapped_transpose
                state.pduList = pdu_lists[channel]
                self.phy.Config.csirs = state
            elif contribution.closes_group:
                bfw_result = generate_bfw(
                    pdu_list=pdu_lists[channel],
                    carrier=carrier,
                    srs_estimate_database=self.phy.srsChEstDatabase,
                    power_normalization_algorithm=control.alg.bfwPowerNormAlg_selector,
                )
                bfw_state = self._select_channel_composition_state("bfw")
                bfw_state.bfwBuf = list(bfw_result.weights)
                bfw_state.bfwCompBuf = list(bfw_result.compressed_weights)
                bfw_state.pduList = pdu_lists[channel]
                self.phy.Config.bfw = bfw_state

        result = MixedDlPlanResult(
            contributions=inputs.contributions,
            frequency_grid=grid,
            remapped_grid=remapped,
            remapped_transpose=remapped_transpose,
            pdsch_pdu_count=len(pdu_lists["pdsch"]),
            bfw_state=bfw_state,
        )
        self.last_composition = result
        return result

    def route_to_ru(self, inputs: DlRuPlanInput) -> DlRuPlanResult:
        """Execute the ordered DU-to-RU compatibility boundary."""

        carrier = self.phy.Config.carrier
        control = self.phy.Config.SimCtrl
        table = self.phy.Config.table
        grid = inputs.composition.frequency_grid
        device, dtype = grid.device, grid.dtype
        tv_name = getattr(control.genTV, "TVname", "<unknown>")

        if control.genTV.fhMsgMode:
            started = profile_start(synchronize_device=True)
            parameters_started = profile_start(synchronize_device=True)
            parameters, _, compression = _required(
                "aerial_lls.fronthaul.genFhMsgParams", "genFhMsgParams"
            )(
                list(inputs.fapi_pdus),
                table,
                carrier,
                inputs.composition.remapped_grid,
            )
            record_profile_event(
                "pdsch_tx.fronthaul_parameters",
                parameters_started,
                synchronize_device=True,
                tv_name=tv_name,
                message_count=len(parameters),
                modcomp_count=len(compression),
            )
            snapshot_started = profile_start(synchronize_device=True)
            host_grid = _as_numpy_compatibility_grid(grid)
            record_profile_event(
                "pdsch_tx.fronthaul_host_snapshot",
                snapshot_started,
                synchronize_device=True,
                tv_name=tv_name,
            )
            encode_started = profile_start()
            messages, compressed_messages = _required(
                "aerial_lls.fronthaul.txFhMsg", "txFhMsg"
            )(parameters, host_grid, compression)
            record_profile_event(
                "pdsch_tx.fronthaul_encode",
                encode_started,
                tv_name=tv_name,
                message_count=len(messages),
                modcomp_count=len(compressed_messages),
            )
            decode_started = profile_start()
            received = _required("aerial_lls.fronthaul.rxFhMsg", "rxFhMsg")(
                messages if control.genTV.fhMsgMode == 1 else compressed_messages,
                carrier,
            )
            record_profile_event(
                "pdsch_tx.fronthaul_decode",
                decode_started,
                tv_name=tv_name,
            )
            compare_started = profile_start()
            if np.sum(np.abs(host_grid - received) ** 2) > 1:
                import warnings

                warnings.warn("modComp reconstruction error exceeds 1", stacklevel=2)
            grid = torch.as_tensor(received, dtype=dtype, device=device)
            record_profile_event(
                "pdsch_tx.fronthaul_compare_upload",
                compare_started,
                synchronize_device=True,
                tv_name=tv_name,
            )
            record_profile_event(
                "pdsch_tx.fronthaul_roundtrip",
                started,
                synchronize_device=True,
                tv_name=tv_name,
            )
        else:
            messages = []
            compressed_messages = []

        if control.capSamp.enable and carrier.idxSlotInFrame in list(
            np.atleast_1d(control.genTV.slotIdx)
        ):
            n_frequency, n_symbols, n_antennas = grid.shape
            iq_width, scale_offset, reference = 16, 0, 0
            if control.capSamp.isComp == 1:
                iq_width = np.atleast_1d(control.oranComp.iqWidth)[0]
                scale_offset = np.atleast_1d(control.oranComp.FSOffset)[0]
                reference = np.atleast_1d(control.oranComp.Ref_c)[0]
            grid = _required("aerial_lls.fronthaul.loadCapSamp", "loadCapSamp")(
                control.capSamp.fileName,
                0,
                iq_width,
                scale_offset,
                reference,
                control.oranComp.Nre_max,
                control.oranComp.max_amp_ul,
                n_frequency / 12,
                n_symbols,
                n_antennas,
            )
            grid = torch.as_tensor(grid, dtype=dtype, device=device)

        if (
            control.genTV.enable
            and control.genTV.FAPI
            and carrier.idxSlotInFrame in np.atleast_1d(control.genTV.slotIdx)
        ):
            if not request_artifact(
                "runsim.fapi",
                FapiArtifactSnapshot.capture(
                    gen_tv=control.genTV,
                    fapi_pdus=list(inputs.fapi_pdus),
                    config=self.phy.Config,
                    x_tf_uncomp=grid,
                    x_tf=grid,
                    xtf_remap=inputs.composition.remapped_grid,
                    xtf_remap_transpose=inputs.composition.remapped_transpose,
                    fh_messages=messages,
                    fh_messages_new=compressed_messages,
                    slot_index=carrier.idxSlotInFrame,
                    node="gNB",
                    table=table,
                    sim_is_uplink=0,
                    srs_chest_database=self.phy.srsChEstDatabase,
                ),
            ):
                raise RuntimeError(
                    "DL FAPI GenTV requires a post-commit artifact collector"
                )

        if control.enable_dynamic_BF:
            dynamic_started = profile_start(synchronize_device=True)
            weights = torch.cat(
                (
                    torch.eye(carrier.numTxPort, dtype=dtype, device=device),
                    torch.zeros(
                        (
                            carrier.numTxPort,
                            carrier.numTxAnt - carrier.numTxPort,
                        ),
                        dtype=dtype,
                        device=device,
                    ),
                ),
                dim=1,
            )
            grid = reshape_fortran(
                reshape_fortran(grid, (-1, grid.shape[2])) @ weights,
                (grid.shape[0], grid.shape[1], carrier.numTxAnt),
            )
            record_profile_event(
                "pdsch_tx.dynamic_bf_projection",
                dynamic_started,
                synchronize_device=True,
                tv_name=tv_name,
            )

        if control.enableDlTxBf:
            beamforming_started = profile_start(synchronize_device=True)
            grid = _required("aerial_lls.pdsch.dlTxBf", "dlTxBf")(
                grid,
                list(inputs.fapi_pdus),
                self.phy.srsState,
                table,
                getattr(self.phy, "Chan_DL", []),
                control,
            )
            record_profile_event(
                "pdsch_tx.dl_beamforming",
                beamforming_started,
                synchronize_device=True,
                tv_name=tv_name,
                pdu_count=inputs.composition.pdsch_pdu_count,
            )

        result = DlRuPlanResult(
            frequency_grid=grid,
            time_waveform=None,
            fronthaul_messages=tuple(messages),
            modulation_compression_messages=tuple(compressed_messages),
        )
        self.last_ru_result = result
        return result

    def record_time_waveform(self, waveform: torch.Tensor) -> DlRuPlanResult:
        if self.last_ru_result is None:
            raise RuntimeError("DU-to-RU plan has not executed")
        self.last_ru_result = replace(self.last_ru_result, time_waveform=waveform)
        return self.last_ru_result

    def begin_fanout(self, ue_count: int, *, time_domain: bool) -> None:
        self._link_outputs = {
            index: DlRadioLinkOutput(
                ue_index=index,
                clean_signal=None,
                received_signal=None,
                time_domain=time_domain,
            )
            for index in range(int(ue_count))
        }
        self._ue_inputs = {
            index: DlUeRxInput(
                ue_index=index,
                clean_signal=None,
                received_signal=None,
                pdus=(),
                time_domain=time_domain,
            )
            for index in range(int(ue_count))
        }

    def record_link_output(
        self,
        ue_index: int,
        clean_signal: torch.Tensor,
        received_signal: torch.Tensor,
        pdus: tuple[Any, ...],
        *,
        time_domain: bool,
    ) -> tuple[DlRadioLinkOutput, DlUeRxInput]:
        link = DlRadioLinkOutput(
            ue_index=int(ue_index),
            clean_signal=clean_signal,
            received_signal=received_signal,
            time_domain=time_domain,
        )
        ue_input = DlUeRxInput(
            ue_index=int(ue_index),
            clean_signal=clean_signal,
            received_signal=received_signal,
            pdus=tuple(pdus),
            time_domain=time_domain,
        )
        self._link_outputs[int(ue_index)] = link
        self._ue_inputs[int(ue_index)] = ue_input
        return link, ue_input

    def finalize_stages(self) -> DownlinkSlotStages:
        if self.last_composition is None or self.last_ru_result is None:
            raise RuntimeError("mixed DL slot has not completed DU/RU execution")
        intents = tuple(
            DlPduIntent(
                allocation_id=value.allocation_id,
                channel=value.channel,
                pdu_index=value.pdu_index,
                ue_indices=value.ue_indices,
                compatibility_pdu=value.pdu,
            )
            for value in self.last_composition.contributions
        )
        return DownlinkSlotStages(
            du_transmit=DlDuTransmit(intents, self.last_composition.frequency_grid),
            ru_transmit=DlRuTransmit(
                self.last_ru_result.frequency_grid,
                self.last_ru_result.time_waveform,
                FronthaulTransfer.logical_identity(
                    self.last_ru_result.frequency_grid,
                    direction="dl",
                    axes=("subcarrier", "symbol", "antenna"),
                ),
            ),
            link_outputs=tuple(
                self._link_outputs[index] for index in sorted(self._link_outputs)
            ),
            ue_rx_inputs=tuple(
                self._ue_inputs[index] for index in sorted(self._ue_inputs)
            ),
        )

    @staticmethod
    def accepted_stages(inputs: AcceptedMixedDlInput) -> DownlinkSlotStages:
        if len(inputs.clean_signals) != len(inputs.received_signals):
            raise ValueError("mixed DL link signal inventories do not match")
        if len(inputs.ue_pdus) != len(inputs.received_signals):
            raise ValueError("mixed DL UE inventory does not match link inventory")
        intents = tuple(
            DlPduIntent(
                allocation_id=value.allocation_id,
                channel=value.channel,
                pdu_index=value.pdu_index,
                ue_indices=value.ue_indices,
                compatibility_pdu=value.pdu,
            )
            for value in inputs.contributions
        )
        links = tuple(
            DlRadioLinkOutput(
                ue_index=index,
                clean_signal=clean,
                received_signal=received,
                time_domain=inputs.time_domain,
            )
            for index, (clean, received) in enumerate(
                zip(inputs.clean_signals, inputs.received_signals, strict=True)
            )
        )
        ue_inputs = tuple(
            DlUeRxInput(
                ue_index=index,
                clean_signal=inputs.clean_signals[index],
                received_signal=inputs.received_signals[index],
                pdus=pdus,
                time_domain=inputs.time_domain,
            )
            for index, pdus in enumerate(inputs.ue_pdus)
        )
        return DownlinkSlotStages(
            du_transmit=DlDuTransmit(intents, inputs.frequency_grid),
            ru_transmit=DlRuTransmit(
                inputs.frequency_grid,
                inputs.time_waveform,
                FronthaulTransfer.logical_identity(
                    inputs.frequency_grid,
                    direction="dl",
                    axes=("subcarrier", "symbol", "antenna"),
                ),
            ),
            link_outputs=links,
            ue_rx_inputs=ue_inputs,
        )

    def _select_channel_composition_state(self, field_name: str) -> Any:
        """Select the existing dictionary state or an empty channel struct."""
        # Keep both live field reads in the translated selection order.
        return (
            getattr(self.phy.Config, field_name)
            if isinstance(getattr(self.phy.Config, field_name), dict)
            else struct()
        )

    def _compose_ssb_group(
        self,
        contribution: DlTxContribution,
        pdu_lists: dict[str, list[Any]],
        channel: str,
        carrier: Any,
        grid: torch.Tensor,
    ) -> torch.Tensor:
        """Transmit a closed SSB group and publish its shared PDU list."""
        if contribution.closes_group:
            grid = transmit_ssb(
                pdu_list=pdu_lists[channel],
                ssb_config=self.phy.Config.ssb,
                carrier=carrier,
                resource_grid=grid,
            ).resource_grid
        self.phy.Config.ssb.pduList = pdu_lists[channel]
        return grid

    def _compose_pdcch_group(
        self,
        contribution: DlTxContribution,
        pdu_lists: dict[str, list[Any]],
        channel: str,
        table: Any,
        carrier: Any,
        grid: torch.Tensor,
    ) -> torch.Tensor:
        """Transmit a closed PDCCH group and publish its shared channel state."""
        if contribution.closes_group:
            grid = transmit_pdcch(
                pdu_list=pdu_lists[channel],
                tables=table,
                carrier=carrier,
                resource_grid=grid,
            ).resource_grid
        state = self._select_channel_composition_state("pdcch")
        state.pduList = pdu_lists[channel]
        self.phy.Config.pdcch = state
        return grid


def _required(module: str, name: str):
    return getattr(importlib.import_module(module), name)


def _as_numpy_compatibility_grid(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


__all__ = [
    "AcceptedMixedDlInput",
    "CompatibilityDlTxContribution",
    "DlTxContribution",
    "DlRuPlanInput",
    "DlRuPlanResult",
    "MixedDlPlanInput",
    "MixedDlPlanResult",
    "MixedDlSlotPlan",
    "ordered_downlink_contributions",
]
