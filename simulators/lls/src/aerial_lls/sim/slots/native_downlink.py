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

"""Native Phase-2 downlink slot execution.

This module preserves the accepted LLS numerical leaves while
placing their execution under the permanent Phase-2 component owners.  It is
deliberately channel-neutral: PDSCH, PDCCH, SSB, CSI-RS, and DLMIX all enter
through the same ordered FAPI/resource-grid/link/UE receive flow.
"""

from __future__ import annotations

import threading
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Callable

import torch

from aerial_lls.channel.noise import addNoise
from aerial_lls.channel.propagation import Channel
from aerial_lls.interop.matlab.payload import publish_matlab_global_rng
from aerial_lls.interop.matlab.structure import struct
from aerial_lls.runtime import (
    DownlinkOwnerComponents,
    require_numerical_execution_scope,
)
from aerial_lls.runtime.configuration_context import setSimCtrl as set_native_sim_ctrl
from aerial_lls.sim.configuration.convert_csi2 import (
    convert_CSI2_prms_from_FAPI_02_to_04,
)
from aerial_lls.sim.configuration.initBfChan import initBfChan
from aerial_lls.sim.configuration.initChan import initChan
from aerial_lls.sim.configuration.initgNB import initgNB
from aerial_lls.sim.configuration.initUE import initUE
from aerial_lls.sim.configuration.updateAlloc import updateAlloc
from aerial_lls.sim.configuration.updateCarrier import updateCarrier
from aerial_lls.sim.control.detection import checkDetError
from aerial_lls.sim.runsim.metrics import collectData
from aerial_lls.sim.runsim.schedule_support import (
    check_detection,
    couple_reciprocal_channel,
    initialize_optional_python,
    initialize_rf,
    load_combined_srs_bfw,
    set_global_sim_ctrl,
    skip_fast_pdsch_detection_slot,
    use_fast_pdsch_ue_batch,
)
from aerial_lls.sim.slots.downlink_plan import (
    AcceptedMixedDlInput,
    MixedDlSlotPlan,
    ordered_downlink_contributions,
)
from aerial_lls.sim.slots.stages import DownlinkSlotStages

from .downlink_receiver import (
    UeDlGenFreqDomainSig as owned_ue_dl_gen_frequency_signal,
)
from .downlink_receiver import (
    UeDlMacSendPduToPhy as owned_ue_dl_mac_send_pdu,
)
from .downlink_receiver import (
    UeDlPhyDetSig as owned_ue_dl_detect,
)
from .downlink_receiver import (
    advance_ue_receiver_slot as owned_advance_ue_receiver_slot,
)
from .downlink_transmitter import (
    gNbDlGenTimeDomainSig as owned_gnb_dl_gen_time_signal,
)
from .downlink_transmitter import (
    gNbDlMacSendPduToPhy as owned_gnb_dl_mac_send_pdu,
)
from .downlink_transmitter import (
    gNbDlPhyGenSig as owned_gnb_dl_generate,
)


@dataclass(slots=True)
class DuDownlinkEntityState:
    """Persistent DU-owned compatibility state."""

    system: Any
    gnb: Any
    tx_contributions: tuple[Any, ...] = ()
    slot_plan: MixedDlSlotPlan | None = None


@dataclass(slots=True)
class RadioUnitDownlinkEntityState:
    """Persistent RU products at the DU/RU and air-interface boundaries."""

    frequency_grid: torch.Tensor | None = None
    transmit_signal: torch.Tensor | None = None
    plan_result: Any | None = None


@dataclass(slots=True)
class UeDownlinkEntityState:
    """Persistent state owned by one destination UE."""

    user: Any
    receive_grid: torch.Tensor | None = None
    noiseless_grid: torch.Tensor | None = None


@dataclass(slots=True)
class RadioLinkDownlinkEntityState:
    """Persistent reciprocal channel state for one DU/RU-to-UE relation."""

    uplink_channel: Any
    downlink_channel: Any


@dataclass(slots=True)
class NativeDownlinkState:
    """Prepared persistent state partitioned by its runtime entity owners."""

    du: DuDownlinkEntityState
    radio_unit: RadioUnitDownlinkEntityState
    ue_entities: list[UeDownlinkEntityState]
    radio_link_entities: list[RadioLinkDownlinkEntityState]
    numerical_ops: "DownlinkNumericalOps"

    @property
    def system(self) -> Any:
        return self.du.system

    @property
    def gnb(self) -> Any:
        return self.du.gnb

    @property
    def users(self) -> list[Any]:
        return [entity.user for entity in self.ue_entities]

    @property
    def uplink_channels(self) -> list[Any]:
        return [entity.uplink_channel for entity in self.radio_link_entities]

    @property
    def downlink_channels(self) -> list[Any]:
        return [entity.downlink_channel for entity in self.radio_link_entities]


@dataclass(frozen=True, slots=True)
class DownlinkNumericalOps:
    """Numerical leaves selected for one prepared downlink execution."""

    gnb_mac_send: Callable[..., Any]
    gnb_generate: Callable[..., Any]
    gnb_time_signal: Callable[..., Any]
    ue_mac_send: Callable[..., Any]
    ue_frequency_signal: Callable[..., Any]
    ue_detect: Callable[..., Any]
    ue_advance: Callable[..., Any]


OWNED_DOWNLINK_NUMERICAL_OPS = DownlinkNumericalOps(
    gnb_mac_send=owned_gnb_dl_mac_send_pdu,
    gnb_generate=owned_gnb_dl_generate,
    gnb_time_signal=owned_gnb_dl_gen_time_signal,
    ue_mac_send=owned_ue_dl_mac_send_pdu,
    ue_frequency_signal=owned_ue_dl_gen_frequency_signal,
    ue_detect=owned_ue_dl_detect,
    ue_advance=owned_advance_ue_receiver_slot,
)

# Compatibility alias retained for plans created during the PDSCH-first
# migration stage.
OWNED_PDSCH_NUMERICAL_OPS = OWNED_DOWNLINK_NUMERICAL_OPS


def prepare_native_downlink(
    configuration: object,
    *,
    copy_configuration: bool = True,
    numerical_ops: DownlinkNumericalOps = OWNED_DOWNLINK_NUMERICAL_OPS,
) -> NativeDownlinkState:
    """Resolve configuration and construct persistent DL entity state once.

    ``copy_configuration=False`` transfers ownership of a fresh configuration
    into the prepared state. Callers that retain or reuse their input keep the
    default defensive copy.
    """

    system = deepcopy(configuration) if copy_configuration else configuration
    set_global_sim_ctrl(system.SimCtrl)
    set_native_sim_ctrl(system.SimCtrl)
    system.carrier = updateCarrier(system.carrier, system.SimCtrl)
    system = updateAlloc(system)
    system = convert_CSI2_prms_from_FAPI_02_to_04(system)
    control = system.SimCtrl
    set_global_sim_ctrl(control)
    set_native_sim_ctrl(control)
    initialize_optional_python(control, system)
    users = [initUE(system, index) for index in range(int(control.N_UE))]
    uplink_channels = [
        initChan(system, index, "UL") for index in range(int(control.N_UE))
    ]
    downlink_channels = [
        initChan(system, index, "DL") for index in range(int(control.N_UE))
    ]
    if control.enableUlDlCoSim:
        for uplink, downlink in zip(uplink_channels, downlink_channels, strict=True):
            couple_reciprocal_channel(uplink, downlink)
    system.Chan_UL = uplink_channels
    system.Chan_DL = downlink_channels
    initialize_rf(system)
    system.chan_BF = [
        initBfChan(item, getattr(control, "matlabRngStream", None))
        for item in getattr(system, "srsChEstBuff", [])
    ]
    load_combined_srs_bfw(system)
    gnb = initgNB(system)
    return NativeDownlinkState(
        du=DuDownlinkEntityState(system, gnb),
        radio_unit=RadioUnitDownlinkEntityState(),
        ue_entities=[UeDownlinkEntityState(user) for user in users],
        radio_link_entities=[
            RadioLinkDownlinkEntityState(uplink, downlink)
            for uplink, downlink in zip(uplink_channels, downlink_channels, strict=True)
        ],
        numerical_ops=numerical_ops,
    )


def _network_transmit(
    state: NativeDownlinkState,
    owners: DownlinkOwnerComponents,
) -> torch.Tensor:
    """Build typed FAPI intent and execute the PHY-DU/RU transmit stages."""

    gnb = state.gnb
    fapi_pdus, mac = state.numerical_ops.gnb_mac_send(gnb.Mac)
    gnb.Mac = mac
    gnb.FAPIpdu = fapi_pdus
    state.du.tx_contributions = ordered_downlink_contributions(
        fapi_pdus, ue_count=len(state.ue_entities)
    )
    state.du.slot_plan = MixedDlSlotPlan(gnb.Phy)
    gnb.Phy = owners.phy_du.run(
        "transmit",
        state.numerical_ops.gnb_generate,
        gnb.Phy,
        fapi_pdus,
        contributions=state.du.tx_contributions,
        plan=state.du.slot_plan,
    )
    if int(getattr(state.system.SimCtrl, "collectDataEvm", 0)):
        references = _pdsch_data_evm_references(state)
        if references:
            state.system.SimCtrl.pdschDataEvmReferences = references
    state.radio_unit.plan_result = state.du.slot_plan.last_ru_result
    frequency_grid = owners.project_network_grid(gnb.Phy.tx.Xtf)
    state.radio_unit.frequency_grid = frequency_grid
    if mac.Config.SimCtrl.timeDomainSim:
        gnb.Phy.tx.Xtf = frequency_grid
        gnb.Phy = owners.phy_ru.run(
            "ofdm-modulate", state.numerical_ops.gnb_time_signal, gnb.Phy
        )
        transmit = gnb.Phy.tx.Xt
        state.radio_unit.plan_result = state.du.slot_plan.record_time_waveform(transmit)
    else:
        transmit = frequency_grid
    state.radio_unit.transmit_signal = transmit
    state.du.slot_plan.begin_fanout(
        len(state.ue_entities), time_domain=bool(mac.Config.SimCtrl.timeDomainSim)
    )
    return transmit


def _receive_one_user(
    state: NativeDownlinkState,
    owners: DownlinkOwnerComponents,
    index: int,
    transmit: torch.Tensor,
    *,
    skip_detection: bool,
    pdsch_artifact_mode: str = "write",
    pdsch_shared_cache: dict[str, object] | None = None,
) -> None:
    """Propagate one physical link and execute the destination UE RX stages."""

    system = state.system
    control = system.SimCtrl
    link_entity = state.radio_link_entities[index]
    channel_output, channel = owners.radio_links[index].run(
        "propagate",
        Channel,
        transmit,
        link_entity.downlink_channel,
        control,
        system.carrier,
    )
    link_entity.downlink_channel = channel
    noisy = owners.radio_links[index].run(
        "add-noise", addNoise, channel_output, channel.SNR, control
    )
    ue_entity = state.ue_entities[index]
    ue_entity.noiseless_grid = channel_output
    ue_entity.receive_grid = noisy
    user = ue_entity.user
    if skip_detection:
        ue_entity.user = owners.ue_high_phy[index].run(
            "receive", state.numerical_ops.ue_advance, user
        )
        assert state.du.slot_plan is not None
        state.du.slot_plan.record_link_output(
            index,
            channel_output,
            noisy,
            tuple(getattr(ue_entity.user, "FAPIpdu", ())),
            time_domain=bool(control.timeDomainSim),
        )
        return

    pdus, mac = state.numerical_ops.ue_mac_send(user.Mac)
    user.Mac = mac
    user.FAPIpdu = pdus
    receive_grid = noisy
    if control.timeDomainSim:
        if control.enableCS:
            from aerial_lls.ssb.cellSearch import cellSearch

            user.Phy.csResult = owners.ue_low_phy[index].run(
                "receive", cellSearch, noisy, user.Phy.Config.carrier.Nfft
            )
        receive_grid, user.Phy = owners.ue_low_phy[index].run(
            "receive", state.numerical_ops.ue_frequency_signal, user.Phy, noisy
        )
    else:
        receive_grid = owners.ue_low_phy[index].run(
            "receive", lambda value=noisy: value
        )
    data_references = getattr(control, "pdschDataEvmReferences", None)
    if data_references is not None:
        user.Phy.Config.table.SimCtrl.pdschDataEvmReferences = data_references
    user.Phy, user.FAPIpdu = owners.ue_high_phy[index].run(
        "receive",
        state.numerical_ops.ue_detect,
        user.Phy,
        user.FAPIpdu,
        receive_grid,
        channel_output,
        pdsch_artifact_mode=pdsch_artifact_mode,
        pdsch_shared_cache=pdsch_shared_cache,
        pdsch_data_references=data_references,
    )
    ue_entity.user = user
    assert state.du.slot_plan is not None
    state.du.slot_plan.record_link_output(
        index,
        channel_output,
        noisy,
        tuple(user.FAPIpdu),
        time_domain=bool(control.timeDomainSim),
    )


def _pdsch_data_evm_references(
    state: NativeDownlinkState,
) -> dict[int, torch.Tensor]:
    """Return current-slot PDSCH data symbols keyed by scheduled RNTI."""

    pdsch_state = getattr(state.gnb.Phy, "pdsch", None)
    tx_data = tuple(getattr(pdsch_state, "txDataList", ()))
    pdus = tuple(
        pdu
        for pdu in getattr(state.gnb, "FAPIpdu", ())
        if getattr(pdu, "type", None) == "pdsch"
    )
    if len(pdus) != len(tx_data):
        raise RuntimeError("PDSCH data-EVM references do not match the PDU list")
    return {int(pdu.RNTI): data.Qams for pdu, data in zip(pdus, tx_data, strict=True)}


def _pdsch_receiver_controls(
    state: NativeDownlinkState,
    transmit: torch.Tensor,
    *,
    skip_detection: bool,
) -> tuple[dict[str, object] | None, tuple[str, ...]]:
    """Select LLS's fast multi-UE cache and observable-artifact policy.

    Every UE still executes in original order. Compatible fast PDSCH-only
    slots share deterministic prepared receiver state, skip construction of
    artifacts that legacy execution would overwrite, and defer only the final
    observable UE artifact. Exact and ineligible paths retain ``write`` for
    every UE.
    """

    ue_count = len(state.ue_entities)
    if skip_detection or not use_fast_pdsch_ue_batch(
        state.system.SimCtrl,
        state.system.testAlloc,
        state.users,
        transmit,
    ):
        return None, ("write",) * ue_count
    shared_cache: dict[str, object] = {"lock": threading.Lock()}
    return shared_cache, ("skip",) * (ue_count - 1) + ("defer",)


def _finalize_deferred_pdsch_artifact(state: NativeDownlinkState) -> None:
    """Publish the one final UE artifact retained by legacy overwrite order."""

    if not state.ue_entities:
        return
    configuration = state.ue_entities[-1].user.Phy.Config
    pdsch_state = getattr(configuration, "pdsch", None)
    snapshot = getattr(pdsch_state, "tvArtifactSnapshot", None)
    if snapshot is None:
        return
    from aerial_lls.pdsch.receiver import write_pdsch_artifact_snapshot

    if write_pdsch_artifact_snapshot(snapshot):
        snapshot.SimCtrl.genTV.idx += 1
    pdsch_state.pop("tvArtifactSnapshot", None)


def _apply_native_downlink_transmit_impairments(
    owners: DownlinkOwnerComponents, control: Any, system: Any, transmit: Any
) -> Any:
    """Apply downlink RF impairments under the existing time-domain guard."""
    if control.enable_DL_Tx_RF_impairments:
        if not control.timeDomainSim:
            raise ValueError("DL Tx RF impairments require time-domain simulation")
        from aerial_lls.rf.transmitter import addRfImpairments_DL_Tx

        transmit = owners.phy_ru.run(
            "rf-impairments", addRfImpairments_DL_Tx, system, transmit
        )
    return transmit


def _execute_native_downlink_slot(
    state: NativeDownlinkState,
    owners: DownlinkOwnerComponents,
    system: Any,
    control: Any,
) -> Any:
    """Transmit, receive, and collect one slot, returning the current controls."""
    if system.testAlloc.dl:
        transmit = _network_transmit(state, owners)
        transmit = _apply_native_downlink_transmit_impairments(
            owners=owners, control=control, system=system, transmit=transmit
        )
        skip_detection = skip_fast_pdsch_detection_slot(
            control, system.testAlloc, state.users
        )
        if control.enableUeRx:
            (shared_cache, artifact_modes) = _pdsch_receiver_controls(
                state, transmit, skip_detection=skip_detection
            )
            for index, artifact_mode in enumerate(artifact_modes):
                _receive_one_user(
                    state=state,
                    owners=owners,
                    index=index,
                    transmit=transmit,
                    skip_detection=skip_detection,
                    pdsch_artifact_mode=artifact_mode,
                    pdsch_shared_cache=shared_cache,
                )
            if shared_cache is not None:
                _finalize_deferred_pdsch_artifact(state)
        if not skip_detection:
            control = collectData(
                SimCtrl=control,
                UE=state.users,
                gNB=state.gnb,
                SysPar=system,
                Chan_DL=state.downlink_channels,
                Chan_UL=state.uplink_channels,
            )
            system.SimCtrl = control
            check_detection(system.testAlloc, control)
    return control


def execute_native_downlink(
    state: NativeDownlinkState,
    owners: DownlinkOwnerComponents,
) -> object:
    """Execute all requested slots and return the accepted compatibility view."""

    require_numerical_execution_scope("native-downlink.execute")
    system = state.system
    control = system.SimCtrl
    slots_per_subframe = int(system.carrier.N_slot_subframe_mu)
    stop_after = int(control.N_slot_run)
    for frame in range(int(control.N_frame)):
        control.idxFrame = frame + 1
        for subframe in range(int(system.carrier.N_subframe)):
            control.idxSubframe = subframe + 1
            for slot in range(slots_per_subframe):
                control.idxSlot = slot + 1
                control.global_idxSlot = (
                    2 ** int(system.carrier.mu) * (frame * 10 + subframe) + slot + 1
                )
                control = _execute_native_downlink_slot(
                    state=state, owners=owners, system=system, control=control
                )
                slot_in_frame = subframe * slots_per_subframe + slot
                if stop_after and slot_in_frame == stop_after - 1:
                    return _assemble_result(state)
    return _assemble_result(state)


def project_native_downlink_stages(
    state: NativeDownlinkState,
) -> DownlinkSlotStages:
    """Expose the accepted composite through direction-specific typed stages.

    This is a zero-copy compatibility projection. It performs no PHY work and
    deliberately retains the current PDU objects until channel-owned typed PDU
    builders replace them in a later migration tranche.
    """

    if state.du.slot_plan is not None:
        return state.du.slot_plan.finalize_stages()

    frequency_grid = state.radio_unit.frequency_grid
    if not isinstance(frequency_grid, torch.Tensor):
        raise TypeError("accepted DL execution has no device RU frequency grid")
    time_domain = bool(state.system.SimCtrl.timeDomainSim)
    waveform = state.radio_unit.transmit_signal if time_domain else None
    if waveform is not None and not isinstance(waveform, torch.Tensor):
        raise TypeError("accepted time-domain DL execution has no device waveform")

    clean_signals = []
    received_signals = []
    ue_pdus = []
    for entity in state.ue_entities:
        clean = entity.noiseless_grid
        received = entity.receive_grid
        if clean is not None and not isinstance(clean, torch.Tensor):
            raise TypeError("accepted DL link clean signal is not device-resident")
        if received is not None and not isinstance(received, torch.Tensor):
            raise TypeError("accepted DL link receive signal is not device-resident")
        clean_signals.append(clean)
        received_signals.append(received)
        ue_pdus.append(tuple(getattr(entity.user, "FAPIpdu", ())))

    contributions = state.du.tx_contributions or ordered_downlink_contributions(
        tuple(getattr(state.gnb, "FAPIpdu", ())), ue_count=len(state.ue_entities)
    )
    return MixedDlSlotPlan.accepted_stages(
        AcceptedMixedDlInput(
            contributions=contributions,
            frequency_grid=frequency_grid,
            time_waveform=waveform,
            clean_signals=tuple(clean_signals),
            received_signals=tuple(received_signals),
            ue_pdus=tuple(ue_pdus),
            time_domain=time_domain,
        )
    )


def _assemble_result(state: NativeDownlinkState) -> object:
    system = state.system
    system.Chan_UL = state.uplink_channels
    system.Chan_DL = state.downlink_channels
    publish_matlab_global_rng(system.SimCtrl.matlabRngStream)
    detection_errors = checkDetError(system.testAlloc, system.SimCtrl, 0)
    return struct(
        passFlag=1,
        complianceStatus="SKIPPED_UNSUPPORTED",
        detErr=int(detection_errors == 0),
        detectionErrorCount=int(detection_errors),
        SysPar=system,
        UE=state.users,
        gNB=state.gnb,
    )


__all__ = [
    "DownlinkNumericalOps",
    "DuDownlinkEntityState",
    "NativeDownlinkState",
    "OWNED_DOWNLINK_NUMERICAL_OPS",
    "OWNED_PDSCH_NUMERICAL_OPS",
    "RadioLinkDownlinkEntityState",
    "RadioUnitDownlinkEntityState",
    "UeDownlinkEntityState",
    "execute_native_downlink",
    "project_native_downlink_stages",
    "prepare_native_downlink",
]
