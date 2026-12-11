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

"""Complete structural translation of ``nr_matlab/UEreceiver.m``."""

from __future__ import annotations

import importlib
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch

from aerial_lls.csirs.receiver import receive_csirs
from aerial_lls.interop.matlab.structure import matlab_first, struct
from aerial_lls.pdcch.receiver import receive_pdcch
from aerial_lls.pdsch.receiver import (
    PdschPuschStyleRequest,
    PdschRxResult,
    receive_pdsch,
)
from aerial_lls.runtime.numerical_policy import active_dtype_policy, resolve_device
from aerial_lls.runtime.profiling import profile_start, record_profile_event
from aerial_lls.sim.control.time_index import updateTimeIndex
from aerial_lls.sim.slots.downlink_ofdm import demodulate_downlink_samples
from aerial_lls.sim.slots.downlink_pdu import build_downlink_pdu
from aerial_lls.ssb.receiver import receive_ssb


def UEreceiver(
    UE,
    rxSamp,
    rxSamp_noNoise,
    *,
    pdsch_artifact_mode="write",
    pdsch_shared_cache=None,
    pdsch_data_references=None,
):
    Mac, Phy = UE.Mac, UE.Phy
    FAPIpdu, Mac = UeDlMacSendPduToPhy(Mac)
    SimCtrl = _sim_ctrl(Mac, Phy)
    if SimCtrl.timeDomainSim:
        if SimCtrl.enableCS:
            Phy.csResult = _required("aerial_lls.ssb.cellSearch", "cellSearch")(
                rxSamp, Phy.Config.carrier.Nfft
            )
        ofdm_started = profile_start(synchronize_device=True)
        rxSamp, Phy = UeDlGenFreqDomainSig(Phy, rxSamp)
        record_profile_event(
            "pdsch_rx.ofdm_demodulation",
            ofdm_started,
            synchronize_device=True,
            tv_name=SimCtrl.genTV.TVname,
            slot=int(Phy.Config.carrier.idxSlotInFrame),
        )
    Phy, FAPIpdu = UeDlPhyDetSig(
        Phy=Phy,
        FAPIpdu=FAPIpdu,
        rxSamp=rxSamp,
        rxSamp_noNoise=rxSamp_noNoise,
        pdsch_artifact_mode=pdsch_artifact_mode,
        pdsch_shared_cache=pdsch_shared_cache,
        pdsch_data_references=pdsch_data_references,
    )
    UE.Mac, UE.FAPIpdu, UE.Phy = Mac, FAPIpdu, Phy
    return UE


def _append_ue_ssb_pdus(
    Mac: Any, carrier: Any, kind: str, counters: dict[str, int], pdus: list[Any]
) -> Any:
    """Append enabled SSB PDUs for the current frame and slot bitmap."""
    ssb = Mac.Config.ssb
    if not carrier.idxFrame % ssb.periodFrame == 0:
        return Mac
    start = carrier.idxSlotInFrame * carrier.N_symb_slot
    for symbol in range(start, start + carrier.N_symb_slot):
        if symbol in ssb.symIdxInFrame:
            block = None if np.asarray(ssb.block_idx).size == 0 else int(ssb.block_idx)
            if block is not None and ssb.ssbBitMap[block]:
                ssb.firstSymIdx = symbol - start
                (pdu, Mac) = UeDlGenMac2PhyPdu(Mac, kind, counters[kind])
                pdu.ssbPduIdx = counters[kind]
                counters[kind] += 1
                pdus.append(pdu)
            elif block is not None:
                ssb.block_idx = 0 if block + 1 == ssb.L_max else block + 1
    return Mac


def _receive_ue_pdsch_with_pusch_detector(
    pdsch_list: Sequence[Any],
    table: Any,
    carrier: Any,
    Xtf: Any,
    Xtf_noNoise: Any,
    pdsch_data_references: Mapping[int, Any] | None,
) -> PdschRxResult:
    """Build the existing clean/noisy PDSCH request for PUSCH-style detection."""
    from .pdsch_pusch_receiver import receive_pdsch_with_pusch_detector

    detected = receive_pdsch_with_pusch_detector(
        PdschPuschStyleRequest(
            pdu_list=tuple(pdsch_list),
            tables=table,
            carrier=carrier,
            resource_grid=Xtf,
            noiseless_resource_grid=Xtf_noNoise,
            data_reference_symbols=tuple(
                (
                    None
                    if pdsch_data_references is None
                    else pdsch_data_references.get(int(pdu.RNTI))
                    for pdu in pdsch_list
                )
            ),
        )
    )
    return detected


def UeDlMacSendPduToPhy(Mac):
    carrier = Mac.Config.carrier
    SimCtrl = _sim_ctrl(Mac)
    if SimCtrl.genTV.forceSlotIdxFlag:
        carrier.idxSlotInFrame = int(matlab_first(SimCtrl.genTV.slotIdx))
    allocations = Mac.rx.alloc
    last = {
        kind: max(
            (i for i, a in enumerate(allocations, start=1) if a.type == kind), default=0
        )
        for kind in ("pdcch", "pdsch", "csirs")
    }
    counters = {kind: 1 for kind in ("ssb", "pdcch", "pdsch", "csirs")}
    pdus = []
    Mac.Config.isPrachSlot = 0
    for alloc_index, allocation in enumerate(allocations, start=1):
        kind = allocation.type
        if kind == "ssb":
            Mac = _append_ue_ssb_pdus(
                Mac=Mac, carrier=carrier, kind=kind, counters=counters, pdus=pdus
            )
        elif kind in ("pdcch", "pdsch", "csirs"):
            number = counters[kind]
            pdu, Mac = UeDlGenMac2PhyPdu(Mac, kind, number)
            pdu[f"{kind}PduIdx"] = number
            pdu[f"last{kind.capitalize()}Pdu"] = int(alloc_index == last[kind])
            counters[kind] += 1
            pdus.append(pdu)
        else:
            raise ValueError("allocType is not supported")
    Mac.Config.carrier = updateTimeIndex(
        carrier, carrier.idxSlot + 1, SimCtrl.genTV.forceSlotIdxFlag
    )
    return pdus, Mac


def UeDlGenMac2PhyPdu(Mac, pduType, allocIdx):
    """Build the UE DL PDU with the MATLAB UE-specific field contract."""
    # MATLAB's UE-side builder derives scheduling fields but never regenerates
    # TX payloads.  Regenerating and discarding them would reset the shared RNG
    # immediately before AWGN, which is observable for multi-UE allocations.
    pdu = build_downlink_pdu(
        Mac,
        pduType,
        allocIdx,
        generate_payload=False,
        rb_count_policy="ue",
    )
    if isinstance(pdu, dict):
        if pduType == "ssb":
            pdu.pop("bchPayload", None)
        elif pduType == "pdcch":
            for dci in pdu.DCI:
                dci.pop("Payload", None)
                # UEreceiver.m intentionally omits the TX-only precoding and
                # beamforming PDU fields populated by gNBtransmitter.m.
                for field in (
                    "numPRGs",
                    "prgSize",
                    "digBFInterfaces",
                    "PMidx",
                    "beamIdx",
                ):
                    dci.pop(field, None)
        elif pduType == "pdsch":
            pdu.pop("payload", None)
            pdu.pop("idxUeg", None)
            for field in ("digBFInterfaces", "PMidx", "beamIdx"):
                pdu.pop(field, None)
            pdu.enable_prg_chest = 0
    return pdu, Mac


def _publish_ue_downlink_pdu_outputs(
    indices: Sequence[int],
    pdus: Sequence[Any],
    outputs: Iterable[Any],
    FAPIpdu: list[Any],
    output_field: str,
) -> None:
    """Publish grouped detector outputs with the existing truncating zip contract."""
    for index, source, output in zip(indices, pdus, outputs):
        FAPIpdu[index] = source
        setattr(FAPIpdu[index], output_field, output)


def _receive_last_ue_pdcch_group(
    pdu: Any,
    pdcch_list: list[Any],
    pdcch_indices: list[int],
    table: Any,
    carrier: Any,
    Xtf: Any,
    FAPIpdu: list[Any],
) -> None:
    """Receive and publish the accumulated PDCCH group only at its final PDU."""
    if pdu.lastPdcchPdu:
        result = receive_pdcch(
            pdu_list=pdcch_list, tables=table, carrier=carrier, resource_grid=Xtf
        )
        _publish_ue_downlink_pdu_outputs(
            indices=pdcch_indices,
            pdus=pdcch_list,
            outputs=result.outputs,
            FAPIpdu=FAPIpdu,
            output_field="pdcchOutput",
        )


def _publish_ue_pdsch_detection(
    Phy: Any,
    FAPIpdu: list[Any],
    detected: PdschRxResult,
    pdsch_indices: Sequence[int],
    pdsch_list: Sequence[Any],
) -> None:
    """Publish the optional PDSCH artifact snapshot, remapped grid and PDU outputs."""
    outputs = detected.outputs
    Xtf_remap = detected.remapped_grid
    if detected.artifact_snapshot is not None:
        _set_state(
            config=Phy.Config,
            name="pdsch",
            field="tvArtifactSnapshot",
            value=detected.artifact_snapshot,
        )
    _set_state(config=Phy.Config, name="pdsch", field="Xtf_remap", value=Xtf_remap)
    _publish_ue_downlink_pdu_outputs(
        indices=pdsch_indices,
        pdus=pdsch_list,
        outputs=outputs,
        FAPIpdu=FAPIpdu,
        output_field="pdschOutput",
    )


def UeDlPhyDetSig(
    Phy,
    FAPIpdu,
    rxSamp,
    rxSamp_noNoise,
    *,
    pdsch_artifact_mode="write",
    pdsch_shared_cache=None,
    pdsch_data_references=None,
):
    table, carrier = Phy.Config.table, Phy.Config.carrier
    SimCtrl = _sim_ctrl(None, Phy)
    if pdsch_data_references is None:
        pdsch_data_references = getattr(SimCtrl, "pdschDataEvmReferences", None)
    if SimCtrl.genTV.forceSlotIdxFlag:
        carrier.idxSlotInFrame = int(matlab_first(SimCtrl.genTV.slotIdx))
    Xtf, Xtf_noNoise = rxSamp, rxSamp_noNoise
    pdcch_list, pdcch_indices = [], []
    pdsch_list, pdsch_indices = [], []
    csirs_list, csirs_indices = [], []
    for pdu_index, pdu in enumerate(FAPIpdu):
        if pdu.type == "ssb":
            result = receive_ssb(
                pdu=pdu, ssb_config=Phy.Config.ssb, carrier=carrier, resource_grid=Xtf
            )
            pdu.pbch_payload, pdu.errFlag = result.payload, result.error
            Phy.Config.ssb.pdu = pdu
        elif pdu.type == "pdcch":
            pdcch_list.append(pdu)
            pdcch_indices.append(pdu_index)
            _receive_last_ue_pdcch_group(
                pdu=pdu,
                pdcch_list=pdcch_list,
                pdcch_indices=pdcch_indices,
                table=table,
                carrier=carrier,
                Xtf=Xtf,
                FAPIpdu=FAPIpdu,
            )
        elif pdu.type == "pdsch":
            pdu.idxUeg = len(pdsch_list)
            pdsch_list.append(pdu)
            pdsch_indices.append(pdu_index)
            if pdu.lastPdschPdu:
                if SimCtrl.usePuschRxForPdsch:
                    detected = _receive_ue_pdsch_with_pusch_detector(
                        pdsch_list=pdsch_list,
                        table=table,
                        carrier=carrier,
                        Xtf=Xtf,
                        Xtf_noNoise=Xtf_noNoise,
                        pdsch_data_references=pdsch_data_references,
                    )
                else:
                    detected = receive_pdsch(
                        pdu_list=pdsch_list,
                        tables=table,
                        carrier=carrier,
                        resource_grid=Xtf,
                        csirs_pdu_list=csirs_list,
                        artifact_mode=pdsch_artifact_mode,
                        shared_cache=pdsch_shared_cache,
                    )
                _publish_ue_pdsch_detection(
                    Phy=Phy,
                    FAPIpdu=FAPIpdu,
                    detected=detected,
                    pdsch_indices=pdsch_indices,
                    pdsch_list=pdsch_list,
                )
        elif pdu.type == "csirs":
            csirs_list.append(pdu)
            csirs_indices.append(pdu_index)
            if pdu.lastCsirsPdu:
                result = receive_csirs(
                    pdu_list=csirs_list,
                    tables=table,
                    carrier=carrier,
                    resource_grid=Xtf,
                )
                _set_state(
                    config=Phy.Config,
                    name="csirs",
                    field="Xtf_remap",
                    value=result.remapped_grid,
                )
                _publish_ue_downlink_pdu_outputs(
                    indices=csirs_indices,
                    pdus=csirs_list,
                    outputs=result.outputs,
                    FAPIpdu=FAPIpdu,
                    output_field="csirsOutput",
                )
        else:
            raise ValueError("pdu type is not supported")
    Phy.Config.carrier = updateTimeIndex(
        carrier, carrier.idxSlot + 1, SimCtrl.genTV.forceSlotIdxFlag
    )
    return Phy, FAPIpdu


def advance_ue_receiver_slot(UE):
    """Advance UE DL MAC/PHY time without running an unobserved detector.

    Fast test-vector generation can execute several setup slots before the
    requested artifact slot.  PDSCH detection has no state consumed by a later
    slot, so only the translated MAC PDU construction and both carrier clocks
    must advance on those unobserved slots.
    """

    Mac, Phy = UE.Mac, UE.Phy
    FAPIpdu, Mac = UeDlMacSendPduToPhy(Mac)
    SimCtrl = _sim_ctrl(Mac, Phy)
    carrier = Phy.Config.carrier
    if SimCtrl.genTV.forceSlotIdxFlag:
        carrier.idxSlotInFrame = int(matlab_first(SimCtrl.genTV.slotIdx))
    Phy.Config.carrier = updateTimeIndex(
        carrier, carrier.idxSlot + 1, SimCtrl.genTV.forceSlotIdxFlag
    )
    UE.Mac, UE.FAPIpdu, UE.Phy = Mac, FAPIpdu, Phy
    return UE


def UeDlGenFreqDomainSig(Phy, rxSamp):
    carrier = Phy.Config.carrier
    device = rxSamp.device if isinstance(rxSamp, torch.Tensor) else resolve_device()
    dtype = (
        rxSamp.dtype
        if isinstance(rxSamp, torch.Tensor)
        else active_dtype_policy().complex
    )
    samples = torch.as_tensor(rxSamp, dtype=dtype, device=device)
    if samples.shape[1] != int(carrier.numTxAnt):
        raise ValueError(
            "DL OFDM receive antenna inventory does not match carrier state"
        )
    return demodulate_downlink_samples(samples, carrier), Phy


def _as_numpy_compatibility_grid(value):
    """Explicit host boundary for unconverted non-PDSCH DL detectors."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _sim_ctrl(Mac=None, Phy=None):
    for owner in (Mac, Phy):
        if owner is not None and "SimCtrl" in owner.Config:
            return owner.Config.SimCtrl
    from aerial_lls.runtime.configuration_context import SimCtrl

    if SimCtrl is None:
        raise RuntimeError("Global SimCtrl has not been initialized")
    return SimCtrl


def _required(module, name):
    return getattr(importlib.import_module(module), name)


def _set_state(config, name, field, value) -> None:
    state = getattr(config, name)
    if not isinstance(state, dict):
        state = struct()
        setattr(config, name, state)
    setattr(state, field, value)
