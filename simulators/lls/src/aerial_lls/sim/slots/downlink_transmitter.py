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

"""Line-by-line translation of ``nr_matlab/gNBtransmitter.m``."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from aerial_lls.interop.matlab.structure import matlab_first
from aerial_lls.interop.matlab.structure import struct as struct
from aerial_lls.runtime.numerical_policy import active_dtype_policy, resolve_device
from aerial_lls.runtime.profiling import profile_start, record_profile_event
from aerial_lls.sim.control.time_index import updateTimeIndex
from aerial_lls.sim.slots.downlink_ofdm import modulate_downlink_grid
from aerial_lls.sim.slots.downlink_pdu import build_downlink_pdu
from aerial_lls.sim.slots.downlink_plan import (
    DlRuPlanInput,
    MixedDlPlanInput,
    MixedDlSlotPlan,
    ordered_downlink_contributions,
)


def gNBtransmitter(Mac):
    """Translate the complete MATLAB gNB transmitter control flow."""

    gNB = Mac
    Mac = gNB.Mac
    Phy = gNB.Phy

    tv_name = getattr(Mac.Config.SimCtrl.genTV, "TVname", "<unknown>")
    mac_started = profile_start(synchronize_device=True)
    FAPIpdu, Mac = gNbDlMacSendPduToPhy(Mac)
    record_profile_event(
        "pdsch_tx.mac_pdu_build",
        mac_started,
        synchronize_device=True,
        tv_name=tv_name,
        pdu_count=len(FAPIpdu),
    )
    Phy = gNbDlPhyGenSig(Phy, FAPIpdu)

    if Mac.Config.SimCtrl.timeDomainSim:
        Phy = gNbDlGenTimeDomainSig(Phy)

    gNB.Mac = Mac
    gNB.FAPIpdu = FAPIpdu
    gNB.Phy = Phy
    return gNB


def _append_gnb_ssb_pdus(
    Mac: Any, carrier: Any, counters: dict[str, int], FAPIpdu: list[Any]
) -> Any:
    """Append scheduled gNB SSB PDUs and mark the final PDU in this allocation."""
    ssb = Mac.Config.ssb
    emitted = []
    if not carrier.idxFrame % ssb.periodFrame == 0:
        return Mac
    for symbol in range(
        carrier.N_symb_slot * carrier.idxSlotInFrame,
        carrier.N_symb_slot * (carrier.idxSlotInFrame + 1),
    ):
        if symbol in ssb.symIdxInFrame:
            # An empty MATLAB find result is false and emits no SSB PDU.
            block = None if np.asarray(ssb.block_idx).size == 0 else int(ssb.block_idx)
            if block is not None and ssb.ssbBitMap[block]:
                ssb.firstSymIdx = symbol - carrier.idxSlotInFrame * carrier.N_symb_slot
                (pdu, Mac) = gNbDlGenMac2PhyPdu(Mac, "ssb", counters["ssb"])
                pdu.ssbPduIdx = counters["ssb"]
                pdu.lastSsbPdu = 0
                counters["ssb"] += 1
                FAPIpdu.append(pdu)
                emitted.append(pdu)
            elif block is not None:
                ssb.block_idx = 0 if block + 1 == ssb.L_max else block + 1
    if emitted:
        emitted[-1].lastSsbPdu = 1
    return Mac


def gNbDlMacSendPduToPhy(Mac):
    carrier = Mac.Config.carrier
    SimCtrl = Mac.Config.SimCtrl
    if SimCtrl.genTV.forceSlotIdxFlag:
        carrier.idxSlotInFrame = int(matlab_first(SimCtrl.genTV.slotIdx))

    idxSlot = carrier.idxSlot
    FAPIpdu = []
    alloc = Mac.tx.alloc
    last = {
        kind: max(
            (i for i, a in enumerate(alloc, start=1) if a.type == kind), default=0
        )
        for kind in ("pdcch", "pdsch", "csirs", "bfw")
    }
    counters = {kind: 1 for kind in ("ssb", "pdcch", "pdsch", "csirs", "bfw")}

    for idxAlloc, thisAlloc in enumerate(alloc, start=1):
        allocType = thisAlloc.type
        if allocType == "ssb":
            Mac = _append_gnb_ssb_pdus(
                Mac=Mac, carrier=carrier, counters=counters, FAPIpdu=FAPIpdu
            )
        elif allocType in ("pdcch", "pdsch", "csirs", "bfw"):
            number = counters[allocType]
            pdu, Mac = gNbDlGenMac2PhyPdu(Mac, allocType, number)
            pdu[f"{allocType}PduIdx"] = number
            pdu[f"last{allocType.capitalize()}Pdu"] = int(idxAlloc == last[allocType])
            counters[allocType] += 1
            FAPIpdu.append(pdu)
        else:
            raise ValueError("allocType is not supported ...")

    carrier = updateTimeIndex(carrier, idxSlot + 1, SimCtrl.genTV.forceSlotIdxFlag)
    Mac.Config.carrier = carrier
    return FAPIpdu, Mac


def gNbDlGenMac2PhyPdu(Mac, pduType, allocIdx, *, generate_payload=True):
    SimCtrl = Mac.Config.SimCtrl
    if SimCtrl.genTV.forceSlotIdxFlag:
        Mac.Config.carrier.idxSlotInFrame = int(matlab_first(SimCtrl.genTV.slotIdx))
    return (
        build_downlink_pdu(
            Mac,
            pduType,
            allocIdx,
            generate_payload=generate_payload,
            rb_count_policy="gnb",
        ),
        Mac,
    )


def gNbDlPhyGenSig(Phy, FAPIpdu, *, contributions=None, plan=None):
    carrier = Phy.Config.carrier
    SimCtrl = Phy.Config.SimCtrl
    if SimCtrl.genTV.forceSlotIdxFlag:
        carrier.idxSlotInFrame = int(matlab_first(SimCtrl.genTV.slotIdx))
    if contributions is None:
        contributions = ordered_downlink_contributions(
            FAPIpdu, ue_count=int(SimCtrl.N_UE)
        )
    plan = plan or MixedDlSlotPlan(Phy)
    composition = plan.run(MixedDlPlanInput(tuple(contributions)))
    ru_result = plan.route_to_ru(DlRuPlanInput(composition, tuple(FAPIpdu)))
    Phy.tx.Xtf = ru_result.frequency_grid
    frame = Phy.tx.Xtf_frame
    Phy.tx.Xtf_frame = _append_tensor_frame(frame, ru_result.frequency_grid)
    Phy.Config.carrier = updateTimeIndex(
        carrier, carrier.idxSlot + 1, SimCtrl.genTV.forceSlotIdxFlag
    )
    return Phy


def gNbDlGenTimeDomainSig(Phy):
    carrier = Phy.Config.carrier
    SimCtrl = Phy.Config.SimCtrl
    nant = carrier.numTxAnt if SimCtrl.enable_dynamic_BF else carrier.numTxPort
    if (carrier.mu == 1 and carrier.idxSubframe == 0 and carrier.idxSlot == 1) or (
        carrier.mu == 0 and carrier.idxSubframe == 1 and carrier.idxSlot == 0
    ):
        Phy.tx.Xt_frame = []
    frame = getattr(Phy.tx, "Xt_frame", [])
    device = (
        Phy.tx.Xtf.device if isinstance(Phy.tx.Xtf, torch.Tensor) else resolve_device()
    )
    dtype = (
        Phy.tx.Xtf.dtype
        if isinstance(Phy.tx.Xtf, torch.Tensor)
        else active_dtype_policy().complex
    )
    grid = torch.as_tensor(Phy.tx.Xtf, dtype=dtype, device=device)
    available_antennas = int(grid.shape[2])
    if available_antennas < nant:
        raise ValueError(
            "DL OFDM antenna inventory does not match carrier state: "
            f"grid has {available_antennas}, carrier requires {nant}"
        )
    # MATLAB's per-antenna OFDM loop visits only ``1:Nant``.  A CSI-RS PDU
    # may therefore leave additional logical port planes in ``Xtf`` (for
    # example, a 32-port CSI-RS on a four-port non-dynamic cell); those planes
    # belong to the already-captured FAPI grid and are not active RF outputs.
    grid = grid[:, :, :nant]
    output = modulate_downlink_grid(grid, carrier)
    Phy.tx.Xt = output
    # MATLAB appends each slot as additional columns: ``[Xt_frame, Xt]``.
    Phy.tx.Xt_frame = _append_tensor_frame(frame, output)
    return Phy


def _append_tensor_frame(previous, current):
    if isinstance(previous, list) and not previous:
        return current.clone()
    if isinstance(previous, torch.Tensor):
        return (
            current.clone()
            if previous.numel() == 0
            else torch.cat((previous, current), dim=1)
        )
    previous_array = np.asarray(previous)
    if previous_array.size == 0:
        return current.clone()
    return torch.cat(
        (
            torch.as_tensor(previous_array, dtype=current.dtype, device=current.device),
            current,
        ),
        dim=1,
    )
