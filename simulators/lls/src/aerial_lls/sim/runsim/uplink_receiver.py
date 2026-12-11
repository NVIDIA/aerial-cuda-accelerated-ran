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

"""Line-by-line translation seed for ``nr_matlab/gNBreceiver.m``."""

from __future__ import annotations

import math
from copy import copy, deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

import torch

from aerial_lls.common.beamforming import ulRxBf
from aerial_lls.fronthaul.bfpCompDecomp import bfpCompDecomp
from aerial_lls.fronthaul.fp16 import fp16nv
from aerial_lls.fronthaul.loadCapSamp import loadCapSamp
from aerial_lls.fronthaul.oranFL2FX2FL import oranFL2FX2FL
from aerial_lls.interop.matlab.structure import matlab_first, struct
from aerial_lls.prach.convertPrachFormatToSCF import convertPrachFormatToSCF
from aerial_lls.prach.convertPreamble import convertPreamble
from aerial_lls.prach.getPrachSamplesOran import getPrachSamplesOran
from aerial_lls.prach.workflow import PrachCasePlan
from aerial_lls.pucch.workflow import PucchCasePlan
from aerial_lls.pusch.artifact_projection import project_pusch_receiver_artifacts
from aerial_lls.pusch.indications import (
    receiver_measurements,
    receiver_uci_output,
)
from aerial_lls.pusch.workflow import PuschMultiUePlan
from aerial_lls.rf.measurements import measureRssi
from aerial_lls.runtime.numerical_policy import (
    active_dtype_policy,
    active_fidelity_mode,
    fast_parity_option,
)
from aerial_lls.runtime.numerical_policy import (
    resolve_device as resolve_device,
)
from aerial_lls.runtime.profiling import profile_start, record_profile_event
from aerial_lls.sim.control._fapi_grid_inputs import _FapiChannelGridInputs
from aerial_lls.sim.control.fapi_artifact import FapiArtifactSnapshot
from aerial_lls.sim.control.time_index import updateTimeIndex
from aerial_lls.sim.runsim.uplink_transmitter import (
    UeUlGenMac2PhyPdu,
    _native_execution_policy,
)
from aerial_lls.sim.runsim.uplink_transmitter import (
    _cp_lengths as _uplink_cp_lengths,
)
from aerial_lls.srs.workflow import SrsCasePlan


def _capture_compression_widths(sim_ctrl) -> tuple[int, ...]:
    """Return the BFP datasets represented by a compressed capture config."""

    capture = getattr(sim_ctrl, "capSamp", struct())
    if not int(getattr(capture, "isComp", 0)):
        return (14, 9)
    np = _import_numpy()
    return tuple(int(width) for width in np.atleast_1d(sim_ctrl.oranComp.iqWidth))


def gNBreceiver(
    gNB,
    rxSamp,
    rxSamp_prach,
    rxSamp_noNoise,
    rxSamp_prach_noNoise,
):
    """Simulate gNB receiver functionality for translated UL slices."""

    return _gnb_receiver_reference(
        gNB,
        rxSamp,
        rxSamp_prach,
        rxSamp_noNoise,
        rxSamp_prach_noNoise,
    )


def _gnb_receiver_reference(
    gNB,
    rxSamp,
    rxSamp_prach,
    rxSamp_noNoise,
    rxSamp_prach_noNoise,
):
    """Accepted RUNSIM receiver implementation behind its named boundary."""

    Mac = gNB.Mac
    Phy = gNB.Phy

    FAPIpdu, Mac = gNbUlMacSendPduToPhy(Mac)
    if Mac.Config.SimCtrl.timeDomainSim:
        slot_info = Mac.Config.prachSlotInfo
        # OFDM demodulation is read-only unless a PRACH preamble spans this
        # slot.  Avoid cloning the full PHY state (including large RKHS
        # tables and persistent tensors) for the clean diagnostic grid on the
        # overwhelmingly common non-PRACH path.
        clean_phy = (
            deepcopy(Phy)
            if slot_info is not None
            and int(getattr(slot_info, "isPrachSlotInFrame", 0))
            else Phy
        )
        rxSamp_noNoise, rxSamp_prach_noNoise, _ = gNbUlGenFreqDomainSig(
            clean_phy, rxSamp_noNoise, slot_info
        )
        rxSamp, rxSamp_prach, Phy = gNbUlGenFreqDomainSig(Phy, rxSamp, slot_info)

    Mac, Phy, FAPIpdu = gNbUlPhyDetSig(
        Mac,
        Phy,
        FAPIpdu,
        rxSamp,
        rxSamp_prach,
        rxSamp_noNoise,
        rxSamp_prach_noNoise,
    )

    gNB.Mac = Mac
    gNB.FAPIpdu = FAPIpdu
    gNB.Phy = Phy
    return gNB


def gNbUlGenFreqDomainSig(Phy, rxSamp, prachSlotInfo=None):
    if isinstance(rxSamp, torch.Tensor):
        return _gnb_ul_gen_freq_domain_sig_torch(Phy, rxSamp, prachSlotInfo)

    from aerial_lls.runtime.host_boundary import (
        enter_registered_host_numerical_boundary,
    )

    with enter_registered_host_numerical_boundary("reference-runsim-ofdm-fronthaul"):
        return _gnb_ul_gen_freq_domain_sig_numpy(Phy, rxSamp, prachSlotInfo)


def _gnb_ul_gen_freq_domain_sig_numpy(Phy, rxSamp, prachSlotInfo=None):
    """Execute the registered NumPy OFDM compatibility implementation."""

    np = _import_numpy()
    carrier = Phy.Config.carrier
    n_sym_per_slot = int(carrier.N_symb_slot)
    idx_slot = int(carrier.idxSlot)
    n_ant = int(
        getattr(
            carrier,
            "numRxAnt",
            getattr(carrier, "numRxPort", np.asarray(rxSamp).shape[1]),
        )
    )
    n_fft = int(carrier.Nfft)
    n_sc = int(carrier.N_sc)
    len_cp0, len_cp1 = _cp_lengths(carrier)
    xt = np.asarray(rxSamp, dtype=np.complex128)
    xtf = np.zeros((n_sc, n_sym_per_slot, n_ant), dtype=np.complex128)
    for idx_ant in range(n_ant):
        slot_td = xt[:, idx_ant]
        sym_start = 0
        for idx_sym in range(n_sym_per_slot):
            idx_sym_one_subframe = idx_slot * n_sym_per_slot + idx_sym + 1
            len_cp = (
                len_cp0
                if idx_sym_one_subframe in (1, 1 + 7 * 2 ** int(carrier.mu))
                else len_cp1
            )
            fft_in = slot_td[sym_start + len_cp : sym_start + len_cp + n_fft]
            fft_out = np.fft.fft(fft_in, n_fft) / np.sqrt(n_fft)
            sym_fd = np.zeros((n_sc,), dtype=np.complex128)
            sym_fd[n_sc // 2 :] = fft_out[: n_sc // 2]
            sym_fd[: n_sc // 2] = fft_out[-n_sc // 2 :]
            xtf[:, idx_sym, idx_ant] = sym_fd
            sym_start += len_cp + n_fft
    xtf_prach = []
    if prachSlotInfo is not None and int(
        getattr(prachSlotInfo, "isPrachSlotInFrame", 0)
    ):
        xtf_prach = _buffer_runsim_numpy_prach_preambles(
            Phy=Phy,
            prachSlotInfo=prachSlotInfo,
            np=np,
            xt=xt,
            carrier=carrier,
            n_ant=n_ant,
        )
    return xtf, xtf_prach, Phy


def _gnb_ul_gen_freq_domain_sig_torch(Phy, rxSamp, prachSlotInfo=None):
    """Torch OFDM demodulation while retaining the live receive grid.

    CUDA FFT reductions do not reproduce NumPy/MATLAB rounding closely enough
    for packed fixed-point TV fields.  The parity lane therefore uses the
    frozen NumPy FFT oracle at this explicit boundary and transfers only the
    transformed symbol back to the live device.  The performance lane remains
    device-native.
    """

    if (
        prachSlotInfo is not None
        and int(getattr(prachSlotInfo, "isPrachSlotInFrame", 0))
        and active_fidelity_mode() != "fast"
    ):
        # PRACH spans slots and mutates the translated MATLAB preamble buffer.
        # Preserve that exact stateful ordering at one named host boundary,
        # then resume the ordinary UL grid on the caller's Torch device.
        host_grid, host_prach, Phy = gNbUlGenFreqDomainSig(
            Phy, rxSamp.detach().cpu().numpy(), prachSlotInfo
        )
        return (
            torch.as_tensor(host_grid, dtype=rxSamp.dtype, device=rxSamp.device),
            host_prach,
            Phy,
        )
    carrier = Phy.Config.carrier
    n_sym_per_slot = int(carrier.N_symb_slot)
    idx_slot = int(carrier.idxSlot)
    n_ant = int(
        getattr(carrier, "numRxAnt", getattr(carrier, "numRxPort", rxSamp.shape[1]))
    )
    n_fft = int(carrier.Nfft)
    n_sc = int(carrier.N_sc)
    len_cp0, len_cp1 = _cp_lengths(carrier)
    values = rxSamp.to(dtype=active_dtype_policy().complex)
    grid = torch.zeros(
        (n_sc, n_sym_per_slot, n_ant), dtype=values.dtype, device=values.device
    )
    for antenna in range(n_ant):
        start = 0
        for symbol in range(n_sym_per_slot):
            symbol_in_subframe = idx_slot * n_sym_per_slot + symbol + 1
            cp = (
                len_cp0
                if symbol_in_subframe in (1, 1 + 7 * 2 ** int(carrier.mu))
                else len_cp1
            )
            time = values[start + cp : start + cp + n_fft, antenna]
            if values.device.type == "cuda" and active_fidelity_mode() == "exact":
                np = _import_numpy()
                frequency_np = np.fft.fft(time.detach().cpu().numpy(), n_fft) / np.sqrt(
                    n_fft
                )
                frequency = torch.as_tensor(
                    frequency_np, dtype=values.dtype, device=values.device
                )
            else:
                frequency = torch.fft.fft(time, n=n_fft) / math.sqrt(n_fft)
            grid[: n_sc // 2, symbol, antenna] = frequency[-n_sc // 2 :]
            grid[n_sc // 2 :, symbol, antenna] = frequency[: n_sc // 2]
            start += cp + n_fft
    xtf_prach = []
    if prachSlotInfo is not None and int(
        getattr(prachSlotInfo, "isPrachSlotInFrame", 0)
    ):
        _buffer_runsim_tensor_prach_preambles(
            Phy=Phy,
            prachSlotInfo=prachSlotInfo,
            values=values,
            carrier=carrier,
            xtf_prach=xtf_prach,
            n_ant=n_ant,
        )
    return grid, xtf_prach, Phy


def _transpose_prach_output(values):
    """Return extracted PRACH data as samples-by-antenna for either backend."""

    if isinstance(values, torch.Tensor):
        return values.transpose(0, 1)
    np = _import_numpy()
    return np.asarray(values).T


def gNbUlMacSendPduToPhy(Mac):
    carrier = Mac.Config.carrier
    SimCtrl = Mac.Config.SimCtrl
    if SimCtrl.genTV.forceSlotIdxFlag:
        carrier.idxSlotInFrame = int(matlab_first(SimCtrl.genTV.slotIdx))

    idxPdu = 1
    prachIdx = pucchIdx = puschIdx = srsIdx = 1
    FAPIpdu = []
    Mac.Config.prachSlotInfo = struct(isPrachSlotInFrame=0, isLastPrachSlot=0)
    alloc = getattr(Mac, "rx", struct(alloc=[])).alloc

    last = {kind: 0 for kind in ("prach", "pucch", "pusch", "srs")}
    for idxAlloc, thisAlloc in enumerate(alloc, start=1):
        if thisAlloc.type in last:
            last[thisAlloc.type] = idxAlloc

    for idxAlloc, thisAlloc in enumerate(alloc, start=1):
        allocType = thisAlloc.type
        if allocType == "prach":
            Mac, prachIdx, idxPdu = _schedule_runsim_prach_pdu(
                Mac=Mac,
                carrier=carrier,
                SimCtrl=SimCtrl,
                idxAlloc=idxAlloc,
                last=last,
                FAPIpdu=FAPIpdu,
                prachIdx=prachIdx,
                idxPdu=idxPdu,
            )
        elif allocType == "pucch":
            pdu, Mac = gNbUlGenMac2PhyPdu(Mac, "pucch", pucchIdx)
            pdu.pucchPduIdx = pucchIdx
            pdu.lastPucchPdu = int(idxAlloc == last["pucch"])
            pucchIdx += 1
            FAPIpdu.append(pdu)
            idxPdu += 1
        elif allocType == "pusch":
            pdu, Mac = gNbUlGenMac2PhyPdu(Mac, "pusch", puschIdx)
            pdu.slotNumber = carrier.idxSlotInFrame
            pdu.puschPduIdx = puschIdx
            puschIdx = puschIdx + 1
            pdu.lastPuschPdu = 1 if idxAlloc == last["pusch"] else 0
            FAPIpdu.append(pdu)
            idxPdu = idxPdu + 1
        elif allocType == "srs":
            Mac, srsIdx, idxPdu = _schedule_runsim_srs_pdu(
                Mac=Mac,
                carrier=carrier,
                idxAlloc=idxAlloc,
                last=last,
                FAPIpdu=FAPIpdu,
                srsIdx=srsIdx,
                idxPdu=idxPdu,
            )

    idx_slot = int(carrier.idxSlot)
    if SimCtrl.enableUlDlCoSim == 0:
        idx_slot += 1
    Mac.Config.carrier = updateTimeIndex(
        carrier, idx_slot, SimCtrl.genTV.forceSlotIdxFlag
    )
    return FAPIpdu, Mac


def gNbUlGenMac2PhyPdu(Mac, pduType, allocIdx):
    carrier = Mac.Config.carrier
    if pduType == "prach":
        prach = Mac.Config.prach[allocIdx - 1]
        fmt = convertPrachFormatToSCF(prach.preambleFormat)
        return struct(
            type="prach",
            physCellID=carrier.N_ID_CELL,
            NumPrachOcas=1 if int(fmt) <= 3 else prach.N_t_RA_slot,
            prachFormat=fmt,
            numRa=allocIdx - 1,
            prachStartSymbol=prach.startingSym,
            numCs=prach.N_CS,
            numPRGs=1,
            prgSize=70 if int(fmt) <= 3 else 12,
            digBFInterfaces=prach.digBFInterfaces,
            beamIdx=prach.beamIdx,
        ), Mac
    if pduType == "pucch":
        return _gnb_pucch_pdu(Mac.Config.pucch[allocIdx - 1], carrier), Mac
    if pduType == "srs":
        return _gnb_srs_pdu(Mac.Config.srs[allocIdx - 1], Mac.Config.table), Mac
    if pduType != "pusch":
        return struct(), Mac

    # The gNB PUSCH FAPI PDU has the same field contract as the UE-side PDU for
    # the first receiver slice; keep generation centralized until RX diverges.
    shadow_mac = deepcopy(Mac)
    shadow_pusch = shadow_mac.Config.pusch[allocIdx - 1]
    if "harqState" not in shadow_pusch:
        shadow_pusch.harqState = struct()
    if int(getattr(shadow_pusch, "newDataIndicator", 1)) == 0:
        harq_key = (
            f"hpid_{int(shadow_pusch.harqProcessID)}_rnti_{int(shadow_pusch.RNTI)}"
        )
        if harq_key not in shadow_pusch.harqState:
            # The gNB reuses the UE field builder only for the FAPI contract;
            # RX does not own or consume the transmitted payload.
            shadow_pusch.harqState[harq_key] = []
    pdu, _ = UeUlGenMac2PhyPdu(
        Mac=shadow_mac, pduType="pusch", idx=allocIdx, payload=[]
    )
    pusch = Mac.Config.pusch[allocIdx - 1]
    for field in [
        "numPRGs",
        "prgSize",
        "enable_prg_chest",
        "digBFInterfaces",
        "beamIdx",
        "DTXthreshold",
        "flagCsiPart2",
        "nCsi2Reports",
        "calcCsi2Size_csi2MapIdx",
        "calcCsi2Size_nPart1Prms",
        "calcCsi2Size_prmOffsets",
        "calcCsi2Size_prmSizes",
        "rankBitOffset",
        "rankBitSize",
        "maxLength",
        "foForgetCoeff",
        "foCompensationBuffer",
        "ldpcEarlyTerminationPerUe",
        "ldpcMaxNumItrPerUe",
    ]:
        if field in pusch:
            pdu[field] = pusch[field]
    # MATLAB initializes the RX precoding fields before applying optional
    # per-PUSCH overrides.  In particular, older captured configurations do
    # not contain enable_prg_chest and must explicitly produce zero.
    pdu.numPRGs = pusch.numPRGs if "numPRGs" in pusch else 1
    pdu.prgSize = pusch.prgSize if "prgSize" in pusch else pusch.rbSize
    pdu.enable_prg_chest = pusch.enable_prg_chest if "enable_prg_chest" in pusch else 0
    pdu.foForgetCoeff = pusch.foForgetCoeff if "foForgetCoeff" in pusch else 0.0
    pdu.foCompensationBuffer = (
        pusch.foCompensationBuffer if "foCompensationBuffer" in pusch else 1.0
    )
    pdu.ldpcEarlyTerminationPerUe = (
        pusch.ldpcEarlyTerminationPerUe if "ldpcEarlyTerminationPerUe" in pusch else 0
    )
    pdu.ldpcMaxNumItrPerUe = (
        pusch.ldpcMaxNumItrPerUe if "ldpcMaxNumItrPerUe" in pusch else 10
    )
    pdu.prcdBf = 0
    _derive_csi2_fapi_metadata(pdu, Mac.Config.SimCtrl)
    if int(
        getattr(
            getattr(Mac.Config, "SimCtrl", struct()),
            "enable_static_dynamic_beamforming",
            0,
        )
    ) and int(getattr(pdu, "digBFInterfaces", 0)):
        pdu.numPRGs = 1
        pdu.prgSize = pdu.rbSize
    pdu.isEarlyHarq = 0
    pdu.harqDetStatus = 0
    pdu.harqDetStatus_earlyHarq = 0
    pdu.csi1DetStatus = 0
    pdu.csi2DetStatus = 0
    pdu.lowPaprGroupNumber = 0
    pdu.lowPaprSequenceNumber = 0
    return pdu, Mac


def _derive_csi2_fapi_metadata(pdu, SimCtrl) -> None:
    np = _import_numpy()
    if int(getattr(SimCtrl, "enable_multi_csiP2_fapiv3", 0)):
        csi_part2_exists = int(getattr(pdu, "flagCsiPart2", 0)) > 0
    else:
        csi_part2_exists = bool(int(getattr(pdu, "pduBitmap", 0)) & 2**5)
    if not csi_part2_exists:
        return
    rank_size = int(np.asarray(getattr(pdu, "rankBitSize", 0)).reshape(-1)[0])
    rank_offset = int(np.asarray(getattr(pdu, "rankBitOffset", 0)).reshape(-1)[0])
    pdu.csiPart2BitLength = 2**8 * rank_size + rank_offset
    if int(getattr(SimCtrl, "forceCsiPart2Length", 0)):
        pdu.csiPart2BitLength = int(SimCtrl.forceCsiPart2Length)


def _gnb_pucch_pdu(pucch, carrier):
    pdu = struct(
        type="pucch", SubcarrierSpacing=carrier.mu, CyclicPrefix=carrier.CpType
    )
    mapping = {
        "RNTI": "RNTI",
        "BWPSize": "BWPSize",
        "BWPStart": "BWPStart",
        "FormatType": "FormatType",
        "multiSlotTxIndicator": "multiSlotTxIndicator",
        "pi2Bpsk": "pi2Bpsk",
        "prbStart": "prbStart",
        "prbSize": "prbSize",
        "StartSymbolIndex": "startSym",
        "NrOfSymbols": "nSym",
        "freqHopFlag": "freqHopFlag",
        "secondHopPRB": "secondHopPRB",
        "groupHopFlag": "groupHopFlag",
        "sequenceHopFlag": "sequenceHopFlag",
        "hoppingId": "hoppingId",
        "InitialCyclicShift": "cs0",
        "dataScramblingId": "dataScramblingId",
        "TimeDomainOccIdx": "tOCCidx",
        "PreDftOccIdx": "PreDftOccIdx",
        "PreDftOccLen": "PreDftOccLen",
        "AddDmrsFlag": "AddDmrsFlag",
        "DmrsScramblingId": "DmrsScramblingId",
        "DMRScyclicshift": "DMRScyclicshift",
        "maxCodeRate": "maxCodeRate",
        "BitLenSr": "BitLenSr",
        "BitLenHarq": "BitLenHarq",
        "idxUE": "idxUE",
        "DTXthreshold": "DTXthreshold",
    }
    for dst, src in mapping.items():
        pdu[dst] = pucch[src]
    if int(pdu.FormatType) in (0, 1):
        pdu.SRFlag = pucch.SRFlag
    elif int(pdu.FormatType) in (2, 3):
        pdu.BitLenCsiPart1 = pucch.BitLenCsiPart1
        pdu.rankBitOffset = pucch.rankBitOffset
        pdu.rankBitSize = pucch.rankBitSize
        pdu.UciP1ToP2Crpd = struct(numPart2s=pucch.UciP1ToP2Crpd.numPart2s)
    else:
        raise ValueError("PUCCH format is not supported")
    pdu.numPRGs = 1
    pdu.prgSize = pdu.prbSize
    pdu.digBFInterfaces = pucch.digBFInterfaces
    pdu.beamIdx = getattr(pucch, "beamIdx", pucch.digBFInterfaces)
    return pdu


def _gnb_srs_pdu(srs, table):
    from aerial_lls.sim.runsim.uplink_transmitter import _ue_srs_pdu

    pdu = _ue_srs_pdu(srs)
    pdu.srsChestBufferIndex = getattr(srs, "srsChestBufferIndex", int(srs.RNTI) - 1)
    m_srs_b = int(table.srs_BW_table[int(pdu.configIndex)][2 * int(pdu.bandwidthIndex)])
    pdu.prgSize = srs.prgSize
    pdu.numPRGs = m_srs_b / int(srs.prgSize)
    pdu.digBFInterfaces = srs.digBFInterfaces
    pdu.beamIdx = srs.beamIdx
    pdu.numTotalUeAntennas = srs.numAntPorts
    pdu.ueAntennasInThisSrsResourceSet = sum(
        2**ant for ant in range(int(srs.numAntPorts))
    )
    pdu.sampledUeAntennas = pdu.ueAntennasInThisSrsResourceSet
    pdu.usage = srs.usage
    return pdu


def _find_prach_slot_span(fmt, mu):
    if str(fmt) == "0":
        return 1 if int(mu) == 0 else 2
    if str(fmt) == "1":
        return 3 if int(mu) == 0 else 5
    return 1


def _int_list(value):
    return [int(x) for x in _import_numpy().asarray(value).reshape(-1)]


def _assemble_runsim_pusch_fapi_workspaces(Phy, ordered, accepted_pusch, np) -> None:
    """Assemble group-aware PUSCH detector and inverse-covariance FAPI workspaces."""
    receiver_projections = [
        project_pusch_receiver_artifacts(entry.config, result)
        for (entry, result) in zip(ordered, accepted_pusch, strict=True)
    ]
    x72_parts = [projection.x72_input_h5 for projection in receiver_projections]
    x72_parts_3d = [part[None, ...] if part.ndim == 2 else part for part in x72_parts]
    x72_h5, grouped = _assemble_runsim_pusch_x72_grid(np, ordered, x72_parts_3d)
    ree_parts = [projection.ree_inverse_input for projection in receiver_projections]
    ree_parts_4d = [part[None, ...] if part.ndim == 3 else part for part in ree_parts]
    ree_h5 = _assemble_runsim_pusch_inverse_covariance(
        np=np, ordered=ordered, ree_parts_4d=ree_parts_4d, grouped=grouped
    )
    Phy.Config.SimCtrl.genTV.X_ULPIA_input = (
        x72_h5.T if x72_h5.ndim == 2 else x72_h5.transpose(2, 1, 0)
    )
    Phy.Config.SimCtrl.genTV.Ree_inv_ULPIA_input = (
        ree_h5.T
        if ree_h5.ndim == 2
        else ree_h5.transpose(tuple(reversed(range(ree_h5.ndim))))
    )


def _load_runsim_capture_grid(
    rxSamp, SimCtrl, np, tensor_path, tensor_dtype, tensor_device
):
    """Load the configured capture and restore the caller tensor dtype and device."""
    (n_f, n_t, n_a) = rxSamp.shape
    (iq_width, fs_offset, reference_level) = (16, 0, 0)
    if int(SimCtrl.capSamp.isComp) == 1:
        iq_width = int(np.atleast_1d(SimCtrl.oranComp.iqWidth)[0])
        fs_offset = int(np.atleast_1d(SimCtrl.oranComp.FSOffset)[0])
        reference_level = int(np.atleast_1d(SimCtrl.oranComp.Ref_c)[0])
    rxSamp = loadCapSamp(
        capFileName=SimCtrl.capSamp.fileName,
        sim_is_uplink=1,
        iqWidth=iq_width,
        FSOffset=fs_offset,
        Ref_c=reference_level,
        total_num_REs=SimCtrl.oranComp.Nre_max,
        max_amp_ul=SimCtrl.oranComp.max_amp_ul,
        Nprb=n_f / 12,
        Nsym=n_t,
        Nant=n_a,
    )
    if tensor_path:
        rxSamp = torch.as_tensor(rxSamp, dtype=tensor_dtype, device=tensor_device)
    return rxSamp


def _quantize_runsim_receive_grids(rxSamp, Phy, rxSamp_noNoise, tensor_path, np):
    """Quantize noisy and clean receive grids before SRS and RX beamforming."""
    if tensor_path:
        rxSamp = _complex_fp16nv_torch(
            rxSamp, getattr(Phy.Config.SimCtrl, "fp16AlgoSel", 2)
        )
        rxSamp_noNoise = _complex_fp16nv_torch(
            rxSamp_noNoise, getattr(Phy.Config.SimCtrl, "fp16AlgoSel", 2)
        )
    else:
        rxSamp = np.asarray(
            _complex_fp16nv(rxSamp, getattr(Phy.Config.SimCtrl, "fp16AlgoSel", 2)),
            dtype=np.complex128,
        )
        rxSamp_noNoise = np.asarray(
            _complex_fp16nv(
                rxSamp_noNoise, getattr(Phy.Config.SimCtrl, "fp16AlgoSel", 2)
            ),
            dtype=np.complex128,
        )
    return (rxSamp, rxSamp_noNoise)


def _quantize_runsim_detector_grids(Phy, rxSamp_noNoise, tensor_path, np, Xtf):
    """Quantize compressed and clean detector input grids using the active backend."""
    if tensor_path:
        Xtf = _complex_fp16nv_torch(Xtf, getattr(Phy.Config.SimCtrl, "fp16AlgoSel", 2))
        Xtf_noNoise = _complex_fp16nv_torch(
            rxSamp_noNoise, getattr(Phy.Config.SimCtrl, "fp16AlgoSel", 2)
        )
    else:
        Xtf = np.asarray(
            _complex_fp16nv(Xtf, getattr(Phy.Config.SimCtrl, "fp16AlgoSel", 2)),
            dtype=np.complex128,
        )
        Xtf_noNoise = np.asarray(
            _complex_fp16nv(
                rxSamp_noNoise, getattr(Phy.Config.SimCtrl, "fp16AlgoSel", 2)
            ),
            dtype=np.complex128,
        )
    return (Xtf, Xtf_noNoise)


def _receive_runsim_pucch(
    Phy, rxSamp_prach, Xtf, Xtf_noNoise, pucch_pdus, gen_tv, carrier
) -> None:
    """Receive PUCCH and attach FAPI outputs and requested cuPHY artifacts."""
    native_uplink = getattr(Phy, "native_uplink", None)
    config = native_uplink.mixed.pucch if native_uplink is not None else None
    if config is None:
        raise RuntimeError("RUNSIM PUCCH RX is missing its typed request")
    plan = PucchCasePlan(config, _native_execution_policy())
    plan.prepare()
    transmitters = _ordered_native_transmitters(
        Phy=Phy, channel="pucch", expected=config.pdus, key=lambda tx: tx.pdu
    )
    device = plan.context.device
    dtype = plan.policy.complex_dtype
    raw = torch.as_tensor(Xtf, dtype=dtype, device=device)
    clean = torch.as_tensor(Xtf_noNoise, dtype=dtype, device=device)
    raw_prach = (
        torch.as_tensor(rxSamp_prach, dtype=dtype, device=device)
        if isinstance(rxSamp_prach, torch.Tensor)
        else None
    )
    result = plan.receive_detector_input(
        transmitters,
        clean=clean,
        raw=raw,
        detector=raw,
        raw_prach=raw_prach,
        rng_final_offset=torch.zeros((), dtype=torch.int64, device=device),
    )
    _attach_native_pucch_outputs(pucch_pdus, result.detections)
    if gen_tv.enable and gen_tv.cuPHY and _slot_selected(gen_tv, carrier):
        # LLS's PUCCH artifact ABI obtains nTxAnt from the retained SimCtrl UE,
        # rather than the slot-local carrier used by detection.
        artifact_carrier = replace(
            result.config.carrier, ue_antennas=int(Phy.Config.SimCtrl.UE[0].Nant)
        )
        artifact_result = replace(
            result, config=replace(result.config, carrier=artifact_carrier)
        )
        name = f"{gen_tv.TVname}_PUCCH_F{pucch_pdus[0].FormatType}_gNB_CUPHY_s{carrier.idxSlotInFrame}p{pucch_pdus[-1].pucchPduIdx}"
        _request_artifact(
            "pucch_gnb", Path(gen_tv.tvDirName) / f"{name}.h5", artifact_result
        )
        gen_tv.idx += 1
    Phy.Config.pucch.pdu = pucch_pdus


def _receive_runsim_prach(
    rxSamp_prach,
    Phy,
    prach_pdus,
    np,
    SimCtrl,
    carrier,
    gen_tv,
    Xtf,
):
    """Preprocess PRACH occasions, receive payloads and attach requested artifacts."""
    samples = rxSamp_prach if isinstance(rxSamp_prach, list) else [rxSamp_prach]
    configs = (
        list(Phy.Config.prach[: len(prach_pdus)])
        if isinstance(Phy.Config.prach, list)
        else [Phy.Config.prach]
    )
    # Keep all extracted RO grids for FAPI; only emitted PRACH PDUs
    # contribute grids to detector preprocessing.
    Xtf_prach = [
        sample.clone()
        if isinstance(sample, torch.Tensor)
        else np.asarray(sample).copy()
        for sample in samples
    ]
    Xtf_prach_uncomp = [
        sample.clone()
        if isinstance(sample, torch.Tensor)
        else np.asarray(sample).copy()
        for sample in samples
    ]
    detector_samples = []
    for index, (config, sample) in enumerate(zip(configs, samples)):
        uncomp, processed = _preprocess_runsim_prach_occasion(
            np=np,
            SimCtrl=SimCtrl,
            carrier=carrier,
            gen_tv=gen_tv,
            Xtf=Xtf,
            Phy=Phy,
            sample=sample,
            config=config,
            index=index,
        )
        Xtf_prach_uncomp[index] = uncomp
        Xtf_prach[index] = processed
        detector_samples.append(processed)
    native_uplink = getattr(Phy, "native_uplink", None)
    config = native_uplink.mixed.prach if native_uplink is not None else None
    if config is None:
        raise RuntimeError("RUNSIM PRACH RX is missing its typed request")
    plan = PrachCasePlan(config, _native_execution_policy())
    plan.prepare()
    device = plan.context.device
    dtype = plan.policy.complex_dtype
    result = plan.receive_detector_input(
        detector_samples=tuple(
            (
                torch.as_tensor(sample, dtype=dtype, device=device)
                for sample in detector_samples
            )
        ),
        rng_final_offset=torch.zeros((), dtype=torch.int64, device=device),
    )
    payloads = tuple(
        (_native_prach_payload(value.detection) for value in result.occasions)
    )
    for index, (pdu, payload) in enumerate(zip(prach_pdus, payloads)):
        payload.SymbolIndex = pdu.prachStartSymbol
        payload.SlotIndex = int(carrier.idxSlotInFrame) % int(carrier.N_slot_frame_mu)
        payload.FreqIndex = index
        pdu.payload = payload
    if gen_tv.enable and gen_tv.cuPHY and _slot_selected(gen_tv, carrier):
        name = f"{gen_tv.TVname}_PRACH_gNB_CUPHY_s{carrier.idxSlotInFrame}p{prach_pdus[-1].prachPduIdx - 1}"
        _request_artifact(
            "prach_gnb",
            Path(gen_tv.tvDirName) / f"{name}.h5",
            result,
            compression_widths=_capture_compression_widths(Phy.Config.SimCtrl),
        )
        gen_tv.idx += 1
    return (Xtf_prach, Xtf_prach_uncomp)


def _receive_runsim_pusch(
    Phy, Mac, Xtf, Xtf_noNoise, Xtf_prach, gen_tv, puschPduList, carrier
):
    """Receive ordered PUSCH users, commit HARQ state and attach FAPI/artifact results."""
    native_uplink = getattr(Phy, "native_uplink", None)
    if native_uplink is None or not native_uplink.mixed.pusch:
        raise RuntimeError("RUNSIM PUSCH RX is missing its typed native request")
    ordered = _order_runsim_pusch_transmitters(Phy, native_uplink)
    device = ordered[0].plan.context.device
    dtype = ordered[0].plan.policy.complex_dtype
    raw = torch.as_tensor(Xtf, dtype=dtype, device=device)
    clean = torch.as_tensor(Xtf_noNoise, dtype=dtype, device=device)
    raw_prach = (
        torch.as_tensor(Xtf_prach[0], dtype=dtype, device=device)
        if Xtf_prach
        else torch.empty(
            (0, native_uplink.mixed.physical_gnb_antennas), dtype=dtype, device=device
        )
    )
    final_offset = torch.zeros((), dtype=torch.int64, device=device)
    harq_buffers, harq_keys, new_data_indicators, active_harq_buffers = (
        _prepare_runsim_pusch_harq_buffers(Phy, ordered)
    )
    aggregate_pusch = None
    if len(ordered) == 1:
        accepted_pusch = (
            ordered[0].plan.receive_shared(
                ordered[0].transmitted,
                clean=clean,
                raw=raw,
                raw_prach=raw_prach,
                rng_final_offset=final_offset,
                harq_llr_buffer=active_harq_buffers[0],
                input_projected=True,
            ),
        )
    else:
        multi_plan = PuschMultiUePlan(
            tuple((entry.config for entry in ordered)),
            _native_execution_policy(),
            absolute_channel_offsets=True,
        )
        multi_plan.prepare()
        multi_plan.configure_harq(
            tuple((entry.config.coding.redundancy_version for entry in ordered)),
            active_harq_buffers,
        )
        aggregate_pusch = multi_plan.receive_shared(
            tuple((entry.transmitted for entry in ordered)),
            clean=clean,
            raw=raw,
            raw_prach=raw_prach,
            rng_final_offset=final_offset,
            input_projected=True,
        )
        accepted_pusch = aggregate_pusch.users
    _commit_runsim_pusch_receiver_state(
        Phy=Phy,
        harq_keys=harq_keys,
        accepted_pusch=accepted_pusch,
        harq_buffers=harq_buffers,
        ordered=ordered,
        device=device,
    )
    fapi_results_started = profile_start(synchronize_device=True)
    full_grid_started = profile_start(synchronize_device=True)
    pusch_xtf_host = (
        Xtf.detach().cpu().numpy() if isinstance(Xtf, torch.Tensor) else Xtf
    )
    record_profile_event(
        "pusch.gnb_rx.full_grid_materialization",
        full_grid_started,
        synchronize_device=True,
        tv_name=getattr(gen_tv, "TVname", "<unknown>"),
        skipped=False,
    )
    _attach_pusch_fapi_results(
        puschPduList=puschPduList,
        payloadList=Phy.rx.pusch_payload_list,
        rxDataList=Phy.rx.rxDataList,
        tbErrList=Phy.rx.tbErrList,
        cbErrList=Phy.rx.cbErrList,
        rxSamp=pusch_xtf_host,
        SimCtrl=Phy.Config.SimCtrl,
    )
    _update_pusch_rx_state(
        Mac=Mac,
        SimCtrl=Phy.Config.SimCtrl,
        rxDataList=Phy.rx.rxDataList,
        tbErrList=Phy.rx.tbErrList,
    )
    record_profile_event(
        "pusch.gnb_rx.fapi_result_attachment",
        fapi_results_started,
        synchronize_device=True,
        tv_name=getattr(gen_tv, "TVname", "<unknown>"),
        pdu_count=len(puschPduList),
    )
    _request_runsim_pusch_cuphy_artifact(
        gen_tv=gen_tv,
        carrier=carrier,
        puschPduList=puschPduList,
        Phy=Phy,
        accepted_pusch=accepted_pusch,
        ordered=ordered,
        new_data_indicators=new_data_indicators,
        aggregate_pusch=aggregate_pusch,
    )
    return (ordered, accepted_pusch, pusch_xtf_host)


def _assemble_runsim_pusch_x72_grid(np, ordered, x72_parts_3d):
    """Assemble the detector workspace with layer offsets restarted for each UE group."""
    # The ULPIA ABI exposes detector workspace width. Multiple UE groups share
    # that workspace and restart layer placement at stream zero.
    output_streams = max((part.shape[0] for part in x72_parts_3d))
    x72_h5 = np.zeros(
        (
            output_streams,
            max((part.shape[1] for part in x72_parts_3d)),
            max((part.shape[2] for part in x72_parts_3d)),
        ),
        dtype=np.complex64,
    )
    grouped: dict[int, list[int]] = {}
    for pdu_index, entry in enumerate(ordered):
        grouped.setdefault(int(entry.config.ue_group_index), []).append(pdu_index)
    for indices in grouped.values():
        layer_offset = 0
        for pdu_index in indices:
            entry = ordered[pdu_index]
            part = x72_parts_3d[pdu_index]
            layers = min(
                int(entry.config.allocation.layers),
                part.shape[0],
                output_streams - layer_offset,
            )
            start = 12 * (
                int(entry.config.allocation.bwp_start)
                + int(entry.config.allocation.rb_start)
            )
            stop = start + 12 * int(entry.config.allocation.rb_size)
            x72_h5[
                layer_offset : layer_offset + layers, : part.shape[1], start:stop
            ] = part[:layers, :, start:stop]
            layer_offset += layers
    if x72_h5.shape[0] == 1:
        x72_h5 = x72_h5[0]
    return (x72_h5, grouped)


def _assemble_runsim_pusch_inverse_covariance(np, ordered, ree_parts_4d, grouped):
    """Assemble inverse-covariance blocks with per-group layer and RB placement."""
    ree_streams = max((part.shape[2] for part in ree_parts_4d))
    ree_h5 = np.zeros(
        (
            max((part.shape[0] for part in ree_parts_4d)),
            max((part.shape[1] for part in ree_parts_4d)),
            ree_streams,
            max((part.shape[3] for part in ree_parts_4d)),
        ),
        dtype=np.float32,
    )
    for indices in grouped.values():
        layer_offset = 0
        for pdu_index in indices:
            entry = ordered[pdu_index]
            part = ree_parts_4d[pdu_index]
            layers = min(
                int(entry.config.allocation.layers),
                part.shape[2],
                ree_streams - layer_offset,
            )
            start = int(entry.config.allocation.bwp_start) + int(
                entry.config.allocation.rb_start
            )
            stop = start + int(entry.config.allocation.rb_size)
            ree_h5[
                : part.shape[0],
                start:stop,
                layer_offset : layer_offset + layers,
                : part.shape[3],
            ] = part[:, start:stop, :layers, :]
            layer_offset += layers
    if ree_h5.shape[0] == 1:
        ree_h5 = ree_h5[0]
    return ree_h5


def _preprocess_runsim_prach_occasion(
    np, SimCtrl, carrier, gen_tv, Xtf, Phy, sample, config, index
):
    """Extract and quantize one PRACH occasion, preserving capture and forced-zero rules."""
    source = sample.T if isinstance(sample, torch.Tensor) else np.asarray(sample).T
    oran_samples = getPrachSamplesOran(config, source).T
    if int(getattr(getattr(SimCtrl, "capSamp", struct()), "enable", 0)) and int(
        carrier.idxSlotInFrame
    ) in np.atleast_1d(gen_tv.slotIdx):
        if str(config.preambleFormat) != "B4":
            raise ValueError("preambleFormat is not supported")
        offset_sc = index * 144
        captured = Xtf[offset_sc : offset_sc + 144, :12, :]
        oran_samples = (
            captured.permute(2, 1, 0).contiguous().reshape(int(carrier.numRxPort), -1).T
            if isinstance(captured, torch.Tensor)
            else np.reshape(captured, (144 * 12, int(carrier.numRxPort)), order="F")
        )
    if isinstance(oran_samples, torch.Tensor):
        oran_samples = _complex_fp16nv_torch(
            oran_samples, getattr(Phy.Config.SimCtrl, "fp16AlgoSel", 2)
        ).to(torch.complex64)
        if active_fidelity_mode() != "fast":
            # The strict detector and O-RAN byte packer retain their
            # translated NumPy boundary.
            oran_samples = oran_samples.detach().cpu().numpy()
    else:
        oran_samples = _complex_fp16nv(
            oran_samples, getattr(Phy.Config.SimCtrl, "fp16AlgoSel", 2)
        )
    if isinstance(oran_samples, torch.Tensor):
        # fp16nv.m returns single unless returnDouble is requested.
        # Keeping the PRACH detector input complex64 is material.
        uncomp = oran_samples.clone()
    else:
        oran_samples = np.asarray(oran_samples, dtype=np.complex64)
        uncomp = oran_samples.copy()
    processed = _apply_prach_bfp_comp_decomp(oran_samples, Phy.Config.SimCtrl)
    if int(getattr(Phy.Config.SimCtrl, "forceRxZero", 0)):
        if isinstance(processed, torch.Tensor):
            processed = torch.zeros_like(processed)
            uncomp = processed.clone()
        else:
            processed = np.zeros_like(processed)
            uncomp = processed.copy()
    return (uncomp, processed)


def _order_runsim_pusch_transmitters(Phy, native_uplink):
    """Match typed PUSCH requests to native transmitters in authored order."""
    available = [
        entry
        for transmitters in getattr(Phy, "native_ue_transmitters", ())
        for entry in getattr(transmitters, "pusch", ())
    ]
    ordered = []
    for config in native_uplink.mixed.pusch:
        match = next(
            (
                index
                for (index, entry) in enumerate(available)
                if entry.config == config
            ),
            None,
        )
        if match is None:
            raise RuntimeError("RUNSIM PUSCH RX cannot find its native TX")
        ordered.append(available.pop(match))
    return ordered


def _prepare_runsim_pusch_harq_buffers(Phy, ordered):
    """Resolve active HARQ buffers and discard prior data when NDI requests a new TB."""
    harq_buffers = getattr(Phy.Config, "native_harq_llr_buffers", {})
    harq_keys = tuple(
        (
            (int(entry.legacy_pdu.harqProcessID), int(entry.legacy_pdu.RNTI))
            for entry in ordered
        )
    )
    new_data_indicators = tuple(
        (int(entry.legacy_pdu.newDataIndicator) for entry in ordered)
    )
    active_harq_buffers = tuple(
        (
            None if ndi else harq_buffers.get(key)
            for (key, ndi) in zip(harq_keys, new_data_indicators, strict=True)
        )
    )
    for key, ndi in zip(harq_keys, new_data_indicators, strict=True):
        if ndi:
            harq_buffers.pop(key, None)
    return (harq_buffers, harq_keys, new_data_indicators, active_harq_buffers)


def _commit_runsim_pusch_receiver_state(
    Phy, harq_keys, accepted_pusch, harq_buffers, ordered, device
) -> None:
    """Update HARQ buffers and publish decoded payload, error and measurement lists."""
    for key, result in zip(harq_keys, accepted_pusch, strict=True):
        if int(result.receiver.transport_block_error.item()):
            harq_buffers[key] = (
                result.receiver.trace["derate_matched_llrs"].detach().clone()
            )
        else:
            harq_buffers.pop(key, None)
    Phy.Config.native_harq_llr_buffers = harq_buffers
    Phy.rx.pusch_payload_list = [
        result.receiver.decoded_transport_block for result in accepted_pusch
    ]
    Phy.rx.tbErrList = [
        result.receiver.transport_block_error for result in accepted_pusch
    ]
    Phy.rx.cbErrList = [
        torch.full(
            (entry.config.coding.code_blocks,),
            int(result.receiver.transport_block_error.item()),
            dtype=torch.uint8,
            device=device,
        )
        if entry.config.pdu_bitmap & 1
        else torch.empty(0, dtype=torch.uint8, device=device)
        for (entry, result) in zip(ordered, accepted_pusch, strict=True)
    ]
    Phy.rx.rxDataList = [
        _native_pusch_rx_data(entry.config, result)
        for (entry, result) in zip(ordered, accepted_pusch, strict=True)
    ]


def _request_runsim_pusch_cuphy_artifact(
    gen_tv,
    carrier,
    puschPduList,
    Phy,
    accepted_pusch,
    ordered,
    new_data_indicators,
    aggregate_pusch,
) -> None:
    """Request single-user or multi-user cuPHY PUSCH artifacts for the selected slot."""
    if gen_tv.enable and gen_tv.cuPHY and _slot_selected(gen_tv, carrier):
        index = len(puschPduList) - 1
        name = (
            str(gen_tv.TVname)
            if "TV_cuphy_" in str(gen_tv.TVname)
            else f"{gen_tv.TVname}_PUSCH_gNB_CUPHY_s{carrier.idxSlotInFrame}p{index}"
        )
        destination = Path(gen_tv.tvDirName) / f"{name}.h5"
        capture_widths = _capture_compression_widths(Phy.Config.SimCtrl)
        if len(accepted_pusch) == 1:
            _request_artifact(
                "pusch_gnb",
                destination,
                ordered[0].config,
                accepted_pusch[0],
                compression_widths=capture_widths,
                new_data_indicator=new_data_indicators[0],
            )
        else:
            assert aggregate_pusch is not None
            _request_artifact(
                "pusch_gnb_multi",
                destination,
                tuple((entry.config for entry in ordered)),
                aggregate_pusch,
                new_data_indicators=new_data_indicators,
            )
        gen_tv.idx += 1


def _apply_runsim_rx_beamforming(Phy, rxSamp, rxSamp_noNoise, FAPIpdu, carrier):
    """Apply dynamic port selection, optional RX beamforming and forced receive controls."""
    # SRS keeps the full antenna grid; subsequent UL channels and FAPI use
    # the first numRxPort streams selected by MATLAB's dynamic-BF placeholder.
    if int(getattr(Phy.Config.SimCtrl, "enable_dynamic_BF", 0)):
        num_rx_port = int(carrier.numRxPort)
        rxSamp = rxSamp[..., :num_rx_port]
        rxSamp_noNoise = rxSamp_noNoise[..., :num_rx_port]
    if int(getattr(Phy.Config.SimCtrl, "enableUlRxBf", 0)):
        (rxSamp, rxSamp_noNoise) = ulRxBf(
            Xtf=rxSamp,
            Xtf_noNoise=rxSamp_noNoise,
            pduList=FAPIpdu,
            srsState=getattr(Phy, "srsState", struct()),
            puschTable=Phy.Config.table,
            Chan_UL=getattr(Phy, "Chan_UL", []),
            SimCtrl=Phy.Config.SimCtrl,
        )
    (rxSamp, rxSamp_noNoise) = _apply_force_rx_controls(
        rxSamp, rxSamp_noNoise, Phy.Config.SimCtrl
    )
    return (rxSamp, rxSamp_noNoise)


def _publish_runsim_receive_grids(
    Phy, rxSamp_prach, rxSamp_prach_noNoise, Xtf, Xtf_noNoise
) -> None:
    """Publish receive grids while retaining the cross-slot PRACH preamble buffer."""
    preamble_buffer = getattr(getattr(Phy, "rx", struct()), "preambleBuffer", None)
    Phy.rx = struct(
        X=Xtf,
        X_prach=rxSamp_prach,
        X_noNoise=Xtf_noNoise,
        X_prach_noNoise=rxSamp_prach_noNoise,
    )
    if preamble_buffer is not None:
        Phy.rx.preambleBuffer = preamble_buffer


def _initial_runsim_prach_grids(Phy, rxSamp_prach, np):
    """Retain PRACH grids and uncompensated copies for FAPI observation."""
    if int(getattr(Phy.Config.SimCtrl, "timeDomainSim", 0)):
        Xtf_prach = list(rxSamp_prach) if isinstance(rxSamp_prach, list) else []
    else:
        Xtf_prach = [
            rxSamp_prach.clone()
            if isinstance(rxSamp_prach, torch.Tensor)
            else np.asarray(rxSamp_prach)
        ]
    Xtf_prach_uncomp = [
        sample.clone()
        if isinstance(sample, torch.Tensor)
        else np.asarray(sample).copy()
        for sample in Xtf_prach
    ]
    return (Xtf_prach, Xtf_prach_uncomp)


def _advance_runsim_uplink_time(Phy, carrier, SimCtrl, gen_tv) -> None:
    """Advance the uplink carrier time unless DL/UL co-simulation owns the tick."""
    timing_fields = (
        "idxSlot",
        "idxSubframe",
        "idxFrame",
        "N_slot_subframe_mu",
        "N_subframe",
    )
    if all((field in carrier for field in timing_fields)):
        idx_slot = int(carrier.idxSlot)
        if getattr(SimCtrl, "enableUlDlCoSim", 0) == 0:
            idx_slot += 1
        Phy.Config.carrier = updateTimeIndex(carrier, idx_slot, gen_tv.forceSlotIdxFlag)


def _schedule_runsim_prach_pdu(
    Mac, carrier, SimCtrl, idxAlloc, last, FAPIpdu, prachIdx, idxPdu
):
    """Emit a PRACH FAPI PDU only on its selected last preamble slot."""
    prach = Mac.Config.prach[prachIdx - 1]
    slot_span = _find_prach_slot_span(prach.preambleFormat, carrier.mu)
    frame_slots = [
        int(slot) + int(sf) * int(carrier.N_slot_subframe_mu) + span
        for sf in _int_list(prach.subframeNum)
        for slot in _int_list(prach.n_slot_RA_sel)
        for span in range(slot_span)
    ]
    in_frame = int(carrier.idxSlotInFrame) in frame_slots
    last_slot = int(carrier.idxSlotInFrame) in [
        x + slot_span - 1
        for sf in _int_list(prach.subframeNum)
        for x in [
            int(slot) + sf * int(carrier.N_slot_subframe_mu)
            for slot in _int_list(prach.n_slot_RA_sel)
        ]
    ]
    if prach.allSubframes:
        selected = int(carrier.idxSlot) in _int_list(prach.n_slot_RA_sel)
        in_frame = selected if slot_span == 1 else True
        last_slot = selected if slot_span == 1 else not selected
    if SimCtrl.genTV.forceSlotIdxFlag:
        in_frame = last_slot = True
    Mac.Config.prachSlotInfo.isPrachSlotInFrame = int(in_frame)
    Mac.Config.prachSlotInfo.isLastPrachSlot = int(last_slot)
    if last_slot:
        (pdu, Mac) = gNbUlGenMac2PhyPdu(Mac, "prach", prachIdx)
        pdu.prachPduIdx = prachIdx
        pdu.lastPrachPdu = int(idxAlloc == last["prach"])
        prachIdx += 1
        FAPIpdu.append(pdu)
        idxPdu += 1
    return (Mac, prachIdx, idxPdu)


def _schedule_runsim_srs_pdu(Mac, carrier, idxAlloc, last, FAPIpdu, srsIdx, idxPdu):
    """Emit an SRS FAPI PDU on the authored resource-type and periodicity schedule."""
    srs = Mac.Config.srs[0]
    slot_number = int(carrier.N_slot_frame_mu) * int(carrier.idxFrame) + int(
        carrier.idxSlotInFrame
    )
    if (
        int(srs.resourceType) == 0
        or (slot_number - int(srs.Toffset)) % int(srs.Tsrs) == 0
    ):
        (pdu, Mac) = gNbUlGenMac2PhyPdu(Mac, "srs", srsIdx)
        pdu.srsPduIdx = srsIdx
        pdu.lastSrsPdu = int(idxAlloc == last["srs"])
        srsIdx += 1
        FAPIpdu.append(pdu)
        idxPdu += 1
    return (Mac, srsIdx, idxPdu)


def _buffer_runsim_numpy_prach_preambles(Phy, prachSlotInfo, np, xt, carrier, n_ant):
    """Accumulate cross-slot PRACH preambles and convert the last slot to frequency samples."""
    configs = (
        Phy.Config.prach if isinstance(Phy.Config.prach, list) else [Phy.Config.prach]
    )
    if "rx" not in Phy:
        Phy.rx = struct()
    buffers = getattr(Phy.rx, "preambleBuffer", None)
    if not isinstance(buffers, list) or len(buffers) != len(configs):
        buffers = [np.empty((n_ant, 0), dtype=np.complex128) for _ in configs]
    valid = np.asarray(
        getattr(Phy.Config, "preambleBufferValid", np.zeros(len(configs))), dtype=int
    ).reshape(-1)
    if valid.size < len(configs):
        valid = np.pad(valid, (0, len(configs) - valid.size))
    xt_by_ant = xt.T
    xtf_prach = []
    for index, config in enumerate(configs):
        combined = (
            np.concatenate((buffers[index], xt_by_ant), axis=1)
            if valid[index]
            else xt_by_ant
        )
        if int(getattr(prachSlotInfo, "isLastPrachSlot", 0)):
            current = deepcopy(config)
            current.rxSamp = combined
            current = convertPreamble(current, carrier, "gNB")
            xtf_prach.append(_transpose_prach_output(current.y_uv_rx))
            buffers[index] = np.empty((n_ant, 0), dtype=np.complex128)
            valid[index] = 0
        else:
            buffers[index] = combined
            valid[index] = 1
    Phy.rx.preambleBuffer = buffers
    Phy.Config.preambleBufferValid = valid
    return xtf_prach


def _buffer_runsim_tensor_prach_preambles(
    Phy, prachSlotInfo, values, carrier, xtf_prach, n_ant
) -> None:
    """Accumulate cross-slot PRACH preambles and convert the last slot to frequency samples."""
    configs = (
        Phy.Config.prach if isinstance(Phy.Config.prach, list) else [Phy.Config.prach]
    )
    if "rx" not in Phy:
        Phy.rx = struct()
    buffers = getattr(Phy.rx, "preambleBuffer", None)
    if not isinstance(buffers, list) or len(buffers) != len(configs):
        buffers = [
            torch.empty((n_ant, 0), dtype=values.dtype, device=values.device)
            for _ in configs
        ]
    np = _import_numpy()
    valid = np.asarray(
        getattr(Phy.Config, "preambleBufferValid", np.zeros(len(configs))), dtype=int
    ).reshape(-1)
    if valid.size < len(configs):
        valid = np.pad(valid, (0, len(configs) - valid.size))
    time_by_antenna = values.transpose(0, 1)
    for index, config in enumerate(configs):
        combined = (
            torch.cat((buffers[index], time_by_antenna), dim=1)
            if valid[index]
            else time_by_antenna
        )
        if int(getattr(prachSlotInfo, "isLastPrachSlot", 0)):
            current = deepcopy(config)
            current.rxSamp = combined
            current = convertPreamble(current, carrier, "gNB")
            xtf_prach.append(_transpose_prach_output(current.y_uv_rx))
            buffers[index] = torch.empty(
                (n_ant, 0), dtype=values.dtype, device=values.device
            )
            valid[index] = 0
        else:
            buffers[index] = combined
            valid[index] = 1
    Phy.rx.preambleBuffer = buffers
    Phy.Config.preambleBufferValid = valid


def _attach_runsim_pucch_detection(np, host, detection, pdu) -> None:
    """Project one PUCCH detection with its original format and UCI status rules."""
    harq = np.asarray(host(detection.harq), dtype=np.uint8).reshape(-1)
    sr = np.asarray(host(detection.sr), dtype=np.uint8).reshape(-1)
    csi1 = np.asarray(host(detection.csi_part1), dtype=np.uint8).reshape(-1)
    csi2 = np.asarray(host(detection.sequence2), dtype=np.uint8).reshape(-1)
    fmt = int(pdu.FormatType)
    pdu.taEstMicroSec = float(np.asarray(host(detection.timing_microseconds)))
    pdu.snrdB = float(np.asarray(host(detection.sinr_db)))
    pdu.RSSI = float(np.asarray(host(detection.rssi_db)))
    pdu.RSRP = float(np.asarray(host(detection.rsrp_db)))
    if fmt in (0, 1):
        # F0/F1 indications always expose two HARQ slots, including SR-only
        # PDUs. Metrics use slot zero as the DTX sentinel even with zero HARQ bits.
        dtx = int(np.asarray(host(detection.dtx)).item())
        pdu.payload = np.pad(
            harq, (0, max(0, 2 - harq.size)), constant_values=2 if dtx else 0
        )
        pdu.nBits = int(harq.size)
        pdu.SRindication = int(
            np.asarray(host(detection.sr_indication)).item()
            if detection.sr_indication is not None
            else bool(sr.size and sr[0])
        )
        confidence = int(
            np.asarray(host(detection.confidence)).item()
            if detection.confidence is not None
            else 0
        )
        pdu.SRconfidenceLevel = confidence
        pdu.HarqconfidenceLevel = confidence
    else:
        _attach_runsim_pucch_coded_payload(
            pdu=pdu,
            np=np,
            host=host,
            detection=detection,
            sr=sr,
            harq=harq,
            csi1=csi1,
            csi2=csi2,
            fmt=fmt,
        )


def _attach_runsim_pusch_fapi_result(
    rxDataList, payloadList, tbErrList, cbErrList, SimCtrl, rxSamp, idx, pdu, np, host
) -> None:
    """Attach one PUSCH decoded payload, UCI flags and receiver measurements."""
    rxData = rxDataList[idx]
    pdu.payload = np.asarray(host(payloadList[idx]), dtype=np.uint8).reshape(-1)
    pdu.idxInd = idx + 1
    pdu.nInd = (1 if pdu.pduBitmap & 1 else 0) + (1 if pdu.pduBitmap & 2 else 0)
    pdu.tbErr = int(np.asarray(host(tbErrList[idx])).item())
    pdu.cbErr = np.asarray(host(cbErrList[idx]), dtype=np.uint8).reshape(-1)
    pdu.harqPayload = np.asarray(
        getattr(rxData, "harq_uci_est", []), dtype=np.uint8
    ).reshape(-1)
    pdu.harqUci = pdu.harqPayload
    is_early_harq = _is_early_harq(pdu, rxData, SimCtrl)
    pdu.isEarlyHarq = int(is_early_harq)
    pdu.harqUci_earlyHarq = pdu.harqPayload.copy() if is_early_harq else []
    pdu.csiPart1Payload = np.asarray(
        getattr(rxData, "csi1_uci_est", []), dtype=np.uint8
    ).reshape(-1)
    pdu.csiPart2Payload = np.asarray(
        getattr(rxData, "csi2_uci_est", []), dtype=np.uint8
    ).reshape(-1)
    pdu.csi1Uci = pdu.csiPart1Payload
    pdu.csi2Uci = pdu.csiPart2Payload
    pdu.harqDetStatus = int(getattr(rxData, "harqDetStatus", 0))
    pdu.harqDetStatus_earlyHarq = pdu.harqDetStatus if is_early_harq else 0
    pdu.csi1DetStatus = int(getattr(rxData, "csi1DetStatus", 0))
    pdu.csi2DetStatus = int(getattr(rxData, "csi2DetStatus", 0))
    pdu.rsrpdB = (
        _last_measurement(rxData, "rsrpdB", 0.0)
        if hasattr(rxData, "rsrpdB")
        else _rsrp_db(rxData, pdu, getattr(pdu, "nrOfLayers", 1))
    )
    pdu.rsrpdB_ehq = _last_measurement(rxData, "rsrpdB_ehq", pdu.rsrpdB)
    needs_rssi_fallback = not (
        hasattr(rxData, "dmrsRssiReportedDb")
        and hasattr(rxData, "dmrsRssiReportedDb_ehq")
    )
    (fallback_rssi, fallback_rssi_ehq) = (
        _rssi_db(rxSamp, pdu)
        if needs_rssi_fallback and rxSamp is not None
        else (0.0, 0.0)
    )
    pdu.dmrsRssiReportedDb = _last_measurement(
        rxData, "dmrsRssiReportedDb", fallback_rssi
    )
    pdu.dmrsRssiReportedDb_ehq = _last_measurement(
        rxData, "dmrsRssiReportedDb_ehq", fallback_rssi_ehq
    )
    noise_db = (
        _last_measurement(rxData, "noiseVardB", 0.0)
        if hasattr(rxData, "noiseVardB")
        else 10
        * np.log10(
            max(float(np.mean(np.asarray(rxData.noiseVar, dtype=np.float64))), 1e-20)
        )
        + 0.5
    )
    pdu.noiseVardB = noise_db
    pdu.sinrdB = _last_measurement(rxData, "sinrdB", pdu.rsrpdB - pdu.noiseVardB)
    pdu.sinrdB_ehq = _last_measurement(rxData, "sinrdB_ehq", pdu.sinrdB)
    pdu.postEqNoiseVardB = _last_measurement(rxData, "postEqNoiseVardB", 0.0)
    pdu.postEqSinrdB = _last_measurement(rxData, "postEqSinrdB", 0.0)
    if hasattr(rxData, "genie_sinrdB"):
        pdu.genie_sinrdB = _last_measurement(rxData, "genie_sinrdB", pdu.sinrdB)
        pdu.genie_postEqSinrdB = _last_measurement(
            rxData, "genie_postEqSinrdB", pdu.postEqSinrdB
        )
    if hasattr(rxData, "chEstNmseDb"):
        pdu.chEstErrorPower = float(rxData.chEstErrorPower)
        pdu.chEstReferencePower = float(rxData.chEstReferencePower)
        pdu.chEstNmseDb = float(rxData.chEstNmseDb)
        pdu.NMSE_ChestError_dB = pdu.chEstNmseDb
    cfo_est = np.asarray(getattr(rxData, "cfoEstHz", [[0.0]]))
    to_est = np.asarray(getattr(rxData, "toEstMicroSec", [[0.0]]))
    pdu.cfoEstHz = float(
        cfo_est[-1, 0] if cfo_est.ndim >= 2 else cfo_est.reshape(-1)[-1]
    )
    pdu.toEstMicroSec = float(
        to_est[-1, 0] if to_est.ndim >= 2 else to_est.reshape(-1)[-1]
    )
    pdu.lowPaprGroupNumber = int(
        np.asarray(getattr(rxData, "lowPaprGroupNumber", [0])).reshape(-1)[0]
    )
    pdu.lowPaprSequenceNumber = int(
        np.asarray(getattr(rxData, "lowPaprSequenceNumber", [0])).reshape(-1)[0]
    )


def _attach_runsim_srs_estimate_state(
    clean_outputs, index, output, np, pdu, control, srs_state
) -> None:
    """Attach one SRS estimate and update its retained beamforming state and error."""
    clean_output = clean_outputs[index] if clean_outputs is not None else None
    if clean_output is None:
        output.hestErr = -100
    elif isinstance(output.Hest, torch.Tensor):
        estimate_error = torch.abs(output.Hest - clean_output.Hest) ** 2
        denominator = torch.mean(torch.abs(clean_output.Hest))
        output.hestErr = torch.where(
            denominator != 0,
            torch.mean(estimate_error) / denominator,
            torch.zeros_like(denominator),
        )
    else:
        estimate_error = (
            np.abs(np.asarray(output.Hest) - np.asarray(clean_output.Hest)) ** 2
        )
        denominator = np.mean(np.abs(np.asarray(clean_output.Hest)))
        output.hestErr = (
            float(np.mean(estimate_error) / denominator) if denominator else 0.0
        )
    pdu.srsOutput = output
    if int(getattr(control, "enableSrsState", 0)):
        key = f"rnti_{int(pdu.RNTI)}"
        state = srs_state.get(key)
        if state is None or int(state.slotCnt) == int(control.nSlotSrsUpdate):
            state = struct(slotCnt=0, srsOutput=_snapshot_srs_state_output(output))
            if clean_output is not None:
                state.srsOutput_noNoise = _snapshot_srs_state_output(clean_output)
            srs_state[key] = state
        state.slotCnt += 1


def _request_runsim_uplink_fapi_artifact(
    Phy,
    FAPIpdu,
    puschPduList,
    pusch_xtf_host,
    ordered,
    accepted_pusch,
    np,
    gen_tv,
    slot,
    grids: _FapiChannelGridInputs,
) -> None:
    """Capture FAPI grids and PUSCH workspaces, request the artifact and clear transient views."""
    fapi_artifact_started = profile_start(synchronize_device=True)
    fapi_xtf_uncomp = (
        grids.main_uncompressed.detach().cpu().numpy()
        if puschPduList and isinstance(grids.main_uncompressed, torch.Tensor)
        else grids.main_uncompressed
    )
    fapi_xtf = pusch_xtf_host if pusch_xtf_host is not None else grids.main_projected
    if puschPduList:
        _assemble_runsim_pusch_fapi_workspaces(
            Phy=Phy, ordered=ordered, accepted_pusch=accepted_pusch, np=np
        )
    _request_artifact(
        "fapi",
        FapiArtifactSnapshot.capture(
            gen_tv=gen_tv,
            fapi_pdus=FAPIpdu,
            config=Phy.Config,
            x_tf_uncomp=fapi_xtf_uncomp,
            x_tf=fapi_xtf,
            xtf_remap=[],
            xtf_remap_transpose=[],
            fh_messages=[],
            fh_messages_new=[],
            slot_index=slot,
            node="gNB",
            table=Phy.Config.table,
            sim_is_uplink=1,
            x_tf_prach_uncomp=grids.prach_uncompressed,
            x_tf_prach=grids.prach_projected,
            x_tf_srs_uncomp=grids.srs_uncompressed,
            x_tf_srs=grids.srs_projected,
        ),
    )
    Phy.Config.SimCtrl.genTV.X_ULPIA_input = None
    Phy.Config.SimCtrl.genTV.Ree_inv_ULPIA_input = None
    if puschPduList:
        record_profile_event(
            "pusch.gnb_rx.fapi_artifact_write",
            fapi_artifact_started,
            synchronize_device=True,
            tv_name=getattr(gen_tv, "TVname", "<unknown>"),
            pdu_count=len(puschPduList),
        )


def _prepare_runsim_receive_samples(
    rxSamp, rxSamp_noNoise, Phy, np, SimCtrl, carrier, gen_tv
):
    """Normalize backend inputs, load selected captures and apply fp16 and forced-zero controls."""
    tensor_path = isinstance(rxSamp, torch.Tensor)
    tensor_device = rxSamp.device if tensor_path else None
    tensor_dtype = rxSamp.dtype if tensor_path else None
    if not tensor_path:
        rxSamp = np.asarray(rxSamp, dtype=np.complex128)
        rxSamp_noNoise = np.asarray(rxSamp_noNoise, dtype=np.complex128)
    if int(getattr(getattr(SimCtrl, "capSamp", struct()), "enable", 0)) and int(
        carrier.idxSlotInFrame
    ) in np.atleast_1d(gen_tv.slotIdx):
        rxSamp = _load_runsim_capture_grid(
            rxSamp=rxSamp,
            SimCtrl=SimCtrl,
            np=np,
            tensor_path=tensor_path,
            tensor_dtype=tensor_dtype,
            tensor_device=tensor_device,
        )
    (rxSamp, rxSamp_noNoise) = _quantize_runsim_receive_grids(
        rxSamp=rxSamp,
        Phy=Phy,
        rxSamp_noNoise=rxSamp_noNoise,
        tensor_path=tensor_path,
        np=np,
    )
    if int(getattr(Phy.Config.SimCtrl, "forceRxZero", 0)):
        rxSamp = rxSamp * 0
        rxSamp_noNoise = rxSamp_noNoise * 0
    return (tensor_path, rxSamp, rxSamp_noNoise)


def _attach_runsim_pucch_coded_payload(
    pdu, np, host, detection, sr, harq, csi1, csi2, fmt
) -> None:
    """Attach coded PUCCH HARQ/SR/CSI payloads and preserve detection-status rules."""
    pdu.InterfDB = float(np.asarray(host(detection.interference_db)))
    pdu.payload = np.asarray(host(detection.sequence1), dtype=np.uint8)
    pdu.SrValues = sr
    pdu.NumHarq = int(harq.size)
    pdu.HarqValues = harq
    pdu.CsiP1Values = csi1
    pdu.CsiP2Values = csi2
    pdu.DTX = int(np.asarray(host(detection.dtx)).item())
    segment1_bits = (
        detection.pdu.harq_bits + detection.pdu.sr_bits + detection.pdu.csi_part1_bits
    )
    if pdu.DTX:
        harq_status = csi1_status = csi2_status = 3
    elif segment1_bits < 12:
        harq_status = csi1_status = csi2_status = 4
    else:
        crc1 = int(np.asarray(host(detection.crc_error1)).item())
        harq_status = 1 + crc1 if harq.size else 2
        csi1_status = 1 + crc1 if csi1.size else 2
        csi2_status = 5
        if fmt == 3 and csi2.size >= 12:
            crc2 = int(np.asarray(host(detection.crc_error2)).item())
            csi2_status = 1 + crc2
    pdu.HarqDetectionStatus = harq_status
    pdu.CsiPart1DetectionStatus = csi1_status
    pdu.CsiPart2DetectionStatus = csi2_status


def gNbUlPhyDetSig(
    Mac,
    Phy,
    FAPIpdu,
    rxSamp,
    rxSamp_prach,
    rxSamp_noNoise,
    rxSamp_prach_noNoise,
):
    np = _import_numpy()
    SimCtrl = Phy.Config.SimCtrl
    carrier = Phy.Config.carrier
    gen_tv = getattr(
        SimCtrl,
        "genTV",
        struct(forceSlotIdxFlag=0, slotIdx=[0], enable=0, FAPI=0),
    )
    if gen_tv.forceSlotIdxFlag:
        carrier.idxSlotInFrame = int(matlab_first(gen_tv.slotIdx))
    tensor_path, rxSamp, rxSamp_noNoise = _prepare_runsim_receive_samples(
        rxSamp=rxSamp,
        rxSamp_noNoise=rxSamp_noNoise,
        Phy=Phy,
        np=np,
        SimCtrl=SimCtrl,
        carrier=carrier,
        gen_tv=gen_tv,
    )
    Xtf_srs_uncomp, Xtf_srs = _process_srs_before_rx_beamforming(
        Phy=Phy, pdu_list=FAPIpdu, Xtf=rxSamp, Xtf_noNoise=rxSamp_noNoise
    )
    rxSamp, rxSamp_noNoise = _apply_runsim_rx_beamforming(
        Phy=Phy,
        rxSamp=rxSamp,
        rxSamp_noNoise=rxSamp_noNoise,
        FAPIpdu=FAPIpdu,
        carrier=carrier,
    )
    Xtf_uncomp = rxSamp.clone() if tensor_path else np.asarray(rxSamp).copy()
    Xtf = _apply_cuphy_bfp_comp_decomp(rxSamp, Phy.Config.SimCtrl)
    Xtf, Xtf_noNoise = _quantize_runsim_detector_grids(
        Phy=Phy, rxSamp_noNoise=rxSamp_noNoise, tensor_path=tensor_path, np=np, Xtf=Xtf
    )
    _publish_runsim_receive_grids(
        Phy=Phy,
        rxSamp_prach=rxSamp_prach,
        rxSamp_prach_noNoise=rxSamp_prach_noNoise,
        Xtf=Xtf,
        Xtf_noNoise=Xtf_noNoise,
    )
    _unused_table = Phy.Config.table
    _unused_srs_pdus = [pdu for pdu in FAPIpdu if pdu.type == "srs"]
    pucch_pdus = [pdu for pdu in FAPIpdu if pdu.type == "pucch"]
    if pucch_pdus:
        _receive_runsim_pucch(
            Phy=Phy,
            rxSamp_prach=rxSamp_prach,
            Xtf=Xtf,
            Xtf_noNoise=Xtf_noNoise,
            pucch_pdus=pucch_pdus,
            gen_tv=gen_tv,
            carrier=carrier,
        )
    prach_pdus = [pdu for pdu in FAPIpdu if pdu.type == "prach"]
    Xtf_prach, Xtf_prach_uncomp = _initial_runsim_prach_grids(Phy, rxSamp_prach, np)
    if prach_pdus:
        Xtf_prach, Xtf_prach_uncomp = _receive_runsim_prach(
            rxSamp_prach=rxSamp_prach,
            Phy=Phy,
            prach_pdus=prach_pdus,
            np=np,
            SimCtrl=SimCtrl,
            carrier=carrier,
            gen_tv=gen_tv,
            Xtf=Xtf,
        )
    puschPduList = [pdu for pdu in FAPIpdu if pdu.type == "pusch"]
    pusch_xtf_host = None
    if puschPduList:
        ordered, accepted_pusch, pusch_xtf_host = _receive_runsim_pusch(
            Phy=Phy,
            Mac=Mac,
            Xtf=Xtf,
            Xtf_noNoise=Xtf_noNoise,
            Xtf_prach=Xtf_prach,
            gen_tv=gen_tv,
            puschPduList=puschPduList,
            carrier=carrier,
        )

    slot = int(getattr(carrier, "idxSlotInFrame", 0))
    slot_selected = (
        slot in gen_tv.slotIdx
        if isinstance(gen_tv.slotIdx, (list, tuple))
        else slot == gen_tv.slotIdx
    )
    if gen_tv.enable and gen_tv.FAPI and slot_selected:
        grids = _FapiChannelGridInputs(
            main_uncompressed=Xtf_uncomp,
            main_projected=Xtf,
            prach_uncompressed=Xtf_prach_uncomp,
            prach_projected=Xtf_prach,
            srs_uncompressed=Xtf_srs_uncomp,
            srs_projected=Xtf_srs,
        )
        _request_runsim_uplink_fapi_artifact(
            Phy=Phy,
            FAPIpdu=FAPIpdu,
            puschPduList=puschPduList,
            pusch_xtf_host=pusch_xtf_host,
            ordered=ordered if puschPduList else None,
            accepted_pusch=accepted_pusch if puschPduList else None,
            np=np,
            gen_tv=gen_tv,
            slot=slot,
            grids=grids,
        )
    _advance_runsim_uplink_time(
        Phy=Phy, carrier=carrier, SimCtrl=SimCtrl, gen_tv=gen_tv
    )
    return Mac, Phy, FAPIpdu


def _process_srs_before_rx_beamforming(Phy, pdu_list, Xtf, Xtf_noNoise):
    """Detect SRS and update the persistent state before UL RX beamforming."""

    np = _import_numpy()
    srs_pdus = [pdu for pdu in pdu_list if pdu.type == "srs"]
    if not srs_pdus:
        return None, None

    control = Phy.Config.SimCtrl
    carrier = Phy.Config.carrier
    tensor_path = isinstance(Xtf, torch.Tensor)
    # Compression/quantization helpers are out-of-place.  Retain the original
    # grid by reference instead of cloning the full frequency grid before SRS.
    srs_uncomp = Xtf if tensor_path else np.asarray(Xtf)
    srs_samples = _apply_cuphy_bfp_comp_decomp(srs_uncomp, control)
    if isinstance(srs_samples, torch.Tensor):
        srs_samples = _complex_fp16nv_torch(
            srs_samples, getattr(control, "fp16AlgoSel", 2)
        )
    else:
        srs_samples = np.asarray(
            _complex_fp16nv(srs_samples, getattr(control, "fp16AlgoSel", 2)),
            dtype=np.complex128,
        )
    if _reuse_performance_srs_state(Phy, srs_pdus, control):
        return srs_uncomp, srs_samples
    native_uplink = getattr(Phy, "native_uplink", None)
    config = native_uplink.mixed.srs if native_uplink is not None else None
    if config is None:
        raise RuntimeError("RUNSIM SRS RX is missing its typed request")
    # RUNSIM invokes this boundary once per slot.  Retain one prepared plan
    # for each recurring slot signature so CUDA graphs captured in the first
    # frame are replayed instead of rebuilt in every later frame.
    plan_cache = getattr(Phy, "native_srs_receive_plans", None)
    if plan_cache is None:
        plan_cache = {}
        Phy.native_srs_receive_plans = plan_cache
    plan_key = (int(config.case_id), int(config.slot_index))
    plan = plan_cache.get(plan_key)
    if plan is None:
        plan = SrsCasePlan(
            config,
            _native_execution_policy(),
            external_receive_only=True,
        )
        plan.prepare()
        plan_cache[plan_key] = plan
    transmitters = _ordered_native_transmitters(
        Phy=Phy,
        channel="srs",
        expected=config.pdus[: config.ue_count],
        key=lambda tx: tx.pdu,
    )
    device = plan.context.device
    dtype = plan.policy.complex_dtype
    detector_samples = torch.as_tensor(srs_samples, dtype=dtype, device=device)
    clean_input = torch.as_tensor(Xtf_noNoise, dtype=dtype, device=device)
    raw_input = torch.as_tensor(Xtf, dtype=dtype, device=device)
    raw_prach = torch.empty(
        (0, config.carrier.gnb_antennas), dtype=dtype, device=device
    )
    final_offset = torch.zeros((), dtype=torch.int64, device=device)
    result = plan.receive_detector_input(
        transmitters,
        clean=clean_input,
        raw=raw_input,
        detector=detector_samples,
        raw_prach=raw_prach,
        rng_final_offset=final_offset,
        graph_role="noisy",
    )
    outputs = result.cuphy_outputs
    clean_outputs = None
    if int(getattr(control, "checkSrsHestErr", 0)):
        clean_samples = (
            _complex_fp16nv_torch(Xtf_noNoise, getattr(control, "fp16AlgoSel", 2))
            if isinstance(Xtf_noNoise, torch.Tensor)
            else torch.as_tensor(
                _complex_fp16nv(Xtf_noNoise, getattr(control, "fp16AlgoSel", 2)),
                dtype=dtype,
                device=device,
            )
        )
        clean_result = plan.receive_detector_input(
            transmitters,
            clean=clean_input,
            raw=clean_input,
            detector=torch.as_tensor(clean_samples, dtype=dtype, device=device),
            raw_prach=raw_prach,
            rng_final_offset=final_offset,
            graph_role="clean_reference",
        )
        clean_outputs = clean_result.cuphy_outputs

    srs_state = getattr(Phy, "srsState", struct())
    if not isinstance(srs_state, dict):
        srs_state = struct()
    for index, (pdu, output) in enumerate(zip(srs_pdus, outputs, strict=True)):
        _attach_runsim_srs_estimate_state(
            clean_outputs=clean_outputs,
            index=index,
            output=output,
            np=np,
            pdu=pdu,
            control=control,
            srs_state=srs_state,
        )
    Phy.srsState = srs_state
    gen_tv = getattr(control, "genTV", struct(enable=0, cuPHY=0))
    if gen_tv.enable and gen_tv.cuPHY and _slot_selected(gen_tv, carrier):
        index = int(srs_pdus[-1].srsPduIdx) - 1
        name = f"{gen_tv.TVname}_SRS_gNB_CUPHY_s{carrier.idxSlotInFrame}p{index}"
        _request_artifact(
            "srs_gnb", Path(gen_tv.tvDirName) / f"{name}.h5", result, outputs
        )
        gen_tv.idx += 1
    return srs_uncomp, srs_samples


def _reuse_performance_srs_state(
    Phy: Any,
    srs_pdus: Sequence[Any],
    control: Any,
) -> bool:
    """Skip an RKHS receive when performance beamforming retains its prior SRS."""

    if not (
        int(getattr(control, "performanceSrsStateReuse", 0))
        and int(getattr(control, "enableSrsState", 0))
        and not int(getattr(control, "checkSrsHestErr", 0))
        and int(getattr(control, "nSlotSrsUpdate", 1)) > 1
    ):
        return False
    gen_tv = getattr(control, "genTV", None)
    if gen_tv is not None and int(getattr(gen_tv, "enable", 0)):
        return False
    state_by_rnti = getattr(Phy, "srsState", None)
    if not isinstance(state_by_rnti, dict):
        return False
    states = [state_by_rnti.get(f"rnti_{int(pdu.RNTI)}") for pdu in srs_pdus]
    if any(
        state is None or int(state.slotCnt) >= int(control.nSlotSrsUpdate)
        for state in states
    ):
        return False
    for pdu, state in zip(srs_pdus, states, strict=True):
        pdu.srsOutput = state.srsOutput
        state.slotCnt += 1
    return True


def _snapshot_srs_state_output(output):
    """Detach persistent beamforming state from graph replay buffers."""

    snapshot = copy(output)
    if isinstance(output.Hest, torch.Tensor):
        snapshot.Hest = output.Hest.clone()
        if hasattr(output, "HestPhysical"):
            snapshot.HestPhysical = output.HestPhysical.clone()
    else:
        snapshot.Hest = _import_numpy().asarray(output.Hest).copy()
        if hasattr(output, "HestPhysical"):
            snapshot.HestPhysical = _import_numpy().asarray(output.HestPhysical).copy()
    return snapshot


def _slot_selected(gen_tv, carrier) -> bool:
    slots = getattr(gen_tv, "slotIdx", ())
    if not isinstance(slots, (list, tuple)):
        slots = (slots,)
    return int(carrier.idxSlotInFrame) in tuple(int(value) for value in slots)


def _request_artifact(kind, *arguments, **keywords) -> bool:
    from aerial_lls.runtime.artifact_request import request_artifact

    if not request_artifact(f"runsim.{kind}", *arguments, **keywords):
        raise RuntimeError(
            f"RUNSIM requested {kind} artifact emission without a post-commit collector"
        )
    return True


def _ordered_native_transmitters(Phy, channel, expected, key):
    """Return channel TX products in the typed request's stable PDU order."""

    available = [
        value
        for group in getattr(Phy, "native_ue_transmitters", ())
        for value in getattr(group, channel, ())
    ]
    ordered = []
    for item in expected:
        match = next(
            (index for index, value in enumerate(available) if key(value) == item),
            None,
        )
        if match is None:
            raise RuntimeError(f"RUNSIM {channel.upper()} RX cannot find its native TX")
        ordered.append(available.pop(match))
    return tuple(ordered)


def _attach_native_pucch_outputs(pdu_list, detections) -> None:
    """Project native PUCCH detections onto the historical FAPI object."""

    np = _import_numpy()

    def host(value):
        return (
            value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else value
        )

    for pdu, detection in zip(pdu_list, detections, strict=True):
        _attach_runsim_pucch_detection(np=np, host=host, detection=detection, pdu=pdu)


def _native_prach_payload(detection):
    """Project a native PRACH detection onto the historical FAPI payload."""

    np = _import_numpy()

    def host(value):
        return (
            value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else value
        )

    detected = np.asarray(host(detection.detected_indices), dtype=np.int64)
    if detected.size:
        return struct(
            detIdx=int(detected.size),
            peak_det=np.asarray(host(detection.peak_values)),
            prmbIdx_det=detected,
            delay_samp_det=np.asarray(host(detection.delay_samples)),
            delay_time_det=np.asarray(host(detection.delay_seconds)),
            snr_det=np.asarray(host(detection.snr_db)),
            rssi_det=float(np.asarray(host(detection.rssi_db))),
            antRssi_det=np.asarray(host(detection.antenna_rssi_db)),
            noise_det=float(np.asarray(host(detection.noise_db))),
        )
    return struct(
        detIdx=0,
        peak_det=0,
        prmbIdx_det=-1,
        delay_samp_det=0,
        delay_time_det=0,
        snr_det=100,
        rssi_det=float(np.asarray(host(detection.rssi_db))),
        antRssi_det=np.asarray(host(detection.antenna_rssi_db)),
        noise_det=float(np.asarray(host(detection.noise_db))),
    )


def _native_pusch_rx_data(config, result):
    """Project a native PUSCH result onto the historical FAPI view only."""

    np = _import_numpy()
    config = replace(
        config,
        csi_part2_bit_length=(result.receiver.effective_csi_part2_bit_length),
    )
    trace = result.receiver.trace

    def host(name):
        value = trace[name]
        return (
            value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else value
        )

    noise = np.asarray(host("noise_variance"), dtype=np.float64)
    measurements = receiver_measurements(config, result)
    uci = receiver_uci_output(config, result)
    statuses = uci["statuses"]
    payloads = uci["payloads"]
    assert isinstance(statuses, tuple)
    assert isinstance(payloads, tuple)
    return struct(
        harq_uci_est=payloads[0],
        csi1_uci_est=payloads[1],
        csi2_uci_est=payloads[2],
        harqDetStatus=statuses[0],
        csi1DetStatus=statuses[1],
        csi2DetStatus=statuses[2],
        harqLlrDescrSize=int(trace["harq_llrs"].numel()),
        rsrpdB=measurements["rsrp"].reshape(-1),
        rsrpdB_ehq=measurements["rsrp_ehq"].reshape(-1),
        dmrsRssiReportedDb=measurements["rssi"].reshape(-1),
        dmrsRssiReportedDb_ehq=measurements["rssi_ehq"].reshape(-1),
        noiseVar=noise,
        noiseVardB=measurements["noise"].reshape(-1),
        sinrdB=measurements["sinr"].reshape(-1),
        sinrdB_ehq=measurements["sinr_ehq"].reshape(-1),
        postEqNoiseVardB=measurements["post_noise"].reshape(-1),
        postEqSinrdB=measurements["post_sinr"].reshape(-1),
        cfoEstHz=np.asarray(host("cfo_hz")).reshape(-1, 1),
        toEstMicroSec=np.asarray(host("timing_microseconds")).reshape(-1, 1),
        lowPaprGroupNumber=np.asarray([0]),
        lowPaprSequenceNumber=np.asarray([0]),
        foCompensationBufferOutput=float(
            result.receiver.equalizer.fo_compensation_buffer_output.reshape(-1)[-1]
            .detach()
            .cpu()
        ),
    )


def _update_pusch_rx_state(Mac, SimCtrl, rxDataList, tbErrList):
    """Apply MATLAB's per-slot PUSCH receiver feedback to the MAC config."""

    for idx, (rx_data, tb_err) in enumerate(zip(rxDataList, tbErrList, strict=True)):
        Mac.Config.pusch[idx].foCompensationBuffer = rx_data.foCompensationBufferOutput
        error = (
            int(tb_err.detach().cpu().item())
            if isinstance(tb_err, torch.Tensor)
            else int(tb_err)
        )
        if int(SimCtrl.puschHARQ.EnableAutoHARQ) == 2 and error == 0:
            Mac.Config.pusch[idx].harqProcessID += 1
    return Mac


def _complex_fp16nv(values, fp16AlgoSel):
    np = _import_numpy()
    arr = np.asarray(values)
    return fp16nv(np.real(arr), fp16AlgoSel) + 1j * fp16nv(np.imag(arr), fp16AlgoSel)


def _complex_fp16nv_torch(values, fp16AlgoSel):
    """Torch equivalent of separate real/imaginary ``fp16nv`` quantization."""

    if active_fidelity_mode() == "exact" or fast_parity_option("quantization"):
        # MATLAB's custom fp16nv algorithm has explicit halfway/subnormal
        # behavior that differs by one quantization step from the vectorized
        # Torch formulation for a small set of values.  Keep that exact
        # rounding boundary in the strict TV lane; the performance lane below
        # remains device-native.
        quantized = _complex_fp16nv(values.detach().cpu().numpy(), fp16AlgoSel)
        return torch.as_tensor(
            quantized, dtype=active_dtype_policy().complex, device=values.device
        )
    real = _fp16nv_real_torch(values.real, fp16AlgoSel)
    imag = _fp16nv_real_torch(values.imag, fp16AlgoSel)
    return torch.complex(real, imag).to(active_dtype_policy().complex)


def _fp16nv_real_torch(values, fp16AlgoSel):
    if int(fp16AlgoSel) in (0, 1):
        return values.to(torch.float16).to(active_dtype_policy().real)
    if int(fp16AlgoSel) != 2:
        raise ValueError("fp16AlgoSel is not supported")
    source = values.to(active_dtype_policy().real)
    smallest = 2.0**-24
    largest_subnormal = 2.0**-14 * (1 - 2.0**-10)
    largest = (2 - 2.0**-10) * 2.0**15
    magnitude = source.abs()
    result = source.clone()
    result = torch.where(source > largest, torch.full_like(result, torch.inf), result)
    result = torch.where(source < -largest, torch.full_like(result, -torch.inf), result)
    result = torch.where(magnitude < smallest, torch.zeros_like(result), result)
    subnormal = (magnitude >= smallest) & (magnitude <= largest_subnormal)
    sub_step = 2.0**-24
    result = torch.where(
        subnormal, _round_away_from_zero(source / sub_step) * sub_step, result
    )
    normal = (magnitude > largest_subnormal) & (magnitude <= largest)
    safe = torch.where(normal, magnitude, torch.ones_like(magnitude))
    step = torch.pow(
        torch.tensor(2.0, dtype=source.dtype, device=source.device),
        torch.floor(torch.log2(safe)) - 10,
    )
    result = torch.where(normal, _round_away_from_zero(source / step) * step, result)
    return result


def _round_away_from_zero(values):
    return torch.sign(values) * torch.floor(torch.abs(values) + 0.5)


def _apply_force_rx_controls(rxSamp, rxSamp_noNoise, SimCtrl):
    np = _import_numpy()
    tensor_input = isinstance(rxSamp, torch.Tensor)
    if getattr(SimCtrl, "forceRxZero", 0):
        return rxSamp * 0, rxSamp_noNoise * 0
    forceRxVal = int(getattr(SimCtrl, "forceRxVal", 0))
    if forceRxVal == 1:
        rxSamp = (
            torch.full_like(rxSamp, 65504.0 + 65504.0j)
            if tensor_input
            else (65504.0 + 65504.0j) * np.ones_like(rxSamp, dtype=np.complex128)
        )
    elif forceRxVal == 2:
        rxSamp = (
            torch.full_like(rxSamp, -65504.0 - 65504.0j)
            if tensor_input
            else (-65504.0 - 65504.0j) * np.ones_like(rxSamp, dtype=np.complex128)
        )
    elif forceRxVal == 3:
        shape = tuple(rxSamp.shape)
        count = int(np.prod(shape))
        stream = SimCtrl.matlabRngStream
        signs_real = ((stream.rand(count) >= 0.5).astype(int) * 2 - 1).reshape(
            shape, order="F"
        )
        signs_imag = ((stream.rand(count) >= 0.5).astype(int) * 2 - 1).reshape(
            shape, order="F"
        )
        rxSamp = 65504.0 * signs_real + 1j * 65504.0 * signs_imag
        if tensor_input:
            rxSamp = torch.as_tensor(
                rxSamp, dtype=rxSamp_noNoise.dtype, device=rxSamp_noNoise.device
            )
    elif forceRxVal == 4:
        shape = tuple(rxSamp.shape)
        count = int(np.prod(shape))
        stream = SimCtrl.matlabRngStream
        real = stream.rand(count).reshape(shape, order="F")
        imag = stream.rand(count).reshape(shape, order="F")
        rxSamp = 65504.0 * (real * 2 - 1) + 1j * 65504.0 * (imag * 2 - 1)
        if tensor_input:
            rxSamp = torch.as_tensor(
                rxSamp, dtype=rxSamp_noNoise.dtype, device=rxSamp_noNoise.device
            )
    return rxSamp, rxSamp_noNoise


def _apply_cuphy_bfp_comp_decomp(Xtf, SimCtrl):
    np = _import_numpy()
    if getattr(getattr(SimCtrl, "capSamp", struct()), "enable", 0) != 0:
        return Xtf
    if int(getattr(SimCtrl, "FixedPointforCuphy", 0)) > 0:
        if isinstance(Xtf, torch.Tensor):
            if active_fidelity_mode() == "fast" and not fast_parity_option(
                "quantization"
            ):
                return _oran_fixed_point_roundtrip_torch(
                    Xtf,
                    int(SimCtrl.oranFixedPoint.iqWidth_UL),
                    float(SimCtrl.oranFixedPoint.beta_UL),
                )
            # O-RAN fixed-point emulation is a fronthaul compatibility boundary.
            result = oranFL2FX2FL(
                Xtf.detach().cpu().numpy(),
                int(SimCtrl.oranFixedPoint.iqWidth_UL),
                float(SimCtrl.oranFixedPoint.beta_UL),
            )
            return torch.as_tensor(result, dtype=Xtf.dtype, device=Xtf.device)
        oranFixedPoint = SimCtrl.oranFixedPoint
        iqWidth = int(oranFixedPoint.iqWidth_UL)
        beta = float(oranFixedPoint.beta_UL)
        return oranFL2FX2FL(Xtf, iqWidth, beta)
    if int(getattr(SimCtrl, "BFPforCuphy", 16)) == 16:
        return Xtf
    iq_width_list = np.asarray(
        getattr(getattr(SimCtrl, "oranComp", struct()), "iqWidth", []), dtype=int
    ).reshape(-1)
    matches = np.flatnonzero(iq_width_list == int(SimCtrl.BFPforCuphy))
    if matches.size == 0:
        return Xtf
    idxBFP = int(matches[0])
    oranComp = SimCtrl.oranComp
    iqWidth = int(iq_width_list[idxBFP])
    Ref_c = int(np.asarray(oranComp.Ref_c).reshape(-1)[idxBFP])
    FSOffset = int(np.asarray(oranComp.FSOffset).reshape(-1)[idxBFP])
    Nre_max = int(oranComp.Nre_max)
    max_amp_ul = float(oranComp.max_amp_ul)
    if isinstance(Xtf, torch.Tensor):
        if active_fidelity_mode() == "fast" and not fast_parity_option("quantization"):
            return bfpCompDecomp(
                X_tf=Xtf,
                iqWidth=iqWidth,
                Ref_c=Ref_c,
                FSOffset=FSOffset,
                Nre_max=Nre_max,
                max_amp_ul=max_amp_ul,
                sim_is_uplink=1,
            )
        # Compression/decompression models the terminal fronthaul representation.
        result = bfpCompDecomp(
            X_tf=Xtf.detach().cpu().numpy(),
            iqWidth=iqWidth,
            Ref_c=Ref_c,
            FSOffset=FSOffset,
            Nre_max=Nre_max,
            max_amp_ul=max_amp_ul,
            sim_is_uplink=1,
        )
        return torch.as_tensor(result, dtype=Xtf.dtype, device=Xtf.device)
    return bfpCompDecomp(
        X_tf=Xtf,
        iqWidth=iqWidth,
        Ref_c=Ref_c,
        FSOffset=FSOffset,
        Nre_max=Nre_max,
        max_amp_ul=max_amp_ul,
        sim_is_uplink=1,
    )


def _oran_fixed_point_roundtrip_torch(values, iq_width, beta):
    """Device-native equivalent of FL -> signed fixed point -> FL."""

    limit = 2 ** (int(iq_width) - 1)
    scaled = values * float(beta)
    real = torch.clamp(_round_away_from_zero(scaled.real), -limit, limit - 1)
    imag = torch.clamp(_round_away_from_zero(scaled.imag), -limit, limit - 1)
    return torch.complex(real, imag).to(values.dtype) / float(beta)


def _apply_prach_bfp_comp_decomp(Xtf, SimCtrl):
    """Apply the PRACH-only BFP branch from MATLAB's receiver loop."""
    np = _import_numpy()
    if getattr(getattr(SimCtrl, "capSamp", struct()), "enable", 0) != 0:
        return Xtf
    if int(getattr(SimCtrl, "BFPforCuphy", 16)) == 16:
        return Xtf
    oranComp = SimCtrl.oranComp
    widths = np.asarray(oranComp.iqWidth, dtype=int).reshape(-1)
    matches = np.flatnonzero(widths == int(SimCtrl.BFPforCuphy))
    if not matches.size:
        return Xtf
    index = int(matches[0])
    return bfpCompDecomp(
        X_tf=Xtf,
        iqWidth=int(widths[index]),
        Ref_c=int(np.asarray(oranComp.Ref_c).reshape(-1)[index]),
        FSOffset=int(np.asarray(oranComp.FSOffset).reshape(-1)[index]),
        Nre_max=int(oranComp.Nre_max),
        max_amp_ul=float(oranComp.max_amp_ul),
        sim_is_uplink=1,
    )


def _attach_pusch_fapi_results(
    puschPduList, payloadList, rxDataList, tbErrList, cbErrList, rxSamp, SimCtrl=None
) -> None:
    np = _import_numpy()

    def host(value):
        return (
            value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else value
        )

    for idx, pdu in enumerate(puschPduList):
        _attach_runsim_pusch_fapi_result(
            rxDataList=rxDataList,
            payloadList=payloadList,
            tbErrList=tbErrList,
            cbErrList=cbErrList,
            SimCtrl=SimCtrl,
            rxSamp=rxSamp,
            idx=idx,
            pdu=pdu,
            np=np,
            host=host,
        )


def _is_early_harq(pdu, rxData, SimCtrl=None) -> bool:
    np = _import_numpy()
    alg = getattr(SimCtrl, "alg", struct()) if SimCtrl is not None else struct()
    if not int(getattr(alg, "enableEarlyHarq", 1)):
        return False
    if np.asarray(getattr(rxData, "harq_uci_est", [])).size == 0:
        return False
    dmrs_flags = [int(v) for v in getattr(pdu, "DmrsSymbPos", [])]
    dmrs_zero = [idx for idx, flag in enumerate(dmrs_flags) if flag]
    if not dmrs_zero:
        return False
    max_length = int(getattr(pdu, "maxLength", _dmrs_max_length(dmrs_flags)))
    first_harq_sym_zero = dmrs_zero[0] + max_length
    last_early_harq_sym = int(getattr(alg, "lastEarlyHarqSymZeroIndexed", 3))
    static_dynamic = int(
        getattr(SimCtrl, "enable_static_dynamic_beamforming", 0)
        if SimCtrl is not None
        else 0
    )
    sym_offset = 1 if static_dynamic and max_length == 2 else 0
    number_of_early_harq_symbols = max(
        0, last_early_harq_sym + sym_offset - first_harq_sym_zero + 1
    )
    number_of_early_harq_rm_bits = (
        number_of_early_harq_symbols
        * int(getattr(pdu, "rbSize", 0))
        * 12
        * int(getattr(pdu, "qamModOrder", 0))
        * int(getattr(pdu, "nrOfLayers", 1))
    )
    g_harq = (
        int(rxData.harqLlrDescrSize)
        if hasattr(rxData, "harqLlrDescrSize")
        else np.asarray(getattr(rxData, "harq_LLR_descr", []), dtype=np.float64).size
    )
    return bool(g_harq and g_harq <= number_of_early_harq_rm_bits)


def _last_measurement(rxData, name: str, default: float) -> float:
    np = _import_numpy()
    if not hasattr(rxData, name):
        return float(default)
    values = np.asarray(getattr(rxData, name), dtype=np.float64).reshape(-1, order="F")
    if values.size == 0:
        return float(default)
    return float(values[-1])


def _dmrs_max_length(dmrs_flags) -> int:
    dmrs_zero = [idx for idx, flag in enumerate(dmrs_flags) if int(flag)]
    if len(dmrs_zero) > 1 and dmrs_zero[1] - dmrs_zero[0] == 1:
        return 2
    return 1


def _rsrp_db(rxData, pdu, nl=1) -> float:
    np = _import_numpy()
    H_est = np.asarray(rxData.H_est[0])
    start_sc = (int(getattr(pdu, "BWPStart", 0)) + int(getattr(pdu, "rbStart", 0))) * 12
    n_sc = int(getattr(pdu, "rbSize", H_est.shape[2] // 12)) * 12
    H_alloc = H_est[:, :, start_sc : start_sc + n_sc]
    return float(
        10 * np.log10(max(float(np.mean(np.abs(H_alloc) ** 2)), 1e-20))
        + 10 * np.log10(max(int(nl), 1))
    )


def _rssi_db(rxSamp, pdu):
    dmrs_sym_idx = [
        idx + 1 for idx, flag in enumerate(getattr(pdu, "DmrsSymbPos", [])) if int(flag)
    ]
    meas_start_prb = (
        int(getattr(pdu, "BWPStart", 0)) + int(getattr(pdu, "rbStart", 0)) + 1
    )
    n_meas_prb = int(getattr(pdu, "rbSize", rxSamp.shape[0] // 12))
    max_length = int(getattr(pdu, "maxLength", 1))
    rssi_reported_db, rssi_reported_db_ehq, _rssi_db_full = measureRssi(
        Xtf=rxSamp,
        measStartPrb=meas_start_prb,
        nMeasPrb=n_meas_prb,
        measSymIdxs=dmrs_sym_idx,
        maxLength=max_length,
    )
    return float(rssi_reported_db), float(rssi_reported_db_ehq)


def _cp_lengths(carrier):
    return _uplink_cp_lengths(carrier)


def _import_numpy():
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Install numpy to run gNB receiver FAPI TV generation"
        ) from exc
    return np
