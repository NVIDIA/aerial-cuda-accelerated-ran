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

"""Line-by-line translation seed for ``nr_matlab/UEtransmitter.m``."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import torch

from aerial_lls.common.gold import build_Gold_sequence
from aerial_lls.common.precoding import loadPrecodingMatrix
from aerial_lls.interop.matlab.payload import MatlabRngStream, reset_matlab_global_rng
from aerial_lls.interop.matlab.structure import matlab_first, struct
from aerial_lls.prach.convertPreamble import convertPreamble
from aerial_lls.prach.tables import derive_prach_config, load_prach_tables
from aerial_lls.prach.transmitter import transmit_prach
from aerial_lls.pucch.tables import load_pucch_tables
from aerial_lls.pucch.transmitter import PucchPayload, transmit_pucch
from aerial_lls.pusch.workflow import PuschCasePlan
from aerial_lls.runtime import ExecutionPolicy
from aerial_lls.runtime.numerical_policy import (
    RuntimeConfig,
    active_dtype_policy,
    resolve_device,
)
from aerial_lls.runtime.profiling import profile_start, record_profile_event
from aerial_lls.sim.control.time_index import _update_time_index
from aerial_lls.srs.transmitter import transmit_srs


def _harq_retx_value(value, index):
    """Index a MATLAB scalar or vector re-TX field with a translated index."""

    values = value if isinstance(value, (list, tuple)) else [value]
    return values[index]


def _overlay_native_grid(
    execution_grid: torch.Tensor, native_grid: torch.Tensor
) -> torch.Tensor:
    """Compose a slot-native UE grid into RUNSIM's retained UE topology."""

    if execution_grid.shape[:2] != native_grid.shape[:2]:
        raise ValueError("native UL grid does not match the RUNSIM carrier grid")
    antennas = native_grid.shape[-1]
    if antennas > execution_grid.shape[-1]:
        raise ValueError("native UL grid exceeds the RUNSIM UE antenna topology")
    execution_grid[..., :antennas] = torch.where(
        native_grid != 0,
        native_grid,
        execution_grid[..., :antennas],
    )
    return execution_grid


def UEtransmitter(UE, idxUE=None):
    """Translate the MATLAB UE transmitter wrapper for the first PUSCH slice."""

    return _ue_transmitter_reference(UE, idxUE)


def _ue_transmitter_reference(UE, idxUE=None):
    """Accepted RUNSIM transmitter implementation behind its named boundary."""

    Mac = UE.Mac
    Phy = UE.Phy
    idxUE = UE.idxUE

    FAPIpdu, Mac = UeUlMacSendPduToPhy(Mac, idxUE)
    Phy = UeUlGenFreqDomainSig(Phy, FAPIpdu, idxUE)

    SimCtrl = Mac.Config.SimCtrl
    if SimCtrl.timeDomainSim:
        Phy = UeUlGenTimeDomainSig(Phy)

    UE.Mac = Mac
    UE.FAPIpdu = FAPIpdu
    UE.Phy = Phy
    return UE


def UeUlGenTimeDomainSig(Phy):
    has_prach_compatibility = int(getattr(Phy.tx, "isFirstPrachSlot", 0)) or int(
        getattr(Phy.Config, "preambleBufferValid", 0)
    )
    if not has_prach_compatibility and (
        isinstance(Phy.tx.Xtf, torch.Tensor) or resolve_device().type == "cuda"
    ):
        return _ue_ul_gen_time_domain_sig_torch(Phy)
    return _ue_ul_gen_time_domain_sig_numpy(Phy)


def _ue_ul_gen_time_domain_sig_numpy(Phy):
    """Legacy PRACH-compatible OFDM island with an explicit host boundary."""

    from aerial_lls.runtime.host_boundary import (
        enter_registered_host_numerical_boundary,
    )

    with enter_registered_host_numerical_boundary("reference-runsim-ofdm-fronthaul"):
        return _ue_ul_gen_time_domain_sig_numpy_reference(Phy)


def _ue_ul_gen_time_domain_sig_numpy_reference(Phy):
    """Execute the registered NumPy OFDM compatibility implementation."""

    np = _import_numpy()
    carrier = Phy.Config.carrier
    n_sym_per_slot = int(carrier.N_symb_slot)
    idx_slot = int(carrier.idxSlot)
    n_ant = int(carrier.numTxAnt)
    n_fft = int(carrier.Nfft)
    n_sc = int(carrier.N_sc)
    len_cp0, len_cp1 = _cp_lengths(carrier)
    n_samp_slot = int(
        getattr(
            carrier,
            "N_samp_slot",
            _slot_sample_count(
                carrier=carrier,
                n_fft=n_fft,
                n_sym_per_slot=n_sym_per_slot,
                len_cp0=len_cp0,
                len_cp1=len_cp1,
            ),
        )
    )
    xt = np.zeros((n_samp_slot, n_ant), dtype=np.complex128)
    xtf = _as_numpy(Phy.tx.Xtf).astype(np.complex128, copy=False)
    for idx_ant in range(n_ant):
        parts = []
        for idx_sym in range(n_sym_per_slot):
            idx_sym_one_subframe = idx_slot * n_sym_per_slot + idx_sym + 1
            sym_fd = xtf[:, idx_sym, idx_ant]
            ifft_in = np.zeros((n_fft,), dtype=np.complex128)
            ifft_in[: n_sc // 2] = sym_fd[n_sc // 2 :]
            ifft_in[-n_sc // 2 :] = sym_fd[: n_sc // 2]
            ifft_out = np.fft.ifft(ifft_in, n_fft) * np.sqrt(n_fft)
            len_cp = (
                len_cp0
                if idx_sym_one_subframe in (1, 1 + 7 * 2 ** int(carrier.mu))
                else len_cp1
            )
            parts.append(np.concatenate((ifft_out[-len_cp:], ifft_out)))
        slot_td = np.concatenate(parts)
        xt[:, idx_ant] = slot_td[:n_samp_slot]

    is_first_prach_slot = int(getattr(Phy.tx, "isFirstPrachSlot", 0))
    _add_ue_prach_time_domain_samples(
        Phy=Phy,
        is_first_prach_slot=is_first_prach_slot,
        np=np,
        n_samp_slot=n_samp_slot,
        xt=xt,
        carrier=carrier,
    )

    Phy.tx.Xt = xt
    previous = getattr(Phy.tx, "Xt_frame", [])
    if isinstance(previous, list) and not previous:
        Phy.tx.Xt_frame = xt.copy()
    elif (
        previous.numel()
        if isinstance(previous, torch.Tensor)
        else np.asarray(previous).size
    ) == 0:
        Phy.tx.Xt_frame = xt.copy()
    else:
        Phy.tx.Xt_frame = np.concatenate((np.asarray(_as_numpy(previous)), xt), axis=1)
    return Phy


def _ue_ul_gen_time_domain_sig_torch(Phy):
    """Torch OFDM modulation for the PUSCH time-domain simulation path."""

    np = _import_numpy()
    ofdm_started = profile_start(synchronize_device=True)
    carrier = Phy.Config.carrier
    n_sym_per_slot = int(carrier.N_symb_slot)
    idx_slot = int(carrier.idxSlot)
    n_ant = int(carrier.numTxAnt)
    n_fft = int(carrier.Nfft)
    n_sc = int(carrier.N_sc)
    len_cp0, len_cp1 = _cp_lengths(carrier)
    n_samp_slot = int(
        getattr(
            carrier,
            "N_samp_slot",
            _slot_sample_count(
                carrier=carrier,
                n_fft=n_fft,
                n_sym_per_slot=n_sym_per_slot,
                len_cp0=len_cp0,
                len_cp1=len_cp1,
            ),
        )
    )
    device = (
        Phy.tx.Xtf.device if isinstance(Phy.tx.Xtf, torch.Tensor) else resolve_device()
    )
    dtype = active_dtype_policy().complex
    grid = torch.as_tensor(Phy.tx.Xtf, dtype=dtype, device=device)
    antenna_slots = []
    for antenna in range(n_ant):
        parts = []
        for symbol in range(n_sym_per_slot):
            symbol_in_subframe = idx_slot * n_sym_per_slot + symbol + 1
            frequency = grid[:, symbol, antenna]
            fft_input = torch.zeros(n_fft, dtype=dtype, device=device)
            fft_input[: n_sc // 2] = frequency[n_sc // 2 :]
            fft_input[-n_sc // 2 :] = frequency[: n_sc // 2]
            time = torch.fft.ifft(fft_input, n=n_fft) * math.sqrt(n_fft)
            cp = (
                len_cp0
                if symbol_in_subframe in (1, 1 + 7 * 2 ** int(carrier.mu))
                else len_cp1
            )
            parts.append(torch.cat((time[-cp:], time)))
        antenna_slots.append(torch.cat(parts)[:n_samp_slot])
    samples = torch.stack(antenna_slots, dim=1)

    # PRACH buffering is not part of the PUSCH performance pilot.  Preserve
    # the existing branch contract by falling back before any PRACH mutation.
    if int(getattr(Phy.tx, "isFirstPrachSlot", 0)) or int(
        getattr(Phy.Config, "preambleBufferValid", 0)
    ):
        return _ue_ul_gen_time_domain_sig_numpy(Phy)

    Phy.tx.Xt = samples
    previous = getattr(Phy.tx, "Xt_frame", [])
    if isinstance(previous, list) and not previous:
        Phy.tx.Xt_frame = samples.clone()
    elif isinstance(previous, torch.Tensor) and previous.numel():
        Phy.tx.Xt_frame = torch.cat((previous, samples), dim=1)
    elif np.asarray(previous).size == 0:
        Phy.tx.Xt_frame = samples.clone()
    else:
        Phy.tx.Xt_frame = torch.cat(
            (torch.as_tensor(previous, dtype=dtype, device=device), samples), dim=1
        )
    record_profile_event(
        "pusch.ue_tx.ofdm",
        ofdm_started,
        synchronize_device=True,
        samples=int(samples.shape[0]),
        antennas=int(samples.shape[1]),
    )
    return Phy


def _find_last_pusch_allocation_index(alloc):
    """Find the final one-based PUSCH allocation index used to mark its PDU."""
    lastPuschIdx = 0
    for idxAlloc, thisAlloc in enumerate(alloc, start=1):
        if thisAlloc.type == "pusch":
            lastPuschIdx = idxAlloc
    return lastPuschIdx


def UeUlMacSendPduToPhy(Mac, idxUE):
    del idxUE
    carrier = Mac.Config.carrier
    SimCtrl = Mac.Config.SimCtrl
    if SimCtrl.genTV.forceSlotIdxFlag:
        carrier.idxSlotInFrame = int(matlab_first(SimCtrl.genTV.slotIdx))
    idxSlot = carrier.idxSlot
    idxPdu = 1
    pucchIdx = 1
    puschIdx = 1
    FAPIpdu = []
    alloc = Mac.tx.alloc
    lastPuschIdx = _find_last_pusch_allocation_index(alloc)
    for idxAlloc, thisAlloc in enumerate(alloc, start=1):
        allocType = thisAlloc.type
        if allocType == "prach":
            prach_slot_is_due = _runsim_prach_slot_is_due(Mac, carrier, SimCtrl)
            if prach_slot_is_due:
                (pdu, Mac) = UeUlGenMac2PhyPdu(
                    Mac=Mac, pduType="prach", idx=1, payload=0
                )
                pdu.prachPduIdx = 1
                FAPIpdu.append(pdu)
                idxPdu += 1
        elif allocType == "pucch":
            (pdu, Mac) = UeUlGenMac2PhyPdu(
                Mac=Mac, pduType="pucch", idx=pucchIdx, payload=[]
            )
            pdu.pucchPduIdx = pucchIdx
            pucchIdx += 1
            FAPIpdu.append(pdu)
            idxPdu += 1
        elif allocType == "pusch":
            (pdu, Mac) = UeUlGenMac2PhyPdu(
                Mac=Mac, pduType="pusch", idx=puschIdx, payload=[]
            )
            Mac.tx.alloc[idxAlloc - 1].payload = pdu.payload
            pdu.puschPduIdx = puschIdx
            puschIdx = puschIdx + 1
            pdu.lastPuschPdu = 1 if idxAlloc == lastPuschIdx else 0
            FAPIpdu.append(pdu)
            idxPdu = idxPdu + 1
        elif allocType == "srs":
            srs_slot_is_due = _runsim_srs_slot_is_due(Mac, carrier)
            if srs_slot_is_due:
                (pdu, Mac) = UeUlGenMac2PhyPdu(
                    Mac=Mac, pduType="srs", idx=1, payload=[]
                )
                pdu.srsPduIdx = 1
                FAPIpdu.append(pdu)
                idxPdu += 1
        else:
            raise ValueError("allocType is not supported ...")
    if SimCtrl.enableUlDlCoSim == 0:
        idxSlot = idxSlot + 1
    carrier = updateTimeIndex(carrier, idxSlot, SimCtrl.genTV.forceSlotIdxFlag)
    Mac.Config.carrier = carrier
    return (FAPIpdu, Mac)


def _resolve_pusch_modulation_and_code_rate(pusch, puschTable):
    """Resolve the configured MCS table, modulation order, and unnormalized code rate."""
    mcs = pusch.mcsIndex
    mcsTable = pusch.mcsTable
    if mcsTable == 0:
        mcs_table = puschTable.McsTable1
    elif mcsTable == 1:
        mcs_table = puschTable.McsTable2
    elif mcsTable == 2:
        mcs_table = puschTable.McsTable3
    elif mcsTable == 4:
        mcs_table = puschTable.McsTable5
    elif mcsTable == 5:
        mcs_table = puschTable.McsTable6
    else:
        raise ValueError("mcsTable is not supported")
    if mcs == 100:
        qam = 2
        codeRate = 1024
    elif mcsTable in [1, 4, 5] and mcs > 27 or (mcsTable in [0, 2] and mcs > 28):
        qam = pusch.qamModOrder
        codeRate = pusch.targetCodeRate / 10
    else:
        if pusch.pi2BPSK and (
            mcsTable == 4 and mcs <= 1 or (mcsTable == 5 and mcs <= 5)
        ):
            factor = 2
        else:
            factor = 1
        (qam_table, code_rate_table) = mcs_table[mcs]
        qam = qam_table / factor
        codeRate = code_rate_table * factor
    return (mcs, mcsTable, qam, codeRate)


def _populate_pusch_dmrs_port_bitmap(pusch, pdu) -> None:
    """Expand the configured layer ports and write their reversed PDU bitmap."""
    dmrsPorts = [0] * 16
    try:
        portIdx = list(pusch.portIdx)
    except TypeError:
        portIdx = [int(pusch.portIdx)]
    nL = pdu.nrOfLayers
    if len(portIdx) > nL:
        portIdx = portIdx[:nL]
    elif len(portIdx) < nL:
        portIdx = portIdx + list(
            range(portIdx[-1] + 1, portIdx[-1] + 1 + (nL - len(portIdx)))
        )
    for port in portIdx:
        dmrsPorts[port] = 1
    pdu.dmrsPorts = list(reversed(dmrsPorts))


def _populate_pusch_transport_payload(
    SimCtrl, pusch, isDataPresent, pdu, idxSlotInFrame
):
    """Generate or reuse the transport payload and retain the resulting MATLAB RNG stream."""
    rng_stream = _current_matlab_rng_stream(SimCtrl, pusch.seed)
    if not isDataPresent:
        pdu.payload = []
        pdu.TBSize = 0
    elif pusch.seed > 0 or len(pusch.payload) == 0:
        if (
            SimCtrl.genTV.enable
            and SimCtrl.enable_freeze_tx == 0
            and (SimCtrl.enable_freeze_tx_and_channel == 0)
        ):
            rng_stream = _reset_matlab_rng_stream(SimCtrl, pusch.seed)
        pdu.payload = rng_stream.payload_bits(pdu.TBSize * 8).astype(int).tolist()
        if SimCtrl.puschHARQ.EnableAutoHARQ:
            rng_stream = _reset_matlab_rng_stream(SimCtrl, pusch.seed + idxSlotInFrame)
    elif len(pusch.payload) == pdu.TBSize * 8:
        pdu.payload = pusch.payload
    else:
        raise ValueError("pusch payload size mismatch ...")
    return rng_stream


def _populate_pusch_uci_pdu(pdu, pusch, SimCtrl, isDataPresent, rng_stream) -> None:
    """Set CSI lengths, scaling, and UCI payloads using the current MATLAB stream."""
    pdu.harqAckBitLength = pusch.harqAckBitLength
    pdu.csiPart1BitLength = pusch.csiPart1BitLength
    enable_multi_csi2 = bool(getattr(SimCtrl, "enable_multi_csiP2_fapiv3", 0))
    if enable_multi_csi2:
        csiP2exist = int(getattr(pusch, "flagCsiPart2", 0)) > 0
        pdu.flagCsiPart2 = pusch.flagCsiPart2
        pdu.nCsi2Reports = pusch.nCsi2Reports if csiP2exist else 0
    else:
        csiP2exist = pusch.pduBitmap & 2**5
    if csiP2exist:
        pdu.csiPart2BitLength = (
            _multi_csi2_payload_lengths(pusch, SimCtrl)
            if enable_multi_csi2
            else csiP2PayloadSizeCalc(pusch.rank)
        )
    else:
        pdu.csiPart2BitLength = 0
    if int(getattr(SimCtrl, "forceCsiPart2Length", 0)):
        pdu.csiPart2BitLength = int(SimCtrl.forceCsiPart2Length)
    pdu.alphaScaling = pusch.alphaScaling
    pdu.betaOffsetHarqAck = pusch.betaOffsetHarqAck
    pdu.betaOffsetCsi1 = pusch.betaOffsetCsi1
    pdu.betaOffsetCsi2 = pusch.betaOffsetCsi2
    (pdu.harqPayload, pdu.csiPart1Payload, pdu.csiPart2Payload) = (
        _uci_payloads_from_matlab_stream(
            pusch=pusch,
            pdu=pdu,
            isDataPresent=isDataPresent,
            csiP2exist=csiP2exist,
            rng_stream=rng_stream,
            enable_multi_csi2=enable_multi_csi2,
            SimCtrl=SimCtrl,
        )
    )


def _generate_pusch_harq_payload(isDataPresent, pdu, csiP2exist, pusch, rng_stream, np):
    """Generate HARQ bits with the existing no-data CSI-only payload convention."""
    if not isDataPresent and pdu.csiPart1BitLength > 0 and (not csiP2exist):
        if pusch.harqAckBitLength == 0:
            harqPayload = np.asarray([0, 0], dtype=np.uint8)
        elif pusch.harqAckBitLength == 1:
            harqPayload = np.asarray(
                [int(rng_stream.payload_bits(1)[0]), 0], dtype=np.uint8
            )
        else:
            harqPayload = rng_stream.payload_bits(pdu.harqAckBitLength)
    else:
        harqPayload = _explicit_or_stream_bits(
            pusch.harqPayload, pdu.harqAckBitLength, rng_stream
        )
    return harqPayload


def _place_pusch_csi1_report_parameters(SimCtrl, pdu, pusch, csiPart1Payload) -> None:
    """Write each configured multi-report parameter into its CSI part-one bit slice."""
    width = int(SimCtrl.MAX_NUM_CSI1_PRM)
    for report_idx in range(int(pdu.nCsi2Reports)):
        for prm_idx in range(int(pusch.calcCsi2Size_nPart1Prms[report_idx])):
            linear_idx = width * report_idx + prm_idx
            prm_size = int(pusch.calcCsi2Size_prmSizes[linear_idx])
            prm_offset = int(pusch.calcCsi2Size_prmOffsets[linear_idx])
            prm_value = int(pusch.calcCsi2Size_prmValues[linear_idx])
            prm_bits = f"{prm_value:0{prm_size}b}"
            for bit_idx, bit in enumerate(prm_bits):
                csiPart1Payload[prm_offset + bit_idx] = int(bit)


def _populate_pucch_long_format_payloads(pucch, pdu, mode) -> None:
    """Populate format-two/three payloads and place the configured reversed rank bits."""
    pdu.maxCodeRate = pucch.maxCodeRate
    pdu.BitLenCsiPart1 = pucch.BitLenCsiPart1
    pdu.UciP1ToP2Crpd = struct(numPart2s=pucch.UciP1ToP2Crpd.numPart2s)
    pdu.BitLenCsiPart2 = (
        csiP2PayloadSizeCalc(pucch.rank) if pdu.UciP1ToP2Crpd.numPart2s > 0 else 0
    )
    len_seq1 = int(pdu.BitLenHarq + pdu.BitLenSr + pdu.BitLenCsiPart1)
    pdu.payloadSeq1 = _pucch_bits(len_seq1, bool(pdu.DTX), mode)
    if pdu.BitLenCsiPart1 > 0 and pdu.UciP1ToP2Crpd.numPart2s > 0 and (not pdu.DTX):
        (offset, size) = (int(pucch.rankBitOffset), int(pucch.rankBitSize))
        if offset < int(pdu.BitLenHarq + pdu.BitLenSr) or offset + size > len_seq1:
            raise ValueError("rank bits must be within CSI-P1 payload")
        # MATLAB flips dec2bin before placing rank bits.
        rank_bits = list(reversed([int(x) for x in f"{int(pucch.rank):0{size}b}"]))
        pdu.payloadSeq1[offset : offset + size] = rank_bits
    pdu.payloadSeq2 = _pucch_bits(int(pdu.BitLenCsiPart2), bool(pdu.DTX), "random")


def UeUlGenMac2PhyPdu(Mac, pduType, idx, payload):
    carrier = Mac.Config.carrier
    SimCtrl = Mac.Config.SimCtrl
    if SimCtrl.genTV.forceSlotIdxFlag:
        carrier.idxSlotInFrame = int(matlab_first(SimCtrl.genTV.slotIdx))
    table = Mac.Config.table
    idxSlotInFrame = carrier.idxSlotInFrame

    if pduType == "prach":
        prach = Mac.Config.prach[idx - 1]
        return struct(
            type="prach",
            physCellID=carrier.N_ID_CELL,
            NumPrachOcas=prach.N_t_RA_slot,
            prachFormat=prach.preambleFormat,
            numRa=prach.msg1_FDM,
            prachStartSymbol=prach.startingSym,
            numCs=prach.N_CS,
            prmbIdx=prach.prmbIdx,
            configurationIndex=prach.configurationIndex,
            restrictedSet=prach.restrictedSet,
            rootSequenceIndex=prach.rootSequenceIndex,
        ), Mac
    if pduType == "pucch":
        return _ue_pucch_pdu(Mac.Config.pucch[idx - 1], carrier, SimCtrl), Mac
    if pduType == "srs":
        return _ue_srs_pdu(Mac.Config.srs[idx - 1]), Mac
    if pduType != "pusch":
        return struct(), Mac

    pusch = Mac.Config.pusch[idx - 1]
    pdu = struct()
    pdu.type = "pusch"
    pdu.pduBitmap = pusch.pduBitmap
    pdu.RNTI = pusch.RNTI
    pdu.pduIndex = 0
    pdu.BWPSize = pusch.BWPSize
    pdu.BWPStart = pusch.BWPStart
    pdu.SubcarrierSpacing = carrier.mu
    pdu.CyclicPrefix = carrier.CpType
    pdu.NrOfCodewords = pusch.NrOfCodewords

    puschTable = table
    mcs, mcsTable, qam, codeRate = _resolve_pusch_modulation_and_code_rate(
        pusch, puschTable
    )

    pdu.targetCodeRate = codeRate * 10
    codeRate = codeRate / 1024
    pdu.qamModOrder = int(qam)
    pdu.mcsIndex = mcs
    pdu.mcsTable = mcsTable
    pdu.TransformPrecoding = pusch.TransformPrecoding
    effective_rbSize = pusch.rbSize
    retx_idx = idxSlotInFrame - 1
    if SimCtrl.puschHARQ.EnableAutoHARQ and retx_idx >= 0 and "mcsIndex_retx" in pusch:
        pdu.mcsIndex = _harq_retx_value(pusch.mcsIndex_retx, retx_idx)
        pdu.qamModOrder = _harq_retx_value(pusch.qamModOrder_retx, retx_idx)
        pdu.targetCodeRate = _harq_retx_value(pusch.targetCodeRate_retx, retx_idx)
        effective_rbSize = _harq_retx_value(pusch.rbSize_retx, retx_idx)
        qam = pdu.qamModOrder
        codeRate = (pdu.targetCodeRate / 10) / 1024

    DmrsSymbPos = pusch.DmrsSymbPos
    nDmrsSymb = sum(
        DmrsSymbPos[pusch.StartSymbolIndex : pusch.StartSymbolIndex + pusch.NrOfSymbols]
    )
    isDataPresent = pdu.pduBitmap & 1
    if pusch.numDmrsCdmGrpsNoData == 1 and isDataPresent:
        nDmrsSymb = nDmrsSymb / 2
    nDataSymb = pusch.NrOfSymbols - nDmrsSymb
    Ninfo = (
        effective_rbSize * min(156, 12 * nDataSymb) * pusch.nrOfLayers * codeRate * qam
    )
    TBS = _compute_tbs(Ninfo, codeRate, puschTable.TBS_table)
    pdu.TBSize = math.ceil(TBS / 8)
    if (mcsTable in [1, 4, 5] and mcs > 27) or (mcsTable in [0, 2] and mcs > 28):
        pdu.TBSize = pusch.TBSize
    if SimCtrl.puschHARQ.EnableAutoHARQ and retx_idx >= 0 and "TBSize_retx" in pusch:
        pdu.TBSize = _harq_retx_value(pusch.TBSize_retx, retx_idx)

    pdu.dataScramblingId = pusch.dataScramblingId
    pdu.nrOfLayers = pusch.nrOfLayers
    pdu.DmrsSymbPos = pusch.DmrsSymbPos
    pdu.DmrsMappingType = pusch.DmrsMappingType
    pdu.dmrsConfigType = pusch.dmrsConfigType
    pdu.DmrsScramblingId = pusch.DmrsScramblingId
    pdu.puschIdentity = pusch.puschIdentity
    pdu.groupOrSequenceHopping = pusch.groupOrSequenceHopping
    pdu.SCID = pusch.SCID
    pdu.numDmrsCdmGrpsNoData = pusch.numDmrsCdmGrpsNoData

    _populate_pusch_dmrs_port_bitmap(pusch, pdu)

    pdu.resourceAlloc = pusch.resourceAlloc
    pdu.rbStart = pusch.rbStart
    pdu.rbSize = effective_rbSize
    pdu.VRBtoPRBMapping = pusch.VRBtoPRBMapping
    pdu.FrequencyHopping = pusch.FrequencyHopping
    pdu.txDirectCurrentLocation = pusch.txDirectCurrentLocation
    pdu.uplinkFrequencyShift7p5khz = pusch.uplinkFrequencyShift7p5khz
    pdu.StartSymbolIndex = pusch.StartSymbolIndex
    pdu.NrOfSymbols = pusch.NrOfSymbols
    pdu.enablePrcdBf, pdu.PM_W = loadPrecodingMatrix(pusch.prcdBf, puschTable)
    pdu.rvIndex = pusch.rvIndex
    pdu.harqProcessID = pusch.harqProcessID
    pdu.newDataIndicator = pusch.newDataIndicator
    pdu.numCb = 0
    pdu.cbPresentAndPosition = 0
    pdu.idxUE = pusch.idxUE
    pdu.idxUeg = pusch.idxUeg
    pdu.I_LBRM = pusch.I_LBRM
    pdu.maxLayers = pusch.maxLayers
    pdu.maxQm = 8 if mcsTable == 1 else 6
    pdu.n_PRB_LBRM = pusch.n_PRB_LBRM

    rng_stream = _populate_pusch_transport_payload(
        SimCtrl=SimCtrl,
        pusch=pusch,
        isDataPresent=isDataPresent,
        pdu=pdu,
        idxSlotInFrame=idxSlotInFrame,
    )

    harqState = Mac.Config.pusch[idx - 1].harqState
    harqKey = f"hpid_{pdu.harqProcessID}_rnti_{pdu.RNTI}"
    if pdu.newDataIndicator == 0:
        pdu.payload = harqState[harqKey]
    else:
        harqState[harqKey] = pdu.payload
    Mac.Config.pusch[idx - 1].harqState = harqState

    _populate_pusch_uci_pdu(
        pdu=pdu,
        pusch=pusch,
        SimCtrl=SimCtrl,
        isDataPresent=isDataPresent,
        rng_stream=rng_stream,
    )
    return pdu, Mac


def _current_matlab_rng_stream(SimCtrl, seed):
    if hasattr(SimCtrl, "matlabRngStream"):
        return SimCtrl.matlabRngStream
    return MatlabRngStream(seed, generator="threefry")


def _reset_matlab_rng_stream(SimCtrl, seed):
    # MATLAB explicitly uses ``rng(seed, 'threefry')`` here.  Keep the
    # orchestration-level stream and SimCtrl's handle identical so a following
    # runSim_multiSlot starts at the actual post-simulation state.
    SimCtrl.matlabRngStream = reset_matlab_global_rng(seed, generator="threefry")
    return SimCtrl.matlabRngStream


def _uci_payloads_from_matlab_stream(
    pusch,
    pdu,
    isDataPresent,
    csiP2exist,
    rng_stream,
    enable_multi_csi2=False,
    SimCtrl=None,
):
    np = _import_numpy()

    harqPayload = _generate_pusch_harq_payload(
        isDataPresent=isDataPresent,
        pdu=pdu,
        csiP2exist=csiP2exist,
        pusch=pusch,
        rng_stream=rng_stream,
        np=np,
    )

    if pdu.csiPart1BitLength > 0 and len(pusch.csiPart1Payload) == 0:
        csiPart1Payload = rng_stream.payload_bits(pdu.csiPart1BitLength)
        if csiP2exist:
            if enable_multi_csi2:
                _place_pusch_csi1_report_parameters(
                    SimCtrl=SimCtrl,
                    pdu=pdu,
                    pusch=pusch,
                    csiPart1Payload=csiPart1Payload,
                )
            else:
                _place_pusch_csi1_rank_bits(pusch, pdu, csiPart1Payload)
    else:
        csiPart1Payload = np.asarray(pusch.csiPart1Payload, dtype=np.uint8).reshape(-1)

    if csiP2exist and len(pusch.csiPart2Payload) == 0:
        n_csi2_bits = (
            int(np.sum(pdu.csiPart2BitLength))
            if enable_multi_csi2
            else int(pdu.csiPart2BitLength)
        )
        csiPart2Payload = rng_stream.payload_bits(n_csi2_bits)
    else:
        csiPart2Payload = np.asarray(pusch.csiPart2Payload, dtype=np.uint8).reshape(-1)

    return harqPayload.tolist(), csiPart1Payload.tolist(), csiPart2Payload.tolist()


def _multi_csi2_payload_lengths(pusch, SimCtrl):
    width = int(SimCtrl.MAX_NUM_CSI1_PRM)
    lengths = []
    for report_idx in range(int(pusch.nCsi2Reports)):
        aggregated_bits = ""
        for prm_idx in range(int(pusch.calcCsi2Size_nPart1Prms[report_idx])):
            linear_idx = width * report_idx + prm_idx
            prm_size = int(pusch.calcCsi2Size_prmSizes[linear_idx])
            prm_value = int(pusch.calcCsi2Size_prmValues[linear_idx])
            aggregated_bits += f"{prm_value:0{prm_size}b}"
        aggregated_value = int(aggregated_bits, 2) if aggregated_bits else 0
        map_idx = int(pusch.calcCsi2Size_csi2MapIdx[report_idx])
        buffer_idx = int(SimCtrl.csi2Maps_bufferStartIdxs[map_idx]) + aggregated_value
        lengths.append(int(SimCtrl.csi2Maps_buffer[buffer_idx]))
    return lengths


def _explicit_or_stream_bits(payload, n_bits, rng_stream):
    np = _import_numpy()
    if len(payload) != 0:
        return np.asarray(payload, dtype=np.uint8).reshape(-1)
    return rng_stream.payload_bits(n_bits)


def csiP2PayloadSizeCalc(rank):
    rank = int(rank)
    if rank in (1, 2):
        return 5
    if rank in (3, 4):
        return 4
    raise ValueError("Invalid value of rank")


def _prepare_runsim_pusch_payload(
    native_uplink, native_pusch_index, pdu, device, idxUE
):
    """Prepare the indexed UE PUSCH plan and its transport payload tensor."""
    if native_uplink is None or not native_uplink.mixed.pusch:
        raise RuntimeError("RUNSIM PUSCH is missing its typed native request")
    configs = tuple(
        (item for item in native_uplink.mixed.pusch if item.ue_index == int(idxUE))
    )
    config = configs[native_pusch_index]
    plan = PuschCasePlan(config, _native_execution_policy())
    plan.prepare()
    payload = torch.as_tensor(
        getattr(pdu, "payload", []), dtype=torch.uint8, device=device
    ).reshape(-1)
    return (config, plan, payload)


def _request_runsim_pusch_ue_artifact(
    SimCtrl, carrier, pdu, config, transmitted
) -> None:
    """Request the selected PUSCH UE TV and advance its artifact index."""
    if _write_ue_tv(SimCtrl, carrier):
        _request_artifact(
            "pusch_ue",
            Path(SimCtrl.genTV.tvDirName)
            / f"{SimCtrl.genTV.TVname}_PUSCH_UE_CUPHY_s{carrier.idxSlotInFrame}p{pdu.puschPduIdx - 1}.h5",
            config,
            transmitted.payload,
            transmitted.transmit,
        )
        SimCtrl.genTV.idx += 1


def _generate_runsim_prach_frequency_grid(
    idxUE, native_uplink, native_prach_index, device
):
    """Resolve the scheduled PRACH occasion and generate its native frequency grid."""
    if native_uplink is None or native_uplink.mixed.prach is None:
        raise RuntimeError("RUNSIM PRACH is missing its typed native request")
    config = native_uplink.mixed.prach
    occasions = tuple(
        (
            occasion
            for occasion in config.scheduled_occasions
            if int(idxUE) in occasion.ue_indices
        )
    )
    occasion = occasions[native_prach_index]
    tables = load_prach_tables()
    derived = derive_prach_config(occasion, config.carrier, tables)
    (transmitted, _local) = transmit_prach(
        occasion=occasion,
        derived=derived,
        tables=tables,
        carrier=config.carrier,
        ue_index=int(idxUE),
        occasion_index=native_prach_index,
        slot_count=1,
        device=device,
        dtype=active_dtype_policy().complex,
    )
    generated = transmitted.frequency_grid
    return (derived, transmitted, generated)


def _request_runsim_prach_ue_artifact(
    SimCtrl, carrier, pdu, derived, transmitted
) -> None:
    """Request the selected PRACH UE TV and advance its artifact index."""
    if _write_ue_tv(SimCtrl, carrier):
        _request_artifact(
            "prach_ue",
            Path(SimCtrl.genTV.tvDirName)
            / f"{SimCtrl.genTV.TVname}_PRACH_UE_CUPHY_s{carrier.idxSlotInFrame}p{pdu.prachPduIdx - 1}.h5",
            derived,
            transmitted,
        )
        SimCtrl.genTV.idx += 1


def _generate_runsim_pucch_frequency_grid(
    native_uplink, native_pucch_index, pdu, device, Xtf, idxUE
):
    """Generate the indexed PUCCH payload on the retained RUNSIM antenna topology."""
    if native_uplink is None or native_uplink.mixed.pucch is None:
        raise RuntimeError("RUNSIM PUCCH is missing its typed native request")
    config = native_uplink.mixed.pucch
    pdus = tuple((item for item in config.pdus if item.ue_index == int(idxUE)))
    pdu_config = pdus[native_pucch_index]
    payload = PucchPayload(
        torch.as_tensor(
            getattr(pdu, "payloadSeq1", getattr(pdu, "payload", [])),
            dtype=torch.uint8,
            device=device,
        ).reshape(-1),
        torch.as_tensor(
            getattr(pdu, "payloadSeq2", []), dtype=torch.uint8, device=device
        ).reshape(-1),
    )
    # Retain the session antenna topology while preserving the slot config for artifacts.
    transmitted = transmit_pucch(
        pdu=pdu_config,
        carrier=replace(config.carrier, ue_antennas=Xtf.shape[-1]),
        tables=load_pucch_tables(),
        payload=payload,
        slot_index=config.slot_index,
        device=device,
        dtype=active_dtype_policy().complex,
        output_grid=Xtf,
    )
    return (config, transmitted)


def _request_runsim_pucch_ue_artifact(
    SimCtrl, carrier, pdu, config, transmitted
) -> None:
    """Request the selected PUCCH UE TV and advance its artifact index."""
    if _write_ue_tv(SimCtrl, carrier):
        _request_artifact(
            "pucch_ue",
            Path(SimCtrl.genTV.tvDirName)
            / f"{SimCtrl.genTV.TVname}_PUCCH_UE_CUPHY_s{carrier.idxSlotInFrame}p{pdu.pucchPduIdx - 1}.h5",
            config,
            transmitted,
        )
        SimCtrl.genTV.idx += 1


def _generate_runsim_srs_frequency_grid(native_uplink, native_srs_index, device, idxUE):
    """Generate the indexed UE SRS PDU on its configured carrier grid."""
    if native_uplink is None or native_uplink.mixed.srs is None:
        raise RuntimeError("RUNSIM SRS is missing its typed native request")
    config = native_uplink.mixed.srs
    pdus = tuple(
        (item for item in config.pdus[: config.ue_count] if item.ue_index == int(idxUE))
    )
    pdu_config = pdus[native_srs_index]
    transmitted = transmit_srs(
        pdu_config,
        config.carrier,
        slot_index=config.slot_index,
        device=device,
        dtype=active_dtype_policy().complex,
    )
    return (config, pdu_config, transmitted)


def _request_runsim_srs_ue_artifact(
    idxUE, SimCtrl, carrier, pdu, config, transmitted, pdu_config
) -> None:
    """Request the selected SRS UE TV and advance its artifact index."""
    if _write_ue_tv(SimCtrl, carrier):
        _request_artifact(
            "srs_ue",
            Path(SimCtrl.genTV.tvDirName)
            / f"{SimCtrl.genTV.TVname}_SRS_UE{idxUE}_CUPHY_s{carrier.idxSlotInFrame}p{pdu.srsPduIdx - 1}.h5",
            config,
            transmitted,
            config.pdus.index(pdu_config),
        )
        SimCtrl.genTV.idx += 1


def _add_ue_prach_time_domain_samples(
    Phy, is_first_prach_slot, np, n_samp_slot, xt, carrier
) -> None:
    """Overlay the first PRACH preamble or consume its retained samples for this slot."""
    if not is_first_prach_slot:
        if int(getattr(Phy.Config, "preambleBufferValid", 0)):
            buffer = np.asarray(
                getattr(Phy.tx, "preambleBuffer", []), dtype=np.complex128
            ).reshape(-1)
            count = min(n_samp_slot, buffer.size)
            xt[:count, 0] += buffer[:count]
            if count == buffer.size:
                Phy.Config.preambleBufferValid = 0
                Phy.tx.preambleBuffer = np.empty(0, dtype=np.complex128)
            else:
                Phy.tx.preambleBuffer = buffer[count:]
    else:
        prach = Phy.Config.prach
        # PRACH interpolation remains the named MATLAB-compatible NumPy host island.
        prach.y_uv = np.asarray(
            _as_numpy(Phy.tx.Xtf_prach[: int(prach.L_RA), 0]), dtype=np.complex128
        )
        prach = convertPreamble(prach, carrier, "UE")
        samples = np.asarray(prach.preambleSamp, dtype=np.complex128).reshape(-1)
        start = int(prach.preambleSampStart)
        count = min(samples.size, n_samp_slot - start)
        xt[start : start + count, 0] += samples[:count]
        if count < samples.size:
            Phy.Config.preambleBufferValid = 1
            Phy.tx.preambleBuffer = samples[count:]
        Phy.Config.prach = prach


def _runsim_prach_slot_is_due(Mac, carrier, SimCtrl):
    """Resolve the existing frame, subframe, and slot PRACH scheduling predicates."""
    prach = Mac.Config.prach[0]
    is_ra_frame = int(carrier.idxFrame) % int(prach.SFN_x) == int(prach.SFN_y)
    is_ra_subframe = int(carrier.idxSubframe) in _int_list(prach.subframeNum)
    is_ra_slot = int(carrier.idxSlot) in _int_list(prach.n_slot_RA_sel)
    return (
        (is_ra_frame and is_ra_subframe or prach.allSubframes)
        and is_ra_slot
        or SimCtrl.genTV.forceSlotIdxFlag
    )


def _runsim_srs_slot_is_due(Mac, carrier):
    """Resolve the configured SRS scheduling period for the retained carrier time."""
    srs = Mac.Config.srs[0]
    slot_number = int(carrier.N_slot_frame_mu) * int(carrier.idxFrame) + int(
        carrier.idxSlotInFrame
    ) % int(carrier.N_slot_frame_mu)
    is_srs_slot = (slot_number - int(srs.Toffset)) % int(srs.Tsrs) == 0
    return int(srs.resourceType) > 0 and is_srs_slot or int(srs.resourceType) == 0


def _allocate_ue_uplink_frequency_grids(FAPIpdu, Phy, Nsubcarrier, NsymPerSlot, Nant):
    """Allocate the native uplink and PRACH grids for this slot on the active device."""
    np = _import_numpy()
    device = resolve_device()
    tensor_grid_channels = {"pusch", "pucch", "srs"}
    use_tensor_grid = any(
        (getattr(pdu, "type", None) in tensor_grid_channels for pdu in FAPIpdu)
    )
    if use_tensor_grid:
        Xtf = torch.zeros(
            (Nsubcarrier, NsymPerSlot, Nant),
            dtype=active_dtype_policy().complex,
            device=device,
        )
    else:
        Xtf = np.zeros((Nsubcarrier, NsymPerSlot, Nant), dtype=np.complex128)
    has_prach = any((getattr(pdu, "type", None) == "prach" for pdu in FAPIpdu))
    Xtf_prach = (
        torch.zeros(
            (_prach_grid_length(getattr(Phy.Config, "prach", None)), Nant),
            dtype=active_dtype_policy().complex,
            device=device,
        )
        if has_prach
        else np.zeros(
            (_prach_grid_length(getattr(Phy.Config, "prach", None)), Nant),
            dtype=np.complex128,
        )
    )
    return (Xtf, Xtf_prach, device)


def _place_pusch_csi1_rank_bits(pusch, pdu, csiPart1Payload) -> None:
    """Validate and write the legacy rank value into its CSI part-one payload slice."""
    if pusch.rankBitOffset + pusch.rankBitSize > pdu.csiPart1BitLength:
        raise ValueError("Error! Cannot place rank within CSI-P1 payload")
    rankBits = f"{int(pusch.rank) - 1:0{int(pusch.rankBitSize)}b}"
    for i, bit in enumerate(rankBits):
        csiPart1Payload[int(pusch.rankBitOffset) + i] = int(bit)


def UeUlGenFreqDomainSig(Phy, FAPIpdu, idxUE):
    carrier = Phy.Config.carrier
    SimCtrl = Phy.Config.SimCtrl
    if SimCtrl.genTV.forceSlotIdxFlag:
        carrier.idxSlotInFrame = int(matlab_first(SimCtrl.genTV.slotIdx))

    NsymPerSlot = carrier.N_symb_slot
    idxSubframe = carrier.idxSubframe
    idxSlot = carrier.idxSlot
    Nsubcarrier = carrier.N_grid_size_mu * 12
    Nant = carrier.numTxAnt
    table = Phy.Config.table
    table.SimCtrl = SimCtrl

    Xtf, Xtf_prach, device = _allocate_ue_uplink_frequency_grids(
        FAPIpdu=FAPIpdu,
        Phy=Phy,
        Nsubcarrier=Nsubcarrier,
        NsymPerSlot=NsymPerSlot,
        Nant=Nant,
    )

    if idxSubframe == 0 and idxSlot == 0:
        Phy.tx.Xtf_frame = []
        Phy.tx.Xtf_prach_frame = []

    Phy.tx.isFirstPrachSlot = 0
    puschPduList = []
    native_uplink = getattr(Phy, "native_uplink", None)
    native_pucch_index = 0
    native_prach_index = 0
    native_srs_index = 0
    native_pusch_index = 0
    native_transmitters = struct(prach=[], pucch=[], pusch=[], srs=[])

    for pdu in FAPIpdu:
        if pdu.type == "pusch":
            puschPduList.append(pdu)
            config, plan, payload = _prepare_runsim_pusch_payload(
                native_uplink=native_uplink,
                native_pusch_index=native_pusch_index,
                pdu=pdu,
                device=device,
                idxUE=idxUE,
            )

            def optional_bits(name):
                value = torch.as_tensor(
                    getattr(pdu, name, []),
                    dtype=torch.uint8,
                    device=device,
                ).reshape(-1)
                return value if value.numel() else None

            transmitted = plan.transmit_payload(
                payload,
                harq_payload=optional_bits("harqPayload"),
                csi1_payload=optional_bits("csiPart1Payload"),
                csi2_payload=optional_bits("csiPart2Payload"),
            )
            Xtf = _overlay_native_grid(Xtf, transmitted.transmit.resource_grid)
            native_transmitters.pusch.append(
                struct(
                    config=config,
                    plan=plan,
                    transmitted=transmitted,
                    legacy_pdu=pdu,
                )
            )
            existing_truth = getattr(Phy.Gtruth, "pusch", [])
            Phy.Gtruth.pusch = list(existing_truth) + [transmitted.transmit.trace]
            _request_runsim_pusch_ue_artifact(
                SimCtrl=SimCtrl,
                carrier=carrier,
                pdu=pdu,
                config=config,
                transmitted=transmitted,
            )
            native_pusch_index += 1
            Phy.Config.pusch.pduList = puschPduList
        elif pdu.type == "prach":
            derived, transmitted, generated = _generate_runsim_prach_frequency_grid(
                idxUE=idxUE,
                native_uplink=native_uplink,
                native_prach_index=native_prach_index,
                device=device,
            )
            Xtf_prach[: generated.shape[0], : generated.shape[1]] = generated
            native_transmitters.prach.append(transmitted)
            _request_runsim_prach_ue_artifact(
                SimCtrl=SimCtrl,
                carrier=carrier,
                pdu=pdu,
                derived=derived,
                transmitted=transmitted,
            )
            native_prach_index += 1
            Phy.Config.prach.pdu = pdu
            Phy.tx.isFirstPrachSlot = 1
        elif pdu.type == "pucch":
            config, transmitted = _generate_runsim_pucch_frequency_grid(
                native_uplink=native_uplink,
                native_pucch_index=native_pucch_index,
                pdu=pdu,
                device=device,
                Xtf=Xtf,
                idxUE=idxUE,
            )
            Xtf = transmitted.grid
            native_transmitters.pucch.append(transmitted)
            _request_runsim_pucch_ue_artifact(
                SimCtrl=SimCtrl,
                carrier=carrier,
                pdu=pdu,
                config=config,
                transmitted=transmitted,
            )
            native_pucch_index += 1
            Phy.Config.pucch.pdu = pdu
        elif pdu.type == "srs":
            config, pdu_config, transmitted = _generate_runsim_srs_frequency_grid(
                native_uplink=native_uplink,
                native_srs_index=native_srs_index,
                device=device,
                idxUE=idxUE,
            )
            Xtf = _overlay_native_grid(Xtf, transmitted.grid)
            native_transmitters.srs.append(transmitted)
            _request_runsim_srs_ue_artifact(
                idxUE=idxUE,
                SimCtrl=SimCtrl,
                carrier=carrier,
                pdu=pdu,
                config=config,
                transmitted=transmitted,
                pdu_config=pdu_config,
            )
            native_srs_index += 1
            Phy.Config.pusch.pdu = pdu

    Phy.tx.Xtf = Xtf
    Phy.tx.Xtf_prach = Xtf_prach
    Phy.tx.native_transmitters = native_transmitters
    if len(Phy.tx.Xtf_frame) == 0:
        Phy.tx.Xtf_frame = Xtf
    else:
        Phy.tx.Xtf_frame = _append_frequency_frame(Phy.tx.Xtf_frame, Xtf)
    if len(Phy.tx.Xtf_prach_frame) == 0:
        Phy.tx.Xtf_prach_frame = Xtf_prach
    else:
        Phy.tx.Xtf_prach_frame = _append_frequency_frame(
            Phy.tx.Xtf_prach_frame, Xtf_prach, axis=0
        )

    if SimCtrl.enableUlDlCoSim == 0:
        idxSlot = idxSlot + 1
    carrier = updateTimeIndex(carrier, idxSlot, SimCtrl.genTV.forceSlotIdxFlag)
    Phy.Config.carrier = carrier
    return Phy


def _request_artifact(kind, *arguments, **keywords) -> bool:
    from aerial_lls.runtime.artifact_request import request_artifact

    if not request_artifact(f"runsim.{kind}", *arguments, **keywords):
        raise RuntimeError(
            f"RUNSIM requested {kind} artifact emission without a post-commit collector"
        )
    return True


def _write_ue_tv(SimCtrl, carrier) -> bool:
    slots = getattr(SimCtrl.genTV, "slotIdx", ())
    if not isinstance(slots, (list, tuple)):
        slots = (slots,)
    return bool(
        SimCtrl.genTV.enableUE
        and SimCtrl.genTV.cuPHY
        and int(carrier.idxSlotInFrame) in tuple(int(value) for value in slots)
    )


def _native_execution_policy() -> ExecutionPolicy:
    active = RuntimeConfig.create(workload="gentv")
    return ExecutionPolicy(
        device=str(active.device),
        fidelity=active.fidelity,
        precision=active.precision,
        noise_backend=active.noise_backend,
        torch_threads=active.torch_threads,
    )


def _prach_grid_length(prach):
    return int(getattr(prach, "L_RA", 139)) * int(getattr(prach, "N_dur_RA", 12))


def _append_frequency_frame(previous, current, *, axis=1):
    """Append slots while keeping a tensor frame resident whenever possible."""

    if isinstance(previous, torch.Tensor) or isinstance(current, torch.Tensor):
        device = (
            current.device if isinstance(current, torch.Tensor) else previous.device
        )
        dtype = current.dtype if isinstance(current, torch.Tensor) else previous.dtype
        return torch.cat(
            (
                torch.as_tensor(previous, dtype=dtype, device=device),
                torch.as_tensor(current, dtype=dtype, device=device),
            ),
            dim=axis,
        )
    return _import_numpy().concatenate([previous, current], axis=axis)


def _as_numpy_compatibility_grid(grid, consumer):
    """Name a legacy signal generator that still requires a host NumPy grid."""

    if not isinstance(grid, torch.Tensor):
        return grid
    started = profile_start(synchronize_device=True)
    result = grid.detach().cpu().numpy().copy()
    record_profile_event(
        "pusch.ue_tx.host_compatibility_boundary",
        started,
        synchronize_device=True,
        consumer=str(consumer),
    )
    return result


def _as_numpy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy().copy()
    return _import_numpy().asarray(value)


def _ue_pucch_pdu(pucch, carrier, SimCtrl):
    pdu = struct(type="pucch")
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
        "positiveSR": "positiveSR",
        "DTX": "DTX",
        "BitLenHarq": "BitLenHarq",
        "BitLenSr": "BitLenSr",
    }
    for dst, src in mapping.items():
        pdu[dst] = pucch[src]
    pdu.SubcarrierSpacing = carrier.mu
    pdu.CyclicPrefix = carrier.CpType
    mode = getattr(SimCtrl, "force_pucch_payload_as", "random")
    if int(pdu.FormatType) in (0, 1):
        pdu.SRFlag = pucch.SRFlag
        pdu.payload = _pucch_bits(int(pdu.BitLenHarq), bool(pdu.DTX), mode)
    elif int(pdu.FormatType) in (2, 3):
        _populate_pucch_long_format_payloads(pucch, pdu, mode)
    else:
        raise ValueError("PUCCH format is not supported")
    if pucch.groupHopFlag and pucch.sequenceHopFlag:
        raise ValueError("Group hopping and sequence hopping cannot both be enabled")
    if pucch.groupHopFlag:
        c_init, length = int(pucch.hoppingId) // 30, 8 * (2 * 80 + 1) + 7
    elif pucch.sequenceHopFlag:
        c_init, length = (
            2**5 * (int(pucch.hoppingId) // 30) + int(pucch.hoppingId) % 30,
            2 * 80 + 1,
        )
    else:
        c_init, length = 0, 0
    pdu.cSequenceGH = build_Gold_sequence(c_init, length) if length else []
    return pdu


def _pucch_bits(length, dtx, mode):
    _unused_np = _import_numpy()
    if length <= 0:
        return []
    if dtx:
        return [2] * length
    if mode == "zeros":
        return [0] * length
    if mode == "ones":
        return [1] * length
    from aerial_lls.runtime.configuration_context import SimCtrl

    if SimCtrl is None or not hasattr(SimCtrl, "matlabRngStream"):
        raise RuntimeError("MATLAB-compatible PUCCH RNG stream is unavailable")
    return SimCtrl.matlabRngStream.payload_bits(length).astype(int).tolist()


def _ue_srs_pdu(srs):
    maps = ({1: 0, 2: 1, 4: 2}, {1: 0, 2: 1, 4: 2}, {1: 0, 2: 1, 4: 2}, {2: 0, 4: 1})
    pdu = struct(type="srs", RNTI=srs.RNTI, BWPSize=srs.BWPSize, BWPStart=srs.BWPStart)
    pdu.numAntPorts = maps[0][int(srs.numAntPorts)]
    pdu.numSymbols = maps[1][int(srs.numSymbols)]
    pdu.numRepetitions = maps[2][int(srs.numRepetitions)]
    pdu.combSize = maps[3][int(srs.combSize)]
    for name in (
        "timeStartPosition",
        "configIndex",
        "sequenceId",
        "bandwidthIndex",
        "combOffset",
        "cyclicShift",
        "frequencyPosition",
        "frequencyShift",
        "frequencyHopping",
        "groupOrSequenceHopping",
        "resourceType",
        "Tsrs",
        "Toffset",
        "Beamforming",
    ):
        pdu[name] = srs[name]
    return pdu


def _int_list(value):
    return [int(x) for x in _import_numpy().asarray(value).reshape(-1)]


def updateTimeIndex(carrier, idxSlot, forceSlotIdxFlag):
    return _update_time_index(carrier, idxSlot, forceSlotIdxFlag)


def _compute_tbs(Ninfo, codeRate, TBS_table):
    if Ninfo <= 3824:
        n = max(3, math.floor(math.log2(Ninfo)) - 6)
        Ninfo_prime = max(24, 2**n * math.floor(Ninfo / 2**n))
        valid_tbs = [tbs for tbs in TBS_table if tbs >= Ninfo_prime]
        return valid_tbs[0]

    n = math.floor(math.log2(Ninfo - 24)) - 5
    Ninfo_prime = max(3840, 2**n * round((Ninfo - 24) / 2**n))
    if codeRate < 1 / 4:
        C = math.ceil((Ninfo + 24) / 3816)
        return 8 * C * math.ceil((Ninfo_prime + 24) / (8 * C)) - 24
    if Ninfo_prime > 8424:
        C = math.ceil((Ninfo_prime + 24) / 8424)
        return 8 * C * math.ceil((Ninfo_prime + 24) / (8 * C)) - 24
    C = 1
    return 8 * C * math.ceil((Ninfo_prime + 24) / (8 * C)) - 24


def _cp_lengths(carrier):
    kappa = 64
    if hasattr(carrier, "T_c") and hasattr(carrier, "T_samp"):
        len_cp0 = (
            (144 * 2 ** (-int(carrier.mu)) + 16)
            * kappa
            * float(carrier.T_c)
            / float(carrier.T_samp)
        )
        len_cp1 = (
            (144 * 2 ** (-int(carrier.mu)))
            * kappa
            * float(carrier.T_c)
            / float(carrier.T_samp)
        )
    else:
        len_cp0 = (144 * 2 ** (-int(carrier.mu)) + 16) / 2048 * int(carrier.Nfft)
        len_cp1 = (144 * 2 ** (-int(carrier.mu))) / 2048 * int(carrier.Nfft)
    return int(round(len_cp0)), int(round(len_cp1))


def _slot_sample_count(
    carrier, n_fft: int, n_sym_per_slot: int, len_cp0: int, len_cp1: int
):
    count = 0
    idx_slot = int(carrier.idxSlot)
    for idx_sym in range(n_sym_per_slot):
        idx_sym_one_subframe = idx_slot * n_sym_per_slot + idx_sym + 1
        count += n_fft + (
            len_cp0
            if idx_sym_one_subframe in (1, 1 + 7 * 2 ** int(carrier.mu))
            else len_cp1
        )
    return count


def _import_numpy():
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install numpy to run native UE transmitter") from exc
    return np
