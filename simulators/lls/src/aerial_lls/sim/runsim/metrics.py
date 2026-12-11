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

"""MATLAB-compatible simulation result aggregation from ``nr_matlab/collectData.m``.

Channel updates preserve the existing FAPI index conversions and counter ordering.
"""

from __future__ import annotations

import importlib
import math

import numpy as np
import torch

from aerial_lls.bfw.computeBfSinr import computeBfSinr
from aerial_lls.interop.matlab.structure import struct
from aerial_lls.sim.measurements import last_dmrs_measurement_db


def _collect_ssb(SimCtrl, UE, pdu) -> None:
    """Collect the existing SSB result metrics in their original counter-update order."""
    if SimCtrl.enableUeRx:
        payload_tx = np.asarray([int(x) for x in f"{int(pdu.bchPayload):024b}"])
        for idxUE, ue in enumerate(UE):
            ue_pdu = _last_pdu(ue.FAPIpdu, "ssb")
            payload_rx = _asarray(ue_pdu.pbch_payload).reshape(-1)
            errFlag = np.sum(np.abs(payload_tx - payload_rx))
            if SimCtrl.capSamp.enable:
                errFlag = ue_pdu.errFlag
            rslt = SimCtrl.results.ssb[idxUE]
            rslt.totalCnt += 1
            if errFlag:
                rslt.errCnt += 1


def _collect_pdcch(SimCtrl, UE, pdu, idxPdcchUeFind) -> None:
    """Collect the existing PDCCH result metrics in their original counter-update order."""
    if SimCtrl.enableUeRx:
        for idxUE in _as_indices(pdu.idxUE):
            if idxUE not in idxPdcchUeFind:
                ue_pdus = _all_pdus(UE[idxUE].FAPIpdu, "pdcch")
                rslt = SimCtrl.results.pdcch[idxUE]
                _record_pdcch_dci_counts(ue_pdus, rslt)
                idxPdcchUeFind.append(idxUE)


def _collect_pdsch(SimCtrl, UE, pdu) -> None:
    """Collect the existing PDSCH result metrics in their original counter-update order."""
    if SimCtrl.enableUeRx:
        for idxUE in _as_indices(pdu.idxUE):
            ue_pdu = _last_pdu(UE[idxUE].FAPIpdu, "pdsch")
            rslt = SimCtrl.results.pdsch[idxUE]
            tbErr = _asarray(ue_pdu.pdschOutput.tbErr)
            cbErr = _asarray(ue_pdu.pdschOutput.cbErr)
            rslt.tbCnt += tbErr.size
            rslt.tbErrorCnt += np.sum(tbErr)
            rslt.cbCnt += cbErr.size
            rslt.cbErrorCnt += np.sum(cbErr)
            if hasattr(ue_pdu.pdschOutput, "dmrsEvmSignalEnergy"):
                rslt.dmrsEvmSignalEnergy += float(
                    ue_pdu.pdschOutput.dmrsEvmSignalEnergy
                )
                rslt.dmrsEvmErrorEnergy += float(ue_pdu.pdschOutput.dmrsEvmErrorEnergy)
                rslt.equationPostEqSinrDb.append(
                    float(
                        last_dmrs_measurement_db(
                            _asarray(ue_pdu.pdschOutput.equationPostEqSinrDb)
                        )
                    )
                )
            if hasattr(ue_pdu.pdschOutput, "dataEvmSignalEnergy"):
                rslt.dataEvmSignalEnergy += float(
                    ue_pdu.pdschOutput.dataEvmSignalEnergy
                )
                rslt.dataEvmErrorEnergy += float(ue_pdu.pdschOutput.dataEvmErrorEnergy)


def _collect_csirs(SimCtrl, UE, Chan_DL, pdu) -> None:
    """Collect the existing CSIRS result metrics in their original counter-update order."""
    if SimCtrl.enableUeRx:
        for idxUE in _as_indices(pdu.idxUE):
            ue_pdu = _last_pdu(UE[idxUE].FAPIpdu, "csirs")
            Hest = _asarray(ue_pdu.csirsOutput.Hest)
            if Hest.size:
                Htrue = np.asarray(Chan_DL[idxUE].chanMatrix)
                nPort = min(Hest.shape[1], Htrue.shape[0])
                hest = Hest[0, :nPort, :].reshape(-1, order="F")
                htrue = Htrue[:nPort, :].reshape(-1, order="F")
                errDB = 10 * np.log10(
                    np.mean(np.abs(hest - htrue) ** 2) / np.mean(np.abs(htrue) ** 2)
                )
                rslt = SimCtrl.results.csirs[idxUE]
                rslt.totalCnt += 1
                if errDB > -30:
                    rslt.errCnt += 1


def _collect_prach(gNB, Chan_UL, SimCtrl, UE, carrier, idxSlot, pdu, idxPrachPdu):
    """Collect the existing PRACH result metrics in their original counter-update order."""
    gNBprach = gNB.Mac.Config.prach[idxPrachPdu - 1]
    timingErrorThreshold = _prach_timing_threshold(gNBprach, carrier, Chan_UL)
    raSubframeNum = np.asarray(gNBprach.subframeNum)
    raSlotNum = np.asarray(gNBprach.n_slot_RA_sel)
    isRaSlot = idxSlot - 1 in raSlotNum
    idxSlotInFrame = (
        gNB.Mac.Config.carrier.idxSlotInFrame - 1
    ) % carrier.N_slot_frame_mu
    slotSpan = _find_prach_slot_span(gNBprach.preambleFormat, carrier.mu)
    last_slots = (
        raSlotNum.reshape(-1, 1)
        + raSubframeNum.reshape(1, -1) * carrier.N_slot_subframe_mu
        + slotSpan
        - 1
    )
    isLastPrachSlot = idxSlotInFrame in last_slots
    if gNBprach.allSubframes:
        if slotSpan == 1:
            isLastPrachSlot = bool(isRaSlot)
        elif slotSpan == 2:
            isLastPrachSlot = not bool(isRaSlot)
        else:
            raise ValueError("prach.allSubframes = 1 is not supported for this config")
    if SimCtrl.genTV.forceSlotIdxFlag:
        isLastPrachSlot = True
    if isLastPrachSlot:
        rxPrach = pdu.payload
        rslt = SimCtrl.results.prach[idxPrachPdu - 1]
        rslt.totalCnt += 1
        if SimCtrl.prachFalseAlarmTest:
            if rxPrach.detIdx > 0:
                rslt.falseCnt += 1
        elif rxPrach.detIdx < 1:
            rslt.missCnt += 1
        else:
            _record_prach_detected_preambles(
                UE=UE,
                Chan_UL=Chan_UL,
                rxPrach=rxPrach,
                timingErrorThreshold=timingErrorThreshold,
                rslt=rslt,
            )
    idxPrachPdu += 1
    return idxPrachPdu


def _collect_srs(SimCtrl, Chan_UL, pdu) -> None:
    """Collect the existing SRS result metrics in their original counter-update order."""
    srsIdx = int(pdu.srsPduIdx)
    rslt = SimCtrl.results.srs[srsIdx - 1]
    rslt.totalCnt += 1
    rslt.snrErr += (
        _scalar(pdu.srsOutput.widebandSnr)
        - Chan_UL[0].SNR
        - 20 * math.log10(Chan_UL[0].gain)
    ) ** 2
    rslt.toErr += (
        _scalar(pdu.srsOutput.toEstMicroSec) - Chan_UL[0].delay * 1000000.0
    ) ** 2
    rslt.hestErr += _scalar(pdu.srsOutput.hestErr)


def _collect_bfw(gNB, SysPar, Chan_UL, SimCtrl, pdu, idxPdu) -> None:
    """Collect the existing BFW result metrics in their original counter-update order."""
    bfwIdx = int(pdu.bfwPduIdx)
    minBfSinr = computeBfSinr(
        bfwPdu=pdu,
        bfwBuf=gNB.Phy.Config.bfw.bfwBuf,
        chanBuf=SysPar.chan_BF,
        noiseEnergy_dB=-Chan_UL[0].SNR,
        pduIdx=idxPdu,
        srsChEstBuff=SysPar.srsChEstBuff,
    )
    # MATLAB creates results.bfw{bfwIdx} on first assignment.
    if "bfw" not in SimCtrl.results:
        SimCtrl.results.bfw = []
    while len(SimCtrl.results.bfw) < bfwIdx:
        SimCtrl.results.bfw.append(struct())
    SimCtrl.results.bfw[bfwIdx - 1].minBfSinr = minBfSinr


def _record_prach_detected_preambles(
    UE, Chan_UL, rxPrach, timingErrorThreshold, rslt
) -> None:
    """Record matched preambles and timing misses using the existing first matching UE and threshold."""
    txPrmbIdx = [u.Mac.Config.prach[0].prmbIdx for u in UE]
    prmbFound = 0
    for n, detected in enumerate(_as_indices(rxPrach.prmbIdx_det)):
        matching_ue = next(
            (i for (i, tx) in enumerate(txPrmbIdx) if detected == tx), None
        )
        if matching_ue is not None:
            prmbFound += 1
            timingError = _item(rxPrach.delay_time_det, n) - Chan_UL[matching_ue].delay
            if abs(timingError) > timingErrorThreshold:
                rslt.missCnt += 1
    rslt.prmbCnt += prmbFound
    if prmbFound == 0:
        rslt.missCnt += 1


def _collect_pucch_f0_f1_metrics(pdu, ue_pdu, rslt, payload_rx, DTX) -> None:
    """Collect PUCCH formats zero and one HARQ decisions and their existing timing gate."""
    payload_tx = _asarray(ue_pdu.payload).reshape(-1)
    rslt.totalCnt += payload_tx.size
    for tx, rx in zip(payload_tx, payload_rx):
        if DTX:
            if rx == 0:
                rslt.falseCnt += 1
        elif tx == 0 and rx == 2:
            rslt.missack += 1
        elif tx == 1 and rx == 0:
            rslt.nack2ack += 1
        elif tx == 0 and rx == 1:
            rslt.missack += 1
    rslt.errorCnt = rslt.nack2ack + rslt.missack + rslt.falseCnt
    if payload_rx[0] != 2:
        rslt.taEstMicroSec.append(pdu.taEstMicroSec)


def _collect_pucch_f2_f3_metrics(pdu, ue_pdu, rslt, payload_rx, DTX) -> None:
    """Collect PUCCH formats two and three payload errors, detection status and timing observations."""
    payload_tx = _asarray(ue_pdu.payloadSeq1).reshape(-1)
    nPayload = payload_tx.size
    rslt.totalUciCnt += 1
    rslt.errorCnt += int(np.any(payload_tx != payload_rx[:nPayload]))
    BitLenHarq = int(ue_pdu.BitLenHarq)
    rslt.totalCnt += BitLenHarq
    harq = int(pdu.HarqDetectionStatus)
    _record_pucch_harq_bit_errors(
        DTX=DTX,
        payload_rx=payload_rx,
        rslt=rslt,
        BitLenHarq=BitLenHarq,
        harq=harq,
        payload_tx=payload_tx,
    )
    csi1 = int(pdu.CsiPart1DetectionStatus)
    csi2 = int(pdu.CsiPart2DetectionStatus)
    nPayloadCsiP2 = int(ue_pdu.BitLenCsiPart2)
    _record_pucch_csi2_status_error(
        DTX=DTX, rslt=rslt, nPayloadCsiP2=nPayloadCsiP2, csi2=csi2, nPayload=nPayload
    )
    bitLenCsi1 = int(ue_pdu.BitLenCsiPart1)
    if nPayload < 12:
        _record_pucch_small_payload_status_and_timing(
            DTX=DTX, rslt=rslt, pdu=pdu, harq=harq, csi1=csi1
        )
    else:
        _record_pucch_large_payload_status_and_timing(
            DTX=DTX,
            rslt=rslt,
            pdu=pdu,
            harq=harq,
            csi1=csi1,
            BitLenHarq=BitLenHarq,
            bitLenCsi1=bitLenCsi1,
        )


def _record_pucch_harq_bit_errors(
    DTX, payload_rx, rslt, BitLenHarq, harq, payload_tx
) -> None:
    """Accumulate the original per-bit HARQ miss and false-alarm counters for PUCCH formats two and three."""
    for idx in range(BitLenHarq):
        if DTX:
            if payload_rx[idx] == 0 and harq in (1, 4):
                rslt.falseCnt += 1
        elif harq in (2, 3):
            rslt.missack += 1
        elif payload_tx[idx] == 0 and payload_rx[idx] != 0:
            rslt.missack += 1


def _record_pucch_csi2_status_error(DTX, rslt, nPayloadCsiP2, csi2, nPayload) -> None:
    """Record the existing CSI-Part2 detection-status error for its payload-length category."""
    if nPayloadCsiP2 >= 12:
        if csi2 != (2 if DTX else 1):
            rslt.detStatError = 1
    elif nPayload < 12:
        if csi2 != (3 if DTX else 4):
            rslt.detStatError = 1
    elif csi2 != 5:
        rslt.detStatError = 1


def _record_pucch_small_payload_status_and_timing(DTX, rslt, pdu, harq, csi1) -> None:
    """Record the existing detection-status and timing rules for payloads shorter than twelve bits."""
    expected = 3 if DTX else 4
    if harq != expected or csi1 != expected:
        rslt.detStatError = 1
    if harq != 3 and csi1 != 3:
        rslt.taEstMicroSec.append(pdu.taEstMicroSec)


def _record_pucch_large_payload_status_and_timing(
    DTX, rslt, pdu, harq, csi1, BitLenHarq, bitLenCsi1
) -> None:
    """Record the existing detection-status and timing rules for payloads of at least twelve bits."""
    if DTX:
        if harq != 2 or csi1 != 2:
            rslt.detStatError = 1
    else:
        if harq != (1 if BitLenHarq > 0 else 2):
            rslt.detStatError = 1
        if csi1 != (1 if bitLenCsi1 > 0 else 2):
            rslt.detStatError = 1
    if harq != 2 or csi1 != 2:
        rslt.taEstMicroSec.append(pdu.taEstMicroSec)


def _record_pdcch_dci_counts(ue_pdus, rslt) -> None:
    """Count DCI observations; an error requires a nonempty flag with every element nonzero."""
    for ue_pdu in ue_pdus:
        for idxDci in range(int(ue_pdu.numDlDci)):
            errFlag = ue_pdu.pdcchOutput.err[idxDci]
            rslt.totalCnt += 1
            if _matlab_if(errFlag):
                rslt.errCnt += 1


def collectData(SimCtrl, UE, gNB, SysPar, Chan_DL, Chan_UL):
    carrier = SysPar.carrier
    idxSlot = SimCtrl.idxSlot
    idxPdcchUeFind = []
    idxPrachPdu = 1

    for idxPdu, pdu in enumerate(gNB.FAPIpdu, start=1):
        pduType = pdu.type
        if pduType == "ssb":
            _collect_ssb(SimCtrl, UE, pdu)

        elif pduType == "pdcch":
            _collect_pdcch(
                SimCtrl=SimCtrl, UE=UE, pdu=pdu, idxPdcchUeFind=idxPdcchUeFind
            )

        elif pduType == "pdsch":
            _collect_pdsch(SimCtrl, UE, pdu)

        elif pduType == "csirs":
            _collect_csirs(SimCtrl=SimCtrl, UE=UE, Chan_DL=Chan_DL, pdu=pdu)

        elif pduType == "prach":
            idxPrachPdu = _collect_prach(
                gNB=gNB,
                Chan_UL=Chan_UL,
                SimCtrl=SimCtrl,
                UE=UE,
                carrier=carrier,
                idxSlot=idxSlot,
                pdu=pdu,
                idxPrachPdu=idxPrachPdu,
            )

        elif pduType == "srs":
            _collect_srs(SimCtrl, Chan_UL, pdu)

        elif pduType == "bfw":
            _collect_bfw(
                gNB=gNB,
                SysPar=SysPar,
                Chan_UL=Chan_UL,
                SimCtrl=SimCtrl,
                pdu=pdu,
                idxPdu=idxPdu,
            )

        elif pduType == "pucch":
            _collect_pucch(SimCtrl=SimCtrl, UE=UE, gNB=gNB, pdu=pdu, idxPdu=idxPdu)

        elif pduType == "pusch":
            _collect_pusch(SimCtrl, UE, pdu)

    return SimCtrl


def _collect_pucch(SimCtrl, UE, gNB, pdu, idxPdu) -> None:
    payload_rx = _asarray(pdu.payload).reshape(-1)
    pucchPduIdx = int(pdu.pucchPduIdx)
    idxUE = int(pdu.idxUE)
    rslt = SimCtrl.results.pucch[pucchPduIdx - 1]
    matches = _all_pdus(UE[idxUE].FAPIpdu, "pucch")
    ue_pdu = UE[idxUE].FAPIpdu[idxPdu - 1] if len(matches) > 1 else matches[-1]
    FormatType = int(pdu.FormatType)
    DTX = bool(ue_pdu.DTX)
    rslt.detStatError = 0

    if FormatType in (0, 1):
        _collect_pucch_f0_f1_metrics(
            pdu=pdu, ue_pdu=ue_pdu, rslt=rslt, payload_rx=payload_rx, DTX=DTX
        )

    elif FormatType in (2, 3):
        _collect_pucch_f2_f3_metrics(
            pdu=pdu, ue_pdu=ue_pdu, rslt=rslt, payload_rx=payload_rx, DTX=DTX
        )

    rslt.snrdB.append(pdu.snrdB)


def _collect_pusch(SimCtrl, UE, pdu) -> None:
    puschIdx = int(pdu.puschPduIdx)
    rslt = SimCtrl.results.pusch[puschIdx - 1]
    tbErr, cbErr = _asarray(pdu.tbErr), _asarray(pdu.cbErr)
    rslt.tbCnt += tbErr.size
    rslt.tbErrorCnt += np.sum(tbErr)
    rslt.cbCnt += cbErr.size
    rslt.cbErrorCnt += np.sum(cbErr)
    for name in ("cfoEstHz", "toEstMicroSec", "sinrdB", "postEqSinrdB"):
        target = getattr(rslt, name)
        value = getattr(pdu, name)
        target.extend(_asarray(value).reshape(-1).tolist())
    if hasattr(pdu, "genie_sinrdB"):
        rslt.genie_sinrdB.extend(_asarray(pdu.genie_sinrdB).reshape(-1).tolist())
        rslt.genie_postEqSinrdB.extend(
            _asarray(pdu.genie_postEqSinrdB).reshape(-1).tolist()
        )
    if hasattr(pdu, "chEstNmseDb"):
        rslt.chEstErrorPower.append(float(pdu.chEstErrorPower))
        rslt.chEstReferencePower.append(float(pdu.chEstReferencePower))
        rslt.chEstNmseDb.append(float(pdu.chEstNmseDb))
        rslt.NMSE_ChestError_dB.append(float(pdu.chEstNmseDb))
    ue_pdu = _last_pdu(UE[int(pdu.idxUE)].FAPIpdu, "pusch")
    if not SimCtrl.capSamp.enable:
        _count_uci_error(
            rslt=rslt,
            ue_pdu=ue_pdu,
            pdu=pdu,
            length_name="harqAckBitLength",
            tx_name="harqPayload",
            rx_name="harqUci",
            count_name="harqErrCnt",
        )
        _count_uci_error(
            rslt=rslt,
            ue_pdu=ue_pdu,
            pdu=pdu,
            length_name="csiPart1BitLength",
            tx_name="csiPart1Payload",
            rx_name="csi1Uci",
            count_name="csi1ErrCnt",
        )
        if ue_pdu.csiPart2BitLength:
            tx = _asarray(ue_pdu.csiPart2Payload).reshape(-1)
            rx = _asarray(pdu.csi2Uci).reshape(-1)
            if tx.size != rx.size or np.any(tx != rx):
                rslt.csi2ErrCnt += 1


def _count_uci_error(
    rslt, ue_pdu, pdu, length_name, tx_name, rx_name, count_name
) -> None:
    if getattr(ue_pdu, length_name):
        tx = _asarray(getattr(ue_pdu, tx_name)).reshape(-1)
        rx = _asarray(getattr(pdu, rx_name)).reshape(-1)
        if np.any(tx != rx):
            setattr(rslt, count_name, getattr(rslt, count_name) + 1)


def _prach_timing_threshold(prach, carrier, Chan_UL):
    awgn = Chan_UL[0].type == "AWGN"
    if prach.L_RA == 839:
        return 1.04e-6 if awgn else 2.55e-6
    if carrier.delta_f == 15e3:
        return 0.52e-6 if awgn else 2.03e-6
    return 0.26e-6 if awgn else 1.77e-6


def _find_prach_slot_span(preamble_format, mu) -> int:
    fn = _required("aerial_lls.prach.findPrachSlotSpan", "findPrachSlotSpan")
    return int(fn(preamble_format, mu))


def _all_pdus(pdus, pdu_type):
    found = [pdu for pdu in pdus if pdu.type == pdu_type]
    if not found:
        raise ValueError(f"No {pdu_type.upper()} PDU is found")
    return found


def _last_pdu(pdus, pdu_type):
    return _all_pdus(pdus, pdu_type)[-1]


def _as_indices(value):
    return [int(x) for x in _asarray(value).reshape(-1)]


def _matlab_if(value) -> bool:
    values = _asarray(value)
    return bool(values.size and np.all(values != 0))


def _item(value, index):
    return _asarray(value).reshape(-1)[index]


def _asarray(value):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _scalar(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().item()
    return float(value)


def _required(module_name, function_name):
    try:
        return getattr(importlib.import_module(module_name), function_name)
    except (ImportError, AttributeError) as exc:
        raise RuntimeError(
            f"collectData is missing required dependency {module_name}.{function_name}"
        ) from exc
