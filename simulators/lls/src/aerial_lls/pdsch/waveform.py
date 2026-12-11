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

"""Line-by-line translation of ``nr_matlab/pxsch/genPdsch.m``."""

from __future__ import annotations

import torch

from aerial_lls.common.pxsch.allocation import derive_alloc_main
from aerial_lls.common.pxsch.coding import derive_coding_main
from aerial_lls.common.pxsch.dmrs import derive_dmrs_main
from aerial_lls.common.pxsch.dmrs_sequence import gen_dmrs_sym_torch
from aerial_lls.common.pxsch.mapping import layer_mapping_nr
from aerial_lls.common.pxsch.modulation import modulate_bits
from aerial_lls.common.pxsch.scrambling import scramble_bits
from aerial_lls.csirs.remapping import gen_csirs_remap
from aerial_lls.fec.crc import add_CRC_LUT
from aerial_lls.fec.ldpc.encoder import LDPC_encode
from aerial_lls.fec.ldpc.rate_matching import rate_match
from aerial_lls.fec.ldpc.segmentation import code_block_segment
from aerial_lls.interop.matlab.structure import struct
from aerial_lls.pdsch.embed_dmrs_DL import embed_dmrs_DL
from aerial_lls.pdsch.embed_qams_DL import embed_qams_DL
from aerial_lls.runtime.artifact_request import request_artifact
from aerial_lls.runtime.numerical_policy import active_dtype_policy, resolve_device
from aerial_lls.runtime.profiling import profile_start, record_profile_event


def genPdsch(pduList, table, carrier, Xtf, csirsPduList, Chan_DL):
    """Translate the complete MATLAB PDSCH transmit pipeline."""

    _unused_np = _import_numpy()
    sim_ctrl = getattr(table, "SimCtrl", None)
    tv_name = getattr(getattr(sim_ctrl, "genTV", None), "TVname", "<unknown>")
    setup_started = profile_start(synchronize_device=True)
    nSc = carrier.N_sc
    nSym = carrier.N_symb_slot
    nAnt = carrier.Nant_gNB
    device = Xtf.device if isinstance(Xtf, torch.Tensor) else resolve_device()
    dtype = (
        Xtf.dtype if isinstance(Xtf, torch.Tensor) else active_dtype_policy().complex
    )
    if Xtf is None:
        Xtf = torch.zeros((nSc, nSym, nAnt), dtype=dtype, device=device)
    else:
        Xtf = torch.as_tensor(Xtf, dtype=dtype, device=device)
    Xtf0 = Xtf.clone()
    Xtf_shape = [nSc, nSym, nAnt]
    Xtf_remap_shape = [nSc, nSym]
    Xtf_remap_trsnzp_shape = [nSc, nSym]
    Xtf_remap = torch.zeros((nSc, nSym), dtype=torch.uint8, device=device)
    Xtf_remap_trsnzp = torch.zeros_like(Xtf_remap)
    Xtf_remap, Xtf_remap_trsnzp = gen_csirs_remap(
        csirs_list=csirsPduList,
        Xtf_remap=Xtf_remap,
        Xtf_remap_trsnzp=Xtf_remap_trsnzp,
        csirsTable=table,
    )
    record_profile_event(
        "pdsch_tx.grid_setup",
        setup_started,
        synchronize_device=True,
        tv_name=tv_name,
        pdu_count=len(pduList),
    )

    pdschTable = table
    nPdu = len(pduList)
    PdschParamsList = [None] * nPdu
    pdsch_payload_list = [None] * nPdu
    txDataList = [None] * nPdu

    nUeg = max(pdu.idxUeg for pdu in pduList) + 1 if pduList else 0
    UegList = []
    for _idxUeg in range(nUeg):
        UegList.append(struct(idxPdu=[], nlUeg=0))
    for idxPdu, pdu in enumerate(pduList):
        currentUeg = pdu.idxUeg
        UegList[currentUeg].idxPdu.append(idxPdu)
        UegList[currentUeg].nlUeg = UegList[currentUeg].nlUeg + pdu.nrOfLayers

    PdschParamsUeg = []
    for idxUeg in range(nUeg):
        params_started = profile_start(synchronize_device=True)
        nUeInUeg = len(UegList[idxUeg].idxPdu)
        PdschParamsUeg.append(struct(PdschParams=[]))
        pdsch_payload_ueg = []
        txDataUeg = []
        for idxUeInUeg in range(nUeInUeg):
            idxPdu = UegList[idxUeg].idxPdu[idxUeInUeg]
            pdu = pduList[idxPdu]

            pdsch_payload_ueg.append(
                torch.as_tensor(pdu.payload, dtype=torch.uint8, device=device).reshape(
                    -1
                )
            )

            dmrs = derive_dmrs_main(pdu, pdschTable)
            alloc = derive_alloc_main(pdu, dmrs, Xtf_remap)
            coding = derive_coding_main(pdu, alloc, pdschTable)

            PdschParams = struct()
            PdschParams.CRC = coding.CRC
            PdschParams.C = coding.C
            PdschParams.K = coding.K
            PdschParams.F = coding.F
            PdschParams.K_prime = coding.K_prime
            PdschParams.BGN = coding.BGN
            PdschParams.i_LS = coding.i_LS
            PdschParams.Zc = coding.Zc
            PdschParams.qam = coding.qam
            PdschParams.codeRate = coding.codeRate
            PdschParams.rvIdx = coding.rvIdx
            PdschParams.nl = alloc.nl
            PdschParams.N_data = alloc.N_data
            PdschParams.N_data_used = alloc.N_data_used
            PdschParams.N_id = alloc.dataScramblingId
            PdschParams.n_rnti = alloc.RNTI
            PdschParams.qamstr = coding.qamstr
            PdschParams.portIdx = alloc.portIdx
            PdschParams.n_scid = alloc.SCID
            PdschParams.nlAbove16 = pdu.nlAbove16
            PdschParams.resourceAlloc = alloc.resourceAlloc
            PdschParams.rbBitmap = alloc.rbBitmap
            PdschParams.nPrb = alloc.nPrb
            PdschParams.startPrb = alloc.startPrb
            PdschParams.BWPStart = alloc.BWPStart
            PdschParams.refPoint = pdu.refPoint
            PdschParams.Nf_data = alloc.Nf_data
            PdschParams.Nt_data = alloc.Nt_data
            PdschParams.symIdx_data = alloc.symIdx_data
            PdschParams.slotNumber = carrier.idxSlotInFrame % carrier.N_slot_frame_mu
            PdschParams.Nf = carrier.N_sc
            PdschParams.Nt = carrier.N_symb_slot
            PdschParams.N_dmrs_id = dmrs.DmrsScramblingId
            PdschParams.symIdx_dmrs = dmrs.symIdx_dmrs
            PdschParams.Nt_dmrs = dmrs.Nt_dmrs
            PdschParams.energy = dmrs.energy
            pdsch2csirs = pdu.powerControlOffset - 8
            csirs2ssb = (pdu.powerControlOffsetSS - 1) * 3
            pdsch2ssb = pdsch2csirs + csirs2ssb
            PdschParams.beta_qam = 10 ** (pdsch2ssb / 20)
            PdschParams.beta_dmrs = 10 ** (pdsch2ssb / 20)

            PdschParams.Nref = coding.Nref
            PdschParams.I_LBRM = coding.I_LBRM
            PdschParams.maxLayers = coding.maxLayers
            PdschParams.maxQm = coding.maxQm
            PdschParams.n_PRB_LBRM = coding.n_PRB_LBRM
            PdschParams.testModel = pdu.testModel
            PdschParams.enablePrcdBf = pdu.enablePrcdBf
            PdschParams.PM_W = pdu.PM_W
            PdschParams.idxUeg = idxUeg
            PdschParams.idxUE = pdu.idxUE
            PdschParams.mcsTable = pdu.mcsTable
            PdschParams.mcsIndex = pdu.mcsIndex
            PdschParams.startSym = alloc.startSym
            PdschParams.nSym = alloc.nSym
            PdschParams.N_ID_CELL = carrier.N_ID_CELL
            PdschParams.numRxAnt = carrier.numRxPort
            PdschParams.numTxAnt = carrier.numTxPort
            PdschParams.N_grid_size_mu = carrier.N_grid_size_mu
            PdschParams.mu = carrier.mu
            PdschParams.numDmrsCdmGrpsNoData = pdu.numDmrsCdmGrpsNoData
            PdschParams.AdditionalPosition = dmrs.AdditionalPosition
            PdschParams.maxLength = dmrs.maxLength
            PdschParamsUeg[idxUeg].PdschParams.append(PdschParams)

        record_profile_event(
            "pdsch_tx.parameter_derivation",
            params_started,
            synchronize_device=True,
            tv_name=tv_name,
            pdu_count=nPdu,
        )

        Xtf, txDataUeg = genPdsch_cuphy(
            Xtf=Xtf,
            pdsch_payload_ueg=pdsch_payload_ueg,
            PdschParamsUeg=PdschParamsUeg[idxUeg],
            pdschTable=pdschTable,
            Xtf_remap=Xtf_remap,
            Chan_DL=Chan_DL,
            profile_tv_name=tv_name,
        )

        for idxUeInUeg in range(nUeInUeg):
            idxPdu = UegList[idxUeg].idxPdu[idxUeInUeg]
            PdschParamsList[idxPdu] = PdschParamsUeg[idxUeg].PdschParams[idxUeInUeg]
            pdsch_payload_list[idxPdu] = pdsch_payload_ueg[idxUeInUeg]
            txDataList[idxPdu] = txDataUeg[idxUeInUeg]

    Xtf1 = Xtf - Xtf0
    SimCtrl = getattr(pdschTable, "SimCtrl", None)
    if (
        SimCtrl is not None
        and SimCtrl.genTV.enable
        and SimCtrl.genTV.cuPHY
        and carrier.idxSlotInFrame in SimCtrl.genTV.slotIdx
    ):
        idxSlot = carrier.idxSlotInFrame
        # MATLAB reuses the loop-local ``pdu`` after grouping by UEG.  It is
        # therefore the last PDU in the highest-index UEG, which is not
        # necessarily the final element of pduList.
        idxPdu = pdu.pdschPduIdx - 1
        if "TV_cuphy" in SimCtrl.genTV.TVname:
            TVname = SimCtrl.genTV.TVname
        else:
            TVname = f"{SimCtrl.genTV.TVname}_PDSCH_gNB_CUPHY_s{idxSlot}p{idxPdu}"
        if not request_artifact(
            "pdsch.gnb",
            SimCtrl.genTV.tvDirName,
            TVname,
            UegList,
            pdsch_payload_list,
            PdschParamsList,
            Xtf1,
            Xtf_remap,
            txDataList,
            csirsPduList,
            SimCtrl,
        ):
            raise RuntimeError("PDSCH GenTV requires a post-commit artifact collector")
        SimCtrl.genTV.idx = SimCtrl.genTV.idx + 1

    return struct(
        pduList=pduList,
        table=table,
        carrier=carrier,
        Xtf=Xtf,
        Xtf1=Xtf1,
        Xtf_remap=Xtf_remap,
        Xtf_remap_trsnzp=Xtf_remap_trsnzp,
        Xtf_shape=Xtf_shape,
        Xtf_remap_shape=Xtf_remap_shape,
        Xtf_remap_trsnzp_shape=Xtf_remap_trsnzp_shape,
        csirsPduList=csirsPduList,
        Chan_DL=Chan_DL,
        UegList=UegList,
        PdschParamsList=PdschParamsList,
        pdsch_payload_list=pdsch_payload_list,
        txDataList=txDataList,
    )


def genPdsch_cuphy(
    Xtf,
    pdsch_payload_ueg,
    PdschParamsUeg,
    pdschTable,
    Xtf_remap,
    Chan_DL,
    *,
    profile_tv_name="<unknown>",
    prepared_qam_mappings=None,
    prepared_dmrs_mappings=None,
    dmrs_cache=None,
):
    del Chan_DL
    nUe = len(PdschParamsUeg.PdschParams)
    txDataUeg = []
    dmrs_cache = {} if dmrs_cache is None else dmrs_cache

    for idxUe in range(nUe):
        PdschParams = PdschParamsUeg.PdschParams[idxUe]
        G = PdschParams.N_data_used * PdschParams.qam * PdschParams.nl
        Tb = pdsch_payload_ueg[idxUe]
        if PdschParams.testModel:
            TbCrc = []
            crc = []
            TbCbs = []
            TbCodedCbs = []
            TbRateMatCbs = Tb
        else:
            crc_started = profile_start(synchronize_device=True)
            TbCrc, crc = add_CRC_LUT(Tb, PdschParams.CRC, pdschTable)
            TbCbs = code_block_segment(
                TbBits=TbCrc,
                C=PdschParams.C,
                K=PdschParams.K,
                F=PdschParams.F,
                K_prime=PdschParams.K_prime,
                crc_table=pdschTable,
            )
            record_profile_event(
                "pdsch_tx.crc_segmentation",
                crc_started,
                synchronize_device=True,
                tv_name=profile_tv_name,
                ue=idxUe,
            )
            ldpc_started = profile_start(synchronize_device=True)
            TbCodedCbs, _CleanCW = LDPC_encode(
                TbCbs=TbCbs,
                C=PdschParams.C,
                K=PdschParams.K,
                F=PdschParams.F,
                BGN=PdschParams.BGN,
                i_LS=PdschParams.i_LS,
                Zc=PdschParams.Zc,
                pdschTable=pdschTable,
            )
            record_profile_event(
                "pdsch_tx.ldpc_encode",
                ldpc_started,
                synchronize_device=True,
                tv_name=profile_tv_name,
                ue=idxUe,
                code_blocks=int(PdschParams.C),
            )
            rate_started = profile_start(synchronize_device=True)
            TbRateMatCbs = rate_match(
                TbCodedCbs=TbCodedCbs,
                C=PdschParams.C,
                qam=PdschParams.qam,
                nl=PdschParams.nl,
                N_data_used=PdschParams.N_data_used,
                rvIdx=PdschParams.rvIdx,
                BGN=PdschParams.BGN,
                Zc=PdschParams.Zc,
                Nref=PdschParams.Nref,
                G=G,
                filler_range=_coded_filler_range(
                    K=PdschParams.K,
                    F=PdschParams.F,
                    Zc=PdschParams.Zc,
                    coded_rows=TbCodedCbs.shape[0],
                ),
            )
            record_profile_event(
                "pdsch_tx.rate_matching",
                rate_started,
                synchronize_device=True,
                tv_name=profile_tv_name,
                ue=idxUe,
            )
        scramble_started = profile_start(synchronize_device=True)
        scrseq, TbScramCbs = scramble_bits(
            TbRateMatCbs, PdschParams.N_id, PdschParams.n_rnti
        )
        record_profile_event(
            "pdsch_tx.scrambling",
            scramble_started,
            synchronize_device=True,
            tv_name=profile_tv_name,
            ue=idxUe,
        )
        modulation_started = profile_start(synchronize_device=True)
        TbLayerMapped = TbScramCbs.reshape(-1, 1)
        Qams = modulate_bits(TbLayerMapped, PdschParams.qamstr, pdschTable)
        Qams_scaled = PdschParams.beta_qam * Qams
        record_profile_event(
            "pdsch_tx.modulation",
            modulation_started,
            synchronize_device=True,
            tv_name=profile_tv_name,
            ue=idxUe,
        )
        data_map_started = profile_start(synchronize_device=True)
        Xtf = embed_qams_DL(
            xTF=Xtf,
            Qams=Qams_scaled,
            nl=PdschParams.nl,
            portIdx=PdschParams.portIdx,
            n_scid=PdschParams.n_scid,
            nlAbove16=PdschParams.nlAbove16,
            nPrb=PdschParams.nPrb,
            BWPStart=PdschParams.BWPStart,
            startPrb=PdschParams.startPrb,
            N_data=PdschParams.N_data_used,
            symIdx_data=PdschParams.symIdx_data,
            symIdx_dmrs=PdschParams.symIdx_dmrs,
            Xtf_remap=Xtf_remap,
            numDmrsCdmGrpsNoData=PdschParams.numDmrsCdmGrpsNoData,
            enablePrcdBf=PdschParams.enablePrcdBf,
            PM_W=PdschParams.PM_W,
            resourceAlloc=PdschParams.resourceAlloc,
            rbBitmap=PdschParams.rbBitmap,
            prepared_mapping=(
                None if prepared_qam_mappings is None else prepared_qam_mappings[idxUe]
            ),
        )
        record_profile_event(
            "pdsch_tx.data_mapping_precoding",
            data_map_started,
            synchronize_device=True,
            tv_name=profile_tv_name,
            ue=idxUe,
        )
        dmrs_generation_started = profile_start(synchronize_device=True)
        dmrs_key = (
            int(PdschParams.slotNumber),
            int(PdschParams.Nf),
            int(PdschParams.Nt),
            int(PdschParams.N_dmrs_id),
        )
        cached_dmrs = dmrs_cache.get(dmrs_key)
        if cached_dmrs is None:
            cached_dmrs = gen_dmrs_sym_torch(
                slotNumber=PdschParams.slotNumber,
                Nf=PdschParams.Nf,
                Nt=PdschParams.Nt,
                N_dmrs_id=PdschParams.N_dmrs_id,
                device=Xtf.device,
            )
            dmrs_cache[dmrs_key] = cached_dmrs
        r_dmrs, dmrs_scrSeq = cached_dmrs
        record_profile_event(
            "pdsch_tx.dmrs_generation",
            dmrs_generation_started,
            synchronize_device=True,
            tv_name=profile_tv_name,
            ue=idxUe,
        )
        r_dmrs_scaled = PdschParams.beta_dmrs * r_dmrs
        dmrs_map_started = profile_start(synchronize_device=True)
        Xtf = embed_dmrs_DL(
            Xtf=Xtf,
            r_dmrs=r_dmrs_scaled,
            nl=PdschParams.nl,
            portIdx=PdschParams.portIdx,
            n_scid=PdschParams.n_scid,
            nlAbove16=PdschParams.nlAbove16,
            symIdx_dmrs=PdschParams.symIdx_dmrs,
            Nt_dmrs=PdschParams.Nt_dmrs,
            energy=PdschParams.energy,
            nPrb=PdschParams.nPrb,
            BWPStart=PdschParams.BWPStart,
            startPrb=PdschParams.startPrb,
            pdschTable=pdschTable,
            refPoint=PdschParams.refPoint,
            enablePrcdBf=PdschParams.enablePrcdBf,
            PM_W=PdschParams.PM_W,
            resourceAlloc=PdschParams.resourceAlloc,
            rbBitmap=PdschParams.rbBitmap,
            prepared_mapping=(
                None
                if prepared_dmrs_mappings is None
                else prepared_dmrs_mappings[idxUe]
            ),
        )
        record_profile_event(
            "pdsch_tx.dmrs_mapping_precoding",
            dmrs_map_started,
            synchronize_device=True,
            tv_name=profile_tv_name,
            ue=idxUe,
        )
        tv_modulation_started = profile_start(synchronize_device=True)
        TbLayerMapped_TV = layer_mapping_nr(TbScramCbs, PdschParams.nl, PdschParams.qam)
        Qams_TV = modulate_bits(TbLayerMapped_TV, PdschParams.qamstr, pdschTable)
        Qams_scaled_TV = PdschParams.beta_qam * Qams_TV
        record_profile_event(
            "pdsch_tx.tv_layer_mapping_modulation",
            tv_modulation_started,
            synchronize_device=True,
            tv_name=profile_tv_name,
            ue=idxUe,
        )
        txDataUeg.append(
            struct(
                Tb=Tb,
                TbCrc=TbCrc,
                crc=crc,
                TbCbs=TbCbs,
                TbCodedCbs=TbCodedCbs,
                TbRateMatCbs=TbRateMatCbs,
                scrseq=scrseq,
                TbScramCbs=TbScramCbs,
                TbLayerMapped=TbLayerMapped_TV,
                Qams=Qams_TV,
                Qams_scaled=Qams_scaled_TV,
                r_dmrs=r_dmrs,
                dmrs_scrSeq=dmrs_scrSeq,
                G=G,
            )
        )

    return Xtf, txDataUeg


def _import_numpy():
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Install numpy to run native PDSCH resource-grid embedding"
        ) from exc
    return np


def _coded_filler_range(K, F, Zc, coded_rows):
    start = max(0, int(K) - int(F) - 2 * int(Zc))
    stop = max(0, int(K) - 2 * int(Zc))
    return min(start, int(coded_rows)), min(stop, int(coded_rows))
