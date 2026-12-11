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

"""Line-by-line translation of ``nr_matlab/pxsch/detPdsch.m``."""

from __future__ import annotations

import numpy as np
import torch

from aerial_lls.common.pxsch.allocation import derive_alloc_main
from aerial_lls.common.pxsch.coding import derive_coding_main
from aerial_lls.common.pxsch.descrambling import descramble_bits
from aerial_lls.common.pxsch.dmrs import derive_dmrs_main
from aerial_lls.common.pxsch.dmrs_sequence import gen_dmrs_sym_torch
from aerial_lls.csirs.remapping import gen_csirs_remap
from aerial_lls.fec.crc import CRC_decode_torch
from aerial_lls.fec.ldpc.decoder import (
    LDPC_decode,
    prepare_ldpc_decoder_options,
    prepare_ldpc_state,
)
from aerial_lls.fec.ldpc.desegmentation import block_desegment
from aerial_lls.fec.ldpc.rate_recovery import derate_match, prepare_derate_match_state
from aerial_lls.interop.matlab.structure import struct
from aerial_lls.pdsch.chest_dmrs_DL import chest_dmrs_DL
from aerial_lls.pdsch.derive_DL_eq import derive_DL_eq
from aerial_lls.pdsch.eq_qams_DL import eq_qams_DL
from aerial_lls.pdsch.softDemapper_DL import softDemapper_DL
from aerial_lls.runtime.artifact_request import request_artifact
from aerial_lls.runtime.channel_graph_cache import execute_channel_graph
from aerial_lls.runtime.numerical_policy import active_optimization_backend
from aerial_lls.runtime.profiling import profile_start, record_profile_event

from ._receiver_metadata import _PdschReceiverMetadata


def detPdsch(
    pduList,
    table,
    carrier,
    Xtf,
    csirsPduList,
    *,
    artifact_mode="write",
    shared_cache=None,
):
    """Detect PDSCH PDUs and optionally defer the terminal TV write.

    ``artifact_mode`` is an LLS fast-path control.  The default preserves the
    translated MATLAB behavior.  ``defer`` retains one lightweight snapshot of
    the final writer inputs, while ``skip`` performs detection without building
    or writing an artifact.  This lets compatible multi-UE receivers execute as
    one host batch and serialize the single observable UE TV after the batch.
    """

    if artifact_mode not in ("write", "defer", "skip"):
        raise ValueError(f"unsupported PDSCH artifact mode: {artifact_mode!r}")
    SimCtrl = table.SimCtrl
    metadata_started = profile_start(synchronize_device=True)
    cache_key = _metadata_cache_key(
        pdu_list=pduList,
        carrier=carrier,
        csirs_list=csirsPduList,
        grid_shape=Xtf.shape[:2],
    )
    metadata = _cached_host_value(
        shared_cache=shared_cache,
        namespace="metadata",
        key=cache_key,
        builder=lambda: _prepare_pdsch_receiver_metadata(
            pduList=pduList,
            table=table,
            carrier=carrier,
            csirsPduList=csirsPduList,
            grid_shape=Xtf.shape[:2],
        ),
    )
    metadata = _pdsch_receiver_metadata_view(metadata)
    record_profile_event(
        "pdsch_rx.metadata",
        metadata_started,
        synchronize_device=True,
        tv_name=SimCtrl.genTV.TVname,
        slot=int(carrier.idxSlotInFrame),
        pdu_count=len(pduList),
        cache_enabled=shared_cache is not None,
    )
    if shared_cache is None and active_optimization_backend() in ("graph", "auto"):
        import threading

        shared_cache = {"lock": threading.Lock()}
    payload_list = [None] * len(pduList)
    for idx_ueg, ueg in enumerate(metadata.ue_groups):
        params_ueg = metadata.parameters_by_group[idx_ueg]

        def detect(values):
            return detPdsch_cuphy(
                Xtf=values["grid"],
                PdschParamsUeg=params_ueg,
                pdschTable=table,
                Xtf_remap=metadata.remapped_grid,
                shared_cache=shared_cache,
            )

        payload_ueg = execute_channel_graph(
            table,
            (
                "pdsch-rx",
                idx_ueg,
                tuple(Xtf.shape),
                str(Xtf.dtype),
                tuple(
                    _derate_cache_key(
                        p, int(p.N_data_used) * int(p.qam) * int(p.nl), Xtf.device
                    )
                    for p in params_ueg.PdschParams
                ),
            ),
            detect,
            {"grid": Xtf},
            accepted_auto=True,
        )
        for local_idx, idx_pdu in enumerate(ueg.idxPdu):
            payload_list[idx_pdu] = payload_ueg[local_idx]

    idx_slot = int(carrier.idxSlotInFrame)
    idx_pdu = int(pduList[-1].pdschPduIdx) - 1
    gen = SimCtrl.genTV
    artifact_snapshot = None
    if (
        artifact_mode != "skip"
        and bool(gen.enableUE)
        and bool(gen.enable)
        and bool(gen.cuPHY)
        and idx_slot in list(np.atleast_1d(gen.slotIdx))
    ):
        name = (
            gen.TVname
            if "TV_cuphy" in gen.TVname
            else f"{gen.TVname}_PDSCH_UE_CUPHY_s{idx_slot}p{idx_pdu}"
        )
        artifact_snapshot = struct(
            tvDirName=gen.tvDirName,
            TVname=name,
            UegList=metadata.ue_groups,
            payloads=payload_list,
            params=metadata.parameters_by_pdu,
            Xtf=Xtf,
            Xtf_remap=metadata.remapped_grid,
            csirsPduList=csirsPduList,
            SimCtrl=SimCtrl,
        )
        if artifact_mode == "write":
            if not request_artifact("pdsch.ue", artifact_snapshot):
                raise RuntimeError(
                    "PDSCH GenTV requires a post-commit artifact collector"
                )
            gen.idx += 1
    if artifact_mode == "defer":
        return payload_list, metadata.remapped_grid, artifact_snapshot
    return payload_list, metadata.remapped_grid


def _prepare_pdsch_receiver_metadata(
    *, pduList, table, carrier, csirsPduList, grid_shape
) -> _PdschReceiverMetadata:
    """Build the tuple-compatible named cache value through the existing producer."""
    return _pdsch_receiver_metadata_view(
        _prepare_pdsch_metadata(
            pduList=pduList,
            table=table,
            carrier=carrier,
            csirsPduList=csirsPduList,
            grid_shape=grid_shape,
        )
    )


def _pdsch_receiver_metadata_view(metadata) -> _PdschReceiverMetadata:
    """Reuse named cache values and accept pre-populated historical tuples."""
    if isinstance(metadata, _PdschReceiverMetadata):
        return metadata
    ue_groups, parameters_by_group, parameters_by_pdu, remapped_grid = metadata
    return _PdschReceiverMetadata(
        ue_groups=ue_groups,
        parameters_by_group=parameters_by_group,
        parameters_by_pdu=parameters_by_pdu,
        remapped_grid=remapped_grid,
    )


def _prepare_pdsch_metadata(pduList, table, carrier, csirsPduList, grid_shape):
    n_sc, n_sym = grid_shape
    Xtf_remap, _ = gen_csirs_remap(
        csirs_list=csirsPduList,
        Xtf_remap=np.zeros((n_sc, n_sym)),
        Xtf_remap_trsnzp=np.zeros((n_sc, n_sym)),
        csirsTable=table,
    )
    n_ueg = int(pduList[-1].idxUeg) + 1
    UegList = [struct(idxPdu=[], nlUeg=0) for _ in range(n_ueg)]
    for idx_pdu, pdu in enumerate(pduList):
        ueg = UegList[int(pdu.idxUeg)]
        ueg.idxPdu.append(idx_pdu)
        ueg.nlUeg += int(pdu.nrOfLayers)
    params_by_ueg = []
    params_list = [None] * len(pduList)
    for idx_ueg, ueg in enumerate(UegList):
        params_ueg = struct(PdschParams=[])
        for idx_pdu in ueg.idxPdu:
            pdu = pduList[idx_pdu]
            dmrs = derive_dmrs_main(pdu, table)
            alloc = derive_alloc_main(pdu, dmrs, Xtf_remap)
            coding = derive_coding_main(pdu, alloc, table)
            params = _build_params(
                pdu=pdu,
                dmrs=dmrs,
                alloc=alloc,
                coding=coding,
                carrier=carrier,
                idx_ueg=idx_ueg,
            )
            params_ueg.PdschParams.append(params)
            params_list[idx_pdu] = params
        params_by_ueg.append(params_ueg)
    return UegList, params_by_ueg, params_list, Xtf_remap


def _metadata_cache_key(pdu_list, carrier, csirs_list, grid_shape):
    return (
        int(carrier.idxSlotInFrame),
        tuple(int(value) for value in grid_shape),
        tuple(repr(pdu) for pdu in pdu_list),
        tuple(repr(pdu) for pdu in csirs_list),
    )


def _build_params(pdu, dmrs, alloc, coding, carrier, idx_ueg):
    p = struct()
    for name in [
        "CRC",
        "C",
        "K",
        "F",
        "K_prime",
        "BGN",
        "i_LS",
        "Zc",
        "qam",
        "rvIdx",
        "qamstr",
        "Nref",
        "I_LBRM",
        "maxLayers",
        "maxQm",
        "n_PRB_LBRM",
    ]:
        p[name] = getattr(coding, name)
    for name in [
        "nl",
        "N_data",
        "N_data_used",
        "dataScramblingId",
        "RNTI",
        "portIdx",
        "SCID",
        "resourceAlloc",
        "rbBitmap",
        "nPrb",
        "startPrb",
        "BWPStart",
        "Nf_data",
        "Nt_data",
        "symIdx_data",
        "startSym",
        "nSym",
    ]:
        p[name] = getattr(alloc, name)
    p.N_id = alloc.dataScramblingId
    p.n_rnti = alloc.RNTI
    p.n_scid = alloc.SCID
    for name in [
        "nlAbove16",
        "refPoint",
        "testModel",
        "enablePrcdBf",
        "PM_W",
        "mcsTable",
        "mcsIndex",
        "numDmrsCdmGrpsNoData",
    ]:
        p[name] = getattr(pdu, name)
    p.slotNumber = int(carrier.idxSlotInFrame) % int(carrier.N_slot_frame_mu)
    p.Nf = carrier.N_sc
    p.Nt = carrier.N_symb_slot
    p.N_dmrs_id = dmrs.DmrsScramblingId
    p.symIdx_dmrs = dmrs.symIdx_dmrs
    p.Nt_dmrs = dmrs.Nt_dmrs
    p.energy = dmrs.energy
    p.AdditionalPosition = dmrs.AdditionalPosition
    p.maxLength = dmrs.maxLength
    pdsch2ssb = (pdu.powerControlOffset - 8) + (pdu.powerControlOffsetSS - 1) * 3
    p.beta_qam = 10 ** (pdsch2ssb / 20)
    p.beta_dmrs = p.beta_qam
    p.idxUeg = idx_ueg
    p.N_ID_CELL = carrier.N_ID_CELL
    p.numRxAnt = carrier.numRxAnt
    p.numTxAnt = carrier.numTxAnt
    p.N_grid_size_mu = carrier.N_grid_size_mu
    p.mu = carrier.mu
    return p


def detPdsch_cuphy(Xtf, PdschParamsUeg, pdschTable, Xtf_remap, *, shared_cache=None):
    SimCtrl = pdschTable.SimCtrl
    outputs = []
    for idx_ue, p in enumerate(PdschParamsUeg.PdschParams):
        device = Xtf.device if isinstance(Xtf, torch.Tensor) else None
        stage_metadata = dict(
            tv_name=SimCtrl.genTV.TVname,
            slot=int(p.slotNumber),
            pdu=idx_ue,
            n_prb=int(p.nPrb),
            layers=int(p.nl),
        )
        started = profile_start(synchronize_device=True)
        r_dmrs = _cached_device_value(
            shared_cache=shared_cache,
            namespace="dmrs_symbols",
            key=(
                int(p.slotNumber),
                int(p.Nf),
                int(p.Nt),
                int(p.N_dmrs_id),
                str(device),
                str(Xtf.dtype),
            ),
            builder=lambda: gen_dmrs_sym_torch(
                slotNumber=p.slotNumber,
                Nf=p.Nf,
                Nt=p.Nt,
                N_dmrs_id=p.N_dmrs_id,
                device=device,
            )[0],
            device=device,
        )
        record_profile_event(
            "pdsch_rx.dmrs_generation",
            started,
            synchronize_device=True,
            **stage_metadata,
        )
        started = profile_start(synchronize_device=True)
        dmrs_ch = chest_dmrs_DL(
            Xtf=Xtf,
            r_dmrs=r_dmrs / p.beta_dmrs,
            nl=p.nl,
            portIdx=p.portIdx,
            n_scid=p.n_scid,
            symIdx_dmrs=p.symIdx_dmrs,
            Nt_dmrs=p.Nt_dmrs,
            energy=p.energy,
            nPrb=p.nPrb,
            BWPStart=p.BWPStart,
            startPrb=p.startPrb,
            pdschTable=pdschTable,
            refPoint=p.refPoint,
            AdditionalPosition=p.AdditionalPosition,
            resourceAlloc=p.resourceAlloc,
            rbBitmap=p.rbBitmap,
        )
        record_profile_event(
            "pdsch_rx.channel_estimation",
            started,
            synchronize_device=True,
            **stage_metadata,
        )
        started = profile_start(synchronize_device=True)
        eq_coef = derive_DL_eq(
            dmrs_ch=dmrs_ch,
            symIdx_data=p.symIdx_data,
            symIdx_dmrs=p.symIdx_dmrs,
            numDmrsCdmGrpsNoData=p.numDmrsCdmGrpsNoData,
        )
        record_profile_event(
            "pdsch_rx.equalizer_coefficients",
            started,
            synchronize_device=True,
            **stage_metadata,
        )
        started = profile_start(synchronize_device=True)
        qams = (
            eq_qams_DL(
                xTF=Xtf,
                nl=p.nl,
                portIdx=p.portIdx,
                n_scid=p.n_scid,
                nPrb=p.nPrb,
                BWPStart=p.BWPStart,
                startPrb=p.startPrb,
                N_data=p.N_data_used,
                symIdx_data=p.symIdx_data,
                symIdx_dmrs=p.symIdx_dmrs,
                numDmrsCdmGrpsNoData=p.numDmrsCdmGrpsNoData,
                Xtf_remap=Xtf_remap,
                eq_coef=eq_coef,
                resourceAlloc=p.resourceAlloc,
                rbBitmap=p.rbBitmap,
            )
            / p.beta_qam
        )
        record_profile_event(
            "pdsch_rx.equalization", started, synchronize_device=True, **stage_metadata
        )
        if bool(SimCtrl.enable_snapshot_gNB_UE_into_SimCtrl) and bool(
            SimCtrl.enable_EVM_calculation
        ):
            tx_grid = torch.as_tensor(
                SimCtrl.gNBUE_snapshot.Phy.tx.Xtf,
                dtype=qams.dtype,
                device=qams.device,
            )
            symbols = (
                torch.as_tensor(p.symIdx_data, device=qams.device, dtype=torch.long) - 1
            )
            tx = tx_grid[:, symbols, :].permute(2, 1, 0).reshape(-1)
            evm = torch.linalg.vector_norm(qams - tx) / torch.linalg.vector_norm(tx)
            SimCtrl.results.pdsch[idx_ue].evm.append(evm)
        started = profile_start(synchronize_device=True)
        llr = softDemapper_DL(
            Qams_eq=qams,
            Ree=1e-4,
            table=pdschTable,
            nl=p.nl,
            Nt_data=p.Nt_data,
            Nf=p.Nf,
            nPrb=p.nPrb,
            startPrb=p.startPrb,
            qam=p.qam,
            n_scid=p.n_scid,
        )
        record_profile_event(
            "pdsch_rx.soft_demapping",
            started,
            synchronize_device=True,
            **stage_metadata,
        )
        started = profile_start(synchronize_device=True)
        _, descr = descramble_bits(llr, p.N_id, p.n_rnti)
        record_profile_event(
            "pdsch_rx.descrambling", started, synchronize_device=True, **stage_metadata
        )
        if bool(p.testModel):
            tb = ((1 - torch.sign(descr)) / 2).to(torch.int16)
            tb_err, cb_err = 0, torch.zeros(1, dtype=torch.int16, device=descr.device)
        else:
            G = int(p.N_data_used) * int(p.qam) * int(p.nl)
            derate_prepared = _cached_device_value(
                shared_cache=shared_cache,
                namespace="derate_state",
                key=_derate_cache_key(p, G, device),
                builder=lambda: prepare_derate_match_state(
                    BGN=p.BGN,
                    C=p.C,
                    qam=p.qam,
                    K=p.K,
                    F=p.F,
                    K_prime=p.K_prime,
                    Zc=p.Zc,
                    nl=p.nl,
                    N_data=p.N_data,
                    rvIdx=p.rvIdx,
                    Nref=p.Nref,
                    G=G,
                    device=device,
                ),
                device=device,
            )
            started = profile_start(synchronize_device=True)
            derate, n_v, _, _ = derate_match(
                LLR_demap=descr,
                BGN=p.BGN,
                C=p.C,
                qam=p.qam,
                K=p.K,
                F=p.F,
                K_prime=p.K_prime,
                Zc=p.Zc,
                nl=p.nl,
                N_data=p.N_data,
                rvIdx=p.rvIdx,
                Nref=p.Nref,
                G=G,
                prepared=derate_prepared,
            )
            record_profile_event(
                "pdsch_rx.rate_recovery",
                started,
                synchronize_device=True,
                **stage_metadata,
            )
            ldpc_prepared = _cached_device_value(
                shared_cache=shared_cache,
                namespace="ldpc_state",
                key=(int(p.BGN), int(p.i_LS), int(p.Zc), str(device)),
                builder=lambda: prepare_ldpc_state(
                    BGN=p.BGN, i_LS=p.i_LS, Zc=p.Zc, table=pdschTable, device=device
                ),
                device=device,
            )
            decoder_options = _cached_host_value(
                shared_cache=shared_cache,
                namespace="ldpc_options",
                key=id(pdschTable),
                builder=lambda: prepare_ldpc_decoder_options(pdschTable),
            )
            started = profile_start(synchronize_device=True)
            cbs, _, _ = LDPC_decode(
                LLR=derate,
                nV_parity=n_v,
                puschTable=pdschTable,
                Zc=p.Zc,
                C=p.C,
                BGN=p.BGN,
                i_LS=p.i_LS,
                K_prime=p.K_prime,
                CRCstr=p.CRC,
                maxNumItr_CBs=SimCtrl.alg.LDPC_maxItr,
                prepared=ldpc_prepared,
                decoder_options=decoder_options,
            )
            record_profile_event(
                "pdsch_rx.ldpc_decode",
                started,
                synchronize_device=True,
                **stage_metadata,
            )
            started = profile_start(synchronize_device=True)
            tb_crc, cb_err = block_desegment(
                TbCbs_est=cbs, C=p.C, K_prime=p.K_prime, table=pdschTable
            )
            tb, tb_err = CRC_decode_torch(
                tb_crc, p.CRC, device=tb_crc.device, error_as_tensor=True
            )
            record_profile_event(
                "pdsch_rx.desegmentation_crc",
                started,
                synchronize_device=True,
                **stage_metadata,
            )
        outputs.append(struct(Tb=tb, tbErr=tb_err, cbErr=cb_err))
    return outputs


def _derate_cache_key(p, G, device):
    return tuple(
        int(value)
        for value in (
            p.BGN,
            p.C,
            p.qam,
            p.K,
            p.F,
            p.K_prime,
            p.Zc,
            p.nl,
            p.N_data,
            p.rvIdx,
            p.Nref,
            G,
        )
    ) + (str(device),)


def _cached_host_value(shared_cache, namespace, key, builder):
    if shared_cache is None:
        return builder()
    lock = shared_cache["lock"]
    with lock:
        values = shared_cache.setdefault(namespace, {})
        if key not in values:
            values[key] = builder()
        return values[key]


def _cached_device_value(shared_cache, namespace, key, builder, device):
    if shared_cache is None or device is None or torch.device(device).type != "cuda":
        return builder()
    lock = shared_cache["lock"]
    with lock:
        values = shared_cache.setdefault(namespace, {})
        cached = values.get(key)
        if cached is None:
            value = builder()
            ready = torch.cuda.Event()
            ready.record(torch.cuda.current_stream(device))
            cached = (value, ready)
            values[key] = cached
    value, ready = cached
    if active_optimization_backend() not in ("graph", "auto"):
        torch.cuda.current_stream(device).wait_event(ready)
    return value


__all__ = ["detPdsch", "detPdsch_cuphy"]
