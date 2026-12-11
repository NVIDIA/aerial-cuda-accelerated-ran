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

"""Complete structural translation of ``pdcch/genPdcch.m``."""

from __future__ import annotations

import importlib
from collections.abc import Sequence

import numpy as np
import torch

from aerial_lls.interop.matlab.structure import MatlabStruct, struct
from aerial_lls.pdcch._coreset_layout import (
    _pdcch_dci_bundle_mask as _pdcch_transmit_dci_bundle_mask,
)
from aerial_lls.pdcch._coreset_layout import _PdcchCoresetLayout
from aerial_lls.pdcch.pdu import _cache_dci_payload, _ensure_pdu_payload_identity
from aerial_lls.runtime import request_artifact
from aerial_lls.runtime.channel_graph_cache import (
    execute_channel_graph,
    prepared_channel_value,
)
from aerial_lls.runtime.numerical_policy import active_optimization_backend


def _dci_payload_fingerprint(dci: MatlabStruct) -> str:
    return _cache_dci_payload(dci).identity


def _payload_identity(pdu_list: Sequence[MatlabStruct]) -> tuple[str, ...]:
    if len(pdu_list) == 1:
        return _ensure_pdu_payload_identity(pdu_list[0])
    return tuple(
        identity for pdu in pdu_list for identity in _ensure_pdu_payload_identity(pdu)
    )


def genPdcch(pduList, table, carrier, Xtf):
    params = []
    for pdu in pduList:
        dcis = []
        for dci in pdu.DCI[: int(pdu.numDlDci)]:
            beta = 10 ** (dci.powerControlOffsetSSProfileNR / 20)
            dcis.append(
                struct(
                    Npayload=int(dci.PayloadSizeBits),
                    Payload=np.asarray(dci.Payload).reshape(-1),
                    rntiCrc=int(dci.RNTI),
                    rntiBits=int(dci.ScramblingRNTI),
                    dmrsId=int(dci.ScramblingId),
                    aggrL=int(dci.AggregationLevel),
                    cceIdx=int(dci.CceIndex),
                    beta_qam=beta,
                    beta_dmrs=beta,
                    enablePrcdBf=dci.enablePrcdBf,
                    PM_W=dci.PM_W,
                )
            )
        params.append(
            struct(
                slotNumber=int(carrier.idxSlotInFrame % carrier.N_slot_frame_mu),
                start_rb=int(pdu.BWPStart),
                start_sym=int(pdu.StartSymbolIndex),
                n_sym=int(pdu.DurationSymbols),
                bundleSize=int(pdu.RegBundleSize),
                interleaveSize=int(pdu.InterleaverSize),
                shiftIdx=int(pdu.ShiftIndex),
                interleaved=int(pdu.CceRegMappingType),
                FreqDomainResource0=pdu.FreqDomainResource0,
                FreqDomainResource1=pdu.FreqDomainResource1,
                numDlDci=pdu.numDlDci,
                testModel=int(pdu.testModel),
                CoreSetType=int(pdu.CoreSetType),
                DciParams=dcis,
            )
        )
    before = Xtf.clone() if isinstance(Xtf, torch.Tensor) else np.array(Xtf, copy=True)
    if isinstance(Xtf, torch.Tensor) and active_optimization_backend() != "original":
        cache_key = (
            int(carrier.idxSlotInFrame),
            tuple(Xtf.shape),
            str(Xtf.dtype),
            _payload_identity(pduList),
        )

        def prepare():
            delta, rm_static, scr_static = genPdcch_cuphy(params, torch.zeros_like(Xtf))
            flat = delta.reshape(-1)
            indices = torch.nonzero(flat != 0, as_tuple=False).reshape(-1)
            values = flat[indices]
            return (
                indices.detach(),
                values.detach(),
                rm_static.detach(),
                scr_static.detach(),
            )

        prepared = prepared_channel_value(carrier, ("pdcch", cache_key), prepare)
        indices, values, rm_static, scr_static = prepared

        def scatter_prepared(value):
            value.reshape(-1).index_copy_(0, indices, values)
            return value, rm_static, scr_static

        output, rm, scr = execute_channel_graph(
            carrier,
            ("pdcch", *cache_key),
            scatter_prepared,
            Xtf,
            accepted_auto=True,
        )
    else:
        output, rm, scr = genPdcch_cuphy(params, Xtf)
    SimCtrl = _sim_ctrl()
    if (
        params
        and SimCtrl.genTV.enable
        and SimCtrl.genTV.cuPHY
        and carrier.idxSlotInFrame in SimCtrl.genTV.slotIdx
    ):
        name = f"{SimCtrl.genTV.TVname}_PDCCH_gNB_CUPHY_s{carrier.idxSlotInFrame}p{pduList[-1].pdcchPduIdx - 1}"
        if not request_artifact(
            "pdcch.gnb", SimCtrl.genTV.tvDirName, name, params, output - before, rm, scr
        ):
            raise RuntimeError("PDCCH GenTV requires a post-commit artifact collector")
        SimCtrl.genTV.idx += 1
    return output


def _retain_pdcch_coding_outputs(tensor_path, output, rm_save, rm, scr_save, scr, qpsk):
    """Cast QPSK and retain rate-matched and scrambled bits with backend padding."""
    if tensor_path:
        qpsk = qpsk.to(output.dtype)
        rm_save.append(torch.nn.functional.pad(rm.reshape(-1), (0, 216 - rm.numel())))
        scr_save.append(torch.nn.functional.pad(scr.reshape(-1), (0, 54 - scr.numel())))
    else:
        rm_save.extend(np.pad(rm, (0, 216 - len(rm))))
        scr_save.extend(np.pad(scr, (0, 54 - len(scr))))
    return qpsk


def _pdcch_transmit_dmrs_gold(prm, sym, dci, tensor_path, end_rb, output):
    """Build the symbol-specific Gold sequence and apply the CORESET offset."""
    seed = int(
        (
            2**17
            * (14 * prm.slotNumber + prm.start_sym + sym + 1)
            * (2 * dci.dmrsId + 1)
            + 2 * dci.dmrsId
        )
        % 2**31
    )
    gold = (
        _required("aerial_lls.common.gold", "build_Gold_sequence_torch")(
            seed, 2 * 3 * end_rb, device=output.device
        )
        if tensor_path
        else _required("aerial_lls.common.gold", "build_Gold_sequence")(
            seed, 2 * 3 * end_rb
        )
    )
    if prm.CoreSetType > 0:
        gold = gold[prm.start_rb * 6 :]
    return gold


def _write_pdcch_transmit_bundle(
    gold,
    b,
    dmrs_per,
    tensor_path,
    output,
    prm,
    rb_per,
    qam_loc,
    dci,
    sym,
    qpsk,
    pointer,
) -> None:
    """Write one selected bundle of DMRS and QAM symbols into the output grid."""
    dmrs_bits = gold[int(2 * b * dmrs_per) : int(2 * (b + 1) * dmrs_per)]
    dmrs = _required("aerial_lls.common.qpsk", "qpsk_modulate")(
        dmrs_bits, dmrs_bits.numel() if tensor_path else len(dmrs_bits)
    )
    if tensor_path:
        dmrs = dmrs.to(output.dtype)
    base = prm.start_rb * 12 + b * rb_per * 12
    loc = base + qam_loc
    if dci.enablePrcdBf:
        weights = (
            torch.as_tensor(dci.PM_W, dtype=output.dtype, device=output.device).reshape(
                1, -1
            )
            if tensor_path
            else np.asarray(dci.PM_W).reshape(1, -1)
        )
        output[base + 1 : base + rb_per * 12 : 4, prm.start_sym + sym, :] = (
            dci.beta_dmrs * dmrs[:, None] * weights
        )
        qam_values = qpsk[pointer : pointer + len(qam_loc)]
        output[loc, prm.start_sym + sym, :] = (
            dci.beta_qam * qam_values[:, None] * weights
        )
    else:
        output[base + 1 : base + rb_per * 12 : 4, prm.start_sym + sym, 0] = (
            dci.beta_dmrs * dmrs
        )
        output[loc, prm.start_sym + sym, 0] = (
            dci.beta_qam * qpsk[pointer : pointer + len(qam_loc)]
        )


def _pdcch_transmit_coreset_layout(prm) -> _PdcchCoresetLayout:
    """Resolve the original CORESET bundle mapping, DMRS geometry and QAM locations."""
    resource = np.array(
        [
            int(x)
            for x in f"{int(prm.FreqDomainResource0):032b}{int(prm.FreqDomainResource1):032b}"
        ]
    )
    nz = np.flatnonzero(resource)
    coreset = resource[: nz[-1] + 1] if nz.size else np.array([], dtype=int)
    n_cce = int(sum(coreset) * prm.n_sym)
    bundle = prm.bundleSize
    interleave = max(1, prm.interleaveSize)
    c = n_cce * 6 / (bundle * interleave)
    if prm.interleaved and abs(round(c) - c) > 0.001:
        raise ValueError("PDCCH: C is not an integer")
    if not prm.interleaved:
        bundle = 6
    n_bundle = int(n_cce * 6 / bundle)
    physical = int(len(coreset) * prm.n_sym * 6 / bundle)
    per_rb6 = int(6 * prm.n_sym / bundle)
    table = []
    for rb6, used in enumerate(coreset):
        if used:
            table.extend(range(rb6 * per_rb6, (rb6 + 1) * per_rb6))
    mapping = [
        int(i % interleave * c + i // interleave + prm.shiftIdx) % n_bundle
        if prm.interleaved
        else i
        for i in range(n_bundle)
    ]
    dmrs_per = bundle / prm.n_sym * 3
    rb_per = int(bundle / prm.n_sym)
    end_rb = (
        len(coreset) * 6 if prm.CoreSetType == 0 else prm.start_rb + len(coreset) * 6
    )
    qam_loc = np.concatenate(
        [np.array([0, 2, 3, 4, 6, 7, 8, 10, 11]) + 12 * i for i in range(rb_per)]
    )
    return _PdcchCoresetLayout(
        bundle_size=bundle,
        physical_bundle_count=physical,
        physical_bundle_table=table,
        bundle_mapping=mapping,
        dmrs_per_bundle_symbol=dmrs_per,
        prbs_per_bundle_symbol=rb_per,
        dmrs_end_rb=end_rb,
        qam_subcarrier_offsets=qam_loc,
    )


def genPdcch_cuphy(PdcchParamsList, Xtf):
    tensor_path = isinstance(Xtf, torch.Tensor)
    output = Xtf if tensor_path else np.asarray(Xtf)
    rm_save = []
    scr_save = []
    for prm in PdcchParamsList:
        layout = _pdcch_transmit_coreset_layout(prm)
        for dci in prm.DciParams:
            used = _pdcch_transmit_dci_bundle_mask(
                dci=dci,
                layout=layout,
            )
            payload = (
                torch.as_tensor(dci.Payload, dtype=torch.uint8, device=output.device)
                if tensor_path
                else np.asarray(dci.Payload)
            )[: dci.Npayload]
            qpsk, rm, scr = _required("aerial_lls.pdcch.genPdcchQpsk", "genPdcchQpsk")(
                payload,
                dci.Npayload,
                dci.rntiBits,
                dci.rntiCrc,
                dci.dmrsId,
                dci.aggrL,
                prm.testModel,
            )
            qpsk = _retain_pdcch_coding_outputs(
                tensor_path=tensor_path,
                output=output,
                rm_save=rm_save,
                rm=rm,
                scr_save=scr_save,
                scr=scr,
                qpsk=qpsk,
            )
            pointer = 0
            for sym in range(prm.n_sym):
                gold = _pdcch_transmit_dmrs_gold(
                    prm=prm,
                    sym=sym,
                    dci=dci,
                    tensor_path=tensor_path,
                    end_rb=layout.dmrs_end_rb,
                    output=output,
                )
                for b in np.flatnonzero(used):
                    _write_pdcch_transmit_bundle(
                        gold=gold,
                        b=b,
                        dmrs_per=layout.dmrs_per_bundle_symbol,
                        tensor_path=tensor_path,
                        output=output,
                        prm=prm,
                        rb_per=layout.prbs_per_bundle_symbol,
                        qam_loc=layout.qam_subcarrier_offsets,
                        dci=dci,
                        sym=sym,
                        qpsk=qpsk,
                        pointer=pointer,
                    )
                    pointer += len(layout.qam_subcarrier_offsets)
    if tensor_path:
        return (
            output,
            (
                torch.cat(rm_save)
                if rm_save
                else torch.empty(0, dtype=torch.int64, device=output.device)
            ),
            (
                torch.cat(scr_save)
                if scr_save
                else torch.empty(0, dtype=torch.int64, device=output.device)
            ),
        )
    return output, np.asarray(rm_save), np.asarray(scr_save)


def _required(module, name):
    return getattr(importlib.import_module(module), name)


def _sim_ctrl():
    from aerial_lls.runtime.configuration_context import SimCtrl

    if SimCtrl is None:
        raise RuntimeError("Global SimCtrl has not been initialized")
    return SimCtrl
