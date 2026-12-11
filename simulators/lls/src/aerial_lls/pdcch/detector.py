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

"""Complete structural translation of ``pdcch/detPdcch.m``."""

from __future__ import annotations

import importlib

import numpy as np
import torch

from aerial_lls.interop.matlab.structure import struct
from aerial_lls.pdcch._coreset_layout import (
    _pdcch_dci_bundle_mask as _pdcch_receive_dci_bundle_mask,
)
from aerial_lls.pdcch._coreset_layout import _PdcchCoresetLayout
from aerial_lls.runtime import request_artifact
from aerial_lls.runtime.layout import reshape_fortran


def detPdcch(pduList, table, carrier, Xtf):
    params = []
    for pdu in pduList:
        dcis = []
        for dci in pdu.DCI[: int(pdu.numDlDci)]:
            beta = 10 ** (dci.powerControlOffsetSSProfileNR / 20)
            dcis.append(
                struct(
                    Npayload=dci.PayloadSizeBits,
                    rntiCrc=dci.RNTI,
                    rntiBits=dci.ScramblingRNTI,
                    dmrsId=dci.ScramblingId,
                    aggrL=dci.AggregationLevel,
                    cceIdx=dci.CceIndex,
                    beta_qam=beta,
                    beta_dmrs=beta,
                    enablePrcdBf=dci.enablePrcdBf,
                    PM_W=dci.PM_W,
                )
            )
        params.append(
            struct(
                slotNumber=carrier.idxSlotInFrame % carrier.N_slot_frame_mu,
                start_rb=pdu.BWPStart,
                start_sym=pdu.StartSymbolIndex,
                n_sym=pdu.DurationSymbols,
                bundleSize=pdu.RegBundleSize,
                interleaveSize=pdu.InterleaverSize,
                shiftIdx=pdu.ShiftIndex,
                interleaved=pdu.CceRegMappingType,
                FreqDomainResource0=pdu.FreqDomainResource0,
                FreqDomainResource1=pdu.FreqDomainResource1,
                numDlDci=pdu.numDlDci,
                testModel=pdu.testModel,
                CoreSetType=pdu.CoreSetType,
                DciParams=dcis,
            )
        )
    payload = detPdcch_cuphy(params, Xtf)
    SimCtrl = _sim_ctrl()
    if (
        params
        and SimCtrl.genTV.enableUE
        and SimCtrl.genTV.enable
        and SimCtrl.genTV.cuPHY
        and carrier.idxSlotInFrame in SimCtrl.genTV.slotIdx
    ):
        name = f"{SimCtrl.genTV.TVname}_PDCCH_UE_CUPHY_s{carrier.idxSlotInFrame}p{pduList[-1].pdcchPduIdx - 1}"
        if not request_artifact(
            "pdcch.ue", SimCtrl.genTV.tvDirName, name, params, Xtf, payload
        ):
            raise RuntimeError("PDCCH GenTV requires a post-commit artifact collector")
        SimCtrl.genTV.idx += 1
    return payload


def _pdcch_receive_dmrs_gold(prm, sym, dci, tensor_path, end_rb, grid):
    """Build the receive symbol Gold sequence with the original CORESET offset."""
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
            seed, 2 * 3 * end_rb, device=grid.device
        )
        if tensor_path
        else _required("aerial_lls.common.gold", "build_Gold_sequence")(
            seed, 2 * 3 * end_rb
        )
    )
    if prm.CoreSetType > 0:
        gold = gold[prm.start_rb * 6 :]
    return gold


def _equalize_pdcch_receive_bundle(
    grid, base, rb_per, prm, sym, ant, tensor_path, reference, qam_loc, per_ant
) -> None:
    """Estimate one antenna channel and append equalized QAM symbols."""
    received = grid[base + 1 : base + rb_per * 12 : 4, prm.start_sym + sym, ant]
    if tensor_path:
        channel = reshape_fortran(received * torch.conj(reference), (3, -1)).mean(dim=0)
        loc = torch.as_tensor(base + qam_loc, dtype=torch.long, device=grid.device)
        qam = reshape_fortran(grid[loc, prm.start_sym + sym, ant], (9, -1))
        per_ant[ant].append(
            reshape_fortran(qam * torch.conj(channel).repeat(9, 1), (-1,))
        )
    else:
        channel = (
            (received * np.conj(reference)).reshape((3, -1), order="F").mean(axis=0)
        )
        qam = grid[base + qam_loc, prm.start_sym + sym, ant].reshape((9, -1), order="F")
        per_ant[ant].extend(
            (qam * np.conj(np.tile(channel, (9, 1)))).reshape(-1, order="F")
        )


def _decode_pdcch_received_dci(tensor_path, per_ant, dci, prm, pdu_out, grid) -> None:
    """Combine antenna symbols and append decoded payload and error flags."""
    if tensor_path:
        symbols = torch.stack([torch.cat(values) for values in per_ant], dim=1).mean(
            dim=1
        )
    else:
        symbols = np.mean(np.column_stack(per_ant), axis=1)
    codeword = _required("aerial_lls.pdcch.pdcchDecode", "pdcchDecode")(
        symbols, dci.dmrsId, dci.rntiBits
    )
    if prm.testModel:
        bits = (1 - (torch.sign(codeword) if tensor_path else np.sign(codeword))) / 2
        mask = []
    # DCI CA-SCL remains an explicit control-plane decode boundary.
    elif tensor_path:
        from aerial_lls.runtime.host_boundary import (
            enter_registered_host_numerical_boundary,
        )

        with enter_registered_host_numerical_boundary(
            "reference-control-channel-decode"
        ):
            decode_input = codeword.detach().cpu().numpy()
            (bits, mask) = _required("aerial_lls.fec.polar.control", "dciDecode")(
                decode_input, dci.Npayload, 8, dci.rntiCrc
            )[:2]
    else:
        (bits, mask) = _required("aerial_lls.fec.polar.control", "dciDecode")(
            codeword, dci.Npayload, 8, dci.rntiCrc
        )[:2]
    if tensor_path:
        pdu_out.DCI.append(
            torch.as_tensor(bits, dtype=torch.float64, device=grid.device).reshape(-1)
        )
        pdu_out.err.append(
            torch.as_tensor(mask, dtype=torch.float64, device=grid.device)
        )
    else:
        pdu_out.DCI.append(np.asarray(bits, dtype=float).reshape(-1))
        pdu_out.err.append(np.asarray(mask, dtype=float))


def _pdcch_receive_coreset_layout(prm) -> _PdcchCoresetLayout:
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
    c = n_cce * 6 / (bundle * max(1, prm.interleaveSize))
    if prm.interleaved and abs(round(c) - c) > 0.001:
        raise ValueError("PDCCH: C is not an integer")
    if not prm.interleaved:
        bundle = 6
    n_bundle = int(n_cce * 6 / bundle)
    physical = int(len(coreset) * prm.n_sym * 6 / bundle)
    per = int(6 * prm.n_sym / bundle)
    table = []
    for rb, used in enumerate(coreset):
        if used:
            table.extend(range(rb * per, (rb + 1) * per))
    mapping = [
        int(i % prm.interleaveSize * c + i // prm.interleaveSize + prm.shiftIdx)
        % n_bundle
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


def _equalize_pdcch_received_dci(
    grid,
    prm,
    dci,
    tensor_path,
    used,
    layout: _PdcchCoresetLayout,
):
    """Collect equalized symbols in original symbol, bundle and antenna order."""
    per_ant = [[] for _ in range(grid.shape[2])]
    for sym in range(prm.n_sym):
        gold = _pdcch_receive_dmrs_gold(
            prm=prm,
            sym=sym,
            dci=dci,
            tensor_path=tensor_path,
            end_rb=layout.dmrs_end_rb,
            grid=grid,
        )
        for b in np.flatnonzero(used):
            bits = gold[
                int(2 * b * layout.dmrs_per_bundle_symbol) : int(
                    2 * (b + 1) * layout.dmrs_per_bundle_symbol
                )
            ]
            reference = _required("aerial_lls.common.qpsk", "qpsk_modulate")(
                bits, bits.numel() if tensor_path else len(bits)
            )
            base = prm.start_rb * 12 + b * layout.prbs_per_bundle_symbol * 12
            for ant in range(grid.shape[2]):
                _equalize_pdcch_receive_bundle(
                    grid=grid,
                    base=base,
                    rb_per=layout.prbs_per_bundle_symbol,
                    prm=prm,
                    sym=sym,
                    ant=ant,
                    tensor_path=tensor_path,
                    reference=reference,
                    qam_loc=layout.qam_subcarrier_offsets,
                    per_ant=per_ant,
                )
    return per_ant


def detPdcch_cuphy(PdcchParamsList, Xtf):
    tensor_path = isinstance(Xtf, torch.Tensor)
    grid = Xtf if tensor_path else np.asarray(Xtf)
    outputs = []
    for prm in PdcchParamsList:
        layout = _pdcch_receive_coreset_layout(prm)
        pdu_out = struct(DCI=[], err=[])
        for dci in prm.DciParams:
            used = _pdcch_receive_dci_bundle_mask(
                dci=dci,
                layout=layout,
            )
            per_ant = _equalize_pdcch_received_dci(
                grid=grid,
                prm=prm,
                dci=dci,
                tensor_path=tensor_path,
                used=used,
                layout=layout,
            )
            _decode_pdcch_received_dci(
                tensor_path=tensor_path,
                per_ant=per_ant,
                dci=dci,
                prm=prm,
                pdu_out=pdu_out,
                grid=grid,
            )
        outputs.append(pdu_out)
    return outputs


def _required(module, name):
    return getattr(importlib.import_module(module), name)


def _sim_ctrl():
    from aerial_lls.runtime.configuration_context import SimCtrl

    if SimCtrl is None:
        raise RuntimeError("Global SimCtrl has not been initialized")
    return SimCtrl
