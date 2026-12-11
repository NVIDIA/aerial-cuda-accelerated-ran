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

"""MATLAB-compatible fronthaul message parameters and modulation-compression maps."""

from __future__ import annotations

import math
import warnings
from typing import Any

from aerial_lls.fronthaul.initFhMsgParams import initFhMsgParams

from ._pdsch_compression import _FronthaulPdschCompression


def _add_pdsch_messages(
    Xtf_remap, pdu, np, modCompRbParam, qamScaler, idxPdu, fhMsgParams
) -> None:
    """Build one PDSCH PDU modulation-compression map and append its fronthaul messages."""
    resourceAlloc = int(pdu.resourceAlloc)
    rbBitmap = _expand_rb_bitmap(np, pdu)
    rbStart = int(pdu.rbStart) + int(pdu.BWPStart)
    tbSize = int(pdu.rbSize)
    StartSymbolIndex = int(pdu.StartSymbolIndex)
    NrOfSymbols = int(pdu.NrOfSymbols)
    DmrsSymbPos = [int(v) for v in pdu.DmrsSymbPos]
    qamModOrder = int(pdu.qamModOrder)
    nCdm = int(pdu.numDmrsCdmGrpsNoData)
    pdsch2ssb = (
        int(pdu.powerControlOffset) - 8 + (int(pdu.powerControlOffsetSS) - 1) * 3
    )
    beta_qam = 10 ** (pdsch2ssb / 20)
    beta_dmrs = 10 ** (pdsch2ssb / 20)
    compression = _FronthaulPdschCompression(
        qam_scalers=qamScaler,
        modulation_order=qamModOrder,
        data_amplitude=beta_qam,
        dmrs_amplitude=beta_dmrs,
        dmrs_cdm_groups=nCdm,
    )
    for symIdx in range(StartSymbolIndex, StartSymbolIndex + NrOfSymbols):
        for idxPort in _active_ports(pdu.dmrsPorts):
            portIdx = (
                idxPort
                + (8 if int(getattr(pdu, "SCID", 0)) else 0)
                + (16 if int(getattr(pdu, "nlAbove16", 0)) else 0)
            )
            portSlot = portIdx - 1
            if DmrsSymbPos[symIdx]:
                # MATLAB genFhMsgParams: DMRS-symbol modComp map and SE4
                # message construction.
                list_valid_RBs = (
                    np.flatnonzero(rbBitmap == 1)
                    if resourceAlloc == 0
                    else np.arange(rbStart, rbStart + tbSize)
                )
                contBlock = _contiguous_blocks(list_valid_RBs)
                dmrsMask = _dmrs_mask(np, idxPort)
                _populate_pdsch_dmrs_resource_map(
                    modCompRbParam=modCompRbParam,
                    idxPdu=idxPdu,
                    list_valid_RBs=list_valid_RBs,
                    symIdx=symIdx,
                    portSlot=portSlot,
                    dmrsMask=dmrsMask,
                    compression=compression,
                )
                _append_pdsch_dmrs_fronthaul_messages(
                    fhMsgParams=fhMsgParams,
                    contBlock=contBlock,
                    symIdx=symIdx,
                    portIdx=portIdx,
                    dmrsMask=dmrsMask,
                    compression=compression,
                )
            else:
                # MATLAB genFhMsgParams: data-symbol remap-aware RB
                # segmentation and SE4 message construction.
                list_valid_RBs = (
                    np.flatnonzero(rbBitmap == 1)
                    if resourceAlloc == 0
                    else np.arange(rbStart, rbStart + tbSize)
                )
                contBlock = _populate_pdsch_data_resource_map(
                    np=np,
                    Xtf_remap=Xtf_remap,
                    modCompRbParam=modCompRbParam,
                    idxPdu=idxPdu,
                    list_valid_RBs=list_valid_RBs,
                    symIdx=symIdx,
                    portSlot=portSlot,
                    compression=compression,
                )
                _append_pdsch_data_fronthaul_messages(
                    Xtf_remap=Xtf_remap,
                    fhMsgParams=fhMsgParams,
                    contBlock=contBlock,
                    symIdx=symIdx,
                    portIdx=portIdx,
                    compression=compression,
                )


def _populate_pdsch_dmrs_resource_map(
    modCompRbParam,
    idxPdu,
    list_valid_RBs,
    symIdx,
    portSlot,
    dmrsMask,
    compression: _FronthaulPdschCompression,
) -> None:
    """Populate the DMRS and optional shared-data masks for allocated PDSCH resource blocks."""
    for idxRb in list_valid_RBs:
        thisMap = modCompRbParam[int(idxRb)][symIdx][portSlot]
        thisMap["nMask"] = 1
        thisMap["udIqWidth"] = 1
        thisMap["reMask"][0, :] = dmrsMask
        thisMap["scaler"][0] = (
            math.sqrt(2) * compression.dmrs_amplitude * compression.qam_scalers[0]
        )
        thisMap["csf"][0] = 1
        thisMap["chanType"][0] = 3
        thisMap["pduIdx"] = idxPdu
        if compression.dmrs_cdm_groups == 1:
            thisMap["nMask"] = 2
            thisMap["udIqWidth"] = compression.modulation_order // 2
            thisMap["reMask"][1, :] = 1 - dmrsMask
            thisMap["scaler"][1] = (
                compression.data_amplitude
                * compression.qam_scalers[compression.modulation_order // 2 - 1]
            )
            thisMap["scaler"][0] = math.sqrt(0.5) * thisMap["scaler"][0]
            thisMap["csf"][1] = 1
            if compression.modulation_order // 2 > 1:
                thisMap["csf"][0] = 0
            thisMap["chanType"][1] = 3


def _append_pdsch_dmrs_fronthaul_messages(
    fhMsgParams,
    contBlock,
    symIdx,
    portIdx,
    dmrsMask,
    compression: _FronthaulPdschCompression,
) -> None:
    """Append ordered PDSCH DMRS and shared-symbol data messages for contiguous PRB blocks."""
    for start, end in contBlock:
        fhMsg = initFhMsgParams(1, 4)
        fhMsg.startSymbolid = symIdx
        fhMsg.startPrbc = start
        fhMsg.numPrbc = end - start + 1
        fhMsg.udIqWidth = 1
        fhMsg.udCompMeth = 4
        fhMsg.portIdx = portIdx - 1
        fhMsg.reMask = dmrsMask
        fhMsg.modCompScaler = math.sqrt(2) * compression.dmrs_amplitude
        if compression.dmrs_cdm_groups == 1:
            fhMsg.modCompScaler = math.sqrt(0.5) * fhMsg.modCompScaler
        fhMsgParams.append(fhMsg)
        if compression.dmrs_cdm_groups == 1:
            fhMsg = initFhMsgParams(1, 4)
            fhMsg.startSymbolid = symIdx
            fhMsg.startPrbc = start
            fhMsg.numPrbc = end - start + 1
            fhMsg.udIqWidth = compression.modulation_order // 2
            fhMsg.udCompMeth = 4
            fhMsg.portIdx = portIdx - 1
            fhMsg.reMask = 1 - dmrsMask
            fhMsg.modCompScaler = (
                compression.data_amplitude
                * compression.qam_scalers[compression.modulation_order // 2 - 1]
            )
            fhMsgParams.append(fhMsg)


def _populate_pdsch_data_resource_map(
    np,
    Xtf_remap,
    modCompRbParam,
    idxPdu,
    list_valid_RBs,
    symIdx,
    portSlot,
    compression: _FronthaulPdschCompression,
):
    """Populate PDSCH data masks and preserve remap-aware contiguous PRB segmentation."""
    contBlock = []
    preReMap = np.zeros(12, dtype=np.float64)
    preIdxRb = -2
    for rbIdx in list_valid_RBs:
        rbIdx = int(rbIdx)
        currReMap = Xtf_remap[rbIdx * 12 : (rbIdx + 1) * 12, symIdx]
        if np.sum(np.abs(preReMap - currReMap)) > 0 or rbIdx - preIdxRb > 1:
            contBlock.append([rbIdx, rbIdx])
        else:
            contBlock[-1][1] = rbIdx
        preReMap = currReMap
        preIdxRb = rbIdx
        thisMap = modCompRbParam[rbIdx][symIdx][portSlot]
        idxMask = 0 if thisMap["nMask"] == 0 else 1
        thisMap["nMask"] = idxMask + 1
        thisMap["udIqWidth"] = compression.modulation_order // 2
        thisMap["reMask"][idxMask, :] = 1 - currReMap
        thisMap["scaler"][idxMask] = (
            compression.data_amplitude
            * compression.qam_scalers[compression.modulation_order // 2 - 1]
        )
        thisMap["csf"][idxMask] = 1
        if compression.modulation_order // 2 > 1 and idxMask == 1:
            thisMap["csf"][0] = 0
        thisMap["chanType"][idxMask] = 3
        thisMap["pduIdx"] = idxPdu
    return contBlock


def _append_pdsch_data_fronthaul_messages(
    Xtf_remap,
    fhMsgParams,
    contBlock,
    symIdx,
    portIdx,
    compression: _FronthaulPdschCompression,
) -> None:
    """Append data-symbol PDSCH messages from the existing remap-aware PRB blocks."""
    for start, end in contBlock:
        fhMsg = initFhMsgParams(1, 4)
        fhMsg.startSymbolid = symIdx
        fhMsg.startPrbc = start
        fhMsg.numPrbc = end - start + 1
        fhMsg.udIqWidth = compression.modulation_order // 2
        fhMsg.udCompMeth = 4
        fhMsg.reMask = 1 - Xtf_remap[start * 12 : (start + 1) * 12, symIdx]
        fhMsg.portIdx = portIdx - 1
        fhMsg.modCompScaler = (
            compression.data_amplitude
            * compression.qam_scalers[compression.modulation_order // 2 - 1]
        )
        fhMsgParams.append(fhMsg)


def _csirs_port_resource_remap(
    np,
    carrier,
    pdu,
    n_port,
    row,
    pairs,
    ki,
    l_prime,
    k_prime,
    group_indices,
    cdm_length,
):
    """Build the existing CSI-RS resource-element labels and per-port remap."""
    remap = np.zeros((12, 14), dtype=np.uint8)
    remap_port = np.zeros(
        (12, 14, max(n_port, int(getattr(carrier, "numTxPort", 1)))), dtype=np.uint8
    )
    two_symbols = row in (13, 14, 16, 17)
    symbol_base = (int(pdu.SymbL0), int(pdu.SymbL1))
    for pair_index, pair_value in enumerate(pairs):
        pair = np.asarray(pair_value).reshape(-1).astype(int)
        k_bar = int(ki[0] + pair[0]) if row in (1, 4) else int(ki[pair[0]])
        base_index = int(two_symbols and pair_index >= len(pairs) / 2)
        l_bar = symbol_base[base_index] + int(pair[1])
        for lp in l_prime:
            for kp in k_prime:
                k = k_bar + int(kp)
                symbol = l_bar + int(lp)
                remap[k, symbol] = 1
                group = int(group_indices[pair_index])
                for sequence_index in range(cdm_length):
                    port = group * cdm_length + sequence_index
                    remap_port[k, symbol, port] = 1
    return remap_port


def _append_csirs_fronthaul_messages(
    np,
    fhMsgParams,
    carrier,
    modCompRbParam,
    qamScaler,
    idxPdu,
    n_port,
    remap_port,
    first_rb,
    compressed_rb_count,
    beta,
    rb_stride,
    compression,
) -> None:
    """Append CSI-RS per-port messages and populate their compression resource maps."""
    for symbol in range(14):
        for port in range(n_port):
            mask = remap_port[:, symbol, port]
            if not np.any(mask):
                continue
            message = initFhMsgParams(1, 4)
            message.startSymbolid = symbol
            message.startPrbc = first_rb
            message.numPrbc = compressed_rb_count
            message.udIqWidth = 1
            message.udCompMeth = 4
            message.modCompScaler = beta
            message.reMask = mask.copy()
            message.rb = rb_stride
            message.portIdx = port
            if compression:
                message.csiRsCompression = 1
            fhMsgParams.append(message)
            flow = port % int(carrier.numTxPort) if compression else port
            _populate_csirs_resource_map(
                compressed_rb_count=compressed_rb_count,
                first_rb=first_rb,
                rb_stride=rb_stride,
                modCompRbParam=modCompRbParam,
                beta=beta,
                qamScaler=qamScaler,
                np=np,
                idxPdu=idxPdu,
                symbol=symbol,
                flow=flow,
                mask=mask,
            )


def _ssb_prb_modulation_records(
    qamScaler, np, has_pss, labels, beta_pss, has_sss, has_qpsk, beta_sss
):
    """Resolve ordered PSS, SSS and QPSK modulation records for one SSB resource block."""
    records = []
    if has_pss:
        records.append((labels == 1, math.sqrt(2) * beta_pss, 2, 0))
    elif has_sss and (not has_qpsk):
        records.append((labels == 2, math.sqrt(2) * beta_sss, 2, 0))
    elif has_sss and has_qpsk:
        qpsk_record = (labels == 3, beta_sss * qamScaler[0], 1, 1)
        sss_record = (labels == 2, math.sqrt(2) * beta_sss, 2, 0)
        first_sss = int(np.flatnonzero(labels == 2)[0])
        first_qpsk = int(np.flatnonzero(labels == 3)[0])
        records.extend(
            (qpsk_record, sss_record)
            if first_sss > first_qpsk
            else (sss_record, qpsk_record)
        )
    elif has_qpsk:
        records.append((labels == 3, beta_sss * qamScaler[0], 1, 1))
    else:
        raise ValueError("error in fhMsgRb SSB")
    return records


def _populate_ssb_prb_modulation_map(
    qamScaler, has_pss, entry, labels, beta_pss, has_sss, has_qpsk, beta_sss
) -> None:
    """Populate the existing PSS, SSS and QPSK masks and scalers for one SSB resource block."""
    if has_pss:
        _set_ssb_map(entry, [(labels == 1, math.sqrt(2) * beta_pss, 0)], 2)
    elif has_sss and (not has_qpsk):
        _set_ssb_map(entry, [(labels == 2, math.sqrt(2) * beta_sss, 0)], 2)
    elif has_sss and has_qpsk:
        _set_ssb_map(
            entry,
            [
                (labels == 2, math.sqrt(2) * beta_sss, 0),
                (labels == 3, beta_sss * qamScaler[0], 0),
            ],
            2,
        )
    elif has_qpsk:
        _set_ssb_map(entry, [(labels == 3, beta_sss * qamScaler[0], 1)], 1)


def _pdcch_reg_bundle_tables(
    np,
    n_bundle,
    coreset_map,
    bundles_per_rb6,
    interleaved,
    interleave_size,
    c_value,
    shift_index,
):
    """Build logical-to-physical REG bundle tables with the existing interleaving rule."""
    bundle_table = np.zeros(n_bundle, dtype=np.int64)
    logical_bundle = 0
    physical_bundle = 0
    for used in coreset_map:
        if used:
            bundle_table[logical_bundle : logical_bundle + bundles_per_rb6] = (
                physical_bundle + np.arange(bundles_per_rb6)
            )
            logical_bundle += bundles_per_rb6
        physical_bundle += bundles_per_rb6
    bundle_map = np.empty(n_bundle, dtype=np.int64)
    for bundle_index in range(n_bundle):
        if interleaved:
            column = bundle_index // interleave_size
            row = bundle_index % interleave_size
            bundle_map[bundle_index] = int(
                (row * c_value + column + shift_index) % n_bundle
            )
        else:
            bundle_map[bundle_index] = bundle_index
    return (bundle_table, bundle_map)


def _pdcch_used_physical_bundles(
    np, n_bundle_phy, dci, bundle_size, bundle_table, bundle_map
):
    """Resolve the physical REG bundles selected by one DCI CCE allocation."""
    used_bundles = np.zeros(n_bundle_phy, dtype=bool)
    for cce_index in range(
        int(dci.CceIndex), int(dci.CceIndex) + int(dci.AggregationLevel)
    ):
        first = int(6 * cce_index / bundle_size)
        last = int(6 * (cce_index + 1) / bundle_size)
        for logical in range(first, last):
            used_bundles[bundle_table[bundle_map[logical]]] = True
    return used_bundles


def _append_modcomp_symbol_port_plane(
    np, n_prb, idxSym, idxPort, bw_scale, modCompList, modCompRbParam
) -> None:
    """Coalesce one symbol and port plane into ordered modulation-compression entries."""
    entries = [modCompRbParam[rb][idxSym][idxPort] for rb in range(n_prb)]
    n_mask = np.fromiter(
        (int(entry["nMask"]) for entry in entries), dtype=np.int16, count=n_prb
    )
    # Most symbol/port planes are empty. MATLAB's loop visits every RB,
    # but an all-empty plane cannot contribute a modCompList entry.
    if not np.any(n_mask):
        return
    iq_width = np.fromiter(
        (int(entry["udIqWidth"]) for entry in entries), dtype=np.int16, count=n_prb
    )
    re_mask = np.stack([entry["reMask"] for entry in entries])
    csf = np.stack([entry["csf"] for entry in entries])
    chan_type = np.stack([entry["chanType"] for entry in entries])
    scaler = np.stack([entry["scaler"] for entry in entries])
    pdu_idx = np.fromiter(
        (int(entry["pduIdx"]) for entry in entries), dtype=np.int64, count=n_prb
    )
    # First split on the exact-valued map fields. Within each candidate
    # run, apply MATLAB's tolerance and asymmetric pduIdx rule relative
    # to the first RB of the current output run. This preserves the old
    # non-transitive tolerance behavior without a Python loop per PRB.
    same_exact = np.ones(n_prb, dtype=bool)
    same_exact[1:] = (
        (n_mask[1:] == n_mask[:-1])
        & (iq_width[1:] == iq_width[:-1])
        & np.all(re_mask[1:] == re_mask[:-1], axis=(1, 2))
        & np.all(csf[1:] == csf[:-1], axis=1)
        & np.all(chan_type[1:] == chan_type[:-1], axis=1)
    )
    exact_breaks = np.flatnonzero(~same_exact[1:]) + 1
    candidate_starts = np.concatenate((np.asarray([0]), exact_breaks))
    candidate_ends = np.concatenate((exact_breaks, np.asarray([n_prb])))
    _append_modcomp_tolerant_runs(
        np=np,
        idxSym=idxSym,
        idxPort=idxPort,
        bw_scale=bw_scale,
        modCompList=modCompList,
        candidate_starts=candidate_starts,
        candidate_ends=candidate_ends,
        scaler=scaler,
        pdu_idx=pdu_idx,
        n_mask=n_mask,
        entries=entries,
    )


def _append_modcomp_tolerant_runs(
    np,
    idxSym,
    idxPort,
    bw_scale,
    modCompList,
    candidate_starts,
    candidate_ends,
    scaler,
    pdu_idx,
    n_mask,
    entries,
) -> None:
    """Append exact-mask runs using the original non-transitive scaler tolerance and asymmetric PDU rule."""
    for candidate_start, candidate_end in zip(
        candidate_starts, candidate_ends, strict=True
    ):
        group_start = int(candidate_start)
        candidate_end = int(candidate_end)
        while group_start < candidate_end:
            group_scalers = scaler[group_start:candidate_end]
            scaler_match = (
                np.sum(np.abs(group_scalers - scaler[group_start]), axis=1) <= 1e-05
            )
            group_pdus = pdu_idx[group_start:candidate_end]
            pdu_match = (group_pdus == pdu_idx[group_start]) | (group_pdus == 0)
            mismatch = np.flatnonzero(~(scaler_match & pdu_match))
            group_end = (
                group_start + int(mismatch[0]) if mismatch.size else candidate_end
            )
            if n_mask[group_start] > 0:
                current = _map_to_struct(
                    entry=entries[group_start],
                    idxSym=idxSym + 1,
                    idxPort=idxPort + 1,
                    idxPrb=group_start + 1,
                )
                current.nPrb = group_end - group_start
                current.scaler = current.scaler * bw_scale
                modCompList.append(current)
            group_start = group_end


def _allocate_modcomp_resource_map(carrier, maxPorts, np):
    """Allocate independent default modulation-compression maps for every PRB, symbol and port."""
    modCompRbParam = [
        [[_empty_map(np) for _ in range(maxPorts)] for _ in range(14)]
        for _ in range(carrier.N_grid_size_mu)
    ]
    return modCompRbParam


def _pdcch_coreset_resource_map(np, pdu):
    """Decode the two authored CORESET bitmap words and retain the original trailing-zero truncation."""
    resources = np.asarray(
        [
            int(bit)
            for bit in f"{int(pdu.FreqDomainResource0):032b}{int(pdu.FreqDomainResource1):032b}"
        ],
        dtype=np.uint8,
    )
    nonzero = np.flatnonzero(resources)
    coreset_map = resources[: nonzero[-1] + 1] if nonzero.size else resources[:0]
    return coreset_map


def _populate_csirs_resource_map(
    compressed_rb_count,
    first_rb,
    rb_stride,
    modCompRbParam,
    beta,
    qamScaler,
    np,
    idxPdu,
    symbol,
    flow,
    mask,
) -> None:
    """Populate or merge CSI-RS PRB masks and preserve the existing collision warning and scaler test."""
    for prb_index in range(compressed_rb_count):
        physical_rb = first_rb + (2 * prb_index if rb_stride else prb_index)
        current = modCompRbParam[physical_rb][symbol][flow]
        combined_mask = mask.copy()
        if (
            int(current["chanType"][0]) == 4
            and current["scaler"][0] - beta * qamScaler[0] < 1e-05
        ):
            combined_mask = np.logical_or(combined_mask, current["reMask"][0]).astype(
                np.uint8
            )
        elif int(current["nMask"]) > 0:
            warnings.warn(
                "Existing PRB is occupied by data incompatible with CSIRS compression",
                RuntimeWarning,
            )
        current["nMask"] = 1
        current["udIqWidth"] = 1
        current["reMask"][0, :] = combined_mask
        current["scaler"][0] = beta * qamScaler[0]
        current["csf"][0] = 1
        current["chanType"][0] = 4
        current["pduIdx"] = idxPdu


def genFhMsgParams(
    FAPIpdu: list[Any], table: Any, carrier: Any, Xtf_remap: Any | None = None
):
    np = _import_numpy()
    if Xtf_remap is not None and hasattr(Xtf_remap, "detach"):
        # Fronthaul message construction is scalar control-plane bookkeeping;
        # make its device boundary explicit instead of invoking Tensor.numpy().
        Xtf_remap = Xtf_remap.detach().cpu().numpy()
    Xtf_remap = (
        np.asarray(Xtf_remap, dtype=np.float64)
        if Xtf_remap is not None
        else np.zeros((carrier.N_sc, 14), dtype=np.float64)
    )
    if Xtf_remap.size == 0:
        Xtf_remap = np.zeros((carrier.N_sc, 14), dtype=np.float64)

    qamScaler = np.array(
        [
            2 / math.sqrt(2),
            4 / math.sqrt(10),
            8 / math.sqrt(42),
            16 / math.sqrt(170),
            32 / math.sqrt(682),
        ],
        dtype=np.float64,
    ) / math.sqrt(2)
    from aerial_lls.csirs.configuration_tables import getCsirsConfig

    row2nPort, _ = getCsirsConfig()
    csirs_ports = [
        row2nPort[int(pdu.Row) - 1]
        for pdu in FAPIpdu
        if getattr(pdu, "type", None) == "csirs"
    ]
    maxPorts = max([int(getattr(carrier, "numTxPort", 1)), *csirs_ports])
    modCompRbParam = _allocate_modcomp_resource_map(carrier, maxPorts, np)
    fhMsgParams = []

    # MATLAB genFhMsgParams: main PDU loop.
    for idxPdu, pdu in enumerate(FAPIpdu, start=1):
        pdu_type = getattr(pdu, "type", None)
        if pdu_type == "ssb":
            _add_ssb_messages(
                np=np,
                pdu=pdu,
                idxPdu=idxPdu,
                carrier=carrier,
                qamScaler=qamScaler,
                modCompRbParam=modCompRbParam,
                fhMsgParams=fhMsgParams,
            )
            continue
        if pdu_type == "csirs":
            _add_csirs_messages(
                np=np,
                pdu=pdu,
                idxPdu=idxPdu,
                table=table,
                carrier=carrier,
                row2nPort=row2nPort,
                qamScaler=qamScaler,
                modCompRbParam=modCompRbParam,
                fhMsgParams=fhMsgParams,
            )
            continue
        if pdu_type == "pdcch":
            _add_pdcch_messages(
                np=np,
                pdu=pdu,
                idxPdu=idxPdu,
                carrier=carrier,
                qamScaler=qamScaler,
                modCompRbParam=modCompRbParam,
                fhMsgParams=fhMsgParams,
            )
            continue
        if pdu_type != "pdsch":
            continue
        _add_pdsch_messages(
            Xtf_remap=Xtf_remap,
            pdu=pdu,
            np=np,
            modCompRbParam=modCompRbParam,
            qamScaler=qamScaler,
            idxPdu=idxPdu,
            fhMsgParams=fhMsgParams,
        )

    modCompList = _build_modcomp_list(np, modCompRbParam, carrier)
    return fhMsgParams, modCompRbParam, modCompList


def _add_csirs_messages(
    np: Any,
    pdu: Any,
    idxPdu: int,
    table: Any,
    carrier: Any,
    row2nPort: Any,
    qamScaler: Any,
    modCompRbParam: list[Any],
    fhMsgParams: list[Any],
) -> None:
    """Translate the MATLAB ``case 'csirs'`` fronthaul branch."""

    row = int(pdu.Row)
    n_port = int(row2nPort[row - 1])
    sim_ctrl = _sim_ctrl()
    compression = n_port >= int(sim_ctrl.nPort_enable_csirs_compression)
    pairs = _table_row(table.csirsLocTable.KBarLBar, row)
    group_indices = (
        np.asarray(_table_row(table.csirsLocTable.CDMGroupIndices, row))
        .reshape(-1)
        .astype(int)
    )
    k_prime = (
        np.asarray(_table_row(table.csirsLocTable.KPrime, row)).reshape(-1).astype(int)
    )
    l_prime = (
        np.asarray(_table_row(table.csirsLocTable.LPrime, row)).reshape(-1).astype(int)
    )

    cdm_type = int(pdu.CDMType)
    if cdm_type not in range(4):
        raise ValueError("CDMType is not supported")
    cdm_length = (1, 2, 4, 8)[cdm_type]
    density = int(pdu.FreqDensity)
    if density == 0:
        rho, gen_even = 0.5, True
    elif density == 1:
        rho, gen_even = 0.5, False
    elif density == 2:
        rho, gen_even = 1.0, None
    elif density == 3:
        rho, gen_even = 3.0, None
    else:
        raise ValueError("FreqDensity is not supported")

    freq_bits = np.asarray([int(bit) for bit in f"{int(pdu.FreqDomain):012b}"][::-1])
    if row == 1:
        ki = np.flatnonzero(freq_bits[:4])
    elif row == 2:
        ki = np.flatnonzero(freq_bits[:12])
    elif row == 4:
        ki = 4 * np.flatnonzero(freq_bits[:3])
    else:
        ki = 2 * np.flatnonzero(freq_bits[:6])

    start_rb = int(pdu.StartRB)
    n_rb = int(pdu.NrOfRBs)
    if rho == 0.5:
        rb_stride = 1
        parity_matches = (gen_even and start_rb % 2 == 0) or (
            not gen_even and start_rb % 2 == 1
        )
        first_rb = start_rb if parity_matches else start_rb + 1
        compressed_rb_count = (
            math.ceil(n_rb / 2) if parity_matches else math.floor(n_rb / 2)
        )
    else:
        rb_stride = 0
        first_rb = start_rb
        compressed_rb_count = n_rb

    remap_port = _csirs_port_resource_remap(
        np=np,
        carrier=carrier,
        pdu=pdu,
        n_port=n_port,
        row=row,
        pairs=pairs,
        ki=ki,
        l_prime=l_prime,
        k_prime=k_prime,
        group_indices=group_indices,
        cdm_length=cdm_length,
    )

    # ``Xtf_remap`` is supplied by the CSI-RS/PDSCH generators. MATLAB builds a
    # private copy here, so FH bookkeeping must not mutate the remap serialized
    # later by saveTV_FAPI.

    if int(pdu.CSIType) == 2:
        return
    beta = 10 ** (((float(pdu.powerControlOffsetSS) - 1) * 3) / 20)
    _append_csirs_fronthaul_messages(
        np=np,
        fhMsgParams=fhMsgParams,
        carrier=carrier,
        modCompRbParam=modCompRbParam,
        qamScaler=qamScaler,
        idxPdu=idxPdu,
        n_port=n_port,
        remap_port=remap_port,
        first_rb=first_rb,
        compressed_rb_count=compressed_rb_count,
        beta=beta,
        rb_stride=rb_stride,
        compression=compression,
    )


def _table_row(values: Any, row: int):
    return values[row - 1]


def _sim_ctrl():
    from aerial_lls.runtime.configuration_context import SimCtrl

    if SimCtrl is None:
        raise RuntimeError("Global SimCtrl has not been initialized")
    return SimCtrl


def _add_ssb_messages(
    np: Any,
    pdu: Any,
    idxPdu: int,
    carrier: Any,
    qamScaler: Any,
    modCompRbParam: list[Any],
    fhMsgParams: list[Any],
) -> None:
    from aerial_lls.ssb.genSsbIdx import genSsbIdx

    start_symbol = int(pdu.nSSBStartSymbol)
    start_prb_value = float(pdu.SsbOffsetPointA) / 2 ** int(carrier.mu)
    start_prb = math.floor(start_prb_value)
    prb_fraction = start_prb_value - start_prb
    n_prb = 20 + math.ceil(
        float(pdu.ssbSubcarrierOffset) / 2 ** int(carrier.mu) / 12 + prb_fraction
    )
    indices = genSsbIdx(carrier.N_ID_CELL)
    flat_ssb_map = np.zeros(240 * 4, dtype=np.uint8)
    flat_ssb_map[indices.pss_idx] = 1
    flat_ssb_map[indices.sss_idx] = 2
    flat_ssb_map[indices.dmrs_idx] = 3
    flat_ssb_map[indices.qam_idx] = 3
    ssb_map = flat_ssb_map.reshape((240, 4), order="F")
    sc_offset_value = (
        float(pdu.ssbSubcarrierOffset) / 2 ** int(carrier.mu) + prb_fraction * 12
    )
    sc_offset = int(round(sc_offset_value))
    if abs(sc_offset - sc_offset_value) > 1e-9:
        raise ValueError("SSB subcarrier offset is not integral")
    if sc_offset > 0:
        trailing = (12 - sc_offset) % 12
        ssb_map = np.vstack(
            (
                np.zeros((sc_offset, 4), dtype=np.uint8),
                ssb_map,
                np.zeros((trailing, 4), dtype=np.uint8),
            )
        )
    if ssb_map.shape[0] != n_prb * 12:
        raise ValueError("SSB modulation-compression map has inconsistent PRB size")

    beta_pss = 1.0 if int(pdu.betaPss) == 0 else 10 ** (3 / 20)
    if int(pdu.betaPss) not in (0, 1):
        raise ValueError(f"Unknown value for betaPss: {pdu.betaPss}")
    beta_sss = 1.0
    rb_messages = []
    for local_symbol in range(4):
        for local_prb in range(n_prb):
            labels = ssb_map[12 * local_prb : 12 * (local_prb + 1), local_symbol]
            if not np.any(labels):
                continue
            has_pss = bool(np.any(labels == 1))
            has_sss = bool(np.any(labels == 2))
            has_qpsk = bool(np.any(labels == 3))
            records = _ssb_prb_modulation_records(
                qamScaler=qamScaler,
                np=np,
                has_pss=has_pss,
                labels=labels,
                beta_pss=beta_pss,
                has_sss=has_sss,
                has_qpsk=has_qpsk,
                beta_sss=beta_sss,
            )
            for mask, scaler, iq_width, csf in records:
                rb_messages.append(
                    (
                        start_symbol + local_symbol,
                        start_prb + local_prb,
                        mask.astype(np.uint8),
                        float(scaler),
                        iq_width,
                        csf,
                    )
                )

            entry = modCompRbParam[start_prb + local_prb][start_symbol + local_symbol][
                0
            ]
            entry["pduIdx"] = idxPdu
            _populate_ssb_prb_modulation_map(
                qamScaler=qamScaler,
                has_pss=has_pss,
                entry=entry,
                labels=labels,
                beta_pss=beta_pss,
                has_sss=has_sss,
                has_qpsk=has_qpsk,
                beta_sss=beta_sss,
            )

    previous = None
    current = None
    for symbol, rb, mask, scaler, iq_width, csf in rb_messages:
        key = (symbol, iq_width, mask.tobytes(), scaler, csf)
        if key == previous:
            current.numPrbc += 1
        else:
            current = initFhMsgParams(1, 4)
            current.startSymbolid = symbol
            current.portIdx = 0
            current.startPrbc = rb
            current.numPrbc = 1
            current.udIqWidth = iq_width
            current.reMask = mask
            current.modCompScaler = scaler
            current.csf = csf
            fhMsgParams.append(current)
            previous = key


def _set_ssb_map(entry: dict[str, Any], records: list[Any], iq_width: int) -> None:
    entry["nMask"] = len(records)
    entry["udIqWidth"] = iq_width
    for index, (mask, scaler, csf) in enumerate(records):
        entry["reMask"][index, :] = mask
        entry["scaler"][index] = scaler
        entry["csf"][index] = csf
        entry["chanType"][index] = 1


def _add_pdcch_messages(
    np: Any,
    pdu: Any,
    idxPdu: int,
    carrier: Any,
    qamScaler: Any,
    modCompRbParam: list[Any],
    fhMsgParams: list[Any],
) -> None:
    start_rb = int(pdu.BWPStart)
    start_sym = int(pdu.StartSymbolIndex)
    n_sym = int(pdu.DurationSymbols)
    bundle_size = int(pdu.RegBundleSize)
    interleave_size = int(pdu.InterleaverSize)
    shift_index = int(pdu.ShiftIndex)
    interleaved = int(pdu.CceRegMappingType)
    coreset_map = _pdcch_coreset_resource_map(np, pdu)
    n_cce = int(np.sum(coreset_map)) * n_sym
    c_value = n_cce * 6 / (bundle_size * max(1, interleave_size))
    if interleaved and abs(round(c_value) - c_value) > 0.001:
        raise ValueError("PDCCH: C is not an integer")
    if not interleaved:
        bundle_size = 6

    n_bundle = int(n_cce * 6 / bundle_size)
    n_bundle_phy = int(len(coreset_map) * n_sym * 6 / bundle_size)
    bundles_per_rb6 = int(6 * n_sym / bundle_size)
    bundle_table, bundle_map = _pdcch_reg_bundle_tables(
        np=np,
        n_bundle=n_bundle,
        coreset_map=coreset_map,
        bundles_per_rb6=bundles_per_rb6,
        interleaved=interleaved,
        interleave_size=interleave_size,
        c_value=c_value,
        shift_index=shift_index,
    )

    rb_per_bundle = int(bundle_size / n_sym)
    dmrs_mask = np.asarray([0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0], dtype=np.uint8)
    data_mask = 1 - dmrs_mask
    for dci in list(pdu.DCI)[: int(pdu.numDlDci)]:
        beta = 10 ** (float(dci.powerControlOffsetSSProfileNR) / 20)
        used_bundles = _pdcch_used_physical_bundles(
            np=np,
            n_bundle_phy=n_bundle_phy,
            dci=dci,
            bundle_size=bundle_size,
            bundle_table=bundle_table,
            bundle_map=bundle_map,
        )

        for symbol in range(start_sym, start_sym + n_sym):
            rb_map = np.zeros(int(carrier.N_grid_size_mu), dtype=np.uint8)
            for bundle_index in np.flatnonzero(used_bundles):
                rb_index = start_rb + int(bundle_index) * rb_per_bundle
                rb_map[rb_index : rb_index + rb_per_bundle] = 1
                for current_rb in range(rb_index, rb_index + rb_per_bundle):
                    entry = modCompRbParam[current_rb][symbol][0]
                    entry["nMask"] = 2
                    entry["udIqWidth"] = 1
                    entry["reMask"][:, :] = np.vstack((dmrs_mask, data_mask))
                    entry["scaler"][:] = np.asarray([beta, beta]) * qamScaler[0]
                    entry["csf"][:] = 1
                    entry["chanType"][:] = 2
                    entry["pduIdx"] = idxPdu

            for block_start, block_end in _contiguous_blocks(np.flatnonzero(rb_map)):
                for mask in (dmrs_mask, data_mask):
                    message = initFhMsgParams(1, 4)
                    message.startSymbolid = symbol
                    message.startPrbc = block_start
                    message.numPrbc = block_end - block_start + 1
                    message.udIqWidth = 1
                    message.udCompMeth = 4
                    message.reMask = mask.copy()
                    message.modCompScaler = beta
                    message.portIdx = 0
                    fhMsgParams.append(message)


def _build_modcomp_list(np: Any, modCompRbParam: list[Any], carrier: Any):
    # MATLAB genFhMsgParams: final pass over modCompRbParam that coalesces
    # contiguous RBs with equivalent masks/scalers into modCompList entries.
    modCompList = []
    bw_scale = 1 / math.sqrt(carrier.N_sc)
    n_prb = int(carrier.N_grid_size_mu)
    for idxSym in range(14):
        for idxPort in range(len(modCompRbParam[0][0])):
            _append_modcomp_symbol_port_plane(
                np=np,
                n_prb=n_prb,
                idxSym=idxSym,
                idxPort=idxPort,
                bw_scale=bw_scale,
                modCompList=modCompList,
                modCompRbParam=modCompRbParam,
            )
    return modCompList


def _map_to_struct(entry: dict[str, Any], idxSym: int, idxPort: int, idxPrb: int):
    # MATLAB genFhMsgParams: materialize one modCompList struct entry.
    from aerial_lls.interop.matlab.structure import struct

    out = struct()
    out.idxSym = idxSym
    out.idxPort = idxPort
    out.idxPrb = idxPrb
    out.nPrb = 0
    out.nMask = int(entry["nMask"])
    out.udIqWidth = int(entry["udIqWidth"])
    out.reMask = entry["reMask"].copy()
    out.scaler = entry["scaler"].copy()
    out.csf = entry["csf"].copy()
    out.chanType = entry["chanType"].copy()
    out.pduIdx = int(entry["pduIdx"])
    return out


def _empty_map(np: Any):
    # MATLAB genFhMsgParams: default modCompRbParam cell value.
    return {
        "nMask": 0,
        "udIqWidth": 0,
        "reMask": np.zeros((2, 12), dtype=np.uint8),
        "scaler": np.ones(2, dtype=np.float64),
        "csf": np.ones(2, dtype=np.uint8),
        "chanType": np.zeros(2, dtype=np.uint32),
        "pduIdx": 0,
    }


def _expand_rb_bitmap(np: Any, pdu: Any):
    # MATLAB genFhMsgParams: expand resourceAlloc=0 byte bitmap to per-PRB
    # occupancy in the carrier grid.
    bits = []
    for byte in pdu.rbBitmap:
        bits.extend([(int(byte) >> shift) & 1 for shift in range(8)])
    return np.asarray(([0] * int(pdu.BWPStart) + bits)[:273], dtype=np.uint8)


def _active_ports(dmrsPorts: Any):
    # MATLAB genFhMsgParams: derive active DMRS ports from FAPI bit mask.
    return [idx for idx, bit in enumerate(list(dmrsPorts)[::-1], start=1) if int(bit)]


def _dmrs_mask(np: Any, idxPort: int):
    # MATLAB genFhMsgParams: Type-1 DMRS RE mask for the active port.
    dmrsOffset = [0, 0, 1, 1, 0, 0, 1, 1]
    if dmrsOffset[idxPort - 1] == 0:
        return np.asarray([1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0], dtype=np.uint8)
    return np.asarray([0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1], dtype=np.uint8)


def _contiguous_blocks(values: Any):
    # MATLAB genFhMsgParams: contiguous RB block extraction for FH messages.
    vals = [int(v) for v in values]
    if not vals:
        return []
    blocks = [[vals[0], vals[0]]]
    for val in vals[1:]:
        if val - blocks[-1][1] > 1:
            blocks.append([val, val])
        else:
            blocks[-1][1] = val
    return blocks


def _import_numpy() -> Any:
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install numpy to generate FH message parameters") from exc
    return np
