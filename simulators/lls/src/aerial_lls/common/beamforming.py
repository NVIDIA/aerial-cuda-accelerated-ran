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

"""Line-faithful uplink receive beamforming from ``nr_matlab/pxsch/ulRxBf.m``."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch

from aerial_lls.common.pxsch.allocation import derive_alloc_main
from aerial_lls.common.pxsch.dmrs import derive_dmrs_main


def _groups(pdu_list, pdu_type, table):
    """Build MATLAB-style UEG metadata shared by UL and DL beamforming."""

    bwp_size = 273
    prg_size = 2
    groups_by_index = {}
    for pdu_index, pdu in enumerate(pdu_list):
        if getattr(pdu, "type", None) != pdu_type:
            continue
        if not groups_by_index:
            bwp_size = int(pdu.BWPSize)
            prg_size = int(pdu.prgSize)
        group_index = int(pdu.idxUeg)
        group = groups_by_index.setdefault(
            group_index,
            SimpleNamespace(idxPdu=[], nlUeg=0, nPortPerUe=[]),
        )
        dmrs = derive_dmrs_main(pdu, table)
        alloc = derive_alloc_main(pdu, dmrs)
        group.idxPdu.append(pdu_index)
        group.nlUeg += int(pdu.nrOfLayers)
        group.nPortPerUe.append(len(alloc.portIdx))
    return (
        [groups_by_index[index] for index in sorted(groups_by_index)],
        bwp_size,
        prg_size,
    )


def _mask(n_re, n_sym, pdu):
    """Return MATLAB-column-order rows occupied by one PXSCH allocation."""

    mask = np.zeros((int(n_re), int(n_sym)), dtype=bool)
    re_start = int(pdu.rbStart) * 12
    re_end = re_start + int(pdu.rbSize) * 12
    sym_start = int(pdu.StartSymbolIndex)
    sym_end = sym_start + int(pdu.NrOfSymbols)
    mask[re_start:re_end, sym_start:sym_end] = True
    return mask.reshape(-1, order="F")


def _allocated_prgs(pdu, prg_size):
    allocated_prbs = np.arange(
        int(pdu.rbStart), int(pdu.rbStart) + int(pdu.rbSize), dtype=np.int64
    )
    return np.unique(allocated_prbs // int(prg_size))


def _prg_rows(prg_index, prg_size, bwp_size, start_symbol, n_symbols, n_re):
    re_start = int(prg_index) * int(prg_size) * 12
    re_end = min(
        (int(prg_index) + 1) * int(prg_size) * 12, int(bwp_size) * 12, int(n_re)
    )
    return np.concatenate(
        [
            np.arange(re_start, re_end, dtype=np.int64) + symbol * int(n_re)
            for symbol in range(int(start_symbol), int(start_symbol) + int(n_symbols))
        ]
    )


def _srs_entry(srs_state, rnti, known_channel):
    state = srs_state[f"rnti_{int(rnti)}"]
    return state.srsOutput_noNoise if int(known_channel) else state.srsOutput


def _zf(channel):
    """Match MATLAB ``inv(H' * H) * H'`` zero-forcing weights."""

    channel = np.asarray(channel)
    if channel.ndim == 1:
        channel = channel.reshape(-1, 1)
    hermitian = channel.conj().T
    return np.linalg.solve(hermitian @ channel, hermitian)


def _uplink_beamforming_pusch_groups(pduList):
    """Group PUSCH PDUs by their existing UE-group indices without copying them."""
    pusch_pdus = [pdu for pdu in pduList if pdu.type == "pusch"]
    groups: list[list[object]] = []
    for pdu in pusch_pdus:
        index = int(pdu.idxUeg)
        while len(groups) <= index:
            groups.append([])
        groups[index].append(pdu)
    return groups


def ulRxBf(Xtf, Xtf_noNoise, pduList, srsState, puschTable, Chan_UL, SimCtrl):
    if not int(getattr(SimCtrl, "enableUlRxBf", 0)):
        return Xtf, Xtf_noNoise
    if isinstance(Xtf, torch.Tensor):
        return _ulRxBf_torch(
            Xtf=Xtf,
            Xtf_noNoise=Xtf_noNoise,
            pduList=pduList,
            srsState=srsState,
            puschTable=puschTable,
            Chan_UL=Chan_UL,
            SimCtrl=SimCtrl,
        )

    groups = _uplink_beamforming_pusch_groups(pduList)

    noisy = np.asarray(Xtf)
    clean = np.asarray(Xtf_noNoise)
    n_re, n_sym, n_ant = noisy.shape
    noisy_2d = noisy.reshape(n_re * n_sym, n_ant, order="F").copy()
    clean_2d = clean.reshape(n_re * n_sym, n_ant, order="F").copy()

    for group in groups:
        if not group:
            continue
        first = group[0]
        mask = np.zeros((n_re, n_sym), dtype=bool)
        re_start = int(first.rbStart) * 12
        re_end = re_start + int(first.rbSize) * 12
        sym_start = int(first.StartSymbolIndex)
        sym_end = sym_start + int(first.NrOfSymbols)
        mask[re_start:re_end, sym_start:sym_end] = True
        mask_flat = mask.reshape(-1, order="F")

        port_counts = []
        for pdu in group:
            dmrs = derive_dmrs_main(pdu, puschTable)
            port_counts.append(len(derive_alloc_main(pdu, dmrs).portIdx))

        if not int(getattr(SimCtrl, "enableSrsState", 0)):
            channels = []
            antenna_counts = []
            for pdu in group:
                channel = np.asarray(Chan_UL[int(pdu.idxUE)].chanMatrix).T
                channels.append(channel)
                antenna_counts.append(channel.shape[1])
            packed_channel = np.concatenate(channels, axis=1)
            weights = (
                np.linalg.inv(packed_channel.conj().T @ packed_channel)
                @ packed_channel.conj().T
            )
            source_noisy = noisy_2d[mask_flat, :].copy()
            source_clean = clean_2d[mask_flat, :].copy()
            antenna_offset = port_offset = 0
            for antenna_count, port_count in zip(
                antenna_counts, port_counts, strict=True
            ):
                ue_weights = weights[antenna_offset : antenna_offset + port_count, :].T
                noisy_2d[mask_flat, port_offset : port_offset + port_count] = (
                    source_noisy @ ue_weights
                )
                clean_2d[mask_flat, port_offset : port_offset + port_count] = (
                    source_clean @ ue_weights
                )
                antenna_offset += antenna_count
                port_offset += port_count
        else:
            _apply_srs_prg_weights(
                noisy=noisy_2d,
                clean=clean_2d,
                group=group,
                port_counts=port_counts,
                srs_state=srsState,
                first=first,
                n_re=n_re,
                n_sym=n_sym,
                control=SimCtrl,
            )

    output_ports = int(SimCtrl.CellConfigPorts)
    return (
        noisy_2d[:, :output_ports].reshape(n_re, n_sym, output_ports, order="F"),
        clean_2d[:, :output_ports].reshape(n_re, n_sym, output_ports, order="F"),
    )


def _ulRxBf_torch(Xtf, Xtf_noNoise, pduList, srsState, puschTable, Chan_UL, SimCtrl):
    """Tensor-resident UL receive beamforming for PUSCH groups."""

    groups = _uplink_beamforming_pusch_groups(pduList)
    n_re, n_sym, n_ant = Xtf.shape
    noisy = Xtf.permute(1, 0, 2).reshape(n_re * n_sym, n_ant).clone()
    clean = Xtf_noNoise.permute(1, 0, 2).reshape(n_re * n_sym, n_ant).clone()
    for group in groups:
        if not group:
            continue
        first = group[0]
        mask = torch.zeros((n_re, n_sym), dtype=torch.bool, device=Xtf.device)
        mask[
            int(first.rbStart) * 12 : (int(first.rbStart) + int(first.rbSize)) * 12,
            int(first.StartSymbolIndex) : int(first.StartSymbolIndex)
            + int(first.NrOfSymbols),
        ] = True
        mask_flat = mask.T.reshape(-1)
        port_counts = [
            len(derive_alloc_main(pdu, derive_dmrs_main(pdu, puschTable)).portIdx)
            for pdu in group
        ]
        if not int(getattr(SimCtrl, "enableSrsState", 0)):
            channels = [
                torch.as_tensor(
                    np.asarray(Chan_UL[int(pdu.idxUE)].chanMatrix).T,
                    dtype=Xtf.dtype,
                    device=Xtf.device,
                )
                for pdu in group
            ]
            antenna_counts = [channel.shape[1] for channel in channels]
            packed = torch.cat(channels, dim=1)
            hermitian = packed.conj().T
            weights = torch.linalg.solve(hermitian @ packed, hermitian)
            source_noisy, source_clean = (
                noisy[mask_flat].clone(),
                clean[mask_flat].clone(),
            )
            antenna_offset = port_offset = 0
            for antenna_count, port_count in zip(
                antenna_counts, port_counts, strict=True
            ):
                ue_weights = weights[antenna_offset : antenna_offset + port_count].T
                noisy[mask_flat, port_offset : port_offset + port_count] = (
                    source_noisy @ ue_weights
                )
                clean[mask_flat, port_offset : port_offset + port_count] = (
                    source_clean @ ue_weights
                )
                antenna_offset += antenna_count
                port_offset += port_count
        else:
            _apply_srs_prg_weights_torch(
                noisy=noisy,
                clean=clean,
                group=group,
                port_counts=port_counts,
                srs_state=srsState,
                first=first,
                n_re=n_re,
                n_sym=n_sym,
                control=SimCtrl,
            )
    ports = int(SimCtrl.CellConfigPorts)
    return (
        noisy[:, :ports].reshape(n_sym, n_re, ports).permute(1, 0, 2),
        clean[:, :ports].reshape(n_sym, n_re, ports).permute(1, 0, 2),
    )


def _apply_srs_prg_weights_torch(
    noisy, clean, group, port_counts, srs_state, first, n_re, n_sym, control
) -> None:
    device, dtype = noisy.device, noisy.dtype
    estimates, antenna_counts = [], []
    for pdu in group:
        state = srs_state[f"rnti_{int(pdu.RNTI)}"]
        output = (
            state.srsOutput_noNoise
            if int(getattr(control, "BfKnownChannel", 0))
            else state.srsOutput
        )
        estimate = torch.as_tensor(output.Hest, dtype=dtype, device=device)
        estimates.append(estimate)
        antenna_counts.append(estimate.shape[2])
    packed = torch.cat(estimates, dim=2)
    prg_size = int(first.prgSize)
    prgs = sorted(
        {
            prb // prg_size
            for prb in range(int(first.rbStart), int(first.rbStart) + int(first.rbSize))
        }
    )
    for prg in prgs:
        channel = packed[prg]
        if channel.ndim == 1:
            channel = channel.reshape(-1, 1)
        hermitian = channel.conj().T
        weights = torch.linalg.solve(hermitian @ channel, hermitian)
        rows = []
        for symbol in range(
            int(first.StartSymbolIndex),
            int(first.StartSymbolIndex) + int(first.NrOfSymbols),
        ):
            re_start = prg * prg_size * 12
            re_end = min((prg + 1) * prg_size * 12, n_re)
            rows.extend(range(re_start + symbol * n_re, re_end + symbol * n_re))
        indices = torch.tensor(rows, dtype=torch.long, device=device)
        source_noisy, source_clean = noisy[indices].clone(), clean[indices].clone()
        antenna_offset = port_offset = 0
        for antenna_count, port_count in zip(antenna_counts, port_counts, strict=True):
            ue_weights = weights[antenna_offset : antenna_offset + port_count].T
            noisy[indices, port_offset : port_offset + port_count] = (
                source_noisy @ ue_weights
            )
            clean[indices, port_offset : port_offset + port_count] = (
                source_clean @ ue_weights
            )
            antenna_offset += antenna_count
            port_offset += port_count


def _apply_srs_prg_weights(
    noisy, clean, group, port_counts, srs_state, first, n_re, n_sym, control
) -> None:
    estimates = []
    antenna_counts = []
    for pdu in group:
        state = srs_state[f"rnti_{int(pdu.RNTI)}"]
        output = (
            state.srsOutput_noNoise
            if int(getattr(control, "BfKnownChannel", 0))
            else state.srsOutput
        )
        estimate = np.asarray(output.Hest)
        estimates.append(estimate)
        antenna_counts.append(estimate.shape[2])
    packed = np.concatenate(estimates, axis=2)
    prg_size = int(first.prgSize)
    allocated_prbs = np.arange(
        int(first.rbStart), int(first.rbStart) + int(first.rbSize)
    )
    for prg in np.unique(allocated_prbs // prg_size):
        channel = np.asarray(packed[int(prg), :, :])
        if channel.ndim == 1:
            channel = channel.reshape(-1, 1)
        weights = np.linalg.inv(channel.conj().T @ channel) @ channel.conj().T
        re_start = int(prg) * prg_size * 12
        re_end = min((int(prg) + 1) * prg_size * 12, n_re)
        indices = np.concatenate(
            [
                np.arange(re_start, re_end) + symbol * n_re
                for symbol in range(
                    int(first.StartSymbolIndex),
                    int(first.StartSymbolIndex) + int(first.NrOfSymbols),
                )
            ]
        )
        source_noisy = noisy[indices, :].copy()
        source_clean = clean[indices, :].copy()
        antenna_offset = port_offset = 0
        for antenna_count, port_count in zip(antenna_counts, port_counts, strict=True):
            ue_weights = weights[antenna_offset : antenna_offset + port_count, :].T
            noisy[indices, port_offset : port_offset + port_count] = (
                source_noisy @ ue_weights
            )
            clean[indices, port_offset : port_offset + port_count] = (
                source_clean @ ue_weights
            )
            antenna_offset += antenna_count
            port_offset += port_count
