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

"""Translation of ``pxsch/dlTxBf.m`` owned by the PDSCH implementation."""

from typing import Any as _Any

import numpy as np
import torch

from aerial_lls.common.beamforming import (
    _allocated_prgs,
    _groups,
    _mask,
    _prg_rows,
    _srs_entry,
    _zf,
)
from aerial_lls.runtime.layout import reshape_fortran


def _apply_channel_matrix_downlink_weights_numpy(
    downlink_channels: _Any,
    pdus: _Any,
    ue_group: _Any,
    signal: np.ndarray,
    allocation_mask: np.ndarray,
) -> None:
    """Compute and apply downlink weights from the per-user channel matrices."""
    channel_matrices = []
    antenna_counts = []
    for pdu_index in ue_group.idxPdu:
        channel = np.asarray(downlink_channels[pdus[pdu_index].idxUE].chanMatrix).T
        channel_matrices.append(channel)
        antenna_counts.append(channel.shape[1])
    weights = _zf(np.concatenate(channel_matrices, axis=1))
    source = signal[allocation_mask, :].copy()
    for user_index, port_count in enumerate(ue_group.nPortPerUe):
        antenna_slice = slice(
            sum(antenna_counts[:user_index]),
            sum(antenna_counts[:user_index]) + port_count,
        )
        port_indices = np.arange(
            sum(ue_group.nPortPerUe[:user_index]),
            sum(ue_group.nPortPerUe[:user_index]) + port_count,
        )
        signal[np.ix_(allocation_mask, port_indices)] = (
            source @ weights[antenna_slice, :].T
        )


def _accumulate_srs_downlink_user_weights_numpy(
    ue_group: _Any,
    channel_estimates: list[np.ndarray],
    signal: np.ndarray,
    resource_rows: np.ndarray,
    source: np.ndarray,
    weights: np.ndarray,
) -> None:
    """Accumulate each user contribution into the cleared SRS-weighted PRG rows."""
    for user_index, port_count in enumerate(ue_group.nPortPerUe):
        antenna_slice = slice(
            sum(
                (
                    channel_estimate.shape[2]
                    for channel_estimate in channel_estimates[:user_index]
                )
            ),
            sum(
                (
                    channel_estimate.shape[2]
                    for channel_estimate in channel_estimates[:user_index]
                )
            )
            + port_count,
        )
        port_indices = np.arange(
            sum(ue_group.nPortPerUe[:user_index]),
            sum(ue_group.nPortPerUe[:user_index]) + port_count,
        )
        signal[resource_rows, :] += source[:, port_indices] @ weights[antenna_slice, :]


def _apply_channel_matrix_downlink_weights_torch(
    downlink_channels: _Any,
    pdus: _Any,
    input_grid: torch.Tensor,
    ue_group: _Any,
    signal: torch.Tensor,
    allocation_mask: torch.Tensor,
) -> None:
    """Compute and apply downlink weights from the per-user channel matrices."""
    channel_matrices = []
    antenna_counts = []
    for pdu_index in ue_group.idxPdu:
        channel = torch.as_tensor(
            np.asarray(downlink_channels[pdus[pdu_index].idxUE].chanMatrix).T,
            dtype=input_grid.dtype,
            device=input_grid.device,
        )
        if channel.ndim == 1:
            channel = channel.reshape(-1, 1)
        channel_matrices.append(channel)
        antenna_counts.append(channel.shape[1])
    weights = _zf_torch(torch.cat(channel_matrices, dim=1))
    source = signal[allocation_mask].clone()
    for user_index, port_count in enumerate(ue_group.nPortPerUe):
        antenna_slice = slice(
            sum(antenna_counts[:user_index]),
            sum(antenna_counts[:user_index]) + port_count,
        )
        port_slice = slice(
            sum(ue_group.nPortPerUe[:user_index]),
            sum(ue_group.nPortPerUe[:user_index]) + port_count,
        )
        signal[allocation_mask, port_slice] = source @ weights[antenna_slice].transpose(
            0, 1
        )


def _apply_srs_downlink_prg_batches_torch(
    input_grid: torch.Tensor,
    row_groups: dict[int, list[tuple[int, np.ndarray]]],
    channel_estimates: torch.Tensor,
    signal: torch.Tensor,
) -> None:
    """Solve and apply SRS weights for batches of equally sized PRG row groups."""
    for prg_row_entries in row_groups.values():
        prg_indices = torch.as_tensor(
            [entry[0] for entry in prg_row_entries],
            dtype=torch.long,
            device=input_grid.device,
        )
        resource_rows = torch.as_tensor(
            np.stack([entry[1] for entry in prg_row_entries]),
            dtype=torch.long,
            device=input_grid.device,
        )
        weights = _zf_torch(channel_estimates[prg_indices])
        source = signal[resource_rows]
        signal[resource_rows] = torch.matmul(source[..., : weights.shape[-2]], weights)


def dlTxBf(Xtf, pduList, srsState, pdschTable, Chan_DL, SimCtrl):
    if not SimCtrl.enableDlTxBf:
        return Xtf
    if isinstance(Xtf, torch.Tensor):
        return _dlTxBf_torch(
            Xtf=Xtf,
            pduList=pduList,
            srsState=srsState,
            pdschTable=pdschTable,
            Chan_DL=Chan_DL,
            SimCtrl=SimCtrl,
        )
    groups, bwp, prg = _groups(pduList, "pdsch", pdschTable)
    n_re, n_sym, n_ant = np.asarray(Xtf).shape
    signal = np.asarray(Xtf).reshape((-1, n_ant), order="F")
    for group in groups:
        pdu = pduList[group.idxPdu[0]]
        mask = _mask(n_re, n_sym, pdu)
        if not SimCtrl.enableSrsState:
            _apply_channel_matrix_downlink_weights_numpy(
                downlink_channels=Chan_DL,
                pdus=pduList,
                ue_group=group,
                signal=signal,
                allocation_mask=mask,
            )
        else:
            channels = [
                np.asarray(
                    _srs_entry(
                        srsState,
                        pduList[index].RNTI,
                        SimCtrl.BfKnownChannel,
                    ).Hest
                )
                for index in group.idxPdu
            ]
            h = np.concatenate(channels, axis=2)
            for prg_index in _allocated_prgs(pdu, prg):
                rows = _prg_rows(
                    prg_index=prg_index,
                    prg_size=prg,
                    bwp_size=bwp,
                    start_symbol=pdu.StartSymbolIndex,
                    n_symbols=pdu.NrOfSymbols,
                    n_re=n_re,
                )
                weights = _zf(np.squeeze(h[prg_index, :, :]))
                source = signal[rows, :].copy()
                signal[rows, :] = 0
                _accumulate_srs_downlink_user_weights_numpy(
                    ue_group=group,
                    channel_estimates=channels,
                    signal=signal,
                    resource_rows=rows,
                    source=source,
                    weights=weights,
                )
    # MATLAB uses an undefined ``n_rxAnt`` here; the observable intended size
    # is the input antenna count.
    return signal.reshape((n_re, n_sym, n_ant), order="F") * np.sqrt(n_ant)


def _dlTxBf_torch(Xtf, pduList, srsState, pdschTable, Chan_DL, SimCtrl):
    groups, bwp, prg = _groups(pduList, "pdsch", pdschTable)
    n_re, n_sym, n_ant = Xtf.shape
    signal = reshape_fortran(Xtf, (n_re * n_sym, n_ant))
    for group in groups:
        pdu = pduList[group.idxPdu[0]]
        mask = torch.as_tensor(
            _mask(n_re, n_sym, pdu), dtype=torch.bool, device=Xtf.device
        )
        if not SimCtrl.enableSrsState:
            _apply_channel_matrix_downlink_weights_torch(
                downlink_channels=Chan_DL,
                pdus=pduList,
                input_grid=Xtf,
                ue_group=group,
                signal=signal,
                allocation_mask=mask,
            )
        else:
            channels = [
                torch.as_tensor(
                    _srs_entry(
                        srsState,
                        pduList[index].RNTI,
                        SimCtrl.BfKnownChannel,
                    ).Hest,
                    dtype=Xtf.dtype,
                    device=Xtf.device,
                )
                for index in group.idxPdu
            ]
            packed = torch.cat(channels, dim=2)
            row_groups = {}
            for prg_index in _allocated_prgs(pdu, prg):
                rows = _prg_rows(
                    prg_index=prg_index,
                    prg_size=prg,
                    bwp_size=bwp,
                    start_symbol=pdu.StartSymbolIndex,
                    n_symbols=pdu.NrOfSymbols,
                    n_re=n_re,
                )
                row_groups.setdefault(len(rows), []).append((int(prg_index), rows))
            # Every PRG is independent and the per-UE slices together form
            # the complete port matrix.  Solve and apply equalizers in a
            # batched operation instead of launching one solve plus several
            # indexed matmuls per PRG.
            _apply_srs_downlink_prg_batches_torch(
                input_grid=Xtf,
                row_groups=row_groups,
                channel_estimates=packed,
                signal=signal,
            )
    return reshape_fortran(signal, (n_re, n_sym, n_ant)) * float(n_ant) ** 0.5


def _zf_torch(channel):
    if channel.ndim == 1:
        channel = channel.reshape(-1, 1)
    hermitian = channel.conj().transpose(-2, -1)
    try:
        return torch.linalg.solve(hermitian @ channel, hermitian)
    except torch.linalg.LinAlgError:
        # Delay/angle thresholding can erase an SRS port at low SNR. Use the
        # minimum-norm precoder for rank-deficient PRGs.
        return torch.linalg.pinv(channel)


__all__ = ["dlTxBf"]
