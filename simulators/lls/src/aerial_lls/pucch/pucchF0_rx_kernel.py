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

"""Line-by-line NumPy translation of ``pucchF0_rx_kernel.m``."""

from __future__ import annotations

from typing import Any

import numpy as np

from aerial_lls.interop.matlab.structure import struct


def _item(values, index):
    return np.asarray(values).reshape(-1)[index].item()


def _empty_output():
    return struct(
        taEstMicroSec=0.0,
        SinrDB=-99.0,
        InterfDB=99.0,
        RSRP=-99.0,
        RSSI=-99.0,
        HarqValues=np.zeros(2),
        NumHarq=0,
        SRindication=0,
        SRconfidenceLevel=1,
        HarqconfidenceLevel=1,
    )


def _decode_pucch_f0_harq_sr(
    maximum: np.floating | float,
    threshold: np.floating | float,
    bit_length: np.integer | int,
    sr_flag: np.integer | int,
    maximum_index: np.integer | int,
) -> tuple[np.ndarray, np.integer | int]:
    """Decode the selected format-0 HARQ hypothesis and scheduling request."""
    sr = 0
    payload = np.asarray([], dtype=int)
    if maximum > threshold:
        if bit_length == 0:
            sr = 1
        elif bit_length == 1:
            if sr_flag:
                payload = np.asarray([maximum_index // 2], dtype=int)
                sr = maximum_index % 2
            else:
                payload = np.asarray([maximum_index], dtype=int)
        elif sr_flag:
            index = maximum_index
            payload = np.asarray(
                ((0, 0), (0, 0), (0, 1), (0, 1), (1, 1), (1, 1), (1, 0), (1, 0))[index]
            )
            sr = index % 2
        else:
            payload = np.asarray(((0, 0), (0, 1), (1, 1), (1, 0))[maximum_index])
    elif bit_length > 0:
        payload = np.full(bit_length, 2, dtype=int)
    return (payload, sr)


def _pucch_f0_cyclic_shift_hypotheses(
    bit_length: np.integer | int, sr_flag: np.integer | int
) -> list[int] | None:
    """List format-0 hypotheses, or skip a UCI with neither HARQ nor SR."""
    if bit_length == 0:
        if sr_flag:
            return [0]
        else:
            return None
    elif bit_length == 1:
        return [0, 3, 6, 9] if sr_flag else [0, 6]
    else:
        return [0, 1, 3, 4, 6, 7, 9, 10] if sr_flag else [0, 3, 6, 9]


def _correlate_pucch_f0_cyclic_shifts(
    tables: Any,
    n_sym: int,
    hopping: bool,
    u: np.ndarray,
    group_hopping: bool,
    received: np.ndarray,
) -> np.ndarray:
    """Correlate all twelve format-0 cyclic shifts for each received symbol."""
    base = np.asarray(tables.rBase)
    ramps = np.asarray(tables.csPhaseRamp)
    correlations = np.zeros((12, n_sym))
    if hopping:
        first_sequence = base[:, u[0]]
        second_sequence = base[:, u[1]] if group_hopping else first_sequence
        for shift in range(12):
            correlations[shift, 0] = np.sum(
                np.abs(np.conj(first_sequence * ramps[:, shift]) @ received[:, 0, :])
                ** 2
            )
            correlations[shift, 1] = np.sum(
                np.abs(np.conj(second_sequence * ramps[:, shift]) @ received[:, 1, :])
                ** 2
            )
    else:
        sequence = base[:, u[0]]
        for shift in range(12):
            projected = np.tensordot(
                np.conj(sequence * ramps[:, shift]), received, axes=(0, 0)
            )
            correlations[shift, :] = np.sum(np.abs(projected) ** 2, axis=1)
    return correlations


def pucchF0_rx_kernel(nRxAnt, tables, dynamic, outputs, grpIdx):
    """Detect one format-0 group; ``grpIdx`` retains MATLAB's one-based API."""
    group = int(grpIdx) - 1
    n_rx = int(nRxAnt)
    n_sym = int(dynamic.nSym[group])
    start_sym = int(dynamic.startSym[group])
    start_crb = int(dynamic.startPrb[group]) + int(dynamic.BWPStart[group])
    second_crb = int(dynamic.secondHopPrb[group]) + int(dynamic.BWPStart[group])
    hopping = bool(dynamic.freqHopFlag[group])
    group_hopping = bool(dynamic.groupHopFlag[group])
    u = np.asarray(dynamic.u[group], dtype=int).reshape(-1)
    common = np.asarray(dynamic.csCommon[group], dtype=int).reshape(-1)
    n_uci = int(dynamic.nUciInGrp[group])
    grid = np.asarray(dynamic.Xtf)
    if grid.ndim == 2:
        grid = grid[:, :, None]
    first_sc = 12 * start_crb
    if hopping:
        first = grid[first_sc : first_sc + 12, start_sym, :n_rx]
        second_sc = 12 * second_crb
        second = grid[second_sc : second_sc + 12, start_sym + 1, :n_rx]
        received = np.stack((first, second), axis=1)
    else:
        received = grid[first_sc : first_sc + 12, start_sym : start_sym + n_sym, :n_rx]
    symbol_energy = np.sum(np.abs(received) ** 2, axis=0)
    rssi = np.sum(np.mean(symbol_energy, axis=0))
    rssi_db = 10 * np.log10(rssi)
    correlations = _correlate_pucch_f0_cyclic_shifts(
        tables=tables,
        n_sym=n_sym,
        hopping=hopping,
        u=u,
        group_hopping=group_hopping,
        received=received,
    )
    noise_correlation = float(np.sum(correlations))
    bit_lengths = np.zeros(n_uci, dtype=int)
    sr_flags = np.zeros(n_uci, dtype=int)
    output_indices = np.zeros(n_uci, dtype=int)
    thresholds = np.zeros(n_uci)
    maxima = np.zeros(n_uci)
    maximum_indices = np.zeros(n_uci, dtype=int)
    for uci in range(n_uci):
        bit_lengths[uci] = int(_item(dynamic.bitLenHarq[group], uci))
        cs0 = int(_item(dynamic.cs0[group], uci))
        output_indices[uci] = int(_item(dynamic.uciOutputIdx[group], uci)) - 1
        thresholds[uci] = float(_item(dynamic.DTXthreshold[group], uci))
        sr_flags[uci] = int(_item(dynamic.srFlag[group], uci))
        m_cs = _pucch_f0_cyclic_shift_hypotheses(bit_lengths[uci], sr_flags[uci])
        if m_cs is None:
            outputs[output_indices[uci]] = _empty_output()
            continue
        possible = np.asarray(
            [
                sum(
                    (
                        correlations[(common[symbol] + cs0 + offset) % 12, symbol]
                        for symbol in range(n_sym)
                    )
                )
                for offset in m_cs
            ]
        )
        maximum_indices[uci] = int(np.argmax(possible))
        maxima[uci] = possible[maximum_indices[uci]]
        noise_correlation -= maxima[uci]
    beta = 7.7 / np.sqrt(n_rx * n_sym)
    for uci in range(n_uci):
        if bit_lengths[uci] == 0 and (not sr_flags[uci]):
            continue
        rsrp = maxima[uci] / n_sym / 12**2 / n_rx
        rsrp_db = 10 * np.log10(rsrp)
        threshold = noise_correlation * beta * thresholds[uci] / (12 - n_uci)
        confidence_bad = int((maxima[uci] - threshold) / maxima[uci] < 0.1)
        (payload, sr) = _decode_pucch_f0_harq_sr(
            maximum=maxima[uci],
            threshold=threshold,
            bit_length=bit_lengths[uci],
            sr_flag=sr_flags[uci],
            maximum_index=maximum_indices[uci],
        )
        padded = np.zeros(2, dtype=int)
        padded[: bit_lengths[uci]] = payload
        outputs[output_indices[uci]] = struct(
            taEstMicroSec=0.0,
            SinrDB=0.0,
            InterfDB=0.0,
            RSRP=rsrp_db,
            RSSI=rssi_db,
            NumHarq=bit_lengths[uci],
            SRindication=sr,
            SRconfidenceLevel=confidence_bad,
            HarqValues=padded,
            HarqconfidenceLevel=confidence_bad,
        )
    return outputs


__all__ = ["pucchF0_rx_kernel"]
