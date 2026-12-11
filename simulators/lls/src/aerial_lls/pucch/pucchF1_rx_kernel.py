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

"""NumPy translation of ``pucchF1_rx_kernel.m``."""

from __future__ import annotations

from dataclasses import dataclass as _dataclass

import numpy as np

from aerial_lls.interop.matlab.structure import struct


def _at(values, index):
    return np.asarray(values).reshape(-1)[index].item()


def _null_output():
    return struct(
        SinrDB=-99.0,
        InterfDB=99.0,
        RSRP=-99.0,
        RSSI=-99.0,
        HarqValues=np.asarray([]),
        NumHarq=0,
        SRindication=0,
        SRconfidenceLevel=1,
        HarqconfidenceLevel=1,
        taEstMicroSec=0.0,
    )


def _occ(table, count, index):
    matrix = np.asarray(table[int(count) - 1])
    if matrix.ndim == 0:
        if int(index) != 0:
            raise IndexError("length-one OCC supports only index zero")
        return matrix.reshape(1)
    return matrix[int(index), :].reshape(-1)


def _time_filters(tables, n_sym, hopping):
    w = tables.Wt
    if hopping:
        mapping = {
            4: (np.ones((1, 1)), np.ones((1, 1))),
            5: (np.ones((1, 1)), np.ones((2, 1)) / 2),
            6: (np.ones((2, 1)) / 2, np.ones((1, 2))),
            7: (w[1], w[1]),
            8: (w[0], w[0]),
            9: (w[0], w[3]),
            10: (w[3], w[2]),
            11: (w[3], w[5]),
            12: (w[4], w[4]),
            13: (w[4], w[7]),
            14: (w[7], w[6]),
        }
        return mapping[int(n_sym)]
    return {
        4: w[0],
        5: w[3],
        6: w[4],
        7: w[7],
        8: w[8],
        9: w[9],
        10: w[10],
        11: w[11],
        12: w[12],
        13: w[13],
        14: w[14],
    }[int(n_sym)]


@_dataclass(frozen=True, slots=True)
class _PucchF1SymbolLayout:
    """Symbol counts shared by format-one hop despreading and interpolation."""

    n_sym: int
    n_data: int
    n_dmrs: int
    data_first: int
    dmrs_first: int
    data_second: int
    dmrs_second: int


def _despread_pucch_f1_user_symbols(
    tables,
    common,
    layout: _PucchF1SymbolLayout,
    cs0,
    dmrs,
    data,
    hopping,
    occ_index,
    centered,
    ramps,
):
    """Remove the user cyclic shift and time-domain cover codes using the existing hop boundaries."""
    shifts = (common[: layout.n_sym] + cs0) % 12
    user_dmrs = np.empty_like(dmrs)
    user_data = np.empty_like(data)
    if hopping:
        dmrs_occ1 = _occ(tables.tOCC_cell, layout.dmrs_first, occ_index)
        dmrs_occ2 = _occ(tables.tOCC_cell, layout.dmrs_second, occ_index)
        data_occ1 = _occ(tables.tOCC_cell, layout.data_first, occ_index)
        data_occ2 = _occ(tables.tOCC_cell, layout.data_second, occ_index)
        for i in range(layout.n_dmrs):
            code = (
                dmrs_occ1[i]
                if i < layout.dmrs_first
                else dmrs_occ2[i - layout.dmrs_first]
            )
            user_dmrs[:, i, :] = (
                centered[:, i, :] * np.conj(code * ramps[:, shifts[2 * i]])[:, None]
            )
        for i in range(layout.n_data):
            code = (
                data_occ1[i]
                if i < layout.data_first
                else data_occ2[i - layout.data_first]
            )
            user_data[:, i, :] = (
                data[:, i, :] * np.conj(code * ramps[:, shifts[2 * i + 1]])[:, None]
            )
    else:
        dmrs_occ = _occ(tables.tOCC_cell, layout.n_dmrs, occ_index)
        data_occ = _occ(tables.tOCC_cell, layout.n_data, occ_index)
        for i in range(layout.n_dmrs):
            user_dmrs[:, i, :] = (
                centered[:, i, :]
                * np.conj(dmrs_occ[i] * ramps[:, shifts[2 * i]])[:, None]
            )
        for i in range(layout.n_data):
            user_data[:, i, :] = (
                data[:, i, :]
                * np.conj(data_occ[i] * ramps[:, shifts[2 * i + 1]])[:, None]
            )
    return (user_dmrs, user_data)


def _equalize_pucch_f1_user_data(
    tables, hopping, layout: _PucchF1SymbolLayout, n_rx, user_dmrs, center, user_data
):
    """Apply the existing hop-specific time/frequency filters and accumulate antenna contributions in order."""
    rsrp_sum = 0.0
    frequency = np.asarray(tables.Wf)
    if hopping:
        (wt_first, wt_second) = _time_filters(tables, layout.n_sym, True)
        first_h = np.empty((12, layout.data_first, n_rx), complex)
        for antenna in range(n_rx):
            average = np.mean(
                user_dmrs[:, : layout.dmrs_first, antenna], axis=1
            ) * np.conj(center)
            rsrp_sum += abs(np.mean(average)) ** 2
            first_h[:, :, antenna] = (
                frequency @ user_dmrs[:, : layout.dmrs_first, antenna] @ wt_first
            )
        first_h *= np.conj(center)[:, None, None]
        qam = np.sum(user_data[:, : layout.data_first, :] * np.conj(first_h))
        second_h = np.empty((12, layout.data_second, n_rx), complex)
        for antenna in range(n_rx):
            average = np.mean(
                user_dmrs[:, layout.dmrs_first :, antenna], axis=1
            ) * np.conj(center)
            rsrp_sum += abs(np.mean(average)) ** 2
            second_h[:, :, antenna] = (
                frequency @ user_dmrs[:, layout.dmrs_first :, antenna] @ wt_second
            )
        second_h *= np.conj(center)[:, None, None]
        qam += np.sum(user_data[:, layout.data_first :, :] * np.conj(second_h))
        rsrp_db = 10 * np.log10(rsrp_sum / n_rx / 2)
    else:
        wt = _time_filters(tables, layout.n_sym, False)
        estimate = np.empty((12, layout.n_data, n_rx), complex)
        for antenna in range(n_rx):
            average = np.mean(user_dmrs[:, :, antenna], axis=1) * np.conj(center)
            rsrp_sum += abs(np.mean(average)) ** 2
            estimate[:, :, antenna] = frequency @ user_dmrs[:, :, antenna] @ wt
        estimate *= np.conj(center)[:, None, None]
        qam = np.sum(user_data * np.conj(estimate))
        rsrp_db = 10 * np.log10(rsrp_sum / n_rx)
    return (qam, rsrp_db)


def _decode_pucch_f1_harq_sr(qam, threshold, n_bits, sr_flag, timing):
    """Resolve HARQ bits, scheduling requests, confidence, and timing using the existing DTX threshold policy."""
    confidence = int((abs(qam) ** 2 - threshold) / abs(qam) ** 2 < 0.1)
    sr = 0
    bits = np.asarray([], dtype=int)
    if abs(qam) ** 2 <= threshold:
        if n_bits:
            bits = np.full(n_bits, 2, dtype=int)
        timing = 0.0
    elif n_bits == 0:
        sr = int(qam.real > 0)
    else:
        sr = sr_flag
        if n_bits == 2:
            bits = np.asarray([qam.real <= 0, qam.imag <= 0], dtype=int)
        else:
            bits = np.asarray([((1 - 1j) * qam).real <= 0], dtype=int)
    padded = np.zeros(2, dtype=int)
    padded[:n_bits] = bits
    return (confidence, sr, padded, timing)


def pucchF1_rx_kernel(nRxAnt, tables, dynamic, outputs, grpIdx):
    group = int(grpIdx) - 1
    n_rx = int(nRxAnt)
    n_sym = int(dynamic.nSym[group])
    n_data = int(dynamic.nSym_data[group])
    n_dmrs = int(dynamic.nSym_dmrs[group])
    start = int(dynamic.startSym[group])
    first = int(dynamic.startPrb[group]) + int(dynamic.BWPStart[group])
    second = int(dynamic.secondHopPrb[group]) + int(dynamic.BWPStart[group])
    hopping = bool(dynamic.freqHopFlag[group])
    group_hopping = bool(dynamic.groupHopFlag[group])
    u = np.asarray(dynamic.u[group], dtype=int).reshape(-1)
    common = np.asarray(dynamic.csCommon[group], dtype=int).reshape(-1)
    scs = float(dynamic.scs)
    n_uci = int(dynamic.nUciInGrp[group])
    if hopping:
        data_first = int(dynamic.nSymDataFirstHop[group])
        sym_first = int(dynamic.nSymFirstHop[group])
        dmrs_first = int(dynamic.nSymDMRSFirstHop[group])
        data_second = int(dynamic.nSymDataSecondHop[group])
        dmrs_second = int(dynamic.nSymDMRSSecondHop[group])
    else:
        data_first = sym_first = dmrs_first = data_second = dmrs_second = 0
    layout = _PucchF1SymbolLayout(
        n_sym=n_sym,
        n_data=n_data,
        n_dmrs=n_dmrs,
        data_first=data_first,
        dmrs_first=dmrs_first,
        data_second=data_second,
        dmrs_second=dmrs_second,
    )
    grid = np.asarray(dynamic.Xtf)
    grid = grid if grid.ndim == 3 else grid[:, :, None]
    if hopping:
        received = np.concatenate(
            (
                grid[12 * first : 12 * (first + 1), start : start + sym_first, :n_rx],
                grid[
                    12 * second : 12 * (second + 1),
                    start + sym_first : start + n_sym,
                    :n_rx,
                ],
            ),
            axis=1,
        )
    else:
        received = grid[12 * first : 12 * (first + 1), start : start + n_sym, :n_rx]
    dmrs = received[:, 0::2, :][:, :n_dmrs, :].copy()
    data = received[:, 1::2, :][:, :n_data, :].copy()
    rssi_temp = float(np.mean(np.abs(dmrs) ** 2))
    rssi_db = 10 * np.log10(rssi_temp * n_rx * 12)
    rssi_squared = rssi_temp**2
    alpha = 31 / 3 if n_rx <= 2 else 23.5 if n_rx <= 5 else 370 / 4
    base = np.asarray(tables.rBase)
    center = np.asarray(tables.s).reshape(-1)
    ramps = np.asarray(tables.csPhaseRamp)
    sequence = base[:, u[0]]
    centered = np.empty_like(dmrs)
    if hopping:
        data[:, :data_first, :] *= np.conj(sequence)[:, None, None]
        centered[:, :dmrs_first, :] = (
            dmrs[:, :dmrs_first, :]
            * np.conj(sequence)[:, None, None]
            * center[:, None, None]
        )
        if group_hopping:
            sequence = base[:, u[1]]
        data[:, data_first:, :] *= np.conj(sequence)[:, None, None]
        centered[:, dmrs_first:, :] = (
            dmrs[:, dmrs_first:, :]
            * np.conj(sequence)[:, None, None]
            * center[:, None, None]
        )
    else:
        centered = dmrs * np.conj(sequence)[:, None, None] * center[:, None, None]
        data *= np.conj(sequence)[:, None, None]
    for uci in range(n_uci):
        n_bits = int(_at(dynamic.bitLenHarq[group], uci))
        cs0 = int(_at(dynamic.cs0[group], uci))
        output_index = int(_at(dynamic.uciOutputIdx[group], uci)) - 1
        occ_index = int(_at(dynamic.timeDomainOccIdx[group], uci))
        threshold = float(_at(dynamic.DTXthreshold[group], uci))
        sr_flag = int(_at(dynamic.srFlag[group], uci))
        if n_bits == 0 and (not sr_flag):
            outputs[output_index] = _null_output()
            continue
        (user_dmrs, user_data) = _despread_pucch_f1_user_symbols(
            tables=tables,
            common=common,
            layout=layout,
            cs0=cs0,
            dmrs=dmrs,
            data=data,
            hopping=hopping,
            occ_index=occ_index,
            centered=centered,
            ramps=ramps,
        )
        threshold = max(
            threshold * alpha * rssi_squared**0.94 / n_uci ** (5.25 / 12), 1e-16
        )
        correlation = np.sum(
            np.conj(np.conj(center[:-1, None, None]) * user_dmrs[:-1, :, :])
            * (np.conj(center[1:, None, None]) * user_dmrs[1:, :, :])
        ) / (n_rx * 11 * n_dmrs)
        timing = -1000000.0 * np.angle(correlation) / (2 * np.pi * scs)
        isolated = np.einsum("ij,jka->ika", np.asarray(tables.W_noiseIso), user_dmrs)
        noise = float(
            np.sum(np.abs(isolated) ** 2) / (n_dmrs * n_rx * int(tables.noiseDim))
        )
        noise_db = 10 * np.log10(noise)
        signal = rssi_temp - noise
        snr = -65.6 if signal <= 0 else 10 * np.log10(abs(signal)) - noise_db
        snr = float(np.clip(snr, -65.6, 65.6))
        (qam, rsrp_db) = _equalize_pucch_f1_user_data(
            tables=tables,
            hopping=hopping,
            layout=layout,
            n_rx=n_rx,
            user_dmrs=user_dmrs,
            center=center,
            user_data=user_data,
        )
        (confidence, sr, padded, timing) = _decode_pucch_f1_harq_sr(
            qam=qam, threshold=threshold, n_bits=n_bits, sr_flag=sr_flag, timing=timing
        )
        outputs[output_index] = struct(
            taEstMicroSec=timing,
            SinrDB=snr,
            InterfDB=noise_db,
            RSRP=rsrp_db,
            RSSI=rssi_db,
            HarqValues=padded,
            NumHarq=n_bits,
            SRindication=sr,
            SRconfidenceLevel=confidence,
            HarqconfidenceLevel=confidence,
        )
    return outputs


__all__ = ["pucchF1_rx_kernel"]
