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

"""NumPy translation of ``pucchF2_rx_kernel.m``."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from aerial_lls.fec.simplex import FecRmObj
from aerial_lls.interop.matlab.structure import struct
from aerial_lls.runtime.numerical_policy import active_fidelity_mode


def _filter_channel(dmrs, prb_size, tables):
    n_sym, n_rx = dmrs.shape[1:]
    full = np.zeros((12 * prb_size, n_sym, n_rx), complex)
    if prb_size <= 3:
        matrix = getattr(tables, f"W{prb_size}")
        if active_fidelity_mode() == "fast":
            return np.einsum("ij,jka->ika", matrix, dmrs, optimize=True)
        for symbol in range(n_sym):
            for antenna in range(n_rx):
                full[:, symbol, antenna] = matrix @ dmrs[:, symbol, antenna]
        return full
    blocks = math.ceil(prb_size / 4)
    matrix = tables.W4
    for symbol in range(n_sym):
        for antenna in range(n_rx):
            for block in range(blocks):
                if (block + 1) * 4 < prb_size:
                    source = 4 * block * 4
                    target = 12 * block * 4
                    skip = 0
                    stop = target + 48
                else:
                    skip = (blocks * 4 - prb_size) * 4
                    source = 4 * block * 4 - skip
                    target = 12 * block * 4
                    stop = 12 * prb_size
                value = matrix @ dmrs[source : source + 16, symbol, antenna]
                full[target:stop, symbol, antenna] = value[skip * 3 : 48]
    return full


def _decode(llr, a, e, threshold, noise_var):
    from aerial_lls.runtime.configuration_context import SimCtrl

    polar = []
    crc = 0
    if a < 12:
        decoded, confidence = FecRmObj(0, e, a)(llr)
        dtx = 0
        if SimCtrl.alg.dtxModePf2:
            factor = np.clip(0.2 * np.sqrt(64 / e) * np.sqrt(a / 4), 0.1, 0.8)
            dtx = int(noise_var == 0 or confidence < factor * threshold)
        return decoded.reshape(-1), dtx, crc, polar
    if SimCtrl.alg.useNrUCIDecode:
        raise NotImplementedError("nrUCIDecode is a 5G Toolbox-only validation branch")
    from aerial_lls.fec.polar.uci_reference.uciSegPolarDecode import uciSegPolarDecode

    decoded, crc, buffers = uciSegPolarDecode(
        A_seg=a, E_seg=e, listLength=int(SimCtrl.alg.listLength), uciSegLLRs=llr
    )
    polar.append(buffers)
    return np.asarray(decoded).reshape(-1), 0, int(crc), polar


def _extract_pucch_format2_receive_grid(
    grid: np.ndarray,
    *,
    first_subcarrier: int,
    subcarrier_count: int,
    first_symbol: int,
    symbol_count: int,
    receive_antennas: int,
    frequency_hopping: bool,
    second_hop_prb: int,
    bwp_start: int,
) -> np.ndarray:
    """Select received PUCCH symbols with the original frequency-hop layout."""
    if frequency_hopping and symbol_count > 1:
        received = np.empty((subcarrier_count, symbol_count, receive_antennas), complex)
        received[:, 0, :] = grid[
            first_subcarrier : first_subcarrier + subcarrier_count,
            first_symbol,
            :receive_antennas,
        ]
        second_hop_subcarrier = 12 * (second_hop_prb + bwp_start)
        received[:, 1, :] = grid[
            second_hop_subcarrier : second_hop_subcarrier + subcarrier_count,
            first_symbol + symbol_count - 1,
            :receive_antennas,
        ]
    else:
        received = grid[
            first_subcarrier : first_subcarrier + subcarrier_count,
            first_symbol : first_symbol + symbol_count,
            :receive_antennas,
        ]
    return received


def _map_pucch_format2_dmrs_symbols(
    dynamic: Any, group_index: int, symbol_count: int, prb_count: int
) -> np.ndarray:
    """Map stored DMRS bits into one QPSK column per received symbol."""
    columns = []
    for symbol_index, (bit_sequence, sequence_offset) in enumerate(
        (
            (
                dynamic.randomSeqDmrs1[group_index],
                int(dynamic.mStartFirstHop[group_index]),
            ),
            (
                dynamic.randomSeqDmrs2[group_index],
                int(dynamic.mStartSecondHop[group_index]),
            ),
        )
    ):
        if symbol_index >= symbol_count:
            break
        # Gold sequences are stored as unsigned bits.  Cast before the
        # MATLAB expression ``1 - 2*c`` so zeros/ones map to +1/-1
        # instead of wrapping modulo 256.
        bit_sequence = np.asarray(bit_sequence, dtype=np.int64).reshape(-1)
        selected_bits = bit_sequence[
            2 * sequence_offset : 2 * sequence_offset + 8 * prb_count
        ]
        columns.append(
            (1 - 2 * selected_bits[0::2] + 1j * (1 - 2 * selected_bits[1::2]))
            / np.sqrt(2)
        )
    # MATLAB concatenates the per-symbol column vectors before reshaping;
    # each hop therefore occupies one complete output column.
    dmrs_symbols = np.column_stack(columns)
    return dmrs_symbols


def _combine_pucch_format2_data_symbols(
    channel_estimate: np.ndarray,
    receive_grid: np.ndarray,
    subcarrier_count: int,
    symbol_count: int,
) -> np.ndarray:
    """Combine data REs in symbol and subcarrier order with the channel estimate."""
    data_indices = np.asarray(
        [
            subcarrier_index
            for subcarrier_index in range(subcarrier_count)
            if subcarrier_index % 3 != 1
        ]
    )
    data_symbols = []
    for symbol_index in range(symbol_count):
        for subcarrier in data_indices:
            data_symbols.append(
                np.vdot(
                    channel_estimate[subcarrier, symbol_index, :],
                    receive_grid[subcarrier, symbol_index, :],
                )
            )
    data_symbols = np.asarray(data_symbols)
    return data_symbols


def pucchF2_rx_kernel(numRF, tables, dynamic, outputs):
    n_rx = int(numRF)
    grid = np.asarray(dynamic.Xtf)
    grid = grid if grid.ndim == 3 else grid[:, :, None]
    for uci in range(int(dynamic.nGrps)):
        bwp = int(dynamic.BWPStart[uci])
        start_prb = int(dynamic.startPrb[uci])
        prb = int(dynamic.prbSize[uci])
        start = int(dynamic.startSym[uci])
        n_sym = int(dynamic.nSym[uci])
        hopping = bool(dynamic.freqHopFlag[uci])
        second = int(dynamic.secondHopPrb[uci])
        output_index = int(dynamic.uciOutputIdx[uci]) - 1
        e = int(dynamic.E_seg1[uci])
        a = int(dynamic.A_seg1[uci])
        threshold = float(dynamic.DTXthreshold[uci])
        harq = int(dynamic.BitLenHarq[uci])
        sr = int(dynamic.BitLenSr[uci])
        csi1 = int(dynamic.BitLenCsiPart1[uci])
        scs = float(dynamic.scs)
        first = 12 * (start_prb + bwp)
        width = 12 * prb
        received = _extract_pucch_format2_receive_grid(
            grid,
            first_subcarrier=first,
            subcarrier_count=width,
            first_symbol=start,
            symbol_count=n_sym,
            receive_antennas=n_rx,
            frequency_hopping=hopping,
            second_hop_prb=second,
            bwp_start=bwp,
        )
        rssi_energy = np.sum(np.abs(received) ** 2, axis=0)
        rssi_db = 10 * np.log10(np.sum(np.mean(rssi_energy, axis=0)))
        y_dmrs = received[1::3, :, :]
        x_dmrs = _map_pucch_format2_dmrs_symbols(
            dynamic=dynamic, group_index=uci, symbol_count=n_sym, prb_count=prb
        )
        chest = y_dmrs * np.conj(x_dmrs)[:, :, None]
        # The reference TA estimator deliberately uses only the three
        # adjacent-DMRS pairs in the first PRB (dmrsRePrb == 4).
        correlation = np.sum(np.conj(chest[:3, :, :]) * chest[1:4, :, :]) / (
            n_rx * 3 * n_sym
        )
        timing = -1000000.0 * np.angle(correlation) / (2 * np.pi * scs * 3)
        full = _filter_channel(chest, prb, tables)
        rsrp = float(np.mean(np.abs(full) ** 2))
        rsrp_db = 10 * np.log10(rsrp)
        residual = y_dmrs - x_dmrs[:, :, None] * full[1::3, :, :]
        noise_var = float(np.mean(np.abs(residual) ** 2))
        noise_db = 10 * np.log10(noise_var) - 10 * np.log10(1.75 / 3)
        snr_db = rsrp_db - noise_db
        symbols = _combine_pucch_format2_data_symbols(
            channel_estimate=full,
            receive_grid=received,
            subcarrier_count=width,
            symbol_count=n_sym,
        )
        scrambled = np.empty(e)
        if noise_var == 0 and (not np.any(symbols)):
            # MATLAB's complex 0/0 produces NaN + 0i (NumPy produces
            # NaN + NaNi), which is visible in forced-zero reference LLRs.
            scrambled[0::2] = np.nan
            scrambled[1::2] = 0.0
        else:
            scrambled[0::2] = np.real(2 * symbols / noise_var)
            scrambled[1::2] = np.imag(2 * symbols / noise_var)
        sequence = np.asarray(dynamic.randomSeqScrm[uci], dtype=np.int64).reshape(-1)[
            :e
        ]
        llr = (1 - 2 * sequence) * scrambled
        (decoded, dtx, crc, polar) = _decode(
            llr=llr, a=a, e=e, threshold=threshold, noise_var=noise_var
        )
        if a < 12:
            harq_status = csi1_status = csi2_status = 4
        else:
            harq_status = 1 + crc if harq else 2
            csi1_status = 1 + crc if csi1 else 2
            csi2_status = 5
        if dtx:
            decoded = np.full(a, 2)
            timing = 0.0
            harq_status = csi1_status = csi2_status = 3
        clamp = lambda value: float(np.fmin(np.fmax(value, -99), 99))
        output = struct(
            uciSeg1=decoded,
            HarqValues=decoded[:harq] if harq else np.asarray([]),
            SrValues=decoded[harq : harq + sr] if sr else np.asarray([]),
            CsiP1Values=decoded[harq + sr : harq + sr + csi1]
            if csi1
            else np.asarray([]),
            taEstMicroSec=timing,
            NumHarq=harq,
            E_seg1=e,
            descrmLLR=llr,
            SinrDB=clamp(snr_db),
            RSRP=clamp(rsrp_db),
            RSSI=clamp(rssi_db),
            InterfDB=clamp(noise_db),
            DTX=dtx,
            HarqDetectionStatus=harq_status,
            CsiPart1DetectionStatus=csi1_status,
            CsiPart2DetectionStatus=csi2_status,
            polarInterBuffers=polar,
        )
        outputs[output_index] = output
    return outputs


__all__ = ["pucchF2_rx_kernel"]
