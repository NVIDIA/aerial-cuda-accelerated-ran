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

"""NumPy translation of ``pucchF3_rx_kernel.m``."""

from __future__ import annotations

import math

import numpy as np

from aerial_lls.common.low_papr import LowPaprSeqGen
from aerial_lls.fec.simplex import FecRmObj
from aerial_lls.interop.matlab.structure import struct
from aerial_lls.pucch.PucchF34UciDeMultiplexing import PucchF34UciDeMultiplexing
from aerial_lls.runtime.numerical_policy import active_fidelity_mode
from aerial_lls.sim.runsim.uplink_transmitter import csiP2PayloadSizeCalc


def _filter_channel(channel, prb, tables):
    n_dmrs, n_rx = channel.shape[1:]
    if prb <= 3:
        matrix = getattr(tables, f"W{prb}")
        if active_fidelity_mode() == "fast":
            return np.einsum("ij,jka->ika", matrix, channel, optimize=True)
        for symbol in range(n_dmrs):
            for antenna in range(n_rx):
                channel[:, symbol, antenna] = matrix @ channel[:, symbol, antenna]
        return channel
    blocks = math.ceil(prb / 4)
    matrix = tables.W4
    for symbol in range(n_dmrs):
        for antenna in range(n_rx):
            source_vector = channel[:, symbol, antenna].copy()
            for block in range(blocks):
                skip = (blocks * 4 - prb) * 12 if block == blocks - 1 else 0
                source = 48 * block - skip
                target = 48 * block
                stop = min(target + 48, 12 * prb)
                value = matrix @ source_vector[source : source + 48]
                channel[target:stop, symbol, antenna] = value[skip:48]
    return channel


def _decode(llr, a, e, threshold, noise, mode):
    from aerial_lls.runtime.configuration_context import SimCtrl

    polar = []
    crc = 0
    if a < 12:
        decoded, confidence = FecRmObj(0, e, a)(llr)
        factor = np.clip(0.2 * np.sqrt(64 / e) * np.sqrt(a / 4), 0.1, 0.8)
        dtx = int(bool(mode) and (noise == 0 or confidence < factor * threshold))
        return decoded.reshape(-1), dtx, crc, polar
    if SimCtrl.alg.useNrUCIDecode:
        raise NotImplementedError("nrUCIDecode is a 5G Toolbox-only validation branch")
    from aerial_lls.fec.polar.uci_reference.uciSegPolarDecode import uciSegPolarDecode

    decoded, crc, buffers = uciSegPolarDecode(
        A_seg=a, E_seg=e, listLength=int(SimCtrl.alg.listLength), uciSegLLRs=llr
    )
    polar.append(buffers)
    return np.asarray(decoded).reshape(-1), 0, int(crc), polar


def _apply_interpolation_pf3(channel_estimates, data_symbols, dmrs_symbols):
    """Linearly interpolate two PUCCH-F3 DMRS estimates in time.

    Symbol positions are local to one hop.  Values outside the two DMRS
    positions are linearly extrapolated, matching the MATLAB test branch.
    """

    estimates = [np.asarray(value, dtype=np.complex128) for value in channel_estimates]
    data_symbols = np.asarray(data_symbols, dtype=np.float64).reshape(-1)
    dmrs_symbols = np.asarray(dmrs_symbols, dtype=np.float64).reshape(-1)
    if len(estimates) != 2 or dmrs_symbols.size != 2:
        raise ValueError(
            "PUCCH-F3 time interpolation requires two DMRS symbols per hop"
        )
    denominator = dmrs_symbols[1] - dmrs_symbols[0]
    if denominator == 0:
        raise ValueError("PUCCH-F3 DMRS symbol positions must be distinct")

    interpolated = []
    for symbol in data_symbols:
        coefficient_0 = (dmrs_symbols[1] - symbol) / denominator
        coefficient_1 = (symbol - dmrs_symbols[0]) / denominator
        interpolated.append(coefficient_0 * estimates[0] + coefficient_1 * estimates[1])
    return interpolated


def _extract_pucch_f3_received_symbols(
    prb, start_prb, bwp, n_sym, hopping, grid, start, n_rx, second
):
    """Extract the existing contiguous or two-hop received symbol allocation."""
    width = 12 * prb
    first_sc = 12 * (start_prb + bwp)
    first_symbols = n_sym // 2
    if hopping:
        received = np.concatenate(
            (
                grid[first_sc : first_sc + width, start : start + first_symbols, :n_rx],
                grid[
                    12 * (second + bwp) : 12 * (second + bwp) + width,
                    start + first_symbols : start + n_sym,
                    :n_rx,
                ],
            ),
            axis=1,
        )
    else:
        received = grid[first_sc : first_sc + width, start : start + n_sym, :n_rx]
    return (width, received)


def _estimate_pucch_f3_dmrs_channel(
    tables, common, n_sym, width, n_dmrs, y_dmrs, dmrs_set, add_dmrs, u, v, prb
):
    """Despread DMRS sequences and apply the existing frequency-domain channel filter."""
    shifts = common[:n_sym] % 12
    phase = np.arange(width) * 2 * np.pi / 12
    x_dmrs = np.empty((width, n_dmrs), complex)
    channel = np.empty_like(y_dmrs)
    for index, symbol in enumerate(dmrs_set):
        first_hop = index == 0 and (not add_dmrs) or (index < 2 and add_dmrs)
        hop = 0 if first_hop else 1
        sequence = LowPaprSeqGen(
            width, u[min(hop, len(u) - 1)], v[min(hop, len(v) - 1)]
        )
        x_dmrs[:, index] = sequence * np.exp(1j * shifts[symbol] * phase)
        channel[:, index, :] = y_dmrs[:, index, :] * np.conj(x_dmrs[:, index])[:, None]
    channel = _filter_channel(channel, prb, tables)
    return (x_dmrs, channel)


def _equalize_pucch_f3_symbols(
    n_data, width, SimCtrl, n_dmrs, data_set, dmrs_set, noise, y_data, channel
):
    """Equalize data using the existing fixed-hop or interpolated DMRS policy."""
    data_first = n_data // 2
    equalized = np.empty((width, n_data), complex)
    mode = int(SimCtrl.alg.TdiModePf3)
    if mode == 2 and n_dmrs == 4:
        dmrs_first = n_dmrs // 2
        hop_symbols = data_first + dmrs_first
        first_estimates = [channel[:, index, :] for index in range(dmrs_first)]
        second_estimates = [
            channel[:, index + dmrs_first, :] for index in range(n_dmrs - dmrs_first)
        ]
        first_data_symbols = data_set[:data_first]
        second_data_symbols = data_set[data_first:] - hop_symbols
        first_dmrs_symbols = dmrs_set[:dmrs_first]
        second_dmrs_symbols = dmrs_set[dmrs_first:] - hop_symbols
        interpolated_first = _apply_interpolation_pf3(
            first_estimates, first_data_symbols, first_dmrs_symbols
        )
        interpolated_second = _apply_interpolation_pf3(
            second_estimates, second_data_symbols, second_dmrs_symbols
        )
        interpolated = interpolated_first + interpolated_second
        for symbol, estimate in enumerate(interpolated):
            power = np.sum(np.abs(estimate) ** 2, axis=1)
            coefficient = (1 + noise) / (power + noise)
            equalized[:, symbol] = coefficient * np.sum(
                np.conj(estimate) * y_data[:, symbol, :], axis=1
            )
    else:
        equalized = _equalize_pucch_f3_fixed_hops(
            n_dmrs=n_dmrs,
            channel=channel,
            n_data=n_data,
            noise=noise,
            y_data=y_data,
            mode=mode,
            data_first=data_first,
            equalized=equalized,
        )
    return equalized


def _demap_pucch_f3_equalized_symbols(n_data, e1, e2, noise, pi2, width, equalized):
    """Apply the existing IDFT and QPSK or pi-over-two BPSK LLR scaling, including zero-noise propagation."""
    values = np.concatenate(
        [np.sqrt(width) * np.fft.ifft(equalized[:, symbol]) for symbol in range(n_data)]
    )
    total = e1 + e2
    scrambled = np.empty(total)
    if noise == 0 and (not pi2):
        # Forced-zero MATLAB propagation through the DFT path leaves the
        # imaginary LLR at the two real FFT bins (0 and N/2) equal to
        # zero; all other 0/0 results are NaN.
        scrambled.fill(np.nan)
        scrambled[1::width] = 0.0
    elif pi2:
        rotated = 2 / np.sqrt(2) * (1 - 1j) * values / noise
        scrambled[0::2] = rotated[0::2].real
        scrambled[1::2] = rotated[1::2].imag
    else:
        scaled = 2 * values / noise
        scrambled[0::2] = scaled.real
        scrambled[1::2] = scaled.imag
    return (total, scrambled)


def _pucch_f3_primary_detection_statuses(a1, harq, crc1, csi1):
    """Resolve the existing HARQ and CSI detection statuses for the primary decoded segment."""
    if a1 < 12:
        harq_status = csi1_status = csi2_status = 4
    else:
        harq_status = 1 + crc1 if harq else 2
        csi1_status = 1 + crc1 if csi1 else 2
        csi2_status = 5
    return (harq_status, csi1_status, csi2_status)


def _equalize_pucch_f3_fixed_hops(
    n_dmrs, channel, n_data, noise, y_data, mode, data_first, equalized
):
    """Equalize with the existing per-hop channel selections and exact or vectorized data-symbol reduction."""
    first_channel = (
        np.mean(channel[:, :2, :], axis=1)
        if mode == 1 and n_dmrs == 4
        else channel[:, 0, :]
    )
    if n_dmrs == 1:
        second_channel = first_channel
    elif n_dmrs == 2:
        second_channel = channel[:, 1, :]
    else:
        second_channel = (
            np.mean(channel[:, 2:4, :], axis=1) if mode == 1 else channel[:, 2, :]
        )
    if active_fidelity_mode() == "fast":
        estimates = np.repeat(first_channel[:, None, :], n_data, axis=1)
        estimates[:, data_first:, :] = second_channel[:, None, :]
        power = np.sum(np.abs(estimates) ** 2, axis=2)
        coefficient = (1 + noise) / (power + noise)
        equalized = coefficient * np.sum(np.conj(estimates) * y_data, axis=2)
    else:
        for symbol in range(n_data):
            estimate = first_channel if symbol < data_first else second_channel
            power = np.sum(np.abs(estimate) ** 2, axis=1)
            coefficient = (1 + noise) / (power + noise)
            equalized[:, symbol] = coefficient * np.sum(
                np.conj(estimate) * y_data[:, symbol, :], axis=1
            )
    return equalized


def pucchF3_rx_kernel(nRxAnt, tables, dynamic, outputs):
    from aerial_lls.runtime.configuration_context import SimCtrl

    n_rx = int(nRxAnt)
    grid = np.asarray(dynamic.Xtf)
    grid = grid if grid.ndim == 3 else grid[:, :, None]
    for uci in range(int(dynamic.nGrps)):
        bwp = int(dynamic.BWPStart[uci])
        start_prb = int(dynamic.startPrb[uci])
        second = int(dynamic.secondHopPrb[uci])
        start = int(dynamic.startSym[uci])
        n_sym = int(dynamic.nSym[uci])
        prb = int(dynamic.prbSize[uci])
        hopping = bool(dynamic.freqHopFlag[uci])
        _unused_group_hopping = bool(dynamic.groupHopFlag[uci])
        _unused_sequence_hopping = bool(dynamic.sequenceHopFlag[uci])
        add_dmrs = int(dynamic.addDmrsFlag[uci])
        pi2 = int(dynamic.pi2Bpsk[uci])
        n_data = int(dynamic.nSymData[uci])
        n_dmrs = int(dynamic.nSymDmrs[uci])
        data_set = np.asarray(dynamic.SetSymData[uci], dtype=int)
        dmrs_set = np.asarray(dynamic.SetSymDmrs[uci], dtype=int)
        output_index = int(dynamic.uciOutputIdx[uci]) - 1
        u = np.asarray(dynamic.u[uci], dtype=int).reshape(-1)
        v = np.asarray(dynamic.v[uci], dtype=int).reshape(-1)
        common = np.asarray(dynamic.csCommon[uci], dtype=int)
        e1 = int(dynamic.E_seg1[uci])
        e2 = int(dynamic.E_seg2[uci])
        a1 = int(dynamic.A_seg1[uci])
        threshold = float(dynamic.DTXthreshold[uci])
        harq = int(dynamic.BitLenHarq[uci])
        sr = int(dynamic.BitLenSr[uci])
        csi1 = int(dynamic.BitLenCsiPart1[uci])
        rank_offset = int(dynamic.rankBitOffset[uci])
        rank_size = int(dynamic.rankBitSize[uci])
        scs = float(dynamic.scs)
        width, received = _extract_pucch_f3_received_symbols(
            prb=prb,
            start_prb=start_prb,
            bwp=bwp,
            n_sym=n_sym,
            hopping=hopping,
            grid=grid,
            start=start,
            n_rx=n_rx,
            second=second,
        )
        y_dmrs = received[:, dmrs_set, :]
        y_data = received[:, data_set, :]
        rssi_energy = np.sum(np.abs(y_dmrs) ** 2, axis=0)
        rssi_db = 10 * np.log10(np.sum(np.mean(rssi_energy, axis=0)))
        x_dmrs, channel = _estimate_pucch_f3_dmrs_channel(
            tables=tables,
            common=common,
            n_sym=n_sym,
            width=width,
            n_dmrs=n_dmrs,
            y_dmrs=y_dmrs,
            dmrs_set=dmrs_set,
            add_dmrs=add_dmrs,
            u=u,
            v=v,
            prb=prb,
        )
        rsrp = float(np.mean(np.abs(channel) ** 2))
        rsrp_db = 10 * np.log10(rsrp)
        residual = y_dmrs - x_dmrs[:, :, None] * channel
        noise = float(np.mean(np.abs(residual) ** 2))
        noise_db = 10 * np.log10(noise) + 0.5
        snr_db = rsrp_db - noise_db
        correlation = np.sum(np.conj(channel[:-1, :, :]) * channel[1:, :, :]) / (
            n_rx * (width - 1) * n_dmrs
        )
        timing = -1000000.0 * np.angle(correlation) / (2 * np.pi * scs)
        equalized = _equalize_pucch_f3_symbols(
            n_data=n_data,
            width=width,
            SimCtrl=SimCtrl,
            n_dmrs=n_dmrs,
            data_set=data_set,
            dmrs_set=dmrs_set,
            noise=noise,
            y_data=y_data,
            channel=channel,
        )
        total, scrambled = _demap_pucch_f3_equalized_symbols(
            n_data=n_data,
            e1=e1,
            e2=e2,
            noise=noise,
            pi2=pi2,
            width=width,
            equalized=equalized,
        )
        sequence = np.asarray(dynamic.randomSeqScrm[uci], dtype=np.int64).reshape(-1)[
            :total
        ]
        llr = (1 - 2 * sequence) * scrambled
        (llr1, llr2) = PucchF34UciDeMultiplexing(
            nSym=n_sym,
            nSym_dmrs=n_dmrs,
            pi2Bpsk=pi2,
            nSymUci=width,
            E_seq1=e1,
            E_seq2=e2,
            descrmLLRArr=llr,
        )
        (decoded1, dtx, crc1, polar) = _decode(
            llr=llr1,
            a=a1,
            e=e1,
            threshold=threshold,
            noise=noise,
            mode=SimCtrl.alg.dtxModePf3,
        )
        harq_status, csi1_status, csi2_status = _pucch_f3_primary_detection_statuses(
            a1=a1, harq=harq, crc1=crc1, csi1=csi1
        )
        decoded2 = np.asarray([])
        a2 = 0
        if e2 > 0:
            rank = sum(
                (int(decoded1[rank_offset + bit]) * 2**bit for bit in range(rank_size))
            )
            a2 = csiP2PayloadSizeCalc(rank)
            (decoded2, _, crc2, polar2) = _decode(
                llr=llr2, a=a2, e=e2, threshold=threshold, noise=noise, mode=0
            )
            polar.extend(polar2)
            if a2 >= 12:
                csi2_status = 1 + crc2
        if dtx:
            timing = 0.0
            decoded1 = np.full(decoded1.shape, 2)
            decoded2 = np.full(decoded2.shape, 2)
            harq_status = csi1_status = csi2_status = 3
        clamp = lambda value: float(np.fmin(np.fmax(value, -99), 99))
        output = struct(
            uciSeg1=decoded1,
            uciSeg2=decoded2,
            HarqValues=decoded1[:harq] if harq else np.asarray([]),
            SrValues=decoded1[harq : harq + sr] if sr else np.asarray([]),
            CsiP1Values=decoded1[harq + sr : harq + sr + csi1]
            if csi1
            else np.asarray([]),
            CsiP2Values=decoded2,
            NumHarq=a1,
            E_seg1=e1,
            descrmLLR=llr,
            descrmLLRSeq1=llr1,
            descrmLLRSeq2=llr2,
            SinrDB=clamp(snr_db),
            RSRP=clamp(rsrp_db),
            RSSI=clamp(rssi_db),
            InterfDB=clamp(noise_db),
            DTX=dtx,
            taEstMicroSec=timing,
            HarqDetectionStatus=harq_status,
            CsiPart1DetectionStatus=csi1_status,
            CsiPart2DetectionStatus=csi2_status,
            polarInterBuffers=polar,
        )
        outputs[output_index] = output
    return outputs


__all__ = ["pucchF3_rx_kernel"]
