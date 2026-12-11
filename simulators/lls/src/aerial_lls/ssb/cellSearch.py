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

"""Complete structural translation of ``ssb/cellSearch.m``."""

from __future__ import annotations

import importlib

import numpy as np

from aerial_lls.interop.matlab.structure import struct

_LP_FILTER = None


def cellSearch(rxSamp, Nfft):
    global _LP_FILTER
    n_sc_pss, n_sc_ssb = 127, 240
    if _LP_FILTER is None:
        # Python-native equiripple replacement boundary; deterministic windowed
        # sinc with the same pass/stop band edges.
        taps = 129
        cutoff = ((np.ceil(n_sc_pss / 2) + n_sc_ssb / 2) / 2) / (Nfft / 2)
        n = np.arange(taps) - (taps - 1) / 2
        _LP_FILTER = cutoff * np.sinc(cutoff * n) * np.hamming(taps)
        _LP_FILTER /= np.sum(_LP_FILTER)
    samples = np.asarray(rxSamp)
    n_samp, n_ant = samples.shape
    references = np.column_stack(
        [_required("aerial_lls.ssb.build_pss", "build_pss")(i) for i in range(3)]
    )
    pss_time = np.zeros((240, 3), dtype=complex)
    for i in range(3):
        padded = np.concatenate((np.zeros(56), references[:, i], np.zeros(57)))
        pss_time[:, i] = np.sqrt(240) * np.fft.ifft(np.fft.fftshift(padded))
    filtered = []
    target_length = int(np.ceil(n_samp * 240 / Nfft))
    for ant in range(n_ant):
        value = np.convolve(samples[:, ant], _LP_FILTER, mode="same")
        positions = np.linspace(0, value.size - 1, target_length)
        filtered.append(
            np.interp(positions, np.arange(value.size), value.real)
            + 1j * np.interp(positions, np.arange(value.size), value.imag)
        )
    y2 = np.column_stack(filtered)
    detected = None
    for start in range(max(0, y2.shape[0] - 240)):
        correlations, peaks, antennas = [], [], []
        for pss in range(3):
            ratios, raw = [], []
            for _ant in range(n_ant):
                # Preserve source's use of nAnt rather than idxAnt (MAT-012).
                segment = y2[start : start + 240, n_ant - 1]
                peak = abs(np.vdot(pss_time[:, pss], segment))
                raw.append(peak)
                ratios.append(peak / np.sqrt(np.sum(abs(segment) ** 2)))
            ant = int(np.argmax(ratios))
            correlations.append(ratios[ant])
            peaks.append(raw[ant])
            antennas.append(ant)
        pss = int(np.argmax(correlations))
        if correlations[pss] > 4 and detected is None:
            detected = (pss, peaks[pss], correlations[pss], antennas[pss], start)
    if detected is None:
        return struct(pssDetected=0)
    pss_idx, pss_peak, pss_ratio, pss_ant, pss_sample = detected
    len_cp = int(Nfft / 4096 * 288)
    len_sym = Nfft + len_cp
    ssb_start = int(np.floor((pss_sample + 1) * Nfft / 240) - len_cp)
    block = samples[ssb_start : ssb_start + 4 * len_sym]
    tf = np.zeros((240, 4, n_ant), dtype=complex)
    for sym in range(4):
        for ant in range(n_ant):
            time = block[sym * len_sym + len_cp : sym * len_sym + len_cp + Nfft, ant]
            freq = np.sqrt(1 / Nfft) * np.fft.fftshift(np.fft.fft(time, Nfft))
            tf[:, sym, ant] = freq[Nfft // 2 - 120 : Nfft // 2 + 120]
    sss_rx = tf[56:183, 2, pss_ant]
    norm = np.sum(abs(sss_rx) ** 2)
    correlations = np.array(
        [abs(np.vdot(build_sss2(i, pss_idx), sss_rx)) for i in range(336)]
    )
    sss_idx = int(np.argmax(correlations))
    sss_peak = correlations[sss_idx]
    return struct(
        pssDetected=1,
        pssIdx=pss_idx,
        pssPeak=pss_peak,
        pssRatio=pss_ratio,
        pssAnt=pss_ant + 1,
        pssSampIdx=pss_sample + 1,
        sssPeak=sss_peak,
        sssRatio=sss_peak / np.sqrt(norm),
        sssIdx=sss_idx,
        nCellId=pss_idx + sss_idx * 3,
    )


def build_sss2(N_id1, N_id2):
    x0 = np.zeros(127, dtype=int)
    x1 = np.zeros(127, dtype=int)
    x0[:7] = [1, 0, 0, 0, 0, 0, 0]
    x1[:7] = x0[:7]
    for n in range(120):
        x0[n + 7] = (x0[n + 4] + x0[n]) % 2
        x1[n + 7] = (x1[n + 1] + x1[n]) % 2
    x0, x1 = 1 - 2 * x0, 1 - 2 * x1
    m0 = 15 * (N_id1 // 112) + 5 * N_id2
    m1 = N_id1 % 112
    return x0[(np.arange(127) + m0) % 127] * x1[(np.arange(127) + m1) % 127]


def _required(module, name):
    return getattr(importlib.import_module(module), name)
