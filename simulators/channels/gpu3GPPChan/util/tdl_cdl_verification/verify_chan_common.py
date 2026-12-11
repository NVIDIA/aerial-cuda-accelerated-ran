# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""
Common utilities for TDL/CDL channel H5 verification (Python port of MATLAB verify_tdl.m / verify_cdl.m).
"""

import re
from collections.abc import Mapping

import h5py
import numpy as np
from typing import Tuple, Optional, Any


# 38.901 table 7.5-3 Ray offset angles
RAY_OFFSET_ANGLES = np.array([
    0.0447, -0.0447, 0.1413, -0.1413, 0.2492, -0.2492,
    0.3715, -0.3715, 0.5129, -0.5129, 0.6797, -0.6797,
    0.8844, -0.8844, 1.1481, -1.1481, 1.5195, -1.5195,
    2.1551, -2.1551
])

# TDL PDP tables from verify_tdl.m (38.141)
TDL_PDP = {
    # TS 38.141-2 V18.13.0, Tables J.2.1.2-2a, -2b and -3.
    "TDLA10": np.array([
        [0, -16.1], [4, 0], [6, -4], [8, -10.2], [16, -18.6], [18, -9.3],
        [22, -13.7], [24, -17.9], [26, -13.5], [30, -14], [40, -15.4],
        [44, -18.9], [46, -21.0], [48, -21.6], [50, -19.3], [96, -25.9]
    ]),
    "TDLD10": np.array([
        [0, -0.2], [0, -12.4], [6, -21.1], [14, -16.7], [18, -18.3],
        [26, -22], [40, -27.9], [80, -23.7], [94, -24.9], [98, -30.0], [126, -27.7]
    ]),
    "TDLD30": np.array([
        [0, -0.2], [0, -12.4], [20, -21], [40, -16.7], [55, -18.3],
        [80, -21.9], [120, -27.8], [240, -23.6], [285, -24.8], [290, -30.0], [375, -27.6]
    ]),
    "TDLA30-5-Low": np.array([
        [0, -15.5], [10, 0], [15, -5.1], [20, -5.1], [25, -9.6],
        [50, -8.2], [65, -13.1], [75, -11.5], [105, -11.0], [135, -16.2],
        [150, -16.6], [290, -26.2]
    ]),
    "TDLA30-10-Low": np.array([
        [0, -15.5], [10, 0], [15, -5.1], [20, -5.1], [25, -9.6],
        [50, -8.2], [65, -13.1], [75, -11.5], [105, -11.0], [135, -16.2],
        [150, -16.6], [290, -26.2]
    ]),
    "TDLB100-400-Low": np.array([
        [0, 0], [10, -2.2], [20, -0.6], [30, -0.6], [35, -0.3],
        [45, -1.2], [55, -5.9], [120, -2.2], [170, -0.8], [245, -6.3],
        [330, -7.5], [480, -7.1]
    ]),
    "TDLC300-100-Low": np.array([
        [0, -6.9], [65, 0], [70, -7.7], [190, -2.5], [195, -2.4],
        [200, -9.9], [240, -8.0], [325, -6.6], [520, -7.1], [1045, -13.0],
        [1510, -14.2], [2595, -16.0]
    ]),
}

# PDP selection is independent of Doppler; retain the historical combination keys.
TDL_PDP.update({name.split("-", 1)[0]: pdp for name, pdp in list(TDL_PDP.items())})


def scale_los_profile(profile: np.ndarray, k_factor_db: float) -> np.ndarray:
    """TR 38.901 7.7.6: adjust diffuse powers and restore unit RMS delay."""
    result = profile.copy()
    model_powers = 10.0 ** (result[:, 1] / 10.0)
    model_k_db = 10.0 * np.log10(model_powers[0] / model_powers[1:].sum())
    result[1:, 1] += model_k_db - k_factor_db
    powers = 10.0 ** (result[:, 1] / 10.0)
    weights = powers / powers.sum()
    mean = np.dot(weights, result[:, 0])
    rms = np.sqrt(np.dot(weights, (result[:, 0] - mean) ** 2))
    result[:, 0] /= rms
    return result


def simplified_tdl_los_matrix(n_tx: int, n_rx: int) -> np.ndarray:
    """TS 38.101-4 V18.13.0 B.1 initial LOS matrices, in [Rx, Tx] order."""
    if n_tx not in (1, 2, 4, 8) or n_rx not in (1, 2, 4, 8):
        raise ValueError("Simplified TDL-D requires 1, 2, 4 or 8 antennas per end")
    if n_tx == 1:
        return np.ones((n_rx, 1), dtype=complex)  # Includes the scalar unity case.
    h2 = np.array([[1, 1j], [1, -1j]])
    h4 = np.array([[1, 1, 1j, 1j], [1, 1, -1j, -1j],
                   [1, -1, 1j, -1j], [1, -1, -1j, 1j]])
    if n_rx == 1:
        return np.ones((1, 2), dtype=complex) if n_tx == 2 else np.repeat(h2[:1], n_tx // 2, axis=1)
    if n_rx == 2:
        return np.repeat(h2, n_tx // 2, axis=1)
    if n_rx == 4:
        return np.tile(h2, (2, 1)) if n_tx == 2 else np.repeat(h4, n_tx // 4, axis=1)
    if n_tx == 2:
        return np.array([[1, 1j], [1, -1j], [1, 1j], [1, -1j],
                         [-1, 1j], [-1, -1j], [-1, 1j], [-1, -1j]])
    if n_tx == 4:
        return np.array([[1, 1, 1j, 1j], [1, 1, -1j, -1j],
                         [1, 1, 1j, -1j], [1, 1, -1j, 1j],
                         [1, -1, 1j, 1j], [1, -1, -1j, -1j],
                         [1, -1, 1j, -1j], [1, -1, -1j, 1j]])
    return np.array([[1, 1, 1, 1, 1j, 1j, 1j, 1j],
                     [1, 1, 1, 1, -1j, -1j, -1j, -1j],
                     [1, 1, -1, -1, 1j, 1j, -1j, -1j],
                     [1, 1, -1, -1, -1j, -1j, 1j, 1j],
                     [1, -1, 1, -1, 1j, -1j, 1j, -1j],
                     [1, -1, 1, -1, -1j, 1j, -1j, 1j],
                     [1, -1, -1, 1, 1j, -1j, -1j, 1j],
                     [1, -1, -1, 1, -1j, 1j, 1j, -1j]])

# CDL DPA/PCP from cdl_dpa_table.h (TS 38.901). Each DPA row: delay_relative, gain_dB, AoD, AoA, ZoD, ZoA.
# PCP: [ASA, ASD, ZSA, ZSD, XPR]
CDL_DPA = {
    "A": np.array([
        [0, -13.4, 51.3, -178.1, 125.4, 50.2], [0.3819, 0, -152.7, -4.2, 91.3, 93.2],
        [0.4025, -2.2, -152.7, -4.2, 91.3, 93.2], [0.5868, -4, -152.7, -4.2, 91.3, 93.2],
        [0.461, -6, 76.6, 90.2, 94, 122], [0.5375, -8.2, 76.6, 90.2, 94, 122],
        [0.6708, -9.9, 76.6, 90.2, 94, 122], [0.575, -10.5, -1.8, 121.5, 47.1, 150.2],
        [0.7618, -7.5, -41.9, -81.7, 56, 55.2], [1.5375, -15.9, 94.2, 158.4, 30.1, 26.4],
        [1.8978, -6.6, 51.9, -83, 58.8, 126.4], [2.2242, -16.7, -115.9, 134.8, 26, 171.6],
        [2.1718, -12.4, 26.6, -153, 49.2, 151.4], [2.4942, -15.2, 76.6, -172, 143.1, 157.2],
        [2.5119, -10.8, -7, -129.9, 117.4, 47.2], [3.0582, -11.3, -23, -136, 122.7, 40.4],
        [4.081, -12.7, -47.2, 165.4, 123.2, 43.3], [4.4579, -16.2, 110.4, 148.4, 32.6, 161.8],
        [4.5695, -18.3, 144.5, 132.7, 27.2, 10.8], [4.7966, -18.9, 155.3, -118.6, 15.2, 16.7],
        [5.0066, -16.6, 102, -154.1, 146, 171.7], [5.3043, -19.9, -151.8, 126.5, 150.7, 22.7],
        [9.6586, -29.7, 55.2, -56.2, 156.1, 144.9],
    ]),
    "B": np.array([
        [0, 0, -173.3, 9.3, 78.9, 105.8], [0.1072, -2.2, -173.3, 9.3, 78.9, 105.8],
        [0.2155, -4, -173.3, 9.3, 78.9, 105.8], [0.2095, -3.2, 125.5, -34.1, 63.3, 115.3],
        [0.287, -9.8, -88, -65.4, 59.9, 119.3], [0.2986, -1.2, 155.1, -11.4, 67.5, 103.2],
        [0.3752, -3.4, 155.1, -11.4, 67.5, 103.2], [0.5055, -5.2, 155.1, -11.4, 67.5, 103.2],
        [0.3681, -7.6, -89.8, -67.2, 82.6, 118.2], [0.3697, -3, 132.1, 52.5, 66.3, 102],
        [0.57, -8.9, -83.6, -72, 61.6, 100.4], [0.5283, -9, 95.3, 74.3, 58, 98.3],
        [1.1021, -4.8, 103.7, -52.2, 78.2, 103.4], [1.2756, -5.7, -87.8, -50.5, 82, 102.5],
        [1.5474, -7.5, -92.5, 61.4, 62.4, 101.4], [1.7842, -1.9, -139.1, 30.6, 78, 103],
        [2.0169, -7.6, -90.6, -72.5, 60.9, 100], [2.8294, -12.2, 58.6, -90.6, 82.9, 115.2],
        [3.0219, -9.8, -79, -77.6, 60.8, 100.5], [3.6187, -11.4, 65.8, -82.6, 57.3, 119.6],
        [4.1067, -14.9, 52.7, -103.6, 59.9, 118.7], [4.279, -9.2, 88.7, 75.6, 60.1, 117.8],
        [4.7834, -11.3, -60.4, -77.6, 62.3, 115.7],
    ]),
    "C": np.array([
        [0, -4.4, -101, -46.6, 87.6, 97.2], [0.2099, -1.2, 120, -22.8, 72.1, 98.6],
        [0.2219, -3.5, 120, -22.8, 72.1, 98.6], [0.2329, -5.2, 120, -22.8, 72.1, 98.6],
        [0.2176, -2.5, -127.5, -40.7, 70.1, 100.6], [0.6366, 0, 170.4, 0.3, 75.3, 99.2],
        [0.6448, -2.2, 170.4, 0.3, 75.3, 99.2], [0.656, -3.9, 170.4, 0.3, 75.3, 99.2],
        [0.6584, -7.4, 55.4, 73.1, 67.4, 105.2], [0.7935, -7.1, 66.5, -64.5, 63.8, 95.3],
        [0.8213, -10.7, -48.1, 80.2, 71.4, 106.1], [0.9336, -11.1, 46.9, -97.1, 60.5, 93.5],
        [1.2285, -5.1, 68.1, -55.3, 90.6, 103.7], [1.3083, -6.8, -68.7, -64.3, 60.1, 104.2],
        [2.1704, -8.7, 81.5, -78.5, 61, 93], [2.7105, -13.2, 30.7, 102.7, 100.7, 104.2],
        [4.2589, -13.9, -16.4, 99.2, 62.3, 94.9], [4.6003, -13.9, 3.8, 88.8, 66.7, 93.1],
        [5.4902, -15.8, -13.7, -101.9, 52.9, 92.2], [5.6077, -17.1, 9.7, 92.2, 61.8, 106.7],
        [6.3065, -16, 5.6, 93.3, 51.9, 93], [6.6374, -15.7, 0.7, 106.6, 61.7, 92.9],
        [7.0427, -21.6, -21.9, 119.5, 58, 105.2], [8.6523, -22.8, 33.6, -123.8, 57, 107.8],
    ]),
    "D": np.array([
        [0, -0.2, -180, 0, 81.5, 98.5], [0, -13.5, -180, 0, 81.5, 98.5],
        [0.035, -18.8, 89.2, 89.2, 86.9, 85.5], [0.612, -21, 89.2, 89.2, 86.9, 85.5],
        [1.363, -22.8, 89.2, 89.2, 86.9, 85.5], [1.405, -17.9, 163, 13, 79.4, 97.5],
        [1.804, -20.1, 163, 13, 79.4, 97.5], [2.596, -21.9, 163, 13, 79.4, 97.5],
        [1.775, -22.9, -137, 34.6, 78.2, 98.5], [4.042, -27.8, 74.5, -64.5, 73.6, 88.4],
        [7.937, -23.6, 127.7, -32.9, 78.3, 91.3], [9.424, -24.8, -119.6, 52.6, 87, 103.8],
        [9.708, -30, -9.1, -132.1, 70.6, 80.3], [12.525, -27.7, -83.8, 77.2, 72.9, 86.5],
    ]),
    "E": np.array([
        [0, -0.03, -180, 0, 80.4, 99.6], [0, -22.03, -180, 0, 80.4, 99.6],
        [0.5133, -15.8, 18.2, 57.5, 80.4, 104.2], [0.544, -18.1, 18.2, 57.5, 80.4, 104.2],
        [0.563, -19.8, 18.2, 57.5, 80.4, 104.2], [0.544, -22.9, 101.8, -20.1, 80.8, 99.4],
        [0.7112, -22.4, 112.9, 16.2, 86.3, 100.8], [1.9092, -18.6, -155.5, 9.3, 82.7, 98.8],
        [1.9293, -20.8, -155.5, 9.3, 82.7, 98.8], [1.9589, -22.6, -155.5, 9.3, 82.7, 98.8],
        [2.6426, -22.3, -143.3, 19, 82.9, 100.8], [3.7136, -25.6, -94.7, 32.7, 88, 96.4],
        [5.4524, -20.2, 147, 0.5, 81, 98.9], [12.0034, -29.8, -36.2, 55.9, 88.6, 95.6],
        [20.6419, -29.2, -26, 57.6, 78.3, 104.6],
    ]),
}
CDL_PCP = {"A": [11, 5, 3, 3, 10], "B": [22, 10, 7, 3, 8], "C": [15, 2, 7, 3, 7], "D": [8, 5, 3, 3, 11], "E": [11, 5, 7, 3, 8]}


def calc_a_dB_3d(theta: float, phi: float) -> float:
    """Compute 3D antenna element gain in dB per 38.901 Table 7.3-1.

    Args:
        theta: Elevation angle in degrees (0 = zenith, 90 = horizon).
        phi: Azimuth angle in degrees.

    Returns:
        Combined antenna gain in dB.
    """
    theta_3db = 65
    sla_v = 30
    a_dB_theta = -min(12 * ((theta - 90) / theta_3db) ** 2, sla_v)
    phi_3db = 65
    a_max = 30
    a_dB_phi = -min(12 * (phi / phi_3db) ** 2, a_max)
    return -min(-(a_dB_theta + a_dB_phi), a_max)


def calc_field(ant_pattern: int, theta: float, phi: float, zeta: float) -> Tuple[float, float]:
    """Compute antenna field components (theta, phi polarizations).

    Args:
        ant_pattern: Antenna model selector. ``0`` = isotropic,
            ``1`` = 38.901 element pattern.
        theta: Elevation angle in degrees.
        phi: Azimuth angle in degrees.
        zeta: Polarization slant angle in degrees.

    Returns:
        Tuple of ``(F_theta, F_phi)`` field components (linear scale).
    """
    if ant_pattern == 1:  # 38.901
        g_e_max = 8
        a_dB_3d = g_e_max + calc_a_dB_3d(theta, phi)
        a = 10 ** (a_dB_3d / 10)
    else:
        a = 1.0
    d2pi = np.pi / 180
    f_theta = np.sqrt(a) * np.cos(zeta * d2pi)
    f_phi = np.sqrt(a) * np.sin(zeta * d2pi)
    return f_theta, f_phi


def parse_filename_options(tv_file_name: str) -> Tuple[int, int, int]:
    """Extract run options encoded in a channel H5 filename.

    Parses patterns like ``*_FP32_swap0_TTI0.h5``.

    Args:
        tv_file_name: H5 filename (or full path).

    Returns:
        Tuple of ``(tti_idx, precision, enable_swap_tx_rx)`` where
        *precision* is ``16`` or ``32`` and *enable_swap_tx_rx* is
        ``0`` or ``1``.
    """
    tti_idx = 0
    m = re.search(r"TTI(\d+)", tv_file_name)
    if m:
        tti_idx = int(m.group(1))
    precision = 32
    m = re.search(r"_FP(\d+)_", tv_file_name)
    if m:
        precision = int(m.group(1))
    enable_swap_tx_rx = 0
    m = re.search(r"_swap(\d+)_", tv_file_name)
    if m:
        enable_swap_tx_rx = int(m.group(1))
    return tti_idx, precision, enable_swap_tx_rx


def read_complex_h5(ds) -> np.ndarray:
    """Read a complex-valued H5 dataset stored as a compound type.

    Args:
        ds: An ``h5py.Dataset`` with compound dtype containing ``'re'``
            and ``'im'`` fields.

    Returns:
        numpy.ndarray of complex128 with the same shape as *ds*.
    """
    data = ds[()]
    if data.dtype.names and "re" in data.dtype.names and "im" in data.dtype.names:
        return data["re"] + 1j * data["im"]
    return data


def find_ant_loc(u: int, ant_size: np.ndarray) -> Tuple[int, int, int, int, int]:
    """Map a 1-based linear antenna index to panel coordinates.

    Args:
        u: 1-based linear antenna index.
        ant_size: Array ``[M_g, N_g, M, N, P]`` giving the panel-group,
            panel, and polarization dimensions.

    Returns:
        Tuple of 1-based ``(m_g, n_g, m, n, p)`` group, element, and polarization indices.
    """
    if len(ant_size) != 5:
        raise ValueError(
            f"ant_size must contain [M_g, N_g, M, N, P], got {ant_size}"
        )
    M, N, P = int(ant_size[2]), int(ant_size[3]), int(ant_size[4])
    u0 = u - 1
    p_ant = (u0 % P) + 1
    n_ant = (u0 // P) % N + 1
    m_ant = (u0 // (P * N)) % M + 1
    panel = u0 // (P * M * N)
    n_group = panel % int(ant_size[1]) + 1
    m_group = panel // int(ant_size[1]) + 1
    return m_group, n_group, m_ant, n_ant, p_ant


def cal_cfr_from_cir(
    N_sc: int,
    N_sc_Prbg: int,
    sc_spacing_hz: float,
    f_samp: float,
    time_delay: float,
    cfo_hz: float,
    t_batch: float,
    cir: np.ndarray,
    use_fft: bool,
    N_fft: int,
    freq_convert_type: int,
) -> np.ndarray:
    """Compute channel frequency response (CFR) from a channel impulse response.

    Supports both FFT-based conversion and direct DFT with per-subcarrier
    phase correction and CFO rotation.

    Args:
        N_sc: Total number of subcarriers.
        N_sc_Prbg: Number of subcarriers per PRB group.
        sc_spacing_hz: Subcarrier spacing in Hz.
        f_samp: Sampling frequency in Hz.
        time_delay: Propagation delay in seconds.
        cfo_hz: Carrier frequency offset in Hz.
        t_batch: Batch time offset in seconds (for CFO phase rotation).
        cir: Complex CIR tap values, shape ``(nTaps,)``.
        use_fft: If ``True``, use FFT-based conversion; otherwise use
            direct DFT with per-subcarrier indexing.
        N_fft: FFT size.
        freq_convert_type: Subcarrier indexing mode (``4`` = PRBG-center
            aligned, other = standard).

    Returns:
        Complex CFR array of shape ``(N_sc,)``.
    """
    N_Prbg = int(np.ceil(N_sc / N_sc_Prbg))
    N_sc_last_prbg = N_sc - (N_Prbg - 1) * N_sc_Prbg

    if use_fft:
        tmp = np.fft.fftshift(np.fft.fft(cir, n=N_fft))
        cfr = tmp[(N_fft - N_sc) // 2 : (N_fft - N_sc) // 2 + N_sc].copy()
        return cfr

    delays = np.arange(len(cir)) / f_samp
    if freq_convert_type == 4:
        tmp_sc_idx = np.tile(
            np.arange(0, N_sc - N_sc_last_prbg, N_sc_Prbg) + N_sc_Prbg / 2,
            (N_sc_Prbg, 1),
        ).ravel()
        sc_idx = np.concatenate([
            tmp_sc_idx - N_sc / 2,
            np.full(N_sc_last_prbg, (N_Prbg - 1) * N_sc_Prbg + N_sc_last_prbg / 2 - N_sc / 2),
        ])
    else:
        sc_idx = np.arange(-N_sc / 2, N_sc / 2)

    frequencies = sc_spacing_hz * sc_idx - cfo_hz
    fir_nz_delay_sc_freq_2pi = np.exp(-1j * 2 * np.pi * np.outer(frequencies, delays))
    cfr = fir_nz_delay_sc_freq_2pi @ cir
    cfr_phase_shift = np.exp(-1j * 2 * np.pi * sc_idx * np.round(time_delay * f_samp) / N_fft)
    cfr = cfr * cfr_phase_shift
    cfr_batch_rotation_cfo = np.exp(1j * 2 * np.pi * t_batch * cfo_hz)
    cfr = cfr * cfr_batch_rotation_cfo
    return cfr


def reconstruct_time_domain_signal(
    tx_sig_in: np.ndarray,
    chan_matrix: np.ndarray,
    cid_uid_idx: int,
    n_tx_ant: int,
    n_rx_ant: int,
    batch_cum_len: np.ndarray,
    sig_len_per_ant: int,
    len_fir: int,
    delay_samp: int,
    t_samp: float,
    tti_idx: int,
    tti_len: float,
    cfo_hz: float,
    enable_swap_tx_rx: int,
) -> np.ndarray:
    """Reconstruct the time-domain received signal from the reference CIR."""
    rx_sig_out_ref = np.zeros(sig_len_per_ant * n_rx_ant, dtype=np.complex128)
    for batch_idx in range(len(batch_cum_len) - 1):
        if batch_cum_len[batch_idx] + 1 > sig_len_per_ant:
            break
        batch_sample_idx = np.arange(
            int(batch_cum_len[batch_idx]),
            min(sig_len_per_ant, int(batch_cum_len[batch_idx + 1])),
            dtype=int,
        )
        for tx_idx in range(n_tx_ant):
            tx_offset = sig_len_per_ant * (cid_uid_idx * n_tx_ant + tx_idx)
            temp_sig_in = tx_sig_in[tx_offset + batch_sample_idx]
            pad_start = batch_sample_idx[0] - len_fir
            pad_sig_in = (
                np.zeros(len_fir, dtype=np.complex128)
                if batch_idx == 0
                else tx_sig_in[tx_offset + np.arange(pad_start, batch_sample_idx[0], dtype=int)]
            )
            temp_sig_in = np.concatenate([pad_sig_in, temp_sig_in])
            for rx_idx in range(n_rx_ant):
                if enable_swap_tx_rx:
                    time_chan_ref = np.squeeze(chan_matrix[rx_idx, tx_idx, :, batch_idx])
                else:
                    time_chan_ref = np.squeeze(chan_matrix[tx_idx, rx_idx, :, batch_idx])
                temp_rx_sig_out = np.convolve(temp_sig_in, time_chan_ref, mode="full")[
                    len_fir : len_fir + len(batch_sample_idx)
                ]
                # Shift across the complete signal, preserving batch CIR ownership.
                rx_sample_idx = (batch_sample_idx + delay_samp) % sig_len_per_ant
                rx_time_idx = sig_len_per_ant * rx_idx + rx_sample_idx
                rx_sig_out_ref[rx_time_idx] += temp_rx_sig_out

    cfo_seq = np.exp(
        1j * 2 * np.pi * (np.arange(sig_len_per_ant) * t_samp + tti_idx * tti_len) * cfo_hz
    )
    return rx_sig_out_ref * np.tile(cfo_seq, n_rx_ant)


def reconstruct_frequency_domain_signal(
    tx_sig_in: np.ndarray,
    freq_chan_sc_ref: np.ndarray,
    cid_uid_idx: int,
    n_tx_ant: int,
    n_rx_ant: int,
    n_batch: int,
    n_sc: int,
    enable_swap_tx_rx: int,
) -> np.ndarray:
    """Reconstruct the frequency-domain received signal from the reference CFR."""
    rx_sig_out_ref = np.zeros(n_rx_ant * n_sc * n_batch, dtype=np.complex128)
    for batch_idx in range(n_batch):
        batch_sample_idx = np.arange(batch_idx * n_sc, (batch_idx + 1) * n_sc, dtype=int)
        for rx_idx in range(n_rx_ant):
            rx_time_idx = rx_idx * n_batch * n_sc + batch_sample_idx
            for tx_idx in range(n_tx_ant):
                sig_in_idx = (cid_uid_idx * n_tx_ant + tx_idx) * n_batch * n_sc + batch_sample_idx
                if enable_swap_tx_rx:
                    freq_chan_ant_sc_ref = np.squeeze(freq_chan_sc_ref[batch_idx, tx_idx, rx_idx, :])
                else:
                    freq_chan_ant_sc_ref = np.squeeze(freq_chan_sc_ref[batch_idx, rx_idx, tx_idx, :])
                rx_sig_out_ref[rx_time_idx] += tx_sig_in[sig_in_idx] * freq_chan_ant_sc_ref
    return rx_sig_out_ref


def print_test_res(
    check_res: np.ndarray,
    run_mode: int,
    sig_len_per_ant: int,
    precision: int,
    verbose: bool,
    chan_type: str,
) -> None:
    """Print verification result (PASS/FAIL) based on max absolute error.

    Thresholds: < 0.002 for FP32, < 0.015 for FP16.

    Args:
        check_res: Error array of shape ``(nLinks, 8)`` from
            ``verify_tdl`` or ``verify_cdl``.
        run_mode: Test mode (``0`` = CIR, ``1`` = CIR+CFR PRBG,
            ``2`` = CIR+CFR SC+PRBG).
        sig_len_per_ant: Signal length per antenna (``0`` if tx/rx
            signal was not dumped).
        precision: Data precision, ``16`` or ``32``.
        verbose: If ``True``, print per-link error table.
        chan_type: Label for output, e.g. ``'TDL'`` or ``'CDL'``.
    """
    max_abs_error = np.max(np.abs(check_res[:, 2:]))
    thresh_ok = (max_abs_error < 0.015 and precision == 16) or (max_abs_error < 0.002 and precision == 32)
    if thresh_ok:
        print(f"{chan_type} verification PASS! maxAbsError is {max_abs_error:.6e}")
    else:
        print(f"{chan_type} verification FAIL! maxAbsError is {max_abs_error:.6e}")

    if not verbose:
        return
    print(f"{chan_type} verification results (max absolute error per link)")
    cols = ["cid", "uid", "firNzIdx", "firNzPw", "timeChan"]
    if sig_len_per_ant > 0:
        cols.append("sigOut")
    if run_mode == 1:
        cols.append("freqChanPrbg")
    elif run_mode == 2:
        cols.extend(["freqChanSc", "freqChanPrbg"])
    idx = [0, 1, 2, 3, 4]
    if sig_len_per_ant > 0:
        idx.append(5)
    if run_mode == 1:
        idx.append(7)
    elif run_mode == 2:
        idx.extend([6, 7])
    print("\t" + "\t".join(cols))
    print(check_res[:, idx])


def validated_tap_layout(
    data: h5py.File | Mapping[str, np.ndarray],
    path_delays_ns: np.ndarray,
    sample_rate: float,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Validate exported bins against physical delays, then use their tap mapping.

    Native tables/scaling use float32, while the independent reference uses
    float64. At half-sample boundaries either neighboring bin can be correct
    within that arithmetic uncertainty. Validate the nearest-sample distance
    rather than imposing NumPy's tie-to-even rule on the native std::round result.

    Returns:
        Zero-based unique sample indices, one-based absolute sample bins per
        original path (``bins + 1``, not indices into the compact unique array),
        and the dense CIR length in samples.
    """
    samples = np.asarray(path_delays_ns, dtype=float).ravel() * 1e-9 * sample_rate
    if "firNzTapMap" not in data:
        bins = np.floor(samples + 0.5).astype(int)
        indices = np.unique(bins)
        return indices, bins + 1, int(indices[-1]) + 1
    raw_indices = np.asarray(data["firNzIdx"]).ravel()
    raw_mapping = np.asarray(data["firNzTapMap"]).ravel()
    indices = raw_indices.astype(int)
    mapping = raw_mapping.astype(int)
    if (not np.array_equal(raw_indices, indices) or not np.array_equal(raw_mapping, mapping)
            or len(mapping) != len(samples) or len(indices) == 0
            or np.any(indices < 0) or np.any(np.diff(indices) <= 0)
            or np.any(mapping < 0) or np.any(mapping >= len(indices))
            or len(np.unique(mapping)) != len(indices)):
        raise ValueError("Invalid exported FIR tap layout")
    bins = indices[mapping]
    tolerance = 0.5 + 8 * np.finfo(np.float32).eps * np.maximum(1.0, np.abs(samples))
    if not np.all(np.isfinite(samples)) or np.any(np.abs(bins - samples) > tolerance):
        raise ValueError("Exported FIR tap mapping disagrees with physical path delays")
    return indices, bins + 1, int(indices[-1]) + 1
