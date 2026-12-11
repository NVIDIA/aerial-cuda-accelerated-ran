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
Verify GPU CDL channel vs reference implementation using H5 dumps from cdl_chan_ex.

Usage:
  1. Run cdl_chan_ex with '-d' to generate cdlChan*.h5 files.
  2. Run: python verify_cdl.py <path/to/cdlChan_*.h5> [--verbose] [--tti TTI_IDX]

Example:
  python verify_cdl.py cdlChan_1cell1Ue_4x4_A30_dopp5_cfo200_runMode0_freqConvert1_scSampling1_FP32_swap0_TTI0.h5
  python verify_cdl.py cdlChan_*.h5 --verbose
"""

import argparse
import sys
from pathlib import Path

# Allow running from repo root or util dir
_UTIL_DIR = Path(__file__).resolve().parent
if str(_UTIL_DIR) not in sys.path:
    sys.path.insert(0, str(_UTIL_DIR))

import numpy as np
import h5py
from typing import Optional

from verify_chan_common import validated_tap_layout
from verify_chan_common import (
    RAY_OFFSET_ANGLES,
    CDL_DPA,
    scale_los_profile,
    CDL_PCP,
    parse_filename_options,
    read_complex_h5,
    find_ant_loc,
    calc_field,
    cal_cfr_from_cir,
    reconstruct_frequency_domain_signal,
    reconstruct_time_domain_signal,
    print_test_res,
)


def _to_str(x) -> str:
    """Convert H5 scalar to str for delay profile."""
    if hasattr(x, "decode"):
        return x.decode("utf-8") if isinstance(x, bytes) else str(x)
    if hasattr(x, "flat"):
        x = x.flat[0]
    return chr(int(x)) if np.issubdtype(type(x), np.integer) else str(x)


def load_cdl_param(delay_profile: str) -> tuple:
    """Load CDL Departure/Arrival angles and Per-Cluster Parameters.

    Args:
        delay_profile: One of ``'A'``, ``'B'``, ``'C'``, ``'D'``, ``'E'``
            (case-insensitive).

    Returns:
        Tuple of ``(DPA, PCP)`` numpy arrays from the 38.901 CDL tables.

    Raises:
        ValueError: If *delay_profile* is not a recognized CDL profile.
    """
    key = delay_profile.upper() if isinstance(delay_profile, str) else chr(int(delay_profile))
    if key not in CDL_DPA or key not in CDL_PCP:
        raise ValueError(f"delayProfile {delay_profile!r} is not supported")
    return CDL_DPA[key].copy(), np.array(CDL_PCP[key], dtype=np.float64)


def verify_cdl(
    tv_file_name: str,
    verbose: int = 0,
    tti_idx: Optional[int] = None,
) -> np.ndarray:
    """Verify a GPU CDL channel H5 dump against the Python reference.

    Reads configuration, random seeds, and GPU outputs from the H5 file,
    recomputes the CDL channel using the 38.901 reference (DPA/PCP tables,
    antenna field patterns), and reports max absolute error per link.

    Args:
        tv_file_name: Path to a ``cdlChan*.h5`` file produced by
            ``cdl_chan_ex -d``.
        verbose: If non-zero, print per-link error breakdown.
            Defaults to ``0``.
        tti_idx: TTI index to verify. If ``None``, auto-detected from
            the filename (e.g. ``*_TTI0.h5``).

    Returns:
        numpy.ndarray of shape ``(nCell*nUe, 8)`` where columns are
        ``[cid, uid, firNzIdx_err, firNzPw_err, timeChan_err,
        sigOut_err, freqChanSc_err, freqChanPrbg_err]``.

    Raises:
        FileNotFoundError: If *tv_file_name* does not exist.
        KeyError: If required H5 datasets are missing.
    """
    print(f"Checking CDL channel using file {tv_file_name}")

    if tti_idx is None:
        tti_idx, precision, enable_swap_tx_rx = parse_filename_options(tv_file_name)
        print(f"Auto detected TTI index: {tti_idx}")
    else:
        _, precision, enable_swap_tx_rx = parse_filename_options(tv_file_name)
    print(f"Auto detected data precision: FP{precision}")
    print(f"Auto detected swap tx/rx: {enable_swap_tx_rx}")

    d2pi = np.pi / 180
    with h5py.File(tv_file_name, "r") as f:
        # Older dumps omitted the velocity direction and used this default.
        v_direction = (np.asarray(f["vDirection"]).ravel() if "vDirection" in f
                       else np.array([90.0, 0.0]))  # degrees
        cdl_cfg = f["cdlCfg"][()]
        if hasattr(cdl_cfg, "dtype") and cdl_cfg.dtype.names:
            cfg = {}
            for k in cdl_cfg.dtype.names:
                v = cdl_cfg[k]
                cfg[k] = v.flat[0] if hasattr(v, "flat") else v
        else:
            cfg = {}

        def get_cfg(key, default=None):
            val = cfg.get(key, default)
            if val is None:
                return default
            if hasattr(val, "flat"):
                val = val.flat[0]
            if hasattr(val, "decode"):
                val = val.decode("utf-8") if isinstance(val, bytes) else val
            return val

        delay_profile = _to_str(get_cfg("delayProfile", "A"))
        delay_spread = float(get_cfg("delaySpread", 30))
        n_cell = int(get_cfg("nCell", 1))
        n_ue = int(get_cfg("nUe", 1))
        ue_ant_size = np.array(f["ueAntSize"])
        ue_ant_spacing = np.array(f["ueAntSpacing"])
        ue_ant_polar_angles = np.array(f["ueAntPolarAngles"])
        ue_ant_pattern = int(get_cfg("ueAntPattern", 0))
        bs_ant_size = np.array(f["bsAntSize"])
        bs_ant_spacing = np.array(f["bsAntSpacing"])
        bs_ant_polar_angles = np.array(f["bsAntPolarAngles"])
        bs_ant_pattern = int(get_cfg("bsAntPattern", 1))
        n_bs_ant = int(np.prod(bs_ant_size))
        n_ue_ant = int(np.prod(ue_ant_size))
        f_doppler = float(get_cfg("maxDopplerShift", 5))
        f_samp = float(get_cfg("f_samp", 61440000))
        cfo_hz = float(get_cfg("cfoHz", 0))
        sig_len_per_ant = int(get_cfg("sigLenPerAnt", 0))
        time_delay = float(get_cfg("delay", 0))
        N_sc = int(get_cfg("N_sc", 273))
        N_sc_Prbg = int(get_cfg("N_sc_Prbg", 12))
        sc_spacing_hz = float(get_cfg("scSpacingHz", 15000))
        run_mode = int(get_cfg("runMode", 0))
        proc_sig_freq = int(get_cfg("procSigFreq", 0))
        freq_convert_type = int(get_cfg("freqConvertType", 1))
        sc_sampling = int(get_cfg("scSampling", 1))
        n_ray = int(get_cfg("numRay", 20))

        if sig_len_per_ant > 0 and proc_sig_freq != 0 and run_mode != 2:
            raise ValueError("frequency-domain signal verification requires runMode 2")

        DPA, PCP = load_cdl_param(delay_profile)
        if "kFactorDb" in f:
            DPA = scale_los_profile(DPA, float(np.asarray(f["kFactorDb"]).ravel()[0]))
        los = delay_profile in ("D", "E")
        # Match verify_cdl.m and the CUDA implementation's historical DPA
        # convention: 0=delay, 1=gain, 2=AoA, 3=AoD, 4=ZoA, 5=ZoD.
        path_delays_rel = DPA[:, 0]
        average_path_gains = DPA[:, 1]
        angles_aoa = DPA[:, 2]
        angles_aod = DPA[:, 3]
        angles_zoa = DPA[:, 4]
        angles_zod = DPA[:, 5]
        c_asd, c_asa, c_zsd, c_zsa = PCP[1], PCP[0], PCP[3], PCP[2]
        xpr = PCP[4]

        path_delays_ns = path_delays_rel * delay_spread
        num_clusters = len(path_delays_ns)
        T_samp = 1 / f_samp
        fir_nz_idx_ref, fir_tap_map, len_fir = validated_tap_layout(f, path_delays_ns, f_samp)
        fir_pw_lin = 10.0 ** (average_path_gains / 10.0)
        fir_pw_lin = fir_pw_lin / np.sum(fir_pw_lin)
        Ntap = len(np.unique(fir_tap_map))

        fir_nz_idx_gpu = np.array(f["firNzIdx"])
        fir_nz_pw_gpu = np.array(f["firNzPw"])
        batch_cum_len = np.array(f["batchCumLen"])
        t_batch = np.array(f["tBatch"]).ravel()
        n_batch = len(t_batch)
        time_chan_ds = f["timeChan"]
        time_chan_cplx = np.array(time_chan_ds["re"]) + 1j * np.array(time_chan_ds["im"])

        # Newer dumps include the exact per-link ray-angle realization in the
        # fixed schema [AOA, AOD, ZOA, ZOD].  Prefer it when available so this
        # coefficient verifier follows the channel implementation's historical
        # DPA column convention without changing the standards-table fallback
        # used for older H5 files.
        ray_angles_deg = None
        if "cdlRayAnglesDeg" in f:
            if "cdlAngleSchemaVersion" not in f:
                raise ValueError("cdlRayAnglesDeg requires cdlAngleSchemaVersion")
            angle_schema_version = int(np.asarray(f["cdlAngleSchemaVersion"]).ravel()[0])
            if angle_schema_version != 1:
                raise ValueError(
                    f"Unsupported CDL angle schema version: {angle_schema_version}"
                )
            ray_angles_deg = np.asarray(f["cdlRayAnglesDeg"], dtype=np.float64)
            expected_angle_shape = (n_cell * n_ue, num_clusters, n_ray, 4)
            if ray_angles_deg.shape != expected_angle_shape:
                raise ValueError(
                    f"cdlRayAnglesDeg shape {ray_angles_deg.shape} does not match "
                    f"{expected_angle_shape}"
                )

        freq_chan_prbg = None
        freq_chan_prbg_size_per_link = 0
        N_Prbg = int(np.ceil(N_sc / N_sc_Prbg))
        if run_mode in (1, 2):
            freq_chan_prbg = read_complex_h5(f["freqChanPrbg"])
            freq_chan_prbg_size_per_link = n_bs_ant * n_ue_ant * N_Prbg

        tx_sig_in = None
        rx_sig_out = None
        sig_out_len_per_link = 0
        if sig_len_per_ant > 0:
            tx_sig_in = read_complex_h5(f["txSigIn"])
            rx_sig_out = read_complex_h5(f["rxSigOut"])
            if enable_swap_tx_rx:
                sig_out_len_per_link = sig_len_per_ant * n_bs_ant
            else:
                sig_out_len_per_link = sig_len_per_ant * n_ue_ant
            assert len(rx_sig_out) == sig_out_len_per_link * n_cell * n_ue, (
                "Length of rx signal does not match sigLenPerAnt in CDL config!"
            )

        phi_rand_per_link = []
        ray_coupling_rand_per_link = []
        freq_chan_sc_per_link = []
        for i in range(n_cell * n_ue):
            pr = np.array(f["phiRandLink" + str(i)])
            phi_rand_per_link.append(pr)
            rcr = np.array(f["rayCouplingRandLink" + str(i)])
            ray_coupling_rand_per_link.append(rcr)
            if run_mode == 2:
                freq_chan_sc_per_link.append(read_complex_h5(f["freqChanScLink" + str(i)]))
            else:
                freq_chan_sc_per_link.append(None)

    tti_len = 0.001 / (sc_spacing_hz / 15e3)
    N_fft = 4096
    T_samp = 1 / f_samp
    delay_samp = int(round(time_delay / T_samp))
    time_chan_size_per_link = n_batch * Ntap * n_bs_ant * n_ue_ant
    kappa_inv_sqrt = np.sqrt(1.0 / (10 ** (xpr / 10.0)))
    v_head_rx = np.array([
        np.sin(v_direction[0] * d2pi) * np.cos(v_direction[1] * d2pi),
        np.sin(v_direction[0] * d2pi) * np.sin(v_direction[1] * d2pi),
        np.cos(v_direction[0] * d2pi),
    ])
    use_fft = 0

    print(f"CDL channel verification: {n_cell} cells, {n_ue} UEs, {n_bs_ant} nBsAnt, {n_ue_ant} nUeAnt, runMode {run_mode}, freqConvertType {freq_convert_type}.")

    check_res = np.zeros((n_cell * n_ue, 8))
    check_res[:, 2] = np.max(np.abs(fir_nz_idx_ref - fir_nz_idx_gpu))
    rays_per_cluster = np.full(num_clusters, n_ray)
    if los:
        rays_per_cluster[0] = 1
    check_res[:, 3] = np.max(np.abs(fir_pw_lin - (fir_nz_pw_gpu ** 2) * rays_per_cluster))

    for cell_idx in range(n_cell):
        for ue_idx in range(n_ue):
            cid_uid_idx = cell_idx * n_ue + ue_idx
            check_res[cid_uid_idx, 0] = cell_idx
            check_res[cid_uid_idx, 1] = ue_idx

            phi_rand_file = phi_rand_per_link[cid_uid_idx]
            ray_coupling_rand_file = ray_coupling_rand_per_link[cid_uid_idx]
            phi_rand = np.zeros((num_clusters, n_ray, 4), dtype=np.float64)
            for i_tap in range(num_clusters):
                for i_path in range(n_ray):
                    pos = ((i_tap * n_ray + i_path) * 4) + np.arange(4)
                    phi_rand[i_tap, i_path, :] = phi_rand_file[pos]

            ray_coupling_rand = np.zeros((num_clusters, n_ray, 4), dtype=np.int_)
            for i_tap in range(num_clusters):
                for i in range(4):
                    pos = ((i_tap * 4 + i) * n_ray) + np.arange(n_ray)
                    ray_coupling_rand[i_tap, :, i] = ray_coupling_rand_file[pos]

            ue_ant_locs = np.zeros((3, n_ue_ant))
            bs_ant_locs = np.zeros((3, n_bs_ant))
            ue_ant_polar = np.zeros(n_ue_ant)
            bs_ant_polar = np.zeros(n_bs_ant)
            for u in range(1, n_ue_ant + 1):
                m_group, n_group, m_ant, u_ant, p_ant = find_ant_loc(u, ue_ant_size)
                ue_ant_locs[:, u - 1] = [
                    0,
                    (u_ant - 1) * ue_ant_spacing[2] + (n_group - 1) * ue_ant_spacing[0],
                    (m_ant - 1) * ue_ant_spacing[3] + (m_group - 1) * ue_ant_spacing[1],
                ]
                ue_ant_polar[u - 1] = ue_ant_polar_angles[p_ant - 1]
            for s in range(1, n_bs_ant + 1):
                m_group, n_group, m_ant, u_ant, p_ant = find_ant_loc(s, bs_ant_size)
                bs_ant_locs[:, s - 1] = [
                    0,
                    (u_ant - 1) * bs_ant_spacing[2] + (n_group - 1) * bs_ant_spacing[0],
                    (m_ant - 1) * bs_ant_spacing[3] + (m_group - 1) * bs_ant_spacing[1],
                ]
                bs_ant_polar[s - 1] = bs_ant_polar_angles[p_ant - 1]

            chan_matrix = np.zeros((n_bs_ant, n_ue_ant, len_fir, n_batch), dtype=np.complex128)
            time_seq = t_batch + tti_idx * tti_len

            for u in range(n_ue_ant):
                d_bar_rx = ue_ant_locs[:, u]
                zeta_ue = ue_ant_polar[u]
                for s in range(n_bs_ant):
                    d_bar_tx = bs_ant_locs[:, s]
                    zeta_bs = bs_ant_polar[s]
                    for n in range(num_clusters):
                        phi_n_aod = angles_aod[n]
                        phi_n_aoa = angles_aoa[n]
                        theta_n_zod = angles_zod[n]
                        theta_n_zoa = angles_zoa[n]
                        idx_asd = ray_coupling_rand[n, :, 0]  # 0-based in file
                        idx_asa = ray_coupling_rand[n, :, 1]
                        idx_zsd = ray_coupling_rand[n, :, 2]
                        idx_zsa = ray_coupling_rand[n, :, 3]
                        H_u_s_n = np.zeros(n_batch, dtype=np.complex128)
                        for m in range(rays_per_cluster[n]):
                            if ray_angles_deg is not None:
                                # cdlAngleSchemaVersion 1: [AOA, AOD, ZOA, ZOD].
                                phi_n_m_aoa = ray_angles_deg[cid_uid_idx, n, m, 0]
                                phi_n_m_aod = ray_angles_deg[cid_uid_idx, n, m, 1]
                                theta_n_m_zoa = ray_angles_deg[cid_uid_idx, n, m, 2]
                                theta_n_m_zod = ray_angles_deg[cid_uid_idx, n, m, 3]
                            else:
                                phi_n_m_aod = phi_n_aod + c_asd * RAY_OFFSET_ANGLES[idx_asd[m]]
                                phi_n_m_aoa = phi_n_aoa + c_asa * RAY_OFFSET_ANGLES[idx_asa[m]]
                                theta_n_m_zod = theta_n_zod + c_zsd * RAY_OFFSET_ANGLES[idx_zsd[m]]
                                theta_n_m_zoa = theta_n_zoa + c_zsa * RAY_OFFSET_ANGLES[idx_zsa[m]]
                            if los and n == 0 and ray_angles_deg is None:
                                phi_n_m_aod, phi_n_m_aoa = phi_n_aod, phi_n_aoa
                                theta_n_m_zod, theta_n_m_zoa = theta_n_zod, theta_n_zoa

                            f_rx_theta, f_rx_phi = calc_field(ue_ant_pattern, theta_n_m_zoa, phi_n_m_aoa, zeta_ue)
                            term1 = np.array([[f_rx_theta], [f_rx_phi]]).T

                            PHI_4 = phi_rand[n, m, :]
                            term2 = np.array([
                                [np.exp(1j * PHI_4[0]), kappa_inv_sqrt * np.exp(1j * PHI_4[1])],
                                [kappa_inv_sqrt * np.exp(1j * PHI_4[2]), np.exp(1j * PHI_4[3])],
                            ])
                            if los and n == 0:
                                term2 = np.diag([1.0, -1.0])

                            f_tx_theta, f_tx_phi = calc_field(bs_ant_pattern, theta_n_m_zod, phi_n_m_aod, zeta_bs)
                            term3 = np.array([[f_tx_theta], [f_tx_phi]])

                            r_head_rx = np.array([
                                np.sin(theta_n_m_zoa * d2pi) * np.cos(phi_n_m_aoa * d2pi),
                                np.sin(theta_n_m_zoa * d2pi) * np.sin(phi_n_m_aoa * d2pi),
                                np.cos(theta_n_m_zoa * d2pi),
                            ])
                            term4 = np.exp(1j * 2 * np.pi * np.dot(r_head_rx, d_bar_rx))

                            r_head_tx = np.array([
                                np.sin(theta_n_m_zod * d2pi) * np.cos(phi_n_m_aod * d2pi),
                                np.sin(theta_n_m_zod * d2pi) * np.sin(phi_n_m_aod * d2pi),
                                np.cos(theta_n_m_zod * d2pi),
                            ])
                            term5 = np.exp(1j * 2 * np.pi * np.dot(r_head_tx, d_bar_tx))

                            term6 = np.exp(1j * 2 * np.pi * np.dot(r_head_rx, v_head_rx) * f_doppler * time_seq)

                            H_u_s_n += (term1 @ term2 @ term3).ravel()[0] * term4 * term5 * term6

                        tap_idx = fir_tap_map[n] - 1
                        chan_matrix[s, u, tap_idx, :] += np.sqrt(fir_pw_lin[n] / rays_per_cluster[n]) * H_u_s_n

            chan_diff = np.zeros(n_batch * n_bs_ant * n_ue_ant)
            for batch_idx in range(n_batch):
                for tx_idx in range(n_bs_ant):
                    for rx_idx in range(n_ue_ant):
                        batch_tx_rx_idx = (batch_idx * n_ue_ant + rx_idx) * n_bs_ant + tx_idx
                        time_chan_ref = chan_matrix[tx_idx, rx_idx, :, batch_idx]
                        chan_gpu_pos = (cid_uid_idx * time_chan_size_per_link + batch_tx_rx_idx * Ntap + np.arange(Ntap))
                        temp_chan_gpu = time_chan_cplx[chan_gpu_pos]
                        time_chan_gpu = np.zeros_like(time_chan_ref)
                        gpu_tap_idx = fir_nz_idx_gpu.astype(int)
                        time_chan_gpu[gpu_tap_idx] = temp_chan_gpu
                        chan_diff[batch_tx_rx_idx] = np.max(np.abs(time_chan_ref - time_chan_gpu))
            check_res[cid_uid_idx, 4] = np.max(np.abs(chan_diff))

            if run_mode > 0:
                freq_chan_sc_ref = np.zeros((n_batch, n_ue_ant, n_bs_ant, N_sc), dtype=np.complex128)
                freq_chan_sc_diff = np.zeros(n_batch * n_bs_ant * n_ue_ant)
                freq_chan_prbg_diff = np.zeros(n_batch * n_bs_ant * n_ue_ant)
                freq_chan_normalize_coe = 1.0
                freq_chan_sc = freq_chan_sc_per_link[cid_uid_idx]

                for batch_idx in range(n_batch):
                    if run_mode == 2:
                        flen = n_ue_ant * n_bs_ant * N_sc
                        freq_chan_sc_batch = freq_chan_sc[batch_idx * flen : (batch_idx + 1) * flen].copy()

                    for tx_idx in range(n_bs_ant):
                        for rx_idx in range(n_ue_ant):
                            tx_rx_idx = rx_idx * n_bs_ant + tx_idx
                            cfr = cal_cfr_from_cir(
                                N_sc, N_sc_Prbg, sc_spacing_hz, f_samp, time_delay, cfo_hz,
                                time_seq[batch_idx], chan_matrix[tx_idx, rx_idx, :, batch_idx],
                                use_fft, N_fft, freq_convert_type,
                            )
                            freq_chan_ant_sc_ref = freq_chan_normalize_coe * cfr
                            freq_chan_sc_ref[batch_idx, rx_idx, tx_idx, :] = freq_chan_ant_sc_ref
                            if sc_sampling > 1:
                                not_cal_sc = np.where(np.mod(np.arange(N_sc), sc_sampling) != 0)[0]
                                freq_chan_ant_sc_ref = freq_chan_ant_sc_ref.copy()
                                freq_chan_ant_sc_ref[not_cal_sc] = 0

                            if run_mode == 2:
                                not_cal_sc = np.where(np.mod(np.arange(N_sc), sc_sampling) != 0)[0]
                                freq_chan_sc_batch_local = freq_chan_sc_batch.copy()
                                freq_chan_sc_batch_local[N_sc * tx_rx_idx + not_cal_sc] = 0
                                freq_chan_sc_gpu = freq_chan_sc_batch_local[N_sc * tx_rx_idx : N_sc * (tx_rx_idx + 1)]
                                freq_chan_sc_diff[(batch_idx * n_ue_ant * n_bs_ant) + tx_rx_idx] = np.max(np.abs(freq_chan_ant_sc_ref - freq_chan_sc_gpu))

                            N_sc_last_prbg = N_sc - (N_Prbg - 1) * N_sc_Prbg
                            if freq_convert_type == 0:
                                freq_chan_prbg_ref = freq_chan_ant_sc_ref[0::N_sc_Prbg]
                            elif freq_convert_type == 1:
                                if N_Prbg * N_sc_Prbg == N_sc:
                                    freq_chan_prbg_ref = freq_chan_ant_sc_ref[N_sc_Prbg // 2::N_sc_Prbg]
                                else:
                                    freq_chan_prbg_ref = np.zeros(N_Prbg, dtype=np.complex128)
                                    freq_chan_prbg_ref[: N_Prbg - 1] = freq_chan_ant_sc_ref[N_sc_Prbg // 2::N_sc_Prbg]
                                    freq_chan_prbg_ref[N_Prbg - 1] = freq_chan_ant_sc_ref[(N_Prbg - 1) * N_sc_Prbg + (N_sc - (N_Prbg - 1) * N_sc_Prbg) // 2]
                            elif freq_convert_type == 2:
                                if N_Prbg * N_sc_Prbg == N_sc:
                                    freq_chan_prbg_ref = freq_chan_ant_sc_ref[N_sc_Prbg - 1::N_sc_Prbg]
                                else:
                                    freq_chan_prbg_ref = np.zeros(N_Prbg, dtype=np.complex128)
                                    freq_chan_prbg_ref[: N_Prbg - 1] = freq_chan_ant_sc_ref[N_sc_Prbg - 1::N_sc_Prbg]
                                    freq_chan_prbg_ref[N_Prbg - 1] = freq_chan_ant_sc_ref[N_sc - 1]
                            elif freq_convert_type in (3, 4):
                                if N_Prbg * N_sc_Prbg == N_sc:
                                    n_cal = len(np.arange(0, N_sc_Prbg, sc_sampling))
                                    freq_chan_prbg_ref = np.mean(np.reshape(freq_chan_ant_sc_ref, (N_sc_Prbg, N_Prbg)), axis=0) * N_sc_Prbg / n_cal
                                else:
                                    freq_chan_prbg_ref = np.zeros(N_Prbg, dtype=np.complex128)
                                    n_cal = len(np.arange(0, N_sc_Prbg, sc_sampling))
                                    freq_chan_prbg_ref[: N_Prbg - 1] = np.mean(np.reshape(freq_chan_ant_sc_ref[: (N_Prbg - 1) * N_sc_Prbg], (N_sc_Prbg, N_Prbg - 1)), axis=0) * N_sc_Prbg / n_cal
                                    n_cal_last = len(np.arange(0, N_sc_last_prbg, sc_sampling))
                                    freq_chan_prbg_ref[N_Prbg - 1] = np.mean(freq_chan_ant_sc_ref[(N_Prbg - 1) * N_sc_Prbg :]) * N_sc_last_prbg / n_cal_last
                            else:
                                freq_chan_prbg_ref = np.zeros(N_Prbg, dtype=np.complex128)

                            freq_chan_prbg_offset = (cid_uid_idx * n_batch + batch_idx) * freq_chan_prbg_size_per_link
                            freq_chan_prbg_gpu = freq_chan_prbg[freq_chan_prbg_offset + N_Prbg * tx_rx_idx : freq_chan_prbg_offset + N_Prbg * (tx_rx_idx + 1)]
                            freq_chan_prbg_diff[(batch_idx * n_ue_ant * n_bs_ant) + tx_rx_idx] = np.max(np.abs(freq_chan_prbg_ref - freq_chan_prbg_gpu))

                check_res[cid_uid_idx, 6] = np.max(np.abs(freq_chan_sc_diff))
                check_res[cid_uid_idx, 7] = np.max(np.abs(freq_chan_prbg_diff))

            if sig_len_per_ant > 0:
                n_tx_ant = n_ue_ant if enable_swap_tx_rx else n_bs_ant
                n_rx_ant = n_bs_ant if enable_swap_tx_rx else n_ue_ant
                if proc_sig_freq == 0:
                    rx_sig_out_ref = reconstruct_time_domain_signal(
                        tx_sig_in, chan_matrix, cid_uid_idx, n_tx_ant, n_rx_ant,
                        batch_cum_len, sig_len_per_ant, len_fir, delay_samp, T_samp,
                        tti_idx, tti_len, cfo_hz, enable_swap_tx_rx,
                    )
                    rx_sig_out_offset = cid_uid_idx * sig_out_len_per_link
                    rx_sig_out_gpu = rx_sig_out[rx_sig_out_offset : rx_sig_out_offset + sig_out_len_per_link]
                else:
                    rx_sig_out_ref = reconstruct_frequency_domain_signal(
                        tx_sig_in, freq_chan_sc_ref, cid_uid_idx, n_tx_ant, n_rx_ant,
                        n_batch, N_sc, enable_swap_tx_rx,
                    )
                    rx_sig_out_offset = cid_uid_idx * n_rx_ant * N_sc * n_batch
                    rx_sig_out_gpu = rx_sig_out[rx_sig_out_offset : rx_sig_out_offset + n_rx_ant * N_sc * n_batch]

                check_res[cid_uid_idx, 5] = np.max(np.abs(rx_sig_out_ref - rx_sig_out_gpu))

    print_test_res(check_res, run_mode, sig_len_per_ant, precision, bool(verbose), "CDL")
    return check_res


def main():
    parser = argparse.ArgumentParser(description="Verify CDL channel H5 dumps from cdl_chan_ex.")
    parser.add_argument("h5_file", nargs="+", help="Path(s) to cdlChan*.h5 file(s)")
    parser.add_argument("--verbose", "-v", action="store_true", help="Print max abs error per link")
    parser.add_argument("--tti", type=int, default=None, help="TTI index (default: from filename)")
    args = parser.parse_args()

    all_pass = True
    for path in args.h5_file:
        for p in (Path(".").glob(path) if "*" in path else [Path(path)]):
            if not p.exists():
                print(f"File not found: {p}", file=sys.stderr)
                all_pass = False
                continue
            try:
                res = verify_cdl(str(p), verbose=int(args.verbose), tti_idx=args.tti)
                if np.max(np.abs(res[:, 2:])) >= (0.002 if "FP32" in str(p) else 0.015):
                    all_pass = False
            except Exception as e:
                print(f"Error verifying {p}: {e}", file=sys.stderr)
                raise
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
