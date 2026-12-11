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
Verify GPU TDL channel vs reference implementation using H5 dumps from tdl_chan_ex.

Usage:
  1. Run tdl_chan_ex with '-d' to generate tdlChan*.h5 files.
  2. Run: python verify_tdl.py <path/to/tdlChan_*.h5> [--verbose] [--tti TTI_IDX]

Example:
  python verify_tdl.py tdlChan_1cell1Ue_4x4_A30_dopp5_cfo200_runMode0_freqConvert1_scSampling1_FP32_swap0_TTI0.h5
  python verify_tdl.py tdlChan_*.h5 --verbose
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
from typing import Optional, List

from verify_chan_common import validated_tap_layout
from verify_chan_common import (
    TDL_PDP,
    simplified_tdl_los_matrix,
    CDL_DPA,
    scale_los_profile,
    parse_filename_options,
    read_complex_h5,
    cal_cfr_from_cir,
    reconstruct_frequency_domain_signal,
    reconstruct_time_domain_signal,
    print_test_res,
)


def _to_str(x) -> str:
    """Convert H5 scalar (bytes or int) to str for delay profile."""
    if hasattr(x, "decode"):
        return x.decode("utf-8") if isinstance(x, bytes) else str(x)
    return chr(int(x)) if np.issubdtype(type(x), np.integer) else str(x)


def load_pdp(chan_type: str) -> np.ndarray:
    """Load a TDL power delay profile from the built-in 38.141 tables.

    Args:
        chan_type: Profile name, e.g. ``'TDLA30-5-Low'``.

    Returns:
        numpy.ndarray of shape ``(nTaps, 2)`` with columns
        ``[delay_ns, power_dB]``.

    Raises:
        ValueError: If *chan_type* is not found in the TDL PDP tables.
    """
    profile = chan_type.split("-", 1)[0]
    if profile not in TDL_PDP:
        raise ValueError(f"chanType {chan_type!r} is not supported")
    return TDL_PDP[profile].copy()


def verify_tdl(
    tv_file_name: str,
    verbose: int = 0,
    tti_idx: Optional[int] = None,
) -> np.ndarray:
    """Verify a GPU TDL channel H5 dump against the Python reference.

    Reads configuration, random seeds, and GPU outputs from the H5 file,
    recomputes the TDL channel using 38.141 or 38.901 power delay profiles, and
    reports max absolute error per link.

    Args:
        tv_file_name: Path to a ``tdlChan*.h5`` file produced by
            ``tdl_chan_ex -d``.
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
    print(f"Checking TDL channel using file {tv_file_name}")

    if tti_idx is None:
        tti_idx, precision, enable_swap_tx_rx = parse_filename_options(tv_file_name)
        print(f"Auto detected TTI index: {tti_idx}")
    else:
        _, precision, enable_swap_tx_rx = parse_filename_options(tv_file_name)
    print(f"Auto detected data precision: FP{precision}")
    print(f"Auto detected swap tx/rx: {enable_swap_tx_rx}")

    with h5py.File(tv_file_name, "r") as f:
        tdl_cfg = f["tdlCfg"][()]
        if hasattr(tdl_cfg, "dtype") and tdl_cfg.dtype.names:
            cfg = {k: tdl_cfg[k].flat[0] for k in tdl_cfg.dtype.names}
        else:
            cfg = {"delayProfile": _to_str(tdl_cfg["delayProfile"]), "delaySpread": float(tdl_cfg["delaySpread"]),
                   "nCell": int(tdl_cfg["nCell"]), "nUe": int(tdl_cfg["nUe"]), "nBsAnt": int(tdl_cfg["nBsAnt"]),
                   "nUeAnt": int(tdl_cfg["nUeAnt"]), "maxDopplerShift": float(tdl_cfg["maxDopplerShift"]),
                   "f_samp": float(tdl_cfg["f_samp"]), "fBatch": float(tdl_cfg["fBatch"]),
                   "numPath": int(tdl_cfg["numPath"]), "cfoHz": float(tdl_cfg["cfoHz"]),
                   "sigLenPerAnt": int(tdl_cfg["sigLenPerAnt"]), "delay": float(tdl_cfg["delay"]),
                   "N_sc": int(tdl_cfg["N_sc"]), "N_sc_Prbg": int(tdl_cfg["N_sc_Prbg"]),
                   "scSpacingHz": float(tdl_cfg["scSpacingHz"]), "runMode": int(tdl_cfg["runMode"]),
                   "procSigFreq": int(tdl_cfg["procSigFreq"]), "freqConvertType": int(tdl_cfg["freqConvertType"]),
                   "scSampling": int(tdl_cfg["scSampling"])}
            try:
                cfg["delayProfile"] = _to_str(cfg.get("delayProfile", "A"))
            except Exception:
                pass

        def get_cfg(key, default=None):
            val = cfg.get(key) if isinstance(cfg, dict) else getattr(cfg, key, None)
            if val is None and default is not None:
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
        n_bs_ant = int(get_cfg("nBsAnt", 4))
        n_ue_ant = int(get_cfg("nUeAnt", 4))
        f_doppler = float(get_cfg("maxDopplerShift", 5))
        f_samp = float(get_cfg("f_samp", 61440000))
        num_path = int(get_cfg("numPath", 48))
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

        if sig_len_per_ant > 0 and proc_sig_freq != 0 and run_mode != 2:
            raise ValueError("frequency-domain signal verification requires runMode 2")

        simplified = bool(get_cfg("useSimplifiedPdp", 1))
        if simplified:
            if delay_profile == "A":
                delay_spread = 10 if delay_spread == 10 else 30
            elif delay_profile in ("B", "C"):
                delay_spread = {"B": 100, "C": 300}[delay_profile]
            pdp = load_pdp(f"TDL{delay_profile}{int(delay_spread)}-{int(f_doppler)}-Low")
        else:
            # 38.901 TDL and CDL share delay/power tables except the final E delay.
            pdp = CDL_DPA[delay_profile][:, :2].copy()
            if delay_profile == "E":
                pdp[-1, 0] = 20.6519  # Table 7.7.2-5 (CDL-E uses 20.6419).
            if "kFactorDb" in f:
                pdp = scale_los_profile(pdp, float(np.asarray(f["kFactorDb"]).ravel()[0]))
            pdp[:, 0] *= delay_spread
        los = delay_profile in ("D", "E")
        los_matrix = simplified_tdl_los_matrix(n_bs_ant, n_ue_ant) if simplified and los else None
        path_delays_ns = pdp[:, 0]
        fir_nz_idx_ref, fir_tap_map, len_fir = validated_tap_layout(f, path_delays_ns, f_samp)
        fir_pw = np.sqrt(10.0 ** (pdp[:, 1] / 10.0) / (np.sum(10.0 ** (pdp[:, 1] / 10.0)) * float(num_path)))
        if los:
            fir_pw[0] *= np.sqrt(num_path)
        Ntap_pdp = len(path_delays_ns)
        Ntap = len(np.unique(fir_tap_map))

        fir_nz_idx_gpu = np.array(f["firNzIdx"])
        fir_nz_pw_gpu = np.array(f["firNzPw"])
        batch_cum_len = np.array(f["batchCumLen"])
        t_batch = np.array(f["tBatch"]).ravel()
        n_batch = len(t_batch)
        time_chan = f["timeChan"]
        time_chan_re = np.array(time_chan["re"]) if "re" in time_chan.dtype.names else np.array(time_chan["re"])
        time_chan_im = np.array(time_chan["im"]) if "im" in time_chan.dtype.names else np.array(time_chan["im"])
        time_chan_cplx = time_chan_re + 1j * time_chan_im

        freq_chan_prbg = None
        freq_chan_prbg_size_per_link = 0
        if run_mode in (1, 2):
            freq_chan_prbg = read_complex_h5(f["freqChanPrbg"])
            freq_chan_prbg_size_per_link = n_bs_ant * n_ue_ant * int(np.ceil(N_sc / N_sc_Prbg))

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
                "Length of rx signal does not match sigLenPerAnt in TDL config!"
            )

        # Load per-link datasets while file is open
        theta_rand_per_link = [np.array(f["thetaRandLink" + str(i)]) for i in range(n_cell * n_ue)]
        freq_chan_sc_per_link = [read_complex_h5(f["freqChanScLink" + str(i)]) for i in range(n_cell * n_ue)] if run_mode == 2 else [None] * (n_cell * n_ue)

    tti_len = 0.001 / (sc_spacing_hz / 15e3)
    N_fft = 4096
    N_Prbg = int(np.ceil(N_sc / N_sc_Prbg))
    T_samp = 1 / f_samp
    delay_samp = int(round(time_delay / T_samp))
    time_chan_size_per_link = n_batch * Ntap * n_bs_ant * n_ue_ant
    corr_matrix = np.eye(n_bs_ant * n_ue_ant)

    check_res = np.zeros((n_cell * n_ue, 8))
    use_fft = 0

    print(f"TDL channel verification: {n_cell} cells, {n_ue} UEs, {n_bs_ant} nBsAnt, {n_ue_ant} nUeAnt, runMode {run_mode}, freqConvertType {freq_convert_type}.")

    for cell_idx in range(n_cell):
        for ue_idx in range(n_ue):
            cid_uid_idx = cell_idx * n_ue + ue_idx
            check_res[cid_uid_idx, 0] = cell_idx
            check_res[cid_uid_idx, 1] = ue_idx

            theta_rand_file = theta_rand_per_link[cid_uid_idx]
            theta_rand = np.zeros((n_bs_ant, n_ue_ant, Ntap_pdp, num_path, 2), dtype=np.float64)
            for rx_idx in range(n_ue_ant):
                for tx_idx in range(n_bs_ant):
                    for i_tap in range(Ntap_pdp):
                        for i_path in range(num_path):
                            pos = ((rx_idx * n_bs_ant + tx_idx) * Ntap_pdp + i_tap) * num_path + i_path
                            # Promote stored FP16 phases before multiplying by 2*pi.
                            theta_rand[tx_idx, rx_idx, i_tap, i_path, 0] = 2 * np.pi * float(theta_rand_file[2 * pos])
                            theta_rand[tx_idx, rx_idx, i_tap, i_path, 1] = 2 * np.pi * float(theta_rand_file[2 * pos + 1])

            chan_matrix = np.zeros((n_bs_ant, n_ue_ant, len_fir, n_batch), dtype=np.complex128)
            time_seq = t_batch + tti_idx * tti_len

            for idx_in in range(n_bs_ant):
                for idx_out in range(n_ue_ant):
                    for idx_tap in range(Ntap_pdp):
                        hsum = np.zeros(n_batch, dtype=np.complex128)
                        for idx_path in range(num_path):
                            alpha_0 = np.pi / 4 / num_path * (idx_tap + 1) / (Ntap_pdp + 2)
                            freq_rand_real = f_doppler * np.cos(np.pi / 2 / num_path * (idx_path + 0.5) + alpha_0)
                            freq_rand_imag = f_doppler * np.cos(np.pi / 2 / num_path * (idx_path + 0.5) - alpha_0)
                            h1 = fir_pw[idx_tap] * (
                                np.cos(2 * np.pi * freq_rand_real * time_seq + theta_rand[idx_in, idx_out, idx_tap, idx_path, 0])
                                + 1j * np.cos(2 * np.pi * freq_rand_imag * time_seq + theta_rand[idx_in, idx_out, idx_tap, idx_path, 1])
                            )
                            hsum = hsum + h1
                        if los and idx_tap == 0:
                            initial_los = (los_matrix[idx_out, idx_in] if los_matrix is not None
                                           else np.exp(1j * theta_rand[idx_in, idx_out, 0, 0, 0]))
                            hsum = fir_pw[0] * initial_los * np.exp(1j * 2 * np.pi * 0.7 * f_doppler * time_seq)
                        tap = fir_tap_map[idx_tap]
                        chan_matrix[idx_in, idx_out, tap - 1, :] = chan_matrix[idx_in, idx_out, tap - 1, :] + np.reshape(hsum, (1, 1, 1, n_batch))

            for idx_tap in range(len_fir):
                if idx_tap in (fir_tap_map - 1):
                    for batch_idx in range(n_batch):
                        tap1 = np.reshape(chan_matrix[:, :, idx_tap, batch_idx], (1, -1))
                        tap2 = (corr_matrix @ tap1.T).T
                        chan_matrix[:, :, idx_tap, batch_idx] = np.reshape(tap2, (n_bs_ant, n_ue_ant))

            check_res[cid_uid_idx, 2] = np.max(np.abs(fir_nz_idx_ref - fir_nz_idx_gpu))
            check_res[cid_uid_idx, 3] = np.max(np.abs(fir_pw - fir_nz_pw_gpu))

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
                        freq_chan_per_batch_len = n_ue_ant * n_bs_ant * N_sc
                        start = batch_idx * freq_chan_per_batch_len
                        freq_chan_sc_batch = freq_chan_sc[start : start + freq_chan_per_batch_len].copy()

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

    print_test_res(check_res, run_mode, sig_len_per_ant, precision, bool(verbose), "TDL")
    return check_res


def main():
    parser = argparse.ArgumentParser(description="Verify TDL channel H5 dumps from tdl_chan_ex.")
    parser.add_argument("h5_file", nargs="+", help="Path(s) to tdlChan*.h5 file(s)")
    parser.add_argument("--verbose", "-v", action="store_true", help="Print max abs error per link")
    parser.add_argument("--tti", type=int, default=None, help="TTI index (default: from filename)")
    args = parser.parse_args()

    all_pass = True
    for path in args.h5_file:
        for p in Path(".").glob(path) if "*" in path else [Path(path)]:
            if not p.exists():
                print(f"File not found: {p}", file=sys.stderr)
                all_pass = False
                continue
            try:
                res = verify_tdl(str(p), verbose=int(args.verbose), tti_idx=args.tti)
                if np.max(np.abs(res[:, 2:])) >= (0.002 if "FP32" in str(p) else 0.015):
                    all_pass = False
            except Exception as e:
                print(f"Error verifying {p}: {e}", file=sys.stderr)
                raise
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
