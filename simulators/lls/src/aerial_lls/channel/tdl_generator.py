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

"""Line-by-line translation seed for ``nr_matlab/channel/genTDL.m``."""

from __future__ import annotations

import math
from typing import Any as _Any

import numpy as np
import torch

from aerial_lls.runtime.host_snapshot import lazy_numpy
from aerial_lls.runtime.numerical_policy import (
    active_dtype_policy,
    active_fidelity_mode,
    resolve_device,
)


def _resolve_legacy_tdl_profile(
    channel: _Any,
    channel_type: str,
    profile_a: np.ndarray,
    profile_b: np.ndarray,
    profile_c: np.ndarray,
) -> tuple[np.ndarray, float, str]:
    """Resolve the existing legacy TDL power-delay profile, Doppler and correlation mode."""
    if channel_type == "TDLA30-5-Low":
        power_delay_profile = profile_a
        doppler_hz = 5
        mimo_correlation = "Low"
    elif channel_type == "TDLA30-10-Low":
        power_delay_profile = profile_a
        doppler_hz = 10
        mimo_correlation = "Low"
    elif channel_type == "TDLB100-400-Low":
        power_delay_profile = profile_b
        doppler_hz = 400
        mimo_correlation = "Low"
    elif channel_type == "TDLC300-100-Low":
        power_delay_profile = profile_c
        doppler_hz = 100
        mimo_correlation = "Low"
    elif channel_type == "TDL":
        if channel.DelayProfile == "TDL-A":
            power_delay_profile = profile_a
        elif channel.DelayProfile == "TDL-B":
            power_delay_profile = profile_b
        elif channel.DelayProfile == "TDL-C":
            power_delay_profile = profile_c
        else:
            raise ValueError("Undefined PDP!")
        doppler_hz = channel.MaximumDopplerShift
        mimo_correlation = channel.MIMOCorrelation
    else:
        raise ValueError("chanType is not supported ...")
    return (power_delay_profile, doppler_hz, mimo_correlation)


def genTDL(Chan, SysPar):
    """Generate custom quasi-static TDL fading channel filters."""

    chanType = Chan.type
    f_samp = Chan.f_samp
    T_samp = Chan.T_samp
    N_frame = SysPar.SimCtrl.N_frame
    lenSamp = N_frame * 10e-3 * f_samp
    Nin = Chan.Nin
    Nout = Chan.Nout

    pdp_A = np.array(
        [
            [0, -15.5],
            [10, 0],
            [15, -5.1],
            [20, -5.1],
            [25, -9.6],
            [50, -8.2],
            [65, -13.1],
            [75, -11.5],
            [105, -11.0],
            [135, -16.2],
            [150, -16.6],
            [290, -26.2],
        ],
        dtype=np.float64,
    )
    pdp_B = np.array(
        [
            [0, 0],
            [10, -2.2],
            [20, -0.6],
            [30, -0.6],
            [35, -0.3],
            [45, -1.2],
            [55, -5.9],
            [120, -2.2],
            [170, -0.8],
            [245, -6.3],
            [330, -7.5],
            [480, -7.1],
        ],
        dtype=np.float64,
    )
    pdp_C = np.array(
        [
            [0, -6.9],
            [65, 0],
            [70, -7.7],
            [190, -2.5],
            [195, -2.4],
            [200, -9.9],
            [240, -8.0],
            [325, -6.6],
            [520, -7.1],
            [1045, -13.0],
            [1510, -14.2],
            [2595, -16.0],
        ],
        dtype=np.float64,
    )

    pdp, f_doppler, MIMOcorrlation = _resolve_legacy_tdl_profile(
        channel=Chan,
        channel_type=chanType,
        profile_a=pdp_A,
        profile_b=pdp_B,
        profile_c=pdp_C,
    )

    if MIMOcorrlation != "Low":
        raise ValueError("MIMO correlation type is not supported ...")

    Npath = 48
    PathDelays = pdp[:, 0]
    firTapMap = _matlab_round(PathDelays * 1e-9 / T_samp).astype(int)
    firPw = 10 ** (pdp[:, 1] / 10)
    lenFir = int(_matlab_round(PathDelays[-1] * 1e-9 / T_samp) + 1)
    firPw = np.sqrt(firPw / (np.sum(firPw) * float(Npath)))
    NtapPdp = len(PathDelays)

    f_batch = 15e3
    NbatchSamp = int(_matlab_round(f_samp / f_batch))
    Nbatch = math.ceil(lenSamp / NbatchSamp)

    theta_shape = (Nin, Nout, NtapPdp, Npath, 2)
    stream = getattr(SysPar.SimCtrl, "matlabRngStream", None)
    if stream is None:
        thetaRand = np.random.rand(*theta_shape)
    else:
        thetaRand = np.asarray(
            stream.rand(np.prod(theta_shape)), dtype=np.float64
        ).reshape(theta_shape, order="F")
    thetaRand = 2 * thetaRand * np.pi

    device = resolve_device()
    if device.type == "cuda":
        return _gen_tdl_torch(
            Chan=Chan,
            theta_rand=thetaRand,
            fir_power=firPw,
            fir_tap_map=firTapMap,
            doppler=f_doppler,
            sample_period=T_samp,
            batch_samples=NbatchSamp,
            num_batches=Nbatch,
            fir_length=lenFir,
            device=device,
        )

    chanMatrix = np.zeros((Nin, Nout, lenFir, Nbatch), dtype=np.complex128)
    timeSeq = np.arange(Nbatch) * T_samp * NbatchSamp

    for idxIn in range(Nin):
        for idxOut in range(Nout):
            for idxTap in range(NtapPdp):
                hsum = np.zeros(Nbatch, dtype=np.complex128)
                for idxPath in range(Npath):
                    alpha_0 = np.pi / 4 / Npath * (idxTap + 1) / (NtapPdp + 2)
                    freqRand_real = f_doppler * np.cos(
                        np.pi / 2 / Npath * (idxPath + 0.5) + alpha_0
                    )
                    freqRand_imag = f_doppler * np.cos(
                        np.pi / 2 / Npath * (idxPath + 0.5) - alpha_0
                    )
                    h1 = firPw[idxTap] * (
                        np.cos(
                            2 * np.pi * freqRand_real * timeSeq
                            + thetaRand[idxIn, idxOut, idxTap, idxPath, 0]
                        )
                        + 1j
                        * np.cos(
                            2 * np.pi * freqRand_imag * timeSeq
                            + thetaRand[idxIn, idxOut, idxTap, idxPath, 1]
                        )
                    )
                    hsum = h1 + hsum
                chanMatrix[idxIn, idxOut, firTapMap[idxTap], :] = (
                    chanMatrix[idxIn, idxOut, firTapMap[idxTap], :] + hsum
                )

    Chan.chanMatrix = chanMatrix
    Chan.lenFir = lenFir
    Chan.NbatchSamp = NbatchSamp
    return Chan


def _gen_tdl_torch(
    Chan,
    theta_rand,
    fir_power,
    fir_tap_map,
    doppler,
    sample_period,
    batch_samples,
    num_batches,
    fir_length,
    device,
):
    """Generate the custom TDL realization with Torch tensor math.

    The MATLAB-compatible Threefry stream remains the source of the initial
    phases.  Only the deterministic sinusoid construction and tap reduction
    move to the selected device, so CPU and CUDA consume the same realization.
    """

    policy = active_dtype_policy()
    real_dtype = policy.real
    complex_dtype = policy.complex
    phases = torch.as_tensor(theta_rand, dtype=real_dtype, device=device)
    power = torch.as_tensor(fir_power, dtype=real_dtype, device=device)
    taps = torch.as_tensor(fir_tap_map, dtype=torch.int64, device=device)
    time = (
        torch.arange(num_batches, dtype=real_dtype, device=device)
        * float(sample_period)
        * int(batch_samples)
    )
    tap_index = torch.arange(phases.shape[2], dtype=real_dtype, device=device)[:, None]
    path_index = torch.arange(phases.shape[3], dtype=real_dtype, device=device)[None, :]
    alpha = math.pi / 4 / phases.shape[3] * (tap_index + 1) / (phases.shape[2] + 2)
    base = math.pi / 2 / phases.shape[3] * (path_index + 0.5)
    freq_real = float(doppler) * torch.cos(base + alpha)
    freq_imag = float(doppler) * torch.cos(base - alpha)
    phase_real = 2 * math.pi * freq_real[..., None] * time + phases[..., 0, None]
    phase_imag = 2 * math.pi * freq_imag[..., None] * time + phases[..., 1, None]
    paths = power[None, None, :, None, None] * torch.complex(
        torch.cos(phase_real), torch.cos(phase_imag)
    )
    reduced = paths.sum(dim=3).to(complex_dtype)
    matrix = torch.zeros(
        (int(Chan.Nin), int(Chan.Nout), int(fir_length), int(num_batches)),
        dtype=complex_dtype,
        device=device,
    )
    for source_tap, destination_tap in enumerate(taps.tolist()):
        matrix[:, :, destination_tap, :] += reduced[:, :, source_tap, :]

    Chan.chanMatrix_torch = matrix
    Chan.chanMatrix = lazy_numpy(matrix, enabled=active_fidelity_mode() == "fast")
    Chan.lenFir = int(fir_length)
    Chan.NbatchSamp = int(batch_samples)
    return Chan


def _matlab_round(x):
    x = np.asarray(x)
    return np.sign(x) * np.floor(np.abs(x) + 0.5)
