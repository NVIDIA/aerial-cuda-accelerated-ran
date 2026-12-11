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

"""Line-by-line translation seed for ``nr_matlab/channel/genCDL.m``."""

from __future__ import annotations

import math
from typing import Any as _Any

import numpy as np

from aerial_lls.channel.cdl_parameters import CDL_PARAM


def _resolve_legacy_cdl_profile(
    channel: _Any, delay_profile: str
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve the existing legacy CDL delay-angle and per-cluster parameter tables."""
    if delay_profile == "CDL-A":
        delay_angle_parameters = np.array(CDL_PARAM["DPA_A"], dtype=np.float64)
        cluster_parameters = np.array(CDL_PARAM["PCP_A"], dtype=np.float64)
    elif delay_profile == "CDL-B":
        delay_angle_parameters = np.array(CDL_PARAM["DPA_B"], dtype=np.float64)
        cluster_parameters = np.array(CDL_PARAM["PCP_B"], dtype=np.float64)
    elif delay_profile == "CDL-C":
        delay_angle_parameters = np.array(CDL_PARAM["DPA_C"], dtype=np.float64)
        cluster_parameters = np.array(CDL_PARAM["PCP_C"], dtype=np.float64)
    elif delay_profile == "CDL-D":
        delay_angle_parameters = np.array(CDL_PARAM["DPA_D"], dtype=np.float64)
        cluster_parameters = np.array(CDL_PARAM["PCP_D"], dtype=np.float64)
    elif delay_profile == "CDL-E":
        delay_angle_parameters = np.array(CDL_PARAM["DPA_E"], dtype=np.float64)
        cluster_parameters = np.array(CDL_PARAM["PCP_E"], dtype=np.float64)
    elif delay_profile == "CDL_customized":
        delay_angle_parameters = np.array(channel.CDL_DPA, dtype=np.float64)
        cluster_parameters = np.array(channel.CDL_PCP, dtype=np.float64)
    else:
        raise ValueError("chanType is not supported ...")
    return (delay_angle_parameters, cluster_parameters)


def genCDL(Chan, SysPar):
    """Generate custom quasi-static CDL fading channel filters."""

    d2pi = np.pi / 180

    DelayProfile = Chan.DelayProfile
    DelaySpread = Chan.DelaySpread
    dopplerHz = Chan.MaximumDopplerShift
    f_samp = Chan.f_samp
    T_samp = Chan.T_samp
    N_frame = SysPar.SimCtrl.N_frame
    lenSamp = N_frame * 10e-3 * f_samp

    UeAntSize = Chan.UE_AntArraySize
    UeAntSpacing = Chan.UE_AntSpacing
    UeAntPolarAngles = Chan.UE_AntPolarizationAngles
    UeAntPattern = Chan.UE_AntPattern

    BsAntSize = Chan.gNB_AntArraySize
    BsAntSpacing = Chan.gNB_AntSpacing
    BsAntPolarAngles = Chan.gNB_AntPolarizationAngles
    BsAntPattern = Chan.gNB_AntPattern

    v_direction = [90, 0]

    DPA, PCP = _resolve_legacy_cdl_profile(Chan, DelayProfile)

    PathDelays = DPA[:, 0]
    AveragePathGains = DPA[:, 1]
    AnglesAoD = DPA[:, 3]
    AnglesAoA = DPA[:, 2]
    AnglesZoD = DPA[:, 5]
    AnglesZoA = DPA[:, 4]
    c_ASD = PCP[1]
    c_ASA = PCP[0]
    c_ZSD = PCP[3]
    c_ZSA = PCP[2]
    XPR = PCP[4]

    RayOffsetAngles = np.array(
        [
            0.0447,
            -0.0447,
            0.1413,
            -0.1413,
            0.2492,
            -0.2492,
            0.3715,
            -0.3715,
            0.5129,
            -0.5129,
            0.6797,
            -0.6797,
            0.8844,
            -0.8844,
            1.1481,
            -1.1481,
            1.5195,
            -1.5195,
            2.1551,
            -2.1551,
        ],
        dtype=np.float64,
    )

    PathDelays = PathDelays * DelaySpread

    numBsAnt = math.prod(BsAntSize)
    numUeAnt = math.prod(UeAntSize)
    numClusters = len(PathDelays)
    numRays = 20

    firTapMap = _matlab_round(PathDelays / T_samp).astype(int)
    firPw = 10 ** (AveragePathGains / 10)
    lenFir = int(_matlab_round(PathDelays[-1] / T_samp) + 1)
    firPw = firPw / np.sum(firPw)

    f_batch = 15e3
    NbatchSamp = int(_matlab_round(f_samp / f_batch))
    Nbatch = math.ceil(lenSamp / NbatchSamp)
    timeSeq = np.arange(Nbatch) * T_samp * NbatchSamp

    H = np.zeros((numUeAnt, numBsAnt, lenFir, Nbatch), dtype=np.complex128)
    stream = getattr(SysPar.SimCtrl, "matlabRngStream", None)
    if stream is None:
        phase_uniforms = np.random.rand(numClusters, numRays, 4)
    else:
        phase_uniforms = np.asarray(
            stream.rand(numClusters * numRays * 4), dtype=np.float64
        ).reshape((numClusters, numRays, 4), order="F")
    PHI = 2 * np.pi * (phase_uniforms - 0.5)

    rayCoupling = np.zeros((4, lenFir, numRays), dtype=int)
    for idx in range(4):
        for firNzIdx in range(lenFir):
            rayCoupling[idx, firNzIdx, :] = _matlab_randperm(stream, numRays)

    ueAntLocs = np.zeros((3, numUeAnt), dtype=np.float64)
    bsAntLocs = np.zeros((3, numBsAnt), dtype=np.float64)
    ueAntPolarAngles = np.zeros(numUeAnt, dtype=np.float64)
    bsAntPolarAngles = np.zeros(numBsAnt, dtype=np.float64)

    for u in range(numUeAnt):
        mAnt, nAnt, pAnt = findAntLoc(u, UeAntSize)
        ueAntLocs[:, u] = [0, nAnt * UeAntSpacing[1], mAnt * UeAntSpacing[0]]
        ueAntPolarAngles[u] = UeAntPolarAngles[pAnt]

    for s in range(numBsAnt):
        mAnt, nAnt, pAnt = findAntLoc(s, BsAntSize)
        bsAntLocs[:, s] = [0, nAnt * BsAntSpacing[1], mAnt * BsAntSpacing[0]]
        bsAntPolarAngles[s] = BsAntPolarAngles[pAnt]

    kappa_inv_sqrt = np.sqrt(1 / (10 ** (XPR / 10)))

    for u in range(numUeAnt):
        d_bar_rx_u = ueAntLocs[:, u]
        zetaUeAnt = ueAntPolarAngles[u]

        for s in range(numBsAnt):
            d_bar_tx_s = bsAntLocs[:, s]
            zetaBsAnt = bsAntPolarAngles[s]

            for n in range(numClusters):
                H_u_s_n = np.zeros(Nbatch, dtype=np.complex128)

                phi_n_AOD = AnglesAoD[n]
                phi_n_AOA = AnglesAoA[n]
                theta_n_ZOD = AnglesZoD[n]
                theta_n_ZOA = AnglesZoA[n]

                idxASD = rayCoupling[0, n, :]
                idxASA = rayCoupling[1, n, :]
                idxZSD = rayCoupling[2, n, :]
                idxZSA = rayCoupling[3, n, :]

                for m in range(numRays):
                    phi_n_m_AOD = phi_n_AOD + c_ASD * RayOffsetAngles[idxASD[m]]
                    phi_n_m_AOA = phi_n_AOA + c_ASA * RayOffsetAngles[idxASA[m]]
                    theta_n_m_ZOD = theta_n_ZOD + c_ZSD * RayOffsetAngles[idxZSD[m]]
                    theta_n_m_ZOA = theta_n_ZOA + c_ZSA * RayOffsetAngles[idxZSA[m]]

                    F_rx_u_theta, F_rx_u_phi = calc_Field(
                        antPattern=UeAntPattern,
                        theta=theta_n_m_ZOA,
                        phi=phi_n_m_AOA,
                        zeta=zetaUeAnt,
                    )
                    term1 = np.array([F_rx_u_theta, F_rx_u_phi], dtype=np.complex128)

                    PHI_4 = PHI[n, m, :]
                    term2 = np.array(
                        [
                            [
                                np.exp(1j * PHI_4[0]),
                                kappa_inv_sqrt * np.exp(1j * PHI_4[1]),
                            ],
                            [
                                kappa_inv_sqrt * np.exp(1j * PHI_4[2]),
                                np.exp(1j * PHI_4[3]),
                            ],
                        ],
                        dtype=np.complex128,
                    )

                    F_tx_s_theta, F_tx_s_phi = calc_Field(
                        antPattern=BsAntPattern,
                        theta=theta_n_m_ZOD,
                        phi=phi_n_m_AOD,
                        zeta=zetaBsAnt,
                    )
                    term3 = np.array([F_tx_s_theta, F_tx_s_phi], dtype=np.complex128)

                    r_head_rx_n_m = np.array(
                        [
                            np.sin(theta_n_m_ZOA * d2pi) * np.cos(phi_n_m_AOA * d2pi),
                            np.sin(theta_n_m_ZOA * d2pi) * np.sin(phi_n_m_AOA * d2pi),
                            np.cos(theta_n_m_ZOA * d2pi),
                        ]
                    )
                    term4 = np.exp(1j * 2 * np.pi * (r_head_rx_n_m @ d_bar_rx_u))

                    r_head_tx_n_m = np.array(
                        [
                            np.sin(theta_n_m_ZOD * d2pi) * np.cos(phi_n_m_AOD * d2pi),
                            np.sin(theta_n_m_ZOD * d2pi) * np.sin(phi_n_m_AOD * d2pi),
                            np.cos(theta_n_m_ZOD * d2pi),
                        ]
                    )
                    term5 = np.exp(1j * 2 * np.pi * (r_head_tx_n_m @ d_bar_tx_s))

                    v_head_rx = np.array(
                        [
                            np.sin(v_direction[0] * d2pi)
                            * np.cos(v_direction[1] * d2pi),
                            np.sin(v_direction[0] * d2pi)
                            * np.sin(v_direction[1] * d2pi),
                            np.cos(v_direction[0] * d2pi),
                        ]
                    )
                    term6 = np.exp(
                        1j
                        * 2
                        * np.pi
                        * (r_head_rx_n_m @ v_head_rx)
                        * dopplerHz
                        * timeSeq
                    )

                    H_u_s_n = H_u_s_n + (term1 @ term2 @ term3) * term4 * term5 * term6

                H[u, s, firTapMap[n], :] = (
                    H[u, s, firTapMap[n], :]
                    + np.sqrt(firPw[n]) / np.sqrt(numRays) * H_u_s_n
                )

    if Chan.link_direction == "Downlink":
        Chan.chanMatrix = np.transpose(H, (1, 0, 2, 3))
    else:
        Chan.chanMatrix = H
    Chan.lenFir = lenFir
    Chan.NbatchSamp = NbatchSamp
    return Chan


def findAntLoc(u, AntSize):
    M = AntSize[0]
    N = AntSize[1]
    P = AntSize[2]
    del M

    pAnt = u % P
    nAnt = (u // P) % N
    mAnt = u // (P * N)
    return mAnt, nAnt, pAnt


def calc_A_dB_3D(theta, phi):
    theta_3dB = 65
    SLA_v = 30
    A_dB_theta = -min(12 * ((theta - 90) / theta_3dB) ** 2, SLA_v)

    phi_3dB = 65
    A_max = 30
    A_dB_phi = -min(12 * (phi / phi_3dB) ** 2, A_max)
    A_dB_3D = -min(-(A_dB_theta + A_dB_phi), A_max)
    return A_dB_3D


def calc_Field(antPattern, theta, phi, zeta):
    if antPattern == "38.901":
        G_E_max = 8
        A_dB_3D = G_E_max + calc_A_dB_3D(theta, phi)
        A = 10 ** (A_dB_3D / 10)
    elif antPattern == "isotropic":
        A = 1
    else:
        raise ValueError("antPattern is not supported ...")

    F_theta = np.sqrt(A) * np.cos(zeta * np.pi / 180)
    F_phi = np.sqrt(A) * np.sin(zeta * np.pi / 180)
    return F_theta, F_phi


def _matlab_round(x):
    x = np.asarray(x)
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def _matlab_randperm(stream, count):
    """Return zero-based ``randperm(count)`` using MATLAB's active stream."""

    if stream is None:
        return np.random.permutation(count)
    uniforms = np.asarray(stream.rand(count), dtype=np.float64)
    return np.argsort(uniforms, kind="stable")
