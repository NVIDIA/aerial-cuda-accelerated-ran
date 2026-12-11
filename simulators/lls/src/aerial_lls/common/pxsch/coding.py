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

"""Shared PxSCH coding-parameter derivation."""

from __future__ import annotations

import math

from aerial_lls.interop.matlab.structure import struct

Z_LIST = [
    2,
    4,
    8,
    16,
    32,
    64,
    128,
    256,
    3,
    6,
    12,
    24,
    48,
    96,
    192,
    384,
    5,
    10,
    20,
    40,
    80,
    160,
    320,
    7,
    14,
    28,
    56,
    112,
    224,
    9,
    18,
    36,
    72,
    144,
    288,
    11,
    22,
    44,
    88,
    176,
    352,
    13,
    26,
    52,
    104,
    208,
    15,
    30,
    60,
    120,
    240,
]


def _resolve_pxsch_modulation_and_code_rate(pdu, pdschTable):
    """Resolve the MCS table, reserved override, and modulation label before code-rate normalization."""
    pi2BPSK = 1 if pdu.qamModOrder == 1 else 0
    mcs = pdu.mcsIndex
    mcsTable = pdu.mcsTable
    if mcsTable == 0:
        mcs_table = pdschTable.McsTable1
    elif mcsTable == 1:
        mcs_table = pdschTable.McsTable2
    elif mcsTable == 2:
        mcs_table = pdschTable.McsTable3
    elif mcsTable == 3:
        mcs_table = pdschTable.McsTable4
    elif mcsTable == 4:
        mcs_table = pdschTable.McsTable5
    elif mcsTable == 5:
        mcs_table = pdschTable.McsTable6
    else:
        raise ValueError("mcsTable is not supported")
    if mcs == 100:
        qam = 2
        codeRate = 1024
    elif (
        mcsTable == 3
        and mcs > 26
        or (mcsTable in [1, 4, 5] and mcs > 27)
        or (mcsTable in [0, 2] and mcs > 28)
    ):
        qam = pdu.qamModOrder
        codeRate = pdu.targetCodeRate / 10
    else:
        factor = 2 if pi2BPSK else 1
        (qam_table, code_rate_table) = mcs_table[mcs]
        qam = qam_table / factor
        codeRate = code_rate_table * factor
    qamstr_by_qam = {
        1: "pi/2-BPSK",
        2: "QPSK",
        4: "16QAM",
        6: "64QAM",
        8: "256QAM",
        10: "1024QAM",
    }
    qamstr = qamstr_by_qam[int(qam)]
    return (qam, codeRate, qamstr)


def _derive_pxsch_transport_block_size(alloc, pdschTable, pdu, codeRate, qam):
    """Calculate the transport-block size with the existing rounding and reserved-MCS override."""
    nPrb = alloc.nPrb
    N_data = alloc.N_data
    nl = alloc.nl
    TBS_table = pdschTable.TBS_table
    Nre = min(156, N_data / nPrb) * nPrb
    Ninfo = Nre * codeRate * qam * nl
    if Ninfo <= 3824:
        n = max(3, math.floor(math.log2(Ninfo)) - 6)
        Ninfo_prime = max(24, 2**n * math.floor(Ninfo / 2**n))
        valid_tbs = [tbs for tbs in TBS_table if tbs >= Ninfo_prime]
        TBS = valid_tbs[0]
    else:
        n = math.floor(math.log2(Ninfo - 24)) - 5
        Ninfo_prime = max(3840, 2**n * _matlab_round((Ninfo - 24) / 2**n))
        if codeRate < 1 / 4:
            C = math.ceil((Ninfo + 24) / 3816)
            TBS = 8 * C * math.ceil((Ninfo_prime + 24) / (8 * C)) - 24
        elif Ninfo_prime > 8424:
            C = math.ceil((Ninfo_prime + 24) / 8424)
            TBS = 8 * C * math.ceil((Ninfo_prime + 24) / (8 * C)) - 24
        else:
            C = 1
            TBS = 8 * C * math.ceil((Ninfo_prime + 24) / (8 * C)) - 24
    if (
        pdu.mcsTable == 3
        and pdu.mcsIndex > 26
        or (pdu.mcsTable in [1, 4, 5] and pdu.mcsIndex > 27)
        or (pdu.mcsTable in [0, 2] and pdu.mcsIndex > 28)
    ):
        TBS = pdu.TBSize * 8
    return TBS


def _derive_pxsch_lifting_parameters(BGN, B, K_prime):
    """Choose the base-graph lifting size, lifting-set index, codeword length, and filler count."""
    if BGN == 1:
        K_b = 22
    elif B > 640:
        K_b = 10
    elif B > 560:
        K_b = 9
    elif B > 192:
        K_b = 8
    else:
        K_b = 6
    diffs = [z * K_b - K_prime for z in Z_LIST]
    diffs = [diff if diff >= 0 else math.inf for diff in diffs]
    index = min(range(len(diffs)), key=diffs.__getitem__)
    Zc = Z_LIST[index]
    if 0 <= index <= 7:
        i_LS = 1
    elif 8 <= index <= 15:
        i_LS = 2
    elif 16 <= index <= 22:
        i_LS = 3
    elif 23 <= index <= 28:
        i_LS = 4
    elif 29 <= index <= 34:
        i_LS = 5
    elif 35 <= index <= 40:
        i_LS = 6
    elif 41 <= index <= 45:
        i_LS = 7
    else:
        i_LS = 8
    K = Zc * 22 if BGN == 1 else Zc * 10
    F = K - K_prime
    return (Zc, i_LS, K, F)


def derive_coding_main(pdu, alloc, pdschTable):
    coding = struct()
    qam, codeRate, qamstr = _resolve_pxsch_modulation_and_code_rate(pdu, pdschTable)

    coding.mcsTable = pdu.mcsTable
    coding.mcs = pdu.mcsIndex
    coding.qamstr = qamstr
    coding.qam = int(qam)
    coding.codeRate = codeRate
    codeRate = codeRate / 1024

    TBS = _derive_pxsch_transport_block_size(
        alloc=alloc, pdschTable=pdschTable, pdu=pdu, codeRate=codeRate, qam=qam
    )

    coding.TBS = TBS

    if (TBS <= 292) or ((TBS <= 3824) and (codeRate <= 0.67)) or (codeRate <= 0.25):
        BGN = 2
    else:
        BGN = 1
    coding.BGN = BGN

    if TBS > 3824:
        CRC = "24A"
        B = TBS + 24
    else:
        CRC = "16"
        B = TBS + 16
    coding.CRC = CRC
    coding.B = B

    K_cb = 8448 if BGN == 1 else 3840
    if B <= K_cb:
        C = 1
        B_prime = B
    else:
        L = 24
        C = math.ceil(B / (K_cb - L))
        B_prime = B + C * L

    K_prime = B_prime / C
    Zc, i_LS, K, F = _derive_pxsch_lifting_parameters(BGN, B, K_prime)

    maxLayers = min(pdu.maxLayers, 4)
    maxQm = pdu.maxQm
    n_PRB_LBRM = pdu.n_PRB_LBRM
    if pdu.I_LBRM:
        R_LBRM = 2 / 3
        maxRate = 948 / 1024
        N_RE_LBRM = 156 * n_PRB_LBRM
        Ninfo_LBRM = N_RE_LBRM * maxQm * maxRate * maxLayers
        n_LBRM = math.floor(math.log2(Ninfo_LBRM - 24)) - 5
        Ninfo_prime_LBRM = max(
            3840,
            2**n_LBRM * _matlab_round((Ninfo_LBRM - 24) / 2**n_LBRM),
        )
        C_LBRM = math.ceil((Ninfo_prime_LBRM + 24) / 8424)
        TBS_LBRM = 8 * C_LBRM * math.ceil((Ninfo_prime_LBRM + 24) / (8 * C_LBRM)) - 24
        Nref = math.floor(TBS_LBRM / (C * R_LBRM))
    else:
        Nref = 0

    coding.C = C
    coding.Zc = Zc
    coding.i_LS = i_LS
    coding.K = K
    coding.F = F
    coding.K_prime = K_prime
    coding.rvIdx = pdu.rvIndex
    coding.Nref = Nref
    coding.I_LBRM = pdu.I_LBRM
    coding.maxLayers = maxLayers
    coding.maxQm = maxQm
    coding.n_PRB_LBRM = n_PRB_LBRM
    return coding


def _matlab_round(value):
    """Match MATLAB ``round``: halfway values round away from zero."""
    if value >= 0:
        return math.floor(value + 0.5)
    return math.ceil(value - 0.5)
