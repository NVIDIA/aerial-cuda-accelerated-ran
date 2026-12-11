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

"""Line-by-line translation seed for ``nr_matlab/pucch/LowPaprSeqGen.m``."""

from __future__ import annotations

from typing import Any

# TS 38.211 section 5.2.2.2 tables, encoded compactly as
# {-3: "0", -1: "1", 1: "2", 3: "3"}.  These are a complete transcription
# of the four explicit ``phi`` tables in ``pucch/LowPaprSeqGen.m``.
_SHORT_PHI = {
    6: (
        "013310",
        "031130",
        "000320",
        "222310",
        "222013",
        "021000",
        "023000",
        "012021",
        "010200",
        "002030",
        "023200",
        "010220",
        "223103",
        "223313",
        "222031",
        "222130",
        "011131",
        "001210",
        "000201",
        "022010",
        "030220",
        "020001",
        "220323",
        "220020",
        "223133",
        "220233",
        "221131",
        "221311",
        "221301",
        "220211",
    ),
    12: (
        "020003012220",
        "032023112333",
        "033203123030",
        "001333030210",
        "011232212102",
        "003200013123",
        "213111012220",
        "103100012120",
        "013201032332",
        "011001032310",
        "030330113320",
        "010110331120",
        "013001021033",
        "021133011010",
        "230233321213",
        "023110011320",
        "111120133102",
        "122123311020",
        "023311033030",
        "003013331020",
        "323230123210",
        "032302222303",
        "033310010230",
        "310301333010",
        "012023331033",
        "032133021212",
        "123021211021",
        "003330120320",
        "213221112302",
        "030300311230",
    ),
    18: (
        "131032013011222111",
        "303123010010321303",
        "032113012222213101",
        "003332023320031012",
        "221101200020112132",
        "302231211022133031",
        "031232012202331000",
        "220332303122120013",
        "020020032010001223",
        "313200120033323030",
        "000203223002313003",
        "003331101113200131",
        "010022101011331323",
        "220000230332013102",
        "031010220011302322",
        "320203310010030123",
        "010102301333210310",
        "013313101210111332",
        "020113200010022211",
        "333010131210200133",
        "022022301013031110",
        "201033102001012333",
        "002112201333313232",
        "310200033120132233",
        "311201010010222003",
        "002033313220003011",
        "011020311033013111",
        "003302310210301113",
        "102000223303301302",
        "032111121330123131",
    ),
    24: (
        "103132312010123010333000",
        "103220200201130333023300",
        "100211023101102232011300",
        "203101332122301000130100",
        "130013112323110232102100",
        "012002203110232101020000",
        "032312020210100001112200",
        "023121303101031110110330",
        "020311103210123121200000",
        "221012202120300310230200",
        "000130323201102232103230",
        "031321113322233200120230",
        "303102321101303113300300",
        "031313322023030012301100",
        "020113230213310301100030",
        "011020011312132013221100",
        "002133012112211302021110",
        "313120220030111110012200",
        "020200202000002002202200",
        "003321112012130101120310",
        "001110210130203033211200",
        "312130223103203111120000",
        "020302032101000023123330",
        "012011222331212110003210",
        "031011131130130301322100",
        "021001201022122333121210",
        "131133111310232200010100",
        "300133013222313013132100",
        "020202232001231032100000",
        "301231101310103132203000",
    ),
}


def LowPaprSeqGen(M_ZC: int, u: int, v: int):
    """Generate the low-PAPR base sequence used by DFT-s-OFDM DMRS."""

    np = _import_numpy()
    M_ZC = int(M_ZC)
    u = int(u)
    v = int(v)
    if M_ZC < 36 and M_ZC not in [6, 12, 18, 24, 30]:
        raise ValueError(
            "Sequence length (M_ZC) must be in {6, 12, 18, 24, 30} if less than 36."
        )

    rBase = np.zeros((M_ZC,), dtype=np.complex128)
    if M_ZC < 36:
        if M_ZC == 30:
            for rIdx in range(1, M_ZC + 1):
                rBase[rIdx - 1] = np.exp(-1j * np.pi * (u + 1) * rIdx * (rIdx + 1) / 31)
        else:
            if not 0 <= u < 30:
                raise ValueError("group number u must be between 0 and 29")
            decode = np.asarray([-3, -1, 1, 3], dtype=np.int8)
            phi = decode[
                np.fromiter(
                    (ord(char) - ord("0") for char in _SHORT_PHI[M_ZC][u]),
                    dtype=np.int8,
                )
            ]
            rBase = np.exp(1j * np.pi * phi / 4)
    else:
        # Preserve the historical NumPy prime-table limit.
        N_ZC = _largest_prime_below(min(M_ZC, 2000))
        qBar = N_ZC * (u + 1) / 31
        q = np.floor(qBar + 0.5) + v * ((-1) ** np.floor(2 * qBar))
        for rIdx in range(1, M_ZC + 1):
            m = (rIdx - 1) % N_ZC
            rBase[rIdx - 1] = np.exp(-1j * np.pi * q * m * (m + 1) / N_ZC)
    return rBase


def LowPaprSeqGen_torch(
    M_ZC: int,
    u: int,
    v: int,
    *,
    device=None,
    real_dtype=None,
):
    """Torch-native low-PAPR sequence generation for transform DMRS."""

    import math

    import torch

    from aerial_lls.runtime.numerical_policy import active_dtype_policy

    M_ZC, u, v = int(M_ZC), int(u), int(v)
    if M_ZC < 36 and M_ZC not in (6, 12, 18, 24, 30):
        raise ValueError(
            "Sequence length (M_ZC) must be in {6, 12, 18, 24, 30} if less than 36."
        )
    target = torch.device("cpu" if device is None else device)
    if real_dtype is None:
        real_dtype = active_dtype_policy().real
    if real_dtype not in (torch.float32, torch.float64):
        raise ValueError("real_dtype must be torch.float32 or torch.float64")
    index = torch.arange(1, M_ZC + 1, dtype=real_dtype, device=target)
    if M_ZC == 30:
        phase = -torch.pi * (u + 1) * index * (index + 1) / 31
    elif M_ZC < 36:
        if not 0 <= u < 30:
            raise ValueError("group number u must be between 0 and 29")
        decode = (-3, -1, 1, 3)
        phi = torch.tensor(
            [decode[int(char)] for char in _SHORT_PHI[M_ZC][u]],
            dtype=real_dtype,
            device=target,
        )
        phase = torch.pi * phi / 4
    else:
        n_zc = _largest_prime_below(M_ZC)
        q_bar = n_zc * (u + 1) / 31
        q = math.floor(q_bar + 0.5) + v * ((-1) ** math.floor(2 * q_bar))
        m = torch.remainder(index - 1, n_zc)
        phase = -torch.pi * q * m * (m + 1) / n_zc
    return torch.exp(1j * phase)


def _largest_prime_below(limit):
    import math

    for candidate in range(int(limit) - 1, 1, -1):
        if all(candidate % divisor for divisor in range(2, math.isqrt(candidate) + 1)):
            return candidate
    raise ValueError(f"No prime below sequence length {limit}")


def _import_numpy() -> Any:
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Install numpy to run native low-PAPR sequence generation"
        ) from exc
    return np
