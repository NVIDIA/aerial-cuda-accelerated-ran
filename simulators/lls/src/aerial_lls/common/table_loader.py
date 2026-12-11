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

"""Line-by-line translation of ``nr_matlab/pxsch/loadTable.m``."""

from __future__ import annotations

import json
from functools import lru_cache

from aerial_lls.common.precoding import precoding_matrices
from aerial_lls.interop.matlab.structure import struct
from aerial_lls.package_data import resource_path

TBS_TABLE = [
    24,
    32,
    40,
    48,
    56,
    64,
    72,
    80,
    88,
    96,
    104,
    112,
    120,
    128,
    136,
    144,
    152,
    160,
    168,
    176,
    184,
    192,
    208,
    224,
    240,
    256,
    272,
    288,
    304,
    320,
    336,
    352,
    368,
    384,
    408,
    432,
    456,
    480,
    504,
    528,
    552,
    576,
    608,
    640,
    672,
    704,
    736,
    768,
    808,
    848,
    888,
    928,
    984,
    1032,
    1064,
    1128,
    1160,
    1192,
    1224,
    1256,
    1288,
    1320,
    1352,
    1416,
    1480,
    1544,
    1608,
    1672,
    1736,
    1800,
    1864,
    1928,
    2024,
    2088,
    2152,
    2216,
    2280,
    2408,
    2472,
    2536,
    2600,
    2664,
    2728,
    2792,
    2856,
    2976,
    3104,
    3240,
    3368,
    3496,
    3624,
    3752,
    3824,
]


def loadTable():
    """Return a lightweight table view backed by process-local static assets.

    Callers add case-specific top-level fields such as ``SimCtrl`` and channel
    estimation coefficients.  A shallow copy keeps those assignments isolated
    while avoiding repeated JSON/NPZ parsing, FFTs, and precoder construction.
    The static nested arrays are treated as read-only by the model.
    """

    return _load_table_cached().copy()


@lru_cache(maxsize=1)
def _load_table_cached():
    np = _import_numpy()
    data = _load_pxsch_tables()
    prach_data = _load_prach_tables()
    pucch_data = _load_pucch_tables()
    table = struct()
    table.TBS_table = [
        int(row[0] if isinstance(row, list) else row) for row in data["TBS_table"]
    ]
    table.McsTable1 = _mcs_dict(data["McsTable1"])
    table.McsTable2 = _mcs_dict(data["McsTable2"])
    table.McsTable3 = _mcs_dict(data["McsTable3"])
    table.McsTable4 = _mcs_dict(data["McsTable4"])
    table.McsTable5 = _mcs_dict(data["McsTable5"])
    table.McsTable6 = _mcs_dict(data["McsTable6"])
    table.BPSK_mapping = _complex_mapping(data, "BPSK_mapping")
    table.QPSK_mapping = _complex_mapping(data, "QPSK_mapping")
    table.QAM16_mapping = _complex_mapping(data, "QAM16_mapping")
    table.QAM64_mapping = _complex_mapping(data, "QAM64_mapping")
    table.QAM256_mapping = _complex_mapping(data, "QAM256_mapping")
    table.QAM1024_mapping = _qam1024_mapping(np)
    table.d_qpsk = np.sqrt(0.5)
    table.d_qam16 = np.sqrt(0.1)
    table.d_qam64 = np.sqrt(1 / 42)
    table.d_qam256 = np.sqrt(1 / 170)
    table.QAM4_LLR = _load_qam_llr("QAM4")
    table.QAM16_LLR = _load_qam_llr("QAM16")
    table.QAM64_LLR = _load_qam_llr("QAM64")
    table.QAM256_LLR = _load_qam_llr("QAM256")
    table.fOCC_table = [
        int(row[0] if isinstance(row, list) else row) for row in data["fOCC_table"]
    ]
    table.tOCC_table = [
        int(row[0] if isinstance(row, list) else row) for row in data["tOCC_table"]
    ]
    table.grid_table = [
        int(row[0] if isinstance(row, list) else row) for row in data["grid_table"]
    ]
    table.crcTable_11 = data["crcTable_11"]
    table.crcTable_16 = data["crcTable_16"]
    table.crcTable_24A = data["crcTable_24A"]
    table.crcTable_24B = data["crcTable_24B"]
    table.crcTable_24C = data["crcTable_24C"]
    table.srs_BW_table = np.asarray(data["srs_BW_table"])
    table.srsLowPaprTable0 = np.asarray(data["srsLowPaprTable0"])
    table.srsLowPaprTable1 = np.asarray(data["srsLowPaprTable1"])
    table.srsPrimes = np.asarray(data["srsPrimes"])
    table.srsFocc = np.asarray(data["srsFocc_re"]) + 1j * np.asarray(data["srsFocc_im"])
    table.srsFocc_comb2 = np.conj(np.fft.fft(np.eye(8), axis=0))
    table.srsFocc_comb4 = np.conj(np.fft.fft(np.eye(12), axis=0))
    csirs = _csirs_tables()
    table.noCdmTable = csirs.noCdmTable
    table.fdCdm2Table = csirs.fdCdm2Table
    table.cdm4Table = csirs.cdm4Table
    table.cdm8Table = csirs.cdm8Table
    table.csirsLocTable = csirs.csirsLocTable
    table.PM_W = precoding_matrices()
    table.prachCfg_FR1TDD = _prach_config_rows(
        prach_data["prachCfg_FR1TDD"], "SubframeNumber", "PRACHSlotsPerSubframe"
    )
    table.prachCfg_FR1FDD = _prach_config_rows(
        prach_data["prachCfg_FR1FDD"], "SubframeNumber", "PRACHSlotsPerSubframe"
    )
    table.prachCfg_FR2 = _prach_config_rows(
        prach_data["prachCfg_FR2"], "SlotNumber", "PRACHSlotsPer60kHzSlot"
    )
    table.table_NCS_1p25k = prach_data["table_NCS_1p25k"]
    table.table_NCS_5k = prach_data["table_NCS_5k"]
    table.table_NCS_15kplus = prach_data["table_NCS_15kplus"]
    table.kBar_table = prach_data["kBar_table"]
    with resource_path("table_logIdx2u_839.txt").open("r", encoding="utf-8") as source:
        table.table_logIdx2u_839 = _import_numpy().loadtxt(source, dtype=int)
    with resource_path("table_logIdx2u_139.txt").open("r", encoding="utf-8") as source:
        table.table_logIdx2u_139 = _import_numpy().loadtxt(source, dtype=int)
    table.r = pucch_data.r
    table.tOCC = pucch_data.tOCC
    table.tOCC_cell = pucch_data.tOCC_cell
    return table


def _qam1024_mapping(np):
    """Return TS 38.211 1024QAM mapping with serialized bit 0 as the LSB."""

    indices = np.arange(1024, dtype=np.uint16)
    bits = ((indices[:, None] >> np.arange(10, dtype=np.uint16)) & 1).astype(np.float64)

    def pam32(axis_bits):
        signed = 1 - 2 * axis_bits
        return signed[:, 0] * (
            16
            - signed[:, 1]
            * (8 - signed[:, 2] * (4 - signed[:, 3] * (2 - signed[:, 4])))
        )

    return (pam32(bits[:, 0::2]) + 1j * pam32(bits[:, 1::2])) / np.sqrt(682)


@lru_cache(maxsize=1)
def _csirs_tables():
    """Translate the five CSI-RS MAT tables loaded by MATLAB ``loadTable``."""

    location = struct(
        KBarLBar=[
            [[0, 0], [4, 0], [8, 0]],
            [[0, 0]],
            [[0, 0]],
            [[0, 0], [2, 0]],
            [[0, 0], [0, 1]],
            [[0, 0], [1, 0], [2, 0], [3, 0]],
            [[0, 0], [1, 0], [0, 1], [1, 1]],
            [[0, 0], [1, 0]],
            [[0, 0], [1, 0], [2, 0], [3, 0], [4, 0], [5, 0]],
            [[0, 0], [1, 0], [2, 0]],
            [[0, 0], [1, 0], [2, 0], [3, 0], [0, 1], [1, 1], [2, 1], [3, 1]],
            [[0, 0], [1, 0], [2, 0], [3, 0]],
            [
                [0, 0],
                [1, 0],
                [2, 0],
                [0, 1],
                [1, 1],
                [2, 1],
                [0, 0],
                [1, 0],
                [2, 0],
                [0, 1],
                [1, 1],
                [2, 1],
            ],
            [[0, 0], [1, 0], [2, 0], [0, 0], [1, 0], [2, 0]],
            [[0, 0], [1, 0], [2, 0]],
            [
                [0, 0],
                [1, 0],
                [2, 0],
                [3, 0],
                [0, 1],
                [1, 1],
                [2, 1],
                [3, 1],
                [0, 0],
                [1, 0],
                [2, 0],
                [3, 0],
                [0, 1],
                [1, 1],
                [2, 1],
                [3, 1],
            ],
            [[0, 0], [1, 0], [2, 0], [3, 0], [0, 0], [1, 0], [2, 0], [3, 0]],
            [[0, 0], [1, 0], [2, 0], [3, 0]],
        ],
        CDMGroupIndices=[
            [0, 0, 0],
            0,
            0,
            [0, 1],
            [0, 1],
            [0, 1, 2, 3],
            [0, 1, 2, 3],
            [0, 1],
            [0, 1, 2, 3, 4, 5],
            [0, 1, 2],
            list(range(8)),
            list(range(4)),
            list(range(12)),
            list(range(6)),
            [0, 1, 2],
            list(range(16)),
            list(range(8)),
            list(range(4)),
        ],
        KPrime=[0, 0] + [[0, 1] for _ in range(16)],
        LPrime=[
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            [0, 1],
            0,
            [0, 1],
            0,
            [0, 1],
            0,
            [0, 1],
            [0, 1, 2, 3],
            0,
            [0, 1],
            [0, 1, 2, 3],
        ],
        Ports=[1, 1, 2, 4, 4, 8, 8, 8, 12, 12, 16, 16, 24, 24, 24, 32, 32, 32],
        CDMGroups=[1, 1, 2, 2, 2, 2, 2, 4, 2, 4, 2, 4, 2, 4, 8, 2, 4, 8],
    )
    no_cdm = [[[1], [1]]]
    fd_cdm2 = [[[1, 1], [1]], [[1, -1], [1]]]
    cdm4 = [
        [[1, 1], [1, 1]],
        [[1, -1], [1, 1]],
        [[1, 1], [1, -1]],
        [[1, -1], [1, -1]],
    ]
    cdm8 = [
        [[1, 1], [1, 1, 1, 1]],
        [[1, -1], [1, 1, 1, 1]],
        [[1, 1], [1, -1, 1, -1]],
        [[1, -1], [1, -1, 1, -1]],
        [[1, 1], [1, 1, -1, -1]],
        [[1, -1], [1, 1, -1, -1]],
        [[1, 1], [1, -1, -1, 1]],
        [[1, -1], [1, -1, -1, 1]],
    ]
    return struct(
        noCdmTable=no_cdm,
        fdCdm2Table=fd_cdm2,
        cdm4Table=cdm4,
        cdm8Table=cdm8,
        csirsLocTable=location,
    )


def _mcs_dict(rows):
    return {idx: (int(row[1]), float(row[2])) for idx, row in enumerate(rows)}


def _complex_mapping(data, name):
    np = _import_numpy()
    real = np.asarray(data[f"{name}_re"], dtype=np.float64).reshape(-1, order="F")
    imag = np.asarray(data[f"{name}_im"], dtype=np.float64).reshape(-1, order="F")
    return real + 1j * imag


@lru_cache(maxsize=None)
def _load_qam_llr(name):
    np = _import_numpy()
    path = resource_path(f"table_{name}_LLR.txt")
    with path.open("r", encoding="utf-8") as source:
        return np.loadtxt(source, delimiter=",")


def _prach_config_rows(records, timing_field, slots_field):
    fields = (
        "ConfigurationIndex",
        "PreambleFormat",
        "x",
        "y",
        timing_field,
        "StartingSymbol",
        slots_field,
        "NumTimeOccasions",
        "PRACHDuration",
    )
    return [
        [[] if record.get(field) is None else record[field] for field in fields]
        for record in records
    ]


@lru_cache(maxsize=1)
def _load_pxsch_tables():
    path = resource_path("pxsch_tables.json")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=1)
def _load_prach_tables():
    path = resource_path("prach_tables.json")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=1)
def _load_pucch_tables():
    """Load the static PUCCH MAT assets exported once with MATLAB R2024a."""

    np = _import_numpy()
    path = resource_path("pucch_tables.npz")
    with path.open("rb") as source, np.load(source) as data:
        return struct(
            r=np.asarray(data["r"]),
            tOCC=[
                [np.asarray(data[f"tOCC_{row}_{column}"]) for column in range(7)]
                for row in range(7)
            ],
            tOCC_cell=[np.asarray(data[f"tOCC_cell_{index}"]) for index in range(7)],
        )


def _import_numpy():
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install numpy to load PXSCH tables") from exc
    return np
