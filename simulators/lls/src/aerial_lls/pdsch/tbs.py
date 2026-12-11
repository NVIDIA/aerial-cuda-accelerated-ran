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

"""38.214 PDSCH modulation and transport-block-size derivation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class PdschTbsDerivation:
    qam_mod_order: int
    code_rate: float
    n_info: float
    tbs_bits: int
    tb_size_bytes: int
    uses_authored_tb_size: bool


def _quantize_pdsch_transport_block_bits(
    information_bits: float, code_rate: float, pdsch_tables: Any
) -> int:
    """Quantize information bits using the existing PDSCH transport-block sizing rules."""
    if information_bits <= 3824:
        quantization_exponent = max(3, math.floor(math.log2(information_bits)) - 6)
        quantized_information_bits = max(
            24,
            2**quantization_exponent
            * math.floor(information_bits / 2**quantization_exponent),
        )
        transport_block_bits = next(
            (
                value
                for value in pdsch_tables.TBS_table
                if value >= quantized_information_bits
            )
        )
    else:
        quantization_exponent = math.floor(math.log2(information_bits - 24)) - 5
        quantized_information_bits = max(
            3840,
            2**quantization_exponent
            * _matlab_round((information_bits - 24) / 2**quantization_exponent),
        )
        if code_rate < 1 / 4:
            code_block_count = math.ceil((information_bits + 24) / 3816)
        elif quantized_information_bits > 8424:
            code_block_count = math.ceil((quantized_information_bits + 24) / 8424)
        else:
            code_block_count = 1
        transport_block_bits = (
            8
            * code_block_count
            * math.ceil((quantized_information_bits + 24) / (8 * code_block_count))
            - 24
        )
    return transport_block_bits


def derive_pdsch_tbs(
    pdsch: Any,
    table: Any,
    *,
    rb_count: int,
) -> PdschTbsDerivation:
    """Derive PDSCH TBS for an explicitly resolved RB-count policy.

    ``rb_count`` is deliberately supplied by the caller.  The gNB builder
    resolves resource-allocation-0 from the RB bitmap, while the UE projection
    resolves it from ``rbSize`` to preserve the authored MATLAB behavior.
    """

    mcs = int(pdsch.mcsIndex)
    mcs_table_index = int(pdsch.mcsTable)
    tables = {
        0: table.McsTable1,
        1: table.McsTable2,
        2: table.McsTable3,
        3: table.McsTable4,
    }
    authored = (
        (mcs_table_index == 3 and mcs > 26)
        or (mcs_table_index in (1, 4, 5) and mcs > 27)
        or (mcs_table_index in (0, 2) and mcs > 28)
    )
    if mcs == 100:
        qam, code_rate = 2, 1.0
    elif authored:
        qam = int(pdsch.qamModOrder)
        code_rate = float(pdsch.targetCodeRate) / 10.0 / 1024.0
    else:
        try:
            qam, rate_x1024 = tables[mcs_table_index][mcs]
        except KeyError as error:
            raise ValueError("mcsTable is not supported") from error
        qam = int(qam)
        code_rate = float(rate_x1024) / 1024.0

    start = int(pdsch.StartSymbolIndex)
    count = int(pdsch.NrOfSymbols)
    n_dmrs_symbols = sum(pdsch.DmrsSymbPos[start : start + count])
    if int(pdsch.numDmrsCdmGrpsNoData) == 1:
        n_dmrs_symbols /= 2
    n_data_symbols = count - n_dmrs_symbols
    n_info = (
        int(rb_count)
        * min(156, 12 * n_data_symbols)
        * int(pdsch.nrOfLayers)
        * code_rate
        * qam
    )
    if n_info <= 0:
        raise ValueError("PDSCH Ninfo must be positive")

    tbs_bits = _quantize_pdsch_transport_block_bits(n_info, code_rate, table)

    tb_size_bytes = int(pdsch.TBSize) if authored else math.ceil(tbs_bits / 8)
    return PdschTbsDerivation(
        qam_mod_order=qam,
        code_rate=code_rate,
        n_info=float(n_info),
        tbs_bits=int(tbs_bits),
        tb_size_bytes=int(tb_size_bytes),
        uses_authored_tb_size=authored,
    )


def gnb_pdsch_rb_count(pdsch: Any) -> int:
    if int(pdsch.resourceAlloc) == 0:
        return sum(int(value).bit_count() for value in pdsch.rbBitmap)
    return int(pdsch.rbSize)


def ue_pdsch_rb_count(pdsch: Any) -> int:
    return int(pdsch.rbSize)


def _matlab_round(value: float) -> int:
    """Match MATLAB round: halfway values round away from zero."""

    return math.floor(value + 0.5) if value >= 0 else math.ceil(value - 0.5)


__all__ = [
    "PdschTbsDerivation",
    "derive_pdsch_tbs",
    "gnb_pdsch_rb_count",
    "ue_pdsch_rb_count",
]
