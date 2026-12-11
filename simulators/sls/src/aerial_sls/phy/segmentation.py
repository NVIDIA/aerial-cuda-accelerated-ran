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

"""NR transport-block sizing and LDPC segmentation.

TBS follows [TS 38.214 V17.2.0, section 5.1.3.2](
https://www.etsi.org/deliver/etsi_ts/138200_138299/138214/17.02.00_60/ts_138214v170200p.pdf#page=37).
CRC, base-graph selection, and segmentation follow
[TS 38.212 V17.2.0, sections 5.2.2, 6.2.1-6.2.3 and 7.2.1-7.2.3](
https://www.etsi.org/deliver/etsi_ts/138200_138299/138212/17.02.00_60/ts_138212v170200p.pdf).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

_LOW_CODE_RATE_THRESHOLD = 0.25
_BG2_CODE_RATE_THRESHOLD = 0.67

SMALL_TBS_TABLE: tuple[int, ...] = (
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
)

_LIFTING_SIZES = (
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    12,
    13,
    14,
    15,
    16,
    18,
    20,
    22,
    24,
    26,
    28,
    30,
    32,
    36,
    40,
    44,
    48,
    52,
    56,
    60,
    64,
    72,
    80,
    88,
    96,
    104,
    112,
    120,
    128,
    144,
    160,
    176,
    192,
    208,
    224,
    240,
    256,
    288,
    320,
    352,
    384,
)


@dataclass(frozen=True, slots=True)
class LdpcSegmentation:
    """Code-block key and lifting metadata derived from one transport block.

    Attributes:
        tbs_bits: Transport-block payload size in bits, before CRC.
        base_graph: Selected LDPC base graph, ``1`` or ``2``.
        tb_crc_bits: Transport-block CRC length in bits.
        num_code_blocks: Number of code blocks in the transport block.
        code_block_crc_bits: CRC bits added to each code block, zero for one block.
        segmented_bits: Total bits after TB and code-block CRCs, before filler.
        cbs_bits: Segmented bits per block before filler, used in the AWGN key.
        lifting_size: Selected LDPC lifting factor.
        lifted_code_block_bits: LDPC input block length in bits, including filler.
        filler_bits_per_block: Filler bits added to each code block.
    """

    tbs_bits: int
    base_graph: int
    tb_crc_bits: int
    num_code_blocks: int
    code_block_crc_bits: int
    segmented_bits: int
    cbs_bits: int
    lifting_size: int
    lifted_code_block_bits: int
    filler_bits_per_block: int


def _validate_code_rate(target_code_rate: float) -> float:
    code_rate = float(target_code_rate)
    if not math.isfinite(code_rate) or not 0.0 < code_rate <= 1.0:
        raise ValueError("target_code_rate must be finite and in (0, 1]")
    return code_rate


def _round_half_away(value: float) -> int:
    return math.floor(value + 0.5)


def transport_block_size(n_info_bits: float, target_code_rate: float) -> int:
    """Return TBS from ``N_info`` according to TS 38.214 section 5.1.3.2.

    Args:
        n_info_bits: Finite positive information-bit budget before TBS
            quantization; fractional bit budgets are allowed.
        target_code_rate: Finite target coding rate in ``(0, 1]``, expressed
            as a fraction rather than the MCS table's rate multiplied by 1024.

    Returns:
        Quantized transport-block payload size in bits, excluding CRC and
        filler bits, as a built-in integer.

    Raises:
        ValueError: If the information-bit budget is nonfinite or nonpositive,
            or the coding rate is nonfinite or outside ``(0, 1]``.
    """
    n_info = float(n_info_bits)
    code_rate = _validate_code_rate(target_code_rate)
    if not math.isfinite(n_info) or n_info <= 0:
        raise ValueError("n_info_bits must be finite and positive")
    if n_info <= 3824:
        exponent = max(3, math.floor(math.log2(n_info)) - 6)
        step = 2**exponent
        quantized = max(24, step * math.floor(n_info / step))
        return next(value for value in SMALL_TBS_TABLE if value >= quantized)
    exponent = math.floor(math.log2(n_info - 24)) - 5
    step = 2**exponent
    quantized = max(3840, step * _round_half_away((n_info - 24) / step))
    if code_rate < _LOW_CODE_RATE_THRESHOLD:
        blocks = math.ceil((quantized + 24) / 3816)
        return 8 * blocks * math.ceil((quantized + 24) / (8 * blocks)) - 24
    if quantized > 8424:
        blocks = math.ceil((quantized + 24) / 8424)
        return 8 * blocks * math.ceil((quantized + 24) / (8 * blocks)) - 24
    return 8 * math.ceil((quantized + 24) / 8) - 24


def select_base_graph(tbs_bits: int, target_code_rate: float) -> int:
    """Select NR LDPC base graph from TBS and target code rate.

    Args:
        tbs_bits: Positive transport-block payload size in bits, excluding CRC,
            as a built-in integer.
        target_code_rate: Finite target coding rate as a fraction in ``(0, 1]``.

    Returns:
        Integer ``1`` for BG1 or ``2`` for BG2, according to the NR size
        and coding-rate thresholds.

    Raises:
        TypeError: If ``tbs_bits`` is not a built-in integer, including booleans.
        ValueError: If TBS is nonpositive or the coding rate is nonfinite or
            outside ``(0, 1]``.
    """
    if type(tbs_bits) is not int:
        raise TypeError("tbs_bits must be a built-in integer")
    if tbs_bits <= 0:
        raise ValueError("tbs_bits must be positive")
    code_rate = _validate_code_rate(target_code_rate)
    if (
        tbs_bits <= 292
        or code_rate <= _LOW_CODE_RATE_THRESHOLD
        or (tbs_bits <= 3824 and code_rate <= _BG2_CODE_RATE_THRESHOLD)
    ):
        return 2
    return 1


def _lifting_basis(base_graph: int, payload_bits: int) -> int:
    if base_graph == 1:
        return 22
    if payload_bits > 640:
        return 10
    if payload_bits > 560:
        return 9
    if payload_bits > 192:
        return 8
    return 6


def segment_transport_block(tbs_bits: int, target_code_rate: float) -> LdpcSegmentation:
    """Derive the curve CBS key, lifting size, and filler bits for one TB.

    Args:
        tbs_bits: Positive transport-block payload size in bits, excluding CRC,
            as a built-in integer, normally returned by ``transport_block_size``.
        target_code_rate: Finite target coding rate as a fraction in ``(0, 1]``.

    Returns:
        Segmentation metadata containing the TBS, selected base graph, TB and
        code-block CRC lengths, code-block count, total segmented bits, CBS
        before filler bits, lifting size, lifted block size, and filler bits
        per block. All bit lengths are in bits; CBS is the integer quotient
        of segmented bits by code-block count.

    Raises:
        TypeError: If ``tbs_bits`` is not a built-in integer, including booleans.
        ValueError: If TBS or coding rate is invalid, or no supported LDPC
            lifting size can accommodate the segmented code block.
    """
    base_graph = select_base_graph(tbs_bits, target_code_rate)
    tb_crc_bits = 16 if tbs_bits <= 3824 else 24
    payload_bits = tbs_bits + tb_crc_bits
    maximum_code_block = 8448 if base_graph == 1 else 3840
    if payload_bits <= maximum_code_block:
        num_code_blocks = 1
        code_block_crc_bits = 0
    else:
        code_block_crc_bits = 24
        num_code_blocks = math.ceil(payload_bits / (maximum_code_block - code_block_crc_bits))
    segmented_bits = payload_bits + num_code_blocks * code_block_crc_bits
    cbs_bits = segmented_bits // num_code_blocks
    lifting_basis = _lifting_basis(base_graph, payload_bits)
    try:
        lifting_size = next(value for value in _LIFTING_SIZES if lifting_basis * value >= cbs_bits)
    except StopIteration as error:
        raise ValueError("transport block requires an unsupported LDPC lifting size") from error
    lifted_code_block_bits = (22 if base_graph == 1 else 10) * lifting_size
    return LdpcSegmentation(
        tbs_bits=tbs_bits,
        base_graph=base_graph,
        tb_crc_bits=tb_crc_bits,
        num_code_blocks=num_code_blocks,
        code_block_crc_bits=code_block_crc_bits,
        segmented_bits=segmented_bits,
        cbs_bits=cbs_bits,
        lifting_size=lifting_size,
        lifted_code_block_bits=lifted_code_block_bits,
        filler_bits_per_block=lifted_code_block_bits - cbs_bits,
    )
