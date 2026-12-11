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

"""PUCCH performance CFG tables and performance-case resolution."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Any, Sequence

from .config_catalog import (
    LLS_PUCCH_INITIAL_RNG_OFFSET,
    PucchAlgorithmConfig,
    PucchCarrierConfig,
    PucchChannelConfig,
    PucchPduConfig,
)


@dataclass(frozen=True, slots=True)
class PucchPerformanceRow:
    case_id: int
    numerology: int
    grid_resource_blocks: int
    channel_type: str
    gnb_antennas: int
    symbol_count: int
    required_snr_db: float
    cfo_hz: float
    delay_seconds: float

    @classmethod
    def from_sequence(cls, values: Sequence[Any]) -> "PucchPerformanceRow":
        if len(values) != 9:
            raise ValueError(
                f"PUCCH performance row has {len(values)} fields; expected 9"
            )
        return cls(
            int(values[0]),
            int(values[1]),
            int(values[2]),
            str(values[3]),
            int(values[4]),
            int(values[5]),
            float(values[6]),
            float(values[7]),
            float(values[8]),
        )


@dataclass(frozen=True, slots=True)
class PucchPerformanceConfig:
    row: PucchPerformanceRow
    format_type: int
    test_mode: int
    carrier: PucchCarrierConfig
    pdus: tuple[PucchPduConfig, ...]
    channel: PucchChannelConfig
    algorithm: PucchAlgorithmConfig
    frames: int
    force_payload: str = "random"
    legacy_slot_channel: bool = False

    def __post_init__(self) -> None:
        if self.force_payload not in ("random", "zeros", "ones"):
            raise ValueError("unsupported forced PUCCH performance payload mode")

    @property
    def case_id(self) -> int:
        return self.row.case_id


# TS 38.104 V16.4 case families:
#   6001-6012: format 0 ACK-missed, 100 MHz/30 kHz then 20 MHz/15 kHz.
#   6013-6024: format 0 UCI multiplexing at the same two bandwidths.
#   6091-6092: format 0 measurement accuracy.
#   6101-6106: format 1 NACK-to-ACK; 6107-6112: format 1 ACK-missed.
#   6191-6192: format 1 measurement accuracy.
#   6201-6206: format 2 ACK-missed; 6211-6216: format 2 UCI BLER.
#   6291-6292: format 2 measurement accuracy.
#   6301-6319: format 3 UCI BLER; 6391-6392: measurement accuracy.
# TC, mu, grid PRBs, channel, RX antennas, symbols, required SNR, CFO, delay
PUCCH_PERFORMANCE_38_104_V16_4_CFG = (
    (6001, 1, 273, "TDLC300-100-Low", 2, 1, 9.2, 200, 0),
    (6002, 1, 273, "TDLC300-100-Low", 2, 2, 3.5, 200, 0),
    (6003, 1, 273, "TDLC300-100-Low", 4, 1, 3.3, 200, 0),
    (6004, 1, 273, "TDLC300-100-Low", 4, 2, -0.8, 200, 0),
    (6005, 1, 273, "TDLC300-100-Low", 8, 1, -1, 200, 0),
    (6006, 1, 273, "TDLC300-100-Low", 8, 2, -3.9, 200, 0),
    (6007, 0, 106, "TDLC300-100-Low", 2, 1, 9.3, 200, 0),
    (6008, 0, 106, "TDLC300-100-Low", 2, 2, 3.3, 200, 0),
    (6009, 0, 106, "TDLC300-100-Low", 4, 1, 3.2, 200, 0),
    (6010, 0, 106, "TDLC300-100-Low", 4, 2, -0.8, 200, 0),
    (6011, 0, 106, "TDLC300-100-Low", 8, 1, -1.1, 200, 0),
    (6012, 0, 106, "TDLC300-100-Low", 8, 2, -4, 200, 0),
    (6013, 1, 273, "TDLC300-100-Low", 2, 1, 9.2, 200, 0),
    (6014, 1, 273, "TDLC300-100-Low", 2, 2, 3.5, 200, 0),
    (6015, 1, 273, "TDLC300-100-Low", 4, 1, 3.3, 200, 0),
    (6016, 1, 273, "TDLC300-100-Low", 4, 2, -0.8, 200, 0),
    (6017, 1, 273, "TDLC300-100-Low", 8, 1, -1, 200, 0),
    (6018, 1, 273, "TDLC300-100-Low", 8, 2, -3.9, 200, 0),
    (6019, 0, 106, "TDLC300-100-Low", 2, 1, 9.3, 200, 0),
    (6020, 0, 106, "TDLC300-100-Low", 2, 2, 3.3, 200, 0),
    (6021, 0, 106, "TDLC300-100-Low", 4, 1, 3.2, 200, 0),
    (6022, 0, 106, "TDLC300-100-Low", 4, 2, -0.8, 200, 0),
    (6023, 0, 106, "TDLC300-100-Low", 8, 1, -1.1, 200, 0),
    (6024, 0, 106, "TDLC300-100-Low", 8, 2, -4, 200, 0),
    (6091, 1, 273, "AWGN", 4, 1, 0, 100, 1e-06),
    (6092, 1, 273, "TDLC300-100-Low", 4, 1, 0, 100, 1e-06),
    (6101, 1, 273, "TDLC300-100-Low", 2, 14, -3.5, 200, 0),
    (6102, 1, 273, "TDLC300-100-Low", 4, 14, -8, 200, 0),
    (6103, 1, 273, "TDLC300-100-Low", 8, 14, -11.3, 200, 0),
    (6104, 0, 106, "TDLC300-100-Low", 2, 14, -3.6, 200, 0),
    (6105, 0, 106, "TDLC300-100-Low", 4, 14, -8.4, 200, 0),
    (6106, 0, 106, "TDLC300-100-Low", 8, 14, -11.4, 200, 0),
    (6107, 1, 273, "TDLC300-100-Low", 2, 14, -4.2, 200, 0),
    (6108, 1, 273, "TDLC300-100-Low", 4, 14, -8.3, 200, 0),
    (6109, 1, 273, "TDLC300-100-Low", 8, 14, -11.4, 200, 0),
    (6110, 0, 106, "TDLC300-100-Low", 2, 14, -5, 200, 0),
    (6111, 0, 106, "TDLC300-100-Low", 4, 14, -8.5, 200, 0),
    (6112, 0, 106, "TDLC300-100-Low", 8, 14, -11.5, 200, 0),
    (6191, 1, 273, "AWGN", 4, 14, 0, 100, 1e-06),
    (6192, 1, 273, "TDLC300-100-Low", 4, 14, 0, 100, 1e-06),
    (6201, 1, 273, "TDLC300-100-Low", 2, 1, 5.7, 200, 0),
    (6202, 1, 273, "TDLC300-100-Low", 4, 1, 0.4, 200, 0),
    (6203, 1, 273, "TDLC300-100-Low", 8, 1, -3.3, 200, 0),
    (6204, 0, 106, "TDLC300-100-Low", 2, 1, 5.9, 200, 0),
    (6205, 0, 106, "TDLC300-100-Low", 4, 1, 0.3, 200, 0),
    (6206, 0, 106, "TDLC300-100-Low", 8, 1, -3.5, 200, 0),
    (6211, 1, 273, "TDLC300-100-Low", 2, 2, 0.3, 200, 0),
    (6212, 1, 273, "TDLC300-100-Low", 4, 2, -3.4, 200, 0),
    (6213, 1, 273, "TDLC300-100-Low", 8, 2, -5.9, 200, 0),
    (6214, 0, 106, "TDLC300-100-Low", 2, 2, 1.2, 200, 0),
    (6215, 0, 106, "TDLC300-100-Low", 4, 2, -3.2, 200, 0),
    (6216, 0, 106, "TDLC300-100-Low", 8, 2, -6.8, 200, 0),
    (6291, 1, 273, "AWGN", 4, 1, 0, 100, 1e-06),
    (6292, 1, 273, "TDLC300-100-Low", 4, 1, 0, 100, 1e-06),
    (6301, 1, 273, "TDLC300-100-Low", 2, 14, 0.9, 200, 0),
    (6302, 1, 273, "TDLC300-100-Low", 2, 14, 0.1, 200, 0),
    (6303, 1, 273, "TDLC300-100-Low", 4, 14, -3.5, 200, 0),
    (6304, 1, 273, "TDLC300-100-Low", 4, 14, -4.2, 200, 0),
    (6305, 1, 273, "TDLC300-100-Low", 8, 14, -6.8, 200, 0),
    (6306, 1, 273, "TDLC300-100-Low", 8, 14, -7.7, 200, 0),
    (6307, 1, 273, "TDLC300-100-Low", 2, 4, 1.5, 200, 0),
    (6308, 1, 273, "TDLC300-100-Low", 4, 4, -3, 200, 0),
    (6309, 1, 273, "TDLC300-100-Low", 8, 4, -6.2, 200, 0),
    (6311, 0, 106, "TDLC300-100-Low", 2, 14, 0.3, 200, 0),
    (6312, 0, 106, "TDLC300-100-Low", 2, 14, -0.1, 200, 0),
    (6313, 0, 106, "TDLC300-100-Low", 4, 14, -3.8, 200, 0),
    (6314, 0, 106, "TDLC300-100-Low", 4, 14, -4, 200, 0),
    (6315, 0, 106, "TDLC300-100-Low", 8, 14, -6.9, 200, 0),
    (6316, 0, 106, "TDLC300-100-Low", 8, 14, -7.7, 200, 0),
    (6317, 0, 106, "TDLC300-100-Low", 2, 4, 2, 200, 0),
    (6318, 0, 106, "TDLC300-100-Low", 4, 4, -2.5, 200, 0),
    (6319, 0, 106, "TDLC300-100-Low", 8, 4, -6.2, 200, 0),
    (6391, 1, 273, "AWGN", 4, 14, 0, 100, 1e-06),
    (6392, 1, 273, "TDLC300-100-Low", 4, 14, 0, 100, 1e-06),
)


# TS 38.141-1 uses the same format and measurement case families as the
# TS 38.104 table above, with conformance-test SNR and CFO values.
# TC, mu, grid PRBs, channel, RX antennas, symbols, required SNR, CFO, delay
PUCCH_PERFORMANCE_38_141_CFG = (
    (6001, 1, 273, "TDLC300-100-Low", 2, 1, 9.2, 0, 0),
    (6002, 1, 273, "TDLC300-100-Low", 2, 2, 3.5, 0, 0),
    (6003, 1, 273, "TDLC300-100-Low", 4, 1, 3.3, 0, 0),
    (6004, 1, 273, "TDLC300-100-Low", 4, 2, -0.8, 0, 0),
    (6005, 1, 273, "TDLC300-100-Low", 8, 1, -1, 0, 0),
    (6006, 1, 273, "TDLC300-100-Low", 8, 2, -3.9, 0, 0),
    (6007, 0, 106, "TDLC300-100-Low", 2, 1, 9.3, 0, 0),
    (6008, 0, 106, "TDLC300-100-Low", 2, 2, 3.3, 0, 0),
    (6009, 0, 106, "TDLC300-100-Low", 4, 1, 3.2, 0, 0),
    (6010, 0, 106, "TDLC300-100-Low", 4, 2, -0.8, 0, 0),
    (6011, 0, 106, "TDLC300-100-Low", 8, 1, -1.1, 0, 0),
    (6012, 0, 106, "TDLC300-100-Low", 8, 2, -4, 0, 0),
    (6013, 1, 273, "TDLC300-100-Low", 2, 1, 9.2, 0, 0),
    (6014, 1, 273, "TDLC300-100-Low", 2, 2, 3.5, 0, 0),
    (6015, 1, 273, "TDLC300-100-Low", 4, 1, 3.3, 0, 0),
    (6016, 1, 273, "TDLC300-100-Low", 4, 2, -0.8, 0, 0),
    (6017, 1, 273, "TDLC300-100-Low", 8, 1, -1, 0, 0),
    (6018, 1, 273, "TDLC300-100-Low", 8, 2, -3.9, 0, 0),
    (6019, 0, 106, "TDLC300-100-Low", 2, 1, 9.3, 0, 0),
    (6020, 0, 106, "TDLC300-100-Low", 2, 2, 3.3, 0, 0),
    (6021, 0, 106, "TDLC300-100-Low", 4, 1, 3.2, 0, 0),
    (6022, 0, 106, "TDLC300-100-Low", 4, 2, -0.8, 0, 0),
    (6023, 0, 106, "TDLC300-100-Low", 8, 1, -1.1, 0, 0),
    (6024, 0, 106, "TDLC300-100-Low", 8, 2, -4, 0, 0),
    (6091, 1, 273, "AWGN", 4, 1, 0, 100, 1e-06),
    (6092, 1, 273, "TDLC300-100-Low", 4, 1, 0, 100, 1e-06),
    (6101, 1, 273, "TDLC300-100-Low", 2, 14, -3.5, 0, 0),
    (6102, 1, 273, "TDLC300-100-Low", 4, 14, -8, 0, 0),
    (6103, 1, 273, "TDLC300-100-Low", 8, 14, -11.3, 0, 0),
    (6104, 0, 106, "TDLC300-100-Low", 2, 14, -3.6, 0, 0),
    (6105, 0, 106, "TDLC300-100-Low", 4, 14, -8.4, 0, 0),
    (6106, 0, 106, "TDLC300-100-Low", 8, 14, -11.4, 0, 0),
    (6107, 1, 273, "TDLC300-100-Low", 2, 14, -4.2, 0, 0),
    (6108, 1, 273, "TDLC300-100-Low", 4, 14, -8.3, 0, 0),
    (6109, 1, 273, "TDLC300-100-Low", 8, 14, -11.4, 0, 0),
    (6110, 0, 106, "TDLC300-100-Low", 2, 14, -5, 0, 0),
    (6111, 0, 106, "TDLC300-100-Low", 4, 14, -8.5, 0, 0),
    (6112, 0, 106, "TDLC300-100-Low", 8, 14, -11.5, 0, 0),
    (6191, 1, 273, "AWGN", 4, 14, 0, 100, 1e-06),
    (6192, 1, 273, "TDLC300-100-Low", 4, 14, 0, 100, 1e-06),
    (6201, 1, 273, "TDLC300-100-Low", 2, 1, 5.7, 0, 0),
    (6202, 1, 273, "TDLC300-100-Low", 4, 1, 0.4, 0, 0),
    (6203, 1, 273, "TDLC300-100-Low", 8, 1, -3.3, 0, 0),
    (6204, 0, 106, "TDLC300-100-Low", 2, 1, 5.9, 0, 0),
    (6205, 0, 106, "TDLC300-100-Low", 4, 1, 0.3, 0, 0),
    (6206, 0, 106, "TDLC300-100-Low", 8, 1, -3.5, 0, 0),
    (6211, 1, 273, "TDLC300-100-Low", 2, 2, 0.3, 0, 0),
    (6212, 1, 273, "TDLC300-100-Low", 4, 2, -3.4, 0, 0),
    (6213, 1, 273, "TDLC300-100-Low", 8, 2, -5.9, 0, 0),
    (6214, 0, 106, "TDLC300-100-Low", 2, 2, 1.2, 0, 0),
    (6215, 0, 106, "TDLC300-100-Low", 4, 2, -3.2, 0, 0),
    (6216, 0, 106, "TDLC300-100-Low", 8, 2, -6.8, 0, 0),
    (6291, 1, 273, "AWGN", 4, 1, 0, 100, 1e-06),
    (6292, 1, 273, "TDLC300-100-Low", 4, 1, 0, 100, 1e-06),
    (6301, 1, 273, "TDLC300-100-Low", 2, 14, 1.5, 0, 0),
    (6302, 1, 273, "TDLC300-100-Low", 2, 14, 0.7, 0, 0),
    (6303, 1, 273, "TDLC300-100-Low", 4, 14, -2.9, 0, 0),
    (6304, 1, 273, "TDLC300-100-Low", 4, 14, -3.6, 0, 0),
    (6305, 1, 273, "TDLC300-100-Low", 8, 14, -6.2, 0, 0),
    (6306, 1, 273, "TDLC300-100-Low", 8, 14, -7.1, 0, 0),
    (6307, 1, 273, "TDLC300-100-Low", 2, 4, 2.1, 0, 0),
    (6308, 1, 273, "TDLC300-100-Low", 4, 4, -2.4, 0, 0),
    (6309, 1, 273, "TDLC300-100-Low", 8, 4, -5.6, 0, 0),
    (6311, 0, 106, "TDLC300-100-Low", 2, 14, 0.9, 0, 0),
    (6312, 0, 106, "TDLC300-100-Low", 2, 14, 0.5, 0, 0),
    (6313, 0, 106, "TDLC300-100-Low", 4, 14, -3.2, 0, 0),
    (6314, 0, 106, "TDLC300-100-Low", 4, 14, -3.4, 0, 0),
    (6315, 0, 106, "TDLC300-100-Low", 8, 14, -6.3, 0, 0),
    (6316, 0, 106, "TDLC300-100-Low", 8, 14, -7.1, 0, 0),
    (6317, 0, 106, "TDLC300-100-Low", 2, 4, 2.6, 0, 0),
    (6318, 0, 106, "TDLC300-100-Low", 4, 4, -1.9, 0, 0),
    (6319, 0, 106, "TDLC300-100-Low", 8, 4, -5.6, 0, 0),
    (6391, 1, 273, "AWGN", 4, 14, 0, 100, 1e-06),
    (6392, 1, 273, "TDLC300-100-Low", 4, 14, 0, 100, 1e-06),
)


# TS 38.141-1 V15.14 retains the format 0-3 ACK/NACK/UCI families; unlike the
# newer tables, it has no measurement-accuracy rows.
# TC, mu, grid PRBs, channel, RX antennas, symbols, required SNR, CFO, delay
PUCCH_PERFORMANCE_38_141_V15_14_CFG = (
    (6001, 1, 273, "TDLC300-100-Low", 2, 1, 9.8, 200, 0),
    (6002, 1, 273, "TDLC300-100-Low", 2, 2, 4.1, 200, 0),
    (6003, 1, 273, "TDLC300-100-Low", 4, 1, 3.9, 200, 0),
    (6004, 1, 273, "TDLC300-100-Low", 4, 2, -0.2, 200, 0),
    (6005, 1, 273, "TDLC300-100-Low", 8, 1, -0.4, 200, 0),
    (6006, 1, 273, "TDLC300-100-Low", 8, 2, -3.3, 200, 0),
    (6007, 0, 106, "TDLC300-100-Low", 2, 1, 9.9, 200, 0),
    (6008, 0, 106, "TDLC300-100-Low", 2, 2, 3.9, 200, 0),
    (6009, 0, 106, "TDLC300-100-Low", 4, 1, 3.8, 200, 0),
    (6010, 0, 106, "TDLC300-100-Low", 4, 2, -0.2, 200, 0),
    (6011, 0, 106, "TDLC300-100-Low", 8, 1, -0.5, 200, 0),
    (6012, 0, 106, "TDLC300-100-Low", 8, 2, -3.3, 200, 0),
    (6101, 1, 273, "TDLC300-100-Low", 2, 14, -2.9, 200, 0),
    (6102, 1, 273, "TDLC300-100-Low", 4, 14, -7.4, 200, 0),
    (6103, 1, 273, "TDLC300-100-Low", 8, 14, -10.4, 200, 0),
    (6104, 0, 106, "TDLC300-100-Low", 2, 14, -3, 200, 0),
    (6105, 0, 106, "TDLC300-100-Low", 4, 14, -7.8, 200, 0),
    (6106, 0, 106, "TDLC300-100-Low", 8, 14, -10.8, 200, 0),
    (6107, 1, 273, "TDLC300-100-Low", 2, 14, -3.6, 200, 0),
    (6108, 1, 273, "TDLC300-100-Low", 4, 14, -7.7, 200, 0),
    (6109, 1, 273, "TDLC300-100-Low", 8, 14, -10.8, 200, 0),
    (6110, 0, 106, "TDLC300-100-Low", 2, 14, -4.4, 200, 0),
    (6111, 0, 106, "TDLC300-100-Low", 4, 14, -7.9, 200, 0),
    (6112, 0, 106, "TDLC300-100-Low", 8, 14, -10.9, 200, 0),
    (6201, 1, 273, "TDLC300-100-Low", 2, 1, 6.3, 200, 0),
    (6202, 1, 273, "TDLC300-100-Low", 4, 1, 1, 200, 0),
    (6203, 1, 273, "TDLC300-100-Low", 8, 1, -2.7, 200, 0),
    (6204, 0, 106, "TDLC300-100-Low", 2, 1, 6.5, 200, 0),
    (6205, 0, 106, "TDLC300-100-Low", 4, 1, 0.9, 200, 0),
    (6206, 0, 106, "TDLC300-100-Low", 8, 1, -2.9, 200, 0),
    (6211, 1, 273, "TDLC300-100-Low", 2, 2, 0.9, 200, 0),
    (6212, 1, 273, "TDLC300-100-Low", 4, 2, -2.8, 200, 0),
    (6213, 1, 273, "TDLC300-100-Low", 8, 2, -5.3, 200, 0),
    (6214, 0, 106, "TDLC300-100-Low", 2, 2, 1.8, 200, 0),
    (6215, 0, 106, "TDLC300-100-Low", 4, 2, -2.6, 200, 0),
    (6216, 0, 106, "TDLC300-100-Low", 8, 2, -6.2, 200, 0),
    (6301, 1, 273, "TDLC300-100-Low", 2, 14, 1.5, 200, 0),
    (6302, 1, 273, "TDLC300-100-Low", 2, 14, 0.7, 200, 0),
    (6303, 1, 273, "TDLC300-100-Low", 4, 14, -2.9, 200, 0),
    (6304, 1, 273, "TDLC300-100-Low", 4, 14, -3.6, 200, 0),
    (6305, 1, 273, "TDLC300-100-Low", 8, 14, -6.2, 200, 0),
    (6306, 1, 273, "TDLC300-100-Low", 8, 14, -7.1, 200, 0),
    (6307, 1, 273, "TDLC300-100-Low", 2, 4, 2.1, 200, 0),
    (6308, 1, 273, "TDLC300-100-Low", 4, 4, -2.4, 200, 0),
    (6309, 1, 273, "TDLC300-100-Low", 8, 4, -5.6, 200, 0),
    (6311, 0, 106, "TDLC300-100-Low", 2, 14, 0.9, 200, 0),
    (6312, 0, 106, "TDLC300-100-Low", 2, 14, 0.5, 200, 0),
    (6313, 0, 106, "TDLC300-100-Low", 4, 14, -3.2, 200, 0),
    (6314, 0, 106, "TDLC300-100-Low", 4, 14, -3.4, 200, 0),
    (6315, 0, 106, "TDLC300-100-Low", 8, 14, -6.3, 200, 0),
    (6316, 0, 106, "TDLC300-100-Low", 8, 14, -7.1, 200, 0),
    (6317, 0, 106, "TDLC300-100-Low", 2, 4, 2.6, 200, 0),
    (6318, 0, 106, "TDLC300-100-Low", 4, 4, -1.9, 200, 0),
    (6319, 0, 106, "TDLC300-100-Low", 8, 4, -5.6, 200, 0),
)


_PERFORMANCE_TABLES = {
    "38.104.v16.4": PUCCH_PERFORMANCE_38_104_V16_4_CFG,
    "38.141-1": PUCCH_PERFORMANCE_38_141_CFG,
    "38.141-1.v15.14": PUCCH_PERFORMANCE_38_141_V15_14_CFG,
}


@lru_cache(maxsize=3)
def _performance_rows(
    version: str,
) -> tuple[tuple[PucchPerformanceRow, ...], dict[int, PucchPerformanceRow]]:
    try:
        authored_rows = _PERFORMANCE_TABLES[version]
    except KeyError as error:
        raise ValueError(f"unsupported PUCCH test version {version!r}") from error
    ordered = tuple(PucchPerformanceRow.from_sequence(row) for row in authored_rows)
    indexed = {row.case_id: row for row in ordered}
    if len(indexed) != len(ordered):
        raise ValueError("PUCCH performance table contains duplicate case IDs")
    return ordered, indexed


def performance_case_ids(version: str = "38.104.v16.4") -> tuple[int, ...]:
    return tuple(row.case_id for row in _performance_rows(version)[0])


def performance_cfg_row(
    case_id: int, version: str = "38.104.v16.4"
) -> PucchPerformanceRow:
    try:
        return _performance_rows(version)[1][int(case_id)]
    except KeyError as error:
        raise ValueError(
            f"PUCCH performance case {int(case_id)} is not configured"
        ) from error


def performance_selection(
    format_type: int,
    test_mode: int,
    version: str = "38.104.v16.4",
) -> tuple[int, ...]:
    mapping = {
        (0, 1): range(6001, 6013),
        (0, 2): range(6001, 6013),
        (0, 3): range(6001, 6013),
        (0, 6): range(6013, 6025),
        (0, 7): range(6013, 6025),
        (0, 8): range(6013, 6025),
        (0, 9): range(6091, 6093),
        (1, 1): range(6101, 6113),
        (1, 2): range(6101, 6107),
        (1, 3): range(6107, 6113),
        (1, 9): range(6191, 6193),
        (2, 1): range(6201, 6211),
        (2, 3): range(6201, 6211),
        (2, 4): range(6211, 6221),
        (2, 9): range(6291, 6293),
        (3, 4): range(6301, 6321),
        (3, 9): range(6391, 6393),
    }
    try:
        candidates = mapping[(int(format_type), int(test_mode))]
    except KeyError as error:
        raise ValueError("unsupported PUCCH format/test-mode pair") from error
    configured = _performance_rows(version)[1]
    return tuple(case for case in candidates if case in configured)


def resolve_performance_case(
    case_id: int,
    *,
    format_type: int,
    test_mode: int,
    frames: int = 1,
    snr_offset_db: float = 0.0,
    version: str = "38.104.v16.4",
    legacy_slot_channel: bool = False,
) -> PucchPerformanceConfig:
    """Resolve LLS's performance row in real time."""

    if int(frames) < 1:
        raise ValueError("PUCCH performance frames must be positive")
    if int(case_id) not in performance_selection(format_type, test_mode, version):
        raise ValueError("case is outside the PUCCH format/test-mode selection")
    row = performance_cfg_row(case_id, version)
    carrier = PucchCarrierConfig(
        numerology=row.numerology,
        grid_resource_blocks=row.grid_resource_blocks,
        gnb_antennas=row.gnb_antennas,
        ue_antennas=1,
    )
    count = 50 if format_type in (0, 1) else 5
    pdus = []
    for index in range(count):
        one = index + 1
        if format_type == 0:
            multiplexed = 6013 <= row.case_id <= 6024
            pdu = PucchPduConfig(
                ue_index=0,
                format_type=0,
                harq_bits=1,
                # Ordinary MATLAB performance simulation inherits SRFlag=1
                # from cfgPucch.  Only the separate cfgMode=2 conformance-TV
                # path overrides it to zero.
                sr_flag=1,
                prb_start=math.ceil(one / 2) - 1 if multiplexed else index,
                second_hop_prb=(
                    row.grid_resource_blocks // 2 + math.ceil(one / 2) - 1
                    if multiplexed
                    else row.grid_resource_blocks // 2 + index
                ),
                initial_cyclic_shift=1 - one % 2 if multiplexed else 0,
                symbol_count=row.symbol_count,
                start_symbol=13 if row.symbol_count == 1 else 12,
                frequency_hopping=0 if row.symbol_count == 1 else 1,
                # The donor assigns the unused case-sensitive field
                # ``GroupHopping`` here, leaving cfgPucch's effective
                # ``groupHopFlag=1`` unchanged. Preserve that executed
                # configuration for exact LLS performance parity.
                time_domain_occ_index=0,
                group_hopping=1,
                dtx=int(test_mode in (1, 6)),
                dtx_threshold=1.0,
            )
        elif format_type == 1:
            pdu = PucchPduConfig(
                ue_index=0,
                format_type=1,
                harq_bits=2,
                # Match the inherited cfgPucch value in ordinary performance.
                sr_flag=1,
                prb_start=index,
                second_hop_prb=row.grid_resource_blocks // 2 + index,
                start_symbol=0,
                symbol_count=row.symbol_count,
                initial_cyclic_shift=0,
                time_domain_occ_index=0,
                frequency_hopping=1,
                group_hopping=1,
                dtx=int(test_mode == 1),
                dtx_threshold=1.0,
            )
        elif format_type == 2:
            mode4 = test_mode == 4
            size = 9 if mode4 else 4
            pdu = PucchPduConfig(
                ue_index=0,
                format_type=2,
                group_hopping=0,
                sr_flag=0,
                sequence_hopping=0,
                symbol_count=row.symbol_count,
                dmrs_scrambling_id=0,
                frequency_hopping=int(mode4),
                prb_size=size,
                harq_bits=0 if mode4 else 4,
                csi_part1_bits=22 if mode4 else 0,
                start_symbol=12 if mode4 else 13,
                dtx=int(test_mode == 1),
                dtx_threshold=1.0,
                prb_start=index * size,
                second_hop_prb=row.grid_resource_blocks // 2 + index * size,
            )
        else:
            size = 1 if row.symbol_count == 14 else 3
            pdu = PucchPduConfig(
                ue_index=0,
                format_type=3,
                frequency_hopping=1,
                sr_flag=0,
                group_hopping=1,
                sequence_hopping=0,
                hopping_id=0,
                prb_size=size,
                symbol_count=row.symbol_count,
                additional_dmrs=int(row.symbol_count == 14 and row.case_id % 2 == 0),
                prb_start=index * size,
                second_hop_prb=row.grid_resource_blocks // 2 + index * size,
                csi_part1_bits=16,
                start_symbol=0,
            )
        pdus.append(
            replace(
                pdu,
                bwp_size=row.grid_resource_blocks,
                digital_bf_interfaces=row.gnb_antennas,
                beam_indices=tuple(range(1, row.gnb_antennas + 1)),
            )
        )
    offset = float(snr_offset_db)
    channel = PucchChannelConfig(
        snr_db=offset if offset == 1000.0 else row.required_snr_db + offset,
        delay_seconds=row.delay_seconds,
        cfo_hz=row.cfo_hz,
        gain=1.0,
        rng_seed=row.case_id,
        matrix_rng_offset=LLS_PUCCH_INITIAL_RNG_OFFSET,
        input_antennas=1,
        output_antennas=row.gnb_antennas,
        channel_type=row.channel_type,
    )
    return PucchPerformanceConfig(
        row=row,
        format_type=int(format_type),
        test_mode=int(test_mode),
        carrier=carrier,
        pdus=tuple(pdus),
        channel=channel,
        algorithm=PucchAlgorithmConfig(dtx_mode_format2=True, tdi_mode_format3=1),
        frames=int(frames),
        # MATLAB forces transition-specific payloads only while generating
        # batch-simulation/PerfMatch TVs.  Ordinary performance simulation
        # leaves the default random payload policy in place, consuming the
        # case-local Threefry stream.  This distinction is observable in the
        # threshold-sensitive multiplexed format-0 cases (for example 6013).
        force_payload="random",
        legacy_slot_channel=bool(legacy_slot_channel),
    )


__all__ = [
    "PUCCH_PERFORMANCE_38_104_V16_4_CFG",
    "PUCCH_PERFORMANCE_38_141_CFG",
    "PUCCH_PERFORMANCE_38_141_V15_14_CFG",
    "PucchPerformanceConfig",
    "PucchPerformanceRow",
    "performance_case_ids",
    "performance_cfg_row",
    "performance_selection",
    "resolve_performance_case",
]
