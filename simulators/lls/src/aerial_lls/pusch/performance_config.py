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

"""Human-readable PUSCH performance table and ordered configuration.

This is the performance-authoring counterpart to ``config_catalog.py``.  The
table and its customization remain together and follow
``nr_matlab/test/testPerformance_pusch.m`` in review order.  Numerical
execution lives in ``performance.py`` and ``catalogs/performance.py``.
"""

from __future__ import annotations

import json
import re
from copy import deepcopy
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Any, ClassVar, Mapping

from aerial_lls.channel.cdl_parameters import CDL_PARAM
from aerial_lls.srs.config import (
    SrsAlgorithmConfig,
    SrsCarrierConfig,
    SrsCaseConfig,
    SrsChannelConfig,
    SrsPduConfig,
)

from .config import PuschCaseConfig, PuschConfigResolver, PuschScenarioSpec


@dataclass(frozen=True, slots=True)
class PuschPerformanceCaseSpec:
    case_id: int
    mode: int | None
    frc: str
    channel: str
    receive_antennas: int
    required_snr_db: float
    cfo_hz: float
    delay_seconds: float


# TC, FRC, channel, gNB RX antennas, required SNR, CFO (Hz), delay (s)
PUSCH_PERFORMANCE_CFG = (
    # Mode 0: TS 38.104 V16.4 Table 8.2.1.2-7, 100 MHz, 30 kHz SCS.
    (7001, "G-FR1-A3-14", "TDLB100-400-Low", 2, -2.8, 200, 0),
    (7002, "G-FR1-A4-14", "TDLC300-100-Low", 2, 10.2, 200, 0),
    (7003, "G-FR1-A5-14", "TDLA30-10-Low", 2, 13, 200, 0),
    (7004, "G-FR1-A3-14", "TDLB100-400-Low", 4, -5.8, 200, 0),
    (7005, "G-FR1-A4-14", "TDLC300-100-Low", 4, 6.5, 200, 0),
    (7006, "G-FR1-A5-14", "TDLA30-10-Low", 4, 9, 200, 0),
    (7007, "G-FR1-A3-14", "TDLB100-400-Low", 8, -8.7, 200, 0),
    (7008, "G-FR1-A4-14", "TDLC300-100-Low", 8, 3.2, 200, 0),
    (7009, "G-FR1-A5-14", "TDLA30-10-Low", 8, 5.8, 200, 0),
    (7010, "G-FR1-A3-28", "TDLB100-400-Low", 2, 1.4, 200, 0),
    (7011, "G-FR1-A4-28", "TDLC300-100-Low", 2, 19.2, 200, 0),
    (7012, "G-FR1-A3-28", "TDLB100-400-Low", 4, -2.2, 200, 0),
    (7013, "G-FR1-A4-28", "TDLC300-100-Low", 4, 11.6, 200, 0),
    (7014, "G-FR1-A3-28", "TDLB100-400-Low", 8, -5.2, 200, 0),
    (7015, "G-FR1-A4-28", "TDLC300-100-Low", 8, 7.1, 200, 0),
    # TS 38.104 Table 8.2.1.2-3, 20 MHz, 15 kHz SCS.
    (7016, "G-FR1-A3-10", "TDLB100-400-Low", 2, -2.1, 200, 0),
    (7017, "G-FR1-A4-10", "TDLC300-100-Low", 2, 10, 200, 0),
    (7018, "G-FR1-A5-10", "TDLA30-10-Low", 2, 12.4, 200, 0),
    (7019, "G-FR1-A3-10", "TDLB100-400-Low", 4, -5.5, 200, 0),
    (7020, "G-FR1-A4-10", "TDLC300-100-Low", 4, 6.2, 200, 0),
    (7021, "G-FR1-A5-10", "TDLA30-10-Low", 4, 8.6, 200, 0),
    (7022, "G-FR1-A3-10", "TDLB100-400-Low", 8, -8.5, 200, 0),
    (7023, "G-FR1-A4-10", "TDLC300-100-Low", 8, 3, 200, 0),
    (7024, "G-FR1-A5-10", "TDLA30-10-Low", 8, 5.5, 200, 0),
    (7025, "G-FR1-A3-24", "TDLB100-400-Low", 2, 2.1, 200, 0),
    (7026, "G-FR1-A4-24", "TDLC300-100-Low", 2, 18.3, 200, 0),
    (7027, "G-FR1-A3-24", "TDLB100-400-Low", 4, -1.8, 200, 0),
    (7028, "G-FR1-A4-24", "TDLC300-100-Low", 4, 11.1, 200, 0),
    (7029, "G-FR1-A3-24", "TDLB100-400-Low", 8, -5.3, 200, 0),
    (7030, "G-FR1-A4-24", "TDLC300-100-Low", 8, 6.9, 200, 0),
    # Mode 1: UCI multiplexing. TS 38.104 Table 8.2.3.2-1, Type A,
    # CSI Part 1 (5+2 payload), 10 MHz, 30 kHz SCS.
    (7051, "G-FR1-A4-11", "TDLC300-100-Low", 2, 5.4, 200, 0),
    (7052, "G-FR1-A4-11", "TDLC300-100-Low", 2, 4.3, 200, 0),
    # TS 38.104 Table 8.2.3.2-3, CSI Part 2 (20+20 payload).
    (7053, "G-FR1-A4-11", "TDLC300-100-Low", 2, -0.2, 200, 0),
    (7054, "G-FR1-A4-11", "TDLC300-100-Low", 2, 2.4, 200, 0),
    # Mode 2: TS 38.104 Table 8.2.2.2-2, Type A, transform precoding,
    # 10 MHz, 30 kHz SCS.
    (7055, "G-FR1-A3-32", "TDLB100-400-Low", 2, -2.5, 200, 0),
    (7056, "G-FR1-A3-32", "TDLB100-400-Low", 4, -5.7, 200, 0),
    (7057, "G-FR1-A3-32", "TDLB100-400-Low", 8, -8.4, 200, 0),
    # TS 38.104 Table 8.2.2.2-1, Type A, transform precoding,
    # 5 MHz, 15 kHz SCS.
    (7058, "G-FR1-A3-31", "TDLB100-400-Low", 2, -2.4, 200, 0),
    (7059, "G-FR1-A3-31", "TDLB100-400-Low", 4, -5.7, 200, 0),
    (7060, "G-FR1-A3-31", "TDLB100-400-Low", 8, -8.5, 200, 0),
    # Mode 3: TS 38.104 V16.7 Table 8.2.6.2-3, 0.001% BLER,
    # Type A, 10 MHz, 30 kHz SCS.
    (7101, "G-FR1-A3A-3", "AWGN", 2, -5.4, 200, 0),
    # Mode 7: self-defined mMIMO SRS/BFW/PUSCH performance cases.
    # SU-MIMO, one layer x two UEs; SRS update every 20 slots.
    (7701, "G-FR1-A4-28", "AWGN", 4, -4.4, 0, 0),
    (7702, "G-FR1-A4-28", "AWGN", 4, -3.0, 0, 0),
    (7703, "G-FR1-A4-28", "CDLA30-10", 4, -2.65, 0, 0),
    (7704, "G-FR1-A4-28", "CDLA30-10", 4, -0.6, 0, 0),
    (7705, "G-FR1-A4-28", "CDLB100-400", 4, 3.9, 0, 0),
    (7706, "G-FR1-A4-28", "CDLB100-400", 4, 3.7, 0, 0),
    (7707, "G-FR1-A4-28", "CDLC300-100", 4, -1.7, 0, 0),
    (7708, "G-FR1-A4-28", "CDLC300-100", 4, -0.9, 0, 0),
    # SU-MIMO, one layer x two UEs; SRS update every slot.
    (7709, "G-FR1-A4-28", "AWGN", 4, -4.4, 0, 0),
    (7710, "G-FR1-A4-28", "AWGN", 4, -3, 0, 0),
    (7711, "G-FR1-A4-28", "CDLA30-10", 4, -2.65, 0, 0),
    (7712, "G-FR1-A4-28", "CDLA30-10", 4, -0.6, 0, 0),
    (7713, "G-FR1-A4-28", "CDLB100-400", 4, -5.6, 0, 0),
    (7714, "G-FR1-A4-28", "CDLB100-400", 4, -4.3, 0, 0),
    (7715, "G-FR1-A4-28", "CDLC300-100", 4, -5.7, 0, 0),
    (7716, "G-FR1-A4-28", "CDLC300-100", 4, -4.0, 0, 0),
    # MU-MIMO, two layers x one UE; SRS update every 20 slots.
    (7717, "G-FR1-A4-14", "AWGN", 4, -7.6, 0, 0),
    (7718, "G-FR1-A4-14", "AWGN", 4, -5.2, 0, 0),
    (7719, "G-FR1-A4-14", "CDLA30-10", 4, -7.0, 0, 0),
    (7720, "G-FR1-A4-14", "CDLA30-10", 4, -4.4, 0, 0),
    (7721, "G-FR1-A4-14", "CDLB100-400", 4, -2.8, 0, 0),
    (7722, "G-FR1-A4-14", "CDLB100-400", 4, -2.2, 0, 0),
    (7723, "G-FR1-A4-14", "CDLC300-100", 4, -8.3, 0, 0),
    (7724, "G-FR1-A4-14", "CDLC300-100", 4, -6.7, 0, 0),
    # MU-MIMO, two layers x one UE; SRS update every slot.
    (7725, "G-FR1-A4-14", "AWGN", 4, -7.6, 0, 0),
    (7726, "G-FR1-A4-14", "AWGN", 4, -5.4, 0, 0),
    (7727, "G-FR1-A4-14", "CDLA30-10", 4, -7.0, 0, 0),
    (7728, "G-FR1-A4-14", "CDLA30-10", 4, -4.4, 0, 0),
    (7729, "G-FR1-A4-14", "CDLB100-400", 4, -9.0, 0, 0),
    (7730, "G-FR1-A4-14", "CDLB100-400", 4, -6.8, 0, 0),
    (7731, "G-FR1-A4-14", "CDLC300-100", 4, -10.1, 0, 0),
    (7732, "G-FR1-A4-14", "CDLC300-100", 4, -7.4, 0, 0),
    # MU-MIMO, eight layers x one UE; SRS update every 20 slots.
    (7733, "G-FR1-B4-14", "AWGN", 4, -5.6, 0, 0),
    (7734, "G-FR1-B4-14", "AWGN", 4, -3.8, 0, 0),
    (7735, "G-FR1-B4-14", "CDLA30-10", 4, -2.4, 0, 0),
    (7736, "G-FR1-B4-14", "CDLA30-10", 4, -0.65, 0, 0),
    (7737, "G-FR1-B4-14", "CDLB100-400", 4, 40, 0, 0),
    (7738, "G-FR1-B4-14", "CDLB100-400", 4, 40, 0, 0),
    (7739, "G-FR1-B4-14", "CDLC300-100", 4, -4.7, 0, 0),
    (7740, "G-FR1-B4-14", "CDLC300-100", 4, -3, 0, 0),
    # MU-MIMO, eight layers x one UE; SRS update every slot.
    (7741, "G-FR1-B4-14", "AWGN", 4, -5.6, 0, 0),
    (7742, "G-FR1-B4-14", "AWGN", 4, -3.8, 0, 0),
    (7743, "G-FR1-B4-14", "CDLA30-10", 4, -2.45, 0, 0),
    (7744, "G-FR1-B4-14", "CDLA30-10", 4, -0.65, 0, 0),
    (7745, "G-FR1-B4-14", "CDLB100-400", 4, -5.6, 0, 0),
    (7746, "G-FR1-B4-14", "CDLB100-400", 4, -3.2, 0, 0),
    (7747, "G-FR1-B4-14", "CDLC300-100", 4, -7.6, 0, 0),
    (7748, "G-FR1-B4-14", "CDLC300-100", 4, -5.1, 0, 0),
    # Mode 8: self-defined CDL channel-model cases.
    (7801, "G-FR1-A3-14", "CDL", 4, -5.8, 200, 0),
    (7802, "G-FR1-A3-14", "CDL", 4, -5.8, 200, 0),
    (7803, "G-FR1-A3-14", "CDL", 4, -3.8, 200, 0),
    (7804, "G-FR1-A3-14", "CDL", 4, -3.8, 200, 0),
    (7805, "G-FR1-A3-28", "CDL", 4, -0.2, 200, 0),
    (7806, "G-FR1-A3-28", "CDL", 4, -0.2, 200, 0),
    (7807, "G-FR1-A3-28", "CDL", 4, 0.2, 200, 0),
    (7808, "G-FR1-A3-28", "CDL", 4, 0.2, 200, 0),
    # Self-defined TDL channel-model cases.
    (7821, "G-FR1-A3-14", "TDLB100-400-Low", 4, -6.8, 200, 0),
    (7822, "G-FR1-A3-14", "TDLB100-400-Low", 4, -6.8, 200, 0),
    (7823, "G-FR1-A3-28", "TDLB100-400-Low", 4, -3.2, 200, 0),
    (7824, "G-FR1-A3-28", "TDLB100-400-Low", 4, -3.2, 200, 0),
    # Mode 9: channel-estimation and receive-antenna coverage.
    (7901, "L1T1M27B273", "AWGN", 1, 27, 100, 1e-06),
    (7902, "L1T1M27B273", "TDLA30-10-Low", 2, 27, 100, 1e-06),
    (7903, "L1T1M27B273", "TDLA30-10-Low", 4, 27, 100, 1e-06),
    (7904, "L1T1M27B273", "TDLA30-10-Low", 8, 27, 100, 1e-06),
    (7905, "L2T1M27B273", "TDLA30-10-Low", 4, 27, 100, 1e-06),
    (7906, "L2T1M27B273", "TDLA30-10-Low", 8, 27, 100, 1e-06),
    (7907, "L4T1M27B273", "TDLA30-10-Low", 8, 27, 100, 1e-06),
    # Mode 10: uplink measurement coverage.
    (7911, "L1T1M00B273", "AWGN", 4, 0, 0, 0),
    (7912, "L1T1M00B273", "TDLA30-10-Low", 4, 0, 0, 0),
    (7913, "L1T1M00B273", "TDLB100-400-Low", 4, 0, 0, 0),
    (7914, "L1T1M00B273", "TDLC300-100-Low", 4, 0, 0, 0),
    (7915, "L2T1M00B273", "AWGN", 4, 0, 0, 0),
    (7916, "L2T1M00B273", "TDLA30-10-Low", 4, 0, 0, 0),
    (7917, "L2T1M00B273", "TDLB100-400-Low", 4, 0, 0, 0),
    (7918, "L2T1M00B273", "TDLC300-100-Low", 4, 0, 0, 0),
    # Mode 11: BLER for every MCS in TS 38.214 Table 5.1.3.1-2;
    # qualified 30% BLER boundaries with 0.25 dB resolution.
    (7950, "L1T1M00B273", "AWGN", 1, -4.5, 0, 0),
    (7951, "L1T1M01B273", "AWGN", 1, -2.75, 0, 0),
    (7952, "L1T1M02B273", "AWGN", 1, -0.5, 0, 0),
    (7953, "L1T1M03B273", "AWGN", 1, 1.5, 0, 0),
    (7954, "L1T1M04B273", "AWGN", 1, 3.25, 0, 0),
    (7955, "L1T1M05B273", "AWGN", 1, 5.25, 0, 0),
    (7956, "L1T1M06B273", "AWGN", 1, 6.25, 0, 0),
    (7957, "L1T1M07B273", "AWGN", 1, 7.25, 0, 0),
    (7958, "L1T1M08B273", "AWGN", 1, 8, 0, 0),
    (7959, "L1T1M09B273", "AWGN", 1, 9, 0, 0),
    (7960, "L1T1M10B273", "AWGN", 1, 9.5, 0, 0),
    (7961, "L1T1M11B273", "AWGN", 1, 10.75, 0, 0),
    (7962, "L1T1M12B273", "AWGN", 1, 12, 0, 0),
    (7963, "L1T1M13B273", "AWGN", 1, 13, 0, 0),
    (7964, "L1T1M14B273", "AWGN", 1, 13.75, 0, 0),
    (7965, "L1T1M15B273", "AWGN", 1, 14.5, 0, 0),
    (7966, "L1T1M16B273", "AWGN", 1, 15.5, 0, 0),
    (7967, "L1T1M17B273", "AWGN", 1, 16.25, 0, 0),
    (7968, "L1T1M18B273", "AWGN", 1, 17.25, 0, 0),
    (7969, "L1T1M19B273", "AWGN", 1, 18.25, 0, 0),
    (7970, "L1T1M20B273", "AWGN", 1, 19.5, 0, 0),
    (7971, "L1T1M21B273", "AWGN", 1, 20, 0, 0),
    (7972, "L1T1M22B273", "AWGN", 1, 21.25, 0, 0),
    (7973, "L1T1M23B273", "AWGN", 1, 22.25, 0, 0),
    (7974, "L1T1M24B273", "AWGN", 1, 23, 0, 0),
    (7975, "L1T1M25B273", "AWGN", 1, 24, 0, 0),
    (7976, "L1T1M26B273", "AWGN", 1, 24.5, 0, 0),
    (7977, "L1T1M27B273", "AWGN", 1, 26.75, 0, 0),
    # BLER for the low-SE rows of TS 38.214 Table 6.1.4.1-2.
    (7978, "L1T5M00B024", "AWGN", 1, -8.5, 0, 0),
    (7979, "L1T5M01B024", "AWGN", 1, -7.75, 0, 0),
    (7980, "L1T5M02B024", "AWGN", 1, -7.25, 0, 0),
    (7981, "L1T5M03B024", "AWGN", 1, -6.5, 0, 0),
    (7982, "L1T5M04B024", "AWGN", 1, -5.75, 0, 0),
    (7983, "L1T5M05B024", "AWGN", 1, -5, 0, 0),
    # Mode 12: selected MCS levels from TS 38.214 Table 5.1.3.1-2
    # with fading channels; 30% BLER targets with 0.5 dB resolution.
    (7984, "L1T1M00B024", "TDLC300-100-Low", 4, -8.5, 0, 0),
    (7985, "L1T1M09B024", "TDLC300-100-Low", 4, 3.5, 0, 0),
    (7986, "L1T1M18B024", "TDLC300-100-Low", 4, 12, 0, 0),
    (7987, "L1T1M27B024", "TDLC300-100-Low", 4, 22.25, 0, 0),
    (7988, "L2T1M00B024", "TDLC300-100-Low", 4, -4.5, 0, 0),
    (7989, "L2T1M09B024", "TDLC300-100-Low", 4, 8, 0, 0),
    (7990, "L2T1M18B024", "TDLC300-100-Low", 4, 18, 0, 0),
    (7991, "L2T1M27B024", "TDLC300-100-Low", 4, 34, 0, 0),
    # PUSCH with perfect channel estimation.
    (7992, "L1T1M00B024", "TDLC300-100-Low", 4, -8.5, 0, 0),
    # Additional FRC cases retained for configuration parity but not selected
    # by a performance mode.
    (7993, "G-FR1-A1-5", "AWGN", 1, 0, 0, 0),
    (7994, "G-FR1-A2-5", "AWGN", 1, 0, 0, 0),
)


LEVEL2_PERFORMANCE_CASES = (
    7001,
    7016,
    7051,
    7055,
    7101,
    7801,
    7821,
    7901,
    7911,
    7912,
    7915,
    7916,
    7950,
    7978,
    7984,
    7992,
)

MMIMO_PERFORMANCE_CASES = tuple(range(7701, 7749))
RUNNABLE_MMIMO_PERFORMANCE_CASES = MMIMO_PERFORMANCE_CASES
LEVEL1_MMIMO_PERFORMANCE_CASES = (7702, 7704, 7718, 7720)


@dataclass(frozen=True, slots=True)
class PuschMmimoPerformanceConfig:
    """Resolved LLS mMIMO SRS/UL-BFW/PUSCH performance scenario."""

    spec: PuschPerformanceCaseSpec
    pusch: tuple[PuschCaseConfig, ...]
    srs: SrsCaseConfig
    user_count: int
    known_channel: bool
    srs_update_slots: int
    bfw_per_prg: bool

    @property
    def case_id(self) -> int:
        return self.spec.case_id


def _performance_mode(case_id: int) -> int | None:
    ranges = (
        (range(7001, 7031), 0),
        (range(7051, 7055), 1),
        (range(7055, 7061), 2),
        (range(7101, 7102), 3),
        (range(7701, 7749), 7),
        (range(7801, 7900), 8),
        (range(7901, 7908), 9),
        (range(7911, 7919), 10),
        (range(7950, 7984), 11),
        (range(7984, 7992), 12),
    )
    if case_id == 7992:
        return 0
    return next((mode for cases, mode in ranges if case_id in cases), None)


def _catalog_specs() -> tuple[PuschPerformanceCaseSpec, ...]:
    specs = []
    for row in PUSCH_PERFORMANCE_CFG:
        case_id = int(row[0])
        mode = _performance_mode(case_id)
        specs.append(
            PuschPerformanceCaseSpec(
                case_id=case_id,
                mode=mode,
                frc=str(row[1]),
                channel=str(row[2]),
                receive_antennas=int(row[3]),
                required_snr_db=float(row[4]),
                cfo_hz=float(row[5]),
                delay_seconds=float(row[6]),
            )
        )
    return tuple(specs)


_ALL_SPECS = _catalog_specs()
FULL_PERFORMANCE_CASES = tuple(spec.case_id for spec in _ALL_SPECS)
FULL_ORDINARY_PERFORMANCE_CASES = tuple(
    spec.case_id for spec in _ALL_SPECS if spec.mode not in {7, None}
)
_SPECS = {spec.case_id: spec for spec in _ALL_SPECS}

_G_FRC = {
    "G-FR1-A1-5": (4, 0, 1, 51),
    "G-FR1-A2-5": (16, 0, 1, 51),
    "G-FR1-A3-10": (1, 1, 1, 106),
    "G-FR1-A3-14": (1, 1, 1, 273),
    "G-FR1-A3-24": (1, 1, 2, 106),
    "G-FR1-A3-28": (1, 1, 2, 273),
    "G-FR1-A3-31": (1, 1, 1, 25),
    "G-FR1-A3-32": (1, 1, 1, 24),
    "G-FR1-A3A-3": (5, 2, 1, 24),
    "G-FR1-A4-10": (10, 1, 1, 106),
    "G-FR1-A4-11": (10, 1, 1, 24),
    "G-FR1-A4-14": (10, 1, 1, 273),
    "G-FR1-B4-14": (10, 1, 1, 273),
    "G-FR1-A4-24": (10, 1, 2, 106),
    "G-FR1-A4-28": (10, 1, 2, 273),
    "G-FR1-A5-10": (13, 1, 1, 106),
    "G-FR1-A5-14": (13, 1, 1, 273),
}


def performance_case_spec(case_id: int) -> PuschPerformanceCaseSpec:
    try:
        return _SPECS[int(case_id)]
    except KeyError as error:
        raise ValueError(f"PUSCH performance case {case_id} is not resolved") from error


def _frc(profile: str) -> tuple[int, int, int, int]:
    if profile in _G_FRC:
        return _G_FRC[profile]
    match = re.fullmatch(r"L(\d+)T(\d+)M(\d+)B(\d+)", profile)
    if match is None:
        raise ValueError(f"PUSCH FRC {profile!r} is not resolved")
    layers, table, mcs, resource_blocks = map(int, match.groups())
    return mcs, table, layers, resource_blocks


def _performance_base_manifest() -> dict[str, Any]:
    """Build the common state authored before ``testPerformance_pusch`` rows.

    This is deliberately executable, reviewable configuration rather than a
    packaged TC7001 snapshot.  The ordered builder below applies the selected
    CFG row, FRC profile, case customization, and runtime inputs to this base.
    """

    carrier = {
        "mu": 1,
        "N_grid_size_mu": 273,
        "N_ID_CELL": 41,
        "Nant_gNB": 2,
        "Nant_UE": 1,
        "f_samp": 122_880_000.0,
        "T_samp": 1 / 122_880_000.0,
    }
    pusch = {
        "pduBitmap": 1,
        "BWPSize": 273,
        "BWPStart": 0,
        "RNTI": 46,
        "mcsIndex": 1,
        "mcsTable": 1,
        "rvIndex": 0,
        "TransformPrecoding": 1,
        "dataScramblingId": 41,
        "nrOfLayers": 1,
        "portIdx": 0,
        "DmrsSymbPos": [
            0,
            0,
            1,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            1,
            0,
            0,
        ],
        "dmrsConfigType": 0,
        "DmrsScramblingId": 41,
        "puschIdentity": 0,
        "SCID": 0,
        "numDmrsCdmGrpsNoData": 2,
        "resourceAlloc": 1,
        "rbStart": 0,
        "rbSize": 273,
        "StartSymbolIndex": 0,
        "NrOfSymbols": 14,
        "prcdBf": 0,
        "I_LBRM": 0,
        "maxLayers": 4,
        "maxQm": 8,
        "n_PRB_LBRM": 273,
        "idxUE": 0,
        "idxUeg": 0,
        "alphaScaling": 3,
        "betaOffsetHarqAck": 0,
        "betaOffsetCsi1": 0,
        "betaOffsetCsi2": 0,
        "groupOrSequenceHopping": 0,
    }
    channel = {
        "type": "TDLB100-400-Low",
        "SNR": -2.8,
        "CFO": 200.0,
        "delay": 0.0,
        "gain": 1.0,
        "model_source": "custom",
    }
    simulation = {
        "N_frame": 1,
        "N_slot_run": 0,
        "timeDomainSim": 1,
        "puschHARQ": {
            "EnableAutoHARQ": 1,
            "MinTransmissions": 1,
            "MaxTransmissions": 4,
            "rvTable": [0, 2, 3, 1],
        },
        "normalize_pusch_tx_power_over_layers": 1,
        "UL_Rx_power_scaling_dB": 0.0,
        "fp16AlgoSel": 2,
        "alg": {
            "ChEst_alg_selector": 1,
            "ChEst_MMSE_w_delay_and_spread_est_opt": 2,
            "enableIrc": 1,
            "TdiMode": 1,
            "enableCfoEstimation": 1,
            "enableCfoCorrection": 1,
            "enableToEstimation": 1,
            "enableToCorrection": 0,
            "LDPC_maxItr": 10,
            "LDPC_enableEarlyTerm": 0,
            "LDPC_flags": 2,
            "enableRssiMeas": 1,
            "enableSinrMeas": 1,
        },
    }
    return {
        "case_identity": "pusch-performance:7001",
        "source_revision": "1a26deb20912426e54fdc8609f6808eabc72c711",
        "configuration": {
            "case_table_row": {
                "caseNum": 7001,
                "frc": "G-FR1-A3-14",
                "channel": "TDLB100-400-Low",
                "requiredSNR": -2.8,
                "CFO": 200,
                "delay": 0,
                "slotIdx": 0,
                "nAnt": 1,
            },
            "carrier": carrier,
            "pusch": pusch,
            "channel": channel,
            "simulation": simulation,
            "rng": {
                "family": "threefry",
                "seed": 7001,
                "configuration_offset": 69,
                "ul_phase_offset": 69,
                "dl_phase_offset": 2373,
                "first_payload_offset": 4677,
                "first_noise_seed": 0,
                "first_noise_offset": 0,
                "first_noise_uniform_count": 245760,
                "ownership": (
                    "LLS buildSysParForPerformancePusch, initChan UL/DL, "
                    "UE auto-HARQ reset, addNoise"
                ),
            },
        },
        "metadata": {
            "test_version": "38.104.v16.4",
            "configuration_asset": ("lls/test/data/testPerformance_pusch_cfg.json"),
            "configuration_asset_sha256": (
                "de04925df6687484169cf2bd957912aba7bed1adbf2f9fe3d379b46b965fdd77"
            ),
            "source_path": "lls/test/testPerformance_pusch.py",
            "oracle_result": {
                "frames": 1,
                "code_blocks": 80,
                "code_block_errors": 0,
                "transport_blocks": 20,
                "transport_block_errors": 0,
            },
        },
    }


def _apply_mmimo_performance_case_customization(
    spec: PuschPerformanceCaseSpec,
    case_id: int,
    channel: dict[str, Any],
    carrier: dict[str, Any],
    pusch: dict[str, Any],
    simulation: dict[str, Any],
) -> None:
    """Apply mMIMO channel, antenna, PUSCH and SRS settings in authored write order."""
    users = 1 if case_id <= 7716 else 2 if case_id <= 7732 else 8
    channel_type = str(spec.channel)
    channel.update({"model_source": "custom", "CDL_updateRateType": "perSymbol"})
    if channel_type != "AWGN":
        profiles = {
            "CDLA30-10": ("CDL-A", 3e-08, 10.0),
            "CDLB100-400": ("CDL-B", 1e-07, 400.0),
            "CDLC300-100": ("CDL-C", 3e-07, 100.0),
        }
        (delay_profile, delay_spread, doppler) = profiles[channel_type]
        channel.update(
            {
                "type": "CDL",
                "DelayProfile": "CDL_customized" if users > 2 else delay_profile,
                "DelaySpread": delay_spread,
                "MaximumDopplerShift": doppler,
                "gNB_AntArraySize": [4, 8, 2],
                "UE_AntArraySize": [1, 1, 1] if users > 1 else [1, 1, 2],
                "gNB_AntPattern": "38.901",
                "UE_AntPattern": "isotropic",
                "gNB_AntPolarizationAngles": [45, -45],
                "UE_AntPolarizationAngles": [45, -45],
            }
        )
    carrier.update(
        {"Nant_gNB": 64, "Nant_gNB_srs": 64, "Nant_UE": 2 if users == 1 else 1}
    )
    # Eight-UE profiles reserve symbols 12 and 13 for two SRS groups;
    # PUSCH occupies symbols 0 through 11.
    pusch.update(
        {
            "RNTI": 0,
            "portIdx": 0,
            "NrOfSymbols": 12 if users > 4 else 13,
            "rbSize": 272,
            "idxUE": 0,
            "idxUeg": 0,
            "prgSize": 2,
        }
    )
    simulation["N_UE"] = users
    simulation["enableUlRxBf"] = 1
    simulation["enableSrsState"] = 1
    simulation["BfKnownChannel"] = int(case_id % 2 == 1)
    simulation["nSlotSrsUpdate"] = (
        20
        if case_id in {*range(7701, 7709), *range(7717, 7725), *range(7733, 7741)}
        else 1
    )
    simulation["CellConfigPorts"] = 2 if users == 1 else users
    simulation["checkSrsHestErr"] = 1
    simulation.setdefault("bfw", {})["enable_prg_chest"] = 1


@dataclass(frozen=True, slots=True)
class PuschPerformanceConfigBuilder:
    """Build performance manifests from compact rows and ordered overrides."""

    _base_json: str = field(repr=False)
    stages: ClassVar[tuple[str, ...]] = (
        "base_defaults",
        "performance_cfg_row",
        "frc_profile",
        "case_customization",
        "runtime_inputs",
        "finalize",
    )

    @classmethod
    def from_manifest(
        cls, manifest: Mapping[str, Any]
    ) -> PuschPerformanceConfigBuilder:
        if not isinstance(manifest, Mapping):
            raise TypeError("PUSCH performance base manifest must be a mapping")
        return cls(
            json.dumps(
                manifest,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
        )

    @property
    def base_manifest(self) -> dict[str, Any]:
        return json.loads(self._base_json)

    @staticmethod
    def _apply_base_defaults(manifest: dict[str, Any]) -> None:
        """Apply the common assignments at the start of testPerformance_pusch."""

        configuration = manifest["configuration"]
        pusch = configuration["pusch"]
        pusch.update(
            {
                "rbStart": 0,
                "StartSymbolIndex": 0,
                "NrOfSymbols": 14,
                "DmrsSymbPos": [
                    0,
                    0,
                    1,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    1,
                    0,
                    0,
                ],
                "TransformPrecoding": 1,
                "pduBitmap": 1,
                "harqAckBitLength": 0,
                "csiPart1BitLength": 0,
                "csiPart2BitLength": 255,
                "alphaScaling": 3,
                "betaOffsetHarqAck": 0,
                "betaOffsetCsi1": 0,
                "betaOffsetCsi2": 0,
                "seed": 0,
                "pi2BPSK": 0,
            }
        )

        simulation = configuration["simulation"]
        simulation["puschHARQ"].update(
            {
                "EnableAutoHARQ": 1,
                "MinTransmissions": 1,
                "MaxTransmissions": 4,
                "rvTable": [0, 2, 3, 1],
            }
        )
        simulation["enable_get_genie_channel_matrix"] = 0
        simulation["forceCsiPart2Length"] = 0
        simulation["alg"].update(
            {
                "enableIrc": 1,
                "TdiMode": 1,
                "enableCfoEstimation": 1,
                "enableCfoCorrection": 1,
                "enableToEstimation": 1,
                "enableToCorrection": 0,
                "enable_get_genie_meas": 0,
                "enable_use_genie_channel_for_equalizer": 0,
                "enableDftSOfdm": 0,
            }
        )

    @staticmethod
    def _apply_cfg_row(
        manifest: dict[str, Any], spec: PuschPerformanceCaseSpec
    ) -> None:
        rng_seed = (
            7701
            if spec.case_id in MMIMO_PERFORMANCE_CASES
            else 7801
            if 7801 <= spec.case_id <= 7899
            else spec.case_id
        )
        configuration = manifest["configuration"]
        configuration["case_table_row"] = {
            "caseNum": spec.case_id,
            "frc": spec.frc,
            "channel": spec.channel,
            "requiredSNR": spec.required_snr_db,
            "CFO": spec.cfo_hz,
            "delay": spec.delay_seconds,
            "slotIdx": 0,
            "nAnt": spec.receive_antennas,
        }
        configuration["carrier"]["Nant_gNB"] = spec.receive_antennas
        configuration["channel"].update(
            {
                "type": spec.channel,
                "CFO": spec.cfo_hz,
                "delay": spec.delay_seconds,
                "gain": 1,
                "model_source": "custom",
            }
        )
        configuration["rng"] = {
            "family": "threefry",
            "seed": rng_seed,
            "payload_seed": rng_seed,
        }

    @staticmethod
    def _apply_frc_profile(
        manifest: dict[str, Any], spec: PuschPerformanceCaseSpec
    ) -> None:
        mcs, table, layers, resource_blocks = _frc(spec.frc)
        grid_resource_blocks = (
            106
            if 7016 <= spec.case_id <= 7030
            else 24
            if 7055 <= spec.case_id <= 7057
            else 25
            if 7058 <= spec.case_id <= 7060
            else 24
            if spec.case_id == 7101 or 7978 <= spec.case_id <= 7983
            else 273
        )
        dmrs = (
            [0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0]
            if spec.frc == "G-FR1-B4-14"
            else [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0]
        )
        configuration = manifest["configuration"]
        configuration["carrier"].update(
            {
                "mu": 0 if 7016 <= spec.case_id <= 7030 else 1,
                "N_grid_size_mu": grid_resource_blocks,
                "Nant_UE": layers,
            }
        )
        configuration["pusch"].update(
            {
                "mcsIndex": mcs,
                "mcsTable": table,
                "nrOfLayers": layers,
                "rbSize": resource_blocks,
                "DmrsSymbPos": dmrs,
            }
        )

    @staticmethod
    def _apply_case_customization(
        manifest: dict[str, Any], spec: PuschPerformanceCaseSpec
    ) -> None:
        """Apply the readable case branches from testPerformance_pusch.m."""

        case_id = spec.case_id
        configuration = manifest["configuration"]
        carrier = configuration["carrier"]
        pusch = configuration["pusch"]
        channel = configuration["channel"]
        simulation = configuration["simulation"]
        algorithm = simulation["alg"]

        # Mode 7: mMIMO SRS/BFW/PUSCH co-simulation.
        if case_id in MMIMO_PERFORMANCE_CASES:
            _apply_mmimo_performance_case_customization(
                spec=spec,
                case_id=case_id,
                channel=channel,
                carrier=carrier,
                pusch=pusch,
                simulation=simulation,
            )

        # Mode 1: UCI payload combinations.
        elif 7051 <= case_id <= 7054:
            pusch.update(
                {
                    "pduBitmap": 35,
                    "csiPart1BitLength": 5 if case_id in {7051, 7053} else 20,
                    "betaOffsetHarqAck": 11,
                    "betaOffsetCsi1": 13,
                    "betaOffsetCsi2": 13,
                }
            )
            simulation["puschHARQ"]["EnableAutoHARQ"] = 0
            simulation["puschHARQ"]["MaxTransmissions"] = 1
            simulation["forceCsiPart2Length"] = 2 if case_id in {7051, 7053} else 20

        # Mode 2: transform-precoding receiver coverage.
        elif 7055 <= case_id <= 7060:
            if case_id >= 7058:
                carrier["mu"] = 0
            pusch["TransformPrecoding"] = 0
            algorithm["enableDftSOfdm"] = 1

        # Modes 3 and 11: one transmission; final cases use pi/2-BPSK.
        elif case_id == 7101 or 7950 <= case_id <= 7983:
            if 7978 <= case_id <= 7983:
                pusch["TransformPrecoding"] = 0
                pusch["pi2BPSK"] = 1
            simulation["puschHARQ"]["EnableAutoHARQ"] = 0
            simulation["puschHARQ"]["MaxTransmissions"] = 1

        # Mode 10: compare receiver measurements with genie values.
        elif 7911 <= case_id <= 7918:
            simulation["puschHARQ"]["EnableAutoHARQ"] = 0
            simulation["puschHARQ"]["MaxTransmissions"] = 1
            simulation["enable_get_genie_channel_matrix"] = 1
            algorithm["enable_get_genie_meas"] = 1

        # Perfect channel estimation and equalization.
        elif case_id == 7992:
            simulation["enable_get_genie_channel_matrix"] = 1
            algorithm["enable_use_genie_channel_for_equalizer"] = 1
            algorithm["TdiMode"] = 2
            algorithm["enableCfoCorrection"] = 0

    @staticmethod
    def _apply_runtime_inputs(
        manifest: dict[str, Any],
        spec: PuschPerformanceCaseSpec,
        *,
        frame_count: int,
        snr_offset_db: float,
    ) -> None:
        offset = float(snr_offset_db)
        snr = offset if offset == 1000.0 else spec.required_snr_db + offset
        configuration = manifest["configuration"]
        configuration["simulation"]["N_frame"] = int(frame_count)
        configuration["channel"]["SNR"] = snr

    def build(
        self,
        spec: PuschPerformanceCaseSpec,
        *,
        frame_count: int = 1,
        snr_offset_db: float = 0.0,
    ) -> dict[str, Any]:
        if not isinstance(spec, PuschPerformanceCaseSpec):
            raise TypeError(
                "PUSCH performance builder requires PuschPerformanceCaseSpec"
            )
        if int(frame_count) < 1:
            raise ValueError("frame_count must be positive")
        manifest = self.base_manifest
        self._apply_base_defaults(manifest)
        self._apply_cfg_row(manifest, spec)
        self._apply_frc_profile(manifest, spec)
        self._apply_case_customization(manifest, spec)
        self._apply_runtime_inputs(
            manifest,
            spec,
            frame_count=int(frame_count),
            snr_offset_db=float(snr_offset_db),
        )
        return manifest

    def build_spec(
        self,
        spec: PuschPerformanceCaseSpec,
        *,
        frame_count: int = 1,
        snr_offset_db: float = 0.0,
    ) -> PuschScenarioSpec:
        return PuschScenarioSpec.from_semantic_manifest(
            self.build(
                spec,
                frame_count=frame_count,
                snr_offset_db=snr_offset_db,
            )
        )

    def resolve(
        self,
        spec: PuschPerformanceCaseSpec,
        *,
        frame_count: int = 1,
        snr_offset_db: float = 0.0,
    ) -> PuschCaseConfig:
        return PuschConfigResolver().resolve(
            self.build_spec(
                spec,
                frame_count=frame_count,
                snr_offset_db=snr_offset_db,
            )
        )


@lru_cache(maxsize=1)
def _performance_builder() -> PuschPerformanceConfigBuilder:
    return PuschPerformanceConfigBuilder.from_manifest(_performance_base_manifest())


def performance_manifest(
    case_id: int,
    *,
    frame_count: int = 1,
    snr_offset_db: float = 0.0,
) -> dict[str, Any]:
    """Build a performance case from its compact LLS row at runtime."""

    return _performance_builder().build(
        performance_case_spec(case_id),
        frame_count=frame_count,
        snr_offset_db=snr_offset_db,
    )


def performance_case_config(
    case_id: int,
    *,
    frame_count: int = 1,
    snr_offset_db: float = 0.0,
    resource_blocks: int | None = None,
    allocation_resource_blocks: int | None = None,
    legacy_slot_channel: bool = False,
) -> PuschCaseConfig:
    builder = _performance_builder()
    spec = performance_case_spec(case_id)
    if allocation_resource_blocks is not None:
        if (
            type(allocation_resource_blocks) is not int
            or allocation_resource_blocks < 1
        ):
            raise ValueError("allocation_resource_blocks must be a positive integer")
        if resource_blocks is not None:
            raise ValueError(
                "resource_blocks and allocation_resource_blocks cannot be combined"
            )
        manifest = builder.build(
            spec,
            frame_count=frame_count,
            snr_offset_db=snr_offset_db,
        )
        configuration = manifest["configuration"]
        rb_start = int(configuration["pusch"]["rbStart"])
        grid_size = int(configuration["carrier"]["N_grid_size_mu"])
        if rb_start + allocation_resource_blocks > grid_size:
            raise ValueError("PUSCH allocation must fit in the carrier grid")
        configuration["pusch"]["rbSize"] = allocation_resource_blocks
        config = PuschConfigResolver().resolve(
            PuschScenarioSpec.from_semantic_manifest(manifest)
        )
    elif resource_blocks is None:
        config = builder.resolve(
            spec,
            frame_count=frame_count,
            snr_offset_db=snr_offset_db,
        )
    else:
        if type(resource_blocks) is not int or resource_blocks < 1:
            raise ValueError("resource_blocks must be a positive integer")
        manifest = builder.build(
            spec,
            frame_count=frame_count,
            snr_offset_db=snr_offset_db,
        )
        configuration = manifest["configuration"]
        configuration["carrier"]["N_grid_size_mu"] = resource_blocks
        configuration["pusch"]["rbSize"] = resource_blocks
        config = PuschConfigResolver().resolve(
            PuschScenarioSpec.from_semantic_manifest(manifest)
        )
    if legacy_slot_channel and hasattr(config.channel, "legacy_slot_channel"):
        config = replace(
            config,
            channel=replace(config.channel, legacy_slot_channel=True),
        )
    return config


def _mmimo_srs_config(
    spec: PuschPerformanceCaseSpec,
    pusch: tuple[PuschCaseConfig, ...],
) -> SrsCaseConfig:
    first = pusch[0]
    users = len(pusch)
    carrier = first.carrier
    srs_carrier = SrsCarrierConfig(
        numerology=carrier.numerology,
        grid_resource_blocks=carrier.grid_resource_blocks,
        gnb_antennas=first.channel.output_antennas,
        gnb_srs_antennas=first.channel.output_antennas,
        ue_antennas=first.channel.input_antennas,
        cell_identity=carrier.cell_identity,
        downlink_fronthaul_ports=carrier.fronthaul_downlink_ports,
        uplink_fronthaul_ports=first.cell_config_ports,
    )
    pdus = tuple(
        SrsPduConfig(
            ue_index=ue,
            rnti=ue,
            bwp_size=carrier.grid_resource_blocks,
            antenna_ports=2 if users == 1 else 1,
            symbols=1,
            repetitions=1,
            # Eight-UE scenarios reuse the four comb offsets, so schedule the
            # second four-UE group in the next symbol as LLS/MATLAB does.
            start_symbol=(12 + min(ue // 4, 1) if users > 4 else 13),
            configuration_index=63,
            sequence_id=3,
            bandwidth_index=0,
            comb_size=4,
            comb_offset=(1 + ue) % 4,
            cyclic_shift=3,
            frequency_position=2,
            frequency_shift=1,
            frequency_hopping=3,
            group_or_sequence_hopping=1,
            resource_type=0,
            periodicity=1,
            offset=0,
            digital_bf_interfaces=first.cell_config_ports,
            beam_indices=tuple(range(1, first.cell_config_ports + 1)),
            total_ue_antennas=2 if users == 1 else 1,
            resource_set_ue_antennas=3 if users == 1 else 1,
            sampled_ue_antennas=3 if users == 1 else 1,
            prg_size=2,
            estimate_buffer_index=ue,
        )
        for ue in range(users)
    )
    channels = tuple(
        SrsChannelConfig(
            snr_db=config.channel.snr_db,
            delay_seconds=config.channel.delay_seconds,
            cfo_hz=config.channel.cfo_hz,
            gain=config.channel.gain,
            rng_seed=7701,
            matrix_rng_offset=69 + 2 * ue * first.channel.input_antennas * 64,
            input_antennas=first.channel.input_antennas,
            output_antennas=64,
            # The shared mMIMO slot owns CDL application. SRS consumes that
            # same physical receive grid, so this local tag is only used when
            # the SRS plan prepares its reference spatial matrix.
            channel_type="AWGN",
        )
        for ue, config in enumerate(pusch)
    )
    return SrsCaseConfig(
        case_id=spec.case_id,
        carrier=srs_carrier,
        pdus=pdus,
        channels=channels,
        slot_index=0,
        # LLS's mode-7 Torch receiver forms prime-length SRS phases through
        # its default floating dtype. Preserve that executed performance
        # boundary without reintroducing the precision defect into GenTV.
        algorithm=SrsAlgorithmConfig(legacy_performance_prime_phase=True),
        time_domain_simulation=True,
        rng_seed=7701,
        scheduled_ue_count=users,
        compact_performance=False,
    )


def mmimo_performance_config(
    case_id: int,
    *,
    frame_count: int = 1,
    snr_offset_db: float = 0.0,
    mcs_table: int | None = None,
    mcs_index: int | None = None,
) -> PuschMmimoPerformanceConfig:
    """Resolve any donor mMIMO row, including all UE-specific PDUs and SRS."""

    spec = performance_case_spec(case_id)
    if spec.case_id not in MMIMO_PERFORMANCE_CASES:
        raise ValueError(f"PUSCH performance case {case_id} is not mMIMO mode 7")
    manifest = performance_manifest(
        case_id, frame_count=frame_count, snr_offset_db=snr_offset_db
    )
    configuration = manifest["configuration"]
    if (mcs_table is None) != (mcs_index is None):
        raise ValueError("mcs_table and mcs_index must be provided together")
    if mcs_table is not None and mcs_index is not None:
        configuration["pusch"]["mcsTable"] = int(mcs_table)
        configuration["pusch"]["mcsIndex"] = int(mcs_index)
    users = int(configuration["simulation"]["N_UE"])
    base_pusch = configuration["pusch"]
    base_channel = configuration["channel"]
    configs = []
    for ue in range(users):
        value = deepcopy(manifest)
        resolved = value["configuration"]
        resolved["pusch"] = deepcopy(base_pusch)
        resolved["pusch"].update(
            {
                "RNTI": ue,
                "portIdx": ue,
                "idxUE": ue,
            }
        )
        resolved["channel"] = deepcopy(base_channel)
        # Physical UEs traverse disjoint matrix/phase blocks while sharing the
        # donor's logical seed 7701.
        resolved["rng"] = deepcopy(configuration["rng"])
        resolved["rng"]["matrix_offset"] = (
            69 + 2 * ue * int(resolved["carrier"]["Nant_UE"]) * 64
        )
        config = PuschCaseConfig.from_semantic_manifest(value)
        if hasattr(config.channel, "fixture_rng_offset"):
            if users > 2:
                profile_suffix = {
                    "CDLA30-10": "A",
                    "CDLB100-400": "B",
                    "CDLC300-100": "C",
                }[spec.channel]
                profile = (
                    "CDL-A-customized"
                    if profile_suffix == "A"
                    else f"CDL-{profile_suffix}"
                )
                config = replace(
                    config,
                    channel=replace(
                        config.channel,
                        profile=profile,
                        xpr_db=float(CDL_PARAM[f"PCP_{profile_suffix}"][4]),
                        aod_override_degrees=(ue + 0.5) * 120.0 / users - 60.0,
                    ),
                )
            # nrSimulator initializes one independent UL and one independent
            # DL CDL realization for each UE before advancing to the next UE.
            # A live CDL-A realization consumes 23*20*4 phase draws plus
            # four randperm(20) draws for each of its 23 clusters.
            profile_suffix = {
                "CDL-A-customized": "A",
                "CDL-B": "B",
                "CDL-C": "C",
            }[config.channel.profile]
            cluster_count = len(CDL_PARAM[f"DPA_{profile_suffix}"])
            # One realization consumes four phase values and four coupling
            # permutations for each cluster/ray. initSysPar constructs both
            # UL and DL realizations before advancing to the next UE.
            cdl_draws = cluster_count * 20 * 8
            config = replace(
                config,
                channel=replace(
                    config.channel,
                    fixture_rng_offset=(
                        config.channel.fixture_rng_offset + 2 * ue * cdl_draws
                    ),
                ),
            )
        configs.append(config)
    pusch = tuple(configs)
    return PuschMmimoPerformanceConfig(
        spec=spec,
        pusch=pusch,
        srs=_mmimo_srs_config(spec, pusch),
        user_count=users,
        known_channel=bool(spec.case_id % 2),
        srs_update_slots=int(configuration["simulation"]["nSlotSrsUpdate"]),
        bfw_per_prg=bool(configuration["simulation"]["bfw"]["enable_prg_chest"]),
    )


__all__ = [
    "FULL_ORDINARY_PERFORMANCE_CASES",
    "FULL_PERFORMANCE_CASES",
    "LEVEL2_PERFORMANCE_CASES",
    "LEVEL1_MMIMO_PERFORMANCE_CASES",
    "MMIMO_PERFORMANCE_CASES",
    "RUNNABLE_MMIMO_PERFORMANCE_CASES",
    "PUSCH_PERFORMANCE_CFG",
    "PuschMmimoPerformanceConfig",
    "PuschPerformanceCaseSpec",
    "PuschPerformanceConfigBuilder",
    "performance_case_config",
    "performance_case_spec",
    "performance_manifest",
    "mmimo_performance_config",
]
