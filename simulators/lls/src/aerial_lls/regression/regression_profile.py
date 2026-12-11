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

"""MATLAB-aligned Level 0/1/2/3 regression selections for aerial_lls."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from numbers import Real

CaseSelection = str | int | tuple[int, ...]


@dataclass(frozen=True, slots=True)
class MmimoPerformanceProfile:
    snr_offset: Real = 0
    frames: int = 1
    mode: int = 7
    pusch_cases: tuple[int, ...] = ()
    pdsch_cases: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class PerformanceProfile:
    pusch: tuple[tuple[int, CaseSelection], ...] = ()
    pucch: tuple[tuple[int, int, CaseSelection], ...] = ()
    prach: tuple[tuple[int, CaseSelection], ...] = ()
    srs: tuple[tuple[str, CaseSelection], ...] = ()
    pusch_bler: tuple[tuple[int, int, tuple[float, ...]], ...] = ()
    mmimo: MmimoPerformanceProfile = field(default_factory=MmimoPerformanceProfile)


@dataclass(frozen=True, slots=True)
class CoverageProfile:
    level: int
    name: str
    target_runtime: str
    tv: dict[str, CaseSelection]
    perf: PerformanceProfile


def _values(*items: int) -> tuple[int, ...]:
    return items


def coverage_profile(test_level: Real) -> CoverageProfile:
    """Return the authored MATLAB coverage profile without runtime imports."""

    if (
        isinstance(test_level, bool)
        or not isinstance(test_level, Real)
        or not math.isfinite(float(test_level))
        or int(test_level) != test_level
        or int(test_level) not in (0, 1, 2, 3)
    ):
        raise ValueError("test_level must be the integer 0, 1, 2, or 3")
    level = int(test_level)
    if level in (0, 1):
        case_set = "full" if level == 0 else "compact"
        return CoverageProfile(
            level=level,
            name="full coverage",
            target_runtime="100% (baseline)",
            tv={
                "ssb": case_set,
                "pdcch": case_set,
                "pdsch": case_set,
                "csirs": case_set,
                "prach": case_set,
                "pucch": case_set,
                "pusch": case_set,
                "srs": case_set,
                "bfw": case_set,
                "dlmix": case_set,
                "ulmix": case_set,
            },
            perf=PerformanceProfile(
                pusch=tuple((mode, case_set) for mode in (0, 1, 2, 3, 8, 9, 10, 11, 12))
                + ((0, 7992),),
                pucch=tuple(
                    (mode, algorithm, case_set)
                    for mode, algorithm in (
                        (0, 1),
                        (0, 2),
                        (0, 3),
                        (0, 6),
                        (0, 7),
                        (0, 8),
                        (1, 1),
                        (1, 2),
                        (1, 3),
                        (2, 1),
                        (2, 3),
                        (2, 4),
                        (3, 4),
                    )
                ),
                prach=((1, case_set), (0, case_set)),
                srs=(("AWGN", case_set),),
                pusch_bler=(
                    (7950, 11, (-0.2, 0.0, 0.2)),
                    (7977, 11, (-0.25, 0.0, 0.25)),
                    (7985, 12, (-2.0, 0.0, 2.0)),
                    (7990, 12, (-1.0, 2.0, 5.0)),
                ),
                mmimo=MmimoPerformanceProfile(
                    pusch_cases=(7702, 7704, 7718, 7720),
                    pdsch_cases=(3702, 3704, 3718, 3720),
                ),
            ),
        )
    if level == 2:
        return CoverageProfile(
            level=2,
            name="representative daily coverage",
            target_runtime="8-12% of Level 1",
            tv={
                "ssb": _values(1001, 1012, 1101, 1202, 1222, 1801, 1901),
                "pdcch": _values(
                    2001, 2019, 2037, 2101, 2112, 2201, 2219, 2227, 2801, 2901
                ),
                "pdsch": _values(
                    3201,
                    3218,
                    3245,
                    3269,
                    3271,
                    3304,
                    3307,
                    3330,
                    3344,
                    3350,
                    3362,
                    3401,
                    3423,
                    3501,
                    3524,
                    3801,
                    3901,
                    3910,
                    3937,
                    3964,
                    3999,
                    3001,
                    3046,
                    3081,
                    3126,
                    3154,
                    3850,
                    3859,
                    3869,
                    3892,
                    3900,
                ),
                "csirs": _values(
                    4001, 4019, 4037, 4055, 4066, 4101, 4201, 4222, 4801, 4901
                ),
                "prach": _values(
                    5001, 5018, 5025, 5101, 5112, 5201, 5222, 5801, 5901, 5914
                ),
                "pucch": _values(
                    6001,
                    6023,
                    6046,
                    6047,
                    6061,
                    6101,
                    6128,
                    6155,
                    6156,
                    6173,
                    6175,
                    6192,
                    6194,
                    6201,
                    6218,
                    6235,
                    6239,
                    6257,
                    6263,
                    6255,
                    6275,
                    6298,
                    6301,
                    6328,
                    6364,
                    6365,
                    6375,
                    6399,
                    6501,
                    6546,
                    6584,
                    6585,
                    6605,
                    6606,
                    6635,
                    6636,
                    6655,
                    6700,
                    6715,
                    6716,
                    6743,
                    6801,
                ),
                "pusch": _values(
                    7201,
                    7220,
                    7233,
                    7251,
                    7258,
                    7273,
                    7293,
                    7295,
                    7297,
                    7301,
                    7315,
                    7324,
                    7329,
                    7332,
                    7341,
                    7346,
                    7354,
                    7358,
                    7365,
                    7373,
                    7374,
                    7401,
                    7420,
                    7427,
                    7433,
                    7445,
                    7476,
                    7486,
                    7491,
                    7501,
                    7528,
                    7555,
                    7587,
                    7599,
                    7601,
                    7614,
                    7623,
                    7625,
                    7702,
                    7713,
                    7800,
                    7816,
                    7851,
                    7868,
                    7891,
                    7898,
                    7901,
                    7910,
                    7950,
                    7964,
                    7018,
                    7040,
                    7087,
                    7123,
                    7155,
                ),
                "srs": _values(
                    8001,
                    8027,
                    8047,
                    8051,
                    8088,
                    8101,
                    8164,
                    8201,
                    8227,
                    8301,
                    8401,
                    8424,
                    8501,
                    8524,
                    8536,
                    8555,
                    8558,
                    8567,
                    8801,
                ),
                "bfw": _values(
                    9000,
                    9018,
                    9037,
                    9054,
                    9100,
                    9119,
                    9220,
                    9231,
                    9234,
                    9279,
                    9290,
                    9306,
                    9342,
                    9373,
                    9375,
                    9427,
                    9430,
                    9467,
                    9469,
                    9512,
                    9800,
                    9820,
                ),
                "dlmix": _values(
                    101,
                    110,
                    120,
                    130,
                    140,
                    150,
                    161,
                    176,
                    186,
                    190,
                    204,
                    280,
                    300,
                    320,
                    340,
                    360,
                    380,
                    400,
                    420,
                    440,
                    460,
                    480,
                ),
                "ulmix": _values(
                    504,
                    515,
                    530,
                    539,
                    553,
                    590,
                    609,
                    618,
                    627,
                    653,
                    703,
                    733,
                    743,
                    764,
                    803,
                    823,
                    834,
                    843,
                    21203,
                    21363,
                    21523,
                    21641,
                    21642,
                    21653,
                    21673,
                    21733,
                    21734,
                    21735,
                    21743,
                    21753,
                    21763,
                    21833,
                    21843,
                ),
            },
            perf=PerformanceProfile(
                pusch=(
                    (0, (7001, 7016)),
                    (1, 7051),
                    (2, 7055),
                    (3, 7101),
                    (8, (7801, 7821)),
                    (9, 7901),
                    (10, (7911, 7912, 7915, 7916)),
                    (11, (7950, 7978)),
                    (12, 7984),
                    (0, 7992),
                ),
                pucch=(
                    (0, 1, 6001),
                    (0, 2, 6001),
                    (0, 3, 6001),
                    (0, 6, 6013),
                    (0, 7, 6013),
                    (0, 8, 6013),
                    (1, 1, 6101),
                    (1, 2, 6101),
                    (1, 3, 6107),
                    (2, 1, 6201),
                    (2, 3, 6201),
                    (2, 4, 6211),
                    (3, 4, 6301),
                ),
                prach=((1, (5001, 5017)), (0, (5001, 5017))),
                srs=(("AWGN", (8001, 8009, 8018, 8101, 8109, 8118, 8201, 8209, 8218)),),
                mmimo=MmimoPerformanceProfile(pusch_cases=(7702, 7704, 7718, 7720)),
            ),
        )
    return CoverageProfile(
        level=3,
        name="representative smoke coverage",
        target_runtime="0.8-1.5% of Level 1",
        tv={
            "ssb": 1001,
            "pdcch": 2001,
            "pdsch": (3201, 3910, 3869),
            "csirs": 4001,
            "prach": 5001,
            "pucch": (6001, 6101, 6201, 6301),
            "pusch": (7201, 7293, 7324, 7501, 7868),
            "srs": (8001, 8501),
            "bfw": (9000, 9469),
            "dlmix": (101, 190),
            "ulmix": (504, 703),
        },
        perf=PerformanceProfile(
            pusch=((0, 7001), (10, 7912), (0, 7992)),
            pucch=((2, 4, 6211),),
            prach=((1, 5001), (0, 5001)),
            srs=(("AWGN", 8001),),
        ),
    )


# Preserve the established LLS spelling for programmatic callers while the
# snake-case name remains the internal aerial_lls convention.
coverageProfile = coverage_profile


__all__ = [
    "CaseSelection",
    "CoverageProfile",
    "MmimoPerformanceProfile",
    "PerformanceProfile",
    "coverageProfile",
    "coverage_profile",
]
