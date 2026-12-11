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

"""Human-readable CSI-RS CFG table and ordered configuration.

This follows ``testCompGenTV_csirs.m``: the authored CFG appears first,
followed by the channel configuration and case-specific customization.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Sequence

from aerial_lls.csirs.configuration_tables import getCsirsConfig
from aerial_lls.interop.matlab.structure import struct, to_plain
from aerial_lls.sim.configuration.initSysPar import initSysPar
from aerial_lls.sim.configuration.syspar_yaml_view import syspar_yaml_view

# fmt: off
CFG = (
    # TC#  CSI Row CDM Density RB0  nRB  sym0  sym1   nID TxPwr  slotIdx FreqDomain
    # sweep Row and Density
    [4001, 1, 1, 0, 3, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],
    [4002, 1, 2, 0, 0, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],
    [4003, 1, 2, 0, 1, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],
    [4004, 1, 2, 0, 2, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],
    [4005, 1, 3, 1, 0, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],
    [4006, 1, 3, 1, 1, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],
    [4007, 1, 3, 1, 2, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],
    [4008, 1, 4, 1, 2, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],
    [4009, 1, 5, 1, 2, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],
    [4010, 1, 6, 1, 2, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],
    [4011, 1, 7, 1, 2, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],
    [4012, 1, 8, 2, 2, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],
    [4013, 1, 9, 1, 2, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],
    [4014, 1, 10, 2, 2, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],
    [4015, 1, 11, 1, 0, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],
    [4016, 1, 11, 1, 1, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],
    [4017, 1, 11, 1, 2, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],
    [4018, 1, 12, 2, 0, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],
    [4019, 1, 12, 2, 1, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],
    [4020, 1, 12, 2, 2, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],
    [4021, 1, 13, 1, 0, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],
    [4022, 1, 13, 1, 1, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],
    [4023, 1, 13, 1, 2, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],
    [4024, 1, 14, 2, 0, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],
    [4025, 1, 14, 2, 1, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],
    [4026, 1, 14, 2, 2, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],
    [4027, 1, 15, 3, 0, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],
    [4028, 1, 15, 3, 1, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],
    [4029, 1, 15, 3, 2, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],
    [4030, 1, 16, 1, 0, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],
    [4031, 1, 16, 1, 1, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],
    [4032, 1, 16, 1, 2, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],
    [4033, 1, 17, 2, 0, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],
    [4034, 1, 17, 2, 1, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],
    [4035, 1, 17, 2, 2, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],
    [4036, 1, 18, 3, 0, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],
    [4037, 1, 18, 3, 1, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],
    [4038, 1, 18, 3, 2, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],
    # TC#  CSI Row CDM Density RB0  nRB  sym0  sym1   nID TxPwr  slotIdx FreqDomain
    [4039, 1, 4, 1, 2, 100, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],  # RB0
    [4040, 1, 4, 1, 2, 0, 273, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],  # nRB
    [4041, 1, 4, 1, 2, 0, 4, 13, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],  # sym0
    [4042, 1, 13, 1, 2, 0, 4, 0, 12, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],  # sym1
    [4043, 1, 4, 1, 2, 0, 4, 0, 8, 41, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],  # nID
    [4044, 1, 4, 1, 2, 0, 4, 0, 8, 0, -3, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],  # PwCtrl
    # TC#  CSI Row CDM Density RB0  nRB  sym0  sym1   nID TxPwr  slotIdx FreqDomain
    [4045, 1, 1, 0, 3, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 0]]],  # FreqDomain
    [4046, 1, 2, 0, 0, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0]]],  # FreqDomain
    [4047, 1, 3, 1, 0, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 0, 0, 0]]],  # FreqDomain
    [4048, 1, 4, 1, 2, 0, 4, 0, 8, 0, 0, 0, [[1, 0, 0]]],  # FreqDomain
    [4049, 1, 6, 1, 2, 0, 4, 0, 8, 0, 0, 0, [[1, 0, 1, 0, 1, 1]]],  # FreqDomain
    [4050, 1, 18, 3, 1, 0, 4, 0, 8, 0, 0, 0, [[0, 1, 1, 1, 0, 1]]],  # FreqDomain
    [4051, 1, 4, 1, 2, 0, 4, 0, 8, 0, 0, 3, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],  # slotIdx
    [4052, 1, 4, 1, 2, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],  # batching, different location
    [4053, 1, 4, 1, 2, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],  # batching, different row number
    [4054, 1, 4, 1, 2, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],  # batching, different number of ports
    [4055, 1, 4, 1, 2, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],  # mu=0, gridSize = 106
    [4056, 0, 1, 0, 3, 0, 52, 5, 8, 41, 0, 0, [[0, 1, 0, 0]]],  # TRS
    [4057, 1, 1, 0, 3, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],  # precoding
    [4058, 1, 4, 1, 2, 0, 4, 0, 8, 0, -3, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],  # modComp
    [4059, 1, 4, 1, 2, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],  # batching, 16 CSIRS
    [4060, 1, 4, 1, 2, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],  # batching, 32 CSIRS
    [4061, 1, 4, 1, 2, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],  # 4-BWP
    [4062, 1, 1, 0, 3, 0, 4, 0, 8, 0, 0, 0, [[0, 0, 0, 1]]],  # NZP + ZP
    [4063, 1, 18, 3, 2, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],  # 32 ports with CSIRS compression
    [4064, 1, 18, 3, 2, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],  # 4063 with modComp
    [4065, 1, 16, 1, 2, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],  # 32 ports with CSIRS compression to 2 ports
    [4066, 1, 17, 2, 2, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],  # 32 ports with CSIRS compression to 4 ports
    # TC#  CSI Row CDM Density RB0  nRB  sym0  sym1   nID PwCtrl slotIdx FreqDomain
    [4101, 1, 1, 0, 3, 0, 273, 0, 8, 41, -3, 0, [[1, 0, 0, 0]]],
    [4102, 1, 4, 1, 2, 0, 273, 13, 8, 41, 3, 1, [[0, 1, 0]]],
    [4103, 1, 8, 2, 2, 0, 273, 12, 8, 0, 6, 10, [[0, 0, 1, 0, 1, 0]]],
    # different BW
    # mu = 0
    # TC#  CSI Row CDM Density RB0  nRB  sym0  sym1   nID PwCtrl slotIdx FreqDomain
    [4201, 1, 1, 0, 3, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],  # 5 MHz
    [4202, 1, 1, 0, 3, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],  # 10 MHz
    [4203, 1, 1, 0, 3, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],  # 15 MHz
    [4204, 1, 1, 0, 3, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],  # 20 MHz
    [4205, 1, 1, 0, 3, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],  # 25 MHz
    [4206, 1, 1, 0, 3, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],  # 30 MHz
    [4207, 1, 1, 0, 3, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],  # 40 MHz
    [4208, 1, 1, 0, 3, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],  # 50 MHz
    [4209, 1, 1, 0, 3, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],  # 60 MHz
    [4210, 1, 1, 0, 3, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],  # 70 MHz
    [4211, 1, 1, 0, 3, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],  # 80 MHz
    [4212, 1, 1, 0, 3, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],  # 90 MHz
    [4213, 1, 1, 0, 3, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],  # 100 MHz
    # mu = 0
    [4214, 1, 1, 0, 3, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],  # 5 MHz
    [4215, 1, 1, 0, 3, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],  # 10 MHz
    [4216, 1, 1, 0, 3, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],  # 15 MHz
    [4217, 1, 1, 0, 3, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],  # 20 MHz
    [4218, 1, 1, 0, 3, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],  # 25 MHz
    [4219, 1, 1, 0, 3, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],  # 30 MHz
    [4220, 1, 1, 0, 3, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],  # 40 MHz
    [4221, 1, 1, 0, 3, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],  # 50 MHz
    # additional BW test cases
    [4222, 1, 1, 0, 3, 0, 4, 0, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],  # 40 MHz
    # perf test
    # TC#  CSI Row CDM Density RB0  nRB  sym0  sym1   nID PwCtrl slotIdx FreqDomain
    [4801, 1, 4, 1, 2, 0, 273, 5, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],  # F08
    [4802, 0, 1, 0, 3, 0, 273, 5, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],  # F09 TRS
    [4803, 1, 16, 1, 2, 0, 273, 9, 12, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],  # F14
    # 4T4R FDD
    [4804, 1, 4, 1, 2, 0, 106, 5, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],  # F08
    # F14 20 MHz
    [4805, 1, 16, 1, 2, 0, 51, 9, 12, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],
    # F08 20 MHz
    [4806, 1, 4, 1, 2, 0, 51, 5, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],
    # F09, 20 MHz, 16 ports
    [4807, 1, 11, 1, 2, 0, 51, 5, 6, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],  # F14
    # request TCs
    [4901, 0, 1, 0, 3, 0, 52, 6, 8, 41, 0, 0, [[0, 1, 0, 0]]],  # 4056
    [4902, 0, 1, 0, 3, 0, 273, 6, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],  # 4802
    [4903, 1, 4, 1, 2, 0, 273, 13, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],  # 4040
    [4904, 1, 4, 1, 2, 0, 273, 13, 8, 0, 0, 0, [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]],  # 4801
    [4905, 1, 5, 1, 2, 0, 273, 10, 8, 0, 0, 0, [[1, 0, 1, 0, 1, 1]]],  # 3907 w/ NZP
)
# fmt: on


CFG_FIELD_NAMES = (
    "caseNum",
    "CSIType",
    "Row",
    "CDMType",
    "FreqDensity",
    "StartRB",
    "NrOfRBs",
    "SymbL0",
    "SymbL1",
    "ScrambId",
    "TxPwr",
    "slotIdx",
    "FreqDomain",
)


@dataclass(frozen=True, slots=True)
class CsirsCfgRow:
    caseNum: int
    CSIType: int
    Row: int
    CDMType: int
    FreqDensity: int
    StartRB: int
    NrOfRBs: int
    SymbL0: int
    SymbL1: int
    ScrambId: int
    TxPwr: int
    slotIdx: int
    FreqDomain: tuple[int, ...]

    @classmethod
    def from_sequence(cls, values: Sequence[Any]) -> "CsirsCfgRow":
        if len(values) != len(CFG_FIELD_NAMES):
            raise ValueError(
                f"CSI-RS row has {len(values)} fields; expected {len(CFG_FIELD_NAMES)}"
            )
        domain = values[12][0]
        return cls(*(int(value) for value in values[:12]), tuple(map(int, domain)))

    def as_mapping(self) -> dict[str, Any]:
        values: tuple[Any, ...] = (
            *(int(getattr(self, name)) for name in CFG_FIELD_NAMES[:12]),
            list(self.FreqDomain),
        )
        return dict(zip(CFG_FIELD_NAMES, values, strict=True))

    def as_sequence(self) -> tuple[Any, ...]:
        return tuple(self.as_mapping().values())


@lru_cache(maxsize=1)
def _rows() -> tuple[tuple[CsirsCfgRow, ...], dict[int, CsirsCfgRow]]:
    ordered = tuple(CsirsCfgRow.from_sequence(row) for row in CFG)
    indexed = {row.caseNum: row for row in ordered}
    if len(indexed) != len(ordered):
        raise ValueError("CSI-RS CFG contains duplicate case numbers")
    return ordered, indexed


def config_case_ids() -> tuple[int, ...]:
    return tuple(row.caseNum for row in _rows()[0])


def config_row(case_id: int) -> CsirsCfgRow:
    try:
        return _rows()[1][int(case_id)]
    except KeyError as error:
        raise ValueError(f"CSI-RS case {case_id} is not defined") from error


# Bandwidth sweep; StartRB remains relative to CRB0, not to the BWP.
_CSIRS_CATALOG_GRID_WIDTHS = (
    (4201, 11, None),
    (4202, 24, None),
    (4203, 38, None),
    (4204, 51, None),
    (4205, 65, None),
    (4206, 78, None),
    (4207, 106, None),
    (4208, 133, None),
    (4209, 162, None),
    (4210, 189, None),
    (4211, 217, None),
    (4212, 245, None),
    (4213, 273, None),
    (4214, 25, 0),
    (4215, 52, 0),
    (4216, 79, 0),
    (4217, 106, 0),
    (4218, 133, 0),
    (4219, 160, 0),
    (4220, 216, 0),
    (4221, 270, 0),
    (4222, 100, None),
)


def _apply_csirs_grid_and_demo_cases(row, system, pdu) -> None:
    """Apply authored CSI-RS bandwidths and demo multi-resource settings."""
    for authored_case, width, numerology in _CSIRS_CATALOG_GRID_WIDTHS:
        if row.caseNum == authored_case:
            if numerology is not None:
                system.carrier.mu = numerology
            system.carrier.N_grid_size_mu = width
            pdu.BWPSize = system.carrier.N_grid_size_mu
            return
    if row.caseNum == 4804:
        system.carrier.N_grid_size_mu = 106
        system.carrier.duplex = 0
        system.prach[0].configurationIndex = 198
        system.testAlloc.prach = 0
    elif row.caseNum == 4901:
        system.carrier.Nant_gNB = 2
        other = deepcopy(pdu)
        other.SymbL0 = 10
        system.csirs.append(other)
        system.testAlloc.csirs = 2
    elif row.caseNum == 4902:
        other = deepcopy(pdu)
        other.SymbL0 = 10
        system.csirs.append(other)
        system.testAlloc.csirs = 2


def _apply_csirs_radio_cases(row, system, pdu) -> None:
    """Apply CSI-RS numerology, precoding, resource counts and fronthaul mode."""
    if row.caseNum == 4055:
        system.carrier.mu = 0
        system.carrier.N_grid_size_mu = 106
    elif row.caseNum == 4056:
        system.carrier.Nant_gNB = 2
        other = deepcopy(pdu)
        other.SymbL0 = 9
        system.csirs.append(other)
        system.testAlloc.csirs = 2
    elif row.caseNum == 4057:
        pdu.prcdBf = 4
        system.carrier.Nant_gNB = 4
    elif row.caseNum == 4058:
        system.SimCtrl.genTV.fhMsgMode = 2
    elif row.caseNum == 4059:
        system.csirs = [deepcopy(pdu) for _ in range(16)]
        for index, other in enumerate(system.csirs):
            other.StartRB = 8 * index
        system.testAlloc.csirs = 16
    elif row.caseNum == 4060:
        system.csirs = [deepcopy(pdu) for _ in range(32)]
        for index, other in enumerate(system.csirs):
            other.StartRB = 8 * index
        system.testAlloc.csirs = 32


def _apply_csirs_resource_catalog_cases(row, pdu, system) -> None:
    """Apply authored resource batching and channel-specific CSI-RS settings."""
    if row.caseNum == 4052:
        other = deepcopy(pdu)
        other.StartRB = 100
        system.csirs.append(other)
        system.testAlloc.csirs = 2
    elif row.caseNum == 4053:
        other = deepcopy(pdu)
        other.Row = 5
        other.CDMType = 1
        other.FreqDensity = 2
        other.StartRB = 40
        other.NrOfRBs = 8
        other.SymbL0 = 4
        other.SymbL1 = 8
        other.ScrambId = 41
        other.powerControlOffset = 8
        other.FreqDomain = [1] * 12
        system.csirs.append(other)
        system.testAlloc.csirs = 2
    elif row.caseNum == 4054:
        other = deepcopy(pdu)
        other.Row = 1
        other.CDMType = 0
        other.FreqDensity = 3
        other.StartRB = 0
        other.NrOfRBs = 273
        other.SymbL0 = 13
        other.SymbL1 = 8
        other.ScrambId = 41
        other.powerControlOffset = 8
        other.FreqDomain = [1, 0, 0, 0]
        system.csirs.append(other)
        system.testAlloc.csirs = 2


def _configure_csirs_beam_interfaces(system) -> None:
    """Resolve each CSI-RS digital beam interface count and beam indices."""
    for configured in system.csirs:
        if configured.prcdBf == 0:
            interfaces = system.carrier.Nant_gNB
        elif configured.prcdBf in {1, 2, 5, 6}:
            interfaces = 2
        elif configured.prcdBf in {3, 4, 7, 8, 9, 10, 11, 12}:
            interfaces = 4
        else:
            raise ValueError("prcdBf is not supported")
        configured.digBFInterfaces = interfaces
        beams = list(range(1, interfaces + 1))
        configured.beamIdx = beams[0] if interfaces == 1 else beams


def _apply_csirs_bwp_cases(row, system, pdu) -> None:
    """Apply four-BWP allocation and zero-power resources."""
    if row.caseNum == 4061:
        system.csirs = [deepcopy(pdu) for _ in range(4)]
        for index, other in enumerate(system.csirs):
            other.BWPSize = 68
            other.BWPStart = 68 * index
            other.StartRB = 68 * index + (index + 1) * 4
        system.testAlloc.csirs = 4
    elif row.caseNum == 4062:
        other = deepcopy(pdu)
        other.CSIType = 2
        other.FreqDomain = [0, 0, 1, 0]
        system.csirs.append(other)
        system.testAlloc.csirs = 2


def _apply_csirs_compression(row, system):
    """Resolve compression dimensions only for a compression customization."""
    ports, cdms = getCsirsConfig()
    system.SimCtrl.nPort_enable_csirs_compression = ports[row.Row - 1]
    system.carrier.Nant_gNB = cdms[row.Row - 1]
    if row.caseNum == 4064:
        system.SimCtrl.genTV.fhMsgMode = 2


def _apply_csirs_catalog_customization(row, system):
    """Apply the first matching authored resource, radio, compression or grid case."""
    pdu = system.csirs[0]
    if row.caseNum in {4052, 4053, 4054}:
        _apply_csirs_resource_catalog_cases(row, pdu, system)
    elif row.caseNum in range(4055, 4061):
        _apply_csirs_radio_cases(row, system, pdu)
    elif row.caseNum in {4061, 4062}:
        _apply_csirs_bwp_cases(row, system, pdu)
    elif row.caseNum in range(4021, 4039) or row.caseNum in {
        4042,
        4050,
        4803,
        4063,
        4064,
        4065,
        4066,
    }:
        _apply_csirs_compression(row, system)
    else:
        _apply_csirs_grid_and_demo_cases(row, system, pdu)


def build_system(
    case_id: int,
    *,
    gen_tv: bool = True,
    rel_num: int = 10000,
    full_or_compact: bool = True,
) -> Any:
    """Resolve every authored CSI-RS branch in real time."""

    row = config_row(case_id)
    system = initSysPar(
        struct(
            dl=1,
            ul=0,
            ssb=0,
            pdcch=0,
            pdsch=0,
            csirs=1,
            prach=0,
            pucch=0,
            pusch=0,
            srs=0,
            bfw=0,
        ),
        rng_seed=row.caseNum,
        rng_generator="threefry",
    )
    system.SimCtrl.relNum = int(rel_num)
    system.SimCtrl.N_frame = 1
    if gen_tv:
        system.SimCtrl.genTV.enable = 1
        # MATLAB leaves the UE TV disabled for these six CSI-RS cases even
        # when its full selector enables UE receive processing.
        system.SimCtrl.genTV.enableUE = int(
            row.caseNum
            not in (
                4056,
                4057,
                4062,
                4802,
                4901,
                4902,
            )
        )
        system.SimCtrl.genTV.genYamlCfg = 0
        system.SimCtrl.genTV.TVname = f"TVnr_{row.caseNum:04d}"
        system.SimCtrl.N_slot_run = row.slotIdx + 1
        system.SimCtrl.genTV.slotIdx = row.slotIdx
    pdu = system.csirs[0]
    for name in CFG_FIELD_NAMES[1:10]:
        setattr(pdu, name, int(getattr(row, name)))
    pdu.powerControlOffsetSS = row.TxPwr / 3 + 1
    pdu.FreqDomain = list(row.FreqDomain)
    row_to_port, _ = getCsirsConfig()
    n_port = row_to_port[pdu.Row - 1]
    system.carrier.Nant_gNB = n_port

    # Case-specific customization follows testCompGenTV_csirs.m in case order.
    # Batching cases: duplicate resources at different locations/configurations.
    _apply_csirs_catalog_customization(row, system)

    _configure_csirs_beam_interfaces(system)
    if full_or_compact or row.caseNum not in (
        4056,
        4057,
        4062,
        4802,
        4901,
        4902,
    ):
        system.SimCtrl.enableUeRx = 1
    system.SimCtrl.oranComp.Nre_max = system.carrier.N_grid_size_mu * 12
    if row.caseNum == 4057:
        system.SimCtrl.alg.enablePrcdBf = 1
    return system


def config_manifest(case_id: int, *, full_or_compact: bool = True) -> dict[str, Any]:
    system = build_system(case_id, full_or_compact=full_or_compact)
    return {
        "configuration": to_plain(syspar_yaml_view(system)),
        "case_table_row": config_row(case_id).as_mapping(),
        "rng": {
            "family": "threefry",
            "seed": int(case_id),
            "configuration_offset": int(system.SimCtrl.matlabRngStream.offset),
        },
    }


def compliance_bypassed(case_id: int) -> bool:
    case_id = int(case_id)
    return (
        case_id == 4057
        or 4021 <= case_id <= 4038
        or case_id in (4042, 4050, 4803, 4063, 4064, 4065, 4066)
    )


def detection_bypassed(case_id: int) -> bool:
    return int(case_id) == 4057


__all__ = [
    "CFG",
    "CFG_FIELD_NAMES",
    "CsirsCfgRow",
    "build_system",
    "compliance_bypassed",
    "config_case_ids",
    "config_manifest",
    "config_row",
    "detection_bypassed",
]
