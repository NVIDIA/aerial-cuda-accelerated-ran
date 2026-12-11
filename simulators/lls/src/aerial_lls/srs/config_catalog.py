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

"""Human-readable SRS CFG table and ordered configuration.

This follows ``testCompGenTV_srs.m``: the authored CFG appears first,
followed by the channel configuration and case-specific customization.
"""

from __future__ import annotations

import json as json
import math
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from typing import Any, Sequence

from aerial_lls.case_policy import (
    ArtifactCompatibilityProfile,
    SrsExecutionCompatibilityPolicy,
    resolve_srs_policies,
)
from aerial_lls.package_data import resource_path as resource_path

CFG_FIELD_NAMES = (
    "case_id",
    "rnti",
    "antenna_ports",
    "symbols",
    "repetitions",
    "start_symbol",
    "configuration_index",
    "sequence_id",
    "bandwidth_index",
    "comb_size",
    "comb_offset",
    "cyclic_shift",
    "frequency_position",
    "frequency_shift",
    "frequency_hopping",
    "group_or_sequence_hopping",
    "resource_type",
    "periodicity",
    "offset",
    "slot_index",
)


# fmt: off
CFG = [
    # TC# rnti Nap nSym Nrep sym0 cfgIdx seqId bwIdx cmbSz cmbOffset cs fPos fShift frqH grpH resType Tsrs Toffset idxSlot
    [8001, 1, 1, 1, 1, 9, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # base TC
    [8002, 10, 1, 1, 1, 9, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # rnti
    [8003, 1, 2, 1, 1, 9, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # Nap = 2
    [8004, 1, 4, 1, 1, 9, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # Nap = 4
    [8005, 1, 2, 2, 1, 9, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # nSym = 2
    [8006, 1, 2, 4, 1, 9, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # nSym = 4
    [8007, 1, 2, 4, 2, 9, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # Nrep = 2
    [8008, 1, 2, 4, 4, 9, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # Nrep = 4
    [8009, 1, 2, 2, 2, 10, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # sym0
    [8010, 1, 2, 4, 2, 9, 63, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # cfgIdx
    [8011, 1, 2, 4, 2, 9, 3, 29, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # seqId
    [8012, 1, 2, 4, 2, 9, 3, 0, 1, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # bwIdx = 1
    [8013, 1, 2, 4, 2, 9, 3, 0, 2, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # bwIdx = 2
    [8014, 1, 2, 4, 2, 9, 3, 0, 3, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # bwIdx = 3
    [8015, 1, 2, 4, 2, 9, 3, 0, 2, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # cmbSize
    [8016, 1, 2, 4, 2, 9, 3, 0, 2, 2, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # cmbOffset
    [8017, 1, 2, 4, 2, 9, 3, 0, 2, 2, 1, 7, 0, 0, 0, 0, 0, 1, 0, 0],  # cyclic shift
    [8018, 1, 2, 4, 2, 9, 3, 0, 2, 2, 1, 7, 20, 0, 0, 0, 0, 1, 0, 0],  # freqPosition
    [8019, 1, 2, 4, 2, 9, 3, 0, 2, 2, 1, 7, 20, 15, 0, 0, 0, 1, 0, 0],  # freqShift
    [8020, 1, 2, 4, 2, 9, 3, 0, 2, 2, 1, 7, 20, 15, 1, 0, 0, 1, 0, 0],  # freqHopping = 1
    [8021, 1, 2, 4, 2, 9, 3, 0, 2, 2, 1, 7, 20, 15, 2, 0, 0, 1, 0, 0],  # freqHopping = 2
    [8022, 1, 2, 4, 2, 9, 3, 0, 2, 2, 1, 7, 20, 15, 3, 0, 0, 1, 0, 0],  # freqHopping = 3
    [8023, 1, 2, 4, 2, 9, 3, 0, 2, 2, 1, 7, 20, 15, 0, 1, 0, 1, 0, 0],  # grpSeqHopping = 1
    [8024, 1, 2, 4, 2, 9, 3, 0, 2, 2, 1, 7, 20, 15, 0, 2, 0, 1, 0, 0],  # grpSeqHopping = 2
    [8025, 1, 2, 4, 2, 9, 3, 0, 2, 2, 1, 7, 20, 15, 0, 1, 1, 20, 5, 0],  # resourceType, Tsrs, Toffset, even frame (0-based)
    [8026, 1, 2, 4, 2, 9, 3, 0, 2, 2, 1, 7, 20, 15, 0, 1, 0, 1, 0, 3],  # idxSlot
    [8027, 1, 1, 1, 1, 9, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 2 SRS allocations
    [8028, 1, 2, 4, 2, 9, 63, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 4 combs 4 users, wideband
    [8029, 1, 2, 4, 2, 9, 63, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 4 combs 4 users, different constants, wideband
    [8030, 1, 1, 1, 1, 9, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 5 users frequency multiplexed
    [8031, 1, 2, 4, 2, 9, 3, 0, 2, 2, 1, 7, 20, 0, 0, 0, 0, 1, 0, 0],  # 5 users frequency multiplexed, hopping
    [8032, 1, 2, 1, 1, 9, 63, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 4 users wideband. Time multiplexed.
    [8033, 1, 2, 1, 1, 9, 63, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 16 users wideband. Time and comb multiplexed.
    [8034, 0, 2, 4, 2, 9, 3, 0, 2, 2, 1, 7, 20, 15, 0, 1, 1, 20, 5, 0],  # resourceType, Tsrs, Toffset, odd frame (0-based)
    [8035, 1, 4, 1, 1, 13, 63, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 16 users wideband. Time and comb multiplexed. USAGE_BEAM_MGMT
    [8036, 1, 4, 1, 1, 13, 63, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 16 users wideband. Time and comb multiplexed. Usage = 0
    [8037, 1, 4, 1, 1, 9, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # Nap = 4, 1 PRB per PRBG
    [8038, 1, 2, 4, 4, 9, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # Nrep = 4, 1 PRB per PRBG
    [8039, 1, 2, 4, 2, 9, 3, 0, 2, 2, 1, 7, 20, 15, 3, 0, 0, 1, 0, 0],  # freqHopping = 3, 1 PRB per PRBG
    [8040, 1, 2, 4, 2, 9, 3, 0, 2, 2, 1, 7, 20, 15, 0, 2, 0, 1, 0, 0],  # grpSeqHopping = 2, 1 PRB per PRBG
    [8041, 1, 4, 1, 1, 9, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # Nap = 4, 4 PRBs per PRBG
    [8042, 1, 2, 4, 4, 9, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # Nrep = 4, 4 PRBs per PRBG
    [8043, 1, 2, 4, 2, 9, 3, 0, 2, 2, 1, 7, 20, 15, 3, 0, 0, 1, 0, 0],  # freqHopping = 3, 4 PRBs per PRBG
    [8044, 1, 2, 4, 2, 9, 3, 0, 2, 2, 1, 7, 20, 15, 0, 2, 0, 1, 0, 0],  # grpSeqHopping = 2, 4 PRBs per PRBG
    [8045, 1, 2, 1, 1, 9, 63, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 4 users wideband. Time multiplexed. Heterogeneous PRG size
    [8046, 30, 4, 1, 1, 9, 63, 1, 0, 4, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # TC8512 + SRS PRG size = 16
    [8047, 1, 4, 1, 1, 9, 63, 1, 0, 4, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 4 ant, 4 AP, BFP9 high input amplitude
    # Multiple parameters
    # TC# rnti Nap nSym Nrep sym0 cfgIdx seqId bwIdx cmbSz cmbOffset cs fPos fShift frqH grpH resType Tsrs Toffset idxSlot
    [8051, 17, 1, 1, 1, 13, 1, 3, 3, 2, 0, 1, 3, 1, 2, 0, 0, 1, 0, 3],
    [8052, 11, 2, 4, 2, 9, 63, 1, 1, 2, 1, 2, 1, 3, 0, 2, 0, 1, 0, 1],
    [8053, 13, 4, 2, 1, 12, 63, 2, 2, 4, 2, 7, 2, 2, 1, 1, 0, 1, 0, 0],
    [8054, 17, 1, 1, 1, 13, 1, 3, 3, 2, 1, 1, 3, 1, 2, 0, 2, 20, 7, 0],  # USAGE_NON_CODEBOOK
    [8055, 13, 4, 4, 1, 9, 13, 3, 2, 4, 2, 7, 2, 6, 1, 1, 0, 1, 0, 0],  # USAGE_NON_CODEBOOK
    [8056, 13, 4, 4, 1, 9, 13, 2, 3, 4, 3, 2, 7, 5, 3, 2, 0, 1, 0, 0],  # USAGE_NON_CODEBOOK
    [8057, 13, 4, 4, 1, 9, 13, 0, 3, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # USAGE_NON_CODEBOOK
    [8058, 1, 1, 1, 1, 9, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 2 UEs on 2-comb. 1/1         AP.
    [8059, 1, 2, 1, 1, 9, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 2 UEs on 2-comb. 2/2         AP.
    [8060, 1, 1, 1, 1, 9, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 3 UEs on 2-comb. 1/2/1       AP.
    [8061, 1, 1, 1, 1, 9, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 4 UEs on 2-comb. 1/1/1/1     AP.
    [8062, 1, 4, 1, 1, 9, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 2 UEs on 2-comb. 4/4         AP.
    [8063, 1, 2, 1, 1, 9, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 2 UEs on 4-comb. 2/2         AP.
    [8064, 1, 2, 1, 1, 9, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 3 UEs on 4-comb. 2/2/2       AP.
    [8065, 1, 4, 1, 1, 9, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 3 UEs on 4-comb. 4/4/4       AP.
    [8066, 1, 1, 1, 1, 9, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 4 UEs on 4-comb. 1/1/1/1     AP.
    [8067, 1, 2, 1, 1, 9, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 3 UEs on 4-comb. 2/1/1       AP.
    [8068, 1, 1, 1, 1, 9, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 2 UEs on 4-comb. 1/1         AP.
    [8069, 1, 2, 1, 1, 9, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 2 UEs on 4-comb. 2/1         AP.
    [8070, 1, 1, 1, 1, 9, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 5 UEs on 4-comb. 1/1/1/1/1   AP.
    [8071, 1, 1, 1, 1, 9, 63, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 2 UEs on 4-comb. 1/1         AP. TEST: 272 PRBS.
    [8072, 1, 1, 1, 1, 9, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 2 UEs on 4-comb. 1/1         AP. TEST: 64 ANTS.
    [8073, 1, 2, 4, 2, 9, 0, 0, 2, 2, 1, 0, 20, 15, 2, 0, 0, 1, 0, 0],  # 2 UEs on 2-comb. 2/2         AP. TEST: Repitition.
    [8074, 1, 2, 4, 2, 9, 4, 0, 2, 2, 1, 0, 20, 0, 1, 0, 0, 1, 0, 0],  # 2 UEs on 2-comb. 2/2         AP. TEST: Frequency hopping.
    [8075, 1, 1, 1, 1, 9, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 12 UEs on 4-comb. all 1      AP.
    [8076, 1, 1, 1, 1, 9, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 10 UEs on 4-comb. all 1      AP.
    [8077, 1, 1, 1, 1, 9, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 2  UEs on 2-comb. 1/1        AP. Different delay offsets.
    [8078, 1, 1, 1, 1, 9, 63, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 2  UEs on 2-comb. 1/1        AP. Different delay offsets. 272 PRBS.
    [8079, 1, 1, 1, 1, 9, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 4  UEs on 2-comb. 1/1/1/1    AP. Different delay offsets.
    [8080, 1, 1, 1, 1, 9, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 2  UEs on 4-comb. 1/1        AP. Different delay offsets.
    [8081, 1, 1, 1, 1, 9, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 4  UEs on 4-comb. 1/1/1/1    AP. Different delay offsets.
    [8082, 1, 1, 1, 1, 9, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 2  UEs on 2-comb. 1/1        AP. Different channel gains.
    [8083, 1, 1, 1, 1, 9, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 4  UEs on 2-comb. 1/1/1/1    AP. Different channel gains.
    [8084, 1, 1, 1, 1, 9, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 2  UEs on 4-comb. 1/1        AP. Different channel gains.
    [8085, 1, 1, 1, 1, 9, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 4  UEs on 4-comb. 1/1/1/1    AP. Different channel gains.
    [8086, 1, 1, 4, 2, 9, 4, 0, 2, 2, 1, 0, 20, 0, 1, 0, 0, 1, 0, 0],  # 2  UEs on 2-comb. 1/1        AP. TEST: Frequency hopping/different gains/different delays
    [8087, 1, 1, 1, 1, 9, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 8  UEs on 2-comb. all 1      AP. TEST: 64 ANTS (MEMORY STRESS TEST)
    [8088, 1, 1, 1, 1, 9, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 12 UEs on 2-comb. all 1      AP. TEST: 64 ANTS (MEMORY STRESS TEST)
    # Sweep all cfgIdx
    [8101, 17, 1, 1, 1, 13, 0, 3, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
    [8102, 17, 2, 1, 1, 13, 1, 3, 1, 4, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0],
    [8103, 17, 4, 1, 1, 13, 2, 3, 2, 2, 1, 2, 0, 2, 0, 2, 0, 1, 0, 0],
    [8104, 17, 1, 2, 1, 12, 3, 3, 3, 4, 1, 3, 0, 3, 0, 0, 0, 1, 0, 0],
    [8105, 17, 2, 2, 1, 12, 4, 3, 0, 2, 0, 4, 3, 4, 1, 1, 0, 1, 0, 0],
    [8106, 17, 4, 2, 1, 12, 5, 3, 1, 4, 0, 5, 3, 5, 1, 2, 0, 1, 0, 0],
    [8107, 17, 1, 4, 1, 10, 6, 3, 2, 2, 1, 6, 3, 6, 1, 0, 0, 1, 0, 0],
    [8108, 17, 2, 4, 1, 10, 7, 3, 3, 4, 1, 7, 3, 7, 1, 1, 0, 1, 0, 0],
    [8109, 17, 4, 4, 1, 10, 8, 3, 0, 2, 0, 0, 6, 8, 2, 2, 0, 1, 0, 0],
    [8110, 17, 1, 1, 1, 13, 9, 3, 1, 4, 0, 1, 6, 9, 2, 0, 0, 1, 0, 0],
    [8111, 17, 2, 1, 1, 13, 10, 3, 2, 2, 1, 2, 6, 0, 2, 1, 0, 1, 0, 0],
    [8112, 17, 4, 1, 1, 13, 11, 3, 3, 4, 1, 3, 6, 1, 2, 2, 0, 1, 0, 0],
    [8113, 17, 1, 2, 2, 12, 12, 3, 0, 2, 0, 4, 9, 2, 3, 0, 0, 1, 0, 0],
    [8114, 17, 2, 2, 2, 12, 13, 3, 1, 4, 0, 5, 9, 3, 3, 1, 0, 1, 0, 0],
    [8115, 17, 4, 2, 2, 12, 14, 3, 2, 2, 1, 6, 9, 4, 3, 2, 0, 1, 0, 0],
    [8116, 17, 1, 4, 2, 10, 15, 3, 3, 4, 1, 7, 9, 5, 3, 0, 0, 1, 0, 0],
    [8117, 17, 2, 4, 2, 10, 16, 3, 0, 2, 0, 0, 1, 6, 0, 1, 0, 1, 0, 0],
    [8118, 17, 4, 4, 2, 10, 17, 3, 1, 4, 0, 1, 1, 7, 0, 2, 0, 1, 0, 0],
    [8119, 17, 1, 1, 1, 13, 18, 3, 2, 2, 1, 2, 1, 8, 0, 0, 0, 1, 0, 0],
    [8120, 17, 2, 1, 1, 13, 19, 3, 3, 4, 1, 3, 1, 9, 0, 1, 0, 1, 0, 0],
    [8121, 17, 4, 1, 1, 13, 20, 3, 0, 2, 0, 4, 4, 0, 1, 2, 0, 1, 0, 0],
    [8122, 17, 1, 2, 1, 12, 21, 3, 1, 4, 0, 5, 4, 1, 1, 0, 0, 1, 0, 0],
    [8123, 17, 2, 2, 1, 12, 22, 3, 2, 2, 1, 6, 4, 2, 1, 1, 0, 1, 0, 0],
    [8124, 17, 4, 2, 1, 12, 23, 3, 3, 4, 1, 7, 4, 3, 1, 2, 0, 1, 0, 0],
    [8125, 17, 1, 4, 4, 10, 24, 3, 0, 2, 0, 0, 7, 4, 2, 0, 0, 1, 0, 0],
    [8126, 17, 2, 4, 4, 10, 25, 3, 1, 4, 0, 1, 7, 5, 2, 1, 0, 1, 0, 0],
    [8127, 17, 4, 4, 4, 10, 26, 3, 2, 2, 1, 2, 7, 6, 2, 2, 0, 1, 0, 0],
    [8128, 17, 1, 1, 1, 13, 27, 3, 3, 4, 1, 3, 7, 7, 2, 0, 0, 1, 0, 0],
    [8129, 17, 2, 1, 1, 13, 28, 3, 0, 2, 0, 4, 2, 8, 3, 1, 0, 1, 0, 0],
    [8130, 17, 4, 1, 1, 13, 29, 3, 1, 4, 0, 5, 2, 9, 3, 2, 0, 1, 0, 0],
    [8131, 17, 1, 2, 1, 12, 30, 3, 2, 2, 1, 6, 2, 0, 3, 0, 0, 1, 0, 0],
    [8132, 17, 2, 2, 1, 12, 31, 3, 3, 4, 1, 7, 2, 1, 3, 1, 0, 1, 0, 0],
    [8133, 17, 1, 1, 1, 13, 32, 3, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
    [8134, 17, 2, 1, 1, 13, 33, 3, 1, 4, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0],
    [8135, 17, 4, 1, 1, 13, 34, 3, 2, 2, 1, 2, 0, 2, 0, 2, 0, 1, 0, 0],
    [8136, 17, 1, 2, 1, 12, 35, 3, 3, 4, 1, 3, 0, 3, 0, 0, 0, 1, 0, 0],
    [8137, 17, 2, 2, 1, 12, 36, 3, 0, 2, 0, 4, 3, 4, 1, 1, 0, 1, 0, 0],
    [8138, 17, 4, 2, 1, 12, 37, 3, 1, 4, 0, 5, 3, 5, 1, 2, 0, 1, 0, 0],
    [8139, 17, 1, 4, 1, 10, 38, 3, 2, 2, 1, 6, 3, 6, 1, 0, 0, 1, 0, 0],
    [8140, 17, 2, 4, 1, 10, 39, 3, 3, 4, 1, 7, 3, 7, 1, 1, 0, 1, 0, 0],
    [8141, 17, 4, 4, 1, 10, 40, 3, 0, 2, 0, 0, 6, 8, 2, 2, 0, 1, 0, 0],
    [8142, 17, 1, 1, 1, 13, 41, 3, 1, 4, 0, 1, 6, 9, 2, 0, 0, 1, 0, 0],
    [8143, 17, 2, 1, 1, 13, 42, 3, 2, 2, 1, 2, 6, 0, 2, 1, 0, 1, 0, 0],
    [8144, 17, 4, 1, 1, 13, 43, 3, 3, 4, 1, 3, 6, 1, 2, 2, 0, 1, 0, 0],
    [8145, 17, 1, 2, 2, 12, 44, 3, 0, 2, 0, 4, 9, 2, 3, 0, 0, 1, 0, 0],
    [8146, 17, 2, 2, 2, 12, 45, 3, 1, 4, 0, 5, 9, 3, 3, 1, 0, 1, 0, 0],
    [8147, 17, 4, 2, 2, 12, 46, 3, 2, 2, 1, 6, 9, 4, 3, 2, 0, 1, 0, 0],
    [8148, 17, 1, 4, 2, 10, 47, 3, 3, 4, 1, 7, 9, 5, 3, 0, 0, 1, 0, 0],
    [8149, 17, 2, 4, 2, 10, 48, 3, 0, 2, 0, 0, 1, 6, 0, 1, 0, 1, 0, 0],
    [8150, 17, 4, 4, 2, 10, 49, 3, 1, 4, 0, 1, 1, 7, 0, 2, 0, 1, 0, 0],
    [8151, 17, 1, 1, 1, 13, 50, 3, 2, 2, 1, 2, 1, 8, 0, 0, 0, 1, 0, 0],
    [8152, 17, 2, 1, 1, 13, 51, 3, 3, 4, 1, 3, 1, 9, 0, 1, 0, 1, 0, 0],
    [8153, 17, 4, 1, 1, 13, 52, 3, 0, 2, 0, 4, 4, 0, 1, 2, 0, 1, 0, 0],
    [8154, 17, 1, 2, 1, 12, 53, 3, 1, 4, 0, 5, 4, 1, 1, 0, 0, 1, 0, 0],
    [8155, 17, 2, 2, 1, 12, 54, 3, 2, 2, 1, 6, 4, 2, 1, 1, 0, 1, 0, 0],
    [8156, 17, 4, 2, 1, 12, 55, 3, 3, 4, 1, 7, 4, 3, 1, 2, 0, 1, 0, 0],
    [8157, 17, 1, 4, 4, 10, 56, 3, 0, 2, 0, 0, 7, 4, 2, 0, 0, 1, 0, 0],
    [8158, 17, 2, 4, 4, 10, 57, 3, 1, 4, 0, 1, 7, 5, 2, 1, 0, 1, 0, 0],
    [8159, 17, 4, 4, 4, 10, 58, 3, 2, 2, 1, 2, 7, 6, 2, 2, 0, 1, 0, 0],
    [8160, 17, 1, 1, 1, 13, 59, 3, 3, 4, 1, 3, 7, 7, 2, 0, 0, 1, 0, 0],
    [8161, 17, 2, 1, 1, 13, 60, 3, 0, 2, 0, 4, 2, 8, 3, 1, 0, 1, 0, 0],
    [8162, 17, 4, 1, 1, 13, 61, 3, 1, 4, 0, 5, 2, 9, 3, 2, 0, 1, 0, 0],
    [8163, 17, 1, 2, 1, 12, 62, 3, 2, 2, 1, 6, 2, 0, 3, 0, 0, 1, 0, 0],
    [8164, 17, 2, 2, 1, 12, 63, 3, 3, 4, 1, 7, 2, 1, 3, 1, 0, 1, 0, 0],
    # Different bandwidths, mu = 1
    [8201, 1, 1, 1, 1, 9, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 5 MHz
    [8202, 1, 1, 1, 1, 9, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 10 MHz
    [8203, 1, 1, 1, 1, 9, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 15 MHz
    [8204, 1, 1, 1, 1, 9, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 20 MHz
    [8205, 1, 1, 1, 1, 9, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 25 MHz
    [8206, 1, 1, 1, 1, 9, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 30 MHz
    [8207, 1, 1, 1, 1, 9, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 40 MHz
    [8208, 1, 1, 1, 1, 9, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 50 MHz
    [8209, 1, 1, 1, 1, 9, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 60 MHz
    [8210, 1, 1, 1, 1, 9, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 70 MHz
    [8211, 1, 1, 1, 1, 9, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 80 MHz
    [8212, 1, 1, 1, 1, 9, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 90 MHz
    [8213, 1, 1, 1, 1, 9, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 100 MHz
    # Different bandwidths, mu = 0
    [8214, 1, 1, 1, 1, 9, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 5 MHz
    [8215, 1, 1, 1, 1, 9, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 10 MHz
    [8216, 1, 1, 1, 1, 9, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 15 MHz
    [8217, 1, 1, 1, 1, 9, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 20 MHz
    [8218, 1, 1, 1, 1, 9, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 25 MHz
    [8219, 1, 1, 1, 1, 9, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 30 MHz
    [8220, 1, 1, 1, 1, 9, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 40 MHz
    [8221, 1, 1, 1, 1, 9, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 50 MHz
    # Receive-power cases
    [8222, 1, 1, 1, 1, 9, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # +10 dB
    [8223, 1, 1, 1, 1, 9, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # -10 dB
    [8224, 1, 1, 1, 1, 9, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # +40 dB
    [8225, 1, 1, 1, 1, 9, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # -40 dB
    [8226, 1, 1, 1, 1, 9, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # forceRxZero
    # Additional bandwidth test cases
    [8227, 1, 1, 1, 1, 9, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 40 MHz
    # Integration test cases
    [8301, 1, 1, 4, 2, 9, 63, 1, 0, 2, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 1 AP
    [8302, 2, 2, 4, 2, 9, 63, 1, 0, 2, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 2 AP (Base case)
    # 32-antenna test cases
    [8401, 30, 1, 1, 1, 9, 63, 1, 0, 4, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 1 AP (base base)
    [8402, 31, 2, 1, 1, 9, 63, 1, 0, 4, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 2 AP
    [8403, 32, 4, 1, 1, 9, 63, 1, 0, 4, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 4 AP
    [8404, 33, 1, 2, 2, 9, 63, 1, 0, 4, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 2 Reps
    [8405, 34, 1, 4, 4, 9, 63, 1, 0, 4, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 4 Reps
    [8406, 35, 1, 1, 1, 9, 63, 1, 0, 4, 1, 4, 0, 0, 0, 0, 0, 1, 0, 0],  # cs = 4
    [8407, 36, 1, 1, 1, 9, 63, 1, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # Four users, comb muxed
    [8408, 37, 1, 1, 1, 9, 63, 1, 0, 4, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # Four users, time muxed
    [8409, 38, 1, 1, 1, 9, 63, 1, 0, 4, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 16 users, time/comb muxed
    [8410, 39, 4, 1, 1, 9, 63, 1, 0, 4, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 8 users, 4 AP, time/comb muxed
    [8411, 40, 1, 1, 1, 9, 63, 1, 0, 4, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 8 users,
    [8412, 41, 4, 1, 1, 9, 63, 1, 0, 4, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 8 users, 4 AP, time/comb muxed, updated RNTI
    [8413, 42, 4, 1, 1, 9, 63, 1, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # Four users, comb muxed, updated RNTI
    [8414, 43, 1, 1, 1, 9, 3, 1, 0, 4, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 16 users, time/comb muxed, varied cfgIdx, fShift
    [8415, 44, 1, 1, 1, 9, 3, 1, 0, 4, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 8 users, varied cfgIdx, fShift
    [8420, 49, 1, 1, 1, 9, 63, 1, 0, 4, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 16 users, 1 AP, time/comb muxed, USAGE_BEAM_MGMT
    [8421, 50, 1, 1, 1, 9, 63, 1, 0, 4, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 16 users, time/comb muxed, MIX USAGE
    [8422, 51, 1, 1, 1, 9, 60, 1, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 1 AP, comb2, wideband (c_SRS=60), prgSize=2 (default)
    [8423, 52, 1, 1, 1, 9, 60, 1, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 1 AP, comb2, wideband (c_SRS=60), prgSize=1 (override below)
    [8424, 53, 1, 1, 1, 9, 60, 1, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 1 AP, comb2, wideband (c_SRS=60), prgSize=4 (override below)
    [8425, 54, 2, 4, 4, 10, 63, 1, 0, 4, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 3 users on one comb with 4, 1 and 2 symbols, cyclic shift multiplexed
    # TC numbers 85XX are reserved for 64-antenna test cases
    [8501, 30, 1, 1, 1, 9, 63, 1, 0, 4, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 1 AP (base base)
    [8502, 30, 2, 1, 1, 9, 63, 1, 0, 4, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 2 AP
    [8503, 30, 4, 1, 1, 9, 63, 1, 0, 4, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 4 AP
    [8504, 30, 1, 2, 2, 9, 63, 1, 0, 4, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 2 Reps
    [8505, 30, 1, 4, 4, 9, 63, 1, 0, 4, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 4 Reps
    [8506, 30, 1, 1, 1, 9, 63, 1, 0, 4, 1, 4, 0, 0, 0, 0, 0, 1, 0, 0],  # cs = 4
    [8507, 30, 1, 1, 1, 9, 63, 1, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # Four users, comb muxed
    [8508, 30, 1, 1, 1, 9, 63, 1, 0, 4, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # Four users, time muxed
    [8509, 30, 1, 1, 1, 9, 63, 1, 0, 4, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 16 users, time/comb muxed
    [8510, 30, 4, 1, 1, 9, 63, 1, 0, 4, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 8 users, 4 AP, time/comb muxed
    [8511, 30, 1, 1, 1, 9, 63, 1, 0, 4, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 8 users,
    [8512, 30, 4, 1, 1, 9, 63, 1, 0, 4, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 16 users,
    [8513, 1, 4, 1, 1, 9, 63, 1, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # Four users, comb muxed, updated RNTI
    [8514, 30, 4, 1, 1, 9, 63, 1, 0, 4, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 8 users,
    [8515, 1, 4, 1, 1, 9, 63, 1, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # Four users, comb muxed, updated RNTI
    [8516, 30, 4, 1, 1, 9, 63, 1, 0, 4, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 8 users,
    [8517, 1, 4, 1, 1, 9, 63, 1, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # Four users, comb muxed, updated RNTI
    [8518, 30, 4, 1, 1, 9, 63, 1, 0, 4, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 8 users,
    [8519, 1, 4, 1, 1, 9, 63, 1, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # Four users, comb muxed, updated RNTI
    [8520, 30, 4, 1, 1, 9, 63, 1, 0, 4, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 8 users,
    [8521, 1, 4, 1, 1, 9, 63, 1, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # Four users, comb muxed, updated RNTI
    [8522, 30, 4, 1, 1, 9, 63, 1, 0, 4, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 8 users,
    [8523, 1, 4, 1, 1, 9, 63, 1, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # Four users, comb muxed, updated RNTI
    [8524, 30, 4, 1, 1, 9, 63, 1, 0, 4, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 8 users,
    [8525, 1, 4, 1, 1, 9, 16, 1, 0, 4, 0, 0, 0, 100, 0, 0, 0, 1, 0, 0],  # 60 PRBs starting at RB100
    [8526, 1, 4, 1, 1, 9, 16, 1, 0, 4, 1, 0, 0, 100, 0, 0, 0, 1, 0, 0],  # 60 PRBs starting at RB100
    [8527, 1, 4, 1, 1, 9, 30, 1, 1, 4, 0, 0, 0, 160, 0, 0, 0, 1, 0, 0],  # 64 PRBs starting at RB160
    [8528, 30, 4, 1, 1, 9, 30, 1, 1, 4, 1, 0, 0, 160, 0, 0, 0, 1, 0, 0],  # 64 PRBs starting at RB160
    [8529, 1, 4, 1, 1, 9, 4, 1, 3, 4, 0, 0, 0, 60, 0, 0, 0, 1, 0, 0],  # 4 PRBs starting at RB60
    [8530, 30, 4, 1, 1, 9, 4, 1, 3, 4, 1, 0, 0, 60, 0, 0, 0, 1, 0, 0],  # 4 PRBs starting at RB60
    [8531, 1, 4, 1, 1, 9, 30, 1, 1, 4, 0, 0, 0, 160, 0, 0, 0, 1, 0, 0],  # 64 PRBs starting at RB160, prg=4
    [8532, 2, 4, 1, 1, 9, 30, 1, 1, 4, 1, 0, 0, 160, 0, 0, 0, 1, 0, 0],  # 64 PRBs starting at RB160, prg=4
    [8533, 1, 4, 1, 1, 9, 27, 1, 0, 4, 0, 0, 0, 100, 0, 0, 0, 1, 0, 0],  # 120 PRBs starting at RB100, prg=4
    [8534, 30, 4, 1, 1, 9, 27, 1, 0, 4, 1, 0, 0, 100, 0, 0, 0, 1, 0, 0],  # 120 PRBs starting at RB100, prg=4
    [8535, 1, 4, 1, 1, 9, 63, 1, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 8 users, comb muxed
    [8536, 30, 4, 1, 1, 9, 63, 1, 0, 4, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 8 users, comb muxed, updated RNTI
    [8537, 1, 4, 1, 1, 9, 63, 1, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # Four users, comb muxed
    [8538, 30, 4, 1, 1, 9, 63, 1, 0, 4, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # Four users, comb muxed, updated RNTI
    [8539, 1, 4, 1, 1, 9, 30, 1, 1, 4, 0, 0, 0, 160, 0, 0, 0, 1, 0, 0],  # 64 PRBs starting at RB160 4-layer
    [8540, 30, 4, 1, 1, 9, 30, 1, 1, 4, 1, 0, 0, 160, 0, 0, 0, 1, 0, 0],  # 64 PRBs starting at RB160 8-layer
    [8541, 1, 4, 1, 1, 9, 63, 1, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # TBD
    [8542, 1, 4, 1, 1, 9, 63, 1, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # TBD
    [8543, 1, 4, 1, 1, 9, 63, 1, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # TBD
    [8544, 1, 4, 1, 1, 9, 63, 1, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # TBD
    [8545, 1, 4, 1, 1, 9, 63, 1, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # TBD
    [8546, 1, 4, 1, 1, 9, 63, 1, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # TBD
    [8547, 1, 4, 1, 1, 9, 63, 1, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # TBD
    [8548, 1, 4, 1, 1, 9, 63, 1, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # TBD
    [8549, 1, 4, 1, 1, 9, 63, 1, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # TBD
    [8550, 1, 4, 1, 1, 9, 63, 1, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # TBD
    [8551, 1, 4, 1, 1, 9, 63, 1, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # TBD
    [8552, 1, 4, 1, 1, 9, 63, 1, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # TBD
    [8553, 1, 4, 1, 1, 9, 63, 1, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # TBD
    [8554, 1, 4, 1, 1, 9, 63, 1, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # TBD
    [8555, 30, 4, 1, 1, 9, 63, 1, 0, 4, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 16 users,
    [8556, 1, 4, 1, 1, 9, 63, 1, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # Four users, comb muxed, updated RNTI
    [8557, 1, 4, 1, 1, 9, 30, 1, 1, 4, 0, 0, 0, 160, 0, 0, 0, 1, 0, 0],  # 64 PRBs starting at RB160, prg=4
    [8558, 2, 4, 1, 1, 9, 30, 1, 1, 4, 1, 0, 0, 160, 0, 0, 0, 1, 0, 0],  # 64 PRBs starting at RB160
    [8559, 30, 1, 1, 1, 9, 63, 1, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # SRS RKHS TEST CASE. 1 ant ports
    [8560, 30, 2, 1, 1, 9, 63, 1, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # SRS RKHS TEST CASE. 2 ant ports
    [8561, 30, 4, 1, 1, 9, 63, 1, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # SRS RKHS TEST CASE. 4 ant ports
    [8562, 30, 1, 1, 1, 9, 63, 1, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # SRS RKHS TEST CASE. 1 ant ports, prg = 1
    [8563, 30, 2, 1, 1, 9, 63, 1, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # SRS RKHS TEST CASE. 2 ant ports, prg = 1
    [8564, 30, 4, 1, 1, 9, 63, 1, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # SRS RKHS TEST CASE. 4 ant ports, prg = 1
    [8565, 30, 1, 1, 1, 9, 63, 1, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # SRS RKHS TEST CASE. 1 ant ports, SNR = -30
    [8566, 30, 1, 1, 1, 9, 63, 1, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # SRS RKHS TEST CASE. 1 ant ports, SNR = 30
    [8567, 30, 2, 1, 1, 9, 63, 1, 0, 4, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 64 ant, 2 AP, BFP9 high input amplitude
    [8568, 30, 1, 1, 1, 9, 63, 1, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # DFT, 1 antenna port
    [8569, 30, 2, 1, 1, 9, 63, 1, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # DFT, 2 antenna ports
    [8570, 30, 4, 1, 1, 9, 63, 1, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # DFT, 4 antenna ports
    [8571, 30, 1, 1, 1, 9, 63, 1, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # DFT, PRG size 1
    [8572, 30, 2, 1, 1, 9, 63, 1, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # DFT, PRG size 1
    [8573, 30, 4, 1, 1, 9, 63, 1, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # DFT, PRG size 1
    [8574, 30, 1, 1, 1, 9, 63, 1, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # DFT, SNR -30 dB
    [8575, 30, 1, 1, 1, 9, 63, 1, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # DFT, SNR 30 dB
    # Performance-TV/code-multiplexing cases
    [8801, 17, 4, 1, 1, 13, 63, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 10, 0, 0],
    [8802, 17, 4, 1, 1, 12, 12, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
]
# fmt: on


LLS_SRS_INITIAL_RNG_OFFSET = 69
USAGE_BEAM_MANAGEMENT = 1
USAGE_CODEBOOK = 2
USAGE_NON_CODEBOOK = 4
DISABLED_RELEASE_10000 = frozenset(
    {
        8046,
        8412,
        8413,
        *range(8512, 8527),
        8531,
        8532,
        *range(8535, 8556),
        8558,
        *range(8568, 8576),
    }
)


@dataclass(frozen=True, slots=True)
class SrsCfgRow:
    case_id: int
    rnti: int
    antenna_ports: int
    symbols: int
    repetitions: int
    start_symbol: int
    configuration_index: int
    sequence_id: int
    bandwidth_index: int
    comb_size: int
    comb_offset: int
    cyclic_shift: int
    frequency_position: int
    frequency_shift: int
    frequency_hopping: int
    group_or_sequence_hopping: int
    resource_type: int
    periodicity: int
    offset: int
    slot_index: int

    @classmethod
    def from_sequence(cls, values: Sequence[Any]) -> "SrsCfgRow":
        if len(values) != len(CFG_FIELD_NAMES):
            raise ValueError(f"SRS CFG row has {len(values)} fields; expected 20")
        return cls(*(int(value) for value in values))


@dataclass(frozen=True, slots=True)
class SrsCarrierConfig:
    numerology: int = 1
    grid_resource_blocks: int = 273
    gnb_antennas: int = 4
    gnb_srs_antennas: int = 4
    ue_antennas: int = 4
    cell_identity: int = 41
    downlink_fronthaul_ports: int = 4
    uplink_fronthaul_ports: int = 4
    sfn_start: int = 0

    @property
    def subcarriers(self) -> int:
        return 12 * self.grid_resource_blocks

    @property
    def fft_size(self) -> int:
        return 1 << (self.subcarriers - 1).bit_length()

    @property
    def slots_per_frame(self) -> int:
        return 10 * 2**self.numerology

    @property
    def subcarrier_spacing_hz(self) -> float:
        return 15_000.0 * 2**self.numerology

    @property
    def sample_rate_hz(self) -> float:
        return self.subcarrier_spacing_hz * self.fft_size

    @property
    def sample_period_seconds(self) -> float:
        return 1.0 / self.sample_rate_hz

    @property
    def cp_long(self) -> int:
        return round((144 + 16 * 2**self.numerology) / 2048 * self.fft_size)

    @property
    def cp_short(self) -> int:
        return round(144 / 2048 * self.fft_size)

    def samples_per_slot(self, slot_index: int = 0) -> int:
        slot = slot_index % 2**self.numerology
        return sum(
            self.fft_size
            + (
                self.cp_long
                if slot * 14 + symbol + 1 in (1, 1 + 7 * 2**self.numerology)
                else self.cp_short
            )
            for symbol in range(14)
        )


@dataclass(frozen=True, slots=True)
class SrsPduConfig:
    ue_index: int = 0
    rnti: int = 10
    bwp_size: int = 273
    bwp_start: int = 0
    antenna_ports: int = 1
    symbols: int = 1
    repetitions: int = 1
    start_symbol: int = 12
    configuration_index: int = 63
    sequence_id: int = 0
    bandwidth_index: int = 0
    comb_size: int = 4
    comb_offset: int = 1
    cyclic_shift: int = 1
    frequency_position: int = 1
    frequency_shift: int = 1
    frequency_hopping: int = 0
    group_or_sequence_hopping: int = 0
    resource_type: int = 0
    periodicity: int = 1
    offset: int = 0
    beamforming: int = 0
    digital_bf_interfaces: int = 4
    beam_indices: tuple[int, ...] = (1, 2, 3, 4)
    total_ue_antennas: int = 1
    resource_set_ue_antennas: int = 1
    sampled_ue_antennas: int = 1
    usage: int = USAGE_CODEBOOK
    prg_size: int = 2
    estimate_buffer_index: int = 9

    def __post_init__(self) -> None:
        if self.antenna_ports not in (1, 2, 4) or self.symbols not in (1, 2, 4):
            raise ValueError("SRS ports and symbols must be 1, 2, or 4")
        if self.repetitions not in (1, 2, 4) or self.repetitions > self.symbols:
            raise ValueError("invalid SRS repetition count")
        if self.comb_size not in (2, 4):
            raise ValueError("SRS comb size must be 2 or 4")
        if self.start_symbol < 0 or self.start_symbol + self.symbols > 14:
            raise ValueError("SRS symbol allocation is outside the slot")


@dataclass(frozen=True, slots=True)
class SrsChannelConfig:
    snr_db: float
    delay_seconds: float
    cfo_hz: float
    gain: float
    rng_seed: int
    matrix_rng_offset: int
    input_antennas: int
    output_antennas: int
    channel_type: str = "AWGN"
    delay_profile: str = ""
    delay_spread_seconds: float = 0.0


@dataclass(frozen=True, slots=True)
class SrsAlgorithmConfig:
    estimator: int = 0
    normalization: int = 1
    constant_scaler: float = 32768.0
    legacy_performance_prime_phase: bool = False
    # Expose a measurement-only MMSE estimate in the physical channel phase.
    report_physical_phase: bool = False
    # Expose sounded-tone complex PRG averages from the DFT/RKHS reconstruction.
    report_prg_mean: bool = False

    def __post_init__(self) -> None:
        if self.report_prg_mean and self.estimator not in (1, 2):
            raise ValueError("report_prg_mean requires RKHS or DFT (estimators 1 or 2)")


@dataclass(frozen=True, slots=True)
class SrsCaseConfig:
    case_id: int
    carrier: SrsCarrierConfig
    pdus: tuple[SrsPduConfig, ...]
    channels: tuple[SrsChannelConfig, ...]
    slot_index: int
    algorithm: SrsAlgorithmConfig = SrsAlgorithmConfig()
    time_domain_simulation: bool = False
    force_receive_zero: bool = False
    dynamic_beamforming: bool = False
    bfp_width: int = 14
    generate_ue_tv: bool = True
    generate_yaml: bool = False
    rng_seed: int = 0
    scheduled_ue_count: int | None = None
    compact_performance: bool = False
    source_row: SrsCfgRow | None = None
    artifact_reference_requested: bool = False
    execution_compatibility: SrsExecutionCompatibilityPolicy = (
        SrsExecutionCompatibilityPolicy()
    )
    artifact_profile: ArtifactCompatibilityProfile = ArtifactCompatibilityProfile()

    def __post_init__(self) -> None:
        if not self.pdus or len(self.channels) < self.ue_count:
            raise ValueError("SRS requires a channel for every scheduled UE")
        if tuple(p.ue_index for p in self.pdus[: self.ue_count]) != tuple(
            range(self.ue_count)
        ):
            raise ValueError("SRS UE indices must be contiguous")

    @property
    def ue_count(self) -> int:
        return (
            len(self.pdus)
            if self.scheduled_ue_count is None
            else self.scheduled_ue_count
        )


@dataclass
class _State:
    case_id: int
    carrier: SrsCarrierConfig
    pdus: list[SrsPduConfig]
    channels: list[SrsChannelConfig]
    slot_index: int
    algorithm: SrsAlgorithmConfig
    time_domain: bool = False
    force_zero: bool = False
    dynamic_bf: bool = False
    bfp_width: int = 14
    scheduled_ues: int = 1
    rng_seed: int = 0


def _replace(value: Any, **updates: Any) -> Any:
    from dataclasses import replace

    return replace(value, **updates)


def _usage(case_num: int) -> int:
    if case_num == 8555:
        return USAGE_BEAM_MANAGEMENT | USAGE_NON_CODEBOOK
    if case_num == 8556:
        return USAGE_BEAM_MANAGEMENT | USAGE_CODEBOOK
    if case_num in [8035, 8420]:
        return USAGE_BEAM_MANAGEMENT
    if case_num in [8054, 8055, 8056, 8057]:
        return USAGE_NON_CODEBOOK
    if case_num in [
        8046,
        8512,
        8514,
        8516,
        8518,
        8520,
        8522,
        8524,
        8526,
        8628,
        8530,
        8532,
        8534,
        8536,
        8538,
        8540,
        8558,
        *range(8542, 8555, 2),
    ]:
        return USAGE_NON_CODEBOOK
    return USAGE_CODEBOOK


def _clone(state: _State, count: int, *, channels: bool = True) -> None:
    state.scheduled_ues = count
    state.pdus = [deepcopy(state.pdus[0]) for _ in range(count)]
    if channels:
        state.channels = [deepcopy(state.channels[0]) for _ in range(count)]


def _time_comb(state: _State, count: int, symbols_per_group: int = 4) -> None:
    _clone(state, count)
    state.pdus = [
        _replace(
            pdu,
            start_symbol=9 + index // symbols_per_group,
            comb_offset=index % 4,
        )
        for index, pdu in enumerate(state.pdus)
    ]


def _set_bandwidth(
    state: _State, grid_resource_blocks: int, *, numerology: int | None = None
) -> None:
    carrier_updates: dict[str, int] = {"grid_resource_blocks": grid_resource_blocks}
    if numerology is not None:
        carrier_updates["numerology"] = numerology
    state.carrier = _replace(state.carrier, **carrier_updates)
    state.pdus[0] = _replace(state.pdus[0], bwp_size=grid_resource_blocks)


def _apply_early_case_customization(state: _State) -> None:
    """Select the first authored customization before applying later SRS phases."""
    case_num = state.case_id
    operations = (
        (
            {
                8027,
                8028,
                8407,
                8413,
                8541,
                8549,
                8551,
                8029,
                8543,
                8030,
                8031,
                8032,
                8408,
                8045,
            },
            _apply_srs_time_frequency_allocations,
        ),
        (
            {
                8033,
                8035,
                8409,
                8420,
                8553,
                8034,
                8037,
                8038,
                8039,
                8040,
                8423,
                8041,
                8042,
                8043,
                8044,
                8531,
                8532,
                8533,
                8534,
                8557,
                8424,
                8410,
                8412,
                8513,
                8514,
                *range(8515, 8525),
                8535,
                8537,
                8539,
                8540,
                8556,
                *range(8542, 8557, 2),
                8545,
                8547,
            },
            _apply_srs_prg_and_time_comb_cases,
        ),
        (
            {8411, 8415, 8414, 8421, 8425, 8046, 8512, 8536, 8538, 8555},
            _apply_srs_mixed_port_allocations,
        ),
        (range(8101, 8165), _apply_srs_channel_grid_pattern_cases),
        ({8226}, _apply_srs_force_zero),
        (
            {*range(8201, 8226), 8227, 8801, 8802, 8803, 8804, 8416, 8417, 8418, 8419},
            _apply_srs_bandwidth_power_pattern_cases,
        ),
    )
    for cases, operation in operations:
        if case_num in cases:
            operation(state, case_num)
            return


def _apply_srs_force_zero(state, case_num):
    state.force_zero = True


def _apply_srs_prg_and_time_comb_cases(state, case_num):
    """Apply SRS PRG sizes and time/comb multiplexing allocations."""
    if case_num in [8033, 8035, 8409, 8420]:
        _time_comb(state, 16)
    elif case_num == 8553:
        _time_comb(state, 12)
    elif case_num == 8034:
        state.carrier = _replace(state.carrier, sfn_start=1)
    elif case_num in [8037, 8038, 8039, 8040, 8423]:
        state.pdus[0] = _replace(state.pdus[0], prg_size=1)
    elif case_num in [8041, 8042, 8043, 8044, 8531, 8532, 8533, 8534, 8557, 8424]:
        state.pdus[0] = _replace(state.pdus[0], prg_size=4)
    elif case_num in [
        8410,
        8412,
        8513,
        8514,
        *range(8515, 8525),
        8535,
        8537,
        8539,
        8540,
        8556,
        *range(8542, 8557, 2),
    ]:
        _time_comb(state, 8, 2)
    elif case_num == 8545:
        _time_comb(state, 6, 2)
    elif case_num == 8547:
        _time_comb(state, 5, 2)


def _apply_srs_mixed_port_allocations(state, case_num) -> None:
    """Apply mixed-port/time/frequency SRS allocation patterns."""
    if case_num in [8411, 8415]:
        _clone(state, 8)
        ports = (1, 2, 2, 4, 1, 4, 2, 2)
        symbols = (1, 2, 4, 1, 2, 1, 2, 1)
        starts = (10, 10, 10, 11, 11, 12, 12, 13)
        state.pdus = [
            _replace(
                pdu,
                antenna_ports=ports[index],
                symbols=symbols[index],
                start_symbol=starts[index],
                comb_offset=index % 4,
                cyclic_shift=index % 4 * 3,
            )
            for (index, pdu) in enumerate(state.pdus)
        ]
        if case_num == 8411:
            state.algorithm = _replace(state.algorithm, constant_scaler=8196)
        else:
            state.pdus[3] = _replace(state.pdus[3], configuration_index=30)
            for index, frequency_shift in enumerate((0, 16, 32, 16, 32, 16, 0, 48)):
                state.pdus[index] = _replace(
                    state.pdus[index], frequency_shift=frequency_shift
                )
    elif case_num == 8425:
        _configure_mixed_symbol_users(state)
    elif case_num == 8414:
        _time_comb(state, 16)
        state.pdus = [
            _replace(pdu, frequency_shift=index % 4 * 16)
            for (index, pdu) in enumerate(state.pdus)
        ]
    elif case_num == 8421:
        _clone(state, 8)
        usages = (1, 2, 4, 1, 2, 4, 1, 2)
        starts = (9, 9, 10, 10, 11, 11, 12, 12)
        state.pdus = [
            _replace(
                pdu,
                usage=usages[index],
                start_symbol=starts[index],
                comb_offset=index % 4,
            )
            for (index, pdu) in enumerate(state.pdus)
        ]
    elif case_num in [8046, 8512, 8536, 8538, 8555]:
        if case_num == 8046:
            state.pdus[0] = _replace(state.pdus[0], prg_size=16)
        _time_comb(state, 16)


def _configure_mixed_symbol_users(state: _State) -> None:
    """UEs with different symbol counts on shared symbols of one comb.

    Each group estimates the other UEs as interfering ports, present on all or
    only some of its repetitions. UE 0 (2 ports, cyclic shifts 0 and 6, symbols
    10-13) comes from the CFG row.
    """
    _clone(state, 3)
    for index, (symbols, start, shift) in enumerate(((1, 13, 3), (2, 12, 9)), 1):
        state.pdus[index] = _replace(
            state.pdus[index],
            antenna_ports=1,
            symbols=symbols,
            repetitions=symbols,
            start_symbol=start,
            cyclic_shift=shift,
        )


def _apply_srs_channel_grid_pattern_cases(state, case_num) -> None:
    """Apply SRS channel-index sweeps, bandwidths and performance patterns."""
    if 8101 <= case_num <= 8164:
        state.time_domain = True
        state.channels[0] = _replace(
            state.channels[0],
            delay_seconds=(case_num - 8101) % 10 * 1e-07,
            snr_db=float((case_num - 8101) % 30),
            cfo_hz=300.0,
        )


def _apply_srs_expanded_rnti_cases(state, case_num) -> None:
    """Apply authored per-user RNTI overrides after SRS UE expansion."""
    if case_num in [
        8412,
        8416,
        8418,
        8514,
        8516,
        8518,
        8520,
        8522,
        8524,
        8540,
        *range(8542, 8555, 2),
    ]:
        _apply_rntis(state, (1, 4, 6, 7, 8, 9, 10, 3))
    if case_num in [8413, 8417, 8419]:
        while len(state.pdus) < 8:
            state.pdus.append(SrsPduConfig())
        _apply_rntis(state, (1, 4, 6, 10, 11, 12, 13, 14))
    if case_num == 8541:
        _apply_rntis(state, (1, 4, 6, 7))
    elif case_num == 8543:
        _apply_rntis(state, (1, 6, None, 7))
    elif case_num == 8545:
        _apply_rntis(state, (1, 4, 6, 9, 10, 3))
    elif case_num == 8547:
        _apply_rntis(state, (1, 4, 6, 10, 3))
    elif case_num == 8549:
        _apply_rntis(state, (4, 9, 10, 3))
    elif case_num == 8551:
        _apply_rntis(state, (7, 6, 1, 8))
    elif case_num == 8553:
        _apply_rntis(state, (7, 1, 6, 8, 4, 5, 2, 9, 12, 11, 10, 3))


def _apply_srs_beamforming_channel_cases(state, case_num) -> None:
    """Apply dynamic beamforming, CDL channel and BFP receive-power settings."""
    if 8401 <= case_num <= 8425:
        state.carrier = _replace(
            state.carrier,
            gnb_antennas=32,
            gnb_srs_antennas=32,
            downlink_fronthaul_ports=8,
            uplink_fronthaul_ports=4,
        )
        state.dynamic_bf = True
    # 64-antenna dynamic-beamforming and BFW-dependent SRS cases.
    if case_num == 8046 or 8501 <= case_num <= 8599:
        _enable_64t_dynamic_beamforming(state)
    if case_num in [8046, 8512, 8536, 8538, 8555]:
        _apply_rntis(state, (4, 13, 6, 11, 8, 3, 16, 14, 5, 15, 9, 7, 10, 2, 12, 1))
    if 8559 <= case_num <= 8566:
        state.algorithm = _replace(state.algorithm, estimator=1)
        state.channels[0] = _replace(
            state.channels[0],
            snr_db=0,
            channel_type="CDL",
            delay_profile="CDL-B",
            delay_spread_seconds=1e-07,
        )
        state.time_domain = True
        state.dynamic_bf = False
        state.carrier = _replace(state.carrier, ue_antennas=4)
    if 8562 <= case_num <= 8564:
        state.pdus[0] = _replace(state.pdus[0], prg_size=1)
    if case_num == 8565:
        state.channels[0] = _replace(state.channels[0], snr_db=-30)
    if case_num == 8566:
        state.channels[0] = _replace(state.channels[0], snr_db=30)
    if case_num in [8047, 8567]:
        state.bfp_width = 9
        state.channels[0] = _replace(state.channels[0], gain=400)


def _apply_srs_cyclic_shift_cases(state, case_num) -> None:
    """Apply cyclic-shift multiplexing families and single-port user overrides."""
    if case_num == 8058:
        _configure_cyclic_shift_users(state, (0, 4))
    elif case_num == 8059:
        _configure_cyclic_shift_users(state, (0, 2))
    elif case_num == 8060:
        _configure_cyclic_shift_users(state, (0, 2, 4))
        state.pdus[1] = _replace(state.pdus[1], antenna_ports=2)
    elif case_num == 8061:
        _configure_cyclic_shift_users(state, (0, 2, 4, 6))
    elif case_num == 8062:
        _configure_cyclic_shift_users(state, (0, 1))
    elif case_num == 8063:
        _configure_cyclic_shift_users(state, (0, 6))
    elif case_num == 8064:
        _configure_cyclic_shift_users(state, (0, 2, 4))
    elif case_num == 8065:
        _configure_cyclic_shift_users(state, (0, 1, 2))
    elif case_num == 8066:
        _configure_cyclic_shift_users(state, (0, 3, 6, 9))
    elif case_num == 8067:
        _configure_cyclic_shift_users(state, (0, 3, 9))
    elif case_num == 8068:
        _configure_cyclic_shift_users(state, (0, 6))
    elif case_num == 8069:
        _configure_cyclic_shift_users(state, (0, 3))
    elif case_num == 8070:
        _configure_cyclic_shift_users(state, (0, 2, 4, 6, 8))
    elif case_num == 8071:
        _configure_cyclic_shift_users(state, (0, 6))
    elif case_num == 8072:
        _configure_cyclic_shift_users(state, (0, 6))
        _enable_64t_dynamic_beamforming(state)
    elif case_num in [8073, 8074]:
        _configure_cyclic_shift_users(state, (0, 2))
    if case_num in [8067, 8068, 8069, 8070, 8071, 8072]:
        for index in range(1, len(state.pdus)):
            state.pdus[index] = _replace(state.pdus[index], antenna_ports=1)


def _apply_srs_timing_occasion_cases(state, case_num) -> None:
    """Apply timing-estimation user expansion and cyclic-shift placement."""
    if case_num == 8075:
        _clone(state, 12, channels=False)
        state.scheduled_ues = 12
    elif case_num == 8076:
        _clone(state, 11, channels=False)
        state.scheduled_ues = 10
    elif case_num == 8087:
        _clone(state, 9, channels=False)
        state.scheduled_ues = 8
        _enable_64t_dynamic_beamforming(state)
    elif case_num == 8088:
        _clone(state, 13, channels=False)
        state.scheduled_ues = 12
        _enable_64t_dynamic_beamforming(state)
    if case_num in [8075, 8076, 8087, 8088]:
        for index in range(1, len(state.pdus)):
            state.pdus[index] = _replace(state.pdus[index], cyclic_shift=index)


def _apply_srs_user_delay_and_gain_cases(state, case_num) -> None:
    """Apply per-user delay and receive-power families."""
    if case_num == 8077:
        _configure_delayed_users(state, (0, 4), (0.2, 0.4))
    elif case_num == 8078:
        _configure_delayed_users(state, (0, 4), (0.2, 0.4))
    elif case_num == 8079:
        _configure_delayed_users(state, (0, 2, 4, 6), (0.2, 0.4, 0.2, 0.1))
    elif case_num == 8080:
        _configure_delayed_users(state, (0, 6), (0.2, 0.4))
    elif case_num == 8081:
        _configure_delayed_users(state, (0, 3, 6, 9), (0.1, 0.3, 0.2, 0.1))
    if case_num == 8082:
        _configure_gain_users(state, (0, 4), (1, 0.1))
    elif case_num == 8083:
        _configure_gain_users(state, (0, 2, 4, 6), (1, 10**0.5, 10 ** (-0.5), 0.1))
    elif case_num == 8084:
        _configure_gain_users(state, (0, 6), (1, 0.1))
    elif case_num == 8085:
        _configure_gain_users(state, (0, 3, 6, 9), (1, 10**0.5, 10 ** (-0.5), 0.1))
    elif case_num == 8086:
        _configure_gain_users(state, (0, 4), (1, 0.1))
        state.time_domain = True
        state.channels[1] = _replace(state.channels[1], delay_seconds=2e-07)


def _finalize_srs_catalog_pdus(state):
    """Resolve UE identities, digital beam interfaces and estimate-buffer indices."""
    first_rnti = state.pdus[0].rnti
    final = []
    for index, authored_pdu in enumerate(state.pdus):
        rnti = (
            first_rnti + index if authored_pdu.rnti == first_rnti else authored_pdu.rnti
        )
        final.append(
            _replace(
                authored_pdu,
                ue_index=index,
                rnti=rnti,
                digital_bf_interfaces=state.carrier.gnb_antennas,
                beam_indices=tuple(range(1, state.carrier.gnb_antennas + 1)),
                estimate_buffer_index=rnti - 1,
            )
        )
    return final


# Explicit bandwidth sweep.
_SRS_CATALOG_GRID_WIDTHS = (
    (8201, 11, None),
    (8202, 24, None),
    (8203, 38, None),
    (8204, 51, None),
    (8205, 65, None),
    (8206, 78, None),
    (8207, 106, None),
    (8208, 133, None),
    (8209, 162, None),
    (8210, 189, None),
    (8211, 217, None),
    (8212, 245, None),
    (8213, 273, None),
    (8214, 25, 0),
    (8215, 52, 0),
    (8216, 79, 0),
    (8217, 106, 0),
    (8218, 133, 0),
    (8219, 160, 0),
    (8220, 216, 0),
    (8221, 270, 0),
)


def _apply_srs_bandwidth_power_pattern_cases(state, case_num) -> None:
    """Apply authored SRS bandwidths, receive powers and performance patterns."""
    for authored_case, width, numerology in _SRS_CATALOG_GRID_WIDTHS:
        if case_num == authored_case:
            if numerology is None:
                _set_bandwidth(state, width)
            else:
                _set_bandwidth(state, width, numerology=numerology)
            return
    if case_num == 8222:
        state.channels[0] = _replace(state.channels[0], gain=math.sqrt(10))
    elif case_num == 8223:
        state.channels[0] = _replace(state.channels[0], gain=math.sqrt(0.1))
    elif case_num == 8224:
        state.channels[0] = _replace(state.channels[0], snr_db=0, gain=100)
        state.algorithm = _replace(state.algorithm, constant_scaler=32)
    elif case_num == 8225:
        state.channels[0] = _replace(state.channels[0], snr_db=40, gain=0.01)
    elif case_num == 8227:
        _set_bandwidth(state, 100)
    # Performance-TV and integration patterns.
    elif case_num in [8801, 8802, 8803, 8804]:
        state.rng_seed = 1
        state.channels[0] = _replace(state.channels[0], snr_db=0, rng_seed=1)
        _clone(state, 8)
        state.pdus = [
            _replace(pdu, comb_offset=index % 4, cyclic_shift=index // 4)
            for (index, pdu) in enumerate(state.pdus)
        ]
    elif case_num in [8416, 8417]:
        _set_bandwidth(state, 78)
    elif case_num in [8418, 8419]:
        _set_bandwidth(state, 133)


def _configure_srs_hopping_comb_users(state) -> None:
    """Configure the four comb offsets and authored cyclic-shift/hopping overrides."""
    _clone(state, 4)
    state.pdus = [
        _replace(pdu, comb_offset=index) for (index, pdu) in enumerate(state.pdus)
    ]
    for index, (cyclic_shift, hopping) in enumerate(
        zip((1, 2, 3), (1, 2, 1), strict=True), start=1
    ):
        state.pdus[index] = _replace(
            state.pdus[index],
            cyclic_shift=cyclic_shift,
            group_or_sequence_hopping=hopping,
        )


def _apply_srs_time_frequency_allocations(state, case_num):
    """Apply MATLAB's ordered CFG-row customization block."""
    # Multiple-allocation, time/comb-multiplexing, and multi-UE cases.
    if case_num == 8027:  # Two SRS allocations.
        _clone(state, 2)
        state.pdus[1] = _replace(
            state.pdus[1],
            antenna_ports=2,
            symbols=2,
            start_symbol=10,
            configuration_index=3,
        )
    elif case_num in [8028, 8407, 8413, 8541, 8549, 8551]:
        _clone(state, 4)
        state.pdus = [
            _replace(pdu, comb_offset=index) for index, pdu in enumerate(state.pdus)
        ]
    elif case_num == 8029:
        _configure_srs_hopping_comb_users(state)
    elif case_num == 8543:
        _clone(state, 3)
        state.pdus[1] = _replace(state.pdus[1], start_symbol=10)
        state.pdus[2] = _replace(state.pdus[2], start_symbol=11)
    elif case_num in [8030, 8031]:
        _clone(state, 5)
        for index, frequency_shift in enumerate((20, 40, 60, 80), start=1):
            state.pdus[index] = _replace(
                state.pdus[index], frequency_shift=frequency_shift
            )
    elif case_num in [8032, 8408, 8045]:
        _clone(state, 4)
        state.pdus = [
            _replace(pdu, start_symbol=9 + index)
            for index, pdu in enumerate(state.pdus)
        ]
        if case_num == 8045:
            state.pdus = [
                _replace(pdu, prg_size=prg_size)
                for pdu, prg_size in zip(state.pdus, (4, 8, 16, 272), strict=True)
            ]


def _apply_rntis(state: _State, rntis: Sequence[int | None]) -> None:
    for index, rnti in enumerate(rntis[: len(state.pdus)]):
        if rnti is not None:
            state.pdus[index] = _replace(state.pdus[index], rnti=rnti)


def _configure_cyclic_shift_users(
    state: _State, shifts: Sequence[int], *, channels: bool = False
) -> None:
    _clone(state, len(shifts), channels=channels)
    for index, cyclic_shift in enumerate(shifts):
        state.pdus[index] = _replace(state.pdus[index], cyclic_shift=cyclic_shift)


def _configure_delayed_users(
    state: _State, shifts: Sequence[int], delays_us: Sequence[float]
) -> None:
    _clone(state, len(shifts))
    state.time_domain = True
    for index, (cyclic_shift, delay_us) in enumerate(
        zip(shifts, delays_us, strict=True)
    ):
        state.pdus[index] = _replace(state.pdus[index], cyclic_shift=cyclic_shift)
        state.channels[index] = _replace(
            state.channels[index], delay_seconds=delay_us * 1e-6
        )


def _configure_gain_users(
    state: _State, shifts: Sequence[int], power_gains: Sequence[float]
) -> None:
    _clone(state, len(shifts))
    for index, (cyclic_shift, power_gain) in enumerate(
        zip(shifts, power_gains, strict=True)
    ):
        state.pdus[index] = _replace(state.pdus[index], cyclic_shift=cyclic_shift)
        state.channels[index] = _replace(
            state.channels[index], gain=math.sqrt(power_gain)
        )


def _enable_64t_dynamic_beamforming(state: _State) -> None:
    state.carrier = _replace(
        state.carrier,
        gnb_antennas=64,
        gnb_srs_antennas=64,
        downlink_fronthaul_ports=16,
        uplink_fronthaul_ports=16,
    )
    state.dynamic_bf = True


def _apply_late_case_customization(state: _State) -> None:
    """Apply MATLAB's post-expansion SRS and channel customizations."""
    case_num = state.case_id

    # Per-user RNTI overrides are applied after UE expansion.
    _apply_srs_expanded_rnti_cases(state, case_num)

    _apply_srs_beamforming_channel_cases(state, case_num)

    # Cyclic-shift multiplexing families.
    _apply_srs_cyclic_shift_cases(state, case_num)

    # Timing-offset/delay-estimation families.
    _apply_srs_timing_occasion_cases(state, case_num)

    # Per-user receive-power families.
    _apply_srs_user_delay_and_gain_cases(state, case_num)


@lru_cache(maxsize=1)
def _rows() -> tuple[tuple[SrsCfgRow, ...], dict[int, SrsCfgRow]]:
    ordered = tuple(SrsCfgRow.from_sequence(row) for row in CFG)
    indexed = {row.case_id: row for row in ordered}
    if len(indexed) != len(ordered):
        raise ValueError("duplicate SRS case IDs")
    return ordered, indexed


def gentv_rows() -> tuple[SrsCfgRow, ...]:
    return _rows()[0]


def gentv_cfg_row(case_id: int) -> SrsCfgRow:
    try:
        return _rows()[1][int(case_id)]
    except KeyError as error:
        raise ValueError(f"unknown SRS case {case_id}") from error


def gentv_case_ids(*, include_disabled: bool = False) -> tuple[int, ...]:
    return tuple(
        row.case_id
        for row in gentv_rows()
        if include_disabled or row.case_id not in DISABLED_RELEASE_10000
    )


DFT_GENTV_CASE_IDS = tuple(range(8568, 8576))


def dft_gentv_cfg_row(case_id: int) -> SrsCfgRow:
    if case_id not in DFT_GENTV_CASE_IDS:
        raise ValueError(f"unknown SRS DFT GenTV case {case_id}")
    return gentv_cfg_row(case_id)


def resolve_gentv_case(case_id: int, *, generate_tv: bool = True) -> SrsCaseConfig:
    try:
        row = _rows()[1][int(case_id)]
    except KeyError as error:
        raise ValueError(f"unknown SRS case {case_id}") from error

    if row.case_id in DFT_GENTV_CASE_IDS:
        reference = resolve_gentv_case(row.case_id - 9, generate_tv=generate_tv)
        return _replace(
            reference,
            case_id=row.case_id,
            algorithm=_replace(reference.algorithm, estimator=2),
            channels=tuple(
                _replace(channel, rng_seed=row.case_id)
                for channel in reference.channels
            ),
            rng_seed=row.case_id,
            source_row=row,
        )

    carrier = SrsCarrierConfig()
    seed = row.case_id
    pdu = SrsPduConfig(
        rnti=row.rnti,
        bwp_size=carrier.grid_resource_blocks,
        antenna_ports=row.antenna_ports,
        symbols=row.symbols,
        repetitions=row.repetitions,
        start_symbol=row.start_symbol,
        configuration_index=row.configuration_index,
        sequence_id=row.sequence_id,
        bandwidth_index=row.bandwidth_index,
        comb_size=row.comb_size,
        comb_offset=row.comb_offset,
        cyclic_shift=row.cyclic_shift,
        frequency_position=row.frequency_position,
        frequency_shift=row.frequency_shift,
        frequency_hopping=row.frequency_hopping,
        group_or_sequence_hopping=row.group_or_sequence_hopping,
        resource_type=row.resource_type,
        periodicity=row.periodicity,
        offset=row.offset,
        usage=_usage(row.case_id),
    )
    channel = SrsChannelConfig(
        snr_db=20.0,
        delay_seconds=0.0,
        cfo_hz=0.0,
        gain=1.0,
        rng_seed=seed,
        matrix_rng_offset=LLS_SRS_INITIAL_RNG_OFFSET,
        input_antennas=carrier.ue_antennas,
        output_antennas=carrier.gnb_antennas,
    )
    state = _State(
        case_id=row.case_id,
        carrier=carrier,
        pdus=[pdu],
        channels=[channel],
        slot_index=row.offset if row.resource_type > 0 else row.slot_index,
        algorithm=SrsAlgorithmConfig(
            normalization=0 if row.case_id in [8224, 8411] else 1
        ),
        rng_seed=seed,
    )

    # MATLAB: defaults -> CFG row -> ordered case customization.
    _apply_early_case_customization(state)
    _apply_late_case_customization(state)

    final = _finalize_srs_catalog_pdus(state)

    # LLS may intentionally retain an extra PDU descriptor while scheduling
    # fewer UEs (8076/8087/8088). Preserve it, but only bind scheduled channels.
    if len(state.channels) < state.scheduled_ues:
        state.channels.extend(
            deepcopy(state.channels[0])
            for _ in range(state.scheduled_ues - len(state.channels))
        )

    execution_compatibility, artifact_profile = resolve_srs_policies(row.case_id)
    channels = []
    for index, authored_channel in enumerate(state.channels[: state.scheduled_ues]):
        matrix_base = execution_compatibility.initial_matrix_rng_offset
        channels.append(
            _replace(
                authored_channel,
                matrix_rng_offset=(
                    matrix_base
                    + 2 * index * state.carrier.ue_antennas * state.carrier.gnb_antennas
                ),
                input_antennas=state.carrier.ue_antennas,
                output_antennas=state.carrier.gnb_antennas,
            )
        )

    return SrsCaseConfig(
        case_id=row.case_id,
        carrier=state.carrier,
        pdus=tuple(final),
        channels=tuple(channels),
        slot_index=state.slot_index,
        algorithm=state.algorithm,
        time_domain_simulation=state.time_domain,
        force_receive_zero=state.force_zero,
        dynamic_beamforming=state.dynamic_bf,
        bfp_width=state.bfp_width,
        generate_ue_tv=generate_tv,
        generate_yaml=False,
        rng_seed=state.rng_seed,
        scheduled_ue_count=state.scheduled_ues,
        compact_performance=False,
        source_row=row,
        artifact_reference_requested=False,
        execution_compatibility=execution_compatibility,
        artifact_profile=artifact_profile,
    )


def dft_gentv_case_config(case_id: int) -> SrsCaseConfig:
    return resolve_gentv_case(dft_gentv_cfg_row(case_id).case_id)


DFT_GENTV_SOURCE_SHA256 = sha256(
    repr(
        (
            "srs-dft-estimator-2-v1",
            tuple(dft_gentv_cfg_row(case_id) for case_id in DFT_GENTV_CASE_IDS),
        )
    ).encode()
).hexdigest()


# TC, RNTI, ports, symbols, repetitions, start symbol, config index, sequence ID,
# bandwidth index, comb size/offset, cyclic shift, frequency position/shift,
# frequency/group hopping, resource type, periodicity/offset, slot, required SNR

__all__ = [
    "CFG",
    "CFG_FIELD_NAMES",
    "DISABLED_RELEASE_10000",
    "DFT_GENTV_CASE_IDS",
    "DFT_GENTV_SOURCE_SHA256",
    "LLS_SRS_INITIAL_RNG_OFFSET",
    "SrsAlgorithmConfig",
    "SrsCaseConfig",
    "SrsCfgRow",
    "SrsChannelConfig",
    "SrsCarrierConfig",
    "SrsPduConfig",
    "gentv_case_ids",
    "dft_gentv_case_config",
    "dft_gentv_cfg_row",
    "gentv_cfg_row",
    "gentv_rows",
    "resolve_gentv_case",
]
