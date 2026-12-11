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

"""Translation of the Batch-2 leaf ``ssb/findSsbSymIdx.m``."""

from __future__ import annotations


def _case_c_ssb_repetitions(
    carrier_frequency_ghz: float, duplex_mode: int
) -> list[int] | None:
    """Select case-C repetition indices using the existing duplex-dependent FR1 threshold."""
    frequency_threshold_ghz = 3 if duplex_mode == 0 else 2.4
    repetition_indices = (
        [0, 1]
        if carrier_frequency_ghz <= frequency_threshold_ghz
        else [0, 1, 2, 3]
        if carrier_frequency_ghz <= 6
        else None
    )
    return repetition_indices


def findSsbSymIdx(fc, duplex, caseType, ssb):
    if ssb.cfgTx:
        return list(ssb.symIdxInFrame)
    if caseType == "case_A":
        symbols, base = [2, 8], 14
        repetitions = [0, 1] if fc <= 3 else [0, 1, 2, 3] if fc <= 6 else None
    elif caseType == "case_B":
        symbols, base = [4, 8, 16, 20], 28
        repetitions = [0] if fc <= 3 else [0, 1] if fc <= 6 else None
    elif caseType == "case_C":
        symbols, base = [2, 8], 14
        repetitions = _case_c_ssb_repetitions(fc, duplex)
    elif caseType in ("case_D", "case_E"):
        raise ValueError(f"SSB {caseType} is left TBD by the MATLAB source")
    else:
        raise ValueError("SSB case type is not supported")
    if repetitions is None:
        raise ValueError("carrier frequency is not supported for the SSB case")
    return [
        symbol + repetition * base for repetition in repetitions for symbol in symbols
    ]
