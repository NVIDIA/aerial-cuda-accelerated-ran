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

"""Build the standalone SRS compatibility PDU."""

from aerial_lls.interop.matlab.structure import struct


def assign_pdu():
    resources = []
    for symbol in range(2):
        for comb_offset in range(4):
            resources.append(
                struct(
                    numAntPorts=2,
                    numSymbols=0,
                    numRepetitions=0,
                    timeStartPosition=12 + symbol,
                    sequenceId=32,
                    configIndex=63,
                    bandwidthIndex=0,
                    combSize=1,
                    combOffset=comb_offset,
                    cyclicShift=0,
                    frequencyPosition=0,
                    frequencyShift=0,
                )
            )
    return resources


__all__ = ["assign_pdu"]
