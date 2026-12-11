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

"""Translation of ``prach/readPreambleFormatTable.m``."""


def readPreambleFormatTable(preambleFormat, mu, isLastRaSlot):
    preamble_format = str(preambleFormat)
    mu = int(mu)
    combined = {
        "A1/B1": ("A1", "B1"),
        "A2/B2": ("A2", "B2"),
        "A3/B3": ("A3", "B3"),
    }
    if preamble_format in combined:
        preamble_format = combined[preamble_format][int(bool(isLastRaSlot))]

    k_const = 64
    long_formats = {
        "0": (839, 1250, 24576 * k_const, 3168 * k_const),
        "1": (839, 1250, 2 * 24576 * k_const, 21024 * k_const),
        "2": (839, 1250, 4 * 24576 * k_const, 4688 * k_const),
        "3": (839, 5000, 4 * 6144 * k_const, 3168 * k_const),
    }
    if preamble_format in long_formats:
        return long_formats[preamble_format]

    scale = 2.0 ** (-mu)
    short_formats = {
        "A1": (2 * 2048, 288),
        "A2": (4 * 2048, 576),
        "A3": (6 * 2048, 864),
        "B1": (2 * 2048, 216),
        "B2": (4 * 2048, 360),
        "B3": (6 * 2048, 504),
        "B4": (12 * 2048, 936),
        "C0": (2048, 1240),
        "C2": (4 * 2048, 2048),
    }
    if preamble_format not in short_formats:
        raise ValueError("preambleFormat is not supported ...")
    n_u, n_cp_ra = short_formats[preamble_format]
    return 139, 15000 * 2**mu, n_u * k_const * scale, n_cp_ra * k_const * scale
