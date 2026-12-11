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

"""Shared NR modulation and coding rows, independent of PHY construction.

Source: [3GPP TS 38.214 V17.2.0, Release 17, Table 5.1.3.1-2](
https://www.etsi.org/deliver/etsi_ts/138200_138299/138214/17.02.00_60/ts_138214v170200p.pdf#page=35),
"MCS index table 2 for PDSCH" (the 256-QAM table).

Rows retain standard MCS indices 0-27; reserved indices 28-31 are omitted.
Columns are ``(I_MCS, Q_m, 1024 * R, spectral_efficiency)``; scheduling,
curve keys, and beta keys all use the standard zero-based index.

Both parameter construction and table loading consume this constant, so its
module has no imports from either consumer.
"""

# Standard MCS index, modulation order, coding rate (x1024), spectral efficiency.
MCS_TABLE: list[list[float]] = [
    [0, 2, 120, 0.2344],
    [1, 2, 193, 0.377],
    [2, 2, 308, 0.6016],
    [3, 2, 449, 0.877],
    [4, 2, 602, 1.1758],
    [5, 4, 378, 1.4766],
    [6, 4, 434, 1.6953],
    [7, 4, 490, 1.9141],
    [8, 4, 553, 2.1602],
    [9, 4, 616, 2.4063],
    [10, 4, 658, 2.5703],
    [11, 6, 466, 2.7305],
    [12, 6, 517, 3.0293],
    [13, 6, 567, 3.3223],
    [14, 6, 616, 3.6094],
    [15, 6, 666, 3.9023],
    [16, 6, 719, 4.2129],
    [17, 6, 772, 4.5234],
    [18, 6, 822, 4.8164],
    [19, 6, 873, 5.1152],
    [20, 8, 682.5, 5.332],
    [21, 8, 711, 5.5547],
    [22, 8, 754, 5.8906],
    [23, 8, 797, 6.2266],
    [24, 8, 841, 6.5703],
    [25, 8, 885, 6.9141],
    [26, 8, 916.5, 7.1602],
    [27, 8, 948, 7.4063],
]

__all__ = ["MCS_TABLE"]
