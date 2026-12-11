#!/usr/bin/env python3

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

import warnings

# Bokeh 3.x warns when a ColumnDataSource carries int64 columns whose values
# exceed JavaScript's safe-integer range (2**53). Our nanosecond epoch
# timestamps (e.g. t0_timestamp, log_timestamp) are ~1.7e18 and trip this on
# every plot. The plots use datetime / relative-time axes, so this only
# concerns the raw integer columns retained for tooltips and pandas merges -
# the rendered output is unaffected. Silence the specific message so it does
# not flood the post-processing logs. (Bokeh 2.4.3, used before the Ubuntu
# 24.04 / Python 3.12 migration, did not emit this warning.)
warnings.filterwarnings(
    "ignore",
    message="out of range integer may result in loss of precision",
)

