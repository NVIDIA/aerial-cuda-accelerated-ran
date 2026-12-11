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

"""Complete translation of ``config/initSrsBuff.m``."""

from __future__ import annotations

import numpy as np


def initSrsBuff(chan_BF, srsChEstBuffPrms):
    start_prb_group = int(srsChEstBuffPrms.startPrbGrp)
    group_count = int(srsChEstBuffPrms.nPrbGrp)
    return np.asarray(chan_BF)[start_prb_group : start_prb_group + group_count, :, :]
