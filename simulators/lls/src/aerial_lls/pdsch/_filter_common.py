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

"""Shared support for modern PDSCH channel-estimation filters."""

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from aerial_lls.runtime import configuration_context as set_sim_ctrl_module


def _delay_spread(win_size: Any) -> float:
    if win_size is not None:
        return float(win_size)
    control = set_sim_ctrl_module.SimCtrl
    return (
        float(control.delaySpread)
        if control is not None and control.delaySpread > 0
        else 2e-6
    )


def _sinc_tbf(values: ArrayLike) -> NDArray[np.float64]:
    values = np.asarray(values, dtype=float)
    output = np.ones_like(values)
    nonzero = values != 0
    output[nonzero] = np.sin(np.pi * values[nonzero]) / (np.pi * values[nonzero])
    return output
