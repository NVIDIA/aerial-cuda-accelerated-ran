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

"""Toolbox-free sinc helper for standalone SRS TV authoring."""

import numpy as np


def sinc_tbf(values):
    values = np.asarray(values)
    output = np.zeros(values.shape, dtype=np.result_type(values, np.float64))
    nonzero = values != 0
    output[nonzero] = np.sin(np.pi * values[nonzero]) / (np.pi * values[nonzero])
    output[~nonzero] = 1
    return output


__all__ = ["sinc_tbf"]
