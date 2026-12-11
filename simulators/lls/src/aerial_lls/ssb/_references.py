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

"""Borrowed resource indices and reference sequences for one SSB mapping."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

_SsbArray = np.ndarray | torch.Tensor


@dataclass(frozen=True, slots=True, kw_only=True)
class _SsbReferences:
    pbch_indices: _SsbArray
    dmrs_indices: _SsbArray
    pss_indices: _SsbArray
    sss_indices: _SsbArray
    dmrs_sequence: _SsbArray
    pss_sequence: _SsbArray
    sss_sequence: _SsbArray
