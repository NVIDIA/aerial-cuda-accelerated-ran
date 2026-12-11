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

"""Exact-key PHY abstraction; imported curves are not fresh channel calibration."""

__all__ = [
    "CurveBundle",
    "CurveKey",
    "CurveRecord",
    "load_bundle",
    "key_from_pusch",
    "code_block_bler",
    "interpolate_bler",
    "reconstruct_curve",
    "effective_sinr",
    "transport_bler",
]

from .curves import (
    code_block_bler,
    effective_sinr,
    interpolate_bler,
    reconstruct_curve,
    transport_bler,
)
from .tables import CurveBundle, CurveKey, CurveRecord, key_from_pusch, load_bundle
