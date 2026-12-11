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

"""HARQ model construction."""

from .chase import ChaseHarq
from .ir import HarqIr
from .no_harq import NoHarq
from .params import HarqParams
from .protocol import HarqModel

__all__ = ["harq_model_from_params"]


def harq_model_from_params(params: HarqParams) -> HarqModel:
    """Construct the HARQ implementation selected by ``params.mode``."""
    mode = getattr(params, "mode", "ir")
    if mode == "off":
        return NoHarq(params)
    if mode == "chase":
        return ChaseHarq(params)
    if mode == "ir":
        return HarqIr(params)
    raise ValueError(f"Unknown HARQ mode {mode!r}")
