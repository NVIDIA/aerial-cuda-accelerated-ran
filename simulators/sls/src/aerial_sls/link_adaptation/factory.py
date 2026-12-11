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

"""Runtime link-adaptation model selection."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .illa import ILLA
from .model import LinkAdaptationModel
from .olla import OLLA

if TYPE_CHECKING:
    from ..sim_params import SimParams

__all__ = ["link_adaptation_model_from_params"]


def link_adaptation_model_from_params(params: SimParams) -> LinkAdaptationModel:
    """Build the link-adaptation model selected by the PHY abstraction."""
    if params.phy_abs_method == 2:
        return LinkAdaptationModel(illa=ILLA(), olla=OLLA())
    raise NotImplementedError(f"phy_abs_method={params.phy_abs_method} is unsupported")
