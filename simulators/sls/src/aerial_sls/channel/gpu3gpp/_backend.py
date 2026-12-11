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

"""gpu3gppchan channel-model backend (``channel.backend = "gpu3gpp"``).

Imported **lazily** by :func:`aerial_sls.channel.backend.get_channel_backend`,
only when the backend is selected, so native CPU and macOS runs do not import
the CUDA dependency.

This backend produces ``H`` as the *full* physical channel (pathloss + shadow
fading + antenna + small-scale all folded in) from NVIDIA's ``gpu3gppchan``
TR 38.901 CUDA package, returning a :class:`~aerial_sls.channel.gpu3gpp.channel.Gpu3gppChannel`.
See that module for the geometry/antenna mapping and the ``run_mode=4`` choice.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from ..backend import ChannelBackend, require_supported_granularity
from .channel import Gpu3gppChannel, _require_gpu3gpp

if TYPE_CHECKING:
    from ...sim_params import SimParams
    from ..model import ChannelModel

__all__ = ["Gpu3gppChannelBackend"]


class Gpu3gppChannelBackend(ChannelBackend):
    """Channel backend that builds ``H`` with the ``gpu3gppchan`` CUDA package.

    Imported lazily when the backend is selected.
    """

    name = "gpu3gpp"

    def __init__(self, model: str = "UMa") -> None:
        """Construct the gpu3gpp backend for ``model`` (requires ``gpu3gppchan``)."""
        _require_gpu3gpp()
        self._model = model

    def make_channel_model(
        self,
        p: SimParams,
        *,
        generator: torch.Generator | None = None,  # noqa: ARG002
    ) -> ChannelModel:
        """Return a :class:`~aerial_sls.channel.gpu3gpp.channel.Gpu3gppChannel` for ``p``."""
        require_supported_granularity(p, "gpu3gpp")
        return Gpu3gppChannel.from_params(p)
