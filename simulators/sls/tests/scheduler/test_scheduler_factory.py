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

from __future__ import annotations

from types import SimpleNamespace
from typing import cast

import pytest

from aerial_sls.scheduler.factory import scheduler_model_from_params
from aerial_sls.sim_params import SimParams


def test_factory_defensively_rejects_unknown_algorithm() -> None:
    with pytest.raises(ValueError, match="unsupported scheduler algorithm 'unknown'"):
        scheduler_model_from_params(
            cast(SimParams, SimpleNamespace(scheduler=SimpleNamespace(algorithm="unknown")))
        )
