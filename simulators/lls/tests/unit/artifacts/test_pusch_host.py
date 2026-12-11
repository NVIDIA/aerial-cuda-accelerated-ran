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

"""PUSCH host materialization boundary contracts."""

import numpy as np
import torch

from aerial_lls.artifacts.pusch_host import alias_equal_tensors, host_snapshot


def test_host_snapshot_reuses_one_immutable_array() -> None:
    value = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    cache: dict[tuple[object, ...], object] = {}
    first = host_snapshot(value, cache)
    second = host_snapshot(value, cache)
    assert first is second
    np.testing.assert_array_equal(first, value.numpy())


def test_equal_tensor_aliases_share_the_host_snapshot() -> None:
    first = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    second = first.clone()
    cache: dict[tuple[object, ...], object] = {}
    alias_equal_tensors((first, second), cache)
    assert host_snapshot(first, cache) is host_snapshot(second, cache)
