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

"""Focused reentrancy gates for formerly process-global compatibility state."""

from __future__ import annotations

from contextvars import copy_context
from pathlib import Path

import pytest
import torch

from aerial_lls.runtime.configuration_context import getSimCtrl, simulation_control
from aerial_lls.runtime.numerical_policy import (
    RuntimeConfig,
    active_fidelity_mode,
    configured_precision,
)
from aerial_lls.test._runsim_command import working_directory


def test_runtime_policy_activation_is_scoped_and_restores_threads() -> None:
    original_threads = torch.get_num_threads()
    runtime = RuntimeConfig.create(
        device="cpu",
        fidelity="fast",
        precision="fp32",
        noise_backend="torch",
        torch_threads=max(1, original_threads - 1),
    )
    with runtime.activated():
        assert active_fidelity_mode() == "fast"
        assert configured_precision() == "fp32"
        assert torch.get_num_threads() == runtime.torch_threads
    assert torch.get_num_threads() == original_threads


def test_simulation_control_is_context_local_and_reversible() -> None:
    previous = getSimCtrl()
    outer = object()
    inner = object()
    with simulation_control(outer):
        assert getSimCtrl() is outer
        isolated = copy_context()

        def bind_inner() -> None:
            with simulation_control(inner):
                assert getSimCtrl() is inner
            assert getSimCtrl() is outer

        isolated.run(bind_inner)
        assert getSimCtrl() is outer
    assert getSimCtrl() is previous


def test_runsim_working_directory_restores_after_failure(tmp_path: Path) -> None:
    original = Path.cwd()
    destination = tmp_path / "runsim"
    with pytest.raises(RuntimeError, match="candidate"):
        with working_directory(destination):
            assert Path.cwd() == destination
            raise RuntimeError("candidate failure")
    assert Path.cwd() == original
