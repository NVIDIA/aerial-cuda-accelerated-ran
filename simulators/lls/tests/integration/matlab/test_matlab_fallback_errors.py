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

"""Compatibility fallbacks preserve input errors without hiding execution failures."""

import importlib
from pathlib import Path
from types import ModuleType
from typing import NoReturn

import numpy as np
import pytest


@pytest.fixture(
    params=[
        "aerial_lls.catalogs.mixed_runtime",
        "aerial_lls.regression.launch_patterns._matlab_runtime",
    ]
)
def runtime(request: pytest.FixtureRequest) -> ModuleType:
    return importlib.import_module(request.param)


def test_expected_input_failures_keep_translated_fallbacks(
    runtime: ModuleType, tmp_path: Path
) -> None:
    assert not runtime.isvector(object())
    assert not runtime.isvector_or_scalar(object())
    assert runtime.isvector(np.zeros((1, 3)))
    assert runtime.isvector_or_scalar(np.zeros((1, 1)))
    assert runtime.fopen(tmp_path / "missing" / "file") == -1
    assert runtime.randn(-1) is None


@pytest.mark.parametrize("error", [KeyboardInterrupt, MemoryError, RuntimeError])
@pytest.mark.parametrize("helper", ["isvector", "isvector_or_scalar", "fopen", "randn"])
def test_unexpected_failures_escape_compatibility_fallbacks(
    runtime: ModuleType,
    helper: str,
    error: type[BaseException],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(*args: object, **kwargs: object) -> NoReturn:
        raise error("propagate original failure")

    if helper == "fopen":
        monkeypatch.setattr(runtime, "open", fail, raising=False)
        args = ("unused",)
    elif helper == "randn":
        monkeypatch.setattr(runtime.np.random, "randn", fail)
        args = (2,)
    else:

        class BrokenArray:
            size = property(fail)
            ndim = property(fail)

        args = (BrokenArray(),)

    with pytest.raises(error, match="propagate original failure"):
        getattr(runtime, helper)(*args)
