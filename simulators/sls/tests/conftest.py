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

"""Shared pytest configuration.

Adds the tests/ directory to sys.path so that subdirectories can import
shared helpers (e.g. ``from _sim_params import sim_params``) without
needing package-relative imports.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))


@pytest.fixture(scope="session", autouse=True)
def suite_channel_backend() -> Iterator[str]:
    """Use a hardware-independent backend default during tests."""
    # Defer package initialization until pytest starts the session fixture.
    from aerial_sls.channel import config  # noqa: PLC0415

    saved = config.DEFAULT_BACKEND
    config.DEFAULT_BACKEND = "auto"
    try:
        yield saved
    finally:
        config.DEFAULT_BACKEND = saved


def pytest_configure(config: pytest.Config) -> None:
    # Each xdist worker otherwise inherits torch's default thread count (128 on
    # this machine), producing N_workers * 128 threads competing for the same
    # cores and making parallel runs slower than sequential. Give each worker
    # its fair share of CPUs instead: floor(cpu_count / worker_count).
    if hasattr(config, "workerinput"):
        worker_count = config.workerinput.get("workercount", 1)
        threads = max(1, (os.cpu_count() or 1) // worker_count)
        torch.set_num_threads(threads)
