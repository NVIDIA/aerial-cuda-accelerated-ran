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

"""Source-checkout access to optional examples; ordinary aerial_lls needs no ML code."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from aerial_lls.bfw import BfwCaseConfig, resolve_gentv_case

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


@pytest.fixture(scope="module", autouse=True)
def single_thread_reference() -> Iterator[None]:
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def config() -> BfwCaseConfig:
    """Small standalone BFW case shared by callable and learned-model tests."""
    base = resolve_gentv_case(9054)
    return replace(
        base,
        source_row=None,
        groups=(
            replace(
                base.groups[0],
                prb_count=6,
                prb_group_count=3,
                target_snr_db=(5.0, 20.0),
            ),
        ),
        estimate_buffers=tuple(
            replace(e, prb_group_count=4, valid_prg_count=3)
            for e in base.estimate_buffers
        ),
        acceptance=replace(base.acceptance, minimum_sinr_db=None),
    )
