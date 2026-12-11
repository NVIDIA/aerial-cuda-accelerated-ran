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

"""Regression-profile graph qualification matrix gates."""

from __future__ import annotations

import pytest

from aerial_lls.regression.graph_qualification import (
    catalog_graph_qualification_matrix,
    graph_qualification_matrix,
)


def test_level3_and_level2_expand_every_selected_case() -> None:
    level3 = graph_qualification_matrix(3)
    level2 = graph_qualification_matrix(2)
    assert len(level3.records) == 24
    assert len(level2.records) == 261
    assert set(level3.by_channel) == {
        "ssb",
        "pdcch",
        "pdsch",
        "csirs",
        "prach",
        "pucch",
        "pusch",
        "srs",
        "bfw",
        "dlmix",
        "ulmix",
    }
    assert {record.capability for record in level3.by_channel["dlmix"]} == {
        "graph_slot"
    }
    assert {record.capability for record in level3.by_channel["pusch"]} == {
        "graph_stage"
    }
    level3.require_complete()


def test_level1_requires_authoritative_full_catalog_inventories() -> None:
    with pytest.raises(ValueError, match="ssb catalog inventory"):
        graph_qualification_matrix(1)
    inventories = {
        channel: (index,)
        for index, channel in enumerate(
            (
                "ssb",
                "pdcch",
                "pdsch",
                "csirs",
                "prach",
                "pucch",
                "pusch",
                "srs",
                "bfw",
            ),
            start=1,
        )
    }
    inventories["dlmix"] = tuple(range(2722))
    inventories["ulmix"] = tuple(range(1180))
    matrix = graph_qualification_matrix(1, full_case_inventory=inventories)
    assert all(matrix.by_channel[channel] for channel in inventories)
    assert len(matrix.by_channel["dlmix"]) > 200
    assert len(matrix.by_channel["ulmix"]) > 200


def test_level1_catalog_matrix_matches_registered_inventory() -> None:
    matrix = catalog_graph_qualification_matrix(1)

    # PUSCH DFT rows 7377/7378 are unregistered in the current catalog.
    assert len(matrix.records) == 6572
    assert all(record.capability != "eager_only" for record in matrix.records)
