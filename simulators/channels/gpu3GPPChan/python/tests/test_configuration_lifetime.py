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

"""Detached external configuration elements survive list replacement."""

import gc

import pytest

import gpu3gppchan as chan


COLLECTIONS = [
    ("cell_config", chan.CellParam, "cid"),
    ("ut_config", chan.UtParamCfg, "uid"),
    ("ant_panel_config", chan.AntPanelConfig, "n_ant"),
    ("st_config", chan.StParam, "sid"),
]


@pytest.mark.parametrize("collection, element_type, field", COLLECTIONS)
@pytest.mark.parametrize("replacement_size", [0, 1, 8])
def test_element_survives_collection_replacement(
    collection: str, element_type: type, field: str, replacement_size: int
) -> None:
    config = chan.ExternalConfig()
    original = element_type()
    setattr(original, field, 7)
    other = element_type()
    setattr(other, field, 17)
    setattr(config, collection, [original, other])
    element = getattr(config, collection)[0]
    second_reference = getattr(config, collection)[0]
    other_element = getattr(config, collection)[1]

    replacement = element_type()
    setattr(replacement, field, 9)
    setattr(config, collection, [replacement] * replacement_size)
    gc.collect()

    assert getattr(element, field) == 7
    setattr(element, field, 11)
    assert getattr(second_reference, field) == 7
    assert all(getattr(item, field) == 9 for item in getattr(config, collection))

    del config, element
    gc.collect()
    assert getattr(second_reference, field) == 7
    del second_reference
    gc.collect()
    assert getattr(other_element, field) == 17


@pytest.mark.parametrize("collection, element_type, field", COLLECTIONS)
def test_elements_from_multiple_replacements_remain_independent(
    collection: str, element_type: type, field: str
) -> None:
    config = chan.ExternalConfig()
    references = []
    for value in (7, 9, 11):
        element = element_type()
        setattr(element, field, value)
        setattr(config, collection, [element])
        references.append(getattr(config, collection)[0])

    setattr(config, collection, [])
    del config
    gc.collect()

    assert [getattr(element, field) for element in references] == [7, 9, 11]


@pytest.mark.parametrize("collection, element_type, field", COLLECTIONS)
def test_current_collection_element_is_detached(
    collection: str, element_type: type, field: str
) -> None:
    config = chan.ExternalConfig()
    original = element_type()
    setattr(original, field, 7)
    setattr(config, collection, [original])
    element = getattr(config, collection)[0]
    setattr(element, field, 13)

    assert getattr(element, field) == 13
    assert getattr(getattr(config, collection)[0], field) == 7


@pytest.mark.parametrize("collection, element_type", [
    ("cell_config", chan.CellParam),
    ("ut_config", chan.UtParamCfg),
    ("st_config", chan.StParam),
])
def test_nested_coordinate_survives_collection_replacement(
    collection: str, element_type: type
) -> None:
    config = chan.ExternalConfig()
    original = element_type()
    original.loc = chan.Coordinate(1.0, 2.0, 3.0)
    setattr(config, collection, [original])
    coordinate = getattr(config, collection)[0].loc

    setattr(config, collection, [])
    del config
    gc.collect()

    assert (coordinate.x, coordinate.y, coordinate.z) == (1.0, 2.0, 3.0)
    coordinate.x = 5.0
    assert coordinate.x == 5.0
