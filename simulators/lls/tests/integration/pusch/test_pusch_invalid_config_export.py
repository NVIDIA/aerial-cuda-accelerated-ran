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

"""The advertised negative-PDU table retains authored column positions."""

import pytest

from aerial_lls.pusch import config_catalog


def test_all_advertised_catalog_exports_exist() -> None:
    assert all(hasattr(config_catalog, name) for name in config_catalog.__all__)


def test_catalog_star_import_exposes_negative_table() -> None:
    namespace = {}
    exec("from aerial_lls.pusch.config_catalog import *", namespace)
    assert namespace["INVALID_CFG"] is config_catalog.INVALID_CFG


def test_forwarding_catalog_exposes_the_same_negative_table() -> None:
    from aerial_lls.pusch.config_table import INVALID_CFG

    assert INVALID_CFG is config_catalog.INVALID_CFG


def test_negative_table_preserves_case_and_column_order() -> None:
    table = config_catalog.INVALID_CFG
    assert isinstance(table, list)
    assert [row[0] for row in table] == list(range(7702, 7713))
    assert all(isinstance(row, list) and len(row) == 47 for row in table)
    assert [
        i
        for i, field in enumerate(config_catalog.INVALID_CFG_FIELD_NAMES)
        if field == "TBSize"
    ] == [33, 45]


@pytest.mark.parametrize(
    ("case", "changed_columns"),
    [
        (7702, {1: 4}),
        (7703, {10: 32, 11: 6}),
        (7706, {39: 1707}),
        (7707, {39: 0}),
        (7708, {39: 255}),
        (7709, {33: 0}),
        (7710, {33: 0}),
        (7711, {33: 1}),
        (7712, {46: 2**24}),
    ],
)
def test_sparse_negative_rows_preserve_unchanged_sentinels(
    case: int, changed_columns: dict[int, int]
) -> None:
    row = next(row for row in config_catalog.INVALID_CFG if row[0] == case)
    assert {
        column: value for column, value in enumerate(row[1:], start=1) if value != -1
    } == changed_columns


def test_zero_and_out_of_range_rows_keep_distinct_tb_size_columns() -> None:
    rows = {row[0]: row for row in config_catalog.INVALID_CFG}
    assert rows[7704][1:46] == [0] * 45
    assert rows[7704][46] == -1
    assert rows[7705][3] == 2**32 - 1
    assert rows[7705][34] == 65536
    assert rows[7705][46] == -1
    assert rows[7712][34] == -1
    assert rows[7712][46] == 2**24
