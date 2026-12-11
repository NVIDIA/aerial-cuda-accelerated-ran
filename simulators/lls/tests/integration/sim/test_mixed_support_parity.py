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

"""Exact ordered-content baseline for MATLAB-derived mixed support data."""

from __future__ import annotations

from hashlib import sha256
from types import ModuleType

import pytest

from aerial_lls.catalogs.mixed_downlink import support_tables as downlink
from aerial_lls.catalogs.mixed_matlab_sequences import repeat_each, repeat_value, tile
from aerial_lls.catalogs.mixed_uplink import support_tables as uplink

_BASELINE = {
    "dlmix": {
        "support": (
            6,
            2610,
            "6f278c80c512fdf6fa70bc7dfa4d02a151e231725bcbb1e12bd98e38bb76392e",
        ),
        "maps": (
            9,
            19972,
            "2a8a8b488a6d246f16dfab41ceb8136f214074c996a2aafe4f5ac1c90b06aa3b",
        ),
    },
    "ulmix": {
        "support": (
            5,
            1753,
            "4f4020571fcf37b563242dc72c0161ad7a827b88dbdc7bda2f0f4017f85081d5",
        ),
        "maps": (
            12,
            17006,
            "478fda5955d5b131220b6f3ed76aa0f41112db685bb132bd4f1c11bbfb7c2f7c",
        ),
    },
}

_TABLE_BASELINE = {
    "dlmix": {
        "CFG_Cell": (
            16,
            "a6cfb2e6f9432f8a7255cc08208de8e0a498a46f9720b276ec4e003e9ff026ae",
        ),
        "CFG_SSB": (
            25,
            "c782ce2ca6fc8772d6a4182ba275138db0c82679c968f43ede99c6974c0bee6e",
        ),
        "CFG_PDCCH": (
            92,
            "7f9191681609dca171c2c1f151ed06493fec1e88037ace30164333043cd7f63e",
        ),
        "CFG_PDSCH": (
            2339,
            "b7dc342d45edc7fc2c7df734bd6f4907d23f66ae88089068d9ee4d69a611ce32",
        ),
        "CFG_CSIRS": (
            133,
            "86ce75aa3ad64c19817765ae7fe2fd1012033a0ca106de884fc1065d38b29e11",
        ),
        "CFG_PRACH": (
            5,
            "66fad0e3524c58b65c1012fff490ff1bf38ef2371a6634f7f5d88b170476ea50",
        ),
        "CFG": (
            10713,
            "a0e652592bb245b12dba2060394a0aba90ad2970186514b4e14dba1dc3bc1fb6",
        ),
    },
    "ulmix": {
        "CFG_Cell": (
            16,
            "c6d7658586a292c6f3aa8f9e8eb61a773a92ac5a5b3e680485c846049683639e",
        ),
        "CFG_PRACH": (
            85,
            "7e717c2448a4960cfef13662481d26d0225f751850c6bb8922c485bfa47eb77f",
        ),
        "CFG_PUCCH": (
            110,
            "6b200373359f6adfd04d8b299122fe82df859c30845407446c79b6dd07689689",
        ),
        "CFG_PUSCH": (
            1500,
            "ef7ce74dfaf936ec2a60e3521debd262c17317203aecb6a66bc664c7875df6c3",
        ),
        "CFG_SRS": (
            42,
            "9c0ff9b23cd9693eef2921beb5b39b7550ec89d09aaacfb6d220d0cea8068388",
        ),
        "CFG": (
            6925,
            "57004d26eb3a663df124ed15c487fd104d76ba2808f9ea3babd6182e815d9c61",
        ),
    },
}


def _retained_tables(module: ModuleType) -> dict[str, tuple[tuple[object, ...], ...]]:
    """Preserve existing support rows independently of the new mixed patterns."""
    added = (
        {
            "CFG_PDCCH": set(range(93, 96)),
            "CFG_PDSCH": set(range(1256, 1292)) | set(range(3085, 3133)),
            "CFG_CSIRS": set(range(134, 141)),
            "CFG": set(range(8872, 9112)) | set(range(13967, 14012)),
        }
        if module is downlink
        else {
            "CFG_PRACH": {86},
            "CFG_PUSCH": set(range(1117, 1181)) | set(range(2385, 2417)),
            "CFG": set(range(9016, 9396)),
        }
    )
    return {
        name: tuple(row for row in rows if row[0] not in added.get(name, ()))
        for name, rows in module.TABLES.items()
    }


def _retained_maps(module: ModuleType) -> dict[str, tuple[tuple[int, object], ...]]:
    """New pattern behavior is covered in test_mixed_pattern_config."""
    new_names = {
        "ueSnrMap",
        "ldpcPerUeMaxIterMap",
        "enableUlP2pChanMap",
        "puschSeedOffsetMap",
    }
    new_cases = (
        set(range(8872, 9112)) | set(range(13967, 14012))
        if module is downlink
        else set(range(9016, 9396))
    )
    return {
        name: tuple(
            (case, value)
            for case, value in rows
            if case not in new_cases and not (name == "srsRntiStartMap" and case == 763)
        )
        for name, rows in module.MAPS.items()
        if name not in new_names
    }


@pytest.mark.parametrize("name,module", [("dlmix", downlink), ("ulmix", uplink)])
def test_mixed_support_matches_pre_refactor_content(name, module) -> None:
    """Check values, container types, row order, and map insertion order."""

    retained = _retained_tables(module)
    support = {name: retained[name] for name in module.SUPPORT_TABLES}
    for kind, items in (("support", support), ("maps", _retained_maps(module))):
        table_count, row_count, digest = _BASELINE[name][kind]
        assert len(items) == table_count
        assert sum(len(rows) for rows in items.values()) == row_count
        assert sha256(repr(items).encode("utf-8")).hexdigest() == digest


@pytest.mark.parametrize("name,module", [("dlmix", downlink), ("ulmix", uplink)])
def test_each_mixed_table_matches_pre_refactor_content(name, module) -> None:
    """Localize a parity failure to its channel table or main case catalog."""

    assert tuple(module.TABLES) == tuple(_TABLE_BASELINE[name])
    for table_name, (row_count, digest) in _TABLE_BASELINE[name].items():
        rows = _retained_tables(module)[table_name]
        assert len(rows) == row_count, table_name
        assert sha256(repr(rows).encode("utf-8")).hexdigest() == digest, table_name


@pytest.mark.parametrize("module", [downlink, uplink])
def test_mixed_support_maps_preserve_distinct_mutable_values(module) -> None:
    """Repeated mutable map values must not alias after rule expansion."""

    for entries in module.MAPS.values():
        lists = [value for _, value in entries if isinstance(value, list)]
        assert len({id(value) for value in lists}) == len(lists)


def test_matlab_dlmix_cell_index_formulas() -> None:
    """Examples from MATLAB testCompGenTV_dlmix pattern loops."""

    cell_idx = dict(downlink.MAPS["CellIdxInPatternMap"])
    assert [cell_idx[case] for case in range(7472, 7496)] == list(range(24))
    assert [cell_idx[case] for case in range(7520, 7560)] == list(range(40))


def test_matlab_ulmix_pattern_60_formulas() -> None:
    """Pattern 60 in MATLAB testCompGenTV_ulmix uses mod(i-3600, 40)."""

    cell_idx = dict(uplink.MAPS["CellIdxInPatternMap"])
    ota = dict(uplink.MAPS["enableOtaMap"])
    uci = dict(uplink.MAPS["UciOnPuschMap"])
    for case in range(3600, 3760):
        assert cell_idx[case] == (case - 3600) % 40
        assert ota[case] == 1
        assert uci[case] == "7beams_4_37_5"


def test_matlab_flat_sequence_operations_preserve_list_values() -> None:
    """MATLAB PDCCH/PUCCH rows use ones, repelem, and one-row repmat."""

    assert repeat_value(1, 46) == [1] * 46
    assert repeat_each(range(3), 12) == [value for value in range(3) for _ in range(12)]
    assert tile(range(3), 16) == list(range(3)) * 16
