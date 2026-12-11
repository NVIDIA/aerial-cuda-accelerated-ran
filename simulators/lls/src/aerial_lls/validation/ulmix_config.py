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

"""Semantic comparison for live ULMIX configurations and LLS oracles."""

from __future__ import annotations

import gzip
import json
from numbers import Number
from pathlib import Path
from typing import Any, Iterable

from aerial_lls.catalogs.mixed_uplink.config import _plain, resolve_ulmix_case

_INACTIVE_ULMIX_SECTIONS = frozenset({"pdsch", "csirs", "Interf_Chan"})


def _semantic_equal(got: Any, expected: Any) -> bool:
    # MATLAB JSON preserves scalar row/column wrappers; the live resolver
    # intentionally normalizes them for typed Python consumers.
    if isinstance(got, list) and not isinstance(expected, list) and len(got) == 1:
        return _semantic_equal(got[0], expected)
    if isinstance(expected, list) and not isinstance(got, list) and len(expected) == 1:
        return _semantic_equal(got, expected[0])
    if isinstance(expected, dict):
        if not isinstance(got, dict):
            return False
        return all(
            key in got and _semantic_equal(got[key], value)
            for key, value in expected.items()
            if key != "matlabRngStream" and key not in _INACTIVE_ULMIX_SECTIONS
        )
    if isinstance(expected, list):
        return (
            isinstance(got, list)
            and len(got) == len(expected)
            and all(_semantic_equal(left, right) for left, right in zip(got, expected))
        )
    if isinstance(got, Number) and isinstance(expected, Number):
        return float(got) == float(expected)
    return got == expected


def compare_ulmix_config_oracle(
    oracle_path: Path | str,
    case_ids: Iterable[int] | None = None,
) -> tuple[int, ...]:
    """Return mismatching cases from an LLS frozen configuration oracle."""

    with gzip.open(Path(oracle_path), "rt", encoding="utf-8") as source:
        document = json.load(source)
    oracle = document["configs"]
    selected = (
        tuple(int(value) for value in oracle)
        if case_ids is None
        else tuple(int(value) for value in case_ids)
    )
    return tuple(
        case_id
        for case_id in selected
        if not _semantic_equal(
            _plain(resolve_ulmix_case(case_id).system), oracle[str(case_id)]
        )
    )


__all__ = ["compare_ulmix_config_oracle"]
