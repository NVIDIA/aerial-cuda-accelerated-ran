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

"""Schema-aware exact comparison for generated HDF5 artifacts."""

from __future__ import annotations

import hashlib
from pathlib import Path

import h5py
import numpy as np


def _arrays_equal(left: np.ndarray, right: np.ndarray) -> bool:
    if left.shape != right.shape or left.dtype != right.dtype:
        return False
    if not left.dtype.hasobject:
        return bool(np.array_equal(left, right))
    assert left.dtype.names is not None
    return all(
        np.array_equal(left[name][index], right[name][index])
        for name in left.dtype.names
        for index in range(left.shape[0])
    )


def _content_hash(value: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode())
    digest.update(str(value.shape).encode())
    if not value.dtype.hasobject:
        digest.update(np.ascontiguousarray(value).view(np.uint8))
    else:
        assert value.dtype.names is not None
        for name in value.dtype.names:
            for item in value[name]:
                digest.update(np.ascontiguousarray(item).view(np.uint8))
    return digest.hexdigest()


def compare_h5_exact(candidate: Path | str, reference: Path | str) -> dict[str, object]:
    """Compare artifact schema and values without relying on file byte layout."""

    candidate_path, reference_path = Path(candidate), Path(reference)
    datasets: list[dict[str, object]] = []
    passed = True
    with (
        h5py.File(candidate_path, "r") as actual,
        h5py.File(reference_path, "r") as expected,
    ):
        actual_names, expected_names = set(actual), set(expected)
        passed = actual_names == expected_names
        for name in sorted(actual_names | expected_names):
            if name not in actual or name not in expected:
                datasets.append(
                    {"name": name, "passed": False, "reason": "missing dataset"}
                )
                continue
            left, right = actual[name][()], expected[name][()]
            equal = _arrays_equal(left, right)
            passed &= equal
            datasets.append(
                {
                    "name": name,
                    "passed": bool(equal),
                    "shape": list(left.shape),
                    "dtype": str(left.dtype),
                    "content_sha256": _content_hash(left),
                }
            )
    return {
        "passed": bool(passed),
        "candidate_sha256": hashlib.sha256(candidate_path.read_bytes()).hexdigest(),
        "reference_sha256": hashlib.sha256(reference_path.read_bytes()).hexdigest(),
        "datasets": datasets,
    }


__all__ = ["compare_h5_exact"]
