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

"""HDF5 structure field layouts consumed by cuPHY test-vector readers."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

from aerial_lls.artifacts.serialization.hdf5_write_nv import hdf5_write_nv


def _roundtrip_structure(
    path: Path, values: dict[str, object] | list[dict[str, object]]
) -> np.ndarray:
    with h5py.File(path, "w") as output:
        hdf5_write_nv(output, "records", values)
    with h5py.File(path, "r") as output:
        return output["records"][:]


def test_uniform_structure_fields_keep_order_types_and_matlab_dimensions(
    tmp_path: Path,
) -> None:
    weights = np.array([[1, 2, 3], [4, 5, 6]], dtype="<i2")
    result = _roundtrip_structure(
        tmp_path / "records.h5",
        [
            {"enabled": True, "weights": weights, "gain": np.complex64(2 + 3j)},
            {"enabled": False, "weights": weights + 10, "gain": np.complex64(4 - 5j)},
        ],
    )
    assert result.dtype.names == ("enabled", "weights", "gain")
    assert result.dtype["enabled"] == np.dtype("u1")
    assert result.dtype["weights"].subdtype == (np.dtype("<i2"), (3, 2))
    assert result.dtype["gain"] == np.dtype([("re", "<f4"), ("im", "<f4")])
    np.testing.assert_array_equal(result["enabled"], [1, 0])
    np.testing.assert_array_equal(result["weights"][0], weights.T)
    np.testing.assert_array_equal(result["weights"][1], (weights + 10).T)
    np.testing.assert_array_equal(result["gain"]["re"], [2, 4])
    np.testing.assert_array_equal(result["gain"]["im"], [3, -5])
    np.testing.assert_array_equal(weights, [[1, 2, 3], [4, 5, 6]])


def test_singleton_fields_remain_scalars(tmp_path: Path) -> None:
    result = _roundtrip_structure(
        tmp_path / "scalars.h5",
        [
            {"count": np.array([[7]], dtype=np.uint16)},
            {"count": np.array([[8]], dtype=np.uint16)},
        ],
    )
    assert result.dtype["count"] == np.dtype("u2")
    assert result.dtype["count"].subdtype is None
    np.testing.assert_array_equal(result["count"], [7, 8])


def test_variable_length_fields_keep_column_major_order(tmp_path: Path) -> None:
    values = [
        {"samples": np.array([[1, 2], [3, 4]], dtype=np.int16)},
        {"samples": np.array([[5, 6, 7]], dtype=np.int16)},
    ]
    result = _roundtrip_structure(tmp_path / "variable.h5", values)
    assert h5py.check_dtype(vlen=result.dtype["samples"]) == np.dtype("i2")
    np.testing.assert_array_equal(result["samples"][0], [1, 3, 2, 4])
    np.testing.assert_array_equal(result["samples"][1], [5, 6, 7])


@pytest.mark.parametrize(
    "value,message",
    [
        ({"nested": 1}, "nested structure fields"),
        (np.array([object()], dtype=object), "supported primitive types"),
    ],
)
def test_unsupported_structure_fields_are_rejected(
    tmp_path: Path, value: object, message: str
) -> None:
    with pytest.raises(TypeError, match=message):
        _roundtrip_structure(tmp_path / "invalid.h5", {"field": value})


def test_nonuniform_fields_use_variable_length_members(tmp_path: Path) -> None:
    result = _roundtrip_structure(
        tmp_path / "nonuniform.h5",
        [{"samples": [1, 2]}, {"samples": [3, 4, 5]}],
    )
    assert h5py.check_dtype(vlen=result.dtype["samples"]) == np.dtype("i8")
    np.testing.assert_array_equal(result["samples"][0], [1, 2])
    np.testing.assert_array_equal(result["samples"][1], [3, 4, 5])


def test_complex_record_conversion_preserves_complex64_rounding_boundary() -> None:
    from aerial_lls.artifacts.serialization import hdf5_write_nv as writer

    midpoint_plus = 1 + 2**-11 + 2**-30
    values = np.asarray([[complex(midpoint_plus, -midpoint_plus)]])
    half = writer.complex16(values)
    single = writer.complex32(values)
    direct_half = writer.complex_to_compound(values, real_dtype="<f2")
    assert half.shape == (1, 1)
    assert half.dtype == np.dtype([("re", "<f2"), ("im", "<f2")])
    assert single.dtype == np.dtype([("re", "<f4"), ("im", "<f4")])
    assert half["re"].item() == 1.0
    assert half["im"].item() == -1.0
    assert single["re"].item() == 1.00048828125
    assert direct_half["re"].item() == 1.0009765625


def test_declared_record_fields_preserve_scalar_and_subarray_specs() -> None:
    from aerial_lls.artifacts.serialization import hdf5_write_nv as writer

    record = writer.compound_record(
        [
            ("scalar", "<u4", 7),
            ("vector", ("<u4", (2,)), [8, 9]),
        ]
    )
    inferred = writer.compound_scalar([("scalar", "<u4", [7])])
    assert record.shape == (1,)
    assert record.dtype["scalar"].subdtype is None
    assert record.dtype["vector"].subdtype == (np.dtype("<u4"), (2,))
    assert inferred.dtype["scalar"].subdtype == (np.dtype("<u4"), (1,))
    np.testing.assert_array_equal(record["vector"], [[8, 9]])
