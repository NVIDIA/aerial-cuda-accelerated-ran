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

"""Shared cell-assignment and YAML contracts for both compatibility runtimes."""

import importlib

import numpy as np
import pytest
import yaml


@pytest.fixture(
    params=[
        "aerial_lls.catalogs.mixed_runtime",
        "aerial_lls.regression.launch_patterns._matlab_runtime",
    ]
)
def runtime(request):
    return importlib.import_module(request.param)


def test_cell_assignment_broadcasts_and_keeps_column_major_selection(runtime):
    cells = runtime.cellarray(np.zeros((2, 2), dtype=object))
    cells[([1, 2], [1, 2])] = [11, 12, 13, 14]
    assert np.asarray(cells).tolist() == [[11, 13], [12, 14]]
    cells[([1, 2], 2)] = "repeat"
    assert np.asarray(cells).tolist() == [[11, "repeat"], [12, "repeat"]]
    before = np.asarray(cells).copy()
    cells[np.asarray([], dtype=int)] = [1, 2, 3]
    np.testing.assert_array_equal(np.asarray(cells), before)


def test_cell_assignment_rejects_mismatched_values_without_partial_writes(runtime):
    cells = runtime.cellarray([1, 2])
    with pytest.raises(ValueError, match="cell assignment size mismatch"):
        cells[[1, 2]] = [3, 4, 5]
    assert np.asarray(cells).tolist() == [[1, 2]]
    cells[[1, 2]] = np.asarray([[7], [8]])
    assert np.asarray(cells).tolist() == [[7, 8]]


def test_plain_values_distinguish_numeric_scalars_cell_scalars_and_matrix_rows(runtime):
    assert runtime._plain(runtime.matlabarray([[9]])) == 9
    assert runtime._plain(runtime.cellarray([9])) == [9]
    assert runtime._plain(runtime.matlabarray([[1, 2], [3, 4]])) == [[1, 2], [3, 4]]
    nested = runtime.cellarray([runtime.cellarray([5, 6])])
    assert runtime._plain(nested) == [5, 6]
    assert runtime._plain(np.asarray([[1], [2]])) == [1, 2]
    assert runtime._plain(np.int64(7)) == 7


def test_yaml_preserves_auto_cell_holes_and_unwraps_singleton_cells(runtime, tmp_path):
    auto = runtime._AutoCell()
    auto[1] = [runtime.struct("key", np.int64(4))]
    auto[3] = runtime.cellarray([8])
    value = runtime.struct(
        "items", auto, "matrix", runtime.matlabarray([[1, 2], [3, 4]])
    )
    path = tmp_path / "compatibility.yaml"
    runtime.WriteYaml(path, value)
    assert yaml.safe_load(path.read_text()) == {
        "items": [{"key": 4}, {}, 8],
        "matrix": [[1, 2], [3, 4]],
    }


@pytest.mark.parametrize(
    "selector,expected",
    [
        (2, 1),
        (np.asarray([2]), 1),
        (np.asarray([1, 3]), [0, 2]),
        (np.asarray([True, False, True]), [0, 2]),
        ([True, False, True], [0, 2]),
        (slice(1, 3), [0, 1, 2]),
    ],
)
def test_matlab_indices_preserve_scalar_vector_mask_and_slice_conversion(
    runtime, selector, expected
):
    array = runtime.matlabarray([[1, 2, 3]])
    indices = array.compute_indices(selector)
    assert len(indices) == 1
    np.testing.assert_array_equal(indices[0], expected)


def test_matlab_indices_keep_cartesian_shapes_colon_and_empty_slice_error(runtime):
    array = runtime.matlabarray([[1, 2, 3], [4, 5, 6]])
    rows, columns = array.compute_indices(([1, 2], [2, 3]))
    assert rows.shape == (2, 1) and columns.shape == (2,)
    np.testing.assert_array_equal(rows, [[0], [1]])
    np.testing.assert_array_equal(columns, [1, 2])
    assert array.compute_indices(runtime._Colon()) == (slice(None),)
    with pytest.raises(IndexError):
        runtime.matlabarray([]).compute_indices(slice(None))


@pytest.mark.parametrize(
    "values,index,expected",
    [
        ([4], 3, [[4, 0, 9]]),
        ([1, 2], 4, [[1, 2, 0, 9]]),
        ([[1], [2]], 4, [[1], [2], [0], [9]]),
        ([], (2, 3), [[0, 0, 0], [0, 0, 9]]),
    ],
)
def test_matlab_assignment_preserves_scalar_vector_and_empty_matrix_growth(
    runtime, values, index, expected
):
    array = runtime.matlabarray(values)
    array[index] = 9
    assert np.asarray(array).tolist() == expected


def test_matlab_assignment_keeps_linear_matrix_growth_error(runtime):
    array = runtime.matlabarray([[1, 2], [3, 4]])
    with pytest.raises(
        IndexError, match="One-dimensional resize works only on vectors"
    ):
        array[5] = 9
    assert np.asarray(array).tolist() == [[1, 2], [3, 4]]


def test_mixed_index_coercion_preserves_unexpected_scalar_failure():
    from aerial_lls.catalogs.mixed_runtime import matlabarray

    class BrokenScalar:
        def __int__(self):
            raise RuntimeError("scalar conversion failed")

        def __array__(self, dtype=None, copy=None):
            return np.asarray(2, dtype=dtype)

    with pytest.raises(RuntimeError, match="scalar conversion failed"):
        matlabarray([[1, 2, 3]]).compute_indices(BrokenScalar())
