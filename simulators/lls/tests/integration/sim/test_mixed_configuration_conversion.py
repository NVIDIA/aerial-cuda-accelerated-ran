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

"""Mixed-channel configuration representation and in-place normalization contracts."""

import importlib

import numpy as np
import pytest

from aerial_lls.interop.matlab.structure import MatlabStruct


@pytest.fixture(
    params=[
        "aerial_lls.catalogs.mixed_downlink.live_support",
        "aerial_lls.catalogs.mixed_uplink.live_support",
    ]
)
def converter(request):
    return importlib.import_module(request.param)


def test_top_level_empty_channels_keep_auto_cells_and_ordinary_lists_keep_array_layout(
    converter,
):
    value = MatlabStruct(
        pusch=[], misc=[], words=["a", "b"], children=[{"value": 1}, {"value": 2}]
    )
    converted = converter._to_smop(value, top_level=True)
    assert isinstance(converted.pusch, converter._smop._AutoCell)
    assert isinstance(converted.misc, converter._smop.matlabarray)
    assert isinstance(converted.words, converter._smop.cellarray)
    assert isinstance(converted.children, converter._smop._AutoCell)
    assert converter._to_lls(converted) == value
    assert isinstance(
        converter._to_smop(value, top_level=False).pusch, converter._smop.matlabarray
    )


def test_configuration_arrays_keep_scalar_empty_vector_matrix_and_ragged_layouts(
    converter,
):
    assert converter._to_lls(np.empty((0, 2))) == []
    assert converter._to_lls(np.asarray([[7]])) == 7
    assert converter._to_lls(np.asarray([[1], [2]])) == [1, 2]
    assert converter._to_lls(np.asarray([[1, 2], [3, 4]])) == [[1, 2], [3, 4]]
    converted = converter._to_smop([np.asarray([1, 2]), np.asarray([3])])
    assert isinstance(converted, converter._smop.cellarray)
    assert converter._to_lls(converted) == [[1, 2], 3]
    assert converter._to_lls(np.float32(1.5)) == 1.5


def test_copy_preserves_struct_types_and_separates_mutable_children(converter):
    original = converter._to_smop({"pusch": [{"value": 3}], "matrix": [[1, 2], [3, 4]]})
    copied = converter.copy(original)
    copied.pusch[1].value = 9
    assert original.pusch[1].value == 3
    assert converter._to_lls(copied)["pusch"] == [{"value": 9}]
    numeric = np.asarray([[1, 2], [3, 4]], order="F")
    assert converter._to_smop(numeric) is numeric
    assert not np.shares_memory(converter.copy(numeric), numeric)


@pytest.mark.parametrize("slot_indices", [2, (1, 3)])
def test_ulmix_normalization_retains_single_level_unwrap_and_mutation_identity(
    slot_indices,
):
    from aerial_lls.catalogs.mixed_uplink.live_support import normalize_ulmix_syspar

    pair = [12, 13]
    inner = [15]
    rows = [[11], pair, (14,), [inner]]
    pdu = MatlabStruct(calcCsi2Size_prmOffsets=rows.copy())
    source = MatlabStruct(
        table={"cache": 1},
        pdsch=[1],
        csirs=[2],
        Interf_Chan=[3],
        SimCtrl=MatlabStruct(
            genTV=MatlabStruct(slotIdx=slot_indices),
            csi2Maps_bufferStartIdxs=rows.copy(),
        ),
        pusch=[pdu],
    )
    assert normalize_ulmix_syspar(source) is source
    assert (
        "table" not in source
        and source.pdsch == source.csirs == source.Interf_Chan == []
    )
    assert source.SimCtrl.genTV.slotIdx == ([2] if slot_indices == 2 else slot_indices)
    assert source.SimCtrl.csi2Maps_bufferStartIdxs == [11, pair, (14,), inner]
    assert source.SimCtrl.csi2Maps_bufferStartIdxs[1] is pair
    assert pdu.calcCsi2Size_prmOffsets[-1] is inner
    assert pdu.calcCsi2Size_prmValues == []


def test_catalog_conversion_owner_preserves_fortran_cell_order_and_runtime_types():
    from aerial_lls.catalogs import mixed_runtime as runtime

    cells = np.empty((2, 2), dtype=object)
    cells[0, 0], cells[1, 0], cells[0, 1], cells[1, 1] = "a", "b", "c", "d"
    converted = runtime._to_smop({"pusch": [], "words": ["a", "b"]}, top_level=True)
    assert isinstance(converted, runtime.struct)
    assert isinstance(converted.pusch, runtime._AutoCell)
    assert isinstance(converted.words, runtime.cellarray)
    assert runtime._to_lls(runtime.cellarray(cells)) == ["a", "b", "c", "d"]
    assert runtime._to_lls(converted) == {"pusch": [], "words": ["a", "b"]}
