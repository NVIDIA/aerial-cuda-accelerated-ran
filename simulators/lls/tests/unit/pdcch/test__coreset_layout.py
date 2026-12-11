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

"""CORESET records preserve sparse resource geometry and mutable lookup views."""

from __future__ import annotations

import numpy as np
import pytest

from aerial_lls.interop.matlab.structure import struct
from aerial_lls.pdcch import detector, waveform


def _parameters(interleaved, coreset_type):
    return struct(
        FreqDomainResource0=0b101 << 29,
        FreqDomainResource1=0,
        n_sym=2,
        bundleSize=2,
        interleaveSize=3,
        interleaved=interleaved,
        shiftIdx=1,
        CoreSetType=coreset_type,
        start_rb=12,
    )


@pytest.mark.parametrize(
    "module,direction", [(waveform, "transmit"), (detector, "receive")]
)
@pytest.mark.parametrize("interleaved", [False, True])
@pytest.mark.parametrize("coreset_type", [0, 1])
def test_coreset_layout_keeps_sparse_mapping_and_live_lookup_lists(
    module, direction, interleaved, coreset_type
):
    parameters = _parameters(interleaved, coreset_type)
    produce = getattr(module, f"_pdcch_{direction}_coreset_layout")
    mask = getattr(module, f"_pdcch_{direction}_dci_bundle_mask")
    layout = produce(parameters)
    base_offsets = np.array([0, 2, 3, 4, 6, 7, 8, 10, 11])
    if interleaved:
        assert layout.bundle_size == 2
        assert layout.physical_bundle_count == 18
        assert layout.physical_bundle_table == [
            0,
            1,
            2,
            3,
            4,
            5,
            12,
            13,
            14,
            15,
            16,
            17,
        ]
        assert layout.bundle_mapping == [1, 5, 9, 2, 6, 10, 3, 7, 11, 4, 8, 0]
        assert layout.dmrs_per_bundle_symbol == 3.0
        assert layout.prbs_per_bundle_symbol == 1
        np.testing.assert_array_equal(layout.qam_subcarrier_offsets, base_offsets)
        selected_lookup = 1
        expected_mask_indices = [3, 5, 15]
    else:
        assert layout.bundle_size == 6
        assert layout.physical_bundle_count == 6
        assert layout.physical_bundle_table == [0, 1, 4, 5]
        assert layout.bundle_mapping == [0, 1, 2, 3]
        assert layout.dmrs_per_bundle_symbol == 9.0
        assert layout.prbs_per_bundle_symbol == 3
        np.testing.assert_array_equal(
            layout.qam_subcarrier_offsets,
            np.concatenate([base_offsets, base_offsets + 12, base_offsets + 24]),
        )
        selected_lookup = 0
        expected_mask_indices = [3]
    assert layout.dmrs_end_rb == (18 if coreset_type == 0 else 30)
    assert isinstance(layout.dmrs_per_bundle_symbol, (float, np.floating))
    lookup = layout.physical_bundle_table
    lookup[selected_lookup] = 3
    actual = mask(layout=layout, dci=struct(cceIdx=0, aggrL=1))
    assert layout.physical_bundle_table is lookup
    np.testing.assert_array_equal(np.flatnonzero(actual), expected_mask_indices)


@pytest.mark.parametrize(
    "module,direction", [(waveform, "transmit"), (detector, "receive")]
)
def test_coreset_layout_preserves_fractional_reference_count_and_invalid_c(
    module, direction
):
    produce = getattr(module, f"_pdcch_{direction}_coreset_layout")
    parameters = _parameters(True, 0)
    parameters.bundleSize = 3
    parameters.interleaveSize = 2
    assert produce(parameters).dmrs_per_bundle_symbol == 4.5
    parameters.n_sym = 1
    parameters.bundleSize = 6
    parameters.interleaveSize = 4
    with pytest.raises(ValueError, match="C is not an integer"):
        produce(parameters)
