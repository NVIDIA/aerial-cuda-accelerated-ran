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

"""Real HDF5 receiver coefficient output uses the canonical estimator tables."""

from pathlib import Path
from types import SimpleNamespace as NS

import h5py
import numpy as np
import pytest

from aerial_lls.artifacts import pusch_receiver_legacy as writer
from aerial_lls.artifacts.serialization.hdf5_write_nv import hdf5_write_nv
from aerial_lls.pusch.pusch_ChEst_LS_delayEst_MMSE import derive_chest_mmse_coeff


@pytest.mark.parametrize("mu", [None, 0, 1, 2, 3])
@pytest.mark.parametrize("explicit_shifts", [False, True])
def test_receiver_static_schema_preserves_canonical_coefficients(
    tmp_path: Path, mu: int | None, explicit_shifts: bool
) -> None:
    coefficients = derive_chest_mmse_coeff(1 if mu is None else mu, 0.4375e-6)
    coefficients.SimCtrl = NS(alg=NS(ChEst_alg_selector=1), genTV=NS())
    if explicit_shifts:
        coefficients.shiftSeq = coefficients.shiftSeq * (1 + 0.5j)
        coefficients.shiftSeq4 = coefficients.shiftSeq4 * (1 - 0.25j)
        coefficients.unShiftSeq = coefficients.unShiftSeq * (1 + 0.25j)
        coefficients.unShiftSeq4 = coefficients.unShiftSeq4 * (1 - 0.5j)
    table = NS(**coefficients)
    if not explicit_shifts:
        for field in ("shiftSeq", "shiftSeq4", "unShiftSeq", "unShiftSeq4"):
            delattr(table, field)
    params = NS(nPrb=2, symIdx_dmrs=[3, 10])
    if mu is not None:
        params.mu = mu
    actual = tmp_path / "receiver.h5"
    with h5py.File(actual, "w") as handle:
        writer._write_static_schema_placeholders(
            h5_file=handle,
            PuschParams=params,
            Xtf=np.zeros((24, 14, 2), dtype=np.complex64),
            rxData=NS(),
            puschTable=table,
        )
    expected = tmp_path / "coefficients.h5"
    with h5py.File(expected, "w") as handle:
        for dataset, field in (
            ("ShiftSeq", "shiftSeq"),
            ("ShiftSeq4", "shiftSeq4"),
            ("UnShiftSeq", "unShiftSeq"),
            ("UnShiftSeq4", "unShiftSeq4"),
        ):
            hdf5_write_nv(
                handle,
                dataset,
                np.asarray(getattr(coefficients, field), dtype=np.complex64).reshape(
                    -1, 1
                ),
                "fp16",
            )
    with h5py.File(actual) as handle, h5py.File(expected) as reference:
        for name in reference:
            assert handle[name].dtype == reference[name].dtype
            np.testing.assert_array_equal(handle[name][...], reference[name][...])
        expected_frequency = (
            np.stack(
                (coefficients.W_middle, coefficients.W_lower, coefficients.W_upper),
                axis=2,
            )
            .astype(np.float32)
            .transpose()
        )
        np.testing.assert_array_equal(handle["WFreq"][...], expected_frequency)
        assert handle["Ree_inv_ULPIA_input"].shape == (2, 2, 12)
        assert handle["Ree_inv_ULPIA_input"].dtype == np.float32
        np.testing.assert_array_equal(handle["dmrsSymbIdxs"][...], [[3], [10]])
        assert "ue_refBufferOffsets" in handle
