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

"""MATLAB R2024a HDF5 compound-FP16 artifact compatibility."""

from __future__ import annotations

import ast
import inspect
import textwrap

import numpy as np

from aerial_lls.artifacts.serialization.hdf5_write_nv import _prepare_data
from aerial_lls.artifacts.srs import write_srs_gnb_cuphy
from aerial_lls.srs.receiver_tables import (
    derive_srs_receiver_tables,
    project_srs_corr_for_artifact,
)


def test_matlab_hdf5_fp16_option_preserves_shape_and_half_fields() -> None:
    values = np.asarray(
        [
            [0.49994659423828125 + 0.49994659423828125j, -0.75 + 0.25j],
            [1.0 - 2.0j, 0.0 + 0.0j],
        ],
        dtype=np.complex128,
    )

    converted = _prepare_data(
        np,
        values,
        use_fp16=True,
        matlab_hdf5_110=True,
    )

    assert converted.shape == (2, 2)
    assert converted.dtype == np.dtype([("re", "<f2"), ("im", "<f2")])
    np.testing.assert_array_equal(converted["re"], values.T.real.astype(np.float16))
    np.testing.assert_array_equal(converted["im"], values.T.imag.astype(np.float16))


def test_matlab_hdf5_option_rejects_non_double_complex_input() -> None:
    with np.testing.assert_raises_regex(ValueError, "requires complex128"):
        _prepare_data(
            np,
            np.ones((2, 2), dtype=np.complex64),
            use_fp16=True,
            matlab_hdf5_110=True,
        )


def test_r2026a_pdsch_fp16_projection_keeps_power_boundary() -> None:
    values = np.asarray([[0.001953125 + 0.5j]], dtype=np.complex128)

    converted = _prepare_data(np, values, use_fp16=True)

    assert converted["re"][0, 0] == np.float16(0.001953125)
    assert converted["im"][0, 0] == np.float16(0.5)


def test_r2026a_srs_corr_artifact_projects_live_table() -> None:
    tables = derive_srs_receiver_tables().srs_rkhs_tables

    projected = project_srs_corr_for_artifact(tables, 2)

    assert projected.dtype == np.complex64
    assert np.float16(projected[1, 1, 270].real) == np.float16(0.001953125)
    assert np.float16(projected[0, 0, 120].imag) == np.float16(0.002204895)


def test_srs_gnb_artifact_uses_nvidia_fp16_independent_of_estimator() -> None:
    tree = ast.parse(textwrap.dedent(inspect.getsource(write_srs_gnb_cuphy)))
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "project_srs_corr_for_artifact"
    ]

    assert len(calls) == 1
    assert len(calls[0].args) == 2
    assert calls[0].keywords == []
    assert (
        inspect.signature(project_srs_corr_for_artifact).parameters["algorithm"].default
        == 2
    )
