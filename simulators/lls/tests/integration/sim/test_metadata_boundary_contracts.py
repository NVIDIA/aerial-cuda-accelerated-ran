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

"""Contracts for authored leaf paths, fronthaul validation and report boundaries."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from aerial_lls.fronthaul import CompressionProfile, FronthaulTransfer
from aerial_lls.sim.runsim.configuration import document_leaf_paths
from aerial_lls.validation.runregression_validation import (
    SECTION_RULE,
    _markdown_console_output,
)


def test_authored_leaf_paths_preserve_empty_containers_and_array_indices() -> None:
    document = {
        "z": [{"b": 2, "a": []}],
        "matrix": np.array([[1, 2], [3, 4]]),
        "empty": {},
        "zero": np.array([]),
        "tuple": (None, {"x": 0}),
    }
    assert document_leaf_paths(document) == (
        "empty",
        "matrix[0][0]",
        "matrix[0][1]",
        "matrix[1][0]",
        "matrix[1][1]",
        "tuple[0]",
        "tuple[1].x",
        "z[0].a",
        "z[0].b",
        "zero",
    )
    assert document_leaf_paths({}) == ()
    assert document_leaf_paths([]) == ()
    with pytest.raises(TypeError, match="unsized"):
        document_leaf_paths({"scalar_array": np.array(1)})


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"axes": ()}, "axes do not match tensor rank"),
        ({"axes": ("a", "a", "b")}, "axes must be unique and nonempty"),
        ({"axes": ("a", "", "b")}, "axes must be unique and nonempty"),
        ({"representation": "packed"}, "packed fronthaul representation"),
        (
            {"compression": CompressionProfile(method="bfp", bit_width=9)},
            "compressed transfer requires its original dtype",
        ),
        (
            {"axes": (), "representation": "packed", "fragment_count": 2},
            "axes do not match tensor rank",
        ),
    ],
)
def test_fronthaul_payload_validation_preserves_error_precedence(
    changes, message
) -> None:
    tensor = torch.zeros((12, 14, 2), dtype=torch.complex64)
    transfer = FronthaulTransfer.logical_identity(
        tensor, direction="ul", axes=("subcarrier", "symbol", "antenna")
    )
    assert transfer.tensor is tensor
    with pytest.raises(ValueError, match=message):
        replace(transfer, **changes)


@pytest.mark.parametrize(
    ("section", "boundary"),
    [
        ("H5 dtype mismatches (2):", SECTION_RULE),
        ("H5 dtype mismatches (2):", "Total runtime comparison (2 cases): 1 s"),
        ("Exact-row diagnostic differences (2):", SECTION_RULE),
        ("Exact-row diagnostic differences (2):", "Inventory failures: 1"),
        ("Exact-row diagnostic differences (2):", "Statistical result: FAIL"),
        (
            "Exact-row diagnostic differences (2):",
            "Total runtime comparison (2 cases): 1 s",
        ),
    ],
)
def test_fast_markdown_retains_gate_and_section_boundaries(section, boundary) -> None:
    output = "\n".join(
        (
            "Gate result: FAIL",
            section,
            "diagnostic detail",
            boundary,
            "H5 unapproved dtype mismatches: 2",
            "Exact-row diagnostic differences: 0",
            "tail",
        )
    )
    assert _markdown_console_output(output, mode="fast") == (
        f"Gate result: FAIL\n{boundary}\ntail\n"
    )
