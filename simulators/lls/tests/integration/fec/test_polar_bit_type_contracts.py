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

"""Frozen leaf/tree schemas for the two supported polar bit-type entry points."""

import hashlib
import importlib
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.mark.parametrize(
    "module_name",
    [
        "aerial_lls.fec.uci.polar_bit_types",
        "aerial_lls.fec.polar.uci_reference.compBitTypesKernel",
    ],
)
@pytest.mark.parametrize(
    "dimensions, bit_hash, tree_hash",
    [
        (
            (40, 18, 64, 6),
            "3e6eca3765aaaa0efb52d39eee8c7d7d1a8c5baab44ae17339e6d32da2a52778",
            "72079be78e90f670cb7616a0ccbc7c3f3427240202c81d8f88af57f1d82189dd",
        ),
        (
            (256, 18, 256, 8),
            "74843a527b1c590934013af282c945ef745b2611e3fbd215603d5956dfe87b5b",
            "ad6302e75f1e5a27da2c195c3818c72585070cbbd6f7f2c43b4e3600c03b64b3",
        ),
        (
            (64, 21, 64, 6),
            "fd091cc25a0d0eb456456c2abc8e8520cb968ef8802a534dbde1dee1094c9808",
            "4e89c18d505587b9833f65b91eb20c1ae4a56c529cc25f3fe710d0e147c67c3f",
        ),
        (
            (128, 24, 128, 7),
            "cc15acae56ef93003bb89efc4405be6882abcca87d996a5f3416a28a6c1bc2c4",
            "4d2eb839db6e65b45e064246802b66108000ce702d394d2823e6c5b954bacb85",
        ),
        (
            (296, 31, 256, 8),
            "01676d0bd43c859cc4ccd2613040b990d6d8885ab36d4f3a3ef2eecfe985a4be",
            "fb8af30031affedcaca738700d564dd3c035e517b8c17cc53a636c1f719c4446",
        ),
        (
            (256, 33, 256, 8),
            "ec03ffee51f48ec2b6c846954eee12e342e6f4bdbccc54f62405b5ed38bb51ac",
            "6d2da608028dce1f77ceac13c22a5327af760639fa356e899e259d3e7ba73a24",
        ),
        (
            (704, 111, 1024, 10),
            "7cfee5d28220d23e337be99e683f1b85ca1452be5f9b2eb0a7947ce22dea2981",
            "4ee87ef17ad22d0a5cad2285ce49721c9055a73deb4784bc6822901928588ae8",
        ),
        (
            (16, 25, 32, 5),
            "171d799163f5638cc37f0e8f6073d4d95b0a17d802ef98f0d776e52bbb4fcb63",
            "4b9d6ffbd27b0954ccd2655f0ece0b3ae5c3b2f48489fa7fe03aec5b04ef9442",
        ),
        (
            (21, 20, 32, 5),
            "9223b933b4ec18bb39a06162be8f403eb74ed7c81926343ed806028381ced3a0",
            "92ff58d98b38334007e28f416dba71e039807ae9f81676a62523b33e94abd408",
        ),
    ],
)
def test_bit_types_and_tree_preserve_frozen_layout_and_optional_metadata(
    module_name, dimensions, bit_hash, tree_hash
):
    encoded, information, codeword, depth = dimensions
    module = importlib.import_module(module_name)
    parameters = SimpleNamespace(
        E_cw=encoded, K_cw=information, N_cw=codeword, n_cw=depth
    )
    bit_types, tree_types = module.compBitTypesKernel(parameters, return_tree=True)
    assert bit_types.dtype == tree_types.dtype == np.uint8
    assert bit_types.shape == (codeword, 1) and tree_types.shape == (
        2 * codeword - 2,
        1,
    )
    np.testing.assert_array_equal(tree_types[codeword - 2 :], bit_types)
    assert hashlib.sha256(bit_types.tobytes()).hexdigest() == bit_hash
    assert hashlib.sha256(tree_types.tobytes()).hexdigest() == tree_hash
    del parameters.n_cw
    np.testing.assert_array_equal(module.compBitTypesKernel(parameters), bit_types)


@pytest.mark.parametrize(
    "first_name",
    ["aerial_lls.fec.polar.constants", "aerial_lls.fec.uci.polar_constants"],
)
def test_polar_reliability_table_bindings_remain_local(first_name: str) -> None:
    source_root = (
        Path(importlib.import_module("aerial_lls").__file__).resolve().parents[1]
    )
    script = """
import importlib
import sys

names = ("aerial_lls.fec.polar.constants", "aerial_lls.fec.uci.polar_constants")
first = importlib.import_module(sys.argv[1])
first._Q_TABLE = " ".join(["0 99"] * 8)
assert first._parse_q_table()[0] == 99
second = importlib.import_module(next(name for name in names if name != sys.argv[1]))
assert second.Q_N_MAX[0] == 0
assert second._parse_q_table()[0] == 0
second._Q_TABLE = " ".join(["0 77"] * 8)
assert second._parse_q_table()[0] == 77
assert first._parse_q_table()[0] == 99
"""
    subprocess.run(
        [sys.executable, "-c", script, first_name],
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(source_root)},
    )
