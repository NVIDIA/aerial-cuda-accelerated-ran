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

"""Integrity and semantic coverage of the frozen TC 7201 transmit oracle."""

from __future__ import annotations

import hashlib
import json

import numpy as np

from tests._paths import PROJECT_ROOT

ROOT = PROJECT_ROOT
MANIFEST_PATH = (
    ROOT / "tests" / "fixtures" / "tc7201" / "tc7201_lls_tx_trace_manifest.json"
)


def _digest(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).view(np.uint8)).hexdigest()


def test_frozen_tx_archive_matches_every_descriptor() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text())
    archive = ROOT / manifest["archive"]["path"]
    assert (
        hashlib.sha256(archive.read_bytes()).hexdigest()
        == manifest["archive"]["sha256"]
    )
    with np.load(archive, allow_pickle=False) as tensors:
        assert set(tensors.files) == {
            record["archive_key"] for record in manifest["tensors"]
        }
        for record in manifest["tensors"]:
            value = tensors[record["archive_key"]]
            assert list(value.shape) == record["shape"]
            assert str(value.dtype) == record["dtype"]
            assert value.ndim == len(record["axes"])
            assert _digest(value) == record["content_sha256"]


def test_frozen_tx_trace_closes_the_handover_gate() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text())
    names = {record["archive_key"] for record in manifest["tensors"]}
    assert {
        "transport_block_crc",
        "code_block_segments",
        "ldpc_encoded_blocks",
        "rate_matched_bits",
        "scrambled_bits",
        "layer_mapped_bits",
        "modulated_symbols",
        "precoded_symbols",
        "dmrs_sequence",
        "dmrs_mapped_indices",
        "data_resource_indices",
        "ofdm_frequency_input",
        "ofdm_time_waveform",
    } <= names
