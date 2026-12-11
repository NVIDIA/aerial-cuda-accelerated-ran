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

"""Frozen LLS TC 7201 configuration and artifact trace evidence."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys

from aerial_lls.validation.semantic import SemanticManifest, compare_manifests
from tests._paths import PROJECT_ROOT

ROOT = PROJECT_ROOT
MANIFEST_PATH = (
    ROOT / "tests" / "fixtures" / "tc7201" / "tc7201_lls_semantic_manifest.json"
)


def load_manifest() -> SemanticManifest:
    return SemanticManifest.from_dict(json.loads(MANIFEST_PATH.read_text()))


def test_tc7201_manifest_has_required_artifact_backed_boundaries() -> None:
    manifest = load_manifest()
    identities = {tensor.point.identity.value for tensor in manifest.tensors}
    assert manifest.case_identity == "pusch:7201"
    assert manifest.source_revision == "1a26deb20912426e54fdc8609f6808eabc72c711"
    assert {
        "pusch.rng:transport_block_payload:v1",
        "pusch.tx:resource_grid:v1",
        "pusch.channel:received_grid:v1",
        "pusch.rx:channel_estimate:v1",
        "pusch.rx:equalized_symbols:v1",
        "pusch.rx:equalizer_llrs:v1",
        "pusch.rx:decoded_code_blocks:v1",
        "pusch.metrics:transport_block_errors:v1",
        "pusch.writer.cuphy:resource_grid:v1",
        "pusch.writer.fapi:pdu:v1",
        "pusch.writer.fapi:payload:v1",
        "pusch.writer.fapi:indication:v1",
    } <= identities
    assert not manifest.metadata["unfrozen_required_trace_points"]
    assert {
        "pusch.tx:transport_block_crc:v1",
        "pusch.tx:code_block_segments:v1",
        "pusch.tx:ldpc_encoded_blocks:v1",
        "pusch.tx:rate_matched_bits:v1",
        "pusch.tx:scrambled_bits:v1",
        "pusch.tx:modulated_symbols:v1",
        "pusch.tx:layer_mapped_bits:v1",
        "pusch.tx:precoded_symbols:v1",
        "pusch.tx:dmrs_sequence:v1",
        "pusch.tx:dmrs_mapped_indices:v1",
        "pusch.tx:data_resource_indices:v1",
        "pusch.tx:ofdm_frequency_input:v1",
        "pusch.tx:ofdm_time_waveform:v1",
    } <= identities
    assert compare_manifests(manifest, manifest).equal


def test_tc7201_manifest_pins_its_oracle_inventory() -> None:
    manifest = load_manifest()
    inventory = (
        ROOT / "tests" / "fixtures" / "tc7201" / "tc7201_oracle_h5_inventory.json"
    )
    digest = hashlib.sha256(inventory.read_bytes()).hexdigest()
    assert digest == manifest.metadata["oracle_inventory_sha256"]


def test_tc7201_manifest_export_is_reproducible() -> None:
    expected = json.loads(MANIFEST_PATH.read_text())
    command = [
        sys.executable,
        str(ROOT / "tools" / "export_tc7201_manifest.py"),
    ]
    result = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == expected
