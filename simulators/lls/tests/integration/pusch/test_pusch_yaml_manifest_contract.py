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

"""PUSCH YAML manifest validation and absent/empty channel-list contracts."""

from copy import deepcopy

import pytest

from aerial_lls.artifacts import pusch_config_document
from aerial_lls.pusch.gentv_catalog import gentv_manifest


@pytest.fixture(scope="module")
def yaml_manifest():
    return gentv_manifest(7201)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("yaml_dynamic", None, "PUSCH dynamic YAML state must be a mapping"),
        ("channel_all", None, "PUSCH channel list must be a list"),
        ("channel_all", [42], "PUSCH channel list must contain mappings"),
        ("interference_all", {}, "PUSCH interference list must be a list"),
        ("interference_all", [42], "PUSCH interference list must contain mappings"),
        ("simulation", None, "PUSCH simulation configuration must be a mapping"),
        ("simulation", {"alg": []}, "PUSCH SimCtrl.alg must be a mapping"),
        ("pusch_all", [42], "PUSCH manifest PDU list must contain mappings"),
    ],
)
def test_invalid_yaml_manifest_fields_preserve_public_errors(
    yaml_manifest, field: str, value, message: str
) -> None:
    manifest = deepcopy(yaml_manifest)
    manifest["configuration"][field] = value
    with pytest.raises(TypeError) as error:
        pusch_config_document(manifest)
    assert str(error.value) == message


def test_empty_channel_list_keeps_defaults_but_empty_interference_clears_them(
    yaml_manifest,
) -> None:
    manifest = deepcopy(yaml_manifest)
    config = manifest["configuration"]
    template = config["_yaml_document"]
    config["channel_all"] = []
    config.pop("interference_all", None)
    document = pusch_config_document(manifest)
    assert document["Chan"] == template["Chan"]
    assert document["Interf_Chan"] == template["Interf_Chan"]

    config["interference_all"] = []
    assert pusch_config_document(manifest)["Interf_Chan"] == []


def test_yaml_manifest_reports_channel_errors_before_simulation_errors(
    yaml_manifest,
) -> None:
    manifest = deepcopy(yaml_manifest)
    manifest["configuration"].update(channel_all=[42], simulation=None)
    with pytest.raises(TypeError) as error:
        pusch_config_document(manifest)
    assert str(error.value) == "PUSCH channel list must contain mappings"
