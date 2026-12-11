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

"""Compatibility reexports retain their provider objects and local overrides."""

from __future__ import annotations

import importlib
import json

import pytest

from tests._paths import TEST_ROOT

_RUNTIME = "aerial_lls.catalogs.mixed_runtime"
_DOWNLINK = "aerial_lls.catalogs.mixed_downlink.live_support"
_UPLINK = "aerial_lls.catalogs.mixed_uplink.live_support"
_COMMON_OVERRIDES = {
    "WriteYaml",
    "cell2mat",
    "containers",
    "copy",
    "fprintf",
    "ismember",
    "length",
    "max",
    "min",
    "ones",
    "perfPatternTvYaml",
    "rand",
    "zeros",
}


@pytest.mark.parametrize(
    ("consumer_name", "provider_name", "overrides"),
    [
        (_DOWNLINK, _RUNTIME, _COMMON_OVERRIDES),
        (_UPLINK, _RUNTIME, _COMMON_OVERRIDES | {"all", "isfield"}),
        (
            "aerial_lls.catalogs.mixed_downlink._generated_compatibility_builder",
            _DOWNLINK,
            set(),
        ),
        (
            "aerial_lls.catalogs.mixed_uplink._generated_compatibility_builder",
            _UPLINK,
            set(),
        ),
    ],
)
def test_compatibility_reexports_preserve_provider_objects_and_local_overrides(
    consumer_name: str,
    provider_name: str,
    overrides: set[str],
) -> None:
    consumer = importlib.import_module(consumer_name)
    provider = importlib.import_module(provider_name)
    exported = getattr(
        provider,
        "__all__",
        [name for name in vars(provider) if not name.startswith("_")],
    )
    assert overrides <= set(exported)
    for name in exported:
        actual = getattr(consumer, name)
        expected = getattr(provider, name)
        if name in overrides:
            assert actual is not expected, name
            assert actual.__module__ == consumer_name, name
        else:
            assert actual is expected, name


@pytest.mark.parametrize("module_name", [_DOWNLINK, _UPLINK])
def test_mixed_support_export_order_matches_the_compatibility_contract(
    module_name: str,
) -> None:
    fixture = TEST_ROOT / "fixtures" / "compatibility_export_order.json"
    expected = json.loads(fixture.read_text())[module_name]
    assert importlib.import_module(module_name).__all__ == expected
