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

"""Named metadata keeps tuple-compatible caches and borrowed receiver inputs."""

from __future__ import annotations

import importlib
import threading

import numpy as np

from aerial_lls.interop.matlab.structure import struct

receiver = importlib.import_module("aerial_lls.pdsch.detector")


def test_named_metadata_is_built_once_and_preserves_legacy_tuple(monkeypatch):
    parameters = [struct(nl=1), struct(nl=2)]
    legacy = (
        [struct(idxPdu=[0, 1])],
        [struct(PdschParams=parameters)],
        parameters,
        np.zeros((24, 14)),
    )
    calls = []

    def prepare(**kwargs):
        calls.append(kwargs)
        return legacy

    monkeypatch.setattr(receiver, "_prepare_pdsch_metadata", prepare)
    cache = {"lock": threading.Lock()}
    arguments = dict(
        pduList=[],
        table=struct(),
        carrier=struct(),
        csirsPduList=[],
        grid_shape=(24, 14),
    )

    def get_metadata():
        return receiver._cached_host_value(
            shared_cache=cache,
            namespace="metadata",
            key=(0, 24, 14),
            builder=lambda: receiver._prepare_pdsch_receiver_metadata(**arguments),
        )

    first = get_metadata()
    second = get_metadata()
    assert first is second
    assert receiver._pdsch_receiver_metadata_view(first) is first
    assert len(calls) == 1
    assert isinstance(first, tuple) and len(first) == 4
    assert all(left is right for left, right in zip(first, legacy, strict=True))
    assert first.ue_groups is legacy[0]
    assert first.parameters_by_group is legacy[1]
    assert first.parameters_by_pdu is legacy[2]
    assert first.remapped_grid is legacy[3]
    parameters[0].nl = 3
    assert first.parameters_by_group[0].PdschParams[0].nl == 3
    assert receiver._prepare_pdsch_metadata(**arguments) is legacy
    assert type(legacy) is tuple


def test_prepopulated_tuple_cache_remains_unchanged():
    legacy = ([struct(idxPdu=[0])], [struct()], [struct()], np.ones((12, 14)))
    key = (2, 12, 14)
    cache = {"lock": threading.Lock(), "metadata": {key: legacy}}

    def unexpected_builder():
        raise AssertionError("metadata should already be cached")

    cached = receiver._cached_host_value(
        shared_cache=cache, namespace="metadata", key=key, builder=unexpected_builder
    )
    view = receiver._pdsch_receiver_metadata_view(cached)
    assert cache["metadata"][key] is cached is legacy
    assert type(cached) is tuple
    assert all(left is right for left, right in zip(view, legacy, strict=True))
    assert view.remapped_grid is legacy[3]
    replacement = (*legacy[:3], np.zeros((12, 14)))
    cache["metadata"][key] = replacement
    new_view = receiver._pdsch_receiver_metadata_view(cache["metadata"][key])
    assert new_view.remapped_grid is replacement[3]
    assert view.remapped_grid is legacy[3]
