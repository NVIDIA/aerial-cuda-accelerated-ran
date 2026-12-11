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

"""Outer-layer composite-TV dependency orchestration contracts."""

from __future__ import annotations

from aerial_lls.interop.matlab.structure import struct
from aerial_lls.regression.dependencies import prepare_combined_srs_bfw_dependencies


def test_non_bfw_system_needs_no_dependency_generation(monkeypatch) -> None:
    monkeypatch.setattr(
        "aerial_lls.regression.applications.gentv.testCompGenTV_srs.testCompGenTV_srs",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("unexpected SRS dependency generation")
        ),
    )
    prepare_combined_srs_bfw_dependencies(
        struct(bfw=[], SimCtrl=struct(genTV=struct()))
    )


def test_composite_dependencies_are_materialized_before_simulation(
    monkeypatch,
) -> None:
    calls: list[tuple[str, int, str]] = []
    monkeypatch.setattr(
        "aerial_lls.regression.applications.gentv.testCompGenTV_srs.testCompGenTV_srs",
        lambda case, mode: calls.append(("srs", case, mode)),
    )
    monkeypatch.setattr(
        "aerial_lls.regression.applications.gentv.testCompGenTV_ulmix.testCompGenTV_ulmix",
        lambda case, mode: calls.append(("ulmix", case, mode)),
    )
    monkeypatch.setattr(
        "aerial_lls.regression.applications.gentv.testCompGenTV_bfw.testCompGenTV_bfw",
        lambda case, mode: calls.append(("bfw", case, mode)),
    )
    control = struct(genTV=struct())
    system = struct(
        SimCtrl=control,
        bfw=[struct(srsTv=[8001, 21833], bfwTv=[9469, 9373, 9375])],
    )

    prepare_combined_srs_bfw_dependencies(system)

    assert calls == [
        ("srs", 8001, "genTV"),
        ("ulmix", 21833, "genTV"),
        ("bfw", 9373, "genTV"),
        ("bfw", 9375, "genTV"),
    ]
    from aerial_lls.sim.configuration import setSimCtrl

    assert setSimCtrl.SimCtrl is control
