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

"""genPerfPattern configuration and execution-boundary tests."""

from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import pytest

from aerial_lls.regression.launch_patterns.genPerfPattern import genPerfPattern


def _quiet(*args, **kwargs):
    with redirect_stdout(StringIO()):
        return genPerfPattern(*args, **kwargs)


def test_no_exec_preserves_lls_commands_for_any_pattern() -> None:
    _, dlmix, ulmix, bfw = _quiet(["59c", "73", "87"], "dlmix", 0)
    assert dlmix == [
        "testCompGenTV_dlmix([9472:10271])",
        "testCompGenTV_dlmix([12442:12721], 'genTV')",
        "testCompGenTV_dlmix(setdiff([13067:13216 13697:13711], 13172:13186))",
    ]
    assert ulmix == [
        "testCompGenTV_ulmix([4471:4630])",
        "testCompGenTV_ulmix([6521:6620], 'genTV')",
        "testCompGenTV_ulmix([7155:7259])",
    ]
    assert bfw == ["", "testCompGenTV_bfw([9369])", "testCompGenTV_bfw([9391])"]


def test_gencfg_accepts_configuration_only_patterns(tmp_path) -> None:
    _quiet(["39", "59c"], "dlmix", 1, mode="genCfg", workdir=tmp_path)
    assert (tmp_path / "Cfg_PERF_PATTERN_39.yaml").is_file()
    assert (tmp_path / "Cfg_PERF_PATTERN_59c.yaml").is_file()


def test_gentv_accepts_all_registry_patterns(monkeypatch, tmp_path) -> None:
    calls = []

    def fake_dlmix(*args, **kwargs):
        calls.append((args, kwargs))
        return 0, 0, 1, 1, 0

    monkeypatch.setattr(
        "aerial_lls.regression.applications.gentv.testCompGenTV_dlmix.testCompGenTV_dlmix",
        fake_dlmix,
    )
    _quiet(["59c"], "dlmix", 1, mode="genTV", workdir=tmp_path)
    assert calls[0][1]["_perf_pattern"] == "59c"


def test_pattern_103_dispatches_authorized_mixed_ranges(monkeypatch, tmp_path) -> None:
    calls = []

    def fake_dlmix(*args, **kwargs):
        calls.append(("dlmix", args, kwargs))
        return 0, 0, 72, 72, 0

    def fake_ulmix(*args, **kwargs):
        calls.append(("ulmix", args, kwargs))
        return 0, 0, 96, 96, 0

    monkeypatch.setattr(
        "aerial_lls.regression.applications.gentv.testCompGenTV_dlmix.testCompGenTV_dlmix",
        fake_dlmix,
    )
    monkeypatch.setattr(
        "aerial_lls.regression.applications.gentv.testCompGenTV_ulmix.testCompGenTV_ulmix",
        fake_ulmix,
    )
    results, *_ = _quiet(103, "allChannels", 1, mode="genTV", workdir=tmp_path)
    assert results.dlmix.nCuphyTV == 72
    assert results.ulmix.nCuphyTV == 96
    assert [name for name, _, _ in calls] == ["dlmix", "ulmix"]
    assert all(kwargs["_perf_pattern"] == "103" for _, _, kwargs in calls)
    assert calls[0][2]["output_root"] == tmp_path / "GPU_test_input"
    assert calls[1][2]["output_root"] == tmp_path


def test_pattern_107_dispatches_authorized_mixed_ranges(monkeypatch, tmp_path) -> None:
    calls = []

    def fake_channel(*args, **kwargs):
        calls.append((args, kwargs))
        return 0, 0, 1, 1, 0

    monkeypatch.setattr(
        "aerial_lls.regression.applications.gentv.testCompGenTV_dlmix.testCompGenTV_dlmix",
        fake_channel,
    )
    monkeypatch.setattr(
        "aerial_lls.regression.applications.gentv.testCompGenTV_ulmix.testCompGenTV_ulmix",
        fake_channel,
    )
    _quiet(107, "allChannels", 1, mode="genTV", workdir=tmp_path)
    assert len(calls) == 2
    assert all(kwargs["_perf_pattern"] == "107" for _, kwargs in calls)


def test_compact_selection_dispatches_all_30_patterns(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    patterns = []

    def fake_dlmix(*args, **kwargs):
        patterns.append(kwargs["_perf_pattern"])
        return 0, 0, 1, 1, 0

    monkeypatch.setattr(
        "aerial_lls.regression.applications.gentv.testCompGenTV_dlmix.testCompGenTV_dlmix",
        fake_dlmix,
    )
    monkeypatch.setattr(
        "aerial_lls.regression.launch_patterns.genPerfPattern.genLP_POC2",
        lambda *args, **kwargs: None,
        raising=False,
    )
    _quiet("compact", "dlmix", 1, mode="genTV", workdir=tmp_path)
    assert len(patterns) == 30
    assert patterns[0] == "48"
    assert patterns[-1] == "203"


def test_bfw_dispatch_expands_runtime_dependencies(monkeypatch, tmp_path) -> None:
    calls = []

    def fake_bfw(*args, **kwargs):
        calls.append((args, kwargs))
        return 1, 0, 1, 0

    monkeypatch.setattr(
        "aerial_lls.regression.applications.gentv.testCompGenTV_bfw.testCompGenTV_bfw",
        fake_bfw,
    )
    results, *_ = _quiet("66c", "bfw", 1, mode="genTV", workdir=tmp_path)
    assert results.bfw.nTV == 1
    assert calls[0][0] == ((9292,), "genTV")
    assert calls[0][1]["_output_root"] == tmp_path
    assert calls[0][1]["_expand_dependencies"] is True
