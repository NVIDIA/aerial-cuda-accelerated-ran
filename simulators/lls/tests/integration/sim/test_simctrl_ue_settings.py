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

"""LLS SimCtrl UE enablement contract tests."""

from __future__ import annotations

import importlib

import pytest

from aerial_lls.csirs import config_manifest as csirs_config_manifest
from aerial_lls.regression.parallel_cases import (
    downlink_ue_rx_enabled,
    selector_context,
)
from aerial_lls.sim.slots.downlink import _ue_controls


@pytest.mark.parametrize(
    ("generate_tv", "case_set", "override", "expected"),
    (
        (True, 3201, None, True),
        (True, (3201, 3304), "numeric", True),
        (False, "full", None, True),
        (False, "compact", None, True),
        (False, 3201, None, False),
        (False, (3201, 3304), None, False),
        (False, "full", "numeric", False),
    ),
)
def test_standalone_downlink_ue_rx_contract(
    generate_tv: bool,
    case_set: object,
    override: str | None,
    expected: bool,
) -> None:
    assert (
        downlink_ue_rx_enabled(
            generate_tv=generate_tv,
            case_set=case_set,
            selector_context_override=override,
        )
        is expected
    )


def test_selector_context_validation_fails_closed() -> None:
    assert selector_context("full") == "full"
    assert selector_context((4001, 4901)) == "numeric"
    with pytest.raises(ValueError, match="numeric, full, or compact"):
        selector_context("full", "selected")


@pytest.mark.parametrize(
    (
        "execution_scope",
        "context",
        "cuphy",
        "ue_tv_override",
        "ue_rx_override",
        "expected",
    ),
    (
        ("direct", "numeric", True, None, None, (False, False)),
        ("direct", "full", True, None, None, (False, True)),
        ("direct", "full", False, None, None, (False, False)),
        ("pattern-103", "full", True, None, None, (False, False)),
        ("direct", "numeric", True, True, False, (True, False)),
        ("direct", "numeric", True, False, True, (False, True)),
    ),
)
def test_dlmix_ue_tv_and_rx_are_independent(
    execution_scope: str,
    context: str,
    cuphy: bool,
    ue_tv_override: bool | None,
    ue_rx_override: bool | None,
    expected: tuple[bool, bool],
) -> None:
    assert (
        _ue_controls(
            generate_tv=True,
            execution_scope=execution_scope,  # type: ignore[arg-type]
            selector_context=context,  # type: ignore[arg-type]
            cuphy_enabled=cuphy,
            generate_ue_tv=ue_tv_override,
            enable_ue_rx=ue_rx_override,
        )
        == expected
    )


def test_dlmix_controls_are_disabled_without_gentv() -> None:
    assert _ue_controls(
        generate_tv=False,
        execution_scope="direct",
        selector_context="full",
        cuphy_enabled=True,
        generate_ue_tv=True,
        enable_ue_rx=True,
    ) == (False, False)


def test_dlmix_cli_preserves_symbolic_full_selector(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = importlib.import_module(
        "aerial_lls.regression.applications.gentv.testCompGenTV_dlmix"
    )
    captured = {}

    def run_dlmix(case_set, *_args, selectorContext=None, **_kwargs):
        captured.update(case_set=case_set, selector_context=selectorContext)
        return (0, 0, 0, 0, 0)

    monkeypatch.setattr(module, "testCompGenTV_dlmix", run_dlmix)
    assert importlib.import_module("aerial_lls.test.testCompGenTV_dlmix").main([]) == 0
    assert captured == {"case_set": "full", "selector_context": None}


def test_pdsch_cli_accepts_numeric_selector_context() -> None:
    cli = importlib.import_module("aerial_lls.test.testCompGenTV_pdsch")
    parser = cli._parser()
    args = cli._resolve_arguments(
        parser,
        parser.parse_args(["3201", "--selector-context", "numeric"]),
    )
    assert args.selector_context == "numeric"


@pytest.mark.parametrize(
    "module_name",
    ("testCompGenTV_ssb", "testCompGenTV_pdcch", "testCompGenTV_pdsch"),
)
@pytest.mark.parametrize(
    ("case_set", "selector_override", "expected_context"),
    (
        (1001, None, "numeric"),
        ("full", None, "full"),
        ((1001, 1012), "compact", "compact"),
    ),
)
def test_programmatic_downlink_drivers_preserve_selector_origin(
    monkeypatch: pytest.MonkeyPatch,
    module_name: str,
    case_set: object,
    selector_override: str | None,
    expected_context: str,
) -> None:
    module = importlib.import_module(
        f"aerial_lls.regression.applications.gentv.{module_name}"
    )
    captured = {}

    def execute(args, *, emit_report=True):
        del emit_report
        captured["selector_context"] = args.selector_context
        return (0, 0, 0, 0)

    monkeypatch.setattr(module, "_execute", execute)
    getattr(module, module_name)(
        case_set,
        "testCompliance",
        selectorContext=selector_override,
    )
    assert captured["selector_context"] == expected_context


def test_csirs_numeric_and_full_case_4901_match_matlab_branches() -> None:
    numeric = csirs_config_manifest(4901, full_or_compact=False)["configuration"][
        "SimCtrl"
    ]
    full = csirs_config_manifest(4901, full_or_compact=True)["configuration"]["SimCtrl"]

    assert (numeric["genTV"]["enableUE"], numeric["enableUeRx"]) == (0, 0)
    assert (full["genTV"]["enableUE"], full["enableUeRx"]) == (0, 1)
