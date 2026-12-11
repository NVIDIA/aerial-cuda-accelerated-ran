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

"""Keep user-facing examples synchronized with the public aerial_lls API."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from tests._paths import PROJECT_ROOT

ROOT = PROJECT_ROOT
EXAMPLES = ROOT / "examples"
sys.path.insert(0, str(EXAMPLES))
EXAMPLE_PATHS = tuple(
    path for path in sorted(EXAMPLES.glob("*.py")) if not path.stem.startswith("_")
)
NORMAL_SCENARIO_EXAMPLES = (
    EXAMPLES / "run_custom_scenario.py",
    EXAMPLES / "run_downlink_scenario.py",
    EXAMPLES / "run_multislot_scenario.py",
    EXAMPLES / "run_ulmix_case.py",
)


@pytest.mark.parametrize("path", EXAMPLE_PATHS, ids=lambda path: path.stem)
def test_example_help_imports_public_api(
    path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    spec = importlib.util.spec_from_file_location(f"lls_example_{path.stem}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    with pytest.raises(SystemExit) as stopped:
        module.main(["--help"])

    assert stopped.value.code == 0
    assert "usage:" in capsys.readouterr().out


def test_readme_uses_real_catalog_modules() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "aerial_lls.testcases" not in readme
    for channel in ("prach", "pucch", "pusch", "srs"):
        assert f"aerial_lls.{channel}.catalogs.gentv" in readme


def test_examples_do_not_embed_personal_paths() -> None:
    for path in EXAMPLE_PATHS:
        assert "/home/" not in path.read_text(encoding="utf-8")


@pytest.mark.parametrize("path", NORMAL_SCENARIO_EXAMPLES, ids=lambda path: path.stem)
def test_normal_scenario_examples_use_package_root_api(path: Path) -> None:
    source = path.read_text(encoding="utf-8")

    assert "from aerial_lls import" in source
    assert "from aerial_lls.sim import" not in source


def test_catalog_examples_use_unified_case_factory() -> None:
    downlink = (EXAMPLES / "run_downlink_scenario.py").read_text(encoding="utf-8")
    ulmix = (EXAMPLES / "run_ulmix_case.py").read_text(encoding="utf-8")

    assert "Scenario.from_case(args.channel, args.case)" in downlink
    assert 'Scenario.from_case("ulmix", args.case)' in ulmix
