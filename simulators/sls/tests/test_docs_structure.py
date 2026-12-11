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

from __future__ import annotations

import ast
import json
import re
import shlex
import subprocess
from pathlib import Path
from shutil import which

import pytest
from griffe import load

ROOT = Path(__file__).resolve().parents[1]


def _read(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8")


@pytest.mark.parametrize("job_name", ["docs-pages-build", "docs-preview"])
@pytest.mark.skipif(
    not (which("cp") and which("test")),
    reason="GitLab documentation jobs require POSIX cp and test executables",
)
def test_documentation_job_builds_a_distributable_site(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, job_name: str
) -> None:
    pytest.importorskip("mkdocs.commands.build")
    yaml = pytest.importorskip("yaml")
    job = yaml.safe_load(_read(".gitlab-ci.yml"))[job_name]
    if job_name == "docs-preview":
        assert job["variables"]["PAGES_PREFIX"] == "mr-$CI_MERGE_REQUEST_IID"
        assert job["pages"]["path_prefix"] == "$PAGES_PREFIX"
        assert job["pages"]["expire_in"] == "1 week"
        assert any(
            rule.get("if") == '$CI_PIPELINE_SOURCE == "merge_request_event"'
            for rule in job["rules"]
        )
        assert all(rule.get("when") != "manual" for rule in job["rules"])
        changes = next(rule["changes"] for rule in job["rules"] if "changes" in rule)
        assert "src/aerial_sls/**/*" in changes
        assert "params.toml" in changes
    command = shlex.split(job["script"][0])
    assert "--strict" in command
    site = tmp_path / "preview"
    monkeypatch.delenv("MKDOCS_OFFLINE", raising=False)
    monkeypatch.delenv("MKDOCS_NAV", raising=False)

    for script in job["script"]:
        command = [
            str(site / arg.removeprefix("public/"))
            if arg.startswith("public/")
            else str(site)
            if arg == "public"
            else arg
            for arg in shlex.split(script)
        ]
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False)
        assert result.returncode == 0, result.stdout + result.stderr
    assert (site / "index.html").is_file()
    assert (site / "guide" / "simulation" / "index.html").is_file()
    assert (site / "reference" / "public" / "index.html").is_file()
    for filename in ("LICENSE.txt", "README.md", "THIRD_PARTY_NOTICES.md"):
        assert (site / filename).read_bytes() == (ROOT / filename).read_bytes()
    names = [entry.name.casefold() for entry in site.iterdir()]
    assert len(names) == len(set(names)), "Site paths must also be distinct on Windows/macOS"
    index = (site / "index.html").read_text(encoding="utf-8")
    assert "https://github.com/NVIDIA/aerial-cuda-accelerated-ran" in index
    assert 'href="project-license/"' in index
    assert 'href="third-party-notices/"' in index
    soup = pytest.importorskip("bs4").BeautifulSoup
    license_page = soup((site / "project-license" / "index.html").read_text(), "html.parser")
    assert _read("LICENSE.txt").rstrip() in license_page.get_text()
    notices_page = soup((site / "third-party-notices" / "index.html").read_text(), "html.parser")
    assert "Copyright (c) 2016-2025 Martin Donath" in notices_page.get_text()
    assert "NON-INFRINGEMENT" in notices_page.get_text()
    navigation = soup(index, "html.parser").select("nav.md-nav--primary a")
    assert not any(
        a.get("href") in {"project-license/", "third-party-notices/"} for a in navigation
    )
    assert "Licensing &amp; notices" not in index
    assert not (site / "legal").exists()


def _code_cells_from_percent_script(source: str) -> list[str]:
    cells: list[str] = []
    current: list[str] | None = None
    for line in source.splitlines(keepends=True):
        if line.startswith("# %%"):
            if current is not None:
                cells.append("".join(current).rstrip())
            current = None if "[markdown]" in line else []
        elif current is not None:
            current.append(line)
    if current is not None:
        cells.append("".join(current).rstrip())
    return cells


def _documented_attributes(path: str, class_name: str) -> set[str]:
    tree = ast.parse(_read(path))
    class_node = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    documented = set()
    for field, description in zip(class_node.body, class_node.body[1:]):
        if not isinstance(field, ast.AnnAssign) or not isinstance(field.target, ast.Name):
            continue
        if (
            isinstance(description, ast.Expr)
            and isinstance(description.value, ast.Constant)
            and isinstance(description.value.value, str)
        ):
            documented.add(field.target.id)
    return documented


@pytest.mark.parametrize(
    ("stem", "navigation"),
    [
        ("walkthrough", "- Introduction: tutorials/walkthrough.ipynb"),
        (
            "baseline_scheduler",
            "- Advanced: tutorials/baseline_scheduler.ipynb",
        ),
    ],
)
def test_docs_publish_executed_tutorials(stem: str, navigation: str) -> None:
    mkdocs = _read("mkdocs.yml")
    script_path = ROOT / f"docs/tutorials/{stem}.py"
    notebook_path = ROOT / f"docs/tutorials/{stem}.ipynb"

    assert script_path.is_file()
    assert notebook_path.is_file()
    assert re.search(r"(?m)^  (?:- )?mkdocs-jupyter:", mkdocs)
    assert navigation in mkdocs

    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    outputs = [output for cell in notebook["cells"] for output in cell.get("outputs", [])]
    assert not [output for output in outputs if output.get("output_type") == "error"]
    assert any("image/png" in output.get("data", {}) for output in outputs)
    notebook_code = [
        "".join(cell["source"]).rstrip()
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    ]
    assert notebook_code == _code_cells_from_percent_script(script_path.read_text(encoding="utf-8"))


def test_runtime_dataclasses_have_renderable_field_descriptions() -> None:
    expected = {
        ("src/aerial_sls/sim.py", "UplinkSlotRuntime"): {"link", "user_tbs", "feedback"},
        ("src/aerial_sls/sim.py", "DownlinkSlotRuntime"): {
            "link",
            "scheduler_model",
            "scheduler_decisions",
        },
        ("src/aerial_sls/state.py", "TrafficState"): {
            "active_mask",
            "file_size_remaining",
            "arrival_slot",
        },
        ("src/aerial_sls/state.py", "HarqState"): {
            "process_occupied",
            "allocation_mask",
            "ack_nack",
        },
        ("src/aerial_sls/state.py", "ScheduleState"): {"served_ues", "rank", "tbs"},
        ("src/aerial_sls/state.py", "LinkState"): {"direction", "schedule", "tx_precoder"},
        ("src/aerial_sls/state.py", "SimulationState"): {
            "serving_cell",
            "downlink",
            "uplink",
        },
        ("src/aerial_sls/sim_params.py", "OllaParams"): {
            "step_dn_db",
            "step_up_db",
            "step_dn",
            "step_up",
        },
        ("src/aerial_sls/sim_params.py", "SimParams"): {
            "subarray_v",
            "num_prbgs",
            "tdd_slot_struct",
        },
    }
    for (path, class_name), fields in expected.items():
        assert fields <= _documented_attributes(path, class_name)


def test_griffe_associates_reference_field_descriptions() -> None:
    expected = {
        "aerial_sls.api.sim_config": {("SimConfig", "duplex")},
        "aerial_sls.results": {("RunMetadata", "num_slots")},
        "aerial_sls.sim": {("UplinkSlotRuntime", "user_tbs")},
        "aerial_sls.sim_params": {("SimParams", "sampling_rate_mhz")},
        "aerial_sls.state": {("TrafficState", "active_mask")},
    }
    for module_name, attributes in expected.items():
        module = load(module_name)
        for class_name, attribute_name in attributes:
            attribute = module[class_name].members[attribute_name]
            assert attribute.docstring is not None
            assert attribute.docstring.value.strip()
