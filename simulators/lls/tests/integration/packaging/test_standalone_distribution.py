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

"""Acceptance tests for the installed aerial_lls distribution."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests._paths import PROJECT_ROOT


def _run_pytest(*arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", *arguments],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )


@pytest.fixture(scope="module")
def installed_wheel(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[subprocess.CompletedProcess[str], Path]:
    workdir = tmp_path_factory.mktemp("installed-wheel")
    poison = tmp_path_factory.mktemp("conflicting-import")
    (poison / "aerial_lls.py").write_text(
        "raise RuntimeError('checkout leaked into wheel probe')\n"
    )
    result = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "tools/verify_standalone_install.py"),
            "--workdir",
            str(workdir),
        ],
        cwd=PROJECT_ROOT.parent,
        env=dict(os.environ, PYTHONPATH=str(poison)),
        check=False,
        capture_output=True,
        text=True,
    )
    return result, workdir


def _load_verifier():
    path = PROJECT_ROOT / "tools/verify_standalone_install.py"
    spec = importlib.util.spec_from_file_location("lls_install_verifier", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return vars(module)


def test_distribution_name_uses_the_aerial_lls_import() -> None:
    project = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text())
    assert project["project"]["name"] == "aerial-lls"
    assert (PROJECT_ROOT / "src/aerial_lls/__init__.py").is_file()


def test_built_wheel_imports_outside_the_source_checkout(
    installed_wheel: tuple[subprocess.CompletedProcess[str], Path],
) -> None:
    result, _workdir = installed_wheel
    assert result.returncode == 0, result.stderr or result.stdout
    report = json.loads(result.stdout)
    assert report.get("distribution") == "aerial-lls"
    assert report["package"] == "aerial_lls"
    assert report.get("dependency_mode") == "reused"
    assert report["case_id"] == 7201
    assert report["resource_count"] > 0
    assert report["resource_errors"] == []
    assert {"randomgen", "scipy"} <= set(report["runtime_dependencies"])
    assert report["checkout_on_sys_path"] is False
    assert Path(report["package_origin"]).is_relative_to(Path(report["install_root"]))
    assert report.get("entry_point_count") == 28


def test_corrupt_installed_resource_fails_verification(
    installed_wheel: tuple[subprocess.CompletedProcess[str], Path],
) -> None:
    result, workdir = installed_wheel
    assert result.returncode == 0, result.stderr or result.stdout
    report = json.loads(result.stdout)
    package = Path(report["package_origin"]).parent
    registry = json.loads((package / "data/resource_registry.json").read_text())
    resource = package / "data" / registry["resources"][0]["path"]
    original = resource.read_bytes()
    verifier = _load_verifier()
    try:
        resource.write_bytes(original + b"\n")
        with pytest.raises(RuntimeError, match="resource"):
            verifier["_smoke_installed_wheel"](
                project_root=PROJECT_ROOT,
                install_root=Path(report["install_root"]),
                work_root=workdir / "outside-checkout",
            )
    finally:
        resource.write_bytes(original)


def test_reference_tv_root_is_optional_for_test_collection() -> None:
    result = _run_pytest(
        "--collect-only",
        "-p",
        "no:cacheprovider",
        "tests/integration/packaging/test_package.py",
        "--reference-tv-root=/unused",
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_project_does_not_use_nox() -> None:
    project = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text())
    quality_dependencies = project["project"]["optional-dependencies"]["quality"]

    assert not (PROJECT_ROOT / "noxfile.py").exists()
    assert not any(
        requirement.partition("==")[0].lower() == "nox"
        for requirement in quality_dependencies
    )


@pytest.mark.parametrize("windows_executables", (False, True))
@pytest.mark.parametrize("missing", ("numerical_outputs", "whole_case", None))
def test_successful_cli_with_incomplete_tvs_fails_verification(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    missing: str | None,
    windows_executables: bool,
) -> None:
    verifier = _load_verifier()
    check = verifier["_check_installed_workflows"]

    def incomplete_cli(
        command: list[str], **_kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        executable = Path(command[0]).stem
        if executable.startswith("testCompGenTV_") and "--help" not in command:
            channel = executable.removeprefix("testCompGenTV_")
            output = (
                Path(command[command.index("--output-root") + 1]) / "GPU_test_input"
            )
            output.mkdir(parents=True)
            cases = command[1].split(",")
            if missing == "whole_case":
                cases = cases[:1]
            for case in cases:
                (output / f"Cfg_{int(case):04d}.yaml").write_text("case: " + case)
                if missing != "numerical_outputs":
                    for suffix in (
                        "gNB_FAPI_s0",
                        f"{channel.upper()}_UE_CUPHY_s0p0",
                        f"{channel.upper()}_gNB_CUPHY_s0p0",
                    ):
                        (output / f"TVnr_{case}_{suffix}.h5").write_bytes(
                            b"injected artifact"
                        )
        return subprocess.CompletedProcess(command, 0, stdout="{}", stderr="")

    monkeypatch.setitem(check.__globals__, "_run", incomplete_cli)
    if windows_executables:
        monkeypatch.setitem(check.__globals__, "os", SimpleNamespace(name="nt"))
    arguments = (
        tmp_path / "bin/python",
        tmp_path,
        {"testCompGenTV_ssb": "aerial_lls.test.testCompGenTV_ssb:main"},
    )
    if missing is None:
        report = check(*arguments)
        assert report["tv_artifact_sha256"]
    else:
        with pytest.raises(RuntimeError, match="missing TV artifact"):
            check(*arguments)


def test_installed_workspaces_keep_outputs_outside_installation(
    installed_wheel, tmp_path: Path
) -> None:
    import site

    result, _workdir = installed_wheel
    assert result.returncode == 0, result.stderr or result.stdout
    report = json.loads(result.stdout)
    bootstrap = r"""
import hashlib
import json
import os
from pathlib import Path
import sys

install_root = Path(sys.argv[1]).resolve()
for dependency_root in reversed(sys.argv[2:]):
    sys.path.insert(0, dependency_root)
sys.path.insert(0, str(install_root))
sys.dont_write_bytecode = True
blocked = []

def reject_installation_writes(event, args):
    paths = []
    if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
        if args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND):
            paths = [args[0]]
    elif event in {"os.mkdir", "os.remove", "os.rmdir"}:
        paths = [args[0]]
    elif event == "os.rename":
        paths = list(args[:2])
    for value in paths:
        path = Path(os.fsdecode(value)).resolve()
        if path.is_relative_to(install_root):
            blocked.append(str(path))
            raise PermissionError("installation is read-only in this probe")

sys.addaudithook(reject_installation_writes)
try:
    (install_root / "must-not-write").write_text("guard probe")
except PermissionError:
    pass
assert len(blocked) == 1
blocked.clear()

import aerial_lls
from aerial_lls.package_data import validate_resources
from aerial_lls.test.runRegression import main
from aerial_lls.validation.artifact_compare import main as compare
from aerial_lls.test.qualify_group2_graph import _parser

assert not list(validate_resources())
workspace = Path.cwd()
options = ["--level", "3", "--channel", "ssb", "--mode", "gentv",
           "--device", "cpu", "--workers", "1", "--native-threads", "1"]
assert main(options) == 0
assert main([*options, "--workdir", "chosen workspace"]) == 0

def tv_hashes(root):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*") if p.suffix in {".h5", ".yaml"}}

original = tv_hashes(workspace / "GPU_test_input")
explicit = tv_hashes(workspace / "chosen workspace/GPU_test_input")
assert set(original) == {
    "TVnr_1001_SSB_gNB_CUPHY_s0p0.h5",
    "TVnr_1001_gNB_FAPI_s0.h5",
}
assert original == explicit
assert not list((workspace / "GPU_test_input").rglob("*.yaml"))
assert not list((workspace / "chosen workspace/GPU_test_input").rglob("*.yaml"))
assert compare(["--reference", str(workspace / "chosen workspace/GPU_test_input"),
                "--output", "comparisons/installed.csv", "--workers", "1",
                "--no-progress"]) == 0
assert (workspace / "comparisons/installed.csv").is_file()
assert (workspace / "comparisons/installed.md").is_file()
qualification = _parser().parse_args([])
assert qualification.component_dir == workspace
assert qualification.output_dir.is_relative_to(workspace)
assert qualification.report.parent == workspace
for name, module in list(sys.modules.items()):
    origin = getattr(module, "__file__", None)
    if (name == "aerial_lls" or name.startswith("aerial_lls.")) and origin:
        assert Path(origin).resolve().is_relative_to(install_root), (name, origin)
assert not blocked, blocked
print(json.dumps({"installed_workspace_passed": True, "tv_files": len(original),
                  "default_explicit_tvs_equal": True, "installation_writes": blocked}))
"""
    probe = subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            "-c",
            bootstrap,
            report["install_root"],
            *site.getsitepackages(),
        ],
        cwd=tmp_path,
        env=dict(os.environ, PYTHONPATH="/synthetic/unused-source"),
        capture_output=True,
        text=True,
        check=False,
        timeout=90,
    )
    assert probe.returncode == 0, probe.stdout + probe.stderr
    assert json.loads(probe.stdout.splitlines()[-1])["installed_workspace_passed"]


@pytest.mark.parametrize(
    "arguments, expected", [(["--help"], 0), (["--synthetic-invalid-option"], 2)]
)
def test_installed_regression_module_runs_from_terminal(
    installed_wheel, tmp_path, arguments, expected
):
    result, _workdir = installed_wheel
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(result.stdout)
    environment = dict(
        os.environ,
        PYTHONPATH=report["install_root"],
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    environment.pop("PYTHONHOME", None)
    origin = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from pathlib import Path; import aerial_lls.test.runRegression as launcher; assert Path(launcher.__file__).resolve().is_relative_to(Path(sys.argv[1]).resolve())",
            report["install_root"],
        ],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert origin.returncode == 0, origin.stdout + origin.stderr
    launched = subprocess.run(
        [sys.executable, "-m", "aerial_lls.test.runRegression", *arguments],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert launched.returncode == expected, launched.stdout + launched.stderr
    output = launched.stdout if expected == 0 else launched.stderr
    assert "usage: runRegression.py" in output
    if expected:
        assert "unrecognized arguments: --synthetic-invalid-option" in output
