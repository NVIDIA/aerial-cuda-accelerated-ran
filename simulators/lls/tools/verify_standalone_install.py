#!/usr/bin/env python3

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

"""Build aerial-lls and verify its aerial_lls imports away from the source checkout."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import site
import subprocess
import sys
import tempfile
import venv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def _run(
    command: list[str],
    *,
    cwd: Path,
    log_path: Path | None = None,
    clean_imports: bool = False,
) -> subprocess.CompletedProcess[str]:
    environment = dict(os.environ)
    if clean_imports:
        environment.pop("PYTHONPATH", None)
        environment.pop("PYTHONHOME", None)
        environment["PYTHONNOUSERSITE"] = "1"
    result = subprocess.run(
        command,
        cwd=cwd,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
        timeout=600,
    )
    if log_path is not None:
        log_path.write_text(result.stdout + result.stderr)
    if result.returncode != 0:
        raise RuntimeError(
            f"command failed ({result.returncode}): {' '.join(command)}\n"
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
    return result


def _build_wheel(project_root: Path, wheel_dir: Path) -> Path:
    if importlib.util.find_spec("build") is not None:
        command = [
            sys.executable,
            "-m",
            "build",
            "--wheel",
            "--no-isolation",
            "--outdir",
            str(wheel_dir),
            str(project_root),
        ]
    elif uv := shutil.which("uv"):
        command = [
            uv,
            "build",
            "--wheel",
            "--out-dir",
            str(wheel_dir),
            str(project_root),
        ]
    else:
        command = [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            "--no-deps",
            "--wheel-dir",
            str(wheel_dir),
            str(project_root),
        ]
    _run(command, cwd=project_root, log_path=wheel_dir.parent / "build.log")
    wheels = tuple(wheel_dir.glob("aerial_lls-*.whl"))
    if len(wheels) != 1:
        raise RuntimeError(f"expected one aerial-lls wheel, found {len(wheels)}")
    return wheels[0]


def _install_wheel(wheel: Path, install_root: Path, project_root: Path) -> None:
    if uv := shutil.which("uv"):
        command = [
            uv,
            "pip",
            "install",
            "--python",
            sys.executable,
            "--no-deps",
            "--target",
            str(install_root),
            str(wheel),
        ]
    else:
        command = [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-deps",
            "--target",
            str(install_root),
            str(wheel),
        ]
    _run(command, cwd=project_root, log_path=install_root.parent / "install.log")


def _install_clean_wheel(wheel: Path, environment: Path, work_root: Path) -> Path:
    if environment.exists():
        raise ValueError("clean verification requires a new environment directory")
    venv.EnvBuilder(with_pip=True, system_site_packages=False).create(environment)
    interpreter = environment / (
        "Scripts/python.exe" if os.name == "nt" else "bin/python"
    )
    if uv := shutil.which("uv"):
        command = [uv, "pip", "install", "--python", str(interpreter), str(wheel)]
    else:
        command = [str(interpreter), "-m", "pip", "install", str(wheel)]
    _run(
        command,
        cwd=work_root,
        log_path=environment.parent / "install.log",
        clean_imports=True,
    )
    _run(
        [str(interpreter), "-m", "pip", "check"],
        cwd=work_root,
        log_path=environment.parent / "dependency-check.log",
        clean_imports=True,
    )
    return interpreter


def _smoke_installed_wheel(
    *,
    project_root: Path,
    install_root: Path,
    work_root: Path,
    interpreter: Path | None = None,
) -> dict[str, object]:
    bootstrap = """
import json
from importlib.metadata import distribution, distributions, requires
from pathlib import Path
import site
import sys

install_root, project_root = map(lambda p: Path(p).resolve(), sys.argv[1:3])
clean = sys.argv[3] == "clean"
if not clean:
    for dependency_root in reversed(sys.argv[4:]):
        sys.path.insert(0, dependency_root)
    sys.path.insert(0, str(install_root))

import aerial_lls
from aerial_lls.package_data import resource_inventory, validate_resources
from aerial_lls.pusch.catalogs.gentv import pusch_gentv_case

package_origin = Path(aerial_lls.__file__).resolve()
if not package_origin.is_relative_to(install_root):
    raise RuntimeError(f"aerial_lls resolved outside the wheel installation: {package_origin}")
checkout_on_sys_path = any(
    Path(entry).resolve().is_relative_to(project_root)
    for entry in sys.path if entry
)
if checkout_on_sys_path:
    raise RuntimeError("the source checkout is present on the isolated sys.path")
if clean:
    if sys.prefix == sys.base_prefix or site.ENABLE_USER_SITE:
        raise RuntimeError("clean probe is not isolated in its own environment")
    config = (Path(sys.prefix) / "pyvenv.cfg").read_text().lower()
    if "include-system-site-packages = false" not in config:
        raise RuntimeError("clean probe must not reuse system site-packages")
errors = list(validate_resources())
if errors:
    raise RuntimeError(f"packaged resource verification failed: {errors}")
case = pusch_gentv_case(7201)
dist = distribution("aerial-lls")
entry_points = {p.name: p.value for p in dist.entry_points if p.group == "console_scripts"}
for module in tuple(sys.modules.values()):
    name = getattr(module, "__name__", "")
    origin = getattr(module, "__file__", None)
    if name.startswith("aerial_lls.") and origin and not Path(origin).resolve().is_relative_to(install_root):
        raise RuntimeError(f"source module leaked into wheel probe: {origin}")
print(json.dumps({
    "distribution": dist.metadata["Name"],
    "package": aerial_lls.__name__, "version": aerial_lls.__version__,
    "package_origin": str(package_origin), "install_root": str(install_root),
    "checkout_on_sys_path": checkout_on_sys_path,
    "dependency_mode": "clean" if clean else "reused",
    "resource_count": len(resource_inventory()), "resource_errors": errors,
    "runtime_dependencies": sorted(r.split("==", 1)[0].lower()
        for r in (requires("aerial-lls") or ()) if "extra ==" not in r),
    "installed_versions": {d.metadata["Name"]: d.version for d in distributions()},
    "case_id": case.case_id, "entry_point_count": len(entry_points),
    "entry_points": entry_points,
}))
"""
    mode = "reused" if interpreter is None else "clean"
    command = [str(interpreter or sys.executable), "-I"]
    if interpreter is None:
        command.append("-S")
    command += ["-c", bootstrap, str(install_root), str(project_root), mode]
    if interpreter is None:
        command += site.getsitepackages()
    return json.loads(_run(command, cwd=work_root, clean_imports=True).stdout)


def _validate_tv_inventory(root: Path, samples: dict[str, tuple[int, ...]]) -> None:
    missing = []
    for channel, cases in samples.items():
        folder = root / channel / "GPU_test_input"
        for case in cases:
            prefix = f"TVnr_{case:04d}"
            patterns = (
                f"Cfg_{case:04d}.yaml",
                f"{prefix}_gNB_FAPI_s*.h5",
                f"{prefix}_{channel.upper()}_UE_CUPHY_*.h5",
                f"{prefix}_{channel.upper()}_gNB_CUPHY_*.h5",
            )
            for pattern in patterns:
                if not any(
                    p.is_file() and p.stat().st_size for p in folder.glob(pattern)
                ):
                    missing.append(str(folder / pattern))
    if missing:
        raise RuntimeError(f"missing TV artifact(s): {missing}")


def _check_installed_workflows(
    interpreter: Path,
    work_root: Path,
    entry_points: dict[str, str],
) -> dict[str, object]:
    logs = work_root / "logs"
    logs.mkdir()

    def check_help(name: str) -> str:
        executable = interpreter.parent / (name + ".exe" if os.name == "nt" else name)
        _run(
            [str(executable), "--help"],
            cwd=work_root,
            log_path=logs / f"{name}-help.log",
            clean_imports=True,
        )
        return name

    with ThreadPoolExecutor(max_workers=4) as pool:
        help_checked = list(pool.map(check_help, sorted(entry_points)))
    research = """
import json
import torch
from aerial_lls import Scenario

torch.set_num_threads(1)
scenario = Scenario.from_case("ssb", 1001)
scenario.to_yaml("research-scenario.yaml")
loaded = Scenario.from_yaml("research-scenario.yaml")
result = loaded.run(device="cpu", fidelity="exact", precision="fp64", noise_backend="threefry")
assert len(result.slots) == 1 and len(result.allocations) == 1
assert result.allocations[0].channel == "ssb"
print(json.dumps({"channel": "ssb", "case": 1001, "slots": len(result.slots)}))
"""
    api_result = _run(
        [str(interpreter), "-I", "-c", research],
        cwd=work_root,
        log_path=logs / "research-api.log",
        clean_imports=True,
    )
    samples = {"pusch": (7201, 7202, 7625), "ssb": (1001, 1004)}
    for channel, cases in samples.items():
        executable = interpreter.parent / (
            f"testCompGenTV_{channel}" + (".exe" if os.name == "nt" else "")
        )
        command = [
            str(executable),
            ",".join(map(str, cases)),
            "--mode",
            "genTV",
            "--device",
            "cpu",
            "--execution",
            "exact",
            "--precision",
            "fp64",
            "--noise-backend",
            "threefry",
            "--workers",
            "1",
            "--torch-threads",
            "1",
            "--output-root",
            str(work_root / "tvs" / channel),
        ]
        _run(
            command,
            cwd=work_root,
            log_path=logs / f"{channel}-tvs.log",
            clean_imports=True,
        )
    _validate_tv_inventory(work_root / "tvs", samples)
    artifacts = {
        str(p.relative_to(work_root / "tvs")): hashlib.sha256(
            p.read_bytes()
        ).hexdigest()
        for p in sorted((work_root / "tvs").rglob("*"))
        if p.is_file()
    }
    if not artifacts:
        raise RuntimeError("installed TV generation produced no artifacts")
    return {
        "cli_help_checked": help_checked,
        "research_api": json.loads(api_result.stdout),
        "tv_samples": samples,
        "tv_artifact_sha256": artifacts,
    }


def _verify_in_workspace(
    project_root: Path,
    workspace: Path,
    *,
    clean_environment: bool,
    check_workflows: bool,
) -> dict[str, object]:
    if check_workflows and not clean_environment:
        raise ValueError("workflow verification requires --clean-environment")
    if workspace.is_relative_to(project_root):
        raise ValueError("verification workspace must be outside the source checkout")
    work_root = workspace / "outside-checkout"
    work_root.mkdir(parents=True)
    wheel = _build_wheel(project_root, workspace / "dist")
    install_root = workspace / ("environment" if clean_environment else "installed")
    interpreter = (
        _install_clean_wheel(wheel, install_root, work_root)
        if clean_environment
        else None
    )
    if not clean_environment:
        install_root.mkdir()
        _install_wheel(wheel, install_root, project_root)
    report = _smoke_installed_wheel(
        project_root=project_root,
        install_root=install_root,
        work_root=work_root,
        interpreter=interpreter,
    )
    report.update(
        wheel=wheel.name, wheel_sha256=hashlib.sha256(wheel.read_bytes()).hexdigest()
    )
    if check_workflows:
        report["workflows"] = _check_installed_workflows(
            interpreter, work_root, report["entry_points"]
        )
    (workspace / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )
    return report


def verify(
    project_root: Path,
    *,
    workdir: Path | None = None,
    clean_environment: bool = False,
    check_workflows: bool = False,
) -> dict[str, object]:
    project_root = project_root.resolve()
    if workdir is not None:
        workdir = workdir.resolve()
        workdir.mkdir(parents=True, exist_ok=True)
        return _verify_in_workspace(
            project_root,
            workdir,
            clean_environment=clean_environment,
            check_workflows=check_workflows,
        )
    with tempfile.TemporaryDirectory(prefix="aerial-lls-wheel-") as temporary:
        return _verify_in_workspace(
            project_root,
            Path(temporary),
            clean_environment=clean_environment,
            check_workflows=check_workflows,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).parents[1])
    parser.add_argument(
        "--workdir",
        type=Path,
        help="new external workspace; retain wheel, logs and report",
    )
    parser.add_argument(
        "--clean-environment",
        action="store_true",
        help="install declared dependencies into a fresh isolated environment",
    )
    parser.add_argument(
        "--check-workflows",
        action="store_true",
        help="check installed CLI help, research API and five CPU TVs; requires clean environment",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            verify(
                args.project_root,
                workdir=args.workdir,
                clean_environment=args.clean_environment,
                check_workflows=args.check_workflows,
            ),
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
