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

"""Package builds preserve runtime capture payloads."""

import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

from tests._paths import PROJECT_ROOT


@pytest.fixture
def package_checkout(tmp_path: Path) -> Path:
    source = PROJECT_ROOT
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    shutil.copy2(source / "pyproject.toml", checkout)
    for path in source.glob("*.py"):
        shutil.copy2(path, checkout)
    shutil.copytree(source / "src" / "aerial_lls", checkout / "src" / "aerial_lls")
    shutil.copytree(source / "tools/benchmarks", checkout / "tools/benchmarks")
    return checkout


def build_package(checkout: Path, artifact: str) -> subprocess.CompletedProcess[str]:
    if artifact == "editable":
        command = [
            "uv",
            "pip",
            "install",
            "--no-deps",
            "--python",
            sys.executable,
            "--target",
            str(checkout / "site"),
            "--editable",
            str(checkout),
        ]
    else:
        command = ["uv", "build", f"--{artifact}", "--out-dir", "dist", str(checkout)]
    return subprocess.run(
        command,
        cwd=checkout,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize("artifact", ("wheel", "sdist", "editable"))
def test_package_build_preserves_materialized_captures(
    package_checkout: Path, artifact: str
) -> None:
    captures = package_checkout / "src/aerial_lls/data/runsim"
    expected = {
        path.name: path.read_bytes() for path in captures.glob("*_pcap_example.txt")
    }
    assert expected

    result = build_package(package_checkout, artifact)

    assert result.returncode == 0, result.stdout + result.stderr
    if artifact == "wheel":
        wheel = next((package_checkout / "dist").glob("*.whl"))
        with zipfile.ZipFile(wheel) as archive:
            members = archive.namelist()
            assert not any("_developer/" in name for name in members)
            assert not any("benchmarks/" in name for name in members)
            assert not any("manifests/cases/" in name for name in members)
            assert not any("case_manifests/" in name for name in members)
            for name, payload in expected.items():
                assert archive.read(f"aerial_lls/data/runsim/{name}") == payload
    elif artifact == "sdist":
        sdist = next((package_checkout / "dist").glob("*.tar.gz"))
        with tarfile.open(sdist) as archive:
            for name, payload in expected.items():
                member = next(
                    item
                    for item in archive.getmembers()
                    if item.name.endswith(f"/src/aerial_lls/data/runsim/{name}")
                )
                stream = archive.extractfile(member)
                assert stream is not None
                assert stream.read() == payload
    else:
        reader = """
import hashlib, json, site, sys
from importlib.resources import files
site.addsitedir(sys.argv[1])
captures = files("aerial_lls").joinpath("data", "runsim")
print(json.dumps({
    name: hashlib.sha256(captures.joinpath(name).read_bytes()).hexdigest()
    for name in json.loads(sys.argv[2])
}))
"""
        result = subprocess.run(
            [
                sys.executable,
                "-S",
                "-c",
                reader,
                str(package_checkout / "site"),
                json.dumps(list(expected)),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        assert json.loads(result.stdout) == {
            name: hashlib.sha256(payload).hexdigest()
            for name, payload in expected.items()
        }


def test_built_wheel_preserves_matlab_reference_assets(package_checkout: Path) -> None:
    assets = package_checkout / "src/aerial_lls/compliance/matlab_refgen"
    expected = {
        "aerial_lls/compliance/matlab_refgen/"
        + path.relative_to(assets).as_posix(): path.read_bytes()
        for path in assets.rglob("*")
        if path.is_file()
    }
    result = build_package(package_checkout, "wheel")
    assert result.returncode == 0, result.stdout + result.stderr
    wheel = next((package_checkout / "dist").glob("*.whl"))
    with zipfile.ZipFile(wheel) as archive:
        missing = set(expected) - set(archive.namelist())
        assert not missing, f"missing installed compliance assets: {sorted(missing)}"
        for name, payload in expected.items():
            assert archive.read(name) == payload
