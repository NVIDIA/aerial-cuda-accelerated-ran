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

import subprocess
import tarfile
import zipfile
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[2]
REQUIRED_SUFFIXES = {
    "aerial_sls/phy/tables/awgn_curves.json",
    "aerial_sls/phy/tables/beta_tdl_a.json",
    "aerial_sls/phy/tables/beta_uma.json",
}


def _missing_suffixes(names: list[str]) -> set[str]:
    return {
        suffix for suffix in REQUIRED_SUFFIXES if not any(name.endswith(suffix) for name in names)
    }


def test_wheel_and_sdist_include_phy_abstraction_resources(tmp_path: Path) -> None:
    subprocess.run(
        ["uv", "build", "--out-dir", str(tmp_path)],
        cwd=REPOSITORY,
        check=True,
        capture_output=True,
        text=True,
    )
    wheel = next(tmp_path.glob("*.whl"))
    sdist = next(tmp_path.glob("*.tar.gz"))

    with zipfile.ZipFile(wheel) as archive:
        wheel_names = archive.namelist()
    with tarfile.open(sdist, "r:gz") as archive:
        sdist_names = archive.getnames()

    assert not _missing_suffixes(wheel_names)
    assert not _missing_suffixes(sdist_names)
    for names in (wheel_names, sdist_names):
        assert not any(
            name.endswith(("/phy/tables/manifest.json", "/phy/tables/runtime_key_index.json"))
            for name in names
        )
