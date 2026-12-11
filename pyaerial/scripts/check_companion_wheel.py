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

"""Reject a companion wheel whose identity does not match PyAerial's dependency."""

from email.parser import Parser
from pathlib import Path
import re
import sys
import tomllib
import zipfile


def main() -> None:
    """Check the declared exact pin against the wheel's authoritative METADATA."""
    project, wheel = map(Path, sys.argv[1:])
    requirements = tomllib.loads(project.read_text())["project"]["dependencies"]
    pins = [requirement.removeprefix("gpu3gppchan==") for requirement in requirements
            if requirement.startswith("gpu3gppchan==")]
    if len(pins) != 1:
        raise RuntimeError("PyAerial must declare exactly one gpu3gppchan version pin")
    with zipfile.ZipFile(wheel) as archive:
        metadata_paths = [name for name in archive.namelist() if name.endswith(".dist-info/METADATA")]
        if len(metadata_paths) != 1:
            raise RuntimeError(f"Expected exactly one wheel METADATA file: {wheel}")
        metadata = Parser().parsestr(archive.read(metadata_paths[0]).decode("utf-8"))
    name = re.sub(r"[-_.]+", "-", metadata.get("Name", "")).lower()
    if name != "gpu3gppchan" or metadata.get("Version") != pins[0]:
        raise RuntimeError(f"Expected gpu3gppchan=={pins[0]}, got {name}=={metadata.get('Version')}")
    print(f"Companion wheel matches gpu3gppchan=={pins[0]}: {wheel}")


if __name__ == "__main__":
    main()
