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

"""Check standard launcher naming and the shared resources needed by both clients."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


CONTAINER_DIR = Path(__file__).resolve().parents[4] / "cuPHY-CP/container"


class ContainerLauncherTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="aerial-launcher-test-")
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name)
        self.sdk = root / "checkout"
        directory = self.sdk / "cuPHY-CP/container"
        directory.mkdir(parents=True)
        self.script = directory / "run_aerial.sh"
        shutil.copyfile(CONTAINER_DIR / "run_aerial.sh", self.script)
        (directory / "setup.sh").write_text(
            "AERIAL_REPO=example.invalid/\nAERIAL_IMAGE_NAME=aerial-devel\n"
            "AERIAL_VERSION_TAG=fixture-tag\nAERIAL_PLATFORM=linux/amd64\n"
        )
        self.log = root / "docker.jsonl"
        mock_bin = root / "bin"
        mock_bin.mkdir()
        docker = mock_bin / "docker"
        docker.write_text(
            f"#!{sys.executable}\n"
            "import json, os, sys\n"
            "with open(os.environ['MOCK_DOCKER_LOG'], 'a') as log:\n"
            "    log.write(json.dumps(sys.argv[1:]) + '\\n')\n"
            "if sys.argv[1] == 'info':\n"
            "    print('{\"runc\": {}}')\n"
        )
        docker.chmod(0o755)
        self.environment = {
            **os.environ,
            "PATH": f"{mock_bin}:{os.environ['PATH']}",
            "USER": "developer",
            "MOCK_DOCKER_LOG": str(self.log),
        }
        self.environment.pop("AERIAL_EXTRA_FLAGS", None)

    def calls(self) -> list[list[str]]:
        return [json.loads(line) for line in self.log.read_text().splitlines()] if self.log.exists() else []

    def invoke(self, *arguments: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", str(self.script), *arguments], env=self.environment,
            text=True, capture_output=True, timeout=10, check=False,
        )

    def test_default_and_role_suffix_preserve_shared_resources(self) -> None:
        for suffix in (None, "cuphy", "cumac"):
            with self.subTest(suffix=suffix):
                result = self.invoke(*(["--container-name-padding", suffix] if suffix else []))
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                expected = "c_aerial_developer" + (f"_{suffix}" if suffix else "")
                arguments = [call for call in self.calls() if call[0] == "run"][-1]
                for option in ("--name", "--hostname"):
                    self.assertEqual(arguments[arguments.index(option) + 1], expected)
                self.assertIn(f"{expected}:127.0.0.1", arguments)
                self.assertIn(f"{self.sdk}:/opt/nvidia/cuBB", arguments)
                self.assertIn("--ipc=host", arguments)
                self.assertIn("/var/lock:/var/lock", arguments)
                self.assertTrue(arguments[-1].endswith("/bin/bash"))
        pulls = [call for call in self.calls() if call[0] == "pull"]
        self.assertEqual(pulls, [["pull", "--platform=linux/amd64",
                                  "example.invalid/aerial-devel:fixture-tag"]] * 3)

    def test_invalid_suffix_is_rejected_before_docker(self) -> None:
        for value in (None, "", "bad/name", "--detached"):
            with self.subTest(value=value):
                result = self.invoke("--container-name-padding", *([] if value is None else [value]))
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertEqual(self.calls(), [])

    def test_command_is_preserved_with_suffix(self) -> None:
        command = "printf '%s\\n' 'hello world'"
        result = self.invoke("--container-name-padding", "cuphy", command)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        arguments = [call for call in self.calls() if call[0] == "run"][0]
        self.assertTrue(arguments[-1].endswith(command))

    def test_help_describes_suffix_without_contacting_docker(self) -> None:
        result = self.invoke("--help")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("--container-name-padding SUFFIX", result.stdout)
        self.assertEqual(self.calls(), [])


if __name__ == "__main__":
    unittest.main()
