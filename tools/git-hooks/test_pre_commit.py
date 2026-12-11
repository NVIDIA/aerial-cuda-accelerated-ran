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

"""Run with: python3 tools/git-hooks/test_pre_commit.py (no Docker required)."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

HOOK = Path(__file__).with_name("pre-commit").resolve()
SUCCESS = "pre-commit: format check passed."
CPP = "cuPHY-CP/oran/check.cpp"
CMAKE = "cuPHY-CP/oran/CMakeLists.txt"


class PassStatusTest(unittest.TestCase):
    def test_status(self):
        # mode, files, tool outcomes, exit code, success-message count
        cases = [
            ("host", [CPP], {}, 0, 1),
            ("host", [CMAKE], {}, 0, 1),
            ("host", [CPP, CMAKE], {}, 0, 1),
            ("inner", [CPP, CMAKE], {}, 0, 1),
            ("host", ["outside.cpp"], {}, 0, 0),
            ("inner", [], {}, 0, 0),
            ("host", [CPP], {"CF": "skip"}, 0, 0),
            ("host", [CPP, CMAKE], {"CMF": "skip"}, 0, 0),
            ("host", [CPP], {"CF": "violation"}, 1, 0),
            ("host", [CMAKE], {"CMF": "violation"}, 1, 0),
            ("inner", [CPP], {"CF": "violation"}, 42, 0),
            ("host", [CPP], {"CF": "error"}, 0, 0),
            ("host", [CMAKE], {"CMF": "error"}, 0, 0),
            ("inner", [CPP], {"CF": "error"}, 3, 0),
            ("inner", [CMAKE], {"CMF": "error"}, 3, 0),
            ("inner", [CPP, CMAKE], {"CF": "error", "CMF": "violation"}, 42, 0),
            ("host-wrapper", [CPP], {}, 0, 1),
        ]
        for mode, files, outcomes, expected_rc, expected_count in cases:
            with self.subTest(mode=mode, files=files, outcomes=outcomes), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                subprocess.run(["git", "-c", "init.templateDir=", "init", "-q", tmp], check=True)
                for name in files + [".clang-format", ".cmake-format.yaml"]:
                    path = root / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.touch()
                subprocess.run(["git", "-C", tmp, "add", "."], check=True)
                bin_dir = root / "bin"
                bin_dir.mkdir()
                for tool, key, version, violation, error in [
                    ("clang-format", "CF", "18.1.3", "clang-format-violations", "cannot read input"),
                    ("cmake-format", "CMF", "0.6.13", "formatting differs", "Traceback (most recent call last)"),
                ]:
                    stub = bin_dir / tool
                    stub.write_text(
                        "#!/bin/bash\n"
                        f'mode="${{{key}:-clean}}"\n'
                        f'if [ "$1" = "--version" ]; then\n'
                        f'  [ "$mode" = skip ] && echo 0.0.0 || echo {version}\n'
                        "  exit 0\nfi\n"
                        f'case "$mode" in\n'
                        f'  violation) echo "{violation}" >&2; exit 1;;\n'
                        f'  error) echo "{error}" >&2; exit 1;;\nesac\n'
                    )
                    stub.chmod(0o755)
                env = dict(os.environ, CF="clean", CMF="clean")
                env.update(outcomes)
                env["PATH"] = f"{bin_dir}:{env['PATH']}"
                command = ["bash", str(HOOK), "--check"]
                if mode == "host-wrapper":
                    (root / ".gitlab-ci.yml").write_text("AERIAL_DEVEL_IMAGE: fake\n")
                    # Exercise the outer path even when this test runs inside a container.
                    wrapper = root / "pre-commit"
                    source = HOOK.read_text()
                    gate = "if [ ! -f /.dockerenv ]; then"
                    self.assertEqual(source.count(gate), 1)
                    wrapper.write_text(source.replace(gate, "if true; then"))
                    command = ["bash", str(wrapper), "--check"]
                    docker = bin_dir / "docker"
                    docker.write_text(
                        "#!/bin/bash\n"
                        'case "$1" in\n'
                        "  info|image) exit 0;;\n"
                        "  run)\n"
                        '    manifest=""\n'
                        '    while [ "$#" -gt 0 ]; do\n'
                        '      if [ "$1" = "-v" ] && [[ "$2" == *:/tmp/.pre-commit-manifest:ro ]]; then\n'
                        '        manifest="${2%:/tmp/.pre-commit-manifest:ro}"\n'
                        "      fi\n"
                        "      shift\n"
                        "    done\n"
                        '    [ -n "$manifest" ] || exit 125\n'
                        '    CF=error bash -s -- --in-container "$manifest"\n'
                        "    rc=$?\n"
                        '    printf "%s\\n" "$rc" > docker_rc\n'
                        '    exit "$rc";;\n'
                        "  *) exit 125;;\n"
                        "esac\n"
                    )
                    docker.chmod(0o755)
                if mode == "inner":
                    manifest = root / "manifest"
                    manifest.write_bytes(b"".join(name.encode() + b"\0" for name in files))
                    command = ["bash", str(HOOK), "--in-container", str(manifest)]
                result = subprocess.run(command, cwd=tmp, env=env, capture_output=True, text=True, check=False)
                output = result.stdout + result.stderr
                self.assertEqual(result.returncode, expected_rc, output)
                self.assertEqual(output.count(SUCCESS), expected_count, output)
                if mode == "host-wrapper":
                    self.assertEqual((root / "docker_rc").read_text(), "3\n", output)
                    self.assertIn("cannot read input", output)


if __name__ == "__main__":
    unittest.main()
