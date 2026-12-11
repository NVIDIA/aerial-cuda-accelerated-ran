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

"""Exercise the companion-wheel preflight against actual wheel metadata."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

SCRIPT = Path(__file__).resolve().parents[1] / "check_companion_wheel.py"


class CompanionWheelTests(unittest.TestCase):
    """Reject incompatible companion artifacts before downloading dependencies."""

    def test_companion_metadata_must_match_project_pin(self) -> None:
        """Read the version and name from METADATA, rather than trusting the filename."""
        for name, version, accepted in (("gpu3gppchan", "0.1.6", True),
                                        ("gpu3gppchan", "0.1.5", False),
                                        ("other", "0.1.6", False)):
            with self.subTest(name=name, version=version), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                project = root / "pyproject.toml"
                project.write_text('[project]\ndependencies = ["gpu3gppchan==0.1.6"]\n')
                wheel = root / "gpu3gppchan-0.1.6-py3-none-any.whl"
                with zipfile.ZipFile(wheel, "w") as archive:
                    archive.writestr("gpu3gppchan-0.1.6.dist-info/METADATA",
                                     f"Name: {name}\nVersion: {version}\n")
                result = subprocess.run([sys.executable, str(SCRIPT), str(project), str(wheel)],
                                        check=False, capture_output=True, text=True)
                self.assertEqual(result.returncode == 0, accepted, result.stderr)


if __name__ == "__main__":
    unittest.main()
