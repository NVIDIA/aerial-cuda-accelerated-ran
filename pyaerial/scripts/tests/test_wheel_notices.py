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

"""Check that wheel repair preserves notices for its actual native closure."""

import importlib.util
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location(
    "wheel_notices", Path(__file__).resolve().parents[1] / "wheel_notices.py"
)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError("Unable to load the wheel notice collector")
NOTICES = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(NOTICES)


class WheelNoticeTests(unittest.TestCase):
    """Use real unpacked-wheel files and synthetic dependency license providers."""

    def setUp(self) -> None:
        """Create a repaired wheel layout and an explicit license provider."""
        fixture = tempfile.TemporaryDirectory()
        self.addCleanup(fixture.cleanup)
        self.root = Path(fixture.name)
        self.wheel = self.root / "wheel"
        self.libs = self.wheel / "pyaerial.libs"
        self.libs.mkdir(parents=True)
        (self.libs / "libexample-1234abcd.so.1").touch()
        self.dist_info = self.wheel / "pyaerial-1.0.dist-info"
        self.dist_info.mkdir()
        (self.dist_info / "METADATA").write_text(
            "Metadata-Version: 2.4\nName: pyaerial\n\nDescription\n"
        )
        self.providers = self.root / "licenses"
        self.providers.mkdir()
        self.notice = self.providers / "libexample.so.1.txt"
        self.notice.write_text("Example dependency license\n")

    def test_preserves_notice_and_registers_metadata(self) -> None:
        """A vendored binary must carry its provider's full redistribution text."""
        NOTICES.collect_notices(self.wheel, {}, self.providers)
        self.assertEqual(
            (self.dist_info / "licenses/bundled/libexample.so.1.txt").read_text(),
            "Example dependency license\n",
        )
        self.assertIn("License-File: bundled/libexample.so.1.txt\n\nDescription",
                      (self.dist_info / "METADATA").read_text())

    def test_rejects_unknown_binary_without_notice(self) -> None:
        """Repair must fail instead of silently shipping an undocumented binary."""
        self.notice.unlink()
        with self.assertRaisesRegex(RuntimeError, "libexample.so.1"):
            NOTICES.collect_notices(self.wheel, {}, self.providers)

    def test_copies_referenced_common_license(self) -> None:
        """Debian notices referencing common license text must ship that text too."""
        self.notice.unlink()
        copyright_file = self.root / "copyright"
        copyright_file.write_text("See /usr/share/common-licenses/Apache-2.0.\n")
        common = self.root / "common"
        common.mkdir()
        (common / "Apache-2.0").write_text("Complete common license\n")
        with patch.object(NOTICES, "_package_notices", return_value=[copyright_file]):
            NOTICES.collect_notices(self.wheel, {"libexample.so.1": self.root / "libexample.so.1"},
                                    self.providers, common)
        self.assertEqual(
            (self.dist_info / "licenses/bundled/Apache-2.0").read_text(),
            "Complete common license\n",
        )

    def test_resolves_full_library_filename(self) -> None:
        """auditwheel may rename the real versioned file rather than its SONAME."""
        (self.libs / "libexample-1234abcd.so.1").rename(
            self.libs / "libexample-1234abcd.so.1.2.3"
        )
        installed = self.root / "libexample.so.1.2.3"
        installed.touch()
        soname = self.root / "libexample.so.1"
        soname.symlink_to(installed)
        copyright_file = self.root / "copyright"
        copyright_file.write_text("Full package license\n")
        with patch.object(NOTICES, "_package_notices", return_value=[copyright_file]):
            NOTICES.collect_notices(self.wheel, {"libexample.so.1": soname}, self.providers)
        self.assertEqual(
            (self.dist_info / "licenses/bundled/libexample.so.1.2.3.txt").read_text(),
            "Full package license\n",
        )

    def test_collects_all_rpm_license_files(self) -> None:
        """RPM builders must preserve all provider notices without dpkg installed."""
        self.notice.unlink()
        license_dir = self.root / "usr/share/licenses/example"
        license_dir.mkdir(parents=True)
        (license_dir / "LICENSE").write_text("Example license\n")
        (license_dir / "NOTICE").write_text("Example attribution\n")
        paths = "\n".join(str(path) for path in sorted(license_dir.iterdir()))
        responses = [subprocess.CompletedProcess([], 0, "example\n", ""),
                     subprocess.CompletedProcess([], 0, paths, "")]
        with patch.object(NOTICES.shutil, "which", side_effect=lambda cmd:
                          "/usr/bin/rpm" if cmd == "rpm" else None), \
                patch.object(NOTICES.subprocess, "run", side_effect=responses):
            NOTICES.collect_notices(self.wheel, {"libexample.so.1": self.root / "libexample.so.1"},
                                    self.providers)
        bundled_text = "".join(path.read_text() for path in
                               (self.dist_info / "licenses/bundled").iterdir())
        self.assertIn("Example license\n", bundled_text)
        self.assertIn("Example attribution\n", bundled_text)


if __name__ == "__main__":
    unittest.main()
