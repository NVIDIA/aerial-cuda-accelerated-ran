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

"""Exercise installed-wheel validation without importing CUDA or PyAerial."""

import importlib.util
from contextlib import redirect_stdout
import io
from pathlib import Path
import subprocess
import sysconfig
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


SPEC = importlib.util.spec_from_file_location(
    "check_wheel", Path(__file__).resolve().parents[1] / "check_wheel.py"
)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError("Unable to load the wheel checker")
CHECKER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CHECKER)


class WheelCheckTests(unittest.TestCase):
    """Verify relocation and dependency rejection against realistic ELF output."""

    def setUp(self) -> None:
        """Create an installed-package layout with a private shared library."""
        fixture = tempfile.TemporaryDirectory()
        self.addCleanup(fixture.cleanup)
        self.site = Path(fixture.name) / "site-packages"
        suffix = sysconfig.get_config_var("EXT_SUFFIX")
        if not suffix:
            raise RuntimeError("Tests require a CPython extension suffix")
        self.extension = self.site / "aerial/pycuphy" / f"_pycuphy{suffix}"
        self.extension.parent.mkdir(parents=True)
        self.libs = self.site / "pyaerial.libs"
        self.libs.mkdir()
        (self.libs / "libcuphy-fixture.so").touch()
        self.linked = "\n".join([
            f"{name} => {self.site}/nvidia/cu13/lib/{name} (0x00001234)"
            for name in ("libcudart.so.13", "libcupti.so.13")
        ])

    def check(self, dynamic: str = "", linked: str | None = None) -> None:
        """Run the real checker with only ELF inspection and import replaced."""
        def output(command: str, *_args: str) -> str:
            """Provide synthetic ELF output without loading a native library."""
            return dynamic if command == "readelf" else (
                self.linked if linked is None else linked
            )

        with patch.object(CHECKER.importlib, "import_module", return_value=SimpleNamespace(
                __file__=str(self.extension))), \
                patch.object(CHECKER, "_command_output", side_effect=output):
            with redirect_stdout(io.StringIO()):
                CHECKER.main()

    def test_rejects_nonrelocatable_search_paths(self) -> None:
        """Absolute, current-directory and escaping paths must not pass."""
        for search_path in ("/output/build/cuPHY", "/custom/sdk/lib", ".",
                            "$ORIGIN:/output/build", "$ORIGIN:",
                            "$ORIGIN/../../../../outside"):
            with self.subTest(search_path=search_path), self.assertRaises(CHECKER.WheelValidationError):
                self.check(f" 0x001d (RUNPATH) Library runpath: [{search_path}]")

    def test_rejects_external_private_library(self) -> None:
        """Resolvable SDK libraries outside the installation still fail."""
        with self.assertRaises(CHECKER.WheelValidationError):
            self.check(linked=self.linked +
                       "\nlibcuphy.so => /output/build/cuPHY/libcuphy.so (0x00001234)")

    def test_rejects_direct_external_private_library(self) -> None:
        """Dependencies recorded as absolute paths can appear without an arrow."""
        with self.assertRaises(CHECKER.WheelValidationError):
            self.check(linked=self.linked + "\n/output/build/libcuphy.so (0x00001234)")

    def test_rejects_path_dependent_needed_entry(self) -> None:
        """DT_NEEDED must name a library rather than a checkout-specific path."""
        with self.assertRaises(CHECKER.WheelValidationError):
            self.check(" 0x0001 (NEEDED) Shared library: [/output/build/libcuphy.so]")

    def test_accepts_installed_private_and_system_libraries(self) -> None:
        """Bundled libraries, policy system libraries and the driver may resolve."""
        for interpreter in ("/lib64/ld-linux-x86-64.so.2", "/lib/ld-linux-aarch64.so.1"):
            with self.subTest(interpreter=interpreter):
                self.check(linked=self.linked +
                           f"\nlibcuphy.so => {self.libs}/libcuphy-fixture.so (0x00001234)" +
                           "\nlibc.so.6 => /lib64/libc.so.6 (0x00001234)" +
                           "\nlibcuda.so.1 => /usr/lib64/libcuda.so.1 (0x00001234)" +
                           f"\n{interpreter} (0x00001234)" +
                           "\nlinux-vdso.so.1 (0x00001234)")

    def test_accepts_relative_search_paths(self) -> None:
        """Both ORIGIN spellings and multiple package-relative entries work."""
        # Use an origin valid for both the extension and bundled library.
        self.check(" 0x000f (RPATH) Library rpath: [$ORIGIN:${ORIGIN}/..]")

    def test_accepts_stable_abi_filename(self) -> None:
        """The same installed-wheel checks also support the stacked ABI3 build."""
        self.extension = self.extension.with_name("_pycuphy.abi3.so")
        self.check()

    def test_rejects_unresolved_libraries(self) -> None:
        """A missing private library must fail even if runtime wheels resolve."""
        with self.assertRaises(CHECKER.WheelValidationError):
            self.check(linked=self.linked + "\nlibcuphy.so => not found")

    def test_rejects_external_runtime_dependencies(self) -> None:
        """Both mandatory CUDA runtime dependencies must come from the install."""
        for name in ("libcudart.so.13", "libcupti.so.13"):
            with self.subTest(name=name), self.assertRaises(CHECKER.WheelValidationError):
                self.check(linked=self.linked.replace(
                    str(self.site / "nvidia/cu13/lib" / name), f"/usr/lib64/{name}"
                ))

    def test_rejects_mandatory_tensorrt_dependency(self) -> None:
        """TensorRT may be loaded on demand but must stay out of the ELF closure."""
        for name in ("libnvinfer.so.10", "libnvinfer_plugin.so.10", "libnvonnxparser.so.10"):
            with (
                self.subTest(name=name),
                self.assertRaisesRegex(CHECKER.WheelValidationError, "TensorRT"),
            ):
                self.check(f" 0x0001 (NEEDED) Shared library: [{name}]")

    def test_rejects_missing_runtime_dependency(self) -> None:
        """An absent mandatory runtime dependency must not be silently skipped."""
        with self.assertRaises(CHECKER.WheelValidationError):
            self.check(linked="\n".join(
                line for line in self.linked.splitlines() if not line.startswith("libcupti")
            ))

    def test_rejects_absent_bundled_libraries(self) -> None:
        """A package missing its private-library directory cannot pass."""
        (self.libs / "libcuphy-fixture.so").unlink()
        with self.assertRaises(CHECKER.WheelValidationError):
            self.check()

    def test_rejects_extension_without_file(self) -> None:
        """A module without a native artifact cannot establish wheel closure."""
        with patch.object(CHECKER.importlib, "import_module",
                          return_value=SimpleNamespace(__file__=None)):
            with self.assertRaisesRegex(CHECKER.WheelValidationError, "native extension file"):
                CHECKER.main()

    def test_rejects_bundled_external_runtimes(self) -> None:
        """Dependency-provided runtimes and the driver must never be vendored."""
        names = (
            "libcublas.so.13", "libcublasLt-1234abcd.so.13", "libnvblas.so.13",
            "libcufft-1234abcd.so.12", "libcufftw.so.12", "libcurand.so.10",
            "libcusolver.so.12", "libcusolverMg.so.12", "libcusparse.so.12",
            "libnvJitLink-1234abcd.so.13", "libcudart.so.13", "libcupti.so.13",
            "libcuda.so.1", "libnvinfer-1234abcd.so.10", "libnvinfer_plugin.so.10",
            "libnvonnxparser.so.10", "libnvinfer_builder_resource_sm90.so.10.14.1",
        )
        for name in names:
            with self.subTest(library=name):
                library = self.libs / name
                library.touch()
                try:
                    with self.assertRaisesRegex(CHECKER.WheelValidationError, "provided outside.*wheel"):
                        self.check()
                finally:
                    library.unlink()

    def test_uses_validation_error_for_inspection_failure(self) -> None:
        """Failed or unavailable ELF tools must raise the checker's error type."""
        for command in ("/bin/false", "/nonexistent/wheel-inspection-tool"):
            with self.subTest(command=command):
                with self.assertRaises(CHECKER.WheelValidationError) as caught:
                    CHECKER._command_output(command)
                self.assertIsInstance(caught.exception.__cause__,
                                      (subprocess.CalledProcessError, OSError))

    def test_uses_validation_error_for_import_failure(self) -> None:
        """An extension that cannot load is a wheel-validation failure."""
        with patch.object(CHECKER.importlib, "import_module",
                          side_effect=ImportError("missing native dependency")):
            with self.assertRaises(CHECKER.WheelValidationError) as caught:
                CHECKER.main()
        self.assertIsInstance(caught.exception.__cause__, ImportError)


if __name__ == "__main__":
    unittest.main()
