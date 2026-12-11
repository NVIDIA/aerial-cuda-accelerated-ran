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

"""Setuptools bridge for building the CUDA/nanobind extension with CMake."""

from __future__ import annotations

import os
import logging
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path

import setuptools
from setuptools import Extension
from setuptools.command.build_ext import build_ext
from setuptools.command.build_py import build_py
from setuptools.errors import SetupError

# A non-empty value such as ``cp312`` requests one Stable-ABI wheel that is
# usable by that interpreter and later non-free-threaded CPython 3.x releases.
LIMITED_API = os.environ.get("GPU3GPPCHAN_LIMITED_API")
if LIMITED_API:
    if sys.version_info < (3, 12):
        raise SetupError(
            f"GPU3GPPCHAN_LIMITED_API={LIMITED_API!r} requires Python >= 3.12, "
            f"but this build uses {sys.version.split()[0]}."
        )
    if sysconfig.get_config_var("Py_GIL_DISABLED"):
        raise SetupError(
            f"GPU3GPPCHAN_LIMITED_API={LIMITED_API!r} is invalid on a "
            "free-threaded interpreter."
        )

RUNTIME_DEPENDENCIES = [
    "numpy",
    "h5py",
    "pyyaml",
    "nvidia-cuda-runtime>=13.0.88",
    "nvidia-curand>=10.4.0",
    "nvidia-cufft>=12.0.0",
    "cuda-bindings",
    # Free-threaded (cp314t) Windows wheels first shipped in cupy 14.2.0.
    'cupy-cuda13x; sys_platform != "win32"',
    'cupy-cuda13x[ctk]>=14.2.0; sys_platform == "win32"',
]


class CMakeExtension(Extension):
    """A setuptools extension whose sources are built by the repo CMake project."""

    def __init__(self, name: str, source_dir: Path, py_limited_api: bool = False) -> None:
        super().__init__(name, sources=[], py_limited_api=py_limited_api)
        self.source_dir = source_dir.resolve()


class CleanBuildPy(build_py):
    """Recreate the package staging directory for every wheel build."""

    def run(self) -> None:
        package_dir = Path(self.build_lib) / "gpu3gppchan"
        if package_dir.is_dir():
            shutil.rmtree(package_dir)
        super().run()


class CMakeBuild(build_ext):
    """Build the nanobind module and package-local runtime library with CMake."""

    def run(self) -> None:
        if shutil.which("cmake") is None:
            raise SetupError("CMake is required to build the gpu3gppchan wheel")
        super().run()

    def build_extension(self, ext: Extension) -> None:
        if not isinstance(ext, CMakeExtension):
            super().build_extension(ext)
            return

        if os.environ.get("GPU3GPPCHAN_NATIVE_DIR"):
            self._package_prebuilt(ext)
            return

        ext_fullpath = Path(self.get_ext_fullpath(ext.name)).resolve()
        ext_dir = ext_fullpath.parent
        ext_dir.mkdir(parents=True, exist_ok=True)
        cfg = "Debug" if self.debug else os.environ.get("CMAKE_BUILD_TYPE", "Release")
        # Keep ABI modes and build types separate. Recreate the local CMake
        # tree because it can outlive a checkout relocation (for example,
        # /opt/nvidia/cuBB to a host workspace) or an isolated build env.
        abi_mode = "abi3" if LIMITED_API else (
            sysconfig.get_config_var("SOABI") or "cpython"
        )
        if sys.platform == "win32":
            # CUTLASS contains headers whose relative paths exceed MAX_PATH
            # when copied under setuptools' default build_temp hierarchy.
            # Use a fresh, short tree for each invocation: FetchContent Git
            # checkouts may retain restrictive ACLs after an interrupted or
            # elevated previous build, which makes reusing them unreliable.
            build_dir = (
                Path(tempfile.mkdtemp(prefix="gpu3gppchan-"))
                / ext.name / cfg.lower() / abi_mode
            )
        else:
            build_dir = Path(self.build_temp).resolve() / ext.name / cfg.lower() / abi_mode
        if build_dir.exists():
            shutil.rmtree(build_dir)
        build_dir.mkdir(parents=True, exist_ok=True)
        cuda_archs = os.environ.get(
            "GPU3GPPCHAN_CUDA_ARCHS",
            os.environ.get("CMAKE_CUDA_ARCHITECTURES", "80;86;89;90;100;120;121"),
        )
        cmake_args = [
            "-S", str(ext.source_dir), "-B", str(build_dir),
            f"-DCMAKE_BUILD_TYPE={cfg}",
            f"-DCMAKE_CUDA_ARCHITECTURES={cuda_archs}",
            f"-DPython3_EXECUTABLE={sys.executable}",
            f"-DPython_EXECUTABLE={sys.executable}",
            "-DACAR_GPU3GPPCHAN_BUILD_EXAMPLES=OFF",
            "-DACAR_GPU3GPPCHAN_BUILD_NANOBIND=ON",
            "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON",
            # Static analysis is a CI concern; isolated wheel environments
            # intentionally contain only build dependencies.
            "-DENABLE_CPPCHECK=OFF",
        ]
        if sys.platform == "win32":
            cuda_root = Path(sysconfig.get_paths()["purelib"]) / "nvidia" / "cu13"
            nvcc = cuda_root / "bin" / "nvcc.exe"
            if nvcc.is_file():
                cmake_args.extend((f"-DCUDAToolkit_ROOT={cuda_root}", f"-DCMAKE_CUDA_COMPILER={nvcc}"))
            else:
                self.announce(
                    f"No pip-provided nvcc at {nvcc}; falling back to CMake discovery.",
                    level=logging.WARNING,
                )
        else:
            cuda_root = self._cuda_root()
            if cuda_root:
                cmake_args.extend((
                    f"-DCUDAToolkit_ROOT={cuda_root}",
                    f"-DCMAKE_CUDA_COMPILER={cuda_root / 'bin' / 'nvcc'}",
                ))
        if sys.platform != "win32" and os.environ.get("GPU3GPPCHAN_STATIC_HDF5", "1") != "0":
            # Link a source-built static HDF5 (no S3/curl support) instead of
            # the distribution's libhdf5, which would drag libcurl, libcrypto
            # and about thirty other libraries into the wheel via auditwheel.
            # Set GPU3GPPCHAN_STATIC_HDF5=0 to use the system HDF5.
            cmake_args.append("-DACAR_GPU3GPPCHAN_STATIC_HDF5=ON")
        if LIMITED_API:
            cmake_args.append("-DACAR_GPU3GPPCHAN_STABLE_ABI=ON")
        nanobind_dir = self._nanobind_cmake_dir()
        if nanobind_dir:
            cmake_args.append(f"-Dnanobind_DIR={nanobind_dir}")
        mathdx_dir = self._mathdx_cmake_dir()
        if mathdx_dir:
            cmake_args.append(f"-Dmathdx_DIR={mathdx_dir}")
        mathdx_root = self._mathdx_root()
        if mathdx_root and not mathdx_dir:
            cmake_args.append(f"-DGPU3GPPCHAN_MATHDX_ROOT={mathdx_root}")
        if "CMAKE_GENERATOR" not in os.environ and shutil.which("ninja"):
            cmake_args.extend(("-G", "Ninja"))

        subprocess.run(["cmake", "--fresh", *cmake_args], check=True)
        build_args = ["cmake", "--build", str(build_dir), "--target", "_gpu3gppchan", "--config", cfg]
        jobs = os.environ.get("CMAKE_BUILD_PARALLEL_LEVEL") or os.environ.get("MAX_JOBS")
        if jobs:
            build_args.extend(("-j", jobs))
        subprocess.run(build_args, check=True)

        if sys.platform == "win32":
            expected = "_gpu3gppchan.pyd" if LIMITED_API else f"_gpu3gppchan{sysconfig.get_config_var('EXT_SUFFIX')}"
            built_ext = build_dir / "python" / expected
            if not built_ext.is_file():
                raise SetupError(f"Expected {expected} under {build_dir / 'python'}")
        else:
            built_ext = self._find_one(build_dir / "python", "_gpu3gppchan*.so", "Python extension")
            if LIMITED_API and ".abi3." not in built_ext.name:
                raise SetupError(f"Stable-ABI build requested but found {built_ext.name}")
        self._clean_generated_outputs(ext_dir)
        shutil.copy2(built_ext, ext_fullpath)
        if sys.platform == "win32":
            self._copy_windows_hdf5_runtime(built_ext.parent, ext_dir)
        else:
            # Skip the unversioned linker name (libgpu3gppchan.so): it is a
            # symlink to the SONAME file in the build tree, but copying
            # dereferences it and would ship the ~80 MB library twice. Nothing
            # loads it at runtime; the extension needs the SONAME file only.
            libraries: list[Path] = sorted(path for path in (build_dir / "src").glob("libgpu3gppchan.so*")
                               if path.is_file() and path.name != "libgpu3gppchan.so")
            if not libraries:
                raise SetupError(f"Could not find gpu3gppchan runtime library under {build_dir / 'src'}")
            # Bundle every versioned runtime filename, including the SONAME
            # needed by the extension, without hardcoding the ABI version here.
            for library in libraries:
                shutil.copy2(library, ext_dir / library.name)
        if self.editable_mode:
            source_package_dir = THIS_DIR / "src" / "gpu3gppchan"
            self._clean_generated_outputs(source_package_dir)
            shutil.copy2(built_ext, source_package_dir / ext_fullpath.name)
            if sys.platform == "win32":
                self._copy_windows_hdf5_runtime(built_ext.parent, source_package_dir)
            else:
                shutil.copy2(library, source_package_dir / library.name)

    def _package_prebuilt(self, ext: CMakeExtension) -> None:
        """Stage only artifacts explicitly produced by the CMake wheel core."""
        source = Path(os.environ["GPU3GPPCHAN_NATIVE_DIR"]).resolve()
        marker = source / "gpu3gppchan-native.txt"
        if not marker.is_file() or marker.read_text().strip() != "gpu3gppchan":
            raise SetupError("Prebuilt wheel artifacts must come from the native gpu3gppchan target")
        destination = Path(self.get_ext_fullpath(ext.name)).resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        self._clean_generated_outputs(destination.parent)
        pattern = "_gpu3gppchan*.pyd" if sys.platform == "win32" else "_gpu3gppchan*.so"
        extension = self._find_one(source, pattern, "Python extension")
        if LIMITED_API and sys.platform != "win32" and ".abi3." not in extension.name:
            raise SetupError("Stable ABI wheel requires a prebuilt abi3 extension")
        shutil.copy2(extension, destination)
        if sys.platform == "win32":
            self._copy_windows_hdf5_runtime(source, destination.parent)
        else:
            libraries = sorted(source.glob("libgpu3gppchan.so.*"))
            if not libraries:
                raise SetupError("Prebuilt wheel is missing its native gpu3gppchan runtime")
            for library in libraries:
                shutil.copy2(library, destination.parent / library.name)

    @staticmethod
    def _nanobind_cmake_dir() -> str | None:
        try:
            import nanobind
        except ImportError:
            return None
        return nanobind.cmake_dir()

    @staticmethod
    def _mathdx_root() -> str | None:
        """Return the MathDx headers installed in the isolated build env."""
        try:
            package_root = Path(distribution("nvidia-mathdx").locate_file("nvidia/mathdx"))
        except PackageNotFoundError:
            return None
        return str(package_root) if (package_root / "include" / "cufftdx.hpp").is_file() else None

    @staticmethod
    def _mathdx_cmake_dir() -> str | None:
        """Locate a complete MathDx SDK, including the container installation."""
        roots = [
            os.environ.get("GPU3GPPCHAN_MATHDX_ROOT"),
            os.environ.get("MATHDX_ROOT"),
        ]
        default_root = Path("/usr/local/nvidia/mathdx")
        if default_root.is_dir():
            roots.extend(
                str(path) for path in sorted(default_root.iterdir(), reverse=True)
            )

        for root in filter(None, roots):
            config_dir = Path(root) / "lib" / "cmake" / "mathdx"
            if any((config_dir / name).is_file()
                   for name in ("mathdx-config.cmake", "mathdxConfig.cmake")):
                return str(config_dir)
        return None

    @staticmethod
    def _cuda_root() -> Path | None:
        """Locate a CUDA toolkit for an isolated Linux wheel build."""
        candidates = [
            os.environ.get("CUDA_HOME"),
            os.environ.get("CUDA_PATH"),
            "/usr/local/cuda-13.5",
            "/usr/local/cuda-13.4",
            "/usr/local/cuda-13.3",
            "/usr/local/cuda",
        ]
        for candidate in filter(None, candidates):
            root = Path(candidate)
            if (root / "bin" / "nvcc").is_file():
                return root
        return None

    @staticmethod
    def _find_one(root: Path, pattern: str, description: str) -> Path:
        matches = sorted(path for path in root.glob(pattern) if path.is_file())
        if not matches:
            raise SetupError(f"Could not find {description} under {root}")
        return matches[0]

    @staticmethod
    def _copy_windows_hdf5_runtime(source: Path, destination: Path) -> None:
        runtime = source / "gpu3gppchan_hdf5.dll"
        if not runtime.is_file():
            raise SetupError(f"Missing thread-safe HDF5 runtime: {runtime}")
        shutil.copy2(runtime, destination / runtime.name)

    @staticmethod
    def _clean_generated_outputs(package_dir: Path) -> None:
        patterns = ("_gpu3gppchan*.pyd", "gpu3gppchan_hdf5.dll") if sys.platform == "win32" else ("_gpu3gppchan*.so", "libgpu3gppchan*.so*")
        for pattern in patterns:
            for path in package_dir.glob(pattern):
                if path.is_file():
                    path.unlink()


class BinaryDistribution(setuptools.Distribution):
    """Mark the wheel as platform-specific even though compilation is external."""

    def has_ext_modules(self) -> bool:
        return True


THIS_DIR = Path(__file__).resolve().parent

setuptools.setup(
    name="gpu3gppchan",
    version="0.1.8",
    description="GPU-accelerated 3GPP channel models (TR 38.901)",
    long_description=(Path(__file__).parent / "README.md").read_text(
        encoding="utf-8"
    ),
    long_description_content_type="text/markdown",
    # Source and bundled native components have different terms; the referenced
    # notice defines their scopes without relicensing third-party code.
    license_expression="LicenseRef-gpu3gppchan-distribution",
    license_files=["licenses/*.txt"],
    python_requires=">=3.12",
    package_dir={"": "src"},
    packages=setuptools.find_packages(where="src"),
    install_requires=RUNTIME_DEPENDENCIES,
    extras_require={"test": ["pytest"]},
    ext_modules=[
        CMakeExtension(
            "gpu3gppchan._gpu3gppchan",
            THIS_DIR.parent,
            py_limited_api=bool(LIMITED_API),
        )
    ],
    cmdclass={"build_ext": CMakeBuild, "build_py": CleanBuildPy},
    options={"bdist_wheel": {"py_limited_api": LIMITED_API}} if LIMITED_API else {},
    distclass=BinaryDistribution,
    package_data={"gpu3gppchan": ["py.typed"]},
    zip_safe=False,
)
