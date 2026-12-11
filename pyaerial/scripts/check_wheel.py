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

"""Validate that an installed PyAerial wheel is independent of the SDK build tree."""

import argparse
import importlib
from pathlib import Path
import re
import subprocess

# auditwheel 6.8.2, manylinux_2_34 lib_whitelist (shared by x86_64 and aarch64):
# https://github.com/pypa/auditwheel/blob/6.8.2/src/auditwheel/policy/manylinux-policy.json
# Keep this standalone checker independent of auditwheel in the runtime venv.
# libcuda.so.1 is our additional host-driver exception. This list checks
# dependency location only; auditwheel checks ABI/symbol-version compatibility.
_SYSTEM_LIBRARIES = frozenset({
    "libatomic.so.1", "libgcc_s.so.1", "libstdc++.so.6", "libm.so.6",
    "libmvec.so.1", "libanl.so.1", "libdl.so.2", "librt.so.1", "libc.so.6",
    "libnsl.so.1", "libutil.so.1", "libpthread.so.0", "libX11.so.6",
    "libXext.so.6", "libXrender.so.1", "libICE.so.6", "libSM.so.6",
    "libGL.so.1", "libgobject-2.0.so.0", "libgthread-2.0.so.0",
    "libglib-2.0.so.0", "libresolv.so.2", "libexpat.so.1", "libz.so.1",
    "libcuda.so.1",
})
_DEPENDENCY_WHEEL_LIBRARIES = frozenset({
    "libcudart.so.13", "libcupti.so.13",
})
# Shared policy for auditwheel exclusions and installed-wheel content checks.
# These libraries are supplied by the declared CUDA/TensorRT packages or driver.
_EXTERNAL_RUNTIME_SONAMES = frozenset({
    *_DEPENDENCY_WHEEL_LIBRARIES, "libcuda.so.1",
    "libcublas.so.13", "libcublasLt.so.13", "libnvblas.so.13",
    "libcufft.so.12", "libcufftw.so.12", "libcurand.so.10",
    "libcusolver.so.12", "libcusolverMg.so.12", "libcusparse.so.12",
    "libnvJitLink.so.13", "libnvinfer.so.10", "libnvinfer_plugin.so.10", "libnvonnxparser.so.10",
})
_TENSORRT_LIBRARY_PREFIXES = ("libnvinfer", "libnvonnxparser")
_EXTERNAL_RUNTIME_STEMS = frozenset(name.split(".so", maxsplit=1)[0]
                                    for name in _EXTERNAL_RUNTIME_SONAMES)


class WheelValidationError(RuntimeError):
    """An installed wheel failed native-library or runtime validation."""


def _command_output(*args: str) -> str:
    """Run a command and return its standard output."""
    try:
        return subprocess.run(args, check=True, capture_output=True, text=True).stdout
    except (subprocess.CalledProcessError, OSError) as error:
        raise WheelValidationError(f"ELF inspection command failed: {' '.join(args)}") from error


def _validate_dynamic(library: Path, dynamic: str, site_packages: Path) -> None:
    """Require relocatable search paths and library names in dynamic ELF tags."""
    for name in re.findall(r"\(NEEDED\).*?\[([^\]]*)\]", dynamic):
        if Path(name).name.startswith(_TENSORRT_LIBRARY_PREFIXES):
            raise WheelValidationError(
                f"{library.name} has a mandatory TensorRT dependency: {name}"
            )
        if "/" in name:
            raise WheelValidationError(f"{library.name} has a path-dependent DT_NEEDED entry: {name}")
    for paths in re.findall(r"\((?:RPATH|RUNPATH)\).*?\[([^\]]*)\]", dynamic):
        for entry in paths.split(":"):
            origin = next((token for token in ("$ORIGIN", "${ORIGIN}")
                           if entry == token or entry.startswith(token + "/")), None)
            if origin is None:
                raise WheelValidationError(f"{library.name} has nonrelocatable search path: {entry!r}")
            resolved = Path(str(library.parent) + entry[len(origin):]).resolve()
            if not resolved.is_relative_to(site_packages):
                raise WheelValidationError(
                    f"{library.name} search path escapes the installation: {entry}"
                )


def _validate_linkage(library: Path, linked: str, site_packages: Path) -> set[str]:
    """Reject missing dependencies and private libraries outside the installation."""
    missing = [line.strip() for line in linked.splitlines() if "not found" in line]
    if missing:
        raise WheelValidationError(f"unresolved libraries for {library.name}:\n" + "\n".join(missing))

    dependencies: set[str] = set()
    for line in linked.splitlines():
        name, separator, target = line.strip().partition(" => ")
        if not separator:
            target = name
            if not target.startswith("/"):
                continue  # The vDSO and statically linked objects have no filesystem dependency.
            name = Path(target.split(" (", maxsplit=1)[0]).name
            if name in {"ld-linux-x86-64.so.2", "ld-linux-aarch64.so.1"}:
                continue  # The ELF interpreter is supplied by the host.
        resolved = Path(target.split(" (", maxsplit=1)[0]).resolve()
        if name not in _SYSTEM_LIBRARIES and not resolved.is_relative_to(site_packages):
            raise WheelValidationError(
                f"{name} resolved outside the installed wheel environment: {resolved}"
            )
        dependencies.add(name)
    return dependencies


def _check_wheel(module_name: str, package: str, required_libraries: frozenset[str]) -> None:
    """Validate the installed extension and its shared-library closure."""
    try:
        module = importlib.import_module(module_name)
    except ImportError as error:
        raise WheelValidationError(f"Cannot import the installed {package} extension") from error
    module_path = module.__file__
    if module_path is None:
        raise WheelValidationError("Imported module has no native extension file")
    extension = Path(module_path).resolve()
    site_packages = extension.parents[module_name.count(".")]
    wheel_lib_dir = site_packages / f"{package}.libs"
    libraries = [extension, *sorted(wheel_lib_dir.glob("*.so*")),
                 *sorted(extension.parent.glob("lib*.so*"))]
    resolved_dependency_libraries: set[str] = set()
    if len(libraries) == 1:
        raise WheelValidationError(f"bundled wheel libraries not found: {wheel_lib_dir}")

    for library in libraries[1:]:
        # auditwheel may insert a content hash before the .so suffix.
        name = re.sub(r"-[0-9a-f]{8,}(?=\.so(?:\.|$))", "", library.name)
        stem = name.split(".so", maxsplit=1)[0]
        if stem in _EXTERNAL_RUNTIME_STEMS or stem.startswith(_TENSORRT_LIBRARY_PREFIXES):
            raise WheelValidationError(f"{library.name} must be provided outside the {package} wheel")

    for library in libraries:
        dynamic = _command_output("readelf", "-d", str(library))
        _validate_dynamic(library, dynamic, site_packages)
        linked = _command_output("ldd", str(library))
        resolved_dependency_libraries.update(_validate_linkage(library, linked, site_packages))

    missing_dependency_libraries = (
        required_libraries - resolved_dependency_libraries
    )
    if missing_dependency_libraries:
        raise WheelValidationError(
            "installed dependency libraries were not resolved: "
            + ", ".join(sorted(missing_dependency_libraries))
        )

    print(f"Standalone {package} wheel import passed: {extension}")


def main() -> None:
    """Validate the installed PyAerial wheel."""
    _check_wheel("aerial.pycuphy._pycuphy", "pyaerial", _DEPENDENCY_WHEEL_LIBRARIES)


def _cli() -> None:
    """Print packaging policy or validate the installed wheel."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--auditwheel-excludes", action="store_true",
                        help="Print driver and dependency-provided runtime SONAMEs")
    parser.add_argument("--check-companion", action="store_true",
                        help="Validate the installed gpu3gppchan wheel")
    options = parser.parse_args()
    if options.auditwheel_excludes:
        print("\n".join(sorted(_EXTERNAL_RUNTIME_SONAMES)))
    elif options.check_companion:
        _check_wheel("gpu3gppchan._gpu3gppchan", "gpu3gppchan",
                     frozenset({"libcudart.so.13", "libcurand.so.10", "libcufft.so.12"}))
    else:
        main()


if __name__ == "__main__":
    _cli()
