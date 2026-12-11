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

"""Preserve redistribution notices for the repaired wheel's native closure."""

from pathlib import Path
import re
import shutil
import subprocess
import sys

_SDK_LIBRARIES = {"libcuphy.so", "libcuphy_ldpc.so", "libaerial_utils.so", "libnvlog.so"}
_SOURCE_NOTICES = {
    "libfmt": "fmt-LICENSE.txt",
    "libfmtlog-shared": "fmtlog-LICENSE.txt",
    "libyaml-cpp": "yaml-cpp-LICENSE.txt",
}


def _package_notices(library: Path) -> list[Path]:
    """Locate complete notices from the installed Debian or RPM provider."""
    resolved = library.resolve()
    candidates = [library, resolved]
    # Account for merged-/usr installations and dpkg's original paths.
    if str(resolved).startswith("/usr/"):
        candidates.append(Path(str(resolved)[4:]))
    if shutil.which("dpkg-query"):
        for candidate in candidates:
            result = subprocess.run(["dpkg-query", "--search", str(candidate)],
                                    check=False, capture_output=True, text=True)
            for line in result.stdout.splitlines():
                package, separator, _ = line.rpartition(": ")
                if separator:
                    notice = Path("/usr/share/doc") / package.split(":")[0] / "copyright"
                    if notice.is_file():
                        return [notice]
    if shutil.which("rpm"):
        owner = subprocess.run(["rpm", "-qf", "--qf", "%{NAME}", str(resolved)],
                               check=False, capture_output=True, text=True)
        if owner.returncode == 0:
            files = subprocess.run(["rpm", "-ql", owner.stdout.strip()],
                                   check=True, capture_output=True, text=True)
            notices = [path for path in map(Path, files.stdout.splitlines()) if path.is_file()
                       and ("/share/licenses/" in str(path) or
                            ("/share/doc/" in str(path) and
                             path.name.lower().startswith(("license", "copying", "copyright"))))]
            if notices:
                return sorted(notices)
    raise RuntimeError(f"No package copyright found for {library}; supply a SONAME.txt notice")


def collect_notices(wheel: Path, dependencies: dict[str, Path], providers: Path,
                    common: Path = Path("/usr/share/common-licenses")) -> None:
    """Copy notices for every bundled library and register them in wheel metadata.

    Args:
        wheel: Unpacked repaired wheel directory.
        dependencies: Original SONAMEs and resolved paths from the extension's ldd closure.
        providers: Source notices, including any explicit SONAME.txt overrides.
        common: Directory containing full texts referenced by Debian copyright files.

    Raises:
        RuntimeError: A bundled dependency cannot be matched to a notice provider.
    """
    dist_infos = list(wheel.glob("*.dist-info"))
    if len(dist_infos) != 1:
        raise RuntimeError("Expected exactly one wheel metadata directory")
    dist_info = dist_infos[0]
    destination = dist_info / "licenses" / "bundled"
    destination.mkdir(parents=True, exist_ok=True)
    added: set[str] = set()
    distribution = dist_info.name.split("-", maxsplit=1)[0]
    for library in sorted((wheel / f"{distribution}.libs").glob("*.so*")):
        soname = re.sub(r"-[0-9a-f]{8,}(?=\.so)", "", library.name)
        dependency = next((path for name, path in dependencies.items()
                           if soname in (name, path.name, path.resolve().name)), None)
        if soname in _SDK_LIBRARIES:
            notices = [providers / "pyaerial-LICENSE.txt"]
        elif (providers / f"{soname}.txt").is_file():
            notices = [providers / f"{soname}.txt"]
        elif soname.split(".so")[0] in _SOURCE_NOTICES:
            notices = [providers / _SOURCE_NOTICES[soname.split(".so")[0]]]
        elif dependency is not None:
            notices = _package_notices(dependency)
        else:
            raise RuntimeError(f"No license provider for bundled {soname}")
        for index, notice in enumerate(notices):
            text = notice.read_text()
            if not text.strip():
                raise RuntimeError(f"Empty license notice for {soname}: {notice}")
            name = f"{soname}.txt" if len(notices) == 1 else f"{soname}-{index}-{notice.name}"
            shutil.copyfile(notice, destination / name)
            added.add(f"bundled/{name}")
            for reference in re.findall(r"/usr/share/common-licenses/([\w.+-]+)", text):
                reference = reference.rstrip(".")  # A path may end a prose sentence.
                shutil.copyfile(common / reference, destination / reference)
                added.add(f"bundled/{reference}")

    metadata = dist_info / "METADATA"
    headers, separator, body = metadata.read_text().partition("\n\n")
    registrations = "".join(f"\nLicense-File: {name}" for name in sorted(added)
                            if f"License-File: {name}" not in headers.splitlines())
    metadata.write_text(headers + registrations + separator + body)


def main() -> None:
    """Collect the original dependency closure before auditwheel's SONAME renaming."""
    extension, wheel, providers = map(Path, sys.argv[1:])
    linked = subprocess.run(["ldd", str(extension)], check=True,
                            capture_output=True, text=True).stdout
    dependencies = {name: Path(path) for name, path in re.findall(
        r"^\s*(\S+) => (/\S+) \(", linked, re.MULTILINE
    )}
    collect_notices(wheel, dependencies, providers)


if __name__ == "__main__":
    main()
