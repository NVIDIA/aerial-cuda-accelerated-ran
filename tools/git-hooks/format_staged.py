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

"""Format private index snapshots; publish only fully staged regular files."""

from __future__ import annotations
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SUCCESS = "pre-commit: format check passed."
PREFIX = b"cuPHY-CP/oran/"
SUFFIXES = {b"c", b"cc", b"cpp", b"cxx", b"h", b"hh", b"hpp", b"hxx", b"cu", b"cuh"}


def git(*args: str, input: bytes | None = None, env: dict[str, str] | None = None) -> bytes:
    return subprocess.run(["git", *args], input=input, env=env, check=True, stdout=subprocess.PIPE).stdout


def regular(path: Path) -> bool:
    # Only reject symlinks inside the checkout, not aliases above its root.
    root = Path.cwd()
    return path.is_file() and not any(
        p.is_symlink() for p in [path, *path.parents] if p == root or root in p.parents
    )

def replace_file(path: Path, data: bytes) -> None:
    """Replace through pinned, no-follow directory descriptors, never a link target."""
    relative = path.relative_to(Path.cwd())
    directory = os.open(Path.cwd(), os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    temporary = None
    try:
        for part in relative.parts[:-1]:
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
            os.close(directory)
            directory = child
        source = os.open(relative.name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=directory)
        try:
            mode = os.fstat(source).st_mode & 0o777
        finally:
            os.close(source)
        # The private name is created exclusively in the selected file's directory.
        for attempt in range(100):
            candidate = f".format-write-{os.getpid()}-{attempt}"
            try:
                fd = os.open(candidate, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=directory)
            except FileExistsError:
                continue
            temporary = candidate
            break
        else:
            raise RuntimeError("cannot reserve formatter output file")
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            os.fchmod(stream.fileno(), mode)
        os.replace(temporary, relative.name, src_dir_fd=directory, dst_dir_fd=directory)
        temporary = None
    finally:
        if temporary is not None:
            os.unlink(temporary, dir_fd=directory)
        os.close(directory)



def selected(name: bytes) -> bool:
    return name.startswith(PREFIX) and (
        name.rsplit(b".", 1)[-1] in SUFFIXES
        or name.endswith((b"/CMakeLists.txt", b".cmake", b".cmake.in"))
    )


def main(hook: str) -> int:
    root = Path(os.fsdecode(git("rev-parse", "--show-toplevel").rstrip(b"\n")))
    os.chdir(root)
    index = Path(os.fsdecode(git("rev-parse", "--git-path", "index").rstrip(b"\n"))).absolute()
    initial_index = index.read_bytes() if index.exists() else b""
    names = [n for n in git("diff", "--cached", "--name-only", "-z", "--diff-filter=ACMR").split(b"\0") if selected(n)]
    if not names:
        return 0
    if index.name.startswith("next-index-"):
        raise RuntimeError("git commit --only/pathspec commits are not supported by automatic formatting; stage the intended files and use a normal commit, or run --check and --no-verify")
    entries = {}
    for record in git("ls-files", "--stage", "-z").split(b"\0"):
        if record:
            metadata, name = record.split(b"\t", 1)
            mode, oid, stage = metadata.split()
            if stage != b"0":
                raise RuntimeError("unmerged index; resolve conflicts before formatting")
            entries[name] = (mode, oid)
    originals = {}
    for name in names:
        path = root / os.fsdecode(name)
        mode, oid = entries[name]
        if mode not in (b"100644", b"100755") or not regular(path):
            raise RuntimeError(f"not a regular file: {os.fsdecode(name)!r}")
        original = git("cat-file", "blob", oid.decode())
        # Refuse filters/CRLF conversions and partial staging instead of absorbing edits.
        if path.read_bytes() != original:
            raise RuntimeError(f"unstaged edits or content conversion in {os.fsdecode(name)!r}; stage the complete file or use pre-commit --check")
        originals[name] = original

    clean_env = dict(os.environ)
    for key in git("rev-parse", "--local-env-vars").decode().splitlines():
        clean_env.pop(key, None)
    clean_env.pop("SDK_FORMAT_FIX", None)
    clean_env.pop("SDK_FORMAT_MOUNT_MODE", None)
    # Keep temp copies on the checkout filesystem, where the Docker daemon sees them.
    with tempfile.TemporaryDirectory(prefix=".format-staged-", dir=root) as directory:
        snapshot = Path(directory)
        for name in names:
            destination = snapshot / os.fsdecode(name)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(originals[name])
        # Use staged configs, not unstaged policy edits; preserve nested clang styles.
        for name, (mode, oid) in entries.items():
            if name.rsplit(b"/", 1)[-1] not in (b".clang-format", b"_clang-format", b".clang-format-ignore", b".cmake-format.yaml"):
                continue
            if mode not in (b"100644", b"100755"):
                raise RuntimeError("formatter configuration must be a regular file")
            destination = snapshot / os.fsdecode(name)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(git("cat-file", "blob", oid.decode()))
        for config in (".gitlab-ci.yml", "cuPHY-CP/container/setup.sh"):
            source = root / config
            if regular(source):
                destination = snapshot / config
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, destination)
        subprocess.run(["git", "-c", "init.templateDir=", "init", "-q", directory], env=clean_env, check=True)
        subprocess.run(["git", "-C", directory, "add", "-f", "--", *map(os.fsdecode, names)], env=clean_env, check=True)
        result = subprocess.run(
            ["bash", str(Path(hook).resolve()), "--fix-snapshot"], cwd=snapshot,
            env=dict(clean_env, SDK_FORMAT_MOUNT_MODE="rw"), stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        output = result.stdout.decode(errors="replace")
        # Suppress premature success: publishing the index may still fail.
        sys.stderr.write(output.replace(SUCCESS + "\n", ""))
        if result.returncode:
            return result.returncode
        if SUCCESS not in output:
            return 0  # environment/tool skipped; never publish a partial format
        formatted = {name: (snapshot / os.fsdecode(name)).read_bytes() for name in names}
        changed = {name: data for name, data in formatted.items() if data != originals[name]}
        if not changed:
            print(SUCCESS)
            return 0
        lock = Path(str(index) + ".lock")
        # Reserve Git's real index lock before rechecking or publishing anything.
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        written = []
        published = False
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(initial_index)
            if index.read_bytes() != initial_index:
                raise RuntimeError("index changed during formatting; retry commit")
            for name in names:
                path = root / os.fsdecode(name)
                if not regular(path) or path.read_bytes() != originals[name]:
                    raise RuntimeError("working files changed during formatting; retry commit")
            records = []
            for name, data in changed.items():
                oid = git("hash-object", "-w", "--stdin", input=data).strip()
                records.append(entries[name][0] + b" " + oid + b"\t" + name + b"\0")
            git("update-index", "-z", "--index-info", input=b"".join(records), env=dict(os.environ, GIT_INDEX_FILE=str(lock)))
            for name, data in changed.items():
                replace_file(root / os.fsdecode(name), data)
                written.append(name)
            os.replace(lock, index)
            published = True
        finally:
            try:
                if not published:
                    for name in written:
                        replace_file(root / os.fsdecode(name), originals[name])
            finally:
                lock.unlink(missing_ok=True)
        print(f"pre-commit: formatted and re-staged {len(changed)} file(s).")
        print(SUCCESS)
        return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1]))
    except (OSError, RuntimeError, KeyError, ValueError, subprocess.CalledProcessError) as error:
        print(f"pre-commit: automatic formatting stopped: {error}", file=sys.stderr)
        print("No unstaged changes are staged. Resolve the problem, or use --no-verify (CI still checks formatting).", file=sys.stderr)
        sys.exit(1)
