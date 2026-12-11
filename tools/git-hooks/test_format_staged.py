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

"""Safety regressions using real Git indexes and pinned formatter tools."""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

HOOK_DIR = Path(__file__).resolve().parent
CPP = "cuPHY-CP/oran/a file.cpp"
CMAKE = "cuPHY-CP/oran/CMakeLists.txt"


class FormatStagedTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.env = dict(os.environ)
        for key in ("GIT_INDEX_FILE", "GIT_DIR", "GIT_WORK_TREE"):
            self.env.pop(key, None)
        self.git("-c", "init.templateDir=", "init", "-q")
        self.git("config", "user.name", "Test Author")
        self.git("config", "user.email", "test@example.invalid")
        self.git("config", "commit.gpgsign", "false")
        shutil.copytree(HOOK_DIR, self.root / "tools/git-hooks")
        self.write(".clang-format", "BasedOnStyle: LLVM\n")
        self.write(".cmake-format.yaml", "format:\n  line_width: 100\n")
        self.write("outside.cpp", "int outside;\n")
        self.git("add", ".")
        self.git("commit", "-qm", "Initial fixture")
        self.write(CPP, "int  main( ){return 0;}\n")
        self.write(CMAKE, "set( VALUE   1 )\n")
        self.git("add", "--", CPP, CMAKE)

    def git(self, *args):
        return subprocess.run(["git", *args], cwd=self.root, env=self.env, check=True, stdout=subprocess.PIPE).stdout

    def write(self, name, text):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def run_hook(self, *args):
        return subprocess.run(["bash", "tools/git-hooks/pre-commit", *args], cwd=self.root, env=self.env, capture_output=True)

    def test_fix_and_restage(self):
        result = self.run_hook()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(b"formatted and re-staged 2 file(s)", result.stdout)
        self.assertEqual(result.stdout.count(b"format check passed."), 1)
        for name in (CPP, CMAKE):
            self.assertEqual(self.git("show", ":" + name), (self.root / name).read_bytes())
        self.assertEqual(self.run_hook("--check").returncode, 0)
        self.assertNotIn(b"formatted and re-staged", self.run_hook().stdout)

    def test_partial_staging_refused(self):
        index = (self.root / ".git/index").read_bytes()
        self.write(CPP, "int  main( ){return 1;}\n")
        before = (self.root / CPP).read_bytes()
        result = self.run_hook()
        self.assertEqual(result.returncode, 1)
        self.assertIn(b"unstaged edits", result.stderr)
        self.assertEqual((self.root / ".git/index").read_bytes(), index)
        self.assertEqual((self.root / CPP).read_bytes(), before)

    def test_diagnostic_does_not_rewrite(self):
        before = (self.root / CPP).read_bytes()
        self.assertEqual(self.run_hook("--check").returncode, 1)
        self.assertEqual((self.root / CPP).read_bytes(), before)

    def test_symlink_refused(self):
        link = self.root / "cuPHY-CP/oran/link.cpp"
        link.symlink_to("../../outside.cpp")
        self.git("add", "--", str(link))
        before = (self.root / "outside.cpp").read_bytes()
        self.assertEqual(self.run_hook().returncode, 1)
        self.assertEqual((self.root / "outside.cpp").read_bytes(), before)

    def test_alternate_index(self):
        alternate = self.root / ".git/alternate-index"
        shutil.copyfile(self.root / ".git/index", alternate)
        original = (self.root / ".git/index").read_bytes()
        self.env["GIT_INDEX_FILE"] = str(alternate)
        result = self.run_hook()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.root / ".git/index").read_bytes(), original)
        self.assertEqual(self.git("show", ":" + CPP), (self.root / CPP).read_bytes())

    def test_existing_lock_preserved(self):
        lock = self.root / ".git/index.lock"
        lock.write_bytes(b"another process")
        before = (self.root / CPP).read_bytes()
        self.assertEqual(self.run_hook().returncode, 1)
        self.assertEqual(lock.read_bytes(), b"another process")
        self.assertEqual((self.root / CPP).read_bytes(), before)

    def test_real_commit(self):
        self.git("config", "core.hooksPath", "tools/git-hooks")
        self.git("commit", "-qm", "Formatted fixture")
        self.assertEqual(self.git("show", "HEAD:" + CPP), (self.root / CPP).read_bytes())

    def test_newline_filename(self):
        name = "cuPHY-CP/oran/line\nbreak.cpp"
        self.write(name, "int  value=  3;\n")
        self.git("add", "--", name)
        result = self.run_hook()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.git("show", ":" + name), (self.root / name).read_bytes())

    def test_outside_scope_unchanged(self):
        self.write("outside.cpp", "int  outside=  7;\n")
        self.git("add", "outside.cpp")
        before = (self.root / "outside.cpp").read_bytes()
        self.assertEqual(self.run_hook().returncode, 0)
        self.assertEqual((self.root / "outside.cpp").read_bytes(), before)
        self.assertEqual(self.git("show", ":outside.cpp"), before)

    def test_staged_config_wins(self):
        # Invalid unstaged policy must not affect formatting of the staged source.
        self.write(".clang-format", "ThisIsNotAStyleOption: yes\n")
        result = self.run_hook()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(b"format check passed.", result.stdout)
        self.assertEqual((self.root / ".clang-format").read_text(), "ThisIsNotAStyleOption: yes\n")

    def test_commit_only_is_rejected_without_mutation(self) -> None:
        self.git("commit", "-qm", "Seed sources")
        self.write(CPP, "int  main( ){return 2;}\n")
        self.git("add", "--", CPP)
        self.git("config", "core.hooksPath", "tools/git-hooks")
        before_head = self.git("rev-parse", "HEAD")
        before_index = self.git("diff", "--cached", "--binary")
        before_file = (self.root / CPP).read_bytes()
        result = subprocess.run(
            ["git", "commit", "--only", "-qm", "Only source", "--", CPP],
            cwd=self.root, env=self.env, capture_output=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b"pathspec commits are not supported", result.stderr)
        self.assertEqual(self.git("rev-parse", "HEAD"), before_head)
        self.assertEqual(self.git("diff", "--cached", "--binary"), before_index)
        self.assertEqual((self.root / CPP).read_bytes(), before_file)
        self.assertEqual(self.git("diff", "--", CPP), b"")

    def test_commit_all(self):
        self.git("commit", "-qm", "Seed sources")
        self.write(CPP, "int  main( ){return 2;}\n")
        self.git("config", "core.hooksPath", "tools/git-hooks")
        self.git("commit", "-aqm", "All sources")
        self.assertEqual(self.git("show", "HEAD:" + CPP), (self.root / CPP).read_bytes())

    def test_tool_error_never_publishes_partial_fix(self):
        self.write(".clang-format", "ThisIsNotAStyleOption: yes\n")
        self.git("add", ".clang-format")
        before_index = (self.root / ".git/index").read_bytes()
        before = {name: (self.root / name).read_bytes() for name in (CPP, CMAKE)}
        result = self.run_hook()
        self.assertEqual(result.returncode, 0, result.stderr)  # existing fail-open policy
        self.assertNotIn(b"format check passed.", result.stdout)
        self.assertEqual((self.root / ".git/index").read_bytes(), before_index)
        for name, data in before.items():
            self.assertEqual((self.root / name).read_bytes(), data)

    @unittest.skipUnless(os.environ.get("SDK_TEST_DOCKER"), "explicit Docker integration run only")
    def test_docker_snapshot(self):
        # Force the host execution branch even if this harness itself is containerized.
        hook = self.root / "tools/git-hooks/pre-commit"
        source = hook.read_text()
        hook.write_text(source.replace("if [ ! -f /.dockerenv ]; then", "if true; then"))
        image = "gitlab-master.nvidia.com:5005/gputelecom/container/aerial_build_devel:26-3"
        self.write(".gitlab-ci.yml", f"AERIAL_DEVEL_IMAGE: {image}\n")
        result = self.run_hook()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn(b"falling back", result.stderr.lower())
        self.assertEqual(result.stdout.count(b"format check passed."), 1)
        self.assertIn(b"formatted and re-staged 2 file(s)", result.stdout)
        for name in (CPP, CMAKE):
            self.assertEqual(self.git("show", ":" + name), (self.root / name).read_bytes())

    def test_global_ignores_do_not_block_tracked_files(self):
        ignore = self.root / "global-ignore"
        ignore.write_text("*.cpp\nCMakeLists.txt\n")
        config = self.root / "global-config"
        self.git("config", "--file", str(config), "core.excludesFile", str(ignore))
        self.env["GIT_CONFIG_GLOBAL"] = str(config)
        result = self.run_hook()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(b"formatted and re-staged 2 file(s)", result.stdout)

    def test_hardlink_alias_is_not_rewritten(self):
        alias = self.root / "unselected.cpp"
        os.link(self.root / CPP, alias)
        before = alias.read_bytes()
        result = self.run_hook()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(alias.read_bytes(), before)
        self.assertNotEqual((self.root / CPP).read_bytes(), before)
        self.assertEqual(self.git("show", ":" + CPP), (self.root / CPP).read_bytes())

    def test_rollback_and_lock_cleanup(self) -> None:
        script = '''
import runpy
from pathlib import Path
module = runpy.run_path("tools/git-hooks/format_staged.py")
namespace = module["main"].__globals__
replace = module["replace_file"]
root = Path.cwd()
index = root / ".git/index"
before = index.read_bytes()
source = root / "cuPHY-CP/oran/a file.cpp"
original = source.read_bytes()
for fail_rollback in (False, True):
    calls = [0]
    def failing(path: Path, data: bytes) -> None:
        calls[0] += 1
        if calls[0] == 2 or (fail_rollback and calls[0] == 3):
            raise OSError("injected publication/rollback failure")
        replace(path, data)
    namespace["replace_file"] = failing
    try:
        module["main"]("tools/git-hooks/pre-commit")
    except OSError:
        pass
    else:
        raise AssertionError("injected failure was not raised")
    assert index.read_bytes() == before
    assert not (root / ".git/index.lock").exists()
    if not fail_rollback:
        assert source.read_bytes() == original
'''
        result = subprocess.run(["python3", "-c", script], cwd=self.root, env=self.env, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_publication_rejects_symlink_parent(self):
        script = '''
import os, runpy
from pathlib import Path
module = runpy.run_path("tools/git-hooks/format_staged.py")
root = Path.cwd()
(root / "cuPHY-CP/oran").rename(root / "moved")
(root / "cuPHY-CP/oran").symlink_to(root / "moved", target_is_directory=True)
before = (root / "moved/a file.cpp").read_bytes()
try:
    module["replace_file"](root / "cuPHY-CP/oran/a file.cpp", b"formatted")
except OSError:
    pass
else:
    raise AssertionError("symlink parent accepted")
assert (root / "moved/a file.cpp").read_bytes() == before
'''
        result = subprocess.run(["python3", "-c", script], cwd=self.root, env=self.env, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_publication_preserves_executable_mode(self):
        (self.root / CPP).chmod(0o755)
        self.git("add", "--", CPP)
        result = self.run_hook()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.root / CPP).stat().st_mode & 0o777, 0o755)
        self.assertTrue(self.git("ls-files", "--stage", "--", CPP).startswith(b"100755"))

    def test_publication_does_not_follow_swapped_symlink(self):
        script = '''
import os, runpy
from pathlib import Path
from unittest.mock import patch
module = runpy.run_path("tools/git-hooks/format_staged.py")
target = Path.cwd() / "cuPHY-CP/oran/a file.cpp"
outside = Path.cwd() / "outside.cpp"
before = outside.read_bytes()
replace = os.replace
def swap(source, destination, **kwargs):
    target.unlink()
    target.symlink_to(outside)
    return replace(source, destination, **kwargs)
with patch("os.replace", side_effect=swap):
    module["replace_file"](target, b"formatted\\n")
assert outside.read_bytes() == before
assert not target.is_symlink()
assert target.read_bytes() == b"formatted\\n"
'''
        result = subprocess.run(["python3", "-c", script], cwd=self.root, env=self.env, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_check_ignores_fix_environment(self):
        self.env.update(SDK_FORMAT_FIX="1", SDK_FORMAT_MOUNT_MODE="rw")
        before = (self.root / CPP).read_bytes()
        result = self.run_hook("--check")
        self.assertEqual(result.returncode, 1)
        self.assertEqual((self.root / CPP).read_bytes(), before)

    def test_symlinked_checkout_ancestor(self):
        with tempfile.TemporaryDirectory() as alias_dir:
            alias = Path(alias_dir) / "checkout"
            alias.symlink_to(self.root, target_is_directory=True)
            result = subprocess.run(
                ["bash", "tools/git-hooks/pre-commit"], cwd=alias, env=self.env, capture_output=True
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.git("show", ":" + CPP), (self.root / CPP).read_bytes())


if __name__ == "__main__":
    unittest.main()
