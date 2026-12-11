# tools/git-hooks/ — pre-commit formatting

An opt-in git pre-commit hook that automatically formats fully staged files
in the current ORAN opt-in, verifies the result, and re-stages those files.
CI remains the authoritative diagnostic gate; the hook saves manual fixup
commits without expanding the formatting scope.

## Install

From anywhere in the repository:

```bash
"$(git rev-parse --show-toplevel)/tools/git-hooks/install.sh"
```

The installer creates one symlink, `.git/hooks/pre-commit`, pointing at
`tools/git-hooks/pre-commit` in the working tree. Nothing else in your setup
is touched: git LFS hooks and any existing personal hooks are unaffected, and
because the symlink points into the working tree, hook updates arrive
automatically on `git pull`. The installer is idempotent and never clobbers
an existing `pre-commit` hook it did not create.

Manual alternative, if you prefer to see the moving parts:

```bash
ln -s "$(git rev-parse --show-toplevel)/tools/git-hooks/pre-commit" "$(git rev-parse --git-common-dir)/hooks/pre-commit"
```

Uninstall:

```bash
tools/git-hooks/install.sh --uninstall   # or just delete the symlink
```

An earlier version of this document recommended `git config core.hooksPath`;
that was dropped because hooksPath shadows the entire hooks directory,
including the git-lfs hooks. If a team ever wants a repo-wide enforced
hooksPath, that same shadowing caveat applies — every stock hook (LFS
included) would have to be bundled and kept in sync.

## What it checks

Staged files only (`git diff --cached --name-only --diff-filter=ACMR`), and
only files under `cuPHY-CP/oran/`, matching the DIRECTORY-mode opt-in in
`cmake/ClangFormat.cmake` and `cmake/CMakeFormat.cmake`:

- C/C++/CUDA (`c cc cpp cxx h hh hpp hxx cu cuh`) ->
  `clang-format --dry-run --Werror --style=file`
- `CMakeLists.txt`, `*.cmake`, `*.cmake.in` ->
  `cmake-format --check <files> -c .cmake-format.yaml`

When all applicable checks run successfully, the hook prints
`pre-commit: format check passed.` once, whether checks run in the container or
on the host. Skipped checks, tool failures, and commits with no in-scope files
never print this success message.

By default, the hook runs the in-place formatter on private copies of staged
blobs, then runs the checks above. Only when every required check passes are
changed files copied back and re-staged. Review the resulting commit as usual.

For diagnostic-only behavior (no rewriting or re-staging):

```bash
tools/git-hooks/pre-commit --check
```

The existing CMake commands remain explicit and work inside the Aerial container:

```bash
cmake --preset format-check
cmake --build --preset format-check  # diagnostic, never rewrites
cmake --build --preset format-fix    # rewrites opted-in C++ and CMake files
cmake --build --preset format-check
git add <fixed files>
```

To commit without running the hook, use `git commit --no-verify`.

## Scope and safety

- Nothing outside `cuPHY-CP/oran/` is formatted. Commits that touch only other
  directories exit silently.
- Automatic formatting requires Python 3. Without it, the hook warns and falls
  back to diagnostic checks.
- Partially staged files, symlinks, and working-tree content conversions (for
  example CRLF or clean filters) stop automatic formatting. Stage the complete
  file first, or use the explicit CMake workflow and re-select your staged hunks.
  The hook never silently stages unstaged edits.
- Formatting uses staged configuration, including nested `.clang-format` files.
  An unstaged configuration edit does not change the staged source's formatting.
  The development image selection still follows working-tree `.gitlab-ci.yml`
  or `cuPHY-CP/container/setup.sh`, matching the existing environment ladder.
- A private snapshot isolates formatter errors/skips from the working tree and
  index. Index changes or source edits detected before publication stop the
  operation; an existing Git index lock is respected. Concurrent editing during
  publication is not supported; do not run multiple commits in one checkout.
- Automatic formatting rejects `git commit --only` and pathspec commits that
  use Git's temporary `next-index`. Stage the intended files and make a normal
  commit instead. Alternate indexes and `git commit -a` remain supported.
- `--check` retains the diagnostic hook's working-tree semantics: it checks the
  current on-disk content of staged paths, not the staged blobs. CI checks the
  actual commit.
## Where the checks run (container parity)

Formatting results are only meaningful when the tool versions match CI
(`clang-format 18.1.3`, `cmake-format 0.6.13` — the versions in the Aerial
devel image). The hook picks the best available execution environment, in
order:

1. **Inside the Aerial container** (`run_aerial.sh` or any docker shell):
   uses the container's tools directly. Versions are correct by construction.
2. **On the host, with docker available and the devel image pulled/pullable**:
   the hook re-runs itself inside `$AERIAL_DEVEL_IMAGE` (read from
   `.gitlab-ci.yml`, kept in sync with `cuPHY-CP/container/setup.sh` by
   `cicd/cicd_cop_check.py`). Exact CI parity, ~1s container startup.
3. **On the host, no usable docker**: uses the host's `clang-format` /
   `cmake-format` only if each matches the pinned version exactly.
4. **Otherwise**: a prominent red warning says the format check was skipped
   for this commit; the commit succeeds and CI's `format_check` job gates it.
   If you hit this often, report it so the pins / image can be reviewed.

Missing or wrong-versioned tools **do not block** a commit and never publish
snapshot changes. Safety refusals and real formatting violations do block.

The pinned versions live at the top of `pre-commit`
(`CLANG_FORMAT_REQUIRED`, `CMAKE_FORMAT_REQUIRED`). They mirror the devel
image; when the image's toolchain changes, bump the pins here and
`AERIAL_DEVEL_IMAGE` in `.gitlab-ci.yml` together.

## Regression tests

Run in the Aerial development container (no compiler/GPU build needed):

```bash
python3 tools/git-hooks/test_pre_commit.py
python3 tools/git-hooks/test_format_staged.py
cmake -DMODULE_UNDER_TEST="$PWD/cmake/ClangFormat.cmake" \
      -DTEST_ROOT=/tmp/clang-format-test -P cmake/tests/test_clang_format.cmake
```

The real Docker snapshot test is opt-in with `SDK_TEST_DOCKER=1`. It requires
Docker access and a temporary directory visible at the same absolute path to
the caller and daemon (set `TMPDIR` accordingly). Other safety tests use real
Git indexes and the container's actual formatters.

### Alternative: pre-push instead of pre-commit

If per-commit docker startup ever feels heavy, you can symlink the same script
as `.git/hooks/pre-push` instead. That only checks files that are staged but
not yet committed. It does NOT check the outgoing commits, so anything already
committed goes unchecked. The `format_check` CI job still gates the push, but
the local check is weaker. Use this only if you accept that trade-off.
