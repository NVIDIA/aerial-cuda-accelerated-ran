#!/usr/bin/env bash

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

# Installs (or with --uninstall, removes) the pre-commit format hook as a
# symlink in the repo's hooks directory. Touches nothing else: git LFS hooks
# and any personal hooks stay as they are. Safe to re-run.
set -euo pipefail

repo_root="$(git rev-parse --show-toplevel)"
# Resolve --git-common-dir from the repo root: when relative, Git returns it
# relative to the current directory (e.g. "../../.git" from this directory),
# not to the repo root.
git_common_dir="$(git -C "$repo_root" rev-parse --git-common-dir)"
case "$git_common_dir" in
    /*) ;;
    *) git_common_dir="$repo_root/$git_common_dir" ;;
esac
hooks_dir="$git_common_dir/hooks"
target="$repo_root/tools/git-hooks/pre-commit"
link="$hooks_dir/pre-commit"

is_ours() {
    [ -L "$link" ] && [ "$(readlink "$link")" = "$target" ]
}

if [ "${1:-}" = "--uninstall" ]; then
    if is_ours; then
        rm "$link"
        echo "Uninstalled: removed $link"
    elif [ -e "$link" ] || [ -L "$link" ]; then
        echo "error: $link exists but does not point at $target; refusing to remove it." >&2
        exit 1
    else
        echo "Nothing to uninstall: $link does not exist."
    fi
    exit 0
fi

# Guard: an existing core.hooksPath redirects git's hook lookup away from
# hooks_dir, so a symlink here would never run. Refuse rather than claim success.
hooks_path="$(git config --get core.hooksPath || true)"
if [ -n "$hooks_path" ]; then
    echo "error: core.hooksPath is set to '$hooks_path'; git reads hooks from there," >&2
    echo "not from $hooks_dir. Unset it, or install the hook into that directory instead." >&2
    exit 1
fi

# Guard: from a linked worktree the symlink would point into this checkout and
# silently stop working for every other worktree when this one is removed.
git_dir="$(git -C "$repo_root" rev-parse --git-dir)"
case "$git_dir" in
    /*) ;;
    *) git_dir="$repo_root/$git_dir" ;;
esac
if [ "$git_dir" != "$git_common_dir" ]; then
    echo "error: this is a linked worktree ($repo_root)." >&2
    echo "The hook symlink would break when this worktree is removed." >&2
    echo "Run the installer from the main checkout: $(dirname "$git_common_dir")" >&2
    exit 1
fi

if is_ours; then
    echo "pre-commit format hook already installed ($link -> $target)."
    exit 0
fi

if [ -e "$link" ] || [ -L "$link" ]; then
    echo "error: an existing pre-commit hook was found at $link." >&2
    echo "Back it up or merge it with $target manually, then re-run." >&2
    exit 1
fi

mkdir -p "$hooks_dir"
ln -s "$target" "$link"
echo "Installed pre-commit format hook: $link -> $target"
echo "Bypass at any time with: git commit --no-verify"
