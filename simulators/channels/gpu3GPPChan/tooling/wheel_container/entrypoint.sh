#!/bin/bash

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

set -euo pipefail

arch="$(uname -m)"
case "$arch" in
    aarch64) cuda_arch=sbsa ;;
    x86_64) cuda_arch=x86_64 ;;
    *) echo "Unsupported architecture: $arch" >&2; exit 1 ;;
esac
export LD_LIBRARY_PATH="${CUDA_HOME}/targets/${cuda_arch}-linux/lib:${LD_LIBRARY_PATH:-}"
# Container smoke tests must exercise the selected GPU, rather than skip it.
export GPU3GPPCHAN_REQUIRE_GPU=1
# Use only the interpreters supplied by manylinux, including free-threaded builds.
for python_dir in /opt/python/cp*/bin; do
    export PATH="${python_dir}:${PATH}"
done
work="$(mktemp -d /tmp/gpu3gppchan-wheel.XXXXXX)"
# CuPy otherwise uses ~/.cupy, which may resolve to an unwritable /.cupy
# when Docker runs with a numeric user ID absent from the image's passwd file.
export CUPY_CACHE_DIR="${work}/cupy-cache"
component=simulators/channels/gpu3GPPChan

# Stage sources in a fresh tree: host venvs and native libraries must not enter
# a build targeting an older glibc. Only /output is written on the host.
tar -C /source \
    --exclude='build' --exclude='build.*' --exclude='build-*' \
    --exclude='dist' --exclude='dist-*' --exclude='.venv*' \
    --exclude='__pycache__' --exclude='*.egg-info' --exclude='.pytest_cache' \
    --exclude='*.whl' --exclude='*.log' --exclude='*.h5' \
    -cf - cmake cuPHY/examples/common "$component/CMakeLists.txt" "$component/README.md" \
    "$component/src" "$component/python" "$component/tooling" \
    "$component/config" "$component/examples" "$component/test" |
    tar -C "$work" -xf -
# Git for Windows may have checked out shell files with CRLF line endings.
find "$work/$component/tooling" -name '*.sh' -exec sed -i 's/\r$//' {} +
cd "$work/$component"
exec bash tooling/build_wheel.sh --plat "manylinux_2_34_${arch}" \
    --out-dir "/output/${arch}" "$@"
