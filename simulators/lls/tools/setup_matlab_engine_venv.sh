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

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MATLAB_ROOT="${1:-/usr/local/MATLAB/R2026a}"
ENGINE_VENV="${PROJECT_ROOT}/.venv-matlab-r2026a"
ENGINE_SOURCE="${MATLAB_ROOT}/extern/engines/python"

if [[ ! -f "${ENGINE_SOURCE}/setup.py" ]]; then
    echo "MATLAB Engine source does not exist: ${ENGINE_SOURCE}" >&2
    exit 1
fi

if [[ ! -x "${ENGINE_VENV}/bin/python" ]]; then
    python3.12 -m venv --system-site-packages "${ENGINE_VENV}"
fi

if ! "${ENGINE_VENV}/bin/python" -c 'import wheel' >/dev/null 2>&1; then
    echo "The Python 3.12 environment requires the wheel package." >&2
    exit 1
fi

# R2026a's setup.py derives MATLAB paths from its current source location and
# writes a build directory there. The installed SDK tree can be read-only, so
# reproduce the required directory topology in disposable storage.
ENGINE_BUILD_ROOT="$(mktemp -d /tmp/lls_matlab_root.XXXXXX)"
cleanup() {
    rm -rf -- "${ENGINE_BUILD_ROOT}"
}
trap cleanup EXIT

mkdir -p "${ENGINE_BUILD_ROOT}/extern/engines"
cp -a "${ENGINE_SOURCE}" "${ENGINE_BUILD_ROOT}/extern/engines/python"
ln -s "${MATLAB_ROOT}/bin" "${ENGINE_BUILD_ROOT}/bin"
ln -s "${MATLAB_ROOT}/extern/bin" "${ENGINE_BUILD_ROOT}/extern/bin"

"${ENGINE_VENV}/bin/pip" install --no-build-isolation \
    "${ENGINE_BUILD_ROOT}/extern/engines/python"

# The generated wheel records the build tree in matlab/engine/_arch.txt.
# Replace those disposable paths with the real R2026a installation before the
# trap removes the build tree.
ENGINE_SITE_PACKAGES="$("${ENGINE_VENV}/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
ENGINE_ARCH_FILE="${ENGINE_SITE_PACKAGES}/matlab/engine/_arch.txt"
if [[ ! -f "${ENGINE_ARCH_FILE}" ]]; then
    echo "MATLAB Engine architecture file is missing: ${ENGINE_ARCH_FILE}" >&2
    exit 1
fi
sed -i \
    -e "2c${MATLAB_ROOT}/bin/glnxa64" \
    -e "3c${MATLAB_ROOT}/extern/engines/python/dist/matlab/engine/glnxa64" \
    -e "4c${MATLAB_ROOT}/extern/bin/glnxa64" \
    "${ENGINE_ARCH_FILE}"

"${ENGINE_VENV}/bin/python" -c 'import matlab.engine'

echo "aerial_lls MATLAB Engine environment is ready: ${ENGINE_VENV}"
