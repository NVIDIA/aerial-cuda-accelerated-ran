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

if [[ $# -ne 7 ]]; then
    echo "Usage: $0 PYTHON SOURCE_DIR RAW_DIR REPAIR_DIR CHECK_SCRIPT GPU3GPPCHAN_WHEEL_DIR EXTENSION" >&2
    exit 2
fi

PYTHON="$1"
SOURCE_DIR="$2"
RAW_DIR="$3"
REPAIR_DIR="$4"
CHECK_SCRIPT="$5"
GPU3GPPCHAN_WHEEL_DIR="$6"
EXTENSION="$7"

mapfile -t GPU3GPPCHAN_WHEELS < <(
    find "${GPU3GPPCHAN_WHEEL_DIR}" -maxdepth 1 -type f -name 'gpu3gppchan-*.whl'
)
if [[ ${#GPU3GPPCHAN_WHEELS[@]} -ne 1 ]]; then
    echo "Expected one local gpu3gppchan wheel, found ${#GPU3GPPCHAN_WHEELS[@]}" >&2
    exit 1
fi

"${PYTHON}" "${SOURCE_DIR}/scripts/check_companion_wheel.py" \
    "${SOURCE_DIR}/pyproject.toml" "${GPU3GPPCHAN_WHEELS[0]}"

WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/pyaerial-wheel.XXXXXX")"
trap 'rm -rf -- "${WORK_DIR}"' EXIT
TOOLS_PYTHON="${PYAERIAL_WHEEL_TOOLS_PYTHON:-}"
if [[ -z "$TOOLS_PYTHON" ]]; then
    "${PYTHON}" -m venv "${WORK_DIR}/tools"
    TOOLS_PYTHON="${WORK_DIR}/tools/bin/python"
    "${TOOLS_PYTHON}" -m pip install --quiet \
        --require-hashes -r "${SOURCE_DIR}/scripts/wheel-tools-requirements.lock"
fi
TOOLS_BIN="$("${TOOLS_PYTHON}" -c 'import sys; print(sys.prefix + "/bin")')"
for tool in auditwheel patchelf wheel; do
    if [[ ! -x "${TOOLS_BIN}/${tool}" ]]; then
        echo "Required wheel tool is unavailable: ${TOOLS_BIN}/${tool}" >&2
        echo "Install scripts/wheel-tools-requirements.txt into the tools interpreter." >&2
        exit 1
    fi
done
"${TOOLS_PYTHON}" -c \
    'from importlib.metadata import version; print({name: version(name) for name in ("auditwheel", "patchelf", "wheel")})'
export PATH="${TOOLS_BIN}:${PATH}"

mkdir -p "${RAW_DIR}" "${REPAIR_DIR}"
find "${RAW_DIR}" "${REPAIR_DIR}" -maxdepth 1 -type f -name 'pyaerial-*.whl' -delete

# Build from a fresh snapshot: setuptools must not read/write source-tree build
# directories or egg-info left by an editable install or another wheel build.
SOURCE_STAGE="${WORK_DIR}/source"
mkdir -p "${SOURCE_STAGE}"
tar -C "${SOURCE_DIR}" --exclude='src/aerial/pycuphy/_pycuphy*.so' --exclude='*.egg-info' --exclude='__pycache__' \
    -cf - pyproject.toml setup.py README.md licenses src | tar -C "${SOURCE_STAGE}" -xf -
cp -- "${EXTENSION}" "${SOURCE_STAGE}/src/aerial/pycuphy/"

"${PYTHON}" -m pip wheel \
    --no-deps \
    --wheel-dir "${RAW_DIR}" \
    "${SOURCE_STAGE}"

mapfile -t RAW_WHEELS < <(find "${RAW_DIR}" -maxdepth 1 -type f -name 'pyaerial-*.whl')
if [[ ${#RAW_WHEELS[@]} -ne 1 ]]; then
    echo "Expected one raw PyAerial wheel, found ${#RAW_WHEELS[@]}" >&2
    exit 1
fi

AUDITWHEEL_DIR="${WORK_DIR}/auditwheel"
mkdir -p "${AUDITWHEEL_DIR}"
PLATFORM_ARGS=()
if [[ -n "${PYAERIAL_WHEEL_PLAT:-}" ]]; then
    PLATFORM_ARGS=(--plat "${PYAERIAL_WHEEL_PLAT}")
fi
EXCLUDED_SONAMES="$("${PYTHON}" "${CHECK_SCRIPT}" --auditwheel-excludes)"
EXCLUDE_ARGS=()
while IFS= read -r soname; do
    EXCLUDE_ARGS+=(--exclude "${soname}")
done <<< "${EXCLUDED_SONAMES}"
"${TOOLS_BIN}/auditwheel" repair \
    "${PLATFORM_ARGS[@]}" \
    "${EXCLUDE_ARGS[@]}" \
    --wheel-dir "${AUDITWHEEL_DIR}" \
    "${RAW_WHEELS[0]}"

mapfile -t AUDITWHEELS < <(find "${AUDITWHEEL_DIR}" -maxdepth 1 -type f -name 'pyaerial-*.whl')
if [[ ${#AUDITWHEELS[@]} -ne 1 ]]; then
    echo "Expected one repaired PyAerial wheel, found ${#AUDITWHEELS[@]}" >&2
    exit 1
fi

UNPACK_DIR="${WORK_DIR}/unpacked"
mkdir -p "${UNPACK_DIR}"
"${TOOLS_BIN}/wheel" unpack --dest "${UNPACK_DIR}" "${AUDITWHEELS[0]}"
mapfile -t UNPACKED < <(find "${UNPACK_DIR}" -mindepth 1 -maxdepth 1 -type d)
if [[ ${#UNPACKED[@]} -ne 1 ]]; then
    echo "Expected one unpacked wheel directory, found ${#UNPACKED[@]}" >&2
    exit 1
fi

mapfile -t EXTENSIONS < <(find "${UNPACKED[0]}/aerial/pycuphy" -maxdepth 1 -type f -name '_pycuphy*.so')
if [[ ${#EXTENSIONS[@]} -ne 1 ]]; then
    echo "Expected one _pycuphy extension, found ${#EXTENSIONS[@]}" >&2
    exit 1
fi
"${TOOLS_BIN}/patchelf" --set-rpath \
    '$ORIGIN/../../pyaerial.libs:$ORIGIN/../../nvidia/cu13/lib:$ORIGIN/../../tensorrt_libs' \
    "${EXTENSIONS[0]}"

# The cuphy library uses its RUNPATH to find the separately installed TensorRT runtime.
while IFS= read -r -d '' library; do
    "${TOOLS_BIN}/patchelf" --set-rpath \
        '$ORIGIN:$ORIGIN/../nvidia/cu13/lib:$ORIGIN/../tensorrt_libs' \
        "${library}"
done < <(find "${UNPACKED[0]}/pyaerial.libs" -maxdepth 1 -type f -name '*.so*' -print0)

"${PYTHON}" "${SOURCE_DIR}/scripts/wheel_notices.py" \
    "${EXTENSION}" \
    "${UNPACKED[0]}" "${PYAERIAL_WHEEL_LICENSE_DIR:-${SOURCE_DIR}/licenses}"
"${TOOLS_BIN}/wheel" pack --dest-dir "${REPAIR_DIR}" "${UNPACKED[0]}"
mapfile -t FINAL_WHEELS < <(find "${REPAIR_DIR}" -maxdepth 1 -type f -name 'pyaerial-*.whl')
if [[ ${#FINAL_WHEELS[@]} -ne 1 ]]; then
    echo "Expected one final PyAerial wheel, found ${#FINAL_WHEELS[@]}" >&2
    exit 1
fi

SMOKE_VENV="${WORK_DIR}/smoke-venv"
"${PYTHON}" -m venv "${SMOKE_VENV}"
env -u LD_LIBRARY_PATH -u PYTHONPATH \
    "${SMOKE_VENV}/bin/python" -m pip install \
    --quiet \
    "${GPU3GPPCHAN_WHEELS[0]}" \
    "${FINAL_WHEELS[0]}"
env -u LD_LIBRARY_PATH -u PYTHONPATH \
    "${SMOKE_VENV}/bin/python" "${CHECK_SCRIPT}"

if [[ "${PYAERIAL_WHEEL_GPU_SMOKE:-0}" == 1 ]]; then
    "${SMOKE_VENV}/bin/python" -m pip install --quiet 'pytest==9.0.2'
    env -u LD_LIBRARY_PATH -u PYTHONPATH \
        "${SMOKE_VENV}/bin/python" -m pytest -q --import-mode=importlib \
        "${SOURCE_DIR}/tests/test_ldpc_random_data.py"
else
    echo "GPU functional validation skipped; set PYAERIAL_WHEEL_GPU_SMOKE=1 to enable it."
fi
