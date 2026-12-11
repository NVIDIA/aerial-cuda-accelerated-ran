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

[[ $(getconf GNU_LIBC_VERSION) == "glibc 2.34" ]] || {
    echo "ERROR: Expected a glibc 2.34 build container" >&2; exit 1;
}
SOURCE=/output/source
BUILD=/output/build
mkdir -p "$SOURCE" /output/dist
mkdir -p /output/pip-cache
tar -xf /output/source.tar -C "$SOURCE"
rpm -qa | sort > /output/container-packages.txt
getconf GNU_LIBC_VERSION > /output/glibc-version.txt
nvcc --version > /output/nvcc-version.txt
gcc --version > /output/gcc-version.txt
PLAT="manylinux_2_34_$(uname -m)"
export PYAERIAL_WHEEL_PLAT="$PLAT"
export CMAKE_BUILD_PARALLEL_LEVEL="${PYAERIAL_JOBS:-8}"
export PIP_CACHE_DIR=/output/pip-cache
export CMAKE_PREFIX_PATH=/usr/local/nvidia/mathdx/26.03
export LIBRARY_PATH="${CUDA_HOME}/lib64/stubs:${CUDA_HOME}/lib64:/usr/local/lib"

cmake -S "$SOURCE" -B "$BUILD" -G Ninja \
    -DCMAKE_TOOLCHAIN_FILE="$SOURCE/pyaerial/scripts/manylinux/toolchain.cmake" \
    -DCMAKE_BUILD_TYPE=Release -DBUILD_DOCS=OFF -DENABLE_TESTS=OFF \
    -DENABLE_CPPCHECK=OFF -DENABLE_CCACHE=OFF -DENABLE_CUMAC=OFF \
    -DACAR_PYAERIAL_WHEEL_ONLY=ON -DENABLE_PYAERIAL=ON \
    -DNVIPC_FMTLOG_ENABLE=OFF -DASIM_CUPHY_SRS_OUTPUT_FP32=ON \
    -DACAR_PYAERIAL_STABLE_ABI=ON -DACAR_GPU3GPPCHAN_STABLE_ABI=ON \
    -DCMAKE_CUDA_ARCHITECTURES="${PYAERIAL_CUDA_ARCHS:-80;90-real;100-real;120-real}" \
    -DPython_EXECUTABLE=/opt/pyaerial-build/bin/python \
    -DPython3_EXECUTABLE=/opt/pyaerial-build/bin/python
cmake --build "$BUILD" --target pyaerial_wheel --parallel "$CMAKE_BUILD_PARALLEL_LEVEL"

# Match PyAerial's CUDA exclusions and attach notices for the actual bundled closure.
shopt -s nullglob
GPU_BUILD="$BUILD/simulators/channels/gpu3GPPChan/python"
GPU_WHEELS=("$GPU_BUILD/wheelhouse/"gpu3gppchan-*.whl)
[[ ${#GPU_WHEELS[@]} == 1 ]] || { echo "Expected one gpu3gppchan wheel" >&2; exit 1; }
SCRIPTS="$SOURCE/pyaerial/scripts"
EXCLUDED_SONAMES="$(python "$SCRIPTS/check_wheel.py" --auditwheel-excludes)"
EXCLUDE_ARGS=()
while IFS= read -r soname; do
    EXCLUDE_ARGS+=(--exclude "$soname")
done <<< "$EXCLUDED_SONAMES"

REPAIR_STAGE=/output/companion-repair
mkdir -p "$REPAIR_STAGE/repaired" "$REPAIR_STAGE/unpacked"
auditwheel repair --plat "$PLAT" "${EXCLUDE_ARGS[@]}" \
    --wheel-dir "$REPAIR_STAGE/repaired" "${GPU_WHEELS[0]}"
REPAIRED=("$REPAIR_STAGE/repaired/"gpu3gppchan-*.whl)
[[ ${#REPAIRED[@]} == 1 ]] || { echo "Expected one repaired gpu3gppchan wheel" >&2; exit 1; }
wheel unpack --dest "$REPAIR_STAGE/unpacked" "${REPAIRED[0]}"
UNPACKED=("$REPAIR_STAGE/unpacked/"gpu3gppchan-*)
EXTENSION=("$GPU_BUILD/wheel-native/"_gpu3gppchan*.so)
[[ ${#UNPACKED[@]} == 1 && ${#EXTENSION[@]} == 1 ]] || {
    echo "Expected one companion wheel staging directory and native extension" >&2
    exit 1
}
python "$SCRIPTS/wheel_notices.py" "${EXTENSION[0]}" "${UNPACKED[0]}" \
    "$SOURCE/simulators/channels/gpu3GPPChan/python/licenses"
wheel pack --dest-dir /output/dist "${UNPACKED[0]}"

cp "$BUILD/pyaerial/wheelhouse/"*.whl /output/dist/

WHEELS=(/output/dist/*.whl)
[[ ${#WHEELS[@]} == 2 ]] || { echo "Expected two final wheels" >&2; exit 1; }
for wheel in "${WHEELS[@]}"; do
    [[ "$wheel" == *-cp312-abi3-"$PLAT".whl ]] || {
        echo "Unexpected final wheel tags: $wheel" >&2; exit 1;
    }
done

# The host wrapper validates the final pair in a fresh container without CUDA.
for wheel in /output/dist/*.whl; do
    auditwheel show "$wheel" > "${wheel%.whl}.auditwheel.txt"
done
cd /output/dist
sha256sum ./*.whl > SHA256SUMS
